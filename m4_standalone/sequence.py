"""Standalone static-camera sequence orchestration for P5/P6 development.

The reference is the first decoded frame of each conservative P5 segment.
Every estimate maps that reference directly to the current frame; its inverse
maps the current frame directly back to the reference for one resample.
Reliability is an operational P4 decision, never ground-truth correctness.
"""

from dataclasses import dataclass

import numpy as np

from m4_standalone.geometry import Homography
from m4_standalone.p4_data import image_sha
from m4_standalone.p4_pipeline import actual_estimate, prepare_source_features
from m4_standalone.p4_reliability import ReliabilityPolicy, decide, measure
from m4_standalone.stabilization import StabilizedFrame, common_valid_crop, stabilize_static
from m4_standalone.temporal import (
    TemporalEvent, analysis_mask, detect_events, duplicate_evidence,
    infer_translation_compensated_masks, scene_ids_from_events,
)


@dataclass(frozen=True)
class SequenceResult:
    events: tuple[TemporalEvent, ...]
    scene_ids: tuple[int, ...]
    frames: tuple[StabilizedFrame, ...]
    records: tuple[dict, ...]
    segment_crops: tuple[dict, ...]


def process_sequence(
    frames, frame_ids, pts, *, nominal_interval, osd_roi=None,
    osd_roi_source=None, infer_foreground=True, foreground_threshold=10,
    reliability_policy=ReliabilityPolicy(.75, .5, .25, .85),
) -> SequenceResult:
    """Process decoded grayscale frames without changing their bytes or PTS.

    Missing/nonmonotonic PTS or an oversized supplied ROI abort the sequence.
    Requested foreground inference that cannot establish a mask rejects the
    segment's registrations; it never silently retries without the mask.
    """
    images = tuple(np.asarray(frame) for frame in frames)
    if len(images) < 2 or any(image.dtype != np.uint8 or image.ndim != 2 for image in images):
        raise ValueError("sequence requires at least two grayscale uint8 frames")
    shape = images[0].shape
    if min(shape) < 8 or any(image.shape != shape for image in images):
        raise ValueError("sequence frames must share a valid shape")
    if (len(frame_ids) != len(images) or len(pts) != len(images) or
            any(not isinstance(value, str) or not value.strip() for value in frame_ids) or
            len(set(frame_ids)) != len(frame_ids)):
        raise ValueError("frame IDs must be unique, nonempty and aligned")
    if type(infer_foreground) is not bool or not isinstance(reliability_policy, ReliabilityPolicy):
        raise ValueError("invalid mask or reliability configuration")
    if type(foreground_threshold) is not int or not 0 < foreground_threshold <= 255:
        raise ValueError("invalid foreground threshold")
    if osd_roi is not None:
        analysis_mask(shape, osd_roi)
        if not isinstance(osd_roi_source, str) or not osd_roi_source.strip():
            raise ValueError("supplied OSD ROI requires provenance")
        if osd_roi[2] * osd_roi[3] > shape[0] * shape[1] / 5:
            raise ValueError("OSD ROI exceeds 20% of image; background preservation is unverified")
    elif osd_roi_source is not None:
        raise ValueError("OSD ROI provenance supplied without an ROI")

    events = detect_events(images, pts, nominal_interval=nominal_interval, osd_roi=osd_roi)
    scene_ids = scene_ids_from_events(len(images), events)
    event_kinds = {index: [] for index in range(len(images))}
    for event in events:
        event_kinds[event.current].append(event.kind)
    rendered_all: list[StabilizedFrame] = []
    records: list[dict] = []
    crops: list[dict] = []
    start = 0
    while start < len(images):
        scene_id = scene_ids[start]
        end = start + 1
        while end < len(images) and scene_ids[end] == scene_id:
            end += 1
        group = images[start:end]
        mask_error = None
        moving_masks = None
        camera_shifts = None
        if infer_foreground:
            if len(group) < 3:
                mask_error = "INSUFFICIENT_FRAMES_FOR_MASK_INFERENCE"
            else:
                try:
                    moving_masks, camera_shifts = infer_translation_compensated_masks(
                        group, osd_roi=osd_roi, threshold=foreground_threshold)
                except ValueError as exc:
                    mask_error = "MASK_INFERENCE_FAILED:" + str(exc)
        transforms = [Homography(np.eye(3), "frame:0", "frame:0")]
        reliable = [True]  # The reference needs no estimated registration.
        decisions = [{"decision": "REFERENCE", "reason_codes": []}]
        diagnostics = [None]
        forward_matrices = [np.eye(3).tolist()]
        masks = []
        prepared_source = None
        static_analysis_mask = analysis_mask(shape, osd_roi) if moving_masks is None else None
        for local, image in enumerate(group):
            moving = None if moving_masks is None else moving_masks[local]
            masks.append(static_analysis_mask if moving_masks is None else
                         analysis_mask(shape, osd_roi, moving))
            if local == 0:
                continue
            global_index = start + local
            transform = None
            accepted = False
            raw = None
            forward_matrix = None
            if "duplicate" in event_kinds[global_index]:
                decision = {"decision": "UNRELIABLE", "reason_codes": ["EXACT_DECODED_DUPLICATE"]}
            elif mask_error is not None:
                decision = {"decision": "UNRELIABLE", "reason_codes": [mask_error]}
            else:
                try:
                    if prepared_source is None:
                        prepared_source = prepare_source_features(group[0], masks[0])
                    estimate, matches = actual_estimate(
                        {"source": group[0], "destination": image, "seed": global_index},
                        source_mask=masks[0], destination_mask=masks[local],
                        prepared_source=prepared_source)
                    forward_matrix = (estimate.homography.matrix.tolist()
                                      if estimate.homography is not None else None)
                    raw = measure(estimate, matches, group[0], image,
                                  source_space="source", destination_space="destination")
                    decision = decide(raw, reliability_policy)
                    accepted = decision["decision"] == "RELIABLE" and estimate.homography is not None
                    if accepted:
                        transform = Homography(estimate.homography.inverse().matrix,
                                               f"frame:{local}", "frame:0")
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    decision = {"decision": "UNRELIABLE",
                                "reason_codes": ["PROCESSING_FAILED:" + type(exc).__name__]}
                    raw = {"failure_type": type(exc).__name__}
            transforms.append(transform)
            reliable.append(accepted)
            decisions.append(decision)
            diagnostics.append(raw)
            forward_matrices.append(forward_matrix)
        rendered = stabilize_static(group, transforms, reliable, reference_index=0,
                                    scene_ids=(scene_id,) * len(group))
        crop, lost = common_valid_crop(rendered)
        crops.append({"scene_id": scene_id, "reference_index": start,
                      "start_index": start, "end_index_exclusive": end,
                      "crop_xyxy": crop, "lost_fraction": lost,
                      "accepted_count": sum(reliable)})
        for local, (image, output) in enumerate(zip(group, rendered)):
            index = start + local
            duplicate = None if index == 0 else duplicate_evidence(images[index - 1], image)
            records.append({
                "index": index, "frame_id": frame_ids[index], "original_pts": float(pts[index]),
                "scene_id": scene_id, "reference_index": start,
                "reference_frame_id": frame_ids[start], "event_kinds": tuple(event_kinds[index]),
                "reference_changed": bool(index == start and start > 0),
                "transform_direction": "current_to_reference_direct",
                "duplicate_evidence": duplicate,
                "source_sha256": image_sha(image), "output_sha256": image_sha(output.image),
                "mask_source": ("INFERRED_TRANSLATION_COMPENSATED_MEDIAN" if moving_masks is not None
                                else "INFERENCE_FAILED" if mask_error else "NONE"),
                "mask_failure": mask_error, "analysis_mask_sha256": image_sha(masks[local]),
                "camera_translation_xy": None if camera_shifts is None else camera_shifts[local],
                "foreground_threshold": foreground_threshold if infer_foreground else None,
                "osd_roi": osd_roi, "osd_roi_source": osd_roi_source,
                "registration_diagnostics": diagnostics[local],
                "reliability": decisions[local], "action": output.action,
                "estimated_reference_to_current": forward_matrices[local],
                "transform_current_to_reference": None if output.transform is None else output.transform.matrix.tolist(),
                "valid_mask_sha256": image_sha(output.valid_mask),
                "valid_fraction": float(output.valid_mask.mean()),
            })
        rendered_all.extend(rendered)
        start = end
    return SequenceResult(events, scene_ids, tuple(rendered_all), tuple(records), tuple(crops))
