"""
M4: D1 Deterministic Motion & Homography Estimator.
Features:
- Single-threaded OpenCV enforcement (cv2.setNumThreads(1))
- Deterministic RNG seeding (cv2.setRNGSeed)
- Masking: Explicitly excludes On-Screen Display (OSD) and moving objects
- ECC subpixel refinement of reliable ORB/RANSAC transforms
- Phase-correlation translation fallback after feature/RANSAC failure
- Unreliable frame detection: low-feature and failed estimates use identity
- Scene segmentation and optional PTS duplicate/gap classification
- Outputs TransformTable with exact IEEE-754 hex encoding
"""

from typing import List, Optional, Tuple, Dict, Any
import cv2
import numpy as np
from cctv_forensics.m4_geometry.schemas import (
    TransformTable,
    TransformEntry,
    CameraLensModel,
    RollingShutterParams
)


class MotionEstimator:
    def __init__(
        self,
        seed: int = 42,
        min_inlier_ratio: float = 0.30,
        max_residual_rms: float = 3.0,
        max_features: int = 500,
        min_phase_response: float = 0.15,
        scene_cut_threshold: float = 0.55,
    ):
        self.seed = seed
        self.min_inlier_ratio = min_inlier_ratio
        self.max_residual_rms = max_residual_rms
        self.max_features = max_features
        self.min_phase_response = min_phase_response
        self.scene_cut_threshold = scene_cut_threshold

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame

    @staticmethod
    def _is_scene_cut(previous_gray: np.ndarray, current_gray: np.ndarray, threshold: float) -> bool:
        """Detect abrupt histogram/intensity changes when both frames contain texture."""
        if previous_gray.shape != current_gray.shape:
            return True
        # A nearly featureless night frame is an estimation failure, not enough
        # evidence by itself to start a new scene segment.
        if min(float(previous_gray.std()), float(current_gray.std())) < 8.0:
            return False
        mean_change = float(
            np.mean(cv2.absdiff(previous_gray, current_gray), dtype=np.float64) / 255.0
        )
        previous_hist = cv2.calcHist([previous_gray], [0], None, [32], [0, 256])
        current_hist = cv2.calcHist([current_gray], [0], None, [32], [0, 256])
        cv2.normalize(previous_hist, previous_hist)
        cv2.normalize(current_hist, current_hist)
        histogram_change = float(
            cv2.compareHist(previous_hist, current_hist, cv2.HISTCMP_BHATTACHARYYA)
        )
        return mean_change >= threshold or histogram_change >= 0.80

    def _phase_correlation_fallback(
        self,
        reference_gray: np.ndarray,
        current_gray: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[float]]:
        """Estimate a translation-only current-to-reference map from phase correlation."""
        if min(float(reference_gray.std()), float(current_gray.std())) < 8.0:
            return None, None
        try:
            shift_xy, response = cv2.phaseCorrelate(
                np.ascontiguousarray(reference_gray.astype(np.float32)),
                np.ascontiguousarray(current_gray.astype(np.float32)),
            )
            dx, dy = (float(shift_xy[0]), float(shift_xy[1]))
            response = float(response)
            if (
                not np.isfinite([dx, dy, response]).all()
                or response < self.min_phase_response
                or abs(dx) > current_gray.shape[1] * 0.25
                or abs(dy) > current_gray.shape[0] * 0.25
            ):
                return None, None
            # phaseCorrelate(reference, current) returns current's displacement
            # relative to reference; the stored transform maps current to reference.
            current_to_reference = np.array(
                [[1.0, 0.0, -dx], [0.0, 1.0, -dy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            return current_to_reference, response
        except cv2.error:
            return None, None

    @staticmethod
    def _ecc_refine_current_to_reference(
        ref_gray: np.ndarray,
        curr_gray: np.ndarray,
        current_to_reference: np.ndarray,
        current_mask: np.ndarray,
    ) -> np.ndarray:
        """Refine a feature estimate to subpixel alignment, retaining it on ECC failure.

        OpenCV ECC returns the inverse sampling map (reference raster to current
        raster), matching the ``WARP_INVERSE_MAP`` convention used by the M4
        resampler. Invert it before storing the current-to-reference transform.
        """
        try:
            initial_reference_to_current = np.linalg.inv(current_to_reference)
            template = np.ascontiguousarray(ref_gray.astype(np.float32) / 255.0)
            input_image = np.ascontiguousarray(curr_gray.astype(np.float32) / 255.0)
            warp = np.asarray(initial_reference_to_current, dtype=np.float32)
            correlation, refined_reference_to_current = cv2.findTransformECC(
                template,
                input_image,
                warp,
                cv2.MOTION_HOMOGRAPHY,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-6),
                current_mask,
                5,
            )
            if not np.isfinite(correlation) or correlation < 0.1:
                return current_to_reference
            refined = np.linalg.inv(refined_reference_to_current.astype(np.float64))
            if not np.all(np.isfinite(refined)) or abs(refined[2, 2]) < 1e-12:
                return current_to_reference
            refined /= refined[2, 2]
            if np.linalg.cond(refined[:2, :2]) > 1e4:
                return current_to_reference
            return refined
        except (cv2.error, np.linalg.LinAlgError, ValueError):
            return current_to_reference

    def estimate_transforms(
        self,
        frames: List[np.ndarray],
        ref_frame_index: int = 0,
        osd_mask: Optional[np.ndarray] = None,
        moving_object_masks: Optional[List[Optional[np.ndarray]]] = None,
        subject_masks: Optional[List[np.ndarray]] = None,
        lens_model: Optional[CameraLensModel] = None,
        rs_params: Optional[RollingShutterParams] = None,
        frame_pts_s: Optional[List[float]] = None,
        expected_frame_interval_s: Optional[float] = None,
        pts_gap_factor: float = 1.5,
    ) -> TransformTable:
        """
        Estimate camera motion across frames deterministically.
        OSD and moving objects are strictly masked out.
        frame_pts_s enables duplicate detection and starts a new segment on gaps
        larger than pts_gap_factor times the supplied or inferred frame interval.
        """
        if not frames:
            raise ValueError("Input frames list is empty")

        # Enforce deterministic OpenCV execution
        cv2.setNumThreads(1)
        cv2.setRNGSeed(self.seed)

        h, w = frames[0].shape[:2]
        if any(frame.shape[:2] != (h, w) for frame in frames):
            raise ValueError("All frames must have identical dimensions for motion estimation")
        if subject_masks is not None:
            if len(subject_masks) != len(frames):
                raise ValueError("subject_masks must contain one mask per frame")
            if any(mask.ndim != 2 or mask.shape != (h, w) for mask in subject_masks):
                raise ValueError("subject_masks must be 2D masks matching the frame dimensions")
        if not np.isfinite(pts_gap_factor) or pts_gap_factor <= 1.0:
            raise ValueError("pts_gap_factor must be finite and greater than 1")
        pts_values: Optional[np.ndarray]
        nominal_interval: Optional[float]
        if frame_pts_s is None:
            pts_values = None
            nominal_interval = None
        else:
            pts_values = np.asarray(frame_pts_s, dtype=np.float64)
            if len(pts_values) != len(frames) or not np.all(np.isfinite(pts_values)):
                raise ValueError("frame_pts_s must contain one finite timestamp per frame")
            if expected_frame_interval_s is not None:
                nominal_interval = float(expected_frame_interval_s)
                if not np.isfinite(nominal_interval) or nominal_interval <= 0:
                    raise ValueError("expected_frame_interval_s must be finite and positive")
            else:
                positive_deltas = np.diff(pts_values)
                positive_deltas = positive_deltas[positive_deltas > 1e-9]
                nominal_interval = (
                    float(np.median(positive_deltas)) if len(positive_deltas) else None
                )
        table = TransformTable(
            width=w,
            height=h,
            coordinate_system="pixel",
            lens_model=lens_model,
            rolling_shutter=rs_params
        )

        ref_idx = min(max(0, ref_frame_index), len(frames) - 1)
        orb = cv2.ORB_create(nfeatures=self.max_features)

        def gray_for(frame_index: int) -> np.ndarray:
            return self._to_gray(frames[frame_index])

        def mask_for(frame_index: int) -> np.ndarray:
            if subject_masks is None:
                mask = np.full((h, w), 255, dtype=np.uint8)
            else:
                mask = np.where(subject_masks[frame_index] > 0, 255, 0).astype(np.uint8)
            if osd_mask is not None:
                mask[osd_mask > 0] = 0
            if (
                moving_object_masks
                and frame_index < len(moving_object_masks)
                and moving_object_masks[frame_index] is not None
            ):
                mask[moving_object_masks[frame_index] > 0] = 0
            return mask

        def features_for(frame_index: int, gray: np.ndarray):
            return orb.detectAndCompute(gray, mask=mask_for(frame_index))

        ref_gray = gray_for(ref_idx)
        kp_ref, des_ref = features_for(ref_idx, ref_gray)
        segment_reference_index = ref_idx
        segment_id = 0
        previous_gray = gray_for(0)
        previous_pts = float(pts_values[0]) if pts_values is not None else None

        def append_entry(
            frame_index: int,
            matrix: np.ndarray,
            *,
            reliable: bool,
            fallback: bool,
            reason: Optional[str] = None,
            inliers_ratio: float = 1.0,
            residual_rms: float = 0.0,
            timing_status: str,
            segment_start_reason: Optional[str] = None,
            motion_source: Optional[str] = None,
            phase_response: Optional[float] = None,
        ) -> None:
            table.transforms.append(TransformEntry.from_matrix(
                frame_index=frame_index,
                mat=matrix,
                inliers_ratio=inliers_ratio,
                residual_rms=residual_rms,
                is_reliable=reliable,
                fallback_applied=fallback,
                fallback_reason=reason,
                source_pts_s=(float(pts_values[frame_index]) if pts_values is not None else None),
                timing_status=timing_status,
                segment_id=segment_id,
                segment_start_reason=segment_start_reason,
                motion_source=motion_source,
                phase_response=phase_response,
            ))

        identity = np.eye(3, dtype=np.float64)

        for i, frame in enumerate(frames):
            curr_gray = self._to_gray(frame)
            source_pts = float(pts_values[i]) if pts_values is not None else None
            timing_status = "NORMAL" if pts_values is not None else "PTS_UNAVAILABLE"
            duplicate_pts = False
            non_monotonic_pts = False
            pts_gap = False
            if pts_values is not None and i > 0 and previous_pts is not None:
                delta_pts = source_pts - previous_pts
                duplicate_pts = abs(delta_pts) <= 1e-9
                non_monotonic_pts = delta_pts < -1e-9
                pts_gap = (
                    not duplicate_pts
                    and not non_monotonic_pts
                    and nominal_interval is not None
                    and delta_pts > nominal_interval * pts_gap_factor
                )
                if duplicate_pts:
                    timing_status = "DUPLICATE_PTS"
                elif non_monotonic_pts:
                    timing_status = "NON_MONOTONIC_PTS"
                elif pts_gap:
                    timing_status = "PTS_GAP_NEW_SEGMENT"

            scene_cut = (
                i > 0
                and not duplicate_pts
                and not non_monotonic_pts
                and self._is_scene_cut(previous_gray, curr_gray, self.scene_cut_threshold)
            )
            if pts_gap or scene_cut:
                segment_id += 1
                segment_reference_index = i
                ref_gray = curr_gray
                kp_ref, des_ref = features_for(i, ref_gray)
                start_reason = "SCENE_CUT_AND_PTS_GAP" if pts_gap and scene_cut else (
                    "PTS_GAP" if pts_gap else "SCENE_CUT"
                )
                anchor_reliable = des_ref is not None and len(kp_ref) >= 4
                append_entry(
                    i,
                    identity,
                    reliable=anchor_reliable,
                    fallback=not anchor_reliable,
                    reason=(None if anchor_reliable else "SEGMENT_REFERENCE_INSUFFICIENT_FEATURES"),
                    inliers_ratio=(1.0 if anchor_reliable else 0.0),
                    residual_rms=(0.0 if anchor_reliable else 999.0),
                    timing_status=timing_status,
                    segment_start_reason=start_reason,
                    motion_source=("SEGMENT_REFERENCE" if anchor_reliable else "IDENTITY_FALLBACK"),
                )
                previous_gray = curr_gray
                previous_pts = source_pts
                continue

            if duplicate_pts or non_monotonic_pts:
                append_entry(
                    i,
                    identity,
                    reliable=False,
                    fallback=True,
                    reason=timing_status,
                    inliers_ratio=0.0,
                    residual_rms=999.0,
                    timing_status=timing_status,
                    motion_source="IDENTITY_FALLBACK",
                )
                previous_gray = curr_gray
                previous_pts = source_pts
                continue

            if i == segment_reference_index:
                anchor_reliable = des_ref is not None and len(kp_ref) >= 4
                append_entry(
                    i,
                    identity,
                    reliable=anchor_reliable,
                    fallback=not anchor_reliable,
                    reason=(None if anchor_reliable else "REFERENCE_INSUFFICIENT_FEATURES"),
                    inliers_ratio=(1.0 if anchor_reliable else 0.0),
                    residual_rms=(0.0 if anchor_reliable else 999.0),
                    timing_status=timing_status,
                    motion_source=("SEGMENT_REFERENCE" if anchor_reliable else "IDENTITY_FALLBACK"),
                )
                previous_gray = curr_gray
                previous_pts = source_pts
                continue

            if des_ref is None or len(kp_ref) < 4:
                append_entry(
                    i,
                    identity,
                    reliable=False,
                    fallback=True,
                    reason="REFERENCE_INSUFFICIENT_FEATURES",
                    inliers_ratio=0.0,
                    residual_rms=999.0,
                    timing_status=timing_status,
                    motion_source="IDENTITY_FALLBACK",
                )
                previous_gray = curr_gray
                previous_pts = source_pts
                continue

            curr_mask = mask_for(i)
            kp_curr, des_curr = orb.detectAndCompute(curr_gray, mask=curr_mask)

            if des_curr is None or len(kp_curr) < 4:
                append_entry(
                    i,
                    identity,
                    reliable=False,
                    fallback=True,
                    reason="INSUFFICIENT_FEATURES",
                    inliers_ratio=0.0,
                    residual_rms=999.0,
                    timing_status=timing_status,
                    motion_source="IDENTITY_FALLBACK",
                )
                previous_gray = curr_gray
                previous_pts = source_pts
                continue

            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = sorted(bf.match(des_curr, des_ref), key=lambda x: x.distance)[:100]

            if len(matches) < 4:
                phase_matrix, phase_response = self._phase_correlation_fallback(ref_gray, curr_gray)
                if phase_matrix is not None:
                    append_entry(
                        i,
                        phase_matrix,
                        reliable=True,
                        fallback=True,
                        reason="PHASE_CORRELATION",
                        inliers_ratio=0.0,
                        residual_rms=999.0,
                        timing_status=timing_status,
                        motion_source="PHASE_CORRELATION",
                        phase_response=phase_response,
                    )
                else:
                    append_entry(
                        i,
                        identity,
                        reliable=False,
                        fallback=True,
                        reason="INSUFFICIENT_MATCHES",
                        inliers_ratio=0.0,
                        residual_rms=999.0,
                        timing_status=timing_status,
                        motion_source="IDENTITY_FALLBACK",
                    )
                previous_gray = curr_gray
                previous_pts = source_pts
                continue

            src_pts = np.float32([kp_curr[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp_ref[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

            H, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransacReprojThreshold=self.max_residual_rms)

            if H is None or inliers is None:
                phase_matrix, phase_response = self._phase_correlation_fallback(ref_gray, curr_gray)
                if phase_matrix is not None:
                    append_entry(
                        i,
                        phase_matrix,
                        reliable=True,
                        fallback=True,
                        reason="PHASE_CORRELATION",
                        inliers_ratio=0.0,
                        residual_rms=999.0,
                        timing_status=timing_status,
                        motion_source="PHASE_CORRELATION",
                        phase_response=phase_response,
                    )
                else:
                    append_entry(
                        i,
                        identity,
                        reliable=False,
                        fallback=True,
                        reason="RANSAC_FAILED",
                        inliers_ratio=0.0,
                        residual_rms=999.0,
                        timing_status=timing_status,
                        motion_source="IDENTITY_FALLBACK",
                    )
                previous_gray = curr_gray
                previous_pts = source_pts
                continue

            inlier_count = int(np.sum(inliers))
            total_matches = len(matches)
            inlier_ratio = inlier_count / float(total_matches) if total_matches > 0 else 0.0

            # Compute RMS reprojection residual on inliers
            inlier_indices = np.where(inliers.ravel() == 1)[0]
            if len(inlier_indices) >= 4:
                in_src = src_pts[inlier_indices]
                in_dst = dst_pts[inlier_indices]
                # Map in_src through H
                mapped = cv2.perspectiveTransform(in_src, H)
                residuals = np.linalg.norm(mapped - in_dst, axis=2)
                rms_residual = float(np.sqrt(np.mean(residuals ** 2)))
            else:
                rms_residual = 999.0

            is_reliable = (inlier_ratio >= self.min_inlier_ratio) and (rms_residual <= self.max_residual_rms)

            if is_reliable:
                refined_H = self._ecc_refine_current_to_reference(
                    ref_gray, curr_gray, H, curr_mask
                )
                refined_mapped = cv2.perspectiveTransform(in_src, refined_H)
                refined_residuals = np.linalg.norm(refined_mapped - in_dst, axis=2)
                refined_rms = float(np.sqrt(np.mean(refined_residuals ** 2)))
                if refined_rms <= self.max_residual_rms:
                    H = refined_H
                    rms_residual = refined_rms
                else:
                    rms_residual = refined_rms
                    is_reliable = False

            if not is_reliable:
                # Apply fallback
                fallback_reason = []
                if inlier_ratio < self.min_inlier_ratio:
                    fallback_reason.append(f"INLIER_RATIO_TOO_LOW_{inlier_ratio:.2f}")
                if rms_residual > self.max_residual_rms:
                    fallback_reason.append(f"RMS_RESIDUAL_TOO_HIGH_{rms_residual:.2f}")
                reason_str = ";".join(fallback_reason)

                append_entry(
                    i,
                    identity,
                    reliable=False,
                    fallback=True,
                    reason=reason_str,
                    inliers_ratio=inlier_ratio,
                    residual_rms=rms_residual,
                    timing_status=timing_status,
                    motion_source="IDENTITY_FALLBACK",
                )
            else:
                append_entry(
                    i,
                    H,
                    reliable=True,
                    fallback=False,
                    inliers_ratio=inlier_ratio,
                    residual_rms=rms_residual,
                    timing_status=timing_status,
                    motion_source="ORB_RANSAC_ECC",
                )

            previous_gray = curr_gray
            previous_pts = source_pts

        return table

    def estimate_subject_locked_alignment(
        self,
        frames: List[np.ndarray],
        subject_masks: List[np.ndarray],
        ref_frame_index: int = 0,
        max_residual_rms: float = 1.0,
        frame_pts_s: Optional[List[float]] = None,
        expected_frame_interval_s: Optional[float] = None,
    ):
        """Return aligned subject frames for M6 and exclude unreliable/high-residual frames."""
        from cctv_forensics.m4_geometry.alignment import align_subject_sequence

        return align_subject_sequence(
            estimator=self,
            frames=frames,
            subject_masks=subject_masks,
            ref_frame_index=ref_frame_index,
            max_residual_rms=max_residual_rms,
            frame_pts_s=frame_pts_s,
            expected_frame_interval_s=expected_frame_interval_s,
        )

