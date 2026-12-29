"""Landmark-Guided Similarity / Affine Alignment, Validity Masks, and Inverse Transforms for M9."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
import cv2
import numpy as np

from m9_standalone.core.types import FaceGeometryRecord, FaceLandmarks5Pt

# Standard 512x512 FFHQ/GFPGAN/CodeFormer canonical 5-point anchor coordinates
# Ordered: [right_eye (viewer's left), left_eye (viewer's right), nose, right_mouth, left_mouth]
CANONICAL_5PT_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)


def extract_raw_face_crop(
    frame: np.ndarray,
    bbox_xyxy: Sequence[float],
    margin_ratio: float = 0.25,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Extract untouched unaligned face crop with configurable margins cleanly clamped to source bounds."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw = max(4.0, x2 - x1)
    bh = max(4.0, y2 - y1)
    pad_x = bw * float(margin_ratio)
    pad_y = bh * float(margin_ratio)
    ix1 = max(0, int(np.floor(x1 - pad_x)))
    iy1 = max(0, int(np.floor(y1 - pad_y)))
    ix2 = min(w, int(np.ceil(x2 + pad_x)))
    iy2 = min(h, int(np.ceil(y2 + pad_y)))
    if ix2 <= ix1 or iy2 <= iy1:
        return np.zeros((0, 0, frame.shape[2] if frame.ndim == 3 else 1), dtype=frame.dtype), (0, 0, 0, 0)
    return frame[iy1:iy2, ix1:ix2].copy(), (ix1, iy1, ix2, iy2)


def align_face_crop_5pt(
    frame: np.ndarray,
    bbox_xyxy: Sequence[float],
    landmarks: Optional[FaceLandmarks5Pt] = None,
    *,
    aligned_size: int = 512,
    margin_ratio: float = 0.25,
    interpolation: str = "bicubic",
    enable_alignment: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, FaceGeometryRecord]:
    """Align face ROI into `[aligned_size, aligned_size]` with binary validity mask and inverse matrix.

    Returns `(unaligned_raw_crop, aligned_img, validity_mask_u8, FaceGeometryRecord)`.
    """
    raw_crop, (ex1, ey1, ex2, ey2) = extract_raw_face_crop(frame, bbox_xyxy, margin_ratio=margin_ratio)
    raw_wh = (raw_crop.shape[1], raw_crop.shape[0]) if raw_crop.size > 0 else (0, 0)
    sz = int(aligned_size)
    interp_map = {
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
        "lanczos4": cv2.INTER_LANCZOS4,
    }
    flag = interp_map.get(interpolation.lower(), cv2.INTER_CUBIC)

    if raw_crop.size == 0 or raw_wh[0] < 6 or raw_wh[1] < 6:
        empty = np.zeros((sz, sz, 3), dtype=frame.dtype)
        mask = np.zeros((sz, sz), dtype=np.uint8)
        return raw_crop, empty, mask, FaceGeometryRecord(
            applied_alignment=False,
            alignment_method="bypassed",
            bypass_reason="EMPTY_OR_MICROSCOPIC_CROP",
            source_bbox_xyxy=[float(v) for v in bbox_xyxy],
            expanded_bbox_xyxy=[float(ex1), float(ey1), float(ex2), float(ey2)],
            interpolation=interpolation,
            original_crop_wh=raw_wh,
            aligned_wh=(sz, sz),
            margin_ratio=margin_ratio,
            validity_coverage=0.0,
        )

    if enable_alignment and landmarks is not None and landmarks.accepted:
        src_pts = np.array(
            [
                landmarks.right_eye,
                landmarks.left_eye,
                landmarks.nose_tip,
                landmarks.mouth_right,
                landmarks.mouth_left,
            ],
            dtype=np.float32,
        )
        dst_pts = CANONICAL_5PT_512 * (float(sz) / 512.0)
        M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
        if M is not None:
            inv_M = cv2.invertAffineTransform(M)
            warped = cv2.warpAffine(frame, M, (sz, sz), flags=flag, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            ones = np.full(frame.shape[:2], 255, dtype=np.uint8)
            valid_mask = cv2.warpAffine(ones, M, (sz, sz), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid_mask = ((valid_mask > 127).astype(np.uint8)) * 255
            cov = float((valid_mask > 0).mean())
            return raw_crop, warped, valid_mask, FaceGeometryRecord(
                applied_alignment=True,
                alignment_method="5pt_similarity",
                source_bbox_xyxy=[float(v) for v in bbox_xyxy],
                expanded_bbox_xyxy=[float(ex1), float(ey1), float(ex2), float(ey2)],
                transform_matrix_2x3=[[round(float(v), 6) for v in row] for row in M.tolist()],
                inverse_matrix_2x3=[[round(float(v), 6) for v in row] for row in inv_M.tolist()],
                interpolation=interpolation,
                original_crop_wh=raw_wh,
                aligned_wh=(sz, sz),
                margin_ratio=margin_ratio,
                validity_coverage=round(cov, 4),
            )

    # Fallback: Aspect-ratio preserved pad + scale inside `sz x sz` (never synthesizes missing parts!)
    rw, rh = raw_wh
    scale = min(sz / max(1.0, float(rw)), sz / max(1.0, float(rh)))
    nw, nh = max(1, int(round(rw * scale))), max(1, int(round(rh * scale)))
    dx = (sz - nw) // 2
    dy = (sz - nh) // 2
    resized = cv2.resize(raw_crop, (nw, nh), interpolation=flag)
    canvas = np.zeros((sz, sz, raw_crop.shape[2] if raw_crop.ndim == 3 else 1), dtype=raw_crop.dtype)
    if canvas.ndim == 3 and resized.ndim == 2:
        resized = resized[:, :, None]
    canvas[dy : dy + nh, dx : dx + nw] = resized
    mask = np.zeros((sz, sz), dtype=np.uint8)
    mask[dy : dy + nh, dx : dx + nw] = 255
    M = np.array([[scale, 0.0, dx - ex1 * scale], [0.0, scale, dy - ey1 * scale]], dtype=np.float64)
    inv_M = cv2.invertAffineTransform(M)
    return raw_crop, canvas, mask, FaceGeometryRecord(
        applied_alignment=False,
        alignment_method="bbox_aspect_crop",
        bypass_reason="NO_RELIABLE_5PT_LANDMARKS" if enable_alignment else "ALIGNMENT_DISABLED_BY_CONFIG",
        source_bbox_xyxy=[float(v) for v in bbox_xyxy],
        expanded_bbox_xyxy=[float(ex1), float(ey1), float(ex2), float(ey2)],
        transform_matrix_2x3=[[round(float(v), 6) for v in row] for row in M.tolist()],
        inverse_matrix_2x3=[[round(float(v), 6) for v in row] for row in inv_M.tolist()],
        interpolation=interpolation,
        original_crop_wh=raw_wh,
        aligned_wh=(sz, sz),
        margin_ratio=margin_ratio,
        validity_coverage=round(float((mask > 0).mean()), 4),
    )
