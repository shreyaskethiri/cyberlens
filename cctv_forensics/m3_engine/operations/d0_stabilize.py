"""
M3: Stabilizer Operation - Planar Feature-Based Frame Alignment.
Determinism: D1 (Seed and Hardware Bounded).
Tier: Evidentiary.
Enforces single-threaded OpenCV execution and fixed RNG seeds.
Reclassified from D0 to D1 because floating-point affine estimation matrices
are subject to microarchitectural FMA differences with stated LSB tolerance (max delta <= 1).
"""

from typing import List, Dict, Any, Optional
import cv2
import numpy as np
from cctv_forensics.shared.types import DeterminismClass, OperationalTier
from cctv_forensics.m3_engine.operations.base import BaseOperation


class HomographyStabilizerOperation(BaseOperation):
    @property
    def name(self) -> str:
        return "homography_stabilize"

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def determinism_class(self) -> DeterminismClass:
        # Honest forensic classification: D1 (seed-bound, bounded floating-point tolerance)
        return DeterminismClass.D1

    @property
    def default_tier(self) -> OperationalTier:
        return OperationalTier.EVIDENTIARY

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Affine Translation & Rotation Compensation (ORB + RANSAC)",
            "formula": "I_stabilized(p) = I(A * p + t)",
            "assumptions": "Planar background motion dominant.",
            "determinism_guarantee": "D1: Fixed RNG seed, single-threaded execution; output reproducible within +/- 1 LSB.",
            "opencv_version": cv2.__version__
        }

    def validate_params(self, params: Dict[str, Any]) -> None:
        ref_index = params.get("ref_frame_index", 0)
        if not isinstance(ref_index, int) or ref_index < 0:
            raise ValueError("ref_frame_index must be non-negative integer")

    def execute(
        self,
        input_frames: List[np.ndarray],
        params: Dict[str, Any],
        seed: Optional[int] = None
    ) -> List[np.ndarray]:
        if not input_frames:
            return []

        # Enforce single-threaded deterministic OpenCV execution
        cv2.setNumThreads(1)
        active_seed = seed if seed is not None else 42
        cv2.setRNGSeed(active_seed)

        ref_idx = min(params.get("ref_frame_index", 0), len(input_frames) - 1)
        ref_frame = input_frames[ref_idx]
        ref_gray = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY)
        h, w = ref_frame.shape[:2]

        orb = cv2.ORB_create(nfeatures=500)
        kp_ref, des_ref = orb.detectAndCompute(ref_gray, None)

        output = []
        for idx, frame in enumerate(input_frames):
            if idx == ref_idx or des_ref is None or len(kp_ref) < 4:
                output.append(frame.copy())
                continue

            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            kp_curr, des_curr = orb.detectAndCompute(curr_gray, None)

            if des_curr is None or len(kp_curr) < 4:
                output.append(frame.copy())
                continue

            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des_curr, des_ref)
            matches = sorted(matches, key=lambda x: x.distance)[:50]

            if len(matches) < 4:
                output.append(frame.copy())
                continue

            src_pts = np.float32([kp_curr[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp_ref[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

            matrix, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=3.0)

            if matrix is None:
                output.append(frame.copy())
            else:
                warped = cv2.warpAffine(frame, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                output.append(warped)

        return output
