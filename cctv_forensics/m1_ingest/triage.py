"""
M1: Video Quality Triage & Assessment.
Calculates objective metrics:
- Blur: Laplacian variance
- Brightness and Contrast: Luminance distribution
- IR Detection: Chrominance saturation variance
- Noise Level: High-frequency residual variance
"""

import cv2
import numpy as np
from typing import Dict, Any


class QualityTriage:
    @staticmethod
    def evaluate_frame(frame_bgr: np.ndarray) -> Dict[str, Any]:
        """Evaluate quality metrics for a single video frame."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Blur via Laplacian variance
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        blur_score = float(laplacian.var())
        is_blurred = blur_score < 100.0

        # 2. Brightness & Contrast
        mean_brightness = float(np.mean(gray))
        contrast_std = float(np.std(gray))
        is_low_light = mean_brightness < 40.0
        is_washed_out = mean_brightness > 215.0

        # 3. IR (Infrared) Detection
        # In IR night-vision, R, G, B channels are nearly identical (saturation near 0)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        mean_saturation = float(np.mean(saturation))
        is_ir_mode = mean_saturation < 12.0

        # 4. Noise estimation via median filter difference
        denoised = cv2.medianBlur(gray, 3)
        noise_residual = np.abs(gray.astype(np.float32) - denoised.astype(np.float32))
        noise_level = float(np.mean(noise_residual))

        return {
            "blur_laplacian_var": blur_score,
            "is_blurred": is_blurred,
            "mean_brightness": mean_brightness,
            "contrast_std": contrast_std,
            "is_low_light": is_low_light,
            "is_washed_out": is_washed_out,
            "mean_saturation": mean_saturation,
            "is_ir_mode": is_ir_mode,
            "noise_level": noise_level
        }

