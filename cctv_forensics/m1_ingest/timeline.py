"""
M1: Timeline Calibration, Drift Analysis & Clock-Jump Segmentation.
Features:
- OSD timestamp extraction via Tesseract OCR and regex
- Single-point offset with explicit uncertainty estimate and source documentation
- Two-point clock drift estimation (drift rate in PPM, linear time correction function)
- Clock-jump segmentation (detecting DVR reboots or manual time jumps > threshold)
"""

import re
import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, Optional, List, Tuple
import cv2
import numpy as np

try:
    import pytesseract
    PYTESSERACT_AVAILABLE = True
except ImportError:
    PYTESSERACT_AVAILABLE = False


IST = timezone(timedelta(hours=5, minutes=30))
logger = logging.getLogger(__name__)


class TimelineCalibrator:
    @staticmethod
    def parse_timestamp_string(ts_str: str) -> Optional[datetime]:
        """Parse standard CCTV OSD format: YYYY-MM-DD HH:MM:SS or DD/MM/YYYY HH:MM:SS."""
        patterns = [
            r"(\d{4})[-/](\d{2})[-/](\d{2})\s+(\d{2}):(\d{2}):(\d{2})",
            r"(\d{2})[-/](\d{2})[-/](\d{4})\s+(\d{2}):(\d{2}):(\d{2})",
        ]
        for pat in patterns:
            m = re.search(pat, ts_str)
            if m:
                g = list(map(int, m.groups()))
                if len(str(g[0])) == 4:
                    return datetime(g[0], g[1], g[2], g[3], g[4], g[5], tzinfo=IST)
                else:
                    return datetime(g[2], g[1], g[0], g[3], g[4], g[5], tzinfo=IST)
        return None

    @classmethod
    def extract_osd_timestamp_ocr(
        cls,
        frame_bgr: np.ndarray,
        osd_region: str = "top"
    ) -> Optional[datetime]:
        """Extract burned-in OSD timestamp from frame crop using Tesseract OCR."""
        if not PYTESSERACT_AVAILABLE or frame_bgr is None:
            return None

        h, w = frame_bgr.shape[:2]
        crop = frame_bgr[0:int(h * 0.18), :] if osd_region == "top" else frame_bgr[int(h * 0.82):h, :]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)

        try:
            ocr_text = pytesseract.image_to_string(thresh, config="--psm 6")
            parsed = cls.parse_timestamp_string(ocr_text)
            if parsed:
                return parsed
        except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError, OSError) as exc:
            logger.warning("OCR on thresholded OSD crop failed; retrying grayscale crop: %s", exc)

        try:
            ocr_text = pytesseract.image_to_string(gray, config="--psm 6")
            return cls.parse_timestamp_string(ocr_text)
        except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError, OSError) as exc:
            logger.warning("OCR on grayscale OSD crop failed: %s", exc)
            return None

    @staticmethod
    def calculate_clock_offset(
        reference_time_iso: str,
        osd_time_iso: str,
        osd_resolution_seconds: float,
        reference_reading_uncertainty_seconds: float,
        shutter_exposure_seconds: float,
        uncertainty_source: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Calculate clock offset Delta_T = T_ref - T_osd.
        Derives uncertainty using Root-Sum-Square (RSS) across physical error sources:
        - OSD timestamp quantization: +/- (osd_resolution / 2) seconds (e.g. +/- 0.5s for 1s OSD)
        - Operator/reference clock reading error (e.g. +/- 0.05s)
        - Optical shutter exposure interval (e.g. +/- 0.02s)
        """
        t_ref = datetime.fromisoformat(reference_time_iso)
        t_osd = datetime.fromisoformat(osd_time_iso)
        delta_seconds = (t_ref - t_osd).total_seconds()

        if osd_resolution_seconds < 0 or reference_reading_uncertainty_seconds < 0 or shutter_exposure_seconds < 0:
            raise ValueError("Uncertainty components must be non-negative")
        sigma_osd = osd_resolution_seconds / 2.0
        sigma_ref = reference_reading_uncertainty_seconds
        sigma_shutter = shutter_exposure_seconds
        sigma_total = (sigma_osd**2 + sigma_ref**2 + sigma_shutter**2)**0.5

        source_desc = uncertainty_source or (
            f"Derived via RSS: OSD resolution quantization (+/-{sigma_osd:.3f}s) + "
            f"reference clock reading uncertainty (+/-{sigma_ref:.3f}s) + "
            f"camera shutter exposure (+/-{sigma_shutter:.3f}s)"
        )

        return {
            "reference_time_utc": t_ref.astimezone(timezone.utc).isoformat(),
            "reference_time_ist": t_ref.astimezone(IST).isoformat(),
            "osd_time_utc": t_osd.astimezone(timezone.utc).isoformat(),
            "osd_time_ist": t_osd.astimezone(IST).isoformat(),
            "offset_seconds": delta_seconds,
            "uncertainty_seconds": sigma_total,
            "uncertainty_ms": sigma_total * 1000.0,
            "uncertainty_estimate_ms": sigma_total * 1000.0,
            "uncertainty_source": source_desc,
            "uncertainty_components": {
                "osd_quantization_seconds": sigma_osd,
                "reference_reading_seconds": sigma_ref,
                "shutter_exposure_seconds": sigma_shutter,
                "combination_method": "Root-Sum-Square: sqrt(osd_quant^2 + ref_reading^2 + shutter^2)"
            },
            "bounds_seconds": [delta_seconds - sigma_total, delta_seconds + sigma_total],
            "is_exact": False,
            "formula": "T_calibrated = T_osd + offset_seconds"
        }

    @staticmethod
    def calculate_two_point_drift(
        point1: Dict[str, str],
        point2: Dict[str, str],
        point1_uncertainty_seconds: float,
        point2_uncertainty_seconds: float
    ) -> Dict[str, Any]:
        """
        Compute clock drift across two observation points:
        point1: {'osd_time': iso_str, 'ref_time': iso_str}
        point2: {'osd_time': iso_str, 'ref_time': iso_str}
        Combines point uncertainties to compute drift rate uncertainty in PPM.
        """
        t_osd1 = datetime.fromisoformat(point1["osd_time"])
        t_ref1 = datetime.fromisoformat(point1["ref_time"])
        t_osd2 = datetime.fromisoformat(point2["osd_time"])
        t_ref2 = datetime.fromisoformat(point2["ref_time"])

        delta_osd = (t_osd2 - t_osd1).total_seconds()
        delta_ref = (t_ref2 - t_ref1).total_seconds()

        if delta_osd <= 0:
            raise ValueError("Observation point 2 must occur after observation point 1")
        if point1_uncertainty_seconds < 0 or point2_uncertainty_seconds < 0:
            raise ValueError("Observation uncertainty components must be non-negative")

        offset1 = (t_ref1 - t_osd1).total_seconds()
        offset2 = (t_ref2 - t_osd2).total_seconds()
        drift_seconds = offset2 - offset1

        # Drift rate in Parts Per Million (PPM)
        drift_rate_ppm = ((delta_ref - delta_osd) / delta_osd) * 1_000_000

        # Propagate uncertainty to drift and drift rate (PPM)
        sigma_drift_seconds = (point1_uncertainty_seconds**2 + point2_uncertainty_seconds**2)**0.5
        sigma_drift_ppm = (sigma_drift_seconds / delta_osd) * 1_000_000

        return {
            "elapsed_osd_seconds": delta_osd,
            "elapsed_ref_seconds": delta_ref,
            "initial_offset_seconds": offset1,
            "final_offset_seconds": offset2,
            "drift_seconds": drift_seconds,
            "drift_uncertainty_seconds": sigma_drift_seconds,
            "drift_ppm": drift_rate_ppm,
            "drift_rate_ppm": drift_rate_ppm,
            "drift_ppm_uncertainty": sigma_drift_ppm,
            "drift_seconds_per_hour": (drift_rate_ppm / 1_000_000) * 3600,
            "formula": "T_corrected(t) = T_osd + offset_initial + (drift_rate * elapsed)"
        }

    @staticmethod
    def segment_clock_jumps(
        frame_timestamps: List[Dict[str, Any]],
        jump_threshold_seconds: float = 1.0,
        max_jump_seconds: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Detect sudden non-linear clock jumps (> threshold or backwards jumps)
        and segment the timeline into continuous intervals.
        """
        if not frame_timestamps:
            return []

        threshold = max_jump_seconds if max_jump_seconds is not None else jump_threshold_seconds

        def get_f_idx(item):
            return item.get("frame_index", item.get("frame_idx", 0))

        def get_iso(item):
            return item.get("osd_time_iso", item.get("timestamp_iso", ""))

        segments = []
        current_segment_frames = [frame_timestamps[0]]
        current_jump = 0.0
        current_reason = None

        for i in range(1, len(frame_timestamps)):
            prev_t = datetime.fromisoformat(get_iso(frame_timestamps[i - 1]))
            curr_t = datetime.fromisoformat(get_iso(frame_timestamps[i]))
            delta = (curr_t - prev_t).total_seconds()

            if delta < 0 or delta > threshold:
                prev_frame_idx = get_f_idx(current_segment_frames[-1])
                segments.append({
                    "segment_id": len(segments) + 1,
                    "start_frame": get_f_idx(current_segment_frames[0]),
                    "end_frame": prev_frame_idx,
                    "frame_count": len(current_segment_frames),
                    "start_time_iso": get_iso(current_segment_frames[0]),
                    "end_time_iso": get_iso(current_segment_frames[-1]),
                    "jump_seconds": current_jump,
                    "jump_reason": current_reason
                })
                current_segment_frames = [frame_timestamps[i]]
                current_jump = delta
                current_reason = f"Jump detected between frame {prev_frame_idx} and {get_f_idx(frame_timestamps[i])} (delta={delta:.3f}s)"
            else:
                current_segment_frames.append(frame_timestamps[i])

        if current_segment_frames:
            segments.append({
                "segment_id": len(segments) + 1,
                "start_frame": get_f_idx(current_segment_frames[0]),
                "end_frame": get_f_idx(current_segment_frames[-1]),
                "frame_count": len(current_segment_frames),
                "start_time_iso": get_iso(current_segment_frames[0]),
                "end_time_iso": get_iso(current_segment_frames[-1]),
                "jump_seconds": current_jump,
                "jump_reason": current_reason
            })

        return segments
