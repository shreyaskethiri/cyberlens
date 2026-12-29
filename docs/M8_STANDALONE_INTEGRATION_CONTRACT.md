# M8 Standalone Integration Contract (`m8_standalone`)

**Module:** `M8_AUTOMATIC_LICENSE_PLATE_RECOGNITION` (`STANDALONE_DEVELOPMENT`)  
**Target Upstream Sources:** `M1`, `M2`, `M3`, `M4`, `M5`, `M6`, `M7` (all optional — M8 executes fully standalone)  
**Target Downstream Consumers:** `M11 Trust & Validation`, `M12 Reporting`, `M13 Workbench`  
**Service Port (Standalone):** `8778` (`http://127.0.0.1:8778/`)

---

## 1. Boundary & Forensic Principles

`m8_standalone/` runs independently with zero mandatory imports from unfinished platform components:
- When `m7_standalone`, `m5_standalone`, or `m6_standalone` are present, M8 can consume M7 vehicle track/ROI proposals, M5 photometric enhancement ops, and M6 detail restoration/multi-frame SR via their typed standalone adapters while falling back cleanly to standalone operation if omitted.
- **No Registration Owner Lookup / PII:** Keeps vehicle-to-plate association strictly local to the supplied recording and optional authorized mock/pluggable `VehicleLookup` protocol (explicitly disallowed from external un-authorized PII calls).
- **Truthful Uncertainty & Grammar Separation:** Raw unconstrained OCR logits/reads (`unconstrained_text`), character margins (`top1_prob - top2_prob`), unknown-character placeholders (`?`), `UNREADABLE` state, `grammar_influence` (`differs_from_unconstrained`, `changed_positions`), and operator manual revisions are ALWAYS stored separately and never silently overwritten.
- **LEAD Classification Propagation:** Any candidate reading derived from neural restoration or neural super-resolution retains `LEAD` classification and cannot be presented as un-altered source evidence.

---

## 2. Python Integration Facade (`M8StandaloneAdapter`)

```python
from m8_standalone.integration import (
    M8StandaloneAdapter,
    M8RecognitionConfig,
    M8PlateInput,
    M8StreamInput,
    M8PlateResult,
)
```

### 2.1 Capability Discovery (`adapter.get_capabilities()`)
- `module`: `"M8_AUTOMATIC_LICENSE_PLATE_RECOGNITION"`
- `mode`: `"STANDALONE_DEVELOPMENT"`
- `plate_detectors`: `["yolov9_t384_plate", "plate_rtdetr"]`
- `ocr_engines`: `["ppocr_v4_rec", "parseq_tiny", "parseq_base", "tesseract_classic"]`
- `accepts_upstream`: `["M1", "M2", "M3", "M4", "M5", "M6", "M7"]`
- `produces_for`: `["M11_VALIDATION", "M12_REPORTING", "M13_WORKBENCH"]`

### 2.2 Output Contract (`M8PlateResult`)
- `plate_observation_id: str`
- `local_plate_track_id: Optional[str]`
- `associated_m7_vehicle_track_id: Optional[str]`
- `status: str` (`"READ_CONFIDENT_CANDIDATE"`, `"READ_PARTIAL"`, `"READ_AMBIGUOUS"`, `"NON_STANDARD"`, `"UNREADABLE"`, `"NO_PLATE_DETECTED"`)
- `source_artifact_sha256: str`
- `frame_indices_used: List[int]`
- `timestamps_us: List[Optional[int]]`
- `bounding_boxes: List[List[float]]`
- `rectification`: `corners_px`, `homography_3x3`, `interpolation`, `layout_type` (`"single_line"` / `"double_line"`), `output_size_wh`, `applied: bool`, `bypass_reason: Optional[str]`
- `crops`: references to preserved `original_crop`, `rectified_crop`, `conventional_enhanced_crop`, `ai_restored_crop`, `multiframe_fused_crop`
- `candidates: List[PlateHypothesis]` — `text`, `raw_score`, `calibrated_confidence`, `per_char_confidence`, `per_char_margin`, `top2_alternatives`, `unknown_positions`, `grammar_matched`, `format_type`
- `partial_pattern: str` (e.g. `TN09??4?21`)
- `unconstrained_read: Dict[str, Any]`
- `grammar_influence: Dict[str, Any]`
- `engine_comparison: Dict[str, Any]` (multi-engine outputs + disagreement flags)
- `route_comparison: Dict[str, Any]` (`original_crop` vs `rectified` vs `conventional` vs `ai_lead` vs `multiframe_fused`)
- `uncertainty_summary: Dict[str, Any]`
- `classification`: `effective_tier` (`"evidentiary"` / `"lead"`), `determinism_class`, `provenance_class`, `m6_consistency_verdict`, `human_confirmation_required: True`
- `provenance`: model IDs, model SHA-256 checksums, recipes, contributor table, rejection reasons, operator review log.
