# M7 Standalone Integration Contract (`m7_standalone`)

**Module:** `M7_OBJECT_DETECTION_AND_TRACKING` (`STANDALONE_DEVELOPMENT`)  
**Target Downstream Consumers:** `M6 Detail Restoration`, `M8 ALPR`, `M9 Face`, `M10 Re-ID`, `M11 Validation`, `M12 Reporting`, `M13 Workbench`  
**Service Port (Standalone):** `8777` (`http://127.0.0.1:8777/`)

---

## 1. Isolation & Safety Guarantees

`m7_standalone/` operates independently without mutating `cctv_forensics/`, `m4_standalone/`, `m5_standalone/`, `m6_standalone/`, `m8_standalone/`, or `forensic_workbench/`.
- Does **not** implement biometric identification, facial recognition, cross-camera identity re-identification, or personal owner lookup.
- All track IDs (`track_id`) are strictly recording-local and job-local.
- Every model carries a verified SHA-256 checksum and licence record; tampered weights refuse to load.
- Predicted Kalman locations (`is_predicted=True`) are stored and serialized separately from actual observed detections (`is_predicted=False`).
- Detections run exclusively on enhanced inputs vs original inputs are flagged (`ENHANCEMENT_ONLY` vs `CONFIRMED_IN_BOTH` vs `ORIGINAL_ONLY`) and AI-derived detections inherit `LEAD` taint classification.

---

## 2. Python Integration Facade (`M7StandaloneAdapter`)

```python
from m7_standalone.integration import (
    M7StandaloneAdapter,
    M7DetectionConfig,
    M7FrameInput,
    M7StreamInput,
    M7AnalysisResult,
)
```

### 2.1 Capability Discovery (`adapter.get_capabilities()`)
- `module`: `"M7_OBJECT_DETECTION_AND_TRACKING"`
- `mode`: `"STANDALONE_DEVELOPMENT"`
- `models`: `["yolox_nano", "yolox_s", "rtmdet_ins_tiny", "ssdlite320_mobilenet_v3"]`
- `trackers`: `["bytetrack", "botsort"]`
- `motion_detectors`: `["frame_diff", "mog2", "knn"]`
- `optical_flow_methods`: `["lucas_kanade", "farneback"]`
- `accepts_upstream`: `["M1", "M2", "M3", "M4", "M5", "M6"]`
- `produces_for`: `["M6_DETAIL_RESTORATION", "M8_ALPR", "M9_FACE", "M10_REID", "M11_VALIDATION", "M12_REPORTING"]`

### 2.2 Frame & Video Input Contracts
- **`M7FrameInput`**: `frame: np.ndarray`, `frame_index: int`, `pts_us: Optional[int]`, `bit_depth: Optional[int]`, `color_space: Optional[str]`, `rois: Optional[List[RegionConfig]]`, `source_artifact_tier: str = "evidentiary"`, `m4_stabilization_transform: Optional[Dict[str, Any]]`, `source_sha256: Optional[str]`.
- **`M7StreamInput`**: `source_path: str`, `output_dir: str`, `case_id`, `evidence_id`, `expected_source_sha256`, `start_frame: int = 0`, `end_frame: Optional[int] = None`, `sample_stride: int = 1`, `comparison_source_path: Optional[str]`, `m4_transforms_by_frame: Optional[Dict[int, Dict[str, Any]]]`, `export_formats: List[str]`.
- **`M7DetectionConfig`**: `model_id`, `runtime`, `device`, `conf_threshold`, `nms_iou_threshold`, `input_size`, `enable_segmentation`, `enable_tiling`, `tile_size`, `tile_overlap`, `multi_scale`, `classes_filter`, `tracker_type`, `motion_method`, `flow_method`, `regions`, `counting_lines`, `top_k_best_frames`.

### 2.3 Output Schemas (`M7AnalysisResult`)
- `detections: List[DetectionRecord]` — `detection_id`, `frame_index`, `pts_us`, `class_id`, `class_name`, `bbox_xyxy`, `raw_score`, `model_id`, `model_sha256`, `inference_resolution`, `coordinate_space`, `mask_polygon`, `mask_rle_ref`, `quality_metrics`, `source_classification`, `enhancement_status`, `warnings`.
- `tracks: List[TrackRecord]` — local `track_id`, `class_name`, `status`, `start_frame`, `end_frame`, `duration_frames`, `observed_count`, `predicted_count`, `avg_velocity_px_per_frame`, `observations` (each flagging `is_predicted: bool`), `best_frames: List[BestFrameCandidate]`, `rejected_observations`, `association_warnings`, `provenance`.
- `motion_regions: List[MotionRegionRecord]` — explicitly typed `UNCLASSIFIED_MOTION_REGION`.
- `events: List[RegionEventRecord]` — `ENTER`, `EXIT`, `LINE_CROSS_AB`, `LINE_CROSS_BA` with frame/timestamp refs.
- `manifest` & `artifacts` — `m7_standalone_provenance_v1` JSON + `frame_ledger.jsonl` + CSV/JSON + optional annotated MP4.
