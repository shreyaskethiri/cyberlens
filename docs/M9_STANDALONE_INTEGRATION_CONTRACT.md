# M9 Standalone Integration Contract (`m9_standalone`)

**Module:** `M9_FACIAL_REGION_ENHANCEMENT_AND_RESTORATION` (`STANDALONE_DEVELOPMENT`)  
**Scope:** Facial-region detection, landmark-guided alignment, source quality & information assessment, conservative photometric/detail restoration, multi-frame reconstruction, generative LEAD restoration (`GFPGAN`, `CodeFormer`), temporal consistency & uncertainty comparison.  
**Strict Exclusions:** Zero facial identity recognition, zero gallery/watch-list matching, zero biometric embeddings (`ArcFace` explicitly excluded), zero demographic/attribute inference.  
**Target Upstream Sources:** `M1`, `M2`, `M3`, `M4`, `M5`, `M6`, `M7` (all optional — M9 executes 100% standalone)  
**Target Downstream Consumers:** `M11 Validation`, `M12 Reporting`, `M13 Workbench`  
**Service Port (Standalone):** `8779` (`http://127.0.0.1:8779/`)

---

## 1. Python Integration Facade (`M9StandaloneAdapter`)

```python
from m9_standalone.integration import (
    M9StandaloneAdapter,
    M9RestorationConfig,
    M9FaceInput,
    M9StreamInput,
    M9FaceResult,
)
```

### 1.1 Capability Discovery (`adapter.get_capabilities()`)
- `module`: `"M9_FACIAL_REGION_ENHANCEMENT_AND_RESTORATION"`
- `mode`: `"STANDALONE_DEVELOPMENT"`
- `detectors`: `["yunet_2023mar", "scrfd_500m_bn", "manual_only"]`
- `neural_restorers`: `["gfpgan_v1_4", "codeformer"]` + delegated `M5` / `M6` operations
- `biometric_identity_enabled`: `False` (hard safeguard)
- `accepts_upstream`: `["M1", "M2", "M3", "M4", "M5", "M6", "M7"]`
- `produces_for`: `["M11_VALIDATION", "M12_REPORTING", "M13_WORKBENCH"]`

### 1.2 Input Contracts
- **`M9FaceInput`**: `frame`, `crop_bgr`, `burst_frames`, `frame_index`, `pts_us`, `bit_depth`, `color_space`, `manual_bbox_xyxy`, `manual_landmarks_5pt`, `m4_transforms`, `m7_person_track_id`, `source_sha256`, `source_artifact_tier`.
- **`M9RestorationConfig`**: detector settings (`detector_id`, `detector_runtime`, `detector_conf`, `input_size`), geometry (`enable_alignment`, `crop_margin_ratio`, `interpolation`), restoration mode (`conservative` [default] | `ai_lead` | `compare_all`), classical photometric/detail ops, CodeFormer `fidelity_weight` (`[0.0, 0.25, 0.5, 0.75, 1.0]`), GFPGAN `blend_weight`, `enable_multiframe_fusion`, `enable_temporal_smoothing`, `runtime`, `device`.

### 1.3 Output Contract (`M9FaceResult`)
Preserves separate immutable provenance & classification across every stage:
- `observation_id`, `local_face_track_id` (recording-local geometry ID only — never biometric identity)
- `detection`: bounding box, source frame ID, PTS timestamp, model ID & SHA-256, `proposal_source` (`yunet_2023mar` | `scrfd_500m_bn` | `manual_roi`), limitations
- `landmarks`: 5-point coordinates (`left_eye`, `right_eye`, `nose`, `left_mouth`, `right_mouth`), `reliability_score`, `accepted`, `rejection_reason`
- `geometry`: unaligned original crop reference, similarity/affine matrix `2x3` + inverse `2x3`, validity mask coverage, alignment dimensions
- `quality`: source pixel resolution, Laplacian sharpness, blur severity, exposure, dynamic range, SNR/noise sigma, compression artifacts, clipping, occlusion, `insufficient_source_detail: bool`
- `candidates`: Top-N candidate frames with accept/reject explanations & operator group confirmation flags
- `alternatives`: itemized dictionary (`original_crop`, `aligned_crop`, `conventional_crop`, `neural_general_crop`, `gfpgan_crop`, `codeformer_w05_crop`, `codeformer_w10_crop`, `multiframe_crop`) each storing explicit classification tier (`ORIGINAL_OBSERVATION` | `CONVENTIONAL_DERIVATIVE` | `MULTIFRAME_RECONSTRUCTION` | `AI_ASSISTED_LEAD_DERIVATIVE`), warnings, watermarks, dimensions, pixel/edge/colour/forward-residual comparisons
- `uncertainty_analysis`: explicit explanation + residual & inter-model divergence metrics
- `temporal_consistency`: luminance/colour/texture/landmark stability, flicker score, scene resets
- `manifest` & `artifacts`.
