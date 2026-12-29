# M6 Standalone Integration Contract (`m6_standalone`)

**Module:** `M6_DETAIL_RESTORATION` (`STANDALONE_DEVELOPMENT`)
**Target Downstream Integration:** PS-09 Platform (`M1–M4 -> M5 -> M6 -> M8 / M12 Workbench`)

---

## 1. Boundary & Independence Guarantee

`m6_standalone` is strictly self-contained inside `Z:\CCTV ANALYSIS PROJECT\m6_standalone`.
During standalone development:
- No core files in `m4_standalone/`, `m5_standalone/`, `cctv_forensics/`, or `forensic_workbench/` were modified.
- `m6_standalone` reads `Restormer` / `load_state_dict_clean` / tile box helpers read-only from `m5_standalone`, and operates independently on its own FastAPI backend port (`8776`) and optional Vite dev port (`5176`).

---

## 2. Python Integration Facade (`M6StandaloneAdapter`)

Import path:
```python
from m6_standalone.integration import (
    M6StandaloneAdapter,
    M6FrameInput,
    M6StreamInput,
    M6ExecutionConfig,
    M6RestorationResult,
)
```

### 2.1 Capability Discovery
`adapter.get_capabilities()` reports:
- `module`: `"M6_DETAIL_RESTORATION"`
- `mode`: `"STANDALONE_DEVELOPMENT"`
- `operations_count`: `30` (20 deterministic `D0` Evidentiary operations + 10 `D1`/`D2` Lead AI operations)
- `ai_models_count`: `10`
- `tiers_supported`: `["evidentiary", "lead"]`
- `determinism_classes`: `["D0", "D1", "D2"]`
- `accepts_upstream`: `["M1", "M2", "M4", "M5"]`
- `produces_for`: `["M8_REPORTING", "M12_WORKBENCH"]`

### 2.2 Frame / Multi-Frame Input Contract (`M6FrameInput`)
- `frame: np.ndarray` — `uint8` or native 10/12/16-bit `uint16` (BGR/GRAY), supplied directly from M1 decode or M5 photometrically restored output.
- `frame_index: int`, `pts_us: Optional[int]` — display-order frame index and presentation timestamp preserved from M1/M2.
- `bit_depth: Optional[int]`, `color_space: Optional[str]` — `"BGR"`, `"RGB"`, or `"GRAY"`.
- `roi: Optional[tuple[int, int, int, int]]` — `(x, y, w, h)` region crop for localized plate/face/sign restoration.
- `neighbor_frames: Optional[List[np.ndarray]]`, `center_index: int` — scene-continuous frame window for multi-frame fusion, subpixel MAP SR, or `BasicVSR++`.
- `scene_ids: Optional[List[int]]` — hard scene-cut boundary identifiers preventing cross-shot blending.
- **M4 Upstream Consumption:**
  - `m4_transforms: Optional[List[Optional[Dict[str, Any]]]]` — accepts `matrix_2x3`, `homography_3x3`, or `dx`/`dy` (or `tx`/`ty`) subpixel registration shifts directly instead of recomputing motion.
  - `m4_validity_masks: Optional[List[Optional[np.ndarray]]]` — pixelwise static/unoccluded validity masks `[0..1]` applied to multi-frame fusion weights.
  - `m4_reliability_score: Optional[float]` — upstream motion confidence score stored in provenance.

### 2.3 Video Stream Contract (`M6StreamInput`)
- `source_path: str`, `output_dir: str`
- `case_id`, `evidence_id`, `start_frame`, `end_frame`, `roi`
- `export_formats: List[str]` — supports `h264_mp4`, `h265_mp4` (8-bit or 10-bit `yuv420p10le`), `ffv1_mkv` (lossless `bgr0`/`gbrp16le`), and `png_sequence`.
- `upstream_context: Optional[Dict[int, M6Context]]` — per-frame M1/M4/M5 context propagation.

### 2.4 Restoration Output Contract (`M6RestorationResult`)
- `output_frame`: Restored `np.ndarray` (scaled `1x` / `2x` / `3x` / `4x` as configured).
- `output_width`, `output_height`, `scale_factor`
- `effective_tier`: `"evidentiary"` or `"lead"` (automatically escalated if any step is Lead).
- `effective_determinism`: `"D0"`, `"D1"`, or `"D2"`.
- `effective_provenance`: `"traditional_restoration"`, `"multiframe_observation_fusion"`, `"neural_restoration"`, or `"generative_sr_lead"`.
- `watermark_applied`: `bool` (`LEAD ONLY - NOT PRIMARY EVIDENCE (M6)` stamped on LEAD derivatives when enabled).
- `step_provenance`: Per-step operation version, parameter source (`auto_estimated`, `operator_set`, `external_m4_m7`, `default`), PSF parameters, runtime/device, and execution timing.
- `consistency`: Forward observation check verdict (`CONSISTENT`, `INCONSISTENT`, `POSSIBLE_HALLUCINATION`, `INSUFFICIENT_INFORMATION`, `NOT_EVALUATED`), residual RMS, tolerance bound, lag-1 residual autocorrelation, and ambiguity warning (`8` vs `B`).
- `contributors`: Multi-frame contributor table (`frame_index`, `accepted`, `rejection_reason`, `registration_method`, `subpixel_shift_xy`, `registration_residual`, `sharpness_score`, `fusion_weight`).
- `manifest` & `artifacts`: Complete `manifest.json`, streaming `frame_ledger.jsonl`, and hashed video/image outputs.

---

## 3. Forensic Guardrails Across Boundaries

1. **No Evidentiary Contamination:** Single-image neural deblurring (`Restormer`, `OpenCV NAFNet`), JPEG-CAR (`SwinIR-CAR`), single-image SR (`SwinIR-S`, `RealESRNet`, `Real-ESRGAN`), and temporal AI VSR (`BasicVSR++`) are strictly classified `tier="lead"`. Only deterministic spatial/frequency DSP filters, deconvolution, compression cleanup, classical upscaling, and observation-grounded multi-frame fusion/MAP-SR may run under `tier="evidentiary"`.
2. **Forward Observation Verification (`y_k = D * B_k * M_k * x + n_k`):** Restored frames can be re-degraded back to raw observation space to catch unphysical kernel divergence or fabricated generative details. Consistent forward projection is necessary, not sufficient (distinct characters such as `8` vs `B` can blur similarly).
3. **Hard Insufficiency Gates:** When fewer than 2 compatible same-scene frames exist or zero subpixel diversity is detected across duplicate observations, multi-frame MAP SR returns `INSUFFICIENT_INFORMATION` instead of claiming super-resolution gain.
4. **Source Immutability:** `compute_file_sha256` verifies source input hashes before and after video jobs.
