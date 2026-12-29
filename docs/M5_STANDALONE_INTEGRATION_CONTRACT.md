# M5 Standalone → Integrated Platform Integration Contract

**Document Status:** Standalone Delivery Contract  
**Module:** M5 — Photometric Restoration (`m5_standalone/`)  
**Authority Classification in Standalone Mode:** `STANDALONE_DEVELOPMENT` (`m2_signature_present: false`)

---

## 1. Overview & Isolation Guarantees

`m5_standalone` operates independently without importing or mutating `m4_standalone/`, `cctv_forensics/`, or `forensic_workbench/`. Integration with upstream platform modules (**M1 Normalization**, **M2 Evidence Verification**, **M3 Job Orchestration**) and downstream modules (**M6 Super-Resolution**, **M7-M9 Analysis**, **M10 Reporting**) uses the typed facade `m5_standalone.integration.adapter.M5StandaloneAdapter`.

---

## 2. Input Contracts (`m5_standalone/integration/adapter.py`)

### 2.1 Single Frame Input — `M5FrameInput`

| Field | Type | Description |
| :--- | :--- | :--- |
| `frame` | `np.ndarray` | `uint8` (`0..255`), `uint16` (`10`/`12`/`16`-bit), or `float32` (`0.0..1.0`) in `BGR`, `RGB`, or `GRAY` |
| `frame_index` | `int` | Display-order frame index |
| `pts_us` | `Optional[int]` | Presentation timestamp in microseconds |
| `bit_depth` | `Optional[int]` | Explicit bit depth (`8`, `10`, `12`, `16`, `32`) |
| `color_space` | `Optional[str]` | `"BGR"`, `"RGB"`, or `"GRAY"` |
| `source_sha256` | `Optional[str]` | Upstream M1/M2 source SHA-256 verification digest |
| `roi` | `Optional[Tuple[int, int, int, int]]` | Optional crop rectangle `(x, y, w, h)` |
| `upstream_metadata` | `Dict[str, Any]` | Upstream M1–M4 contextual metadata passthrough |

### 2.2 Stream / File Input — `M5StreamInput`

| Field | Type | Description |
| :--- | :--- | :--- |
| `source_path` | `str` | Path to immutable source video (MP4 H.264/H.265 or MKV/AVI) |
| `case_id` | `Optional[str]` | Upstream M3 case identifier |
| `evidence_id` | `Optional[str]` | Upstream M2 evidence item identifier |
| `expected_source_sha256` | `Optional[str]` | Enforced pre-execution SHA-256 match against source file |
| `start_frame` | `int` | Start frame index (inclusive) |
| `end_frame` | `Optional[int]` | End frame index (inclusive; `None` = full stream) |
| `output_dir` | `Optional[str]` | Target directory for enhanced artifacts & manifests |
| `export_formats` | `List[str]` | Any combination of `["h264_mp4", "h265_mp4", "ffv1_mkv"]` |

### 2.3 Execution Config — `M5ExecutionConfig`

| Field | Type | Description |
| :--- | :--- | :--- |
| `recipe` | `PipelineRecipe` | Ordered sequence of `OperationStepSpec` steps + IR & LEAD controls |
| `runtime` | `Optional[str]` | Default runtime override (`"pytorch"`, `"onnxruntime"`, `"openvino"`) |
| `device` | `Optional[str]` | Target execution device (`"cpu"`, `"gpu"`, `"cuda"`, `"auto"`) |
| `enable_temporal_consistency` | `bool` | Cross-frame EMA exposure & WB stabilization with scene-cut resets |
| `seed` | `int` | Reproducibility seed recorded per step |

---

## 3. Output Contracts — `M5RestorationResult`

| Field | Type | Guarantee |
| :--- | :--- | :--- |
| `output_frame` | `Optional[np.ndarray]` | Matches input bit depth & shape unless explicitly exported as 8-bit viewing proxy |
| `output_video_path` | `Optional[str]` | Path to primary enhanced output container |
| `effective_tier` | `str` | `"evidentiary"` (classical D0 only) or `"lead"` (irreversible taint from any neural op) |
| `effective_determinism` | `str` | `"D0"` (bit-exact DSP) or `"D1"` (bounded neural execution) |
| `effective_provenance` | `str` | `"traditional_enhancement"` or `"neural_enhancement"` |
| `is_ir_input` | `bool` | `True` when 1-channel monochrome or near-zero chroma IR frame detected |
| `watermark_applied` | `bool` | `True` only when `watermark_lead_outputs=True` AND `effective_tier == "lead"` |
| `warnings` | `List[str]` | IR color skips, temporal stabilization actions, highlight clipping, halo overshoot |
| `step_provenance` | `List[M5OperationProvenance]` | Ordered audit trail per step (version, tier, params, param_source, runtime, SHA-256) |
| `manifest` | `Optional[Dict[str, Any]]` | `m5_standalone_provenance_v1` JSON (includes `source_unmodified`, `frame_ledger`, `artifacts`) |
| `metrics` | `Optional[Dict[str, Any]]` | Before/after photometric deltas + reference-gated PSNR/SSIM (`None` if no ground truth) |

---

## 4. Integration Wiring Points (Future M1–M4 → M5 → M6)

### 4.1 M1 & M2 Upstream Attachment
- Replace local `probe_video(source_path)` with verified `EvidenceReader` path and pass `expected_source_sha256` from M2 evidence manifest into `M5StreamInput.expected_source_sha256`.
- Forward M2 cryptographically sealed provenance root and RFC 3161 TSA token wrapper when moving out of `STANDALONE_DEVELOPMENT`.

### 4.2 M3 Queue & Execution Mounting
- Mount `M5StandaloneAdapter.enhance_video()` inside M3 isolated worker queue or mount `m5_standalone/api/app.py` routes under `/api/v1/m5/*` alongside existing workbench routes.
- Forward `M5ExecutionConfig.recipe.model_dump()` directly into M3 DAG node parameters (`traditional_enhancement` / `neural_enhancement`) preserving `D0`/`D1` taint rules cleanly.

### 4.3 M6 Downstream Super-Resolution Attachment
- M6 receives `M5RestorationResult.output_video_path` (preferring `"ffv1_mkv"` or 10-bit `"h265_mp4"` lossless/high-bit-depth archival export), inherits `effective_tier` and `effective_provenance`, and preserves noise/exposure normalization metadata prior to upscaling.
- Shared AI engine `m5_standalone.inference.manager.InferenceEngineManager` supports direct reuse by M6–M10 models (PyTorch, ONNX Runtime, OpenVINO, LRU residency cap, SHA-256 pinning, Hanning tiled inference).
