# M4 P10 Windows-only reproducibility protocol — draft v1

Date: 2026-12-02 (Asia/Calcutta). This is an **additional Windows prototype protocol** authorized by the owner. It does not amend or satisfy the approved P10 requirement in `docs/m4/M4_THRESHOLDS.md` for identical Windows/Linux reference-renderer hashes. That cross-platform gate remains unresolved.

## Frozen environment for the first Windows run

- Windows 11 `10.0.26300`, AMD64; Python 3.12.9 from `.venv-fixes`.
- NumPy 2.2.4, OpenCV 5.0.0, SciPy 1.17.1, scikit-image 0.26.0, pytest 9.0.2 (queried from the current virtual environment on this date).
- FFmpeg and FFprobe 9.0.1 full build from the existing WinGet package. SHA-256 of the dereferenced executable bytes: FFmpeg `57c56e369d5b4873b4d93fc1a1d833cb7cd8bc9325c14b05c34ce60b22842d8a`; FFprobe `afe05347caaabe479b3c4eae71992b6ec1e11c57266a1d665deb0f9fe9847208`. The WinGet links themselves report zero length; these hashes were computed by reading through the links.

Record the exact Git HEAD, dirty-file hashes, CPU model and operating-system build at each execution. A changed source or binary digest creates a **new protocol version**; do not compare unlike builds as if they were the same frozen environment.

## Determinism contract

1. Use the approved integer pixel-centre coordinates and forward source-to-destination homographies. Serialize finite float64 values canonically using `m4_standalone.replay`; reject NaN/Inf, unsupported types and invalid matrices.
2. Fix NumPy/OpenCV random seeds, set OpenCV threads to one for estimator tests, and record every operation parameter. No wall-clock timestamps, random filenames, unordered dictionaries or machine paths enter hashed replay records.
3. The deterministic `m4_standalone.renderer` reference path is the pixel oracle. Hash image bytes, validity-mask bytes and canonical replay bytes separately with SHA-256. Record shape, dtype, byte order, border policy and transform direction with each hash.
4. For MP4 H.264/H.265 input tests, first hash the original container. Decode with the pinned FFmpeg binary and record codec, pixel format, bit depth, frame count and PTS. Hash decoded frame bytes separately from container bytes. Do not assume different decoder builds yield identical pixels without comparison.
5. Run each case in two fresh Python processes, then repeat after restarting the calling shell. A Windows-only D0 result requires exact equality of the canonical records, reference-rendered output bytes and validity masks for the *same frozen case and build*. A mismatch is a failure with both artifacts retained for diagnosis.
6. Preserve the first run, all failed attempts and their hashes. Do not tune parameters or replace a failed case after seeing the result. Any altered case list requires a new version and reason.

## Minimum case families and independent checks

- Geometry/replay: identity, translation, rotation, affine and well-conditioned projective transforms; half-pixel resize remains a separate operation.
- Rendering: grayscale and RGB, integer-centre borders, invalid horizon and out-of-bounds masks, uint8 rounding/clipping.
- Synthetic generator: fixed seeds from the approved P1 case contract; compare source, destination, mask, homography and metadata hashes.
- Media path: at least one H.264 and one H.265 MP4 from a qualified source; compare source hashes before/after and require correct frame count/order/PTS handling. Original video is never overwritten.

The existing fresh-process tests in `tests/m4_standalone/test_replay.py`, `test_renderer.py` and `test_synthetic.py` supply development checks. This draft is not a claim that the full media-path or original Windows/Linux P10 gate has run. Before a formal Windows-only result, freeze input digests and create a signed or independently held run manifest, then archive per-case outputs and an independent scorer log.

Development replay on 2026-12-02: two fresh Python processes produced identical hashes for the existing 4×5 RGB translation case. Rendered-image SHA-256 was `e5d57703246b4d6df2083d894b2e57cae819ee7c2ba2356f95caf9b64c92296b`; validity-mask SHA-256 was `d0f2e23a986ea92103aa17ea5e6ff2ebe9baadafabb2aa95ee28e8e70df803ca`. Evidence is in `reports/m4_standalone/P10_WINDOWS_REPLAY_v1.json`. This is a same-host Windows development check only.
