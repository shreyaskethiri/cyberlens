# M4 Thresholds and Evaluation Rules — v1.1

**Authoritative acceptance baseline:** `docs/m4/M4_THRESHOLDS.md` (this file).
**Plan:** `docs/m4/M4_PLAN.md`.
**Version history:** The initial approved v1 baseline is preserved verbatim at `docs/m4/archive/M4_THRESHOLDS_v1.md` (SHA-256 `6014e452cf8fe8361c78a2355416d4244b59cd1df1b6969adeead90a56f03ae1`). All numeric thresholds and evaluation rules from v1 are retained unchanged below.
**Owner detector-scope decision:** The owner selected SIFT as the primary detector after reviewing the held-out P2.5 results. This is a retrospective scope decision, not an originally pre-registered rule. Recorded in this audit on 2026-11-24; no approver identity or signature is asserted.

## Retrospective detector-scope policy

The P2 gate applies to the primary detector (SIFT). Other detectors are reported, not accepted for evidentiary use until they pass the same gates on a new held-out seed set.

This v1.1 policy addition changes no numerical threshold. SIFT is the primary acceptance detector under the retrospective owner-approved scope. ORB remains diagnostic and is not accepted for evidentiary use unless it passes the same unchanged gates on a separate held-out seed set.

## Mandatory evaluation rules

1. **Tuning/final split:** tuning uses Songdo `*_tuning` directories and synthetic seeds 1–100. Final evaluation uses all other Songdo directories and synthetic seeds 1001–1100.
2. **Freeze:** freeze thresholds and code version before the final set; run the final set once per version. A rerun requires a new version and a recorded reason.
3. **Identity baseline:** every result row includes the identity baseline.
4. **Synthetic metric:** four-corner error is RMS of the four corner displacement errors in pixels. Report median, 95th percentile, and failure rate (pair error over 1 px). Use at least 200 pairs per condition.
5. **Songdo metric:** per-pair ground-plane-only GCP transfer error in pixels; GCPs must never be used by the estimator. Report median, RMSE, and maximum. Report both pixel conventions (offset 0.0 and 0.5); convention uncertainty is their difference. Bin by identity-baseline error: `<1 px`, `1–5 px`, `5–20 px`, `>20 px`. Report bins with fewer than 10 pairs but do not gate on them.
6. **Songdo failure:** a pair fails when its RMSE is above the identity baseline **or** above 2 px.
7. **Dataset integrity:** verify every dataset file against the full SHA-256 inventory before every run. For Songdo, `verify_dataset_for_run(songdo_root)` now selects `reports/m4_standalone/songdo_sha256_inventory.json` and fails closed if it is absent or any path, size, or digest differs. The inventory is a point-in-time local baseline, not independently authenticated provenance.

## Authoritative P1–P10 thresholds

| Phase | Metric | Threshold (transcribed verbatim in meaning) | Required measurement context |
|---|---|---|---|
| P1 | Round-trip error | `<0.01 px` | Report identity baseline in every result row. |
| P1 | Replay hashes | Identical in two fresh processes | Freeze code version and record the run/version. |
| P2 | Synthetic error, clean | Median `<0.1 px` | Four-corner RMS; at least 200 pairs per condition; report median, p95 and failure rate. |
| P2 | Synthetic error, noisy/JPEG | Median `<0.3 px` | Same synthetic metric and pair-count rule. |
| P2 | Failures | `<2%`, always better than identity | Failure rate uses pair error over 1 px; identity baseline per row. |
| P3 | Songdo GCP error | Better than identity in every gated bin; median `<=2 x max(noise floor, convention uncertainty)`; failure rate `<2%` | Ground-plane GCPs only, never estimator inputs; report median/RMSE/max; both 0.0 and 0.5 offset conventions; exclude bins under 10 from gating but report them. |
| P4 | Frames marked reliable with error over 1 px | `<1%` | Report identity baseline for each result row. |
| P5 | Duplicate, gap, scene-cut precision and recall | Each `>=0.98` | Report identity baseline in every result row. |
| P6 | Per-frame corner error | `<0.3 px` | Report identity baseline in every result row. |
| P6 | Jitter reduction | `>=80%` | Report identity baseline in every result row. |
| P7 | Field separation | Exact equality with source rows | Report identity baseline in every result row. |
| P7 | Comb detector AUC | `>0.99` | Report identity baseline in every result row. |
| P8 | Sub-pixel alignment RMS | `<0.1 px` on suitable footage (condition stated) | Suitability criteria must be recorded with the evaluated footage; do not generalize beyond it. |
| P9 | Lens / rolling-shutter round trip | `<0.5 px` with exact parameters | Preserve and report the exact parameters. |
| P10 | Reference renderer hashes across Windows and Linux | Identical | Compare the same versioned reference-renderer inputs/outputs across both platforms. |

## Implementation mapping and gaps

This phase numbering and its acceptance rows supersede the older source-limited mapping in the root-level draft `docs/M4_PLAN.md`. The draft had mapped detailed-solution build stages to P1–P8 and described P9/P10 as unspecified; that mapping is now stale for acceptance purposes. It is retained in place and was not deleted.

The plan's two pixel conventions are offset 0.0 and 0.5. M4's proposed native convention (integer coordinates at pixel centers) remains documented in `docs/M4_P0_CONVENTIONS.md`; for Songdo analysis both prescribed offsets must be evaluated, and their metric difference reported as convention uncertainty. This does not resolve Songdo's native annotation convention.

`verify_dataset_for_run()` now defaults to the complete external Songdo inventory for a root ending in `data/songdo`; it checks exact file-set equality, sizes, and SHA-256 values. The inventory is stored outside the dataset, includes all 21,797 files, and excludes no paths. Songdo-dependent M4 benchmark callbacks must be invoked through `m4_standalone.benchmark_runner.run_songdo_benchmark()`, which performs this full preflight before entering the callback and fails closed on any mismatch. The inventory records the local state observed on 2026-11-23 and is not independent publisher provenance. This is an application sequencing control, not OS-level write protection or race resistance.

## Approval and version-control notes

The authoritative plan says changes require written owner approval and a new version number. The plan is v1 and its approval is recorded as owner-confirmed on 2026-11-23; no name/signature is recorded. Do not change thresholds or run the final acceptance set until the code version is frozen.

Owner confirmation received 2026-11-23: plan and baseline approved. The approver name/signature remains intentionally unspecified. Any threshold/code changes require written owner approval and a new version number. Dataset write protection and Songdo coordinate-origin uncertainty are separate P0 decisions and are listed in the P0 report.

