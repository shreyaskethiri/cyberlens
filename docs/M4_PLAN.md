# M4 Standalone Plan — Draft for Owner Approval

**DRAFT — NOT APPROVED.** The repository contains `PS-09 Detailed Solution for M4 Geometric Restoration.md`, including §14's eight-stage build plan and §13 validation criteria. A separate “Complete M4 Plan” and its P1–P10 acceptance table were not found in project files or reachable Git path history during this audit. This draft transcribes the eight available stages; it does not invent the missing P9/P10 scope. Owner must provide the authoritative plan or approve this draft before implementation.

## Scope boundary

Develop M4 in the isolated `m4_standalone` package. Do not import or modify legacy M4, M1, M2, M3, API, database, or plugins before standalone acceptance and explicit integration approval. Dataset-derived claims must account for Songdo annotation/oracle uncertainty. No GPU requirement is assumed.

## Available build stages (transcribed from detailed solution §14)

| Source stage | Work | Source priority | Dependencies/notes |
|---|---|---|---|
| P1 | Feature-based global motion (similarity or homography), reference registration, OSD masking | Must | Thresholds remain proposed in `M4_THRESHOLDS.md`. |
| P2 | Fixed-point `apply_transforms`, transform table, validity masks, M3 registration | Must | M3 registration is explicitly deferred until standalone acceptance; do not start integration in standalone P1. |
| P3 | Reliability checks and stabilization report | Must | Failure honesty requires `UNRELIABLE` and no warp when estimation is unusable. Numeric estimator cutoffs are unspecified. |
| P4 | Interlace detection and field separation, yadif/bwdif wrappers | Must | Preserve captured fields/lines; numeric comb threshold is unspecified. |
| P5 | Subject-locked stabilization and alignment API for M6 | Should | Numerical plate target is present in detailed solution but requires approval and data sufficient to measure it. |
| P6 | ECC fallback for low texture, smoothing for moving cameras | Should | Acceptance threshold and operating conditions are unspecified. |
| P7 | Lens undistortion with calibration records | Nice to have | Requires per-camera calibration; no calibration data supplied. |
| P8 | Rolling-shutter model, learned lead-tier stabilizers | Nice to have | Requires readout calibration/model evidence; not needed for prototype baseline unless approved. |
| P9 | **Not specified in available source** | Owner decision | Do not infer work package or acceptance target. |
| P10 | **Not specified in available source** | Owner decision | Do not infer work package or acceptance target. |

## Acceptance source

The available §13 criteria are transcribed in proposed form in `docs/M4_THRESHOLDS.md`. Every numerical or qualitative target remains **PROPOSED — OWNER APPROVAL PENDING**. The detailed source says the 0.05 px re-estimation tolerance is an example. Missing P1–P10 targets, data splits, statistical rules, and P9/P10 definitions must come from the owner.

## Required approval before P1

1. Supply the Complete M4 Plan or explicitly approve this source-limited draft and decide P9/P10.
2. Approve the M4 pixel-center convention and decide how Songdo annotation-origin uncertainty will be handled.
3. Approve threshold values, data splits, baselines, aggregation and uncertainty rules.
4. Approve the cooperative dataset output guard as sufficient, or arrange stronger read-only controls without agent-side ACL changes.
