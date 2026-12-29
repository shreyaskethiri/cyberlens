# P4 reliability protocol v1

Date: 2026-11-25. Owner authorized P4 only and explicitly approved the missing
metric definitions in chat before final outcomes. P3 remains NO-GO. P5 is not
authorized. This document does not change the authoritative numerical baseline.

## Authoritative requirements and mapping

`docs/m4/M4_PLAN.md` and `docs/m4/M4_THRESHOLDS.md:34` prescribe
**frames marked reliable with error over 1px <1%**, and the mandatory rules
require identity baselines, frozen final code, disjoint tuning/final inputs and
at least 200 synthetic pairs per condition. P4.1–P4.8 are execution milestones,
not new plan gates. `PS-09 Detailed Solution for M4 Geometric Restoration.md:112`
also describes recorded inlier ratio, median reprojection residual, ECC
correlation and supporting-frame fraction; unreliable estimates must not warp
or enter fusion. This standalone phase records evidence and a NO_WARP action;
it does not implement platform/fusion integration. Registration fitting ECC is
not added: image correlation after the preserved transform is measured without
optimizing an alignment. It is explicitly labelled ZNCC, not a fitted ECC score.

| Requirement | Implementation/evidence target |
|---|---|
| False-reliable rate <1% | Independent four-corner RMS truth scorer and confusion matrix |
| Identity baseline per row | Same source pixel-center corners and exact known transform |
| Frozen final evaluation, no tuning on results | Exclusive attempt marker, source snapshot, protocol/policy hashes |
| At least 200 pairs per condition | 100 final seeds x two estimator modes per condition |
| Failure honesty / no guessed warp | Invalid/missing inputs UNRELIABLE, NO_WARP; explicit reason codes |
| Recorded internal/image/spatial evidence | P2 diagnostics plus independent photometric/ambiguity measurements |
| Deterministic reproducibility / forensic records | Strict canonical records, input hashes, replay recomputation |
| Safety / mutation checks | Synthetic malformed inputs, isolated mutant copies, output containment |

## Owner-approved metric definitions

- A produced estimate is correct iff known-ground-truth four-corner RMS <=1px.
  Corners are `(0,0),(W-1,0),(W-1,H-1),(0,H-1)` in M4 integer-center coordinates.
  Both H and truth map source -> destination. No reference fitted from matches
  or Songdo GCPs is used as truth.
- TR: correct and RELIABLE; FR: incorrect and RELIABLE; FU: correct and
  UNRELIABLE; TU: incorrect/unavailable and UNRELIABLE. Missing estimates remain
  in N and are separately counted; they have no fabricated numerical error.
- Official gate: FR/(TR+FR) strictly <0.01. No accepted estimates is NO-GO.
  FR/N and FR/(FR+TU) are additional reported rates, not the official denominator.
- False rejection FU/(TR+FU), accepted coverage (TR+FR)/N, precision and recall
  are reported. No numerical false-rejection/coverage gate is supplied, and none
  is invented. Reject-all must not pass the undefined conditional error gate.
- Report one-sided 95% Clopper–Pearson upper bounds as an IID reference and
  95% source-seed cluster-bootstrap intervals. No additional confidence-bound
  acceptance gate is imposed. These do not prove population performance on
  photographic/CCTV data; paired cases/conditions are clustered by source seed.

## Split and provenance

All sources are procedural, generated under a new P4 RNG namespace. No lawful
photographic source has been approved for this held-out population. No Songdo
or historical P2 images, transforms or scores enter calibration or evaluation.

- Development: logical seeds 1–10.
- Calibration: logical seeds 11–30.
- Final: mandated logical seeds 1001–1100.
- Diagnostic stress: logical seeds 3001–3010; never used to modify final policy.

Each condition uses a namespaced SeedSequence including the condition ID and
logical seed. Source hashes and logical seeds are checked disjoint across P4
partitions and against preserved P2 image-hash fields. Reusing approved seed
numbers across projects does not reuse the P2 source images; no P4 partition
shares its logical seeds with another. The two estimator modes for a case share
images within one partition and are explicitly paired; bootstrap at seed level.

Conditions: clean, near_identity, noise, JPEG, blur, illumination, partial_overlap,
repeated, moving_foreground, low_texture, extreme_motion, parallax.
Each final condition has 200 rows: an actual unchanged SIFT/ratio-.8/mutual/USAC
pipeline and a controlled coherent wrong-match estimate. Controlled injection
is labelled and is not claimed to occur naturally in SIFT. The test mixture is
constructed and not a deployment prevalence estimate. Moving foreground and
parallax cases have a known background-plane H plus a distinct layer; the
classifier never receives layer masks or truth. Low-texture/degenerate/missing
inputs stay in denominators. No result-dependent exclusions.

## Reliability evidence and calibration

Keep P2 operational checks unchanged and separately labelled. Add no-ground-
truth image evidence: normalized intensity correlation after the supplied H,
spatial tile support, valid geometric overlap, source texture, autocorrelation
ambiguity, symmetric match residuals and inverse round-trip diagnostics. A
coherent wrong match set cannot be certified from its own inliers; the image
checks are independent of that set but still cannot prove semantic correctness.

Freeze a finite calibration grid before generating outcomes: correlation floor
{0.75,0.90,0.97}, tile-support floor {0.50,0.75}, overlap floor {0.25,0.50},
autocorrelation ceiling {0.85,0.98}. These are candidate engineering controls,
not official acceptance thresholds. Prefer policies with zero calibration FR,
positive accepted coverage and maximal correct acceptance; break ties by the
fixed grid order. If none qualifies, P4.5 is NO-GO and final acceptance is blocked.
Report all calibration candidates and trade-offs. Freeze chosen policy and
actual executable sources before the first held-out run. No SIFT or matching
parameter changes and no ORB fallback.

## Failure taxonomy and limitations

Explicit categories cover insufficient features, degeneracy, repeated texture,
moving foreground, partial overlap, blur, noise/JPEG, illumination, near identity,
wrong high-inlier homographies, poor background agreement, unstable projective
domains and deceptive support counts. Reject nonfinite/missing/inconsistent
diagnostics and coordinate labels. Raw diagnostics and class/action remain
separate. Serialized decisions must be independently recomputable; hashes alone
do not authenticate a truth claim. Ground truth is used only by the scorer after
classification, never to choose per-case transforms or accept/reject a case.

Historical P3 failures define near-identity categories only. They are not a
tuning, calibration or final population, are not rerun/relabelled, and remain
P3 failures even if their GCP errors happen to be below the separate P4 1px limit.

## Execution and recovery

All ordinary execution uses Normal PowerShell (non-administrator), the existing
`.venv-fixes` Python, bounded small synthetic images and report-only outputs.
Exclusive creation, path/reparse checks, protocol/input/source digests and
bounded record sizes are mandatory. Preserve failed/partial runs and the first
attempt marker. Resume may verify and reuse completed rows under the identical
frozen source/policy/input hashes; it must not recompute completed/unfavourable
rows. An invalid partial record blocks recovery rather than being dropped.
No protected-data or infrastructure operations. Mutation tests use isolated
temporary source copies. Report every untested guarantee and absent real-world
coverage. Passing P4 never changes P3's NO-GO and does not authorize P5.
