# P2.3/P2.4 Registration and Reliability Policy

Status: implementation policy for standalone M4. The operational defaults in
this document are proposed engineering gates; they are not approved final
acceptance thresholds and must not be reported as P2 accuracy results.

## P2.3 estimator contract

`m4_standalone.registration.estimate_homography()` consumes a `MATCHED`
`MatchResult` whose metadata declares the approved
`m4_integer_pixel_centers_y_down_v1` coordinate convention and
`source_to_destination` direction. It estimates a forward
`H_src_to_dst` mapping from source `(x,y)` pixel centers to destination `(x,y)`
pixel centers. Its inlier mask and residual vector preserve the original
`MatchResult.matches` tuple order.

The default estimator is OpenCV RANSAC with a `3.0 px` reprojection threshold,
`0.995` confidence, and `2000` maximum iterations. These are estimator
operating parameters, not the approved P2 evaluation tolerances. USAC is also
available through `cv2.UsacParams`; its method settings and random-generator
state are recorded in result diagnostics. A seed is supported for USAC. A seed
for legacy RANSAC is rejected because this implementation does not mutate
process-global OpenCV RNG state. Unseeded RANSAC is not promised to be
bit-reproducible across calls or builds.

At least four geometrically usable correspondences are required. Duplicate
feature indices are malformed and fail explicitly. Exact duplicate source or
destination coordinates from otherwise distinct detector features are
deterministically filtered before estimation: matches are ranked by descriptor
distance, then source index, destination index and original tuple position;
the greedy pass retains only pairs with unique source and destination
coordinates. The result mask and residual vector remain aligned to the original
match tuple; filtered rows have a false inlier bit and infinite residual. The
diagnostics record retained original indices and the number filtered. If fewer
than four usable correspondences remain, estimation fails explicitly. Collinear
source/destination sets, malformed masks, singular or non-finite models,
invalid inlier projections, and masks inconsistent with recomputed forward
residuals also fail. Failure results have no homography; an identity transform
is never substituted.

## P2.4 reliability decision contract

`m4_standalone.registration_quality.assess_registration()` returns either
`RELIABLE` or `UNRELIABLE` and a list of failure codes. `RELIABLE` means only
that the estimate passed configured algorithmic support, residual, spatial
coverage, transform-conditioning, and finite-domain checks. It does not mean
that the transform is accurate against ground truth or meets P2 acceptance.

The current proposed defaults are:

| Operational gate | Default | Meaning |
|---|---:|---|
| Minimum inlier support | 8 | Minimum number of correspondences supporting the model. |
| Minimum inlier ratio | 0.25 | Inliers divided by estimator-eligible matches after deterministic exact-coordinate deduplication. |
| Minimum spatial coverage | 0.01 | Inlier convex-hull area divided by the image's closed pixel-center rectangle area, checked independently in source and destination. |
| Maximum inlier RMSE | 3.0 px | Recomputed forward reprojection RMSE over inliers. |
| Maximum matrix condition number | `1e12` | Numerical warning gate on the normalized homography matrix. |

These values are adjustable through `ReliabilityConfig`; they are explicitly
tagged in result diagnostics as
`proposed_operational_heuristics_not_approved_acceptance_thresholds`. They
must be reviewed/frozen before the P2.5 evaluation run. They do not alter the
approved P2 thresholds in `docs/m4/M4_THRESHOLDS.md` (clean median four-corner
RMS `<0.1 px`, noisy/JPEG median `<0.3 px`, failure rate `<2%` and better than
identity, with at least 200 pairs per condition).

Reliability rejects estimator failures, insufficient inliers, low inlier
ratio, poor source or destination coverage, inconsistent/non-finite residual
data, excessive configured RMSE/condition, or a projective horizon crossing
either image domain. It reports all detected failure codes rather than
silently selecting a fallback transform.

## Limitations

Descriptor matching and RANSAC/USAC are not semantic verification. Repetitive
patterns may yield a geometrically self-consistent but incorrect model; broad
coverage and inlier checks cannot prove ground-truth correctness. P2.5 must use
independent synthetic ground truth and the identity baseline to assess actual
accuracy. No P4 reliability-precision requirement is changed or claimed here.


## P2.5 detector scope (retrospective owner decision)

The owner approved SIFT as the primary detector after reviewing the held-out results. This decision was not part of the original pre-registration. SIFT is evaluated against the unchanged P2 thresholds. ORB remains diagnostic only and must not be substituted for SIFT; ORB can be accepted only after meeting the same thresholds on a separate held-out seed set. See `docs/m4/M4_THRESHOLDS.md` v1.1. Synthetic results do not establish legal admissibility or accuracy on arbitrary real CCTV.

The P2 gate applies to the primary detector (SIFT). Other detectors are reported, not accepted for evidentiary use until they pass the same gates on a new held-out seed set.

### P2.5 status under the retrospective detector scope

- **SIFT: PASS — PRIMARY DETECTOR UNDER RETROSPECTIVELY APPROVED SCOPE.** It meets the unchanged P2.5 primary-detector gates in the preserved held-out ledger.
- **ORB: NOT ACCEPTED — CLEAN AND NOISY GATES FAILED.** ORB remains diagnostic/optional and must not be silently substituted for SIFT.
- ORB may be considered for acceptance only after passing the same unchanged gates on a separate held-out seed set.
- **P2.6: PENDING OWNER APPROVAL.**

The scope decision is retrospective and was made after the owner reviewed the P2.5 held-out results. It must not be represented as pre-registered.

