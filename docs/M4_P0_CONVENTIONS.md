# M4 Standalone Coordinate and Dataset Conventions

**Status:** M4 integer pixel-center convention approved by the owner on 2026-11-23. No approver name or signature was supplied. Songdo-native subpixel conventions remain undocumented. No stabilization algorithm is implemented here.

## M4 pixel-coordinate convention

M4 uses a continuous image coordinate system in which integer coordinates identify pixel centers: the center of the top-left pixel is `(x,y)=(0,0)`, x increases rightward, and y increases downward. Pixel centers span `0..W-1` and `0..H-1`. A point is an `(x,y)` column-vector in homogeneous coordinates.

The convention is explicit for M4. Songdo/LabelMe annotations were not proven to use the same half-pixel convention; their exact pixel-center/edge origin remains unknown. Do not silently add or remove a half pixel when importing them. The approved evaluation protocol compares offsets 0.0 and 0.5 and reports their difference as convention uncertainty.

### Resizing and coordinate conversion

For a resize by factors `sx, sy`, use center-aligned scaling:

```text
x' = sx * (x + 0.5) - 0.5
y' = sy * (y + 0.5) - 0.5
S(sx,sy) = [[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0,0,1]]
```

This preserves pixel-cell boundaries. In particular, a 2x resize maps the original top-left center `(0,0)` to `(0.5,0.5)`, not `(0,0)`.

If an external transform uses edge-origin coordinates where pixel `(0,0)` has center `(0.5,0.5)`, conversion between center and edge coordinate tuples is a translation by `(+0.5,+0.5)` from center to edge and `(-0.5,-0.5)` from edge to center. For homogeneous transforms, if `Csrc` and `Cdst` map the source and destination conventions into the target convention, convert using:

```text
H_target = Cdst * H_source * inverse(Csrc)
```

Do not apply this conversion unless the external convention is known.

### Homography direction and rendering

M4 stores `H_src_to_dst`, a forward transform mapping source pixel-center coordinates to destination pixel-center coordinates: `p_dst ~ H_src_to_dst * p_src`. A backward sampler rendering the destination samples the source with `inverse(H_src_to_dst)`. The transform table must name direction explicitly; “warp matrix” alone is insufficient. For scaled source and destination rasters:

```text
H_scaled = S_dst * H_src_to_dst * inverse(S_src)
```

The checked Songdo oracle is current-frame-to-reference-frame, not the opposite direction. That observation is specific to the checked benchmark data and does not establish Songdo's half-pixel origin.

## Mathematical checks

`m4_standalone/geometry_conventions.py` defines the proposed transforms. Synthetic tests verify half-pixel behavior, nonuniform resize, source-to-destination/inverse round-trip, and scaled homography conjugation. These tests validate the equations in code; they do not verify a registration algorithm or Songdo's native annotations.

## Dataset handling policy

Songdo is a source input. M4-managed writes must use `m4_standalone.dataset_safety.open_experiment_output()` and output paths outside `m4_datasets/tools/stabilo-benchmark/data/songdo`. The guard resolves existing path components and rejects targets that resolve inside the source tree. The offline test proves the M4 writer wrapper rejects the path before creating a file.

This is application-level policy enforcement for callers using the wrapper. Songdo benchmark callbacks must enter through `m4_standalone.benchmark_runner.run_songdo_benchmark()`, which runs the full SHA-256 inventory preflight before the callback. It is not a filesystem-race-resistant control and does not stop a privileged administrator, kernel-level actor, or raw-volume modification.

The separate protected benchmark copy at `C:\ProgramData\PS09\M4\data\songdo` was verified on 2026-11-24 by `scripts/m4/normal_verify_songdo_copy.ps1` in Windows PowerShell 5.1 under the approved non-elevated development SID. The verifier returned `POST_COPY_VERIFICATION=PASS; MODE=READ_ONLY; INVENTORY=FULL_SHA256; ACL=EXACT; REPARSE_POINTS=NONE` and exit 0: 21,797 files and 14,894,299,548 bytes matched the pinned full SHA-256 inventory, the protected receipt was bound to the destination and inventory, and the recursive owner/DACL checks passed. The development account's effective configured ACE is Read & Execute plus Synchronize; SYSTEM and Administrators have Full Control. The protected root and descendants have protected DACLs, so the Users Write ACE on the parent `C:\ProgramData` is not inherited into this tree. No real dataset file was modified. This evidence is for the protected copy and does not revise historical ACL findings about the original research tree.

`verify_sha256sums()` checks every entry in the included `SHA256SUMS` list using streamed SHA-256, rejects malformed/path-traversing entries and symlink targets, and reports observed integrity against that list. Because the checksum list is stored alongside the dataset and is not independently signed, a match is not independent proof of source provenance. Hash integrity and write prevention are separate controls.

## Songdo limitations and pair selection

Songdo is sampled UAV urban footage, not continuous CCTV. The dynamic oracle includes 1,215 usable homography pairs across its nine cases. The pair `2022-10-06_D3_AM1_M1`, `000237->003722` has the largest observed frame-boundary corner RMS displacement in the scanned set (84.427 px; maximum corner 100.880 px), making it a candidate for future nontrivial-motion evaluation. This is oracle-predicted image-boundary displacement, not proof of accurate ground truth. Select a range of cases and displacement levels; do not evaluate only the largest-motion pair.

The inspected D10/PM5/U1 pair 1170→1171 has only about 0.0185 px RMS boundary displacement and is suitable as a direction/smoke check, not a standalone accuracy test. Oracle matrices are pseudo-ground truth from a reference estimator. GCP repeatability and possible parallax limit claims at subpixel scales. The source annotations' pixel-center/edge origin remains unresolved.

