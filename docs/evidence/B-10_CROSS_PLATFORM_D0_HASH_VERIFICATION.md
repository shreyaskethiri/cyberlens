# B-10 — Cross-Platform D0 Hash Verification Report

**Project:** CCTV Footage Enhancement / CCTV Analysis Project  
**Blocker:** B-10 — Cross-platform D0 hash verification  
**Verification date:** 2026-11-21  
**Status:** TECHNICAL CROSS-PLATFORM VERIFICATION: PASS. REPRODUCIBILITY EVIDENCE: PRESERVED AND VERIFIED. The B-10 blocker requirement is satisfied by the reproducible logs alternative. Independent-host execution is not claimed.

---

## 1. Objective

Demonstrate bit-identical SHA-256 output hashes for registered D0 operations across:

1. Windows host environment
2. Ubuntu running under WSL2
3. Linux AMD64 Docker container

The same deterministic input fixture and operation parameters were used in all three environments.

## 2. Input fixture

**Path:**
`cctv_forensics/tests/fixtures/d0_cross_platform/input_frames.npy`

| Property | Value |
|---|---|
| Shape | `(3, 8, 12, 3)` |
| Data type | `uint8` |
| Fixture SHA-256 | `6fd04dd4101f22e82e6ea1c66c63b3086c750884891d9141c619a763cfb16ad3` |

The fixture hash was identical in Windows, WSL, and Docker.

## 3. D0 operations tested

Seven operations were executed using the shared fixture.

| Operation | Parameters |
|---|---|
| `deinterlace` | `mode=linear` |
| `temporal_median_denoise` | `window_radius=1` |
| `clahe_gamma` | `clip_limit=2.0`, `gamma=1.0`, `tile_size=2` |
| `m4_compose_warp` | Identity transform table |
| `m4_detect_interlacing` | `comb_threshold=1.5` |
| `m4_deinterlace_evidentiary` | `top_field_first=True` |
| `m4_deinterlace_interpolated` | `top_field_first=True` |

For the geometry operation, an identity 3×3 transformation matrix was generated for each of the three input frames.

## 4. Pixel SHA-256 results

The following hashes were independently produced in Windows, WSL Ubuntu, and Docker Linux AMD64.

| Operation | Output shape | Pixel SHA-256 |
|---|---|---|
| `deinterlace` | `(3, 8, 12, 3)` | `01f2e7beaafe17592f01a40230acf499f5829ad79af4c0082fd335e1991c3a4a` |
| `temporal_median_denoise` | `(3, 8, 12, 3)` | `f55dbb01e1d5020dac4e9cd0bc7b1daf7a23812414b7e5433cc0e04add967f15` |
| `clahe_gamma` | `(3, 8, 12, 3)` | `984d6eac9a93bbd81b725c4b647e7cbd93aeb263a5bab7f224256d7fed993036` |
| `m4_compose_warp` | `(3, 8, 12, 3)` | `1ee05b198a9645c2ac0955eb493f77dd023452173716df3d96479f981de47ce9` |
| `m4_detect_interlacing` | `(3, 8, 12, 3)` | `1ee05b198a9645c2ac0955eb493f77dd023452173716df3d96479f981de47ce9` |
| `m4_deinterlace_evidentiary` | `(6, 4, 12, 3)` | `7bc5e77c18b3dc84328168dd15ccc2cb58e72e125ddac62be475c178b46717c7` |
| `m4_deinterlace_interpolated` | `(3, 8, 12, 3)` | `1a7467e8df6b5c94245957ee359fd4a11cfab37dc0812871cfa95ac1c48eb9b5` |

**Result:** All seven pixel hashes matched across all three execution environments.

## 5. Metadata SHA-256 results

Metadata hashes were calculated for operations that populated metadata fields in their parameter dictionaries.

| Operation | Metadata SHA-256 |
|---|---|
| `m4_compose_warp` | `335eed3ff65d7c9204a4894db502fedd4a281c502cec2bd5798839cd8af4f5d6` |
| `m4_detect_interlacing` | `fcc2efeffc1215ef4625419fdf3018836629914bf2fe1029cb36f7c4539dc214` |
| `m4_deinterlace_evidentiary` | `41064b1430e33e2f83173b56692338d39da658a3bc98a688265983902ba63b3e` |
| `m4_deinterlace_interpolated` | `6266f98a40f80f9edd5bf1f2c7ca601300d9b24c5777ff380c92f77b71bca36b` |

**Result:** All four metadata hashes matched across Windows, WSL, and Docker.

## 6. Execution environments

### Windows

| Component | Version |
|---|---|
| Python | 3.12.9 |
| NumPy | 2.2.4 |
| OpenCV | 5.0.0 |
| Architecture | AMD64 |

### WSL Ubuntu

| Component | Version |
|---|---|
| Distribution | Ubuntu |
| Kernel | `6.18.58.1-microsoft-standard-WSL2` |
| Architecture | x86_64 |
| Python | 3.12.16 |
| NumPy | 2.2.4 |
| OpenCV | 5.0.0 |

### Docker

| Component | Value |
|---|---|
| Operating system | Linux |
| Architecture | AMD64 |
| Python | 3.12.16 |
| NumPy | 2.2.4 |
| OpenCV | 5.0.0 |
| Test image | `cctv-forensics:d0-test` |

## 7. Docker image identity and pinned base image

**Built test image identity:**

`sha256:717a3a9ad589f7818cc9d5c61b2fac5203c20f36d21cb70b8c6b6a79289fe501`

**Repository digest:**

`cctv-forensics@sha256:717a3a9ad589f7818cc9d5c61b2fac5203c20f36d21cb70b8c6b6a79289fe501`

**Dockerfile base image:**

`python:3.12-slim@sha256:05a994d2344eb364cc186910f4fc8786a38215f39f00d0acc25bff33a08f4177`

The test image was inspected and reported as `linux/amd64`.

## 8. Verification method

The same inline Python test harness was executed through:

- Windows: `python -`
- WSL: `~/cctv-d0-venv/bin/python -`
- Docker: `docker run --rm -i --platform linux/amd64 ...`

For each operation:

1. The common `.npy` fixture was loaded with pickle disabled.
2. The operation was executed with fixed parameters.
3. Output frames were stacked into a contiguous NumPy array.
4. SHA-256 was calculated over the output pixel bytes.
5. Generated metadata was serialized using sorted JSON keys and compact separators, then hashed.
6. Operation name, output shape, and hashes were printed.

The three environment outputs were compared directly.

## 9. Result and limitations

### Demonstrated

- Identical input fixture SHA-256 across Windows, WSL, and Docker.
- Identical pixel SHA-256 for all seven tested D0 operations.
- Identical generated metadata SHA-256 for all four operations that produced metadata.
- Captured Python, NumPy, and OpenCV versions for the three environments.
- Captured Docker test-image identity and immutable Dockerfile base-image digest.

### Scope limitations

This verification covers the specified fixture and parameter values only. It does not establish bit-identical results for every possible input, parameter combination, CPU architecture, or dependency build.

WSL2 and Docker are Linux execution environments hosted on the same Windows machine. The evidence does not independently establish execution on a separate authorized Linux runner or CI worker.

At the time this original report section was written, the inline harness and separate-log packaging were described. The subsequent dated evidence in Section 11 records the reusable script and preserved environment logs.

## 10. B-10 disposition

**Cross-platform D0 hash comparison: DEMONSTRATED for the seven tested operations and stated configuration.**

**Formal B-10 closure:** The blocker wording explicitly accepts reproducible logs as an alternative to an authorized runner. Section 11 documents those logs and the pinned image digest; Section 12 records independent artifact checks. On that stated criterion, B-10 is resolved. This is not a claim of execution on a separate physical Linux host.

---

**Evidence record:** `B-10_CROSS_PLATFORM_D0_HASH_VERIFICATION.md`  
**Project:** CCTV Footage Enhancement

---

## 11. Reproducibility evidence — 2026-11-21

A reusable test script and fresh execution logs were subsequently preserved.

### Reusable test script

` scripts/verify_b10_cross_platform.py `

### Execution logs

| Environment | Evidence file | Result |
|---|---|---|
| Windows 11 | `docs/evidence/B-10-logs/windows.log` | PASS |
| WSL Ubuntu | `docs/evidence/B-10-logs/wsl-ubuntu.log` | PASS |
| Docker Linux AMD64 | `docs/evidence/B-10-logs/docker-linux-amd64.log` | PASS |

All three fresh runs completed with exit code 0 where captured, and each reported:

`FINAL_RESULT: ALL_OPERATIONS_EXECUTED_SUCCESSFULLY`

The automated comparison verified:
- Identical input fixture SHA-256 across all three environments.
- Seven successful operations in each environment.
- Identical pixel SHA-256 values for all seven operations.
- Identical metadata SHA-256 values for all four metadata-producing operations.

### Evidence artifact integrity

The following SHA-256 checksums identify the preserved files:

| Artifact | SHA-256 |
|---|---|
| `scripts/verify_b10_cross_platform.py` | `975F148166B3F357DEA17F57202631A7FA05FFA3F0737137AC237D7381C40080` |
| `windows.log` | `93FB8C6CC680B0AB1FD959FE129EE05F50AB7E2135681DEF3876A79F4B63318A` |
| `wsl-ubuntu.log` | `33AFEA4E0B0B71EFC047ED788554F779DA0960AC6EC906D034ABAA8B0CCA6899` |
| `docker-linux-amd64.log` | `37BF3BE0A3A22C9B8A9AFE08C539842FA0C4DD4926A52F920CA049477407F687` |
| `image-identity.txt` | `A4CCC5B06BF9147C006E26DEDC84C571342E5C4E7566CDC2F61E9B483307F3BF` |

### Updated disposition

**Technical cross-platform reproducibility: PASS for the seven tested operations and stated configuration.**

**Reusable verification script: PRESERVED.**

**Three-environment execution logs: PRESERVED AND HASH-IDENTIFIED.**

**Runner limitation:** WSL2 and Docker execute on the same Windows host. An independently hosted Linux runner has not been demonstrated.

**Formal B-10 closure:** RESOLVED under the blocker’s documented alternative of reproducible test logs. A separate reviewer acknowledgement may still be useful for project governance, but is not an unmet technical input under the stated B-10 criterion.

---

## 12. Independent evidence inspection — 2026-11-21

The current repository artifacts were inspected without rebuilding the image or
re-running the environments.

| Check | Observed result |
|---|---|
| Fixture load | `allow_pickle=False`; shape `(3, 8, 12, 3)`; dtype `uint8`; actual SHA-256 matches the three logged input hashes. |
| Windows log | 7 JSON operation records; 7 PASS; 0 ERROR; one final success marker. |
| WSL Ubuntu log | 7 JSON operation records; 7 PASS; 0 ERROR; one final success marker. |
| Docker Linux AMD64 log | 7 JSON operation records; 7 PASS; 0 ERROR; one final success marker. |
| Pixel hashes | All 7 operations match across Windows, WSL, and Docker. |
| Metadata hashes | All 4 non-N/A operation metadata hashes match across the three logs. |
| Image identity record | Contains the recorded image ID/repository digest and `linux/amd64` identity; base-image digest matches the immutable `FROM` reference in `Dockerfile`. |
| Evidence checksums | All five supplied SHA-256 values for the script, three logs, and image identity record match `Get-FileHash -Algorithm SHA256`. |

The verification commands included:

```powershell
Get-FileHash -LiteralPath <artifact-path> -Algorithm SHA256
```

and an independent Python parser over the three logs that counted operation
records, validated each status and final marker, compared fixture hashes, and
compared every pixel/metadata hash by operation. Detailed digests are listed in
Section 11.

The Docker image identity record and pinned base reference were verified from
the preserved text artifact and `Dockerfile`. A live `docker image inspect
cctv-forensics:d0-test` attempt was blocked by Docker Desktop API permission
denial (`npipe:////./pipe/dockerDesktopLinuxEngine`); no image was rebuilt or
changed. This means this session did not independently query the current local
daemon image store.

### Final B-10 disposition

- **TECHNICAL CROSS-PLATFORM VERIFICATION: PASS** for the stated fixture,
  parameters, seven operations, and three logged environments.
- **REPRODUCIBILITY EVIDENCE: PRESERVED AND VERIFIED.**
- **FORMAL B-10 CLOSURE: RESOLVED** under the blocker text that accepts
  reproducible logs as an alternative. WSL and Docker share the Windows host;
  a physically independent runner is not claimed.

---
