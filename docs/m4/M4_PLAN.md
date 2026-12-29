&#x20;# M4 pre-registered thresholds and evaluation rules (v1)

Approved by: (name not provided)    Date: 2026-11-23 (owner confirmation)    Status: approved. Changes need written owner approval and a new version number.



\## Rules

\- Tuning data: Songdo \*\_tuning directories and synthetic seeds 1-100. Final data: all other Songdo directories and synthetic seeds 1001-1100.

\- Freeze thresholds and code version, then run the final set once per version. A rerun needs a new version and a recorded reason.

\- Every result row includes the identity baseline.

\- Synthetic metric: 4-corner error = RMS of the four corner displacement errors (px). Report median, 95th percentile and failure rate (pair error over 1 px). At least 200 pairs per condition.

\- Songdo metric: GCP transfer error in px per pair (median, RMSE, max), ground-plane points only, GCPs never used by the estimator. Report both pixel conventions (offset 0.0 and 0.5); convention uncertainty = their difference. Bin by identity-baseline error: under 1 px, 1-5, 5-20, over 20 (report bins with fewer than 10 pairs but do not gate on them).

\- Songdo failure = pair RMSE above the identity baseline or above 2 px.

\- Dataset files are verified against a SHA-256 manifest before every run.



\## Thresholds

| Phase | Metric | Threshold |

|---|---|---|

| P1 | Round-trip error | under 0.01 px |

| P1 | Replay hashes | identical in two fresh processes |

| P2 | Synthetic error, clean | median under 0.1 px |

| P2 | Synthetic error, noisy/JPEG | median under 0.3 px |

| P2 | Failures | under 2%, always better than identity |

| P3 | Songdo GCP error | better than identity in every gated bin; median at most 2x max(noise floor, convention uncertainty); failure rate under 2% |

| P4 | Frames marked reliable with error over 1 px | under 1% |

| P5 | Duplicate, gap, scene-cut precision and recall | at least 0.98 |

| P6 | Per-frame corner error | under 0.3 px |

| P6 | Jitter reduction | at least 80% |

| P7 | Field separation | exact equality with source rows |

| P7 | Comb detector AUC | above 0.99 |

| P8 | Sub-pixel alignment RMS | under 0.1 px on suitable footage (stated condition) |

| P9 | Lens / rolling-shutter round trip | under 0.5 px with exact parameters |

| P10 | Reference renderer hashes across Windows and Linux | identical |


