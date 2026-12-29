"""Independent synthetic P3 integrity regressions; no Songdo image reads."""
from copy import deepcopy

import numpy as np
import pytest

from m4_standalone.songdo_scoring import score_pair, summarize


def synthetic_rows():
    points = np.array([[1., 2.], [40., 3.], [30., 50.], [0., 45.], [20., 15.]])
    rows = [{"pair_id": str(i), "case_id": "synthetic", "reliability": "RELIABLE",
             "metrics": score_pair([[1, 0, 4], [0, 1, 0], [0, 0, 1]], points, points+[5, 0], "RELIABLE")}
            for i in range(72)]
    # Four genuine near-identity accuracy failures, without using real results.
    for r in rows[:4]:
        r["metrics"] = score_pair([[1, 0, .2], [0, 1, 0], [0, 0, 1]], points, points+[.05, 0], "RELIABLE")
    return rows


def test_synthetic_four_regressions_remain_no_go_and_no_identity_substitution():
    rows = synthetic_rows()
    before = deepcopy(rows)
    result = summarize(rows, [r["pair_id"] for r in rows], approved=True)
    assert result["status"] == "NO-GO"
    assert result["aggregate"]["0.0"]["operational_failure_count"] == 4
    assert result["aggregate"]["0.5"]["failure_rate"] == 4/72
    assert rows == before


@pytest.mark.parametrize("field", ["operational_failure", "accuracy_failure", "strictly_better_than_identity"])
def test_synthetic_forged_flags_cannot_turn_failure_into_pass(field):
    rows = synthetic_rows()
    for r in rows[:4]:
        for o in ("0.0", "0.5"):
            r["metrics"]["offsets"][o][field] = field == "strictly_better_than_identity"
    with pytest.raises(ValueError, match="inconsistent"):
        summarize(rows, [r["pair_id"] for r in rows], approved=True)


@pytest.mark.parametrize("value", ["False", "True", 1, None])
def test_synthetic_approval_requires_explicit_boolean(value):
    rows = synthetic_rows()
    with pytest.raises(ValueError, match="approved.*boolean"):
        summarize(rows, [r["pair_id"] for r in rows], approved=value)


@pytest.mark.parametrize("mutation", ["rmse", "residual", "bin", "count", "nonfinite"])
def test_synthetic_inconsistent_metric_records_fail_closed(mutation):
    rows = synthetic_rows()
    row = rows[0]["metrics"]
    if mutation == "rmse":
        row["offsets"]["0.0"]["rmse_px"] = 0.
    elif mutation == "residual":
        row["offsets"]["0.0"]["residuals_px"][0] = 100.
    elif mutation == "bin":
        row["motion_bin"] = "gt20"
    elif mutation == "count":
        row["offsets"]["0.0"]["gcp_count"] = 99
    else:
        row["offsets"]["0.0"]["rmse_px"] = float("nan")
    with pytest.raises(ValueError):
        summarize(rows, [r["pair_id"] for r in rows], approved=True)


@pytest.mark.parametrize("mutation", ["negative", "oversized_count", "missing_field", "unknown_reliability", "numeric_flag"])
def test_synthetic_malformed_metrics_are_explicit_errors(mutation):
    rows = synthetic_rows()
    r = rows[0]
    if mutation == "negative": r["metrics"]["identity_rmse_px"] = -1
    elif mutation == "oversized_count": r["metrics"]["offsets"]["0.0"]["gcp_count"] = 100_001
    elif mutation == "missing_field": del r["metrics"]["offsets"]["0.0"]["residuals_px"]
    elif mutation == "unknown_reliability": r["reliability"] = "TRUSTED"
    else: r["metrics"]["offsets"]["0.0"]["operational_failure"] = 1
    with pytest.raises(ValueError):
        summarize(rows, [v["pair_id"] for v in rows], approved=True)
