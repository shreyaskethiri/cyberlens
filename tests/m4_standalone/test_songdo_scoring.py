"""Synthetic-only independent mathematical oracles for P3 scoring."""
import math
import numpy as np
import pytest

from m4_standalone.songdo_scoring import (conversion, convert_transform, motion_bin,
    normalize, score_pair, summarize)


POINTS = np.array([[1., 2.], [40., 3.], [30., 50.], [0., 45.], [20., 15.]])


def manual_map(matrix, points):
    x, y = points.T
    w = matrix[2, 0]*x + matrix[2, 1]*y + matrix[2, 2]
    return np.column_stack(((matrix[0, 0]*x+matrix[0, 1]*y+matrix[0, 2])/w,
                            (matrix[1, 0]*x+matrix[1, 1]*y+matrix[1, 2])/w))


@pytest.mark.parametrize("h", [np.eye(3), np.array([[1, 0, 3], [0, 1, -4], [0, 0, 1.]]),
    np.array([[.8, -.6, 5], [.6, .8, 2], [0, 0, 1.]]),
    np.array([[1.1, .2, 3], [-.1, .9, 7], [0, 0, 1.]]),
    np.array([[1.1, .2, 3], [-.1, .9, 7], [.001, -.002, 1.]])])
def test_synthetic_known_forward_and_dual_offset_conjugation(h):
    destination = manual_map(h, POINTS)
    base = score_pair(h, POINTS, destination, "RELIABLE")
    assert base["offsets"]["0.0"]["rmse_px"] < 1e-12
    for offset in (0., .5):
        converted = convert_transform(h, offset)
        assert np.max(np.abs(manual_map(converted, POINTS+offset)-(destination+offset))) < 1e-12
    # The estimate in M4 coordinates is not silently conjugated by the scorer.
    expected = np.linalg.norm(manual_map(h, POINTS+.5)-(destination+.5), axis=1)
    assert base["offsets"]["0.5"]["residuals_px"] == pytest.approx(expected)


def test_synthetic_direction_inverse_is_wrong():
    h = np.array([[1., 0, 7], [0, 1, 2], [0, 0, 1]])
    dst = POINTS+[7, 2]
    right = score_pair(h, POINTS, dst, "RELIABLE")
    wrong = score_pair(np.linalg.inv(h), POINTS, dst, "RELIABLE")
    assert right["offsets"]["0.0"]["rmse_px"] < 1e-12
    assert wrong["offsets"]["0.0"]["rmse_px"] == pytest.approx(2*math.sqrt(53))


def test_synthetic_known_residuals_identity_and_failure_boundary():
    h = np.array([[1., 0, 3], [0, 1, 0], [0, 0, 1]])
    row = score_pair(h, POINTS, POINTS+[5, 0], "RELIABLE")
    assert row["identity_rmse_px"] == 5
    for offset in ("0.0", "0.5"):
        assert row["offsets"][offset]["rmse_px"] == 2
        assert row["offsets"][offset]["accuracy_failure"] is False  # >2, not >=2
    bad = score_pair(np.eye(3), POINTS, POINTS+[5, 0], "RELIABLE")
    assert bad["offsets"]["0.0"]["accuracy_failure"] is True


@pytest.mark.parametrize("value,expected", [(0, "lt1"), (.999, "lt1"), (1, "1_to_lt5"),
    (4.999, "1_to_lt5"), (5, "5_to_20"), (20, "5_to_20"), (20.001, "gt20")])
def test_synthetic_motion_bin_boundaries(value, expected):
    assert motion_bin(value) == expected


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_synthetic_invalid_motion(value):
    with pytest.raises(ValueError):
        motion_bin(value)


def make_rows(count=72):
    return [{"pair_id": str(i), "case_id": f"case{i//8}", "reliability": "RELIABLE",
             "metrics": score_pair([[1, 0, 4], [0, 1, 0], [0, 0, 1]], POINTS, POINTS+[5, 0], "RELIABLE")}
            for i in range(count)]


def test_synthetic_all_gates_and_default_no_approval():
    rows = make_rows()
    ids = [r["pair_id"] for r in rows]
    assert summarize(rows, ids)["status"] == "BLOCKED_PENDING_OWNER_POLICY"
    result = summarize(rows, ids, approved=True)
    assert result["status"] == "PASS"
    assert result["convention_uncertainty_px"] == 0
    assert result["median_limit_px"] == 2
    assert result["aggregate"]["0.0"]["median_pair_rmse_px"] == 1
    assert result["motion_bins"]["5_to_20"]["0.0"]["pair_count"] == 72


def test_synthetic_both_offsets_are_required_not_best_selected():
    rows = make_rows()
    for r in rows:
        # Genuine coordinate-dependent boundary crossing, not an internally
        # contradictory edited failure flag. Original gate assertions remain.
        r["metrics"] = score_pair([[1.1, 0, 0], [0, 1.1, 0], [0, 0, 1]],
                                  POINTS, 1.1*POINTS+[-1.99, 0], "RELIABLE")
    result = summarize(rows, [r["pair_id"] for r in rows], approved=True)
    assert result["gates"]["0.0"]["failure_rate_gate"] is True
    assert result["gates"]["0.5"]["failure_rate_gate"] is False
    assert result["status"] == "NO-GO"


def test_synthetic_missing_unreliable_denominator_and_no_silent_zero():
    rows = make_rows()
    rows[0]["metrics"] = score_pair(None, POINTS, POINTS+[5, 0], "UNRELIABLE")
    rows[1]["metrics"] = score_pair(np.eye(3), POINTS, POINTS+[5, 0], "UNRELIABLE")
    result = summarize(rows, [r["pair_id"] for r in rows], approved=True)
    assert result["aggregate"]["0.0"]["failure_rate"] == 2/72
    assert result["aggregate"]["0.0"]["missing_estimates"] == 1
    assert result["status"] == "NO-GO"


def test_synthetic_all_missing_metrics_fail_without_dropping():
    rows = make_rows(16)
    for r in rows:
        r["metrics"] = score_pair(None, POINTS, POINTS+[5, 0], "NOT_RUN")
    result = summarize(rows, [r["pair_id"] for r in rows], approved=True)
    assert result["status"] == "NO-GO"
    assert result["aggregate"]["0.0"]["median_pair_rmse_px"] is None
    assert result["aggregate"]["0.0"]["failure_rate"] == 1


@pytest.mark.parametrize("mode", ["duplicate", "missing", "unexpected"])
def test_synthetic_result_population_integrity(mode):
    rows = make_rows()
    ids = [r["pair_id"] for r in rows]
    if mode == "duplicate":
        rows[-1] = rows[0]
    elif mode == "missing":
        rows.pop()
    else:
        rows[-1]["pair_id"] = "unknown"
    with pytest.raises(ValueError, match="duplicate, missing or unexpected"):
        summarize(rows, ids, approved=True)


def test_synthetic_scale_equivalence_and_projective_horizon():
    h = np.array([[1., .1, 4], [.2, .9, 5], [.002, -.001, 1.]])
    assert np.allclose(normalize(h), normalize(-7*h))
    assert np.allclose(conversion(.5), [[1, 0, .5], [0, 1, .5], [0, 0, 1]])
    assert score_pair(np.zeros((3, 3)), POINTS, POINTS, "RELIABLE")["offsets"]["0.0"]["reason"].startswith("INVALID_ESTIMATE")
    horizon = [[1, 0, 0], [0, 1, 0], [1, 0, -1]]
    assert score_pair(horizon, POINTS, POINTS, "RELIABLE")["offsets"]["0.0"]["rmse_px"] is None


def test_synthetic_pixels_corners_and_no_border_snap():
    p = np.array([[0., 0.], [99., 0], [99., 49.], [0., 49.]])
    # Half-pixel candidates are coordinate changes, not clipping to raster borders.
    mapped = manual_map(conversion(.5), p)
    assert np.array_equal(mapped, p+.5)
    assert mapped[2].tolist() == [99.5, 49.5]


def test_synthetic_small_bins_report_only_but_no_empty_gate_pass():
    rows = make_rows(8)
    result = summarize(rows, [r["pair_id"] for r in rows], approved=True)
    assert result["gates"]["0.0"]["gated_bin_count"] == 0
    assert result["status"] == "NO-GO"
