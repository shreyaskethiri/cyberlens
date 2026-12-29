"""Synthetic-only P4 ground-truth, splits and denominator validation."""
import numpy as np
import pytest
from m4_standalone.p4_data import CONDITIONS, SPLITS, generate_case, corner_error, confusion, cluster_interval


@pytest.mark.parametrize("condition", CONDITIONS)
def test_synthetic_p4_generation_is_deterministic(condition):
    a,b=generate_case(81,condition),generate_case(81,condition)
    assert a["source_sha256"] == b["source_sha256"]
    assert a["destination_sha256"] == b["destination_sha256"]
    np.testing.assert_array_equal(a["truth"],b["truth"])


def test_synthetic_p4_splits_are_disjoint():
    for name,seeds in SPLITS.items():
        for other,other_seeds in SPLITS.items():
            if name!=other: assert not set(seeds)&set(other_seeds)
    assert generate_case(1,"clean")["source_sha256"] != generate_case(11,"clean")["source_sha256"]
    assert generate_case(1,"clean")["source_sha256"] != generate_case(1,"noise")["source_sha256"]
    assert generate_case(1,"low_texture")["source_sha256"] != generate_case(1001,"low_texture")["source_sha256"]


def test_synthetic_p4_reacceptance_namespace_is_distinct_without_changing_v1():
    old = generate_case(7, "clean")
    assert old["source_sha256"] == generate_case(7, "clean", namespace=0x50340001)["source_sha256"]
    new = generate_case(7, "clean", namespace=0x50340002)
    assert new["source_sha256"] == generate_case(7, "clean", namespace=0x50340002)["source_sha256"]
    assert new["source_sha256"] != old["source_sha256"]
    with pytest.raises(ValueError):
        generate_case(7, "clean", namespace=True)


def test_synthetic_p4_independent_corner_metric_direction_and_boundary():
    h=np.array([[1.,0,3],[0,1,4],[0,0,1]])
    assert corner_error(np.eye(3),h,(128,160)) == 5.
    assert corner_error(h,h,(128,160)) == 0.
    assert corner_error(-1e-20*h,h,(128,160)) < 1e-12
    assert corner_error(np.linalg.inv(h),h,(128,160)) == 10.
    assert corner_error(None,h,(128,160)) is None
    with pytest.raises(ValueError): corner_error(np.full((3,3),np.nan),h,(128,160))


def test_synthetic_p4_confusion_and_exact_gate():
    rows=[{"case_id":str(i),"seed":i,"error_px":1. if i else 1.01,"decision":"RELIABLE"} for i in range(100)]
    s=confusion(rows)
    assert s["TR"]==99 and s["FR"]==1 and s["false_reliable_rate"]==.01
    assert s["empirical_gate"] is False
    rows.append({"case_id":"extra","seed":101,"error_px":0.,"decision":"RELIABLE"})
    assert confusion(rows)["empirical_gate"] is True


def test_synthetic_p4_reject_all_missing_and_invalid():
    rows=[{"case_id":"a","seed":1,"error_px":None,"decision":"UNRELIABLE"},
          {"case_id":"b","seed":2,"error_px":.5,"decision":"UNRELIABLE"}]
    s=confusion(rows)
    assert s["TU"]==1 and s["FU"]==1 and s["missing"]==1
    assert s["false_reliable_rate"] is None and s["empirical_gate"] is False
    assert cluster_interval(rows,draws=10)["empty_accepted_draws_conservatively_one"]==10
    rows[0]["decision"]="RELIABLE"
    with pytest.raises(ValueError): confusion(rows)


def test_synthetic_p4_zero_false_reliable_confidence_bound():
    rows=[{"case_id":str(i),"seed":i,"error_px":0.,"decision":"RELIABLE"} for i in range(500)]
    assert confusion(rows)["one_sided_95_iid_upper"] == pytest.approx(1-.05**(1/500))
    assert cluster_interval(rows,draws=10)["percentile_95"]==[0.,0.]
