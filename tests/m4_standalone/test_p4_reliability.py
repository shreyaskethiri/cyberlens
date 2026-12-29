"""Synthetic negative/positive P4 classifier tests; no Songdo inputs."""
from copy import deepcopy
from dataclasses import replace
import numpy as np
import pytest
from m4_standalone.p4_data import generate_case
from m4_standalone.p4_pipeline import actual_estimate,controlled_estimate,injected_estimate
from m4_standalone.p4_reliability import (
    evaluate, decide, measure, ReliabilityPolicy, verify_replay,
    prepare_reference_diagnostics,
)


def assess(case,estimate,matches,policy=ReliabilityPolicy()):
    return evaluate(estimate,matches,case["source"],case["destination"],source_space="source",destination_space="destination",policy=policy)


def test_synthetic_p4_correct_estimate_is_measured_not_just_flagged():
    c=generate_case(81,"clean"); e,m=controlled_estimate(c["truth"])
    result=assess(c,e,m)
    assert result["classification"]["decision"]=="RELIABLE"
    assert result["raw"]["correlation"]>.99 and result["raw"]["ecc_fixed_transform"]>.99
    assert result["raw"]["base_diagnostics"]["inliers"]>50


def test_synthetic_p4_reference_diagnostic_cache_is_byte_bound_and_output_identical():
    case = generate_case(81, "clean")
    estimate, matches = controlled_estimate(case["truth"])
    kwargs = dict(source_space="source", destination_space="destination")
    prepared = prepare_reference_diagnostics(case["source"])
    uncached = measure(estimate, matches, case["source"], case["destination"], **kwargs)
    cached = measure(estimate, matches, case["source"], case["destination"],
                     prepared_source=prepared, **kwargs)
    assert cached == uncached
    changed = case["source"].copy()
    changed[0, 0] ^= 255
    invalid = measure(estimate, matches, changed, case["destination"],
                      prepared_source=prepared, **kwargs)
    assert "INVALID_MEASUREMENTS:ValueError:prepared reference diagnostics do not match source bytes" in invalid["measurement_failures"]
    assert decide(invalid, ReliabilityPolicy())["decision"] == "UNRELIABLE"


def test_synthetic_p4_high_inlier_wrong_transform_rejected():
    c=generate_case(81,"clean"); e,m=injected_estimate(c)
    r=assess(c,e,m)
    assert e.inlier_count>50 and e.rmse_inlier_residual_px==0
    assert r["classification"]["decision"]=="UNRELIABLE"
    assert "LOW_IMAGE_CORRELATION" in r["classification"]["reason_codes"]


def test_synthetic_p4_repeated_ambiguity_rejected():
    c=generate_case(81,"repeated"); e,m=controlled_estimate(c["truth"])
    r=assess(c,e,m)
    assert "AMBIGUOUS_REPEATED_TEXTURE" in r["classification"]["reason_codes"]
    assert r["classification"]["action"]=="NO_WARP"


def test_synthetic_p4_small_support_region_rejected():
    c=generate_case(81,"clean"); e,m=controlled_estimate(c["truth"],concentrated=True)
    r=assess(c,e,m)
    assert r["classification"]["decision"]=="UNRELIABLE"
    assert "INSUFFICIENT_SOURCE_SPATIAL_COVERAGE" in r["classification"]["reason_codes"]


@pytest.mark.parametrize("condition",["moving_foreground","parallax","near_identity","partial_overlap","low_texture"])
def test_synthetic_p4_difficult_conditions_preserve_measurements(condition):
    c=generate_case(81,condition); e,m=injected_estimate(c)
    r=assess(c,e,m)
    assert r["classification"]["decision"]=="UNRELIABLE"
    assert r["classification"]["reason_codes"]


@pytest.mark.parametrize("kind",["space","direction","count","residual","missing","nonfinite"])
def test_synthetic_p4_malformed_evidence_fails_closed(kind):
    c=generate_case(81,"clean"); e,m=controlled_estimate(c["truth"])
    if kind=="space": e=replace(e,source_space="other")
    elif kind=="direction": m=replace(m,metadata={**m.metadata,"match_direction":"reverse"})
    elif kind=="count": e=replace(e,inlier_count=True)
    elif kind=="residual": e=replace(e,residuals_px=np.ones_like(e.residuals_px))
    elif kind=="missing": e=replace(e,diagnostics=None)
    else: e=replace(e,rmse_inlier_residual_px=float("nan"))
    r=assess(c,e,m)
    assert r["classification"]["decision"]=="UNRELIABLE"
    assert r["classification"]["action"]=="NO_WARP"


@pytest.mark.parametrize("value",[None,float("nan"),float("inf"),2.,True])
def test_synthetic_p4_invalid_raw_diagnostic_rejected(value):
    c=generate_case(81,"clean"); e,m=controlled_estimate(c["truth"])
    raw=measure(e,m,c["source"],c["destination"],source_space="source",destination_space="destination")
    raw["correlation"]=value
    assert decide(raw,ReliabilityPolicy())["decision"]=="UNRELIABLE"


def test_synthetic_p4_replay_detects_forged_decision_and_input():
    c=generate_case(81,"clean"); e,m=controlled_estimate(c["truth"])
    r=assess(c,e,m)
    args=dict(source_space="source",destination_space="destination",policy=ReliabilityPolicy())
    assert verify_replay(r,e,m,c["source"],c["destination"],**args)==r
    bad=deepcopy(r); bad["classification"]["decision"]="UNRELIABLE"
    with pytest.raises(ValueError): verify_replay(bad,e,m,c["source"],c["destination"],**args)
    changed=c["source"].copy(); changed[0,0]^=255
    with pytest.raises(ValueError): verify_replay(r,e,m,changed,c["destination"],**args)


def test_synthetic_p4_resource_limit_and_actual_pipeline():
    c=generate_case(81,"clean"); e,m=actual_estimate(c)
    assert assess(c,e,m)["classification"]["decision"]=="RELIABLE"
    r=evaluate(e,m,np.zeros((1100,1100),dtype=np.uint8),c["destination"],source_space="source",destination_space="destination")
    assert r["classification"]["decision"]=="UNRELIABLE"


def test_synthetic_p4_truth_not_in_classifier_signature():
    import inspect
    assert "truth" not in inspect.signature(evaluate).parameters
    assert "error_px" not in inspect.signature(decide).parameters


def test_synthetic_p4_unstable_projective_and_degenerate_support_rejected():
    from m4_standalone.geometry import Homography
    c=generate_case(81,"clean"); e,m=controlled_estimate(c["truth"])
    unstable=Homography([[1.,0,0],[0,1,0],[.02,0,-1.]],"source","destination")
    r=assess(c,replace(e,homography=unstable),m)
    assert r["classification"]["decision"]=="UNRELIABLE"
    with pytest.raises(ValueError): Homography(np.zeros((3,3)),"source","destination")


def test_synthetic_p4_ecc_float32_roundoff_normalized_only_at_measurement(monkeypatch):
    import m4_standalone.p4_reliability as module
    c=generate_case(81,"clean"); e,m=controlled_estimate(c["truth"])
    monkeypatch.setattr(module.cv2,"computeECC",lambda *_:1.+5e-8)
    raw=measure(e,m,c["source"],c["destination"],source_space="source",destination_space="destination")
    assert raw["ecc_fixed_transform"]==1. and raw["ecc_roundoff_normalized"] is True
    assert decide(raw,ReliabilityPolicy(.75,.5,.25,.85))["decision"]=="RELIABLE"
    forged=deepcopy(raw);forged["ecc_fixed_transform"]=1.+5e-8
    assert decide(forged,ReliabilityPolicy(.75,.5,.25,.85))["decision"]=="UNRELIABLE"
    monkeypatch.setattr(module.cv2,"computeECC",lambda *_:1.+1e-3)
    excessive=measure(e,m,c["source"],c["destination"],source_space="source",destination_space="destination")
    assert excessive["ecc_roundoff_normalized"] is False
    assert decide(excessive,ReliabilityPolicy(.75,.5,.25,.85))["decision"]=="UNRELIABLE"
