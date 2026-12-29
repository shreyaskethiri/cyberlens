"""P6 v2 development seeds only; final seeds remain unseen until freeze."""
import numpy as np
from m4_standalone.p6_recovery import generate,plan,score
from m4_standalone.p4_reliability import ReliabilityPolicy


def test_synthetic_p6_v2_independent_case_hashes_and_geometry():
    a=plan(1,"clean_shake",0);b=plan(1,"clean_shake",1)
    assert a==plan(1,"clean_shake",0) and a["source_sha256"]!=b["source_sha256"]
    assert a["identity_baseline_px"]>1


def test_synthetic_p6_v2_development_replay_fields():
    policy=ReliabilityPolicy(.75,.5,.25,.85)
    r=score(plan(2,"clean_shake",1),policy)
    assert r["estimated_source_to_destination"] is not None
    assert r["estimated_destination_to_reference"] is not None
    assert r["four_corner_rms_px"] is not None and r["identity_baseline_px"]>0
    assert r["render_action"] in ("WARPED_ONCE","NO_WARP_EXCLUDE_FUSION")
