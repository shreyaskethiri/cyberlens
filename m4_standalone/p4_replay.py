"""Recompute saved P4 evidence from inputs, without refitting any estimate."""
import numpy as np
from m4_standalone.geometry import Homography
from m4_standalone.matching import FeatureMatch,MatchResult
from m4_standalone.registration import RegistrationResult
from m4_standalone.p4_data import generate_case,corner_error,canonical
from m4_standalone.p4_reliability import verify_replay


def verify_saved_row(row,plan,policy):
    if any(row[k]!=plan[k] for k in ("case_id","source_sha256","destination_sha256","condition","seed","mode","split")):
        raise ValueError("P4 replay input binding mismatch")
    case=generate_case(plan["seed"],plan["condition"],stress=plan["split"]=="stress")
    if any(case[k]!=plan[k] for k in ("source_sha256","destination_sha256")):raise ValueError("P4 regenerated image mismatch")
    if canonical(row["truth"])!=canonical(plan["truth"]):raise ValueError("P4 truth binding mismatch")
    saved=row["estimate_replay"]
    if not isinstance(saved["matches"],list) or len(saved["matches"])>100_000:raise ValueError("P4 match resource limit")
    matches=tuple(FeatureMatch(**{**m,"source_point_xy":tuple(m["source_point_xy"]),"destination_point_xy":tuple(m["destination_point_xy"])}) for m in saved["matches"])
    mask=saved["inlier_mask"]
    if len(mask)!=len(matches) or any(type(v) is not bool for v in mask):raise ValueError("P4 inlier mask malformed")
    residuals=saved["residuals_px"]
    if len(residuals)!=len(matches) or any(v is None and mask[i] for i,v in enumerate(residuals)):raise ValueError("P4 residuals malformed")
    h=Homography(row["matrix"],"source","destination") if row["matrix"] is not None else None
    m=MatchResult("sift","L2","source","destination",matches,saved["matching_status"],None,saved["matching_metadata"])
    e=RegistrationResult(row["estimate_status"],row["estimator_failure"],h,np.asarray(mask,dtype=bool),
        np.asarray([np.inf if v is None else v for v in residuals],dtype=np.float64),saved["inlier_count"],len(matches),
        saved["median_residual_px"],saved["rmse_residual_px"],saved["max_residual_px"],"source","destination",matches,saved["diagnostics"])
    verify_replay({"raw":row["raw"],"classification":row["classification"]},e,m,case["source"],case["destination"],
        source_space="source",destination_space="destination",policy=policy)
    error=corner_error(row["matrix"],case["truth"],case["source"].shape)
    if error!=row["error_px"] or row["decision"]!=row["classification"]["decision"]:raise ValueError("P4 replay score/decision mismatch")
    return True
