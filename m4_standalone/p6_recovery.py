"""P6 v2 independent procedural shake cases and replayable geometry records."""
import hashlib
import json
import math
import cv2
import numpy as np
from m4_standalone.geometry import Homography
from m4_standalone.p4_data import corner_error
from m4_standalone.p4_pipeline import actual_estimate
from m4_standalone.p4_reliability import ReliabilityPolicy,measure,decide
from m4_standalone.renderer import render_reference
from m4_standalone.stabilization import stabilize_static

CONDITIONS=("clean_shake","noisy_shake")


def canonical(value):return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(data):return hashlib.sha256(data).hexdigest()
def image_hash(image):return sha(canonical({"shape":list(image.shape),"dtype":image.dtype.str})+b"\0"+image.tobytes())


def generate(seed,condition,variant):
    if not (1<=seed<=100 or 1001<=seed<=1100) or condition not in CONDITIONS or variant not in (0,1):
        raise ValueError("invalid P6 case key")
    rng=np.random.default_rng(np.random.SeedSequence([0x506632,seed,CONDITIONS.index(condition),variant]))
    source=rng.integers(0,256,(128,160),dtype=np.uint8)
    source=cv2.GaussianBlur(source,(3,3),.6)
    # Rotation/scale about the image centre plus camera displacement. Fixed
    # point array in the approved integer pixel-centre convention.
    angle=float(rng.choice([-2.,-1.,1.,2.]))
    scale=float(rng.choice([.995,1.,1.005]))
    dx=float(rng.choice([-6,-5,-4,4,5,6]));dy=float(rng.choice([-5,-4,-3,3,4,5]))
    affine=cv2.getRotationMatrix2D((79.5,63.5),angle,scale)
    affine[0,2]+=dx;affine[1,2]+=dy
    truth=np.vstack([affine,[0.,0.,1.]])
    destination=render_reference(source,Homography(truth,"source","destination"),source.shape).image
    if condition=="noisy_shake":
        destination=np.clip(destination.astype(np.int16)+rng.normal(0,3,destination.shape),0,255).astype(np.uint8)
    return {"seed":seed,"source":source,"destination":destination,"truth":truth,
            "construction":{"angle_deg":angle,"scale":scale,"dx_px":dx,"dy_px":dy}}


def plan(seed,condition,variant):
    case=generate(seed,condition,variant)
    inverse=np.linalg.inv(case["truth"])
    return {"id":f"{condition}/{seed}/{variant}","seed":seed,"condition":condition,"variant":variant,
            "source_sha256":image_hash(case["source"]),"destination_sha256":image_hash(case["destination"]),
            "truth_source_to_destination":case["truth"].tolist(),"construction":case["construction"],
            "identity_baseline_px":corner_error(np.eye(3),inverse,case["source"].shape)}


def score(record,policy):
    case=generate(record["seed"],record["condition"],record["variant"])
    if (image_hash(case["source"])!=record["source_sha256"] or
        image_hash(case["destination"])!=record["destination_sha256"] or
        case["truth"].tolist()!=record["truth_source_to_destination"]):
        raise ValueError("P6 frozen input mismatch")
    estimate,matches=actual_estimate(case)
    raw=measure(estimate,matches,case["source"],case["destination"],source_space="source",destination_space="destination")
    decision=decide(raw,policy)
    accepted=decision["decision"]=="RELIABLE"
    forward=estimate.homography.matrix.tolist() if estimate.homography else None
    inverse=np.linalg.inv(estimate.homography.matrix).tolist() if estimate.homography else None
    true_inverse=np.linalg.inv(case["truth"])
    error=corner_error(inverse,true_inverse,case["source"].shape)
    identity=corner_error(np.eye(3),true_inverse,case["source"].shape)
    if accepted:
        transforms=[Homography(np.eye(3),"frame:0","frame:0"),Homography(inverse,"frame:1","frame:0")]
        rendered=stabilize_static([case["source"],case["destination"]],transforms,[True,True])
        assert rendered[1].action=="WARPED_ONCE"
        valid_fraction=float(rendered[1].valid_mask.mean())
    else:
        rendered=stabilize_static([case["source"],case["destination"]],
                                  [Homography(np.eye(3),"frame:0","frame:0"),None],[True,False])
        assert rendered[1].action=="NO_WARP_EXCLUDE_FUSION"
        valid_fraction=None
    return {"id":record["id"],"condition":record["condition"],"seed":record["seed"],"variant":record["variant"],
        "source_sha256":record["source_sha256"],"destination_sha256":record["destination_sha256"],
        "truth_source_to_destination":record["truth_source_to_destination"],
        "estimated_source_to_destination":forward,"estimated_destination_to_reference":inverse,
        "reliability":decision,"raw_diagnostics":raw,"estimate_status":estimate.status,
        "identity_baseline_px":identity,"four_corner_rms_px":error,
        "jitter_reduction":None if error is None else 1-error/identity,
        "render_action":rendered[1].action,"valid_fraction":valid_fraction}
