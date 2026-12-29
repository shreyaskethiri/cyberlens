"""Versioned Windows P5/P6/P7 procedural acceptance cases and scoring."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from m4_standalone.geometry import Homography
from m4_standalone.interlace import comb_score, separate_fields
from m4_standalone.p4_data import corner_error
from m4_standalone.p4_pipeline import actual_estimate
from m4_standalone.p4_reliability import ReliabilityPolicy, decide, measure
from m4_standalone.renderer import render_reference
from m4_standalone.stabilization import stabilize_static
from m4_standalone.temporal import detect_events, infer_moving_masks

FINAL_SEEDS = range(1001, 1101)
CONDITIONS = ("duplicate", "gap", "scene_cut", "clean_shake", "noisy_shake", "interlaced", "progressive")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def image_hash(image):
    return sha(canonical({"shape": list(image.shape), "dtype": image.dtype.str}) + b"\0" + image.tobytes())


def make_case(seed: int, condition: str, variant: int):
    if not (1 <= seed <= 100 or seed in FINAL_SEEDS) or condition not in CONDITIONS or variant not in (0, 1):
        raise ValueError("invalid frozen case key")
    rng = np.random.default_rng(np.random.SeedSequence([0x505739, seed, CONDITIONS.index(condition), variant]))
    if condition in ("duplicate", "gap", "scene_cut"):
        base = rng.integers(50, 110, (48, 64), dtype=np.uint8)
        a = base.copy()
        b = base.copy() if condition == "duplicate" else (255-base if condition == "scene_cut" else base+1).astype(np.uint8)
        positive_pts = [0., .08 if condition == "gap" else .04]
        negative_b = (base+1).astype(np.uint8)
        return {"positive": ([a,b], positive_pts), "negative": ([a,negative_b], [0.,.04]),
                "truth": condition, "identity_baseline": False}
    if condition in ("clean_shake", "noisy_shake"):
        source = rng.integers(0, 256, (128, 160), dtype=np.uint8)
        source = cv2.GaussianBlur(source, (3,3), .6)
        # Integer-pixel source-to-destination motion with a distinct, seeded pattern.
        dx = int(rng.choice([-6,-5,-4,-3,3,4,5,6])); dy=int(rng.choice([-5,-4,-3,3,4,5]))
        truth = np.array([[1.,0.,float(dx)],[0.,1.,float(dy)],[0.,0.,1.]])
        destination = render_reference(source,Homography(truth,"source","destination"),source.shape).image
        if condition == "noisy_shake":
            destination = np.clip(destination.astype(np.int16)+rng.normal(0,3,destination.shape),0,255).astype(np.uint8)
        return {"source":source,"destination":destination,"truth":truth.tolist(),"seed":seed,
                "identity_baseline":corner_error(np.eye(3),np.linalg.inv(truth),source.shape)}
    x=np.linspace(0.,5*np.pi,96)
    base=(110+70*np.sin(x+seed*.001+variant*.03)+rng.normal(0,1,96)).clip(0,255).astype(np.uint8)
    progressive=np.tile(base,(64,1))
    shifted=np.roll(progressive,9+variant,axis=1)
    interlaced=progressive.copy(); interlaced[1::2]=shifted[1::2]
    return {"frame":interlaced if condition=="interlaced" else progressive,
            "truth":condition,"order":"top_first" if variant==0 else "bottom_first",
            "identity_baseline":False}


def case_digest(case):
    if "source" in case:
        return {"source":image_hash(case["source"]),"destination":image_hash(case["destination"]),
                "truth":case["truth"],"identity_baseline":case["identity_baseline"]}
    if "frame" in case:
        return {"frame":image_hash(case["frame"]),"truth":case["truth"],"order":case["order"],
                "identity_baseline":case["identity_baseline"]}
    return {"positive":[image_hash(f) for f in case["positive"][0]],
            "negative":[image_hash(f) for f in case["negative"][0]],
            "positive_pts":case["positive"][1],"negative_pts":case["negative"][1],
            "truth":case["truth"],"identity_baseline":case["identity_baseline"]}


def plans():
    return [{"id":f"{condition}/{seed}/{variant}","condition":condition,"seed":seed,"variant":variant,
             "input":case_digest(make_case(seed,condition,variant))}
            for condition in CONDITIONS for seed in FINAL_SEEDS for variant in (0,1)]


def score_case(plan, policy):
    condition,seed,variant=plan["condition"],plan["seed"],plan["variant"]
    case=make_case(seed,condition,variant)
    if case_digest(case)!=plan["input"]: raise ValueError("frozen input hash mismatch")
    common={"id":plan["id"],"condition":condition,"seed":seed,"variant":variant,
            "input_sha256":sha(canonical(plan["input"])),"identity_baseline":plan["input"]["identity_baseline"]}
    if condition in ("duplicate","gap","scene_cut"):
        pos=case["positive"]; neg=case["negative"]
        detected_pos={e.kind for e in detect_events(*pos,nominal_interval=.04)}
        detected_neg={e.kind for e in detect_events(*neg,nominal_interval=.04)}
        return {**common,"truth_positive":condition,"positive_detected":sorted(detected_pos),
                "negative_detected":sorted(detected_neg),"pts_gap_semantics":"observed spacing only"}
    if condition in ("clean_shake","noisy_shake"):
        e,m=actual_estimate(case)
        raw=measure(e,m,case["source"],case["destination"],source_space="source",destination_space="destination")
        decision=decide(raw,policy)
        accepted=decision["decision"]=="RELIABLE"
        inverse=np.linalg.inv(e.homography.matrix) if e.homography is not None else None
        truth_inverse=np.linalg.inv(np.asarray(case["truth"]))
        error=corner_error(inverse,truth_inverse,case["source"].shape)
        if accepted:
            transforms=[Homography(np.eye(3),"frame:0","frame:0"),Homography(inverse,"frame:1","frame:0")]
            rendered=stabilize_static([case["source"],case["destination"]],transforms,[True,True])
            assert rendered[1].action=="WARPED_ONCE"
            valid=float(rendered[1].valid_mask.mean())
        else:
            rendered=stabilize_static([case["source"],case["destination"]],
                                      [Homography(np.eye(3),"frame:0","frame:0"),None],[True,False])
            assert rendered[1].action=="NO_WARP_EXCLUDE_FUSION"
            valid=None
        return {**common,"decision":decision["decision"],"reason_codes":decision["reason_codes"],
                "error_px":error,"jitter_reduction":None if error is None else 1-error/case["identity_baseline"],
                "valid_fraction":valid,"estimate_status":e.status}
    frame=case["frame"]
    pair=separate_fields(frame,declared_order=case["order"])
    first,second=(pair.first,pair.second) if case["order"]=="top_first" else (pair.second,pair.first)
    equal=bool(np.array_equal(first,frame[0::2]) and np.array_equal(second,frame[1::2]))
    return {**common,"comb_score":comb_score(frame),"field_rows_exact":equal,
            "field_order_status":pair.order_status,"generated_order":case["order"]}


def summarize(rows):
    events={}
    for condition in ("duplicate","gap","scene_cut"):
        group=[r for r in rows if r["condition"]==condition]
        tp=sum(condition in r["positive_detected"] for r in group)
        fn=len(group)-tp
        fp=sum(condition in r["negative_detected"] for r in group)
        events[condition]={"N_positive":len(group),"N_negative":len(group),"TP":tp,"FN":fn,"FP":fp,
                           "precision":tp/(tp+fp) if tp+fp else None,"recall":tp/(tp+fn),
                           "gate":bool(tp and tp/(tp+fp)>=.98 and tp/(tp+fn)>=.98)}
    stability={}
    for condition in ("clean_shake","noisy_shake"):
        group=[r for r in rows if r["condition"]==condition]
        accepted=[r for r in group if r["decision"]=="RELIABLE"]
        stability[condition]={"N":len(group),"accepted":len(accepted),"rejected":len(group)-len(accepted),
              "max_accepted_error_px":max((r["error_px"] for r in accepted),default=None),
              "min_accepted_jitter_reduction":min((r["jitter_reduction"] for r in accepted),default=None),
              "gate":bool(accepted and all(r["error_px"]<.3 and r["jitter_reduction"]>=.8 for r in accepted))}
    pos=[r["comb_score"] for r in rows if r["condition"]=="interlaced"]
    neg=[r["comb_score"] for r in rows if r["condition"]=="progressive"]
    auc=sum(p>n for p in pos for n in neg)/(len(pos)*len(neg))
    fields={"N_interlaced":len(pos),"N_progressive":len(neg),"auc":auc,
            "all_field_rows_exact":all(r["field_rows_exact"] for r in rows if r["condition"] in ("interlaced","progressive")),
            "all_orders_honestly_declared":all(r["field_order_status"]=="DECLARED_NOT_INDEPENDENTLY_VERIFIED" for r in rows if r["condition"] in ("interlaced","progressive"))}
    fields["gate"]=fields["auc"]>.99 and fields["all_field_rows_exact"]
    return {"P5":events,"P6":stability,"P7":fields,"scope":"independent procedural sources on this Windows build only"}
