"""P4 sequential preparation/calibration/frozen evaluation entry point."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import cv2
import numpy as np

from m4_standalone.p4_data import CONDITIONS, SPLITS, canonical, case_plan, sha,generate_case,corner_error,confusion,cluster_interval
from m4_standalone.p4_io import write_new,read_json,contained_output,read_verified_prefix
from m4_standalone.p4_pipeline import actual_estimate,injected_estimate
from m4_standalone.p4_reliability import measure,decide,ReliabilityPolicy
from m4_standalone.p4_replay import verify_saved_row

PROJECT=Path(__file__).resolve().parents[1]


def utc(): return datetime.now(timezone.utc).isoformat()


def source_files(project):
    files=list((project/"m4_standalone").glob("*.py"))
    files+=list((project/"tests/m4_standalone").glob("test_p4*.py"))
    files += [project/p for p in ("docs/m4/M4_PLAN.md","docs/m4/M4_THRESHOLDS.md","docs/M4_P0_CONVENTIONS.md",
        "docs/m4/P2_REGISTRATION_POLICY.md","docs/m4/P4_RELIABILITY_PROTOCOL.md")]
    return {p.relative_to(project).as_posix():sha(p.read_bytes()) for p in sorted(files)}


def environment():
    return {"python":sys.version,"executable":sys.executable,"opencv":cv2.__version__,"numpy":np.__version__,
        "platform":platform.platform(),"machine":platform.machine(),"opencv_build_sha256":sha(cv2.getBuildInformation().encode())}


def checked_corpus(project):
    corpus=read_json(project/"reports/m4_standalone/P4_CORPUS_v1.json")
    if corpus["generator_sha256"]!=sha((PROJECT/"m4_standalone/p4_data.py").read_bytes()):
        raise ValueError("P4 corpus generator drift")
    return corpus


def raw_case(plan):
    case=generate_case(plan["seed"],plan["condition"],stress=plan["split"]=="stress")
    if case["source_sha256"]!=plan["source_sha256"] or case["destination_sha256"]!=plan["destination_sha256"]:
        raise ValueError("P4 input regeneration hash mismatch")
    e,m=actual_estimate(case) if plan["mode"]=="actual_sift" else injected_estimate(case)
    raw=measure(e,m,case["source"],case["destination"],source_space="source",destination_space="destination")
    matrix=e.homography.matrix.tolist() if e.homography else None
    # Only after diagnostics/classification inputs are measured do we score truth.
    error=corner_error(matrix,case["truth"],case["source"].shape)
    identity=corner_error(np.eye(3),case["truth"],case["source"].shape)
    return {"case_id":plan["case_id"],"seed":plan["seed"],"condition":plan["condition"],"mode":plan["mode"],
        "split":plan["split"],"source_sha256":case["source_sha256"],"destination_sha256":case["destination_sha256"],
        "matrix":matrix,"truth":case["truth"].tolist(),"error_px":error,"identity_baseline_px":identity,
        "estimate_status":e.status,"estimator_failure":e.failure_code,"raw":raw,
        "estimate_replay":{"inlier_mask":e.inlier_mask.tolist(),
            "inlier_count":e.inlier_count,"median_residual_px":e.median_inlier_residual_px,
            "rmse_residual_px":e.rmse_inlier_residual_px,"max_residual_px":e.max_inlier_residual_px,
            "matching_metadata":m.metadata,"matching_status":m.status,
            "residuals_px":[float(v) if np.isfinite(v) else None for v in e.residuals_px],
            "diagnostics":e.diagnostics,"matches":[asdict(v) for v in m.matches],
            "undefined_residual_policy":"null only for non-inlier/filtered invalid projections, never a zero residual"}}


def collect(project,split):
    corpus=checked_corpus(project); files=source_files(PROJECT)
    target=project/f"reports/m4_standalone/P4_{split}_v1.jsonl"
    target=contained_output(project,target)
    rows=[]
    cv2.setNumThreads(1); cv2.ocl.setUseOpenCL(False)
    with target.open("xb") as f:
        for i,plan in enumerate(corpus["partitions"][split]):
            row=raw_case(plan); f.write(canonical(row)+b"\n");f.flush();os.fsync(f.fileno());rows.append(row)
            if (i+1)%24==0: print(f"P4_{split.upper()}={i+1}/{len(corpus['partitions'][split])}",flush=True)
    if files!=source_files(PROJECT): raise ValueError("P4 sources changed during collection")
    return rows


def classify_rows(rows,policy):
    return [{**r,"classification":decide(r["raw"],policy),"decision":decide(r["raw"],policy)["decision"]} for r in rows]


def calibration(project=PROJECT):
    development=collect(project,"development")
    rows=collect(project,"calibration")
    table=[]
    for index,values in enumerate(itertools.product((.75,.90,.97),(.50,.75),(.25,.50),(.85,.98))):
        p=ReliabilityPolicy(*values)
        cal=confusion(classify_rows(rows,p)); dev=confusion(classify_rows(development,p))
        table.append({"index":index,"policy":asdict(p),"calibration":cal,"development":dev})
    choices=[r for r in table if r["calibration"]["FR"]==0 and r["calibration"]["accepted"]>0]
    if not choices:
        write_new(project,project/"reports/m4_standalone/P4_CALIBRATION_v1.json",{"status":"NO-GO","candidates":table})
        print("P4_CALIBRATION=NO-GO",flush=True);return None
    selected=sorted(choices,key=lambda r:(-r["calibration"]["TR"],r["index"]))[0]
    policy=ReliabilityPolicy(**selected["policy"])
    report={"status":"PASS","selection":"zero calibration FR; maximum TR; fixed-grid-order tie break",
        "candidates":table,"selected":selected,"calibration_cluster_interval":cluster_interval(classify_rows(rows,policy)),
        "by_condition":{c:confusion([r for r in classify_rows(rows,policy) if r["condition"]==c]) for c in CONDITIONS}}
    write_new(project,project/"reports/m4_standalone/P4_CALIBRATION_v1.json",report)
    record={"schema":"ps09.m4.p4.policy.v1","selected":selected["policy"],"created_utc":utc(),
        "project_root":str(project.resolve()),
        "calibration_sha256":sha((project/"reports/m4_standalone/P4_calibration_v1.jsonl").read_bytes()),
        "corpus_sha256":sha((project/"reports/m4_standalone/P4_CORPUS_v1.json").read_bytes()),
        "source_sha256":source_files(project),"runtime":environment(),"owner_metric_approval":True}
    write_new(project,project/"reports/m4_standalone/P4_POLICY_v1.json",record)
    print("P4_CALIBRATION=PASS; POLICY="+json.dumps(selected["policy"]),flush=True)
    return record


def freeze(project=PROJECT):
    policy=read_json(project/"reports/m4_standalone/P4_POLICY_v1.json")
    current=source_files(project)
    changed={r:{"calibration":policy["source_sha256"].get(r),"execution":current.get(r)} for r in set(policy["source_sha256"])|set(current)
             if policy["source_sha256"].get(r)!=current.get(r)}
    permitted={"m4_standalone/p4_experiment.py","m4_standalone/p4_replay.py","tests/m4_standalone/test_p4_io.py"}
    if set(changed)-permitted:raise ValueError("classifier/data/policy changed after calibration")
    snapshot=project/"reports/m4_standalone/P4_SOURCE_v1"
    snapshot.mkdir(exist_ok=False)
    files=current
    for rel in files:
        dst=snapshot/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(project/rel,dst)
    for rel in ("reports/m4_standalone/P4_POLICY_v1.json","reports/m4_standalone/P4_CORPUS_v1.json"):
        dst=snapshot/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(project/rel,dst)
    git=subprocess.run(["git","-C",str(project),"rev-parse","HEAD"],capture_output=True,text=True,timeout=20,check=True).stdout.strip()
    tracked={rel:bool(subprocess.run(["git","-C",str(project),"ls-files","--",rel],capture_output=True,text=True,timeout=20,check=True).stdout.strip()) for rel in files}
    state={"schema":"ps09.m4.p4.source.v1","files":files,"git_head":git,"tracked":tracked,
        "post_calibration_replay_security_changes":changed,
        "change_scope":"saved-result replay hardening only; classifier, corpus, metrics and selected parameters unchanged",
        "project_root":str(project.resolve()),
        "runtime":environment(),"policy_file_sha256":sha((project/"reports/m4_standalone/P4_POLICY_v1.json").read_bytes()),
        "corpus_file_sha256":policy["corpus_sha256"]}
    write_new(project,project/"reports/m4_standalone/P4_SOURCE_STATE_v1.json",state)
    write_new(project,snapshot/"SOURCE_STATE.json",state)
    print("P4_FROZEN_POLICY_SHA256="+state["policy_file_sha256"],flush=True)


def verify_frozen(project,snapshot,state):
    if PROJECT!=snapshot.resolve(): raise ValueError("P4 execution is not from frozen source")
    if project.resolve()!=Path(state["project_root"]):raise ValueError("P4 project/output root mismatch")
    if source_files(snapshot)!=state["files"] or environment()!=state["runtime"]: raise ValueError("P4 frozen source/runtime drift")
    for rel,k in (("P4_POLICY_v1.json","policy_file_sha256"),("P4_CORPUS_v1.json","corpus_file_sha256")):
        if sha((project/"reports/m4_standalone"/rel).read_bytes())!=state[k]: raise ValueError("P4 policy/corpus drift")


def run_final(project,snapshot,split="final",*,resume=False):
    state=read_json(snapshot/"SOURCE_STATE.json");verify_frozen(project,snapshot,state)
    corpus=checked_corpus(project); record=read_json(project/"reports/m4_standalone/P4_POLICY_v1.json")
    policy=ReliabilityPolicy(**record["selected"])
    target=project/f"reports/m4_standalone/P4_{split.upper()}_v1"
    contained_output(project,target)
    plans=corpus["partitions"][split]
    if resume:
        if (target/"END.json").exists() or (target/"SUMMARY.json").exists():raise ValueError("completed P4 attempt cannot resume")
        start=read_json(target/"START.json")
        if start["policy_sha256"]!=state["policy_file_sha256"] or start["source_sha256"]!=sha(canonical(state)):raise ValueError("P4 resume source/policy mismatch")
        rows=read_verified_prefix(target/"rows.jsonl",plans)
        for r,plan in zip(rows,plans):verify_saved_row(r,plan,policy)
        write_new(project,target/"RESUME.json",{"utc":utc(),"preserved_rows":len(rows),"prefix_sha256":sha((target/"rows.jsonl").read_bytes())})
    else:
        target.mkdir(exist_ok=False)
        write_new(project,target/"START.json",{"utc":utc(),"split":split,"policy_sha256":state["policy_file_sha256"],"source_sha256":sha(canonical(state)),"command":sys.argv})
        rows=[]
    first=len(rows);cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
    with (target/"rows.jsonl").open("ab" if resume else "xb") as f:
        for i,plan in enumerate(plans[first:],start=first):
            if i%24==0:verify_frozen(project,snapshot,state)
            r=raw_case(plan);r["classification"]=decide(r["raw"],policy);r["decision"]=r["classification"]["decision"]
            r["row_sha256"]=sha(canonical(r));f.write(canonical(r)+b"\n");f.flush();os.fsync(f.fileno());rows.append(r)
            if (i+1)%24==0:print(f"P4_{split.upper()}={i+1}/{len(corpus['partitions'][split])}",flush=True)
    verify_frozen(project,snapshot,state)
    summary={"confusion":confusion(rows),"cluster_interval":cluster_interval(rows),
        "by_condition":{c:confusion([r for r in rows if r["condition"]==c]) for c in CONDITIONS},
        "by_mode":{m:confusion([r for r in rows if r["mode"]==m]) for m in ("actual_sift","controlled_wrong")},
        "by_motion":{b:confusion([r for r in rows if ("lt1" if r["identity_baseline_px"]<1 else "1_to5" if r["identity_baseline_px"]<=5 else "5_to20" if r["identity_baseline_px"]<=20 else "gt20")==b])
            for b in ("lt1","1_to5","5_to20","gt20") if any(("lt1" if r["identity_baseline_px"]<1 else "1_to5" if r["identity_baseline_px"]<=5 else "5_to20" if r["identity_baseline_px"]<=20 else "gt20")==b for r in rows)},
        "rows_sha256":sha((target/"rows.jsonl").read_bytes()),"status":"PASS" if confusion(rows)["empirical_gate"] else "NO-GO",
        "scope":"procedural constructed population only; no real-world acceptance claim","split":split}
    write_new(project,target/"SUMMARY.json",summary)
    write_new(project,target/"END.json",{"utc":utc(),"rows":len(rows),"status":summary["status"]})
    print("P4_"+split.upper()+"_RESULT="+summary["status"]+"; "+json.dumps(summary["confusion"]),flush=True)
    return summary


def prepare(project: Path = PROJECT) -> dict:
    splits={name:case_plan(name) for name in SPLITS}
    for a,rows in splits.items():
        ah={r["source_sha256"] for r in rows}
        for b,other in splits.items():
            if a!=b and ah&{r["source_sha256"] for r in other}:
                raise ValueError("P4 shared source between partitions")
    p2=json.loads((project/"reports/m4_standalone/P2_5_PROTOCOL_v1.json").read_bytes())
    old={r["source_image_sha256"] for r in p2["cases"]}
    if any(old & {r["source_sha256"] for r in rows} for rows in splits.values()):
        raise ValueError("P4 reuses P2 image sources")
    result={"schema":"ps09.m4.p4.corpus.v1","partitions":splits,
        "counts":{n:len(rows) for n,rows in splits.items()},"conditions":list(CONDITIONS),
        "source_isolation":"PASS","P2_source_hash_overlap":0,"truth":"explicit source->destination background-plane homography",
        "photographic_sources":[],"procedural_only":True,"formal_case_count_per_condition":200,
        "protocol_document_sha256":sha((project/"docs/m4/P4_RELIABILITY_PROTOCOL.md").read_bytes()),
        "generator_sha256":sha((project/"m4_standalone/p4_data.py").read_bytes())}
    write_new(project,project/"reports/m4_standalone/P4_CORPUS_v1.json",result)
    print("P4_CORPUS_READY="+json.dumps(result["counts"]),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","calibrate","freeze","heldout","stress","resume"))
    parser.add_argument("--project",type=Path,default=PROJECT)
    parser.add_argument("--snapshot",type=Path)
    parser.add_argument("--split",choices=("final","stress"),default="final")
    args=parser.parse_args()
    if args.mode=="prepare":prepare(args.project)
    elif args.mode=="calibrate":calibration(args.project)
    elif args.mode=="freeze":freeze(args.project)
    else:
        result=run_final(args.project,args.snapshot,args.split if args.mode=="resume" else "final" if args.mode=="heldout" else "stress",resume=args.mode=="resume")
        return 0 if result["status"]=="PASS" else 20
    return 0


if __name__=="__main__": raise SystemExit(main())
