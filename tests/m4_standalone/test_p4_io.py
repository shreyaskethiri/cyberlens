"""Disposable P4 output/manifest safety tests; no protected files touched."""
import json
from pathlib import Path
import pytest
from m4_standalone.p4_io import contained_output,write_new,read_json
from m4_standalone.p4_io import read_verified_prefix
from m4_standalone.p4_data import canonical,sha


def test_synthetic_p4_exclusive_output_and_traversal(tmp_path):
    p=tmp_path/"reports/m4_standalone/P4_fixture.json"
    write_new(tmp_path,p,{"synthetic":True})
    assert read_json(p)=={"synthetic":True}
    with pytest.raises(FileExistsError): write_new(tmp_path,p,{"overwrite":True})
    with pytest.raises(ValueError): contained_output(tmp_path,tmp_path/"outside.json")
    with pytest.raises(ValueError): contained_output(tmp_path,tmp_path/"reports/m4_standalone/../escape.json")


def test_synthetic_p4_parser_limits_and_duplicate_fields(tmp_path):
    p=tmp_path/"record.json"
    p.write_text('{"a":1,"a":2}')
    with pytest.raises(ValueError): read_json(p)
    p.write_text('{"a":NaN}')
    with pytest.raises(ValueError): read_json(p)
    p.write_text(' '*100)
    with pytest.raises(ValueError): read_json(p,max_bytes=10)


def test_synthetic_p4_symlink_output_refused(tmp_path):
    outside=tmp_path/"outside"; outside.mkdir()
    root=tmp_path/"reports/m4_standalone"; root.mkdir(parents=True)
    link=root/"redirect"
    try: link.symlink_to(outside,target_is_directory=True)
    except OSError as exc: pytest.skip("symlink fixture denied: "+str(exc))
    with pytest.raises(ValueError): contained_output(tmp_path,link/"write.json")


def test_synthetic_p4_interrupted_prefix_recovery_is_read_only(tmp_path):
    plans=[{"case_id":str(i),"source_sha256":"source"+str(i),"destination_sha256":"dest"+str(i)} for i in range(3)]
    p=tmp_path/"partial.jsonl"
    row=dict(plans[0]);row["row_sha256"]=sha(canonical(row))
    original=canonical(row)+b"\n";p.write_bytes(original)
    assert read_verified_prefix(p,plans)==[row]
    assert p.read_bytes()==original  # No rewriting or dropping unfavorable rows.
    p.write_bytes(original+b'{"partial":')
    with pytest.raises(ValueError,match="partial"):read_verified_prefix(p,plans)
    assert p.read_bytes()==original+b'{"partial":'
    p.write_bytes(original.replace(b'source0',b'source9'))
    with pytest.raises(ValueError,match="hash"):read_verified_prefix(p,plans)


def test_synthetic_p4_replay_remeasures_resigned_fabricated_diagnostics():
    from copy import deepcopy
    from m4_standalone.p4_data import generate_case
    from m4_standalone.p4_experiment import raw_case
    from m4_standalone.p4_reliability import ReliabilityPolicy,decide
    from m4_standalone.p4_replay import verify_saved_row
    case=generate_case(81,"clean")
    plan={"case_id":"synthetic/81/clean/controlled_wrong","seed":81,"condition":"clean","mode":"controlled_wrong",
          "split":"development","source_sha256":case["source_sha256"],"destination_sha256":case["destination_sha256"],"truth":case["truth"].tolist()}
    policy=ReliabilityPolicy(); row=raw_case(plan)
    row["classification"]=decide(row["raw"],policy);row["decision"]=row["classification"]["decision"]
    assert verify_saved_row(row,plan,policy)
    bad=deepcopy(row);bad["raw"].update(correlation=1.,ecc_fixed_transform=1.,tile_correlations=[1.]*16)
    bad["classification"]=decide(bad["raw"],policy);bad["decision"]=bad["classification"]["decision"]
    assert bad["decision"]=="RELIABLE"  # Why rehashing/flag checking alone is insufficient.
    bad["row_sha256"]=sha(canonical(bad))
    with pytest.raises(ValueError,match="record/input/policy"):verify_saved_row(bad,plan,policy)
