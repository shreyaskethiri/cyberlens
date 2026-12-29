"""Exclusive bounded P4 report I/O; not a privileged filesystem boundary."""
from pathlib import Path
import json
import os
import stat
from m4_standalone.p4_data import canonical
from m4_standalone.p4_data import sha


def contained_output(project: Path, target: Path) -> Path:
    root = (project/"reports/m4_standalone").absolute()
    target = target.absolute()
    if target == root or not target.is_relative_to(root): raise ValueError("P4 output escaped reports")
    for p in (target, *target.parents):
        if p.exists() or p.is_symlink():
            info = p.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info,"st_file_attributes",0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError("P4 output reparse point")
    if not target.resolve().is_relative_to(root.resolve()): raise ValueError("P4 output redirection")
    return target


def write_new(project: Path, target: Path, value: object) -> None:
    target = contained_output(project,target)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("xb") as f:
        f.write(canonical(value)+b"\n"); f.flush(); os.fsync(f.fileno())


def read_json(path: Path, max_bytes: int = 20_000_000) -> object:
    if path.stat().st_size > max_bytes: raise ValueError("P4 record size limit")
    raw = path.read_bytes()
    def pairs(items):
        d={}
        for k,v in items:
            if k in d: raise ValueError("duplicate JSON key")
            d[k]=v
        return d
    return json.loads(raw,object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def read_verified_prefix(path: Path, plans: list[dict], *, max_line_bytes: int = 1_000_000) -> list[dict]:
    """Preserve and validate complete prefix rows; never truncate/repair them."""
    rows=[]
    with path.open("rb") as f:
        while True:
            line=f.readline(max_line_bytes+1)
            if not line:break
            if len(line)>max_line_bytes or not line.endswith(b"\n"):raise ValueError("partial/oversized P4 ledger row")
            row=json.loads(line)
            if len(rows)>=len(plans):raise ValueError("unexpected extra P4 ledger row")
            unsigned=dict(row);expected=unsigned.pop("row_sha256",None)
            if sha(canonical(unsigned))!=expected:raise ValueError("P4 ledger row hash mismatch")
            plan=plans[len(rows)]
            if (row["case_id"]!=plan["case_id"] or row["source_sha256"]!=plan["source_sha256"]
                or row["destination_sha256"]!=plan["destination_sha256"]):raise ValueError("P4 ledger prefix order/input mismatch")
            rows.append(row)
    return rows
