#!/usr/bin/env python3
"""Generate FIX_REPORT.md from reports/remediation_status.json and captured command output."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "reports" / "remediation_status.json"
REPORT = ROOT / "FIX_REPORT.md"


def read_output(name: str) -> str:
    path = ROOT / "reports" / name
    return path.read_text(encoding="utf-8", errors="replace").strip()


def main() -> int:
    data = json.loads(STATUS.read_text(encoding="utf-8-sig"))
    items = data.get("items", [])
    ids = [item["id"] for item in items]
    if len(ids) != len(set(ids)):
        raise SystemExit("status file contains duplicate item IDs")
    lines = [
        "# Fix and Verification Report",
        "",
        "Generated from `reports/remediation_status.json`. Statuses reflect command output and code evidence currently recorded in this workspace. `NOT PROVEN` means the requested proof is absent; `COULD NOT RUN` means an external prerequisite failed; `PARTIAL` records incomplete scope or available instructions.",
        "",
        "## Current request status",
        "",
        "| Item | Status | Result / limitation | Evidence |",
        "| --- | --- | --- | --- |",
    ]
    for item in items:
        evidence = item.get("evidence", [])
        commits = item.get("commits", [])
        if item.get("commit"):
            commits.append(item["commit"])
        refs = evidence + ([f"commit `{c}`" for c in commits])
        detail = item["summary"].replace("|", "\\|")
        lines.append(f"| {item['id']} | **{item['status']}** | {detail} | {', '.join(refs)} |")
    lines.extend([
        "",
        "## Captured environment and history",
        "",
        "### `python -m pip freeze`",
        "",
        "```text",
        read_output("final-pip-freeze.txt"),
        "```",
        "",
        "### `ffmpeg -version`",
        "",
        "```text",
        read_output("final-ffmpeg-version.txt"),
        "```",
        "",
        "### `git log --oneline -20`",
        "",
        "The history snapshot is captured immediately before the report-generation commit; it cannot contain the commit that stores this generated report without changing the snapshot again.",
        "",
        "```text",
        read_output("final-git-log.txt"),
        "```",
        "",
    ])
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated {REPORT} from {STATUS}")
    print(f"Items: {len(items)}; unique IDs: {len(set(ids))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
