#!/usr/bin/env python3
"""Render the README test results from pytest's JUnit XML report."""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


START = "<!-- TEST_RESULTS_START -->"
END = "<!-- TEST_RESULTS_END -->"


def _duration(value: str | None) -> str:
    try:
        return f"{float(value or 0):.3f}s"
    except ValueError:
        return "unknown"


def _summary(root: ET.Element) -> tuple[int, int, int, int]:
    cases = list(root.iter("testcase"))
    skipped = sum(case.find("skipped") is not None for case in cases)
    failed = sum(case.find("failure") is not None for case in cases)
    errors = sum(case.find("error") is not None for case in cases)
    passed = len(cases) - skipped - failed - errors
    return len(cases), passed, failed + errors, skipped


def render(xml_path: Path) -> str:
    root = ET.parse(xml_path).getroot()
    cases = list(root.iter("testcase"))
    if not cases:
        raise ValueError(f"JUnit report contains no test cases: {xml_path}")
    total, passed, failed, skipped = _summary(root)
    lines = [
        START,
        f"**JUnit result:** {total} tests, {passed} passed, {failed} failed or errored, {skipped} skipped.",
        "",
        "| Suite | Test | Result | Time | Detail |",
        "| --- | --- | :---: | ---: | --- |",
    ]
    for case in cases:
        suite = (case.get("classname") or "unknown").rsplit(".", 1)[-1]
        test = case.get("name") or "unknown"
        skip = case.find("skipped")
        failure = case.find("failure")
        error = case.find("error")
        if skip is not None:
            result = "SKIP"
            detail = skip.get("message") or (skip.text or "").strip()
        elif failure is not None:
            result = "FAIL"
            detail = failure.get("message") or (failure.text or "").strip()
        elif error is not None:
            result = "ERROR"
            detail = error.get("message") or (error.text or "").strip()
        else:
            result = "PASS"
            detail = ""
        detail = " ".join(detail.split()).replace("|", "\\|")
        if len(detail) > 180:
            detail = detail[:177] + "..."
        suite = suite.replace("|", "\\|").replace("`", "\\`")
        test = test.replace("|", "\\|").replace("`", "\\`")
        lines.append(
            f"| `{suite}` | `{test}` | **{result}** | "
            f"{_duration(case.get('time'))} | {detail} |"
        )
    lines.extend([END, ""])
    return "\n".join(lines)


def _load_cases(xml_path: Path) -> dict[tuple[str, str], ET.Element]:
    root = ET.parse(xml_path).getroot()
    cases = {}
    for case in root.iter("testcase"):
        key = (case.get("classname") or "unknown", case.get("name") or "unknown")
        cases[key] = case
    return cases


def _profile_result(case: ET.Element | None, missing_reason: str) -> tuple[str, str]:
    if case is None:
        return "NOT RUN", missing_reason
    for tag, label in (("failure", "FAIL"), ("error", "NOT RUN"), ("skipped", "NOT RUN")):
        node = case.find(tag)
        if node is not None:
            detail = node.get("message") or (node.text or "").strip() or tag
            return label, " ".join(detail.split())
    return "PASS", ""


def render_profiles(quick_path: Path, required_path: Path) -> str:
    quick = _load_cases(quick_path)
    required = _load_cases(required_path)
    keys = sorted(set(quick) | set(required))
    if not keys:
        raise ValueError("JUnit reports contain no test cases")
    q_pass = q_fail = q_not_run = 0
    r_pass = r_fail = r_not_run = 0
    lines = [
        START,
        "| Suite | Test | Quick profile | Required profile | Reason / detail |",
        "| --- | --- | :---: | :---: | --- |",
    ]
    for key in keys:
        q_case, r_case = quick.get(key), required.get(key)
        q_status, q_detail = _profile_result(q_case, "Deselected by quick-profile marker expression")
        r_status, r_detail = _profile_result(r_case, "Not present in required-profile JUnit report")
        q_pass += q_status == "PASS"; q_fail += q_status == "FAIL"; q_not_run += q_status == "NOT RUN"
        r_pass += r_status == "PASS"; r_fail += r_status == "FAIL"; r_not_run += r_status == "NOT RUN"
        details = []
        if q_detail:
            details.append(f"quick: {q_detail}")
        if r_detail:
            details.append(f"required: {r_detail}")
        suite = key[0].rsplit(".", 1)[-1].replace("|", "\\|")
        test = key[1].replace("|", "\\|").replace("`", "\\`")
        detail = "; ".join(details).replace("|", "\\|")
        if len(detail) > 240:
            detail = detail[:237] + "..."
        lines.append(f"| `{suite}` | `{test}` | **{q_status}** | **{r_status}** | {detail} |")
    lines[1:1] = [
        f"**Quick profile:** {q_pass} passed, {q_fail} failed, {q_not_run} not run (deselected or otherwise missing).",
        f"**Required profile:** {r_pass} passed, {r_fail} failed, {r_not_run} not run (integration errors/skips include the reason below).",
        "",
    ]
    lines.extend([END, ""])
    return "\n".join(lines)


def update_readme(readme_path: Path, block: str) -> None:
    text = readme_path.read_text(encoding="utf-8")
    start = text.find(START)
    end = text.find(END)
    if start < 0 or end < start:
        raise ValueError(f"README must contain {START} and {END} markers")
    end += len(END)
    readme_path.write_text(text[:start] + block.rstrip() + text[end:], encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--junit", type=Path, default=Path("reports/junit.xml"))
    parser.add_argument("--quick-junit", type=Path)
    parser.add_argument("--required-junit", type=Path)
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    args = parser.parse_args()
    try:
        if bool(args.quick_junit) != bool(args.required_junit):
            raise ValueError("--quick-junit and --required-junit must be supplied together")
        block = (
            render_profiles(args.quick_junit, args.required_junit)
            if args.quick_junit and args.required_junit
            else render(args.junit)
        )
        update_readme(args.readme, block)
    except (OSError, ET.ParseError, ValueError) as exc:
        print(f"acceptance table generation failed: {exc}", file=sys.stderr)
        return 1
    source = (
        f"{args.quick_junit} and {args.required_junit}"
        if args.quick_junit and args.required_junit
        else str(args.junit)
    )
    print(f"Updated {args.readme} from {source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
