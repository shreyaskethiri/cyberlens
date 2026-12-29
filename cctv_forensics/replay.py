"""Run an M3 replay bundle in a separate Python process."""

import argparse
import json
import sys

from cctv_forensics.m3_engine.replay import ReplayEnvironmentError, ReplayManager


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Re-run and verify an M3 recipe bundle")
    parser.add_argument("bundle", help="Path to a CCTVFORENSIC-REPLAY-v2 JSON bundle")
    parser.add_argument(
        "--evidence",
        help="Original evidence path; defaults to source_evidence_path in the bundle",
    )
    args = parser.parse_args(argv)

    try:
        with open(args.bundle, "r", encoding="utf-8") as stream:
            bundle = json.load(stream)
        result = ReplayManager.replay_bundle(bundle, evidence_path=args.evidence)
    except (OSError, json.JSONDecodeError, ReplayEnvironmentError, ValueError) as exc:
        result = {
            "status": "FAIL",
            "failure_type": "REPLAY_UNAVAILABLE_OR_INVALID",
            "reason": str(exc),
        }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 1 if result.get("status") == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
