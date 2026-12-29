"""03_SETUP_MODELS.py — Offline CYBERLENS_AI_MODELS installer & Verified Official Online Acquisition."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OFFLINE_CANDIDATES = [
    PROJECT_ROOT.parent / "CYBERLENS_AI_MODELS",
    PROJECT_ROOT / "CYBERLENS_AI_MODELS",
]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _find_offline_package(explicit_dir: str | None) -> Path | None:
    if explicit_dir:
        cand = Path(explicit_dir)
        if (cand / "model_manifest.json").is_file():
            return cand
    for cand in DEFAULT_OFFLINE_CANDIDATES:
        if (cand / "model_manifest.json").is_file():
            return cand
    return None


def _download_with_verify(url: str, dest: Path, expected_sha256: str) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "CYBERLENS-ModelInstaller/1.0"})
        with urllib.request.urlopen(req, timeout=90) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        actual = _sha256(tmp)
        if expected_sha256 and actual.lower() != expected_sha256.lower():
            tmp.unlink(missing_ok=True)
            print(f"[FAIL] SHA-256 mismatch for {dest.name}: expected {expected_sha256[:16]}..., got {actual[:16]}...")
            return False
        tmp.replace(dest)
        print(f"[PASS] Downloaded & verified {dest.name} ({actual[:12]}...)")
        return True
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        print(f"[WARN] Could not download {dest.name} from {url}: {exc}")
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="CYBERLENS Model Setup & Verification")
    ap.add_argument("--models-dir", default=None, help="Path to extracted CYBERLENS_AI_MODELS directory")
    ap.add_argument("--download-optional", action="store_true", help="Download Category B optional verified checkpoints")
    ap.add_argument("--verify-only", action="store_true", help="Verify installed model files without copying/downloading")
    ap.add_argument("--nopause", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    offline_dir = _find_offline_package(args.models_dir)
    if offline_dir is None:
        print("[INFO] Offline CYBERLENS_AI_MODELS/ folder was not found next to CYBERLENS_PROJECT.")
        manifest_file = PROJECT_ROOT / "config" / "model_manifest.json"
        if not manifest_file.is_file():
            print("[WARN] No model_manifest.json found. Place CYBERLENS_AI_MODELS beside CYBERLENS_PROJECT and re-run 03_SETUP_MODELS.bat.")
            return 1
    else:
        manifest_file = offline_dir / "model_manifest.json"
        print(f"[INFO] Found offline model package: {offline_dir}")

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    models = manifest.get("models") or []

    installed_ok = 0
    copied_cnt = 0
    missing_req = 0
    optional_missing = 0

    for entry in models:
        cat = entry["category"]
        mid = entry["model_id"]
        rel_target = entry["target_rel_path"]
        exp_sha = str(entry.get("sha256") or "").lower()
        target_path = PROJECT_ROOT / rel_target

        # Check if already present and verified
        if target_path.is_file():
            act_sha = _sha256(target_path).lower()
            if not exp_sha or act_sha == exp_sha:
                installed_ok += 1
                if args.verify_only:
                    print(f"[PASS] Verified {mid} ({target_path.name})")
                continue
            else:
                print(f"[WARN] Checksum mismatch on existing {target_path.name}; replacing if source available.")

        if args.verify_only:
            if cat == "A_REQUIRED_REDISTRIBUTABLE":
                print(f"[MISSING] Bundled core model missing: {mid} -> {rel_target}")
                if entry.get("required"):
                    missing_req += 1
            else:
                optional_missing += 1
            continue

        # Category A offline copy
        if cat == "A_REQUIRED_REDISTRIBUTABLE" and offline_dir is not None:
            src_ckpt = offline_dir / "checkpoints" / rel_target
            if src_ckpt.is_file():
                act_src = _sha256(src_ckpt).lower()
                if exp_sha and act_src != exp_sha:
                    print(f"[FAIL] Corrupted source checkpoint {src_ckpt.name}!")
                    missing_req += 1
                    continue
                target_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_ckpt, target_path)
                copied_cnt += 1
                installed_ok += 1
                print(f"[INSTALLED] {mid} -> {rel_target}")
                continue
            elif entry.get("source_url"):
                print(f"[INFO] {mid} missing from offline pack; attempting official download...")
                if _download_with_verify(entry["source_url"], target_path, exp_sha):
                    installed_ok += 1
                    continue
            if entry.get("required"):
                missing_req += 1

        # Category B verified official URL
        elif cat == "B_OPTIONAL_VERIFIED_DOWNLOAD":
            if args.download_optional and entry.get("source_url"):
                if _download_with_verify(entry["source_url"], target_path, exp_sha):
                    installed_ok += 1
                    continue
            optional_missing += 1

        # Category C restricted — never downloaded automatically
        elif cat == "C_LICENSE_RESTRICTED":
            optional_missing += 1

    print("\n=== MODEL SETUP SUMMARY ===")
    print(f"Verified / Installed:  {installed_ok} (newly copied: {copied_cnt})")
    print(f"Optional Missing:      {optional_missing} (Category B downloads or Category C manual-license models)")
    print(f"Required Missing:      {missing_req}")
    if missing_req > 0:
        print("[FAIL] Essential core checkpoints missing. Ensure CYBERLENS_AI_MODELS/ is extracted next to CYBERLENS_PROJECT/.")
        return 1
    print("[PASS] Essential core models verified for M1-M10 operation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
