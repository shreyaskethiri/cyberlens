"""Acquire and Verify Genuine Pretrained M9 Models (YuNet, SCRFD-OpenImages, GFPGANv1.4, CodeFormer)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.request

MODELS_ROOT = Path(__file__).resolve().parent
ONNX_DIR = MODELS_ROOT / "onnx"
WEIGHTS_DIR = MODELS_ROOT / "weights"
REF_GFP = MODELS_ROOT / "_upstream_ref" / "gfpgan"
REF_CF = MODELS_ROOT / "_upstream_ref" / "codeformer"

ASSETS = [
    (
        ONNX_DIR / "face_detection_yunet_2023mar.onnx",
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    ),
    (
        ONNX_DIR / "scrfd_500m_bn_fp32.onnx",
        "https://huggingface.co/jeandudey/scrfd-500m-bn/resolve/main/scrfd_500m_bn-fp32.onnx",
    ),
    (
        WEIGHTS_DIR / "GFPGANv1.4.pth",
        "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
    ),
    (
        WEIGHTS_DIR / "codeformer.pth",
        "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
    ),
    # Clean pure-PyTorch upstream code + license files (no basicsr/facexlib bloat or identity recognition!)
    (
        REF_GFP / "LICENSE",
        "https://raw.githubusercontent.com/TencentARC/GFPGAN/master/LICENSE",
    ),
    (
        REF_GFP / "gfpganv1_clean_arch.py",
        "https://raw.githubusercontent.com/TencentARC/GFPGAN/master/gfpgan/archs/gfpganv1_clean_arch.py",
    ),
    (
        REF_GFP / "stylegan2_clean_arch.py",
        "https://raw.githubusercontent.com/TencentARC/GFPGAN/master/gfpgan/archs/stylegan2_clean_arch.py",
    ),
    (
        REF_GFP / "stylegan2_bilinear_arch.py",
        "https://raw.githubusercontent.com/TencentARC/GFPGAN/master/gfpgan/archs/stylegan2_bilinear_arch.py",
    ),
    (
        REF_CF / "LICENSE",
        "https://raw.githubusercontent.com/sczhou/CodeFormer/master/LICENSE",
    ),
    (
        REF_CF / "codeformer_arch.py",
        "https://raw.githubusercontent.com/sczhou/CodeFormer/master/basicsr/archs/codeformer_arch.py",
    ),
    (
        REF_CF / "vqgan_arch.py",
        "https://raw.githubusercontent.com/sczhou/CodeFormer/master/basicsr/archs/vqgan_arch.py",
    ),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        while True:
            b = fp.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download_all() -> dict:
    results = {}
    for dest, url in ASSETS:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.is_file() or dest.stat().st_size == 0:
            req = urllib.request.Request(url, headers={"User-Agent": "PS09-M9-Setup/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 512)
                    if not chunk:
                        break
                    out.write(chunk)
        results[str(dest.relative_to(MODELS_ROOT))] = {
            "url": url,
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        }
    return results


if __name__ == "__main__":
    summary = download_all()
    print(json.dumps(summary, indent=2))
