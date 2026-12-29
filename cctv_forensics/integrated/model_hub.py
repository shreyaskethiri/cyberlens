"""Unified Model Catalog, Integrity Verification, and Cross-Module Memory Coordinator (M5-M10)."""

from __future__ import annotations

import gc
import os
from typing import Any, Dict, List, Optional
import psutil


def _safe_call(loader_fn) -> Optional[Dict[str, Any]]:
    try:
        return loader_fn()
    except Exception:
        return None


def _mgr_loaded_keys(mgr: Any) -> set[str]:
    if mgr is None:
        return set()
    if hasattr(mgr, "status"):
        st = mgr.status()
        if isinstance(st, dict) and "loaded" in st:
            return {str(k) for k in st.get("loaded", [])}
    if hasattr(mgr, "list_loaded"):
        return {str(item.get("model_id", item)) if isinstance(item, dict) else str(item) for item in mgr.list_loaded()}
    if hasattr(mgr, "loaded_keys"):
        return {str(k) for k in mgr.loaded_keys()}
    cache = getattr(mgr, "_cache", None)
    if isinstance(cache, dict):
        return {str(k) for k in cache.keys()}
    return set()


def _mgr_unload(mgr: Any) -> int:
    if mgr is None:
        return 0
    for meth in ("unload_all", "unload"):
        if hasattr(mgr, meth):
            res = getattr(mgr, meth)()
            if isinstance(res, (list, tuple, set, dict)):
                return len(res)
            return int(res or 0)
    removed = 0
    lock = getattr(mgr, "_lock", None)
    cache = getattr(mgr, "_cache", None)
    if lock is not None:
        with lock:
            if isinstance(cache, dict):
                removed = len(cache)
                cache.clear()
            if hasattr(mgr, "_ov_core"):
                mgr._ov_core = None
    else:
        if isinstance(cache, dict):
            removed = len(cache)
            cache.clear()
        if hasattr(mgr, "_ov_core"):
            mgr._ov_core = None
    return removed


def get_unified_model_catalog(*, check_hash: bool = False) -> Dict[str, Any]:
    """Collect live model inventories & cache status across M5, M6, M7, M8, M9, and M10."""
    models: List[Dict[str, Any]] = []
    module_status: Dict[str, Any] = {}

    # M5
    try:
        from m5_standalone.models.registry import get_model_catalog as m5_catalog
        from m5_standalone.models.downloader import verify_model_weights as m5_verify
        from m5_standalone.inference.manager import get_inference_manager as m5_mgr

        m5_loaded = _mgr_loaded_keys(m5_mgr())
        cat5 = m5_catalog()
        for mid, sp in cat5.items():
            vr = m5_verify(mid) if check_hash else {}
            exists = sp.onnx_path.is_file() or sp.weights_path.is_file()
            models.append({
                "module": "M5",
                "model_id": sp.model_id,
                "display_name": sp.display_name,
                "task": sp.task_summary,
                "tier": "lead",
                "license": sp.license,
                "commercial_use_allowed": sp.commercial_use_allowed,
                "expected_sha256": sp.expected_sha256,
                "exists": exists,
                "verified": bool(vr.get("verified", exists)),
                "loaded_in_cache": any(sp.model_id in k for k in m5_loaded),
                "is_biometric_identity": False,
            })
        module_status["M5"] = {"count": len(cat5), "loaded": list(m5_loaded)}
    except Exception as exc:
        module_status["M5"] = {"error": str(exc)}

    # M6
    try:
        from m6_standalone.models.registry import get_model_catalog as m6_cat

        for m in m6_cat():
            models.append({
                "module": "M6",
                "model_id": m["model_id"],
                "display_name": m["display_name"],
                "task": m["task_summary"],
                "tier": "lead",
                "license": m["license"],
                "commercial_use_allowed": m.get("commercial_use_allowed", True),
                "expected_sha256": m["expected_sha256"],
                "exists": bool(m["weights_exists"] or m["onnx_exists"]),
                "verified": bool(m["weights_exists"] or m["onnx_exists"]),
                "loaded_in_cache": False,
                "is_biometric_identity": False,
            })
        module_status["M6"] = {"count": len(m6_cat())}
    except Exception as exc:
        module_status["M6"] = {"error": str(exc)}

    # M7
    try:
        from m7_standalone.models.registry import BUILTIN_M7_MODELS
        from m7_standalone.inference.manager import get_inference_manager as m7_mgr

        loaded7 = _mgr_loaded_keys(m7_mgr())
        for mid, sp in BUILTIN_M7_MODELS.items():
            exists = sp.file_path.is_file()
            models.append({
                "module": "M7",
                "model_id": mid,
                "display_name": sp.display_name,
                "task": sp.task,
                "tier": "analysis",
                "license": sp.license,
                "commercial_use_allowed": sp.commercial_use_allowed,
                "expected_sha256": sp.expected_sha256,
                "exists": exists,
                "verified": exists,
                "loaded_in_cache": any(mid in k for k in loaded7),
                "is_biometric_identity": False,
            })
        module_status["M7"] = {"count": len(BUILTIN_M7_MODELS), "loaded": list(loaded7)}
    except Exception as exc:
        module_status["M7"] = {"error": str(exc)}

    # M8
    try:
        from m8_standalone.models.registry import BUILTIN_M8_MODELS
        from m8_standalone.inference.manager import get_inference_manager as m8_mgr

        loaded8 = _mgr_loaded_keys(m8_mgr())
        for mid, sp in BUILTIN_M8_MODELS.items():
            exists = sp.file_path.is_file()
            models.append({
                "module": "M8",
                "model_id": mid,
                "display_name": sp.display_name,
                "task": sp.task,
                "tier": "analysis",
                "license": sp.license,
                "commercial_use_allowed": sp.commercial_use_allowed,
                "expected_sha256": sp.expected_sha256,
                "exists": exists,
                "verified": exists,
                "loaded_in_cache": any(mid in k for k in loaded8),
                "is_biometric_identity": False,
            })
        module_status["M8"] = {"count": len(BUILTIN_M8_MODELS), "loaded": list(loaded8)}
    except Exception as exc:
        module_status["M8"] = {"error": str(exc)}

    # M9
    try:
        from m9_standalone.models import M9_MODEL_REGISTRY, verify_all_models as m9_verify
        from m9_standalone.inference.manager import get_inference_manager as m9_mgr

        rep9 = m9_verify(check_hash=check_hash)
        loaded9 = _mgr_loaded_keys(m9_mgr())
        for mid, sp in M9_MODEL_REGISTRY.items():
            st_item = rep9["models"].get(mid, {})
            models.append({
                "module": "M9",
                "model_id": mid,
                "display_name": sp.display_name,
                "task": sp.task,
                "tier": sp.tier,
                "license": sp.license_name,
                "commercial_use_allowed": "Non-Commercial" not in sp.license_commercial_note,
                "expected_sha256": sp.expected_sha256,
                "exists": bool(st_item.get("exists", False)),
                "verified": bool(st_item.get("verified", False)),
                "loaded_in_cache": any(mid in k for k in loaded9),
                "is_biometric_identity": False,
            })
        module_status["M9"] = {"count": len(M9_MODEL_REGISTRY), "loaded": list(loaded9)}
    except Exception as exc:
        module_status["M9"] = {"error": str(exc)}

    # M10 (Strictly Vehicle-Only Appearance Re-ID; Zero Person/Face Biometrics)
    try:
        from m10_standalone.models.registry import BUILTIN_M10_MODELS
        from m10_standalone.models.extractor import _CACHED_EXTRACTORS, _SESSION_LOCK

        with _SESSION_LOCK:
            loaded10 = sorted({f"{mid}:{rt}" for (mid, rt) in _CACHED_EXTRACTORS.keys()})
            loaded10_mids = {mid for (mid, _rt) in _CACHED_EXTRACTORS.keys()}
        for mid, sp in BUILTIN_M10_MODELS.items():
            ov_bin = sp.ov_xml_path.with_suffix(".bin") if sp.ov_xml_filename else None
            ov_exists = bool(sp.ov_xml_filename and sp.ov_xml_path.is_file() and ov_bin is not None and ov_bin.is_file())
            onnx_exists = sp.onnx_path.is_file()
            exists = onnx_exists or ov_exists
            verified = exists
            if check_hash and onnx_exists:
                verified = bool(sp.to_dict(check_hash=True).get("checksum_verified", False))
            models.append({
                "module": "M10",
                "model_id": mid,
                "display_name": sp.display_name,
                "task": sp.intended_task,
                "tier": "analysis",
                "license": sp.license_name,
                "commercial_use_allowed": sp.commercial_use_allowed,
                "expected_sha256": sp.expected_onnx_sha256,
                "exists": exists,
                "verified": verified,
                "loaded_in_cache": mid in loaded10_mids,
                "is_biometric_identity": False,
            })
        module_status["M10"] = {"count": len(BUILTIN_M10_MODELS), "loaded": loaded10}
    except Exception as exc:
        module_status["M10"] = {"error": str(exc)}

    rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 1)
    by_module = {k: v.get("count", 0) for k, v in module_status.items()}
    return {
        "total_models": len(models),
        "all_files_present": all(m["exists"] for m in models),
        "process_rss_mb": rss_mb,
        "biometric_identity_enabled": False,
        "by_module": by_module,
        "modules": module_status,
        "models": models,
    }


def unload_all_model_caches(target_module: Optional[str] = None) -> Dict[str, Any]:
    """Explicitly release cached model sessions across M5-M9 to maintain bounded RAM on 16 GB Windows."""
    before_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 1)
    cleared: Dict[str, Any] = {}
    mod = target_module.upper() if target_module else None

    if mod in (None, "M5"):
        try:
            from m5_standalone.inference.manager import get_inference_manager as m5_mgr

            cleared["M5"] = _mgr_unload(m5_mgr())
        except Exception as exc:
            cleared["M5_error"] = str(exc)

    if mod in (None, "M6"):
        try:
            from m6_standalone.inference.manager import get_inference_manager as m6_mgr

            cleared["M6"] = _mgr_unload(m6_mgr())
        except Exception as exc:
            cleared["M6_error"] = str(exc)

    if mod in (None, "M7"):
        try:
            from m7_standalone.inference.manager import get_inference_manager as m7_mgr

            cleared["M7"] = _mgr_unload(m7_mgr())
        except Exception as exc:
            cleared["M7_error"] = str(exc)

    if mod in (None, "M8"):
        try:
            from m8_standalone.inference.manager import get_inference_manager as m8_mgr

            cleared["M8"] = _mgr_unload(m8_mgr())
        except Exception as exc:
            cleared["M8_error"] = str(exc)

    if mod in (None, "M9"):
        try:
            from m9_standalone.inference.manager import get_inference_manager as m9_mgr

            cleared["M9"] = _mgr_unload(m9_mgr())
        except Exception as exc:
            cleared["M9_error"] = str(exc)

    if mod in (None, "M10"):
        try:
            from m10_standalone.models.extractor import unload_all_m10_models

            cleared["M10"] = unload_all_m10_models()
        except Exception as exc:
            cleared["M10_error"] = str(exc)

    gc.collect()
    after_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 1)
    return {
        "cleared": cleared,
        "rss_before_mb": before_mb,
        "rss_after_mb": after_mb,
    }


def enforce_memory_budget(max_rss_mb: float = 6144.0) -> Optional[Dict[str, Any]]:
    """Evict cross-module LRU caches only when process RSS exceeds threshold."""
    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    if rss_mb > max_rss_mb:
        return unload_all_model_caches()
    return None
