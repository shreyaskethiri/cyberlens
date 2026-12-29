"""Model-version-isolated FAISS IndexFlatIP persistence and similarity search."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _load_faiss():
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import faiss  # noqa: WPS433
    return faiss


def _safe_slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text)


class CaseFaissIndexManager:
    """Maintains persistent FAISS IndexFlatIP indices isolated per (case_id, model_id, model_version, variant)."""

    def __init__(self, index_root: Path) -> None:
        self.index_root = Path(index_root)
        self.index_root.mkdir(parents=True, exist_ok=True)

    def _artifact_paths(self, case_id: str, model_id: str, model_version: str, variant: str) -> tuple[Path, Path]:
        slug = f"{_safe_slug(case_id)}__{_safe_slug(model_id)}__{_safe_slug(model_version)}__{_safe_slug(variant)}"
        return (
            self.index_root / f"{slug}.faiss",
            self.index_root / f"{slug}.meta.json",
        )

    def build_and_persist(
        self,
        case_id: str,
        model_id: str,
        model_version: str,
        model_sha256: str,
        variant: str,
        embedding_dim: int,
        entries: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Build IndexFlatIP from L2-normalized embeddings and persist index + ID mapping to disk."""
        faiss = _load_faiss()
        idx_path, meta_path = self._artifact_paths(case_id, model_id, model_version, variant)
        index = faiss.IndexFlatIP(embedding_dim)
        id_map: List[Dict[str, Any]] = []

        if entries:
            vecs = []
            for e in entries:
                v = np.asarray(e["vector"], dtype=np.float32).reshape(-1)
                if v.shape[0] != embedding_dim:
                    raise ValueError(
                        f"Embedding dimension mismatch for {e.get('global_track_uid')}: got {v.shape[0]}, expected {embedding_dim}"
                    )
                norm = float(np.linalg.norm(v))
                if norm > 1e-12:
                    v = (v / norm).astype(np.float32)
                vecs.append(v)
                id_map.append(
                    {
                        "faiss_pos": len(id_map),
                        "embedding_id": e["embedding_id"],
                        "global_track_uid": e["global_track_uid"],
                        "camera_id": e.get("metadata", {}).get("camera_id"),
                    }
                )
            mat = np.stack(vecs, axis=0).astype(np.float32)
            index.add(mat)

        faiss.write_index(index, str(idx_path))
        meta = {
            "case_id": case_id,
            "model_id": model_id,
            "model_version": model_version,
            "model_sha256": model_sha256,
            "variant": variant,
            "embedding_dim": embedding_dim,
            "ntotal": int(index.ntotal),
            "entries": id_map,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {
            "index_path": str(idx_path),
            "meta_path": str(meta_path),
            "ntotal": int(index.ntotal),
        }

    def query(
        self,
        case_id: str,
        model_id: str,
        model_version: str,
        model_sha256: str,
        variant: str,
        query_vector: np.ndarray,
        top_k: int = 25,
    ) -> List[Dict[str, Any]]:
        """Query persisted FAISS index, verifying exact model SHA-256 isolation."""
        idx_path, meta_path = self._artifact_paths(case_id, model_id, model_version, variant)
        if not idx_path.is_file() or not meta_path.is_file():
            return []

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("model_sha256") != model_sha256 or meta.get("model_id") != model_id:
            raise ValueError(
                f"FAISS model version/checksum mismatch ({meta.get('model_sha256')} != {model_sha256}); rebuild required."
            )

        faiss = _load_faiss()
        index = faiss.read_index(str(idx_path))
        if index.ntotal == 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        norm = float(np.linalg.norm(q))
        if norm > 1e-12:
            q = (q / norm).astype(np.float32)

        k = min(max(1, top_k), int(index.ntotal))
        scores, indices = index.search(q, k)
        entries = meta.get("entries") or []
        results: List[Dict[str, Any]] = []
        for sc, pos in zip(scores[0].tolist(), indices[0].tolist()):
            if pos < 0 or pos >= len(entries):
                continue
            item = dict(entries[pos])
            item["cosine_similarity"] = round(float(sc), 6)
            results.append(item)
        return results
