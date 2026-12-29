"""End-to-end M10 pipeline orchestration and persistent background job execution."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2

from m10_standalone.clock.synchronizer import track_global_window
from m10_standalone.core.types import M10Profile
from m10_standalone.ingestion.plate_adapter import attach_m8_plates_to_tracks
from m10_standalone.ingestion.track_adapter import ingest_m7_tracks_for_recording
from m10_standalone.models.extractor import VehicleReIDExtractor
from m10_standalone.models.registry import get_m10_model_spec
from m10_standalone.registry.case_store import M10CaseStore
from m10_standalone.retrieval.correlator import (
    compute_config_fingerprint,
    correlate_case_vehicles,
    profile_parameters,
)
from m10_standalone.retrieval.faiss_index import CaseFaissIndexManager


DEFAULT_WORKSPACE_DIR = Path(__file__).resolve().parent.parent / "workspace"


class M10PipelineRunner:
    """Executes ingestion, quality selection, Re-ID embedding, FAISS indexing, and ranking."""

    def __init__(
        self,
        store: Optional[M10CaseStore] = None,
        workspace_dir: Optional[str | Path] = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir) if workspace_dir else DEFAULT_WORKSPACE_DIR
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.store = store or M10CaseStore(self.workspace_dir / "m10_cases.db")
        self.crop_cache_dir = self.workspace_dir / "crop_cache"
        self.faiss_dir = self.workspace_dir / "faiss"
        self.export_dir = self.workspace_dir / "exports"
        self.faiss_manager = CaseFaissIndexManager(self.faiss_dir)
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="m10-worker")
        self._exec_lock = threading.Lock()

    def build_case_fingerprint(self, case_id: str, profile: M10Profile, model_id: str) -> str:
        recordings = self.store.list_recordings(case_id)
        cameras = self.store.list_cameras(case_id)
        edges = self.store.list_topology_edges(case_id)
        return compute_config_fingerprint(
            case_id=case_id,
            profile=profile,
            model_id=model_id,
            recording_hashes=[r.source_sha256 for r in recordings],
            clock_signatures=[
                f"{c.camera_id}:{c.clock_config.mode}:{c.clock_config.offset_seconds}:{c.clock_config.drift_rate_ppm}"
                for c in cameras
            ],
            topology_signatures=[
                f"{e.edge_id}:{e.from_camera_id}->{e.to_camera_id}:{e.min_travel_seconds}:{e.max_travel_seconds}:{e.bidirectional}"
                for e in edges
            ],
        )

    def run_full_pipeline(
        self,
        case_id: str,
        profile: M10Profile = "balanced",
        model_id: Optional[str] = None,
        detector_id: str = "yolox_s",
        sample_stride: int = 2,
        conf_threshold: float = 0.30,
        force_recompute: bool = False,
        precomputed_m7_by_recording: Optional[Dict[str, Dict[str, Any]]] = None,
        precomputed_m8_by_recording: Optional[Dict[str, Dict[str, Any]]] = None,
        progress_cb: Optional[Callable[[int, str, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Run or serve cached M10 ingestion + Re-ID + FAISS correlation for a case."""
        t0 = time.perf_counter()
        case = self.store.get_case(case_id)
        if case is None:
            raise KeyError(f"Case {case_id} not found.")

        params = profile_parameters(profile)
        chosen_model_id = model_id or params["default_model_id"]
        spec = get_m10_model_spec(chosen_model_id)
        self.store.update_case_settings(case_id, active_profile=profile, active_model_id=chosen_model_id)

        cameras = self.store.list_cameras(case_id)
        cams_by_id = {c.camera_id: c for c in cameras}
        recordings = self.store.list_recordings(case_id)
        if not recordings:
            raise ValueError(f"Case {case_id} has no camera recordings.")

        # Re-read case fingerprint cleanly (note: also include precomputed override flag if provided)
        fp_seed = self.build_case_fingerprint(case_id, profile, chosen_model_id)
        if precomputed_m7_by_recording is None and precomputed_m8_by_recording is None:
            fp_seed = hashlib.sha256(f"{fp_seed}|{detector_id}|{sample_stride}|{conf_threshold}".encode()).hexdigest()[:20]
        else:
            fp_seed = hashlib.sha256(f"{fp_seed}|precomputed|{detector_id}".encode()).hexdigest()[:20]

        if not force_recompute and precomputed_m7_by_recording is None:
            cached = self.store.get_cached_pipeline_run(case_id, fp_seed)
            if cached is not None:
                if progress_cb:
                    progress_cb(100, "cached", f"Loaded cached M10 correlation ({cached.get('candidate_count', 0)} candidates).")
                return {**cached, "cache_hit": True}

        def _check_cancel() -> None:
            if cancel_check and cancel_check():
                raise InterruptedError("M10 job cancelled by user.")

        _check_cancel()
        if progress_cb:
            progress_cb(5, "ingestion", f"Ingesting {len(recordings)} camera recordings ({profile} profile)...")

        all_tracks = []
        all_bookmarks = []
        ingest_summaries = []

        t_ingest_0 = time.perf_counter()
        for r_idx, rec in enumerate(recordings):
            _check_cancel()
            cam = cams_by_id.get(rec.camera_id)
            if cam is None:
                continue
            pre_m7 = (precomputed_m7_by_recording or {}).get(rec.recording_id)
            pre_m8 = (precomputed_m8_by_recording or {}).get(rec.recording_id)

            tracks, bookmarks, inc_sum = ingest_m7_tracks_for_recording(
                case_id=case_id,
                camera=cam,
                recording=rec,
                crop_cache_dir=self.crop_cache_dir / case_id,
                profile=profile,
                precomputed_m7_result=pre_m7,
                sample_stride=sample_stride,
                detector_id=detector_id,
                conf_threshold=conf_threshold,
            )
            if pre_m8:
                tracks = attach_m8_plates_to_tracks(tracks, pre_m8)

            # Recompute synchronized track timing against current clock config
            synced_tracks = []
            for tr in tracks:
                twin = track_global_window(rec, cam.clock_config, tr.start_frame, tr.end_frame)
                synced_tracks.append(
                    tr.model_copy(
                        update={
                            "local_start_s": twin["local_start_s"],
                            "local_end_s": twin["local_end_s"],
                            "global_start_s": twin["global_start_s"],
                            "global_end_s": twin["global_end_s"],
                            "global_start_iso": twin["global_start_iso"],
                            "global_end_iso": twin["global_end_iso"],
                            "global_start_ist": twin.get("global_start_ist"),
                            "global_end_ist": twin.get("global_end_ist"),
                            "timing_known": twin["timing_known"],
                            "timing_uncertainty_seconds": twin["uncertainty_seconds"],
                        }
                    )
                )
            all_tracks.extend(synced_tracks)
            all_bookmarks.extend(bookmarks)
            ingest_summaries.append(inc_sum)

            if progress_cb:
                pct = 10 + int(35 * (r_idx + 1) / max(1, len(recordings)))
                progress_cb(pct, "ingestion", f"Ingested {cam.name} ({len(synced_tracks)} vehicle tracks).")

        self.store.save_vehicle_tracks(all_tracks)
        for bm in all_bookmarks:
            self.store.add_person_bookmark(bm)
        ingest_ms = (time.perf_counter() - t_ingest_0) * 1000.0

        # Release M7 detector weights before loading Vehicle Re-ID extractor to minimize peak RAM on 16GB CPU hosts
        try:
            from m7_standalone.inference.manager import unload_all_m7_models
            unload_all_m7_models()
        except Exception:
            pass
        try:
            from cctv_forensics.integrated.model_hub import unload_all_model_caches
            unload_all_model_caches("m7")
        except Exception:
            pass

        _check_cancel()
        if progress_cb:
            progress_cb(50, "model_load", f"Loading {spec.display_name} ({spec.default_runtime})...")

        t_emb_0 = time.perf_counter()
        extractor = VehicleReIDExtractor.get_cached(chosen_model_id)
        raw_vecs_by_track: Dict[str, Dict[str, Any]] = {}
        norm_vecs_by_track: Dict[str, Dict[str, Any]] = {}

        for t_idx, tr in enumerate(all_tracks):
            _check_cancel()
            raw_crops = []
            norm_crops = []
            weights = []
            for obs in tr.observations:
                if obs.raw_crop_path and Path(obs.raw_crop_path).is_file():
                    img = cv2.imread(obs.raw_crop_path)
                    if img is not None and img.size > 0:
                        raw_crops.append(img)
                        weights.append(max(0.1, obs.quality.composite_quality_score))
                if params["use_color_normalized"] and obs.norm_crop_path and Path(obs.norm_crop_path).is_file():
                    nimg = cv2.imread(obs.norm_crop_path)
                    if nimg is not None and nimg.size > 0:
                        norm_crops.append(nimg)

            if raw_crops:
                vec, _ms, _k = extractor.extract_batch_pooled(raw_crops, weights=weights, class_name=tr.class_name)
                emb_id = f"emb_{hashlib.sha1(f'{tr.global_track_uid}|{spec.model_id}|{spec.model_version}|raw'.encode()).hexdigest()[:14]}"
                entry = {
                    "embedding_id": emb_id,
                    "global_track_uid": tr.global_track_uid,
                    "vector": vec,
                    "metadata": {"camera_id": tr.camera_id, "class_name": tr.class_name, "k_crops": len(raw_crops)},
                }
                raw_vecs_by_track[tr.global_track_uid] = entry
                self.store.save_embedding(
                    embedding_id=emb_id,
                    case_id=case_id,
                    global_track_uid=tr.global_track_uid,
                    model_id=spec.model_id,
                    model_version=spec.model_version,
                    model_sha256=spec.sha256,
                    variant="raw",
                    vector=vec,
                    metadata=entry["metadata"],
                )

            if params["use_color_normalized"] and norm_crops:
                nvec, _nms, _nk = extractor.extract_batch_pooled(norm_crops, weights=weights, class_name=tr.class_name)
                nemb_id = f"emb_{hashlib.sha1(f'{tr.global_track_uid}|{spec.model_id}|{spec.model_version}|color_norm'.encode()).hexdigest()[:14]}"
                nentry = {
                    "embedding_id": nemb_id,
                    "global_track_uid": tr.global_track_uid,
                    "vector": nvec,
                    "metadata": {"camera_id": tr.camera_id, "class_name": tr.class_name, "k_crops": len(norm_crops)},
                }
                norm_vecs_by_track[tr.global_track_uid] = nentry
                self.store.save_embedding(
                    embedding_id=nemb_id,
                    case_id=case_id,
                    global_track_uid=tr.global_track_uid,
                    model_id=spec.model_id,
                    model_version=spec.model_version,
                    model_sha256=spec.sha256,
                    variant="color_norm",
                    vector=nvec,
                    metadata=nentry["metadata"],
                )

            if progress_cb:
                pct = 55 + int(30 * (t_idx + 1) / max(1, len(all_tracks)))
                progress_cb(pct, "embedding", f"Extracted Re-ID features for {t_idx + 1}/{len(all_tracks)} vehicle tracks.")

        emb_ms = (time.perf_counter() - t_emb_0) * 1000.0
        _check_cancel()
        if progress_cb:
            progress_cb(88, "correlating", "Building persisted FAISS index and evaluating spatio-temporal links...")

        t_corr_0 = time.perf_counter()
        existing_cands = {c.candidate_id: c for c in self.store.list_candidates(case_id)}
        topology_edges = self.store.list_topology_edges(case_id)
        candidates, corr_stats = correlate_case_vehicles(
            case_id=case_id,
            tracks=all_tracks,
            cameras_by_id=cams_by_id,
            topology_edges=topology_edges,
            raw_vectors_by_track=raw_vecs_by_track,
            norm_vectors_by_track=norm_vecs_by_track,
            faiss_manager=self.faiss_manager,
            model_spec=spec,
            profile=profile,
            config_fingerprint=fp_seed,
            existing_reviews=existing_cands,
        )
        self.store.save_candidates(case_id, candidates, replace_for_query=True)
        corr_ms = (time.perf_counter() - t_corr_0) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        summary = {
            "run_id": run_id,
            "case_id": case_id,
            "cache_hit": False,
            "profile": profile,
            "model_id": spec.model_id,
            "model_version": spec.model_version,
            "runtime_used": extractor.runtime,
            "config_fingerprint": fp_seed,
            "camera_count": len(cameras),
            "recording_count": len(recordings),
            "track_count": len(all_tracks),
            "candidate_count": len(candidates),
            "person_bookmarks_local_count": len(all_bookmarks),
            "ingest_summaries": ingest_summaries,
            "faiss_stats": corr_stats,
            "timings_ms": {
                "ingest": round(ingest_ms, 2),
                "embedding": round(emb_ms, 2),
                "correlation": round(corr_ms, 2),
                "total": round(total_ms, 2),
            },
        }
        self.store.save_pipeline_run(
            run_id=run_id,
            case_id=case_id,
            config_fingerprint=fp_seed,
            profile=profile,
            model_id=spec.model_id,
            status="COMPLETED",
            summary=summary,
        )
        if progress_cb:
            progress_cb(100, "completed", f"Completed M10 correlation ({len(candidates)} candidate matches).")
        return summary

    def recompute_sync_and_correlation(self, case_id: str) -> Dict[str, Any]:
        """Fast re-correlation after clock anchor edits or topology edits using persisted embeddings."""
        case = self.store.get_case(case_id)
        if not case:
            raise KeyError(f"Case {case_id} not found.")
        tracks = self.store.list_vehicle_tracks(case_id)
        if not tracks:
            return {"case_id": case_id, "track_count": 0, "candidate_count": 0, "note": "No tracks ingested yet."}

        cameras = self.store.list_cameras(case_id)
        cams_by_id = {c.camera_id: c for c in cameras}
        recs_by_id = {r.recording_id: r for r in self.store.list_recordings(case_id)}
        edges = self.store.list_topology_edges(case_id)

        updated_tracks = []
        for tr in tracks:
            cam = cams_by_id.get(tr.camera_id)
            rec = recs_by_id.get(tr.recording_id)
            if cam and rec:
                twin = track_global_window(rec, cam.clock_config, tr.start_frame, tr.end_frame)
                updated_tracks.append(
                    tr.model_copy(
                        update={
                            "local_start_s": twin["local_start_s"],
                            "local_end_s": twin["local_end_s"],
                            "global_start_s": twin["global_start_s"],
                            "global_end_s": twin["global_end_s"],
                            "global_start_iso": twin["global_start_iso"],
                            "global_end_iso": twin["global_end_iso"],
                            "global_start_ist": twin.get("global_start_ist"),
                            "global_end_ist": twin.get("global_end_ist"),
                            "timing_known": twin["timing_known"],
                            "timing_uncertainty_seconds": twin["uncertainty_seconds"],
                        }
                    )
                )
            else:
                updated_tracks.append(tr)
        self.store.save_vehicle_tracks(updated_tracks)

        profile: M10Profile = case.active_profile  # type: ignore[assignment]
        spec = get_m10_model_spec(case.active_model_id)
        raw_rows = self.store.load_embeddings(case_id, spec.model_id, spec.model_version, variant="raw")
        norm_rows = self.store.load_embeddings(case_id, spec.model_id, spec.model_version, variant="color_norm")
        raw_map = {r["global_track_uid"]: r for r in raw_rows}
        norm_map = {r["global_track_uid"]: r for r in norm_rows}
        if not raw_map:
            return {"case_id": case_id, "track_count": len(updated_tracks), "candidate_count": 0, "note": "Timings updated; run pipeline to extract Re-ID features."}

        fp = self.build_case_fingerprint(case_id, profile, spec.model_id)
        existing_cands = {c.candidate_id: c for c in self.store.list_candidates(case_id)}
        candidates, corr_stats = correlate_case_vehicles(
            case_id=case_id,
            tracks=updated_tracks,
            cameras_by_id=cams_by_id,
            topology_edges=edges,
            raw_vectors_by_track=raw_map,
            norm_vectors_by_track=norm_map,
            faiss_manager=self.faiss_manager,
            model_spec=spec,
            profile=profile,
            config_fingerprint=fp,
            existing_reviews=existing_cands,
        )
        self.store.save_candidates(case_id, candidates, replace_for_query=True)
        return {"case_id": case_id, "track_count": len(updated_tracks), "candidate_count": len(candidates), "faiss_stats": corr_stats}

    def submit_background_job(
        self,
        case_id: str,
        profile: M10Profile = "balanced",
        model_id: Optional[str] = None,
        detector_id: str = "yolox_s",
        sample_stride: int = 2,
        conf_threshold: float = 0.30,
        force_recompute: bool = False,
        precomputed_m7_by_recording: Optional[Dict[str, Dict[str, Any]]] = None,
        precomputed_m8_by_recording: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        job = self.store.create_job(case_id=case_id, job_type="m10_vehicle_correlation")
        job_id = job["job_id"]

        def _worker() -> None:
            def _progress(pct: int, stage: str, msg: str) -> None:
                self.store.update_job(job_id, status="RUNNING", progress_pct=pct, stage=stage, message=msg)

            def _is_cancelled() -> bool:
                return self.store.is_job_cancelled(job_id)

            try:
                self.store.update_job(job_id, status="RUNNING", progress_pct=2, stage="starting", message="Starting M10 correlation...")
                res = self.run_full_pipeline(
                    case_id=case_id,
                    profile=profile,
                    model_id=model_id,
                    detector_id=detector_id,
                    sample_stride=sample_stride,
                    conf_threshold=conf_threshold,
                    force_recompute=force_recompute,
                    precomputed_m7_by_recording=precomputed_m7_by_recording,
                    precomputed_m8_by_recording=precomputed_m8_by_recording,
                    progress_cb=_progress,
                    cancel_check=_is_cancelled,
                )
                self.store.update_job(job_id, status="COMPLETED", progress_pct=100, stage="completed", message="Completed", result=res)
            except InterruptedError as exc:
                self.store.update_job(job_id, status="CANCELLED", stage="cancelled", message=str(exc), error=str(exc))
            except Exception as exc:
                self.store.update_job(job_id, status="FAILED", stage="failed", message=str(exc), error=str(exc))

        self._executor.submit(_worker)
        return job
