"""The measured automatic decision must be the plan actually executed."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from forensic_workbench.adapters import m5_m9_adapter
from forensic_workbench.adapters.decision_engine import ProcessingExecutor, ProcessingPlanner, QualityProfiler


def test_precomputed_automatic_plan_is_executed_in_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source = tmp_path / "synthetic.mp4"
    source.write_bytes(b"synthetic test source")
    monkeypatch.setattr(m5_m9_adapter, "get_evidence", lambda *_: {"source_path": str(source)})
    monkeypatch.setattr(m5_m9_adapter, "_resolve_source", lambda *_: (source, {}))
    monkeypatch.setattr(m5_m9_adapter, "_plan_auto_preprocess", lambda *_a, **_k: pytest.fail("second planner ran"))
    monkeypatch.setattr(
        m5_m9_adapter,
        "_execute_preprocess_plan",
        lambda _ev, _src, plan, **_kwargs: plan,
    )
    measured = {
        "planned_steps": [
            {"module": "M5", "operation": "gamma", "params": {"gamma": 1.35, "luminance_only": True}},
            {"module": "M6", "operation": "h26x_deblock", "params": {"strength": 0.45}},
        ],
        "analysis_summary": {"luminance_mean": 0.12},
        "reason": "Measured dark and compressed source",
    }
    actual = ProcessingExecutor().execute("s", "e", start_frame=0, end_frame=None, plan=measured)
    assert actual["mode"] == "automatic"
    assert [step["module"] for step in actual["planned_steps"]] == ["M5", "M6"]
    assert [step["operation"] for step in actual["planned_steps"]] == ["gamma", "h26x_deblock"]
    assert actual["planned_steps"][0]["params"]["gamma"] == 1.35
    assert actual["analysis_summary"]["luminance_mean"] == 0.12


def test_unsupported_precomputed_operation_fails_before_execution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source = tmp_path / "synthetic.mp4"
    source.write_bytes(b"synthetic test source")
    monkeypatch.setattr(m5_m9_adapter, "get_evidence", lambda *_: {"source_path": str(source)})
    monkeypatch.setattr(m5_m9_adapter, "_resolve_source", lambda *_: (source, {}))
    monkeypatch.setattr(m5_m9_adapter, "_execute_preprocess_plan", lambda *_a, **_k: pytest.fail("invalid plan executed"))
    with pytest.raises(ValueError, match="unsupported or unavailable"):
        m5_m9_adapter.run_auto_preprocess_evidence(
            "s", "e", precomputed_plan={"planned_steps": [{"module": "M5", "operation": "not_a_real_operation"}]},
        )


def test_long_mixed_lighting_is_sampled_and_global_correction_withheld(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from m5_standalone.metrics import analyzer
    from m5_standalone.video import io

    class SyntheticMeta:
        frame_count = 25 * 3600
        fps = 25.0
        width = 64
        height = 64

        def to_format_info(self) -> dict:
            return {}

    requested: list[int] = []

    def synthetic_samples(_src: Path, *, max_samples: int, meta: SyntheticMeta):
        requested.append(max_samples)
        frames = [np.full((64, 64, 3), 20 if i < max_samples // 2 else 170, dtype=np.uint8) for i in range(max_samples)]
        return list(range(max_samples)), frames, None

    monkeypatch.setattr(io, "probe_video", lambda _src: SyntheticMeta())
    monkeypatch.setattr(io, "sample_video_frames", synthetic_samples)
    monkeypatch.setattr(analyzer, "analyze_video_sample", lambda *_a, **_k: {
        "summary": {"luminance_mean": 0.18, "rms_contrast": 0.08, "underexposed_pct": 50.0},
        "recommendations": {},
    })
    profile = QualityProfiler().profile_video(Path("synthetic.mp4"), max_samples=48)
    assert requested == [48]
    assert profile["mixed_lighting"] is True
    assert len(profile["sampled_luminance"]) == 48
    plan = ProcessingPlanner().build_plan(profile, ["objects_people"])
    assert plan["apply_global_preprocess"] is False
    assert plan["planned_steps"] == []
    assert "both dark and bright" in plan["reason"]


def test_zero_brightness_and_contrast_are_not_replaced_by_defaults() -> None:
    profile = {
        "luminance_mean": 0.0,
        "rms_contrast": 0.0,
        "underexposed_pct": 100.0,
        "noise_mad": 0.0,
        "degradations": ["low_light", "low_contrast"],
    }
    plan = ProcessingPlanner().build_plan(profile, ["objects_people"])
    assert plan["apply_global_preprocess"] is True
    assert plan["planned_steps"][0]["params"]["gamma"] == 1.35
    assert "mean brightness=0.00" in plan["reason"]
    assert "contrast=0.00" in plan["reason"]


@pytest.mark.parametrize("corrupt_lossless_hash", [False, True], ids=["verified", "corrupt_lossless_hash"])
def test_m4_manual_stage_uses_verified_lossless_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, corrupt_lossless_hash: bool,
) -> None:
    from forensic_workbench.adapters import full_video_adapter
    from forensic_workbench.adapters.media_proxy import sha256_file

    source = tmp_path / "synthetic-source.mp4"
    source.write_bytes(b"synthetic M4 source")
    derived = tmp_path / "full_video_jobs" / ("a" * 32) / "derived"
    derived.mkdir(parents=True)
    playback = derived / "playback_h264.mp4"
    lossless = derived / "processing_lossless_ffv1.mkv"
    playback.write_bytes(b"synthetic playback")
    lossless.write_bytes(b"synthetic lossless")
    status = {
        "status": "COMPLETE", "playback_file": playback.name,
        "playback_sha256": sha256_file(playback),
        "lossless_sha256": "0" * 64 if corrupt_lossless_hash else sha256_file(lossless),
        "playback_url": "/synthetic/playback.mp4", "lossless_url": "/synthetic/lossless.mkv",
        "frame_count": 5,
        "verification": {"status": "INTEGRITY_VERIFIED_TIME_NOT_INDEPENDENT"},
    }
    starts: list[dict] = []

    def fake_start(_source: Path, _digest: str, **kwargs: object) -> dict:
        starts.append(kwargs)
        return {"job_id": "a" * 32}

    monkeypatch.setattr(full_video_adapter, "start_full_video_job", fake_start)
    monkeypatch.setattr(full_video_adapter, "get_full_video_job", lambda _job_id: status)
    monkeypatch.setattr(m5_m9_adapter, "WORKSPACE_DIR", tmp_path)
    monkeypatch.setattr(m5_m9_adapter, "ARTIFACTS_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(m5_m9_adapter, "_media_derivative_warnings", lambda *_a: [])
    plan = {
        "planned_steps": [{"module": "M4", "operation": "m4_stabilize", "params": {}}],
        "meta": SimpleNamespace(frame_count=5),
    }
    result = m5_m9_adapter._execute_preprocess_plan({}, source, plan)
    assert starts == [{"codec": "h264", "clahe_gamma": False}]
    if corrupt_lossless_hash:
        assert result["eligible_for_detection"] is False
        assert result["applied_operations"] == []
        assert "hash verification" in result["skipped_operations"][0]["reason"]
    else:
        assert result["eligible_for_detection"] is True
        assert any(a["path"] == str(lossless) and a["usable_as_input"] is True for a in result["artifacts"])
        assert any(a["path"] == str(playback) and a["usable_as_input"] is False for a in result["artifacts"])
        assert result["frame_mapping_available"] is True


def test_rejected_synthetic_derivative_is_not_reported_as_applied(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from forensic_workbench.adapters import unified_goal_coordinator as coordinator
    from forensic_workbench.adapters.decision_engine import QualityEvaluator, ResourceManager
    from forensic_workbench.adapters.media_proxy import sha256_file

    source = tmp_path / "synthetic-source.mp4"
    source.write_bytes(b"synthetic source")
    derivative = tmp_path / "synthetic-derivative.mkv"
    derivative.write_bytes(b"synthetic derivative")
    monkeypatch.setattr(coordinator, "ARTIFACTS_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(coordinator, "get_evidence", lambda *_a: {
        "source_path": str(source), "sha256": sha256_file(source), "filename": source.name,
    })
    monkeypatch.setattr(QualityProfiler, "profile_video", lambda *_a, **_k: {
        "degradations": ["low_light"], "sampled_indices": [0],
        "luminance_mean": 0.1, "rms_contrast": 0.1,
        "sharpness_lap_var": 10.0, "noise_mad": 2.0,
    })
    monkeypatch.setattr(ResourceManager, "inspect", lambda *_a: {})
    monkeypatch.setattr(ProcessingPlanner, "build_plan", lambda *_a, **_k: {
        "apply_global_preprocess": True, "apply_detail_cleanup": False,
        "reason": "Synthetic development quality case",
    })
    monkeypatch.setattr(ProcessingExecutor, "execute", lambda *_a, **_k: {
        "eligible_for_detection": True, "frame_mapping_available": True,
        "artifacts": [{"path": str(derivative), "usable_as_input": True}],
        "applied_operations": [{"module": "M5", "operation": "gamma"}],
        "skipped_operations": [], "video_url": "/synthetic/derivative.mp4",
    })
    monkeypatch.setattr(QualityEvaluator, "compare", lambda *_a, **_k: {
        "accepted": False, "verdict_note": "Synthetic quality gate rejection", "deltas": {},
    })
    observed_inputs: list[str | None] = []

    def fake_m7(*_args: object, **kwargs: object) -> dict:
        observed_inputs.append(kwargs.get("source_path_override"))
        return {"detection_count": 0, "detections": [], "artifacts": []}

    monkeypatch.setattr(m5_m9_adapter, "run_m7_analysis_evidence", fake_m7)
    result = coordinator.run_unified_goal_analysis("synthetic-session", "synthetic-evidence", objectives=["objects_people"])
    assert observed_inputs == [None]
    assert result["preprocessing_summary"]["applied"] is False
    assert result["preprocessing_summary"]["applied_operations"] == []
    assert result["preprocessing_summary"]["attempted_operations"] == [{"module": "M5", "operation": "gamma"}]
    assert {step["id"]: step["status"] for step in result["stage_steps"]}["m5"] == "skipped"
    assert result["source_integrity"]["effective_input_path"] == str(source)
