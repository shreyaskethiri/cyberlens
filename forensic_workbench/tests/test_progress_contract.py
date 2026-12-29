"""Progress labels must reflect the source of the reported numbers."""

from forensic_workbench.backend.job_manager import format_goal_job_status


def _job(*, frames_processed: int, frames_total: int) -> dict:
    return {
        "job_id": "synthetic-job",
        "session_id": "synthetic-session",
        "evidence_id": "synthetic-evidence",
        "operation": "m8_find_plates",
        "status": "PROCESSING",
        "stage": "Scanning plates",
        "progress_pct": 68.0,
        "frames_processed": frames_processed,
        "frames_total": frames_total,
    }


def test_weighted_overall_progress_is_never_labelled_measured() -> None:
    status = format_goal_job_status(_job(frames_processed=75, frames_total=100))
    assert status["progress_pct"] == 68.0
    assert status["overall_progress"] == 68.0
    assert status["progress_basis"] == "estimated_weighted"
    assert status["overall_progress_basis"] == "estimated_weighted"
    assert status["stage_progress"] is None
    assert status["stage_progress_basis"] == "indeterminate"
    assert (status["completed_units"], status["total_units"], status["unit"]) == (75, 100, "frames")


def test_unknown_frame_total_is_reported_as_unknown() -> None:
    status = format_goal_job_status(_job(frames_processed=0, frames_total=0))
    assert status["total_units"] is None
    assert status["stage_progress"] is None
    assert status["progress_basis"] == "estimated_weighted"
