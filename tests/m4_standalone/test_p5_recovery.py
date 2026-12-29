"""P5 recovery checks use development seeds only; final seeds are frozen separately."""

from reports.m4_standalone.p5_recovery_v2 import CONDITIONS, generate, image_sha
from m4_standalone.temporal import detect_events, duplicate_evidence


def test_synthetic_p5_recovery_development_cases_are_reproducible():
    for condition in CONDITIONS:
        first, second = generate(1, condition, 0), generate(1, condition, 0)
        assert [image_sha(im) for im in first["frames"]] == [image_sha(im) for im in second["frames"]]
        assert first["pts"] == second["pts"]


def test_synthetic_p5_recovery_development_labels_are_honest():
    expected = {"exact_duplicate": "duplicate", "observed_pts_gap": "gap",
                "clear_scene_cut": "scene_cut"}
    for condition, wanted in expected.items():
        case = generate(1, condition, 0)
        kinds = {e.kind for e in detect_events(case["frames"], case["pts"], nominal_interval=.04)}
        assert wanted in kinds
    for condition in ("exposure_control", "camera_shift_control", "foreground_control"):
        case = generate(1, condition, 0)
        kinds = {e.kind for e in detect_events(case["frames"], case["pts"], nominal_interval=.04)}
        assert "scene_cut" not in kinds
    case = generate(1, "compressed_same_capture", 0)
    evidence = duplicate_evidence(*case["frames"])
    assert evidence["capture_identity"] == "UNVERIFIED"
