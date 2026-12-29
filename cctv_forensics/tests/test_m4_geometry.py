"""
Unit & Integration Tests: M4 Geometric Restoration.
Verifies:
- B1: IEEE-754 float64 hex precision (< 10^-6 px error) vs Q16.16 fixed-point failure (> 1.0 px error)
- B2: Geometric backward mapping composition order vs reversed composition failure
- B3: D0 vs D1 determinism: D0 replay in a fresh separate process is bit-identical
- B4: Single-resample guarantee, OSD/object masking, unreliable frame fallback,
      validity mask border policy, evidentiary field separation vs interpolated deinterlacing,
      and M3 operation registry integration.
"""

import json
import os
import shutil
import subprocess
import sys
import numpy as np
import pytest
from pathlib import Path
import cv2

from cctv_forensics.m4_geometry.schemas import (
    TransformTable,
    TransformEntry,
    CameraLensModel,
    RollingShutterParams,
    float64_to_hex,
    hex_to_float64,
    matrix_to_hex_list,
    hex_list_to_matrix
)
from cctv_forensics.m4_geometry.precision import (
    quantize_matrix_q16_16,
    compute_projection_displacements,
    generate_perspective_rotation_matrix
)
from cctv_forensics.m4_geometry.models import (
    apply_rolling_shutter_compensation_to_points,
    compute_backward_mapping_grid,
    compute_reversed_mapping_grid
)
from cctv_forensics.m4_geometry.resampler import (
    single_resample_warp,
    compute_validity_mask,
    ResamplingAuditor
)
from cctv_forensics.m4_geometry.estimator import MotionEstimator
from cctv_forensics.m4_geometry.deinterlace import (
    deinterlace_field_separation,
    deinterlace_spatial_interpolation
)
from cctv_forensics.m3_engine.registry import registry
from cctv_forensics.shared.crypto import hash_bytes_sha256


# ==============================================================================
# B1: Transform Table Precision & Quantization Analysis
# ==============================================================================

def test_transform_table_precision_float64_vs_q16_16():
    """
    Task B1:
    Prove that storing homographies as exact IEEE-754 float64 preserves precision
    with displacement error < 10^-6 px, whereas Q16.16 (1/65536) fixed-point
    quantization destroys small perspective entries and causes > 1.0 px shift.
    """
    width, height = 1920, 1080
    # Realistic camera rotation matrix with pan and tilt
    H_exact = generate_perspective_rotation_matrix(angle_deg=2.5, tilt_deg=1.5, width=width, height=height)

    # 1. Roundtrip through IEEE-754 hex serialization
    hex_list = matrix_to_hex_list(H_exact)
    H_restored = hex_list_to_matrix(hex_list)

    max_err_float64, mean_err_float64 = compute_projection_displacements(H_exact, H_restored, width, height)
    assert max_err_float64 < 1e-6, f"Float64 hex error should be < 1e-6 px, got {max_err_float64}"

    # 2. Q16.16 fixed-point quantization
    H_q16 = quantize_matrix_q16_16(H_exact)
    max_err_q16, mean_err_q16 = compute_projection_displacements(H_exact, H_q16, width, height)

    # Perspective entries in H_exact are around ~10^-6 to 10^-5
    # Q16.16 resolution is 1/65536 ~ 1.52e-5, which severely quantizes or zeros them out!
    assert max_err_q16 > 1.0, f"Q16.16 quantization error must exceed 1.0 px, got {max_err_q16}"


# ==============================================================================
# B2: Geometric Composition Order
# ==============================================================================

def test_backward_geometric_composition_order_vs_reversed():
    """
    Task B2:
    Prove that destination-to-source backward mapping:
      x_dest -> H_stab^-1 -> x_undist -> Lens Distortion -> x_dist -> Rolling Shutter -> x_src
    preserves correct geometry, while reversed composition produces substantial error (> 5 px).
    """
    width, height = 1280, 720
    lens = CameraLensModel(
        fx=800.0,
        fy=800.0,
        cx=640.0,
        cy=360.0,
        k1=-0.15,
        k2=0.04,
        provenance="verified_checkerboard"
    )
    rs = RollingShutterParams(readout_time_s=0.030)
    H_stab = generate_perspective_rotation_matrix(angle_deg=2.0, tilt_deg=1.0, width=width, height=height)

    # Correct composition backward mapping grid
    map_x_correct, map_y_correct = compute_backward_mapping_grid(
        width=width,
        height=height,
        h_stab_matrix=H_stab,
        lens_model=lens,
        rs_params=rs,
        rs_velocity_xy=(10.0, 5.0)
    )

    # Reversed composition grid
    map_x_rev, map_y_rev = compute_reversed_mapping_grid(
        width=width,
        height=height,
        h_stab_matrix=H_stab,
        lens_model=lens,
        rs_params=rs,
        rs_velocity_xy=(10.0, 5.0)
    )

    diff_x = np.abs(map_x_correct - map_x_rev)
    diff_y = np.abs(map_y_correct - map_y_rev)
    diff_dist = np.sqrt(diff_x ** 2 + diff_y ** 2)

    max_diff = float(np.max(diff_dist))
    mean_diff = float(np.mean(diff_dist))

    # Reversing composition order produces severe geometric discrepancy (> 5 pixels at edges)
    assert max_diff > 5.0, f"Reversed order must produce > 5 px divergence, got {max_diff}"


# ==============================================================================
# B3: Deterministic Replay D0 vs D1 in a Separate Process
# ==============================================================================

def test_deterministic_replay_d0_in_separate_subprocess(tmp_path):
    """
    Task B3:
    Prove D0 deterministic replaying:
    1. D1 motion estimator estimates transforms on video frames and serializes TransformTable.
    2. D0 replayer runs in a FRESH SEPARATE SUBPROCESS, loading the TransformTable.
    3. Running D0 again in another fresh subprocess produces bit-identical frame outputs.
    """
    # Create synthetic test frames with textured background and known shake
    h, w = 240, 320
    np.random.seed(42)
    base_pattern = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(0, h, 20):
        for x in range(0, w, 20):
            base_pattern[y:y+10, x:x+10] = [(x*3)%256, (y*5)%256, 180]

    frames = []
    for i in range(5):
        # Shift slightly
        dx = int((i % 2) * 4)
        dy = int(((i + 1) % 2) * 3)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(base_pattern, M, (w, h))
        frames.append(shifted)

    # Save test frames to disk
    frames_dir = tmp_path / "raw_frames"
    frames_dir.mkdir()
    frame_paths = []
    for idx, f in enumerate(frames):
        p = frames_dir / f"frame_{idx:03d}.png"
        cv2.imwrite(str(p), f)
        frame_paths.append(str(p))

    # Run D1 estimator to generate TransformTable
    estimator = MotionEstimator(seed=42)
    table = estimator.estimate_transforms(frames)
    table_json_path = tmp_path / "transforms.json"
    table_json_path.write_text(table.model_dump_json(indent=2), encoding="utf-8")

    # Script for standalone D0 replay process
    workspace_root = Path(__file__).resolve().parent.parent.parent
    replay_script = tmp_path / "run_d0_replay.py"
    replay_code = f"""
import sys
sys.path.insert(0, r"{workspace_root}")
import json, cv2, numpy as np
from pathlib import Path
from cctv_forensics.m4_geometry.schemas import TransformTable
from cctv_forensics.m4_geometry.operations import M4ComposeWarpOperation
from cctv_forensics.shared.crypto import hash_bytes_sha256_hex

frames_paths = {json.dumps(frame_paths)}
table_data = json.loads(Path(r"{table_json_path}").read_text(encoding="utf-8"))
table = TransformTable.model_validate(table_data)
frames = [cv2.imread(fp) for fp in frames_paths]
outputs = M4ComposeWarpOperation().execute(frames, {{"transform_table": table.model_dump(mode="json")}})
hashes = [hash_bytes_sha256_hex(frame.tobytes()) for frame in outputs]

print(json.dumps(hashes))

"""

    replay_script.write_text(replay_code, encoding="utf-8")

    # Run in Subprocess 1
    p1 = subprocess.run([sys.executable, str(replay_script)], capture_output=True, text=True, check=True)
    hashes1 = json.loads(p1.stdout.strip())

    # Run in Subprocess 2
    p2 = subprocess.run([sys.executable, str(replay_script)], capture_output=True, text=True, check=True)
    hashes2 = json.loads(p2.stdout.strip())

    assert len(hashes1) == 5
    assert hashes1 == hashes2, f"D0 outputs must be bit-identical across separate processes: {hashes1} vs {hashes2}"


@pytest.mark.integration
@pytest.mark.docker
def test_m4_transform_table_replays_identically_in_same_image_container(tmp_path, request):
    """Replay serialized D0 transforms in a fresh host process and the inspected image."""
    docker = shutil.which("docker")
    if not docker:
        if request.config.getoption("--require-integration"):
            pytest.fail("REQUIRED M4 replay integration Docker executable unavailable")
        pytest.skip("M4 second-container replay requires Docker")

    image_ref = os.getenv("CCTV_REPLAY_IMAGE_REF", "cctv-forensics:ci")
    image_probe = subprocess.run(
        [docker, "image", "inspect", "--format", "{{.Id}}", image_ref],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if image_probe.returncode != 0:
        if request.config.getoption("--require-integration"):
            pytest.fail(f"REQUIRED M4 replay image {image_ref!r} is unavailable: {image_probe.stderr.strip()}")
        pytest.skip(f"M4 replay image {image_ref!r} is unavailable")
    image_id = image_probe.stdout.strip()
    assert image_id.startswith("sha256:")

    height, width = 180, 240
    rng = np.random.default_rng(6305)
    base = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    frames = [
        base,
        cv2.warpAffine(base, np.float32([[1, 0, 2.25], [0, 1, -1.5]]), (width, height)),
        cv2.warpAffine(base, np.float32([[1, 0, -3.5], [0, 1, 2.75]]), (width, height)),
    ]
    transforms = [
        np.eye(3, dtype=np.float64),
        np.array([[1.0, 0.0, -2.25], [0.0, 1.0, 1.5], [1e-7, -2e-7, 1.0]]),
        np.array([[1.0, 0.0, 3.5], [0.0, 1.0, -2.75], [-1e-7, 2e-7, 1.0]]),
    ]
    frame_dir = tmp_path / "frames"
    frame_dir.mkdir()
    for index, frame in enumerate(frames):
        assert cv2.imwrite(str(frame_dir / f"frame_{index}.png"), frame)
    table = TransformTable(
        width=width,
        height=height,
        coordinate_system="pixel",
        transforms=[TransformEntry.from_matrix(index, matrix) for index, matrix in enumerate(transforms)],
    )
    table_path = tmp_path / "transform-table.json"
    table_path.write_text(table.model_dump_json(), encoding="utf-8")
    runner = tmp_path / "replay_m4.py"
    runner.write_text(
        "import json, sys, cv2\n"
        "from pathlib import Path\n"
        "from cctv_forensics.m4_geometry.schemas import TransformTable\n"
        "from cctv_forensics.m4_geometry.operations import M4ComposeWarpOperation\n"
        "from cctv_forensics.shared.crypto import hash_bytes_sha256_hex\n"
        "frames = [cv2.imread(str(Path(sys.argv[1]) / f'frame_{i}.png')) for i in range(3)]\n"
        "table = TransformTable.model_validate_json(Path(sys.argv[2]).read_text())\n"
        "outputs = M4ComposeWarpOperation().execute(frames, {'transform_table': table.model_dump(mode='json')})\n"
        "print(json.dumps([hash_bytes_sha256_hex(frame.tobytes()) for frame in outputs]))\n",
        encoding="utf-8",
    )
    workspace_root = Path(__file__).resolve().parents[2]
    host = subprocess.run(
        [sys.executable, str(runner), str(frame_dir), str(table_path)],
        cwd=workspace_root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert host.returncode == 0, host.stdout + host.stderr
    expected_hashes = json.loads(host.stdout.strip())

    container = subprocess.run(
        [
            docker,
            "run",
            "--rm",
            "--network",
            "none",
            "--mount",
            f"type=bind,src={runner.resolve()},dst=/replay/replay_m4.py,readonly",
            "--mount",
            f"type=bind,src={frame_dir.resolve()},dst=/replay/frames,readonly",
            "--mount",
            f"type=bind,src={table_path.resolve()},dst=/replay/transform-table.json,readonly",
            image_id,
            "python",
            "/replay/replay_m4.py",
            "/replay/frames",
            "/replay/transform-table.json",
        ],
        cwd=workspace_root,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert container.returncode == 0, container.stdout + container.stderr
    assert json.loads(container.stdout.strip()) == expected_hashes


# ==============================================================================
# B4: Requirements: Single-Resample, Masking, Fallback, Validity, Deinterlace
# ==============================================================================

def test_single_resample_guarantee():
    """Prove raw pixels are resampled at most once during geometric restoration."""
    auditor = ResamplingAuditor()
    h, w = 100, 100
    frame = np.ones((h, w, 3), dtype=np.uint8) * 128
    H = np.eye(3, dtype=np.float64)

    map_x, map_y = compute_backward_mapping_grid(w, h, H)
    warped, mask = single_resample_warp(frame, map_x, map_y, auditor=auditor)

    assert auditor.resample_count == 1, f"Expected exactly 1 resample pass, got {auditor.resample_count}"


def test_backward_mapping_rejects_singular_and_malformed_transforms():
    """Invalid recorded geometry must not silently become an identity warp."""
    invalid = (
        np.zeros((3, 3), dtype=np.float64),
        np.diag([1.0, 1.0, 0.0]),
        np.full((3, 3), np.nan),
        np.eye(2),
    )
    for matrix in invalid:
        with pytest.raises(ValueError, match="homography"):
            compute_backward_mapping_grid(8, 8, matrix)


def test_osd_and_moving_object_masking_during_motion_estimation():
    """Verify OSD static text and moving foreground objects are excluded from motion estimation."""
    h, w = 240, 320
    np.random.seed(101)

    # Background texture
    bg0 = np.random.randint(50, 200, (h, w, 3), dtype=np.uint8)
    # Background shifted by (dx=3, dy=2)
    M_bg = np.float32([[1, 0, 3], [0, 1, 2]])
    bg1 = cv2.warpAffine(bg0, M_bg, (w, h))

    # Add STATIC OSD text in top-left: identical in both frames
    cv2.putText(bg0, "CAM-01 2026-11-18 10:00:00", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(bg1, "CAM-01 2026-11-18 10:00:00", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Add MOVING object: box moving rapidly to the right (dx=40)
    bg0[100:150, 50:100] = (0, 0, 255)
    bg1[100:150, 90:140] = (0, 0, 255)

    # Masks
    osd_mask = np.zeros((h, w), dtype=np.uint8)
    osd_mask[0:40, 0:w] = 255  # Exclude top banner

    obj_mask0 = np.zeros((h, w), dtype=np.uint8)
    obj_mask0[90:160, 40:110] = 255

    obj_mask1 = np.zeros((h, w), dtype=np.uint8)
    obj_mask1[90:160, 80:150] = 255

    estimator = MotionEstimator(seed=42)
    table = estimator.estimate_transforms(
        frames=[bg0, bg1],
        osd_mask=osd_mask,
        moving_object_masks=[obj_mask0, obj_mask1]
    )

    assert len(table.transforms) == 2
    t1 = table.transforms[1]
    assert t1.is_reliable is True
    # The estimated matrix must reflect the background shift (dx ~ -3, dy ~ -2)
    # rather than 0 (which the static OSD would have induced) or 40 (which the moving object would have induced)
    mat = t1.get_matrix()
    dx_est = mat[0, 2]
    dy_est = mat[1, 2]
    assert abs(dx_est - (-3.0)) < 1.5, f"Expected dx around -3, got {dx_est}"
    assert abs(dy_est - (-2.0)) < 1.5, f"Expected dy around -2, got {dy_est}"


def test_seeded_known_shake_estimation_has_subpixel_ground_truth_residuals():
    """Measure estimated camera motion against seeded translation/rotation/scale truth."""
    height, width = 720, 960
    rng = np.random.default_rng(20261119)
    base = rng.integers(0, 256, (height, width), dtype=np.uint8)
    base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)

    transforms = [np.eye(3, dtype=np.float64)]
    frames = [base]
    shake_rng = np.random.default_rng(71)
    for _ in range(6):
        angle = float(shake_rng.uniform(-0.55, 0.55))
        scale = float(shake_rng.uniform(0.996, 1.004))
        dx = float(shake_rng.uniform(-3.5, 3.5))
        dy = float(shake_rng.uniform(-3.0, 3.0))
        affine = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
        affine[0, 2] += dx
        affine[1, 2] += dy
        transform = np.vstack([affine, [0.0, 0.0, 1.0]]).astype(np.float64)
        transforms.append(transform)
        frames.append(cv2.warpPerspective(base, transform, (width, height)))

    table = MotionEstimator(seed=71, max_features=1500).estimate_transforms(frames)
    points = np.array(
        [[x, y] for y in range(80, height - 80, 32) for x in range(80, width - 80, 32)],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    roi_points = points[
        (points[:, 0, 0] >= width * 0.35)
        & (points[:, 0, 0] <= width * 0.65)
        & (points[:, 0, 1] >= height * 0.35)
        & (points[:, 0, 1] <= height * 0.65)
    ]
    all_residuals = []
    roi_residuals = []
    for frame_index, source_to_frame in enumerate(transforms[1:], start=1):
        expected_current_to_reference = np.linalg.inv(source_to_frame)
        estimated_current_to_reference = table.transforms[frame_index].get_matrix()
        expected_all = cv2.perspectiveTransform(points, expected_current_to_reference)
        estimated_all = cv2.perspectiveTransform(points, estimated_current_to_reference)
        expected_roi = cv2.perspectiveTransform(roi_points, expected_current_to_reference)
        estimated_roi = cv2.perspectiveTransform(roi_points, estimated_current_to_reference)
        all_residuals.extend(np.linalg.norm(estimated_all - expected_all, axis=2).ravel())
        roi_residuals.extend(np.linalg.norm(estimated_roi - expected_roi, axis=2).ravel())

    moderate_rms = float(np.sqrt(np.mean(np.square(all_residuals))))
    subject_roi_rms = float(np.sqrt(np.mean(np.square(roi_residuals))))
    print(f"G1 ground-truth RMS: moderate={moderate_rms:.6f}px, subject-ROI={subject_roi_rms:.6f}px")
    assert moderate_rms < 0.3, f"Moderate-shake RMS must be < 0.3 px, got {moderate_rms:.6f}"
    assert subject_roi_rms < 0.1, f"Subject-locked ROI RMS must be < 0.1 px, got {subject_roi_rms:.6f}"


def _make_lens_and_rolling_shutter_fixture():
    height, width = 360, 480
    grid_y, grid_x = np.indices((height, width), dtype=np.float32)
    ideal = np.clip(
        126.0
        + 52.0 * np.sin(grid_x / 23.0)
        + 43.0 * np.cos(grid_y / 31.0)
        + 30.0 * np.sin((grid_x + grid_y) / 37.0),
        0,
        255,
    ).astype(np.uint8)
    for x in range(40, width, 60):
        cv2.line(ideal, (x, 20), (x - 15, height - 20), 255, 2)
    for y in range(45, height, 70):
        cv2.circle(ideal, (width // 2, y), 18, 0, 2)

    lens = CameraLensModel(
        fx=330.0,
        fy=325.0,
        cx=width / 2,
        cy=height / 2,
        k1=-0.24,
        k2=0.055,
        provenance="measured_checkerboard",
    )
    h_stab = np.array(
        [[1.004, 0.006, 7.0], [-0.003, 0.997, -5.0], [1e-5, -1.5e-5, 1.0]],
        dtype=np.float64,
    )
    readout_time_s = 0.020
    velocity_xy = (250.0, 0.0)
    raw_y, raw_x = np.indices((height, width), dtype=np.float32)
    distorted_y = raw_y / (1.0 + velocity_xy[1] * readout_time_s / height)
    distorted_x = raw_x - velocity_xy[0] * readout_time_s * distorted_y / height
    camera_matrix, distortion = lens.to_cv_matrix_and_dist()
    raw_points = np.column_stack([distorted_x.ravel(), distorted_y.ravel()]).reshape(-1, 1, 2)
    undistorted_points = cv2.undistortPoints(
        raw_points, camera_matrix, distortion, P=camera_matrix
    ).reshape(-1, 2)
    homogeneous_points = np.column_stack([undistorted_points, np.ones(len(undistorted_points))])
    stabilized_points = (h_stab @ homogeneous_points.T).T
    ideal_points = (
        stabilized_points[:, :2] / stabilized_points[:, 2:3]
    ).reshape(height, width, 2)
    raw = cv2.remap(
        ideal,
        ideal_points[:, :, 0].astype(np.float32),
        ideal_points[:, :, 1].astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    table_payload = {
        "version": "M4-TRANSFORM-v1",
        "width": width,
        "height": height,
        "coordinate_system": "pixel",
        "lens_model": lens.model_dump(mode="json"),
        "rolling_shutter": {
            "readout_time_s": readout_time_s,
            "scan_direction": "top_to_bottom",
            "velocity_xy": list(velocity_xy),
        },
        "transforms": [TransformEntry.from_matrix(0, h_stab).model_dump(mode="json")],
    }
    return ideal, raw, lens, table_payload, velocity_xy, h_stab


def test_known_lens_and_rolling_shutter_correction_reduce_ground_truth_error():
    """Apply known radial distortion/skew and verify both corrections improve RMS."""
    from cctv_forensics.m4_geometry.operations import M4ComposeWarpOperation

    ideal, raw, lens, table_payload, _velocity_xy, h_stab = _make_lens_and_rolling_shutter_fixture()
    operation = M4ComposeWarpOperation()
    combined_params = {"transform_table": table_payload}
    combined = operation.execute([raw], combined_params)[0]

    wrong_map_x, wrong_map_y = compute_reversed_mapping_grid(
        width=raw.shape[1],
        height=raw.shape[0],
        h_stab_matrix=h_stab,
        lens_model=lens,
    )
    wrong_order, _wrong_validity = single_resample_warp(raw, wrong_map_x, wrong_map_y)

    lens_only_table = dict(table_payload)
    lens_only_table["rolling_shutter"] = None
    lens_only = operation.execute([raw], {"transform_table": lens_only_table})[0]
    crop = np.s_[48:-48, 48:-48]
    combined_rms = float(np.sqrt(np.mean((combined[crop].astype(np.float32) - ideal[crop]) ** 2)))
    lens_only_rms = float(np.sqrt(np.mean((lens_only[crop].astype(np.float32) - ideal[crop]) ** 2)))
    uncorrected_rms = float(np.sqrt(np.mean((raw[crop].astype(np.float32) - ideal[crop]) ** 2)))
    wrong_order_rms = float(np.sqrt(np.mean((wrong_order[crop].astype(np.float32) - ideal[crop]) ** 2)))
    print(
        "G2 lens/rolling-shutter intensity RMS (gray levels): "
        f"uncorrected={uncorrected_rms:.4f}, lens-only={lens_only_rms:.4f}, "
        f"combined={combined_rms:.4f}, reversed-order={wrong_order_rms:.4f}"
    )
    assert combined_rms < uncorrected_rms * 0.5
    assert combined_rms < lens_only_rms * 0.7
    assert wrong_order_rms > combined_rms * 3.0
    assert combined_params["_geometry_correction_report"]["lens_distortion"]["status"] == "APPLIED"
    assert combined_params["_geometry_correction_report"]["rolling_shutter"]["status"] == "APPLIED"


def test_missing_lens_or_readout_calibration_is_reported_as_skipped():
    from cctv_forensics.m4_geometry.operations import M4ComposeWarpOperation

    frame = np.full((64, 96), 100, dtype=np.uint8)
    table = TransformTable(
        width=96,
        height=64,
        transforms=[TransformEntry.from_matrix(0, np.eye(3))],
        lens_model=None,
        rolling_shutter=RollingShutterParams(readout_time_s=None, velocity_xy=None),
    )
    params = {"transform_table": table.model_dump(mode="json")}
    output = M4ComposeWarpOperation().execute([frame], params)[0]
    report = params["_geometry_correction_report"]
    assert np.array_equal(output, frame)
    assert report["lens_distortion"] == {
        "status": "SKIPPED",
        "reason": "LENS_CALIBRATION_UNAVAILABLE",
    }
    assert report["rolling_shutter"] == {
        "status": "SKIPPED",
        "reason": "READOUT_TIME_UNAVAILABLE",
    }

    without_velocity = TransformTable(
        width=96,
        height=64,
        transforms=[TransformEntry.from_matrix(0, np.eye(3))],
        rolling_shutter=RollingShutterParams(readout_time_s=0.020, velocity_xy=None),
    )
    velocity_params = {"transform_table": without_velocity.model_dump(mode="json")}
    no_velocity_output = M4ComposeWarpOperation().execute([frame], velocity_params)[0]
    assert np.array_equal(no_velocity_output, frame)
    assert velocity_params["_geometry_correction_report"]["rolling_shutter"] == {
        "status": "SKIPPED",
        "reason": "MOTION_VELOCITY_UNAVAILABLE",
    }


def test_rolling_shutter_compensation_respects_scan_direction():
    points = np.array([[4.0, 0.0], [4.0, 10.0]], dtype=np.float64)
    velocity = (10.0, 0.0)
    top_to_bottom = apply_rolling_shutter_compensation_to_points(
        points,
        height=10,
        rs=RollingShutterParams(readout_time_s=1.0, scan_direction="top_to_bottom"),
        velocity_xy=velocity,
    )
    bottom_to_top = apply_rolling_shutter_compensation_to_points(
        points,
        height=10,
        rs=RollingShutterParams(readout_time_s=1.0, scan_direction="bottom_to_top"),
        velocity_xy=velocity,
    )
    assert np.allclose(top_to_bottom[:, 0], [4.0, 14.0])
    assert np.allclose(bottom_to_top[:, 0], [14.0, 4.0])


def test_known_lens_and_rolling_shutter_forward_inverse_round_trip_under_half_pixel():
    from cctv_forensics.m4_geometry.models import (
        apply_lens_distortion_to_points,
        apply_rolling_shutter_compensation_to_points,
        invert_lens_and_rolling_shutter_points,
    )

    lens = CameraLensModel(
        fx=330.0, fy=325.0, cx=240.0, cy=180.0,
        k1=-0.24, k2=0.055, p1=0.0007, p2=-0.0004,
        provenance="known_synthetic_ground_truth",
    )
    rs = RollingShutterParams(
        readout_time_s=0.020,
        scan_direction="top_to_bottom",
        velocity_xy=(250.0, -32.0),
    )
    points = np.array(
        [[80, 60], [160, 90], [240, 180], [320, 250], [400, 300]],
        dtype=np.float64,
    )
    distorted = apply_lens_distortion_to_points(points, lens)
    sensor_points = apply_rolling_shutter_compensation_to_points(
        distorted, height=360, rs=rs, velocity_xy=rs.velocity_xy
    )
    corrected = invert_lens_and_rolling_shutter_points(
        sensor_points, height=360, lens_model=lens, rs_params=rs
    )
    errors = np.linalg.norm(corrected - points, axis=1)
    rms = float(np.sqrt(np.mean(errors ** 2)))
    maximum = float(np.max(errors))
    print(f"C1 geometric round-trip: rms={rms:.8f}px, max={maximum:.8f}px")
    assert maximum < 0.5


def _make_shifted_texture_pair(seed=123, shape=(240, 320), shift=(6, -3), intensity=(0, 255)):
    height, width = shape
    rng = np.random.default_rng(seed)
    low, high = intensity
    reference = rng.integers(low, high + 1, (height, width), dtype=np.uint8)
    reference = cv2.GaussianBlur(reference, (3, 3), 0.7)
    matrix = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    current = cv2.warpAffine(reference, matrix, (width, height))
    return reference, current


def test_low_light_frame_is_unreliable_and_never_reuses_a_motion_warp():
    reference, shifted = _make_shifted_texture_pair()
    night_rng = np.random.default_rng(99)
    low_light = night_rng.integers(0, 5, reference.shape, dtype=np.uint8)
    table = MotionEstimator(seed=42).estimate_transforms([reference, shifted, low_light])

    assert table.transforms[1].is_reliable is True
    night_entry = table.transforms[2]
    assert night_entry.is_reliable is False
    assert night_entry.fallback_applied is True
    assert np.allclose(night_entry.get_matrix(), np.eye(3)), (
        "an unreliable low-light frame must use identity rather than warp with stale motion"
    )
    featureless_reference = MotionEstimator(seed=42).estimate_transforms(
        [low_light, low_light.copy()]
    )
    assert all(not entry.is_reliable for entry in featureless_reference.transforms)
    assert all(np.allclose(entry.get_matrix(), np.eye(3)) for entry in featureless_reference.transforms)
    gap_table = MotionEstimator(seed=42).estimate_transforms(
        [reference, shifted, low_light],
        frame_pts_s=[0.0, 0.04, 0.40],
        expected_frame_interval_s=0.04,
    )
    gap_night_entry = gap_table.transforms[2]
    assert gap_night_entry.segment_id == 1
    assert gap_night_entry.is_reliable is False
    assert np.allclose(gap_night_entry.get_matrix(), np.eye(3))


def test_ecc_failure_keeps_the_feature_transform(monkeypatch):
    reference, shifted = _make_shifted_texture_pair()

    def fail_ecc(*_args, **_kwargs):
        raise cv2.error("injected ECC failure")

    monkeypatch.setattr(cv2, "findTransformECC", fail_ecc)
    entry = MotionEstimator(seed=42).estimate_transforms([reference, shifted]).transforms[1]
    assert entry.is_reliable is True
    assert entry.fallback_applied is False
    assert np.allclose(entry.get_matrix()[:2, 2], [-6.0, 3.0], atol=1.0)


def test_phase_correlation_fallback_recovers_translation_when_ransac_fails(monkeypatch):
    reference, shifted = _make_shifted_texture_pair()

    def fail_ransac(*_args, **_kwargs):
        return None, None

    monkeypatch.setattr(cv2, "findHomography", fail_ransac)
    entry = MotionEstimator(seed=42).estimate_transforms([reference, shifted]).transforms[1]
    assert entry.is_reliable is True
    assert entry.fallback_applied is True
    assert entry.fallback_reason == "PHASE_CORRELATION"
    assert np.allclose(entry.get_matrix()[:2, 2], [-6.0, 3.0], atol=1.0)


def test_scene_cut_starts_a_new_transform_segment():
    first, first_shift = _make_shifted_texture_pair(seed=31, intensity=(15, 85))
    second, second_shift = _make_shifted_texture_pair(seed=32, intensity=(170, 240))
    frames = [first, first_shift, second, second_shift]
    table = MotionEstimator(seed=42).estimate_transforms(
        frames,
        frame_pts_s=[0.0, 0.04, 0.08, 0.12],
    )

    assert table.transforms[2].segment_id == 1
    assert table.transforms[2].segment_start_reason == "SCENE_CUT"
    assert np.allclose(table.transforms[2].get_matrix(), np.eye(3))
    assert table.transforms[3].segment_id == 1
    assert table.transforms[3].is_reliable is True


def test_duplicate_and_gap_frames_are_classified_from_pts():
    reference, shifted = _make_shifted_texture_pair(seed=53)
    frames = [reference, shifted, shifted.copy(), reference, shifted]
    table = MotionEstimator(seed=42).estimate_transforms(
        frames,
        frame_pts_s=[0.0, 0.04, 0.04, 0.20, 0.24],
    )

    duplicate = table.transforms[2]
    assert duplicate.timing_status == "DUPLICATE_PTS"
    assert duplicate.is_reliable is False
    assert duplicate.source_pts_s == 0.04
    assert np.allclose(duplicate.get_matrix(), np.eye(3))
    gap_anchor = table.transforms[3]
    assert gap_anchor.timing_status == "PTS_GAP_NEW_SEGMENT"
    assert gap_anchor.segment_id == 1
    assert gap_anchor.segment_start_reason == "PTS_GAP"
    assert table.transforms[4].segment_id == 1
    assert table.transforms[4].is_reliable is True
    assert np.allclose(table.transforms[4].get_matrix()[:2, 2], [-6.0, 3.0], atol=1.0)


def test_subject_locked_alignment_is_subpixel_and_excludes_high_residual_frames():
    height, width = 320, 480
    rng = np.random.default_rng(771)
    reference = np.zeros((height, width), dtype=np.uint8)
    reference[135:190, 155:325] = rng.integers(
        30, 240, (55, 170), dtype=np.uint8
    )
    cv2.putText(reference, "PL8 4X7", (175, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
    subject_mask = np.zeros((height, width), dtype=np.uint8)
    subject_mask[135:190, 155:325] = 255

    source_to_frame = np.array(
        [[1.0, 0.0, 3.35], [0.0, 1.0, -2.25], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    moved = cv2.warpPerspective(reference, source_to_frame, (width, height))
    moved_mask = cv2.warpPerspective(
        subject_mask, source_to_frame, (width, height), flags=cv2.INTER_NEAREST
    )
    unrelated = reference.copy()
    unrelated[135:190, 155:325] = rng.integers(
        0, 256, (55, 170), dtype=np.uint8
    )
    masks = [subject_mask, moved_mask, subject_mask]

    alignment = MotionEstimator(seed=19, max_features=1200).estimate_subject_locked_alignment(
        [reference, moved, unrelated],
        masks,
        max_residual_rms=1.0,
    )
    estimated = alignment.transform_table.transforms[1].get_matrix()
    reference_points = np.array(
        [[[180.0, 148.0]], [[240.0, 160.0]], [[300.0, 180.0]]],
        dtype=np.float32,
    )
    current_points = cv2.perspectiveTransform(
        reference_points, source_to_frame.astype(np.float32)
    )
    aligned_points = cv2.perspectiveTransform(current_points, estimated)
    registration_rms = float(
        np.sqrt(np.mean(np.sum((aligned_points - reference_points) ** 2, axis=2)))
    )
    print(
        "G4 subject alignment: "
        f"registration_rms={registration_rms:.6f}px, "
        f"accepted={alignment.accepted_frame_indices}, "
        f"excluded={alignment.excluded_frame_indices}"
    )
    assert registration_rms < 0.15
    assert alignment.accepted_frame_indices == [0, 1]
    assert alignment.excluded_frame_indices == [2]
    assert alignment.residual_rms_px[2] > 1.0
    assert set(alignment.aligned_frames) == {0, 1}


def test_unreliable_frame_detection_and_fallback():
    """Verify is_reliable=False when inliers < 30% or RMS > 3.0 px, and fallback applied."""
    h, w = 200, 200
    ref_frame = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    # Corrupted / blank frame (featureless wall or severe glitch)
    featureless_frame = np.ones((h, w, 3), dtype=np.uint8) * 128

    estimator = MotionEstimator(seed=42, min_inlier_ratio=0.30)
    table = estimator.estimate_transforms([ref_frame, featureless_frame])

    entry1 = table.transforms[1]
    assert entry1.is_reliable is False
    assert entry1.fallback_applied is True
    assert entry1.fallback_reason is not None
    # Fallback to identity
    assert np.allclose(entry1.get_matrix(), np.eye(3))


def test_validity_mask_and_strict_zero_borders():
    """Verify validity mask is 0 outside sensor bounds and out-of-bounds pixels are strictly 0."""
    h, w = 100, 100
    frame = np.ones((h, w, 3), dtype=np.uint8) * 200

    # Shift image by 20 pixels to the right
    H = np.array([
        [1.0, 0.0, 20.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    map_x, map_y = compute_backward_mapping_grid(w, h, H)
    warped, validity_mask = single_resample_warp(frame, map_x, map_y)

    # In output, the left strip [0:20] has no source pixels (out of bounds)
    assert np.all(validity_mask[:, 0:19] == 0)
    assert np.all(warped[:, 0:19] == 0), "Out of bounds pixels must be strictly zero (no border replication)"
    # Valid area
    assert np.all(validity_mask[:, 25:95] == 255)
    assert np.all(warped[:, 25:95] == 200)


def test_comb_metric_detects_combing_but_not_a_progressive_gradient():
    from cctv_forensics.m4_geometry.deinterlace import detect_interlacing
    from cctv_forensics.m4_geometry.operations import M4DetectInterlacingOperation

    height, width = 64, 96
    combed = np.empty((height, width), dtype=np.uint8)
    combed[0::2] = 80
    combed[1::2] = 180
    progressive = np.tile(
        np.linspace(60, 180, height, dtype=np.uint8)[:, None], (1, width)
    )

    comb_result = detect_interlacing(combed, threshold=1.5)
    progressive_result = detect_interlacing(progressive, threshold=1.5)
    assert comb_result["is_interlaced"] is True
    assert comb_result["comb_metric"] > comb_result["threshold"]
    assert progressive_result["is_interlaced"] is False
    assert progressive_result["comb_metric"] < progressive_result["threshold"]
    detector_params = {"comb_threshold": 1.5}
    unchanged = M4DetectInterlacingOperation().execute(
        [combed, progressive], detector_params
    )
    assert all(np.array_equal(actual, original) for actual, original in zip(unchanged, [combed, progressive]))
    assert [
        item["is_interlaced"] for item in detector_params["_interlacing_metadata"]["frames"]
    ] == [True, False]


def test_deinterlace_preserves_source_lines_and_labels_synthetic_pixels():
    """Field output must exactly equal captured lines; generated lines carry metadata."""
    from cctv_forensics.m4_geometry.operations import (
        M4DeinterlaceEvidentiaryOperation,
        M4DeinterlaceInterpolatedOperation,
    )

    h, w = 10, 10
    frame = np.arange(h * w, dtype=np.uint8).reshape(h, w)
    top_fields = deinterlace_field_separation([frame], top_field_first=True)
    assert len(top_fields) == 2
    assert np.array_equal(top_fields[0], frame[0::2])
    assert np.array_equal(top_fields[1], frame[1::2])
    bottom_fields = deinterlace_field_separation([frame], top_field_first=False)
    assert np.array_equal(bottom_fields[0], frame[1::2])
    assert np.array_equal(bottom_fields[1], frame[0::2])
    odd_height_source = np.arange(9 * w, dtype=np.uint8).reshape(9, w)
    odd_height_fields = deinterlace_field_separation([odd_height_source])
    assert np.array_equal(odd_height_fields[0], odd_height_source[0::2])
    assert np.array_equal(odd_height_fields[1], odd_height_source[1::2])
    assert sum(field.shape[0] for field in odd_height_fields) == odd_height_source.shape[0]

    evidentiary_params = {"top_field_first": True}
    evidentiary_fields = M4DeinterlaceEvidentiaryOperation().execute(
        [frame], evidentiary_params
    )
    assert all(np.array_equal(field, expected) for field, expected in zip(top_fields, evidentiary_fields))
    assert evidentiary_params["_deinterlace_metadata"]["synthetic_pixel_count"] == 0

    interpolated_params = {"top_field_first": True}
    interpolated_frames = M4DeinterlaceInterpolatedOperation().execute(
        [frame], interpolated_params
    )
    metadata = interpolated_params["_deinterlace_metadata"]
    assert len(interpolated_frames) == 1
    assert interpolated_frames[0].shape == (h, w)
    assert metadata["label"] == "interpolated"
    assert metadata["tier"] == "LEAD"
    assert metadata["synthetic_pixel_count"] == (h // 2) * w


def test_m4_operations_registered_in_m3_registry():
    """Verify M4 operations are registered in M3 recipe registry and accessible."""
    op_compose = registry.get("m4_compose_warp")
    assert op_compose.name == "m4_compose_warp"
    assert op_compose.determinism_class.value == "D0"

    op_estimate = registry.get("m4_stabilize_estimate")
    assert op_estimate.name == "m4_stabilize_estimate"
    assert op_estimate.determinism_class.value == "D1"

    op_deinterlace_ev = registry.get("m4_deinterlace_evidentiary")
    assert op_deinterlace_ev.name == "m4_deinterlace_evidentiary"
    assert op_deinterlace_ev.determinism_class.value == "D0"

    op_deinterlace_int = registry.get("m4_deinterlace_interpolated")
    assert op_deinterlace_int.name == "m4_deinterlace_interpolated"
    assert op_deinterlace_int.default_tier.value == "lead"

    op_detect_interlace = registry.get("m4_detect_interlacing")
    assert op_detect_interlace.name == "m4_detect_interlacing"
    assert op_detect_interlace.determinism_class.value == "D0"


def test_readme_m4_scope_matches_verified_and_unavailable_checks():
    readme = Path(__file__).resolve().parents[2] / "README.md"
    text = readme.read_text(encoding="utf-8")
    assert "## M4 verification scope" in text
    assert "| M4 overall |" in text and "| NOT DONE |" in text
    assert "| G1 |" in text and "0.041612 px" in text
    assert "| G2 |" in text and "8.6020 gray levels" in text
    assert "| G3 |" in text and "DUPLICATE_PTS" in text
    assert "| G4 |" in text and "0.114252 px" in text
    assert "| G5 |" in text and "synthetic pixel count" in text
    assert "| G6 |" in text and "COULD NOT RUN" in text

