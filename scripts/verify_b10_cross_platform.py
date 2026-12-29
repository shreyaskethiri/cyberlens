import hashlib
import json
import platform
import sys
import numpy as np
import cv2

from cctv_forensics.m3_engine.registry import registry
from cctv_forensics.m4_geometry.schemas import TransformTable, TransformEntry

fixture = "cctv_forensics/tests/fixtures/d0_cross_platform/input_frames.npy"
frames = np.load(fixture, allow_pickle=False)

print("PLATFORM:", platform.platform())
print("ARCHITECTURE:", platform.machine())
print("PYTHON:", sys.version)
print("NUMPY:", np.__version__)
print("OPENCV:", cv2.__version__)
print("INPUT_SHA256:", hashlib.sha256(open(fixture, "rb").read()).hexdigest())
print("INPUT_SHAPE:", frames.shape)

identity = np.eye(3, dtype=np.float64)
table = TransformTable(
    width=frames.shape[2],
    height=frames.shape[1],
    transforms=[TransformEntry.from_matrix(i, identity) for i in range(len(frames))]
)

tests = {
    "deinterlace": {"mode": "linear"},
    "temporal_median_denoise": {"window_radius": 1},
    "clahe_gamma": {"clip_limit": 2.0, "gamma": 1.0, "tile_size": 2},
    "m4_compose_warp": {"transform_table": table},
    "m4_detect_interlacing": {"comb_threshold": 1.5},
    "m4_deinterlace_evidentiary": {"top_field_first": True},
    "m4_deinterlace_interpolated": {"top_field_first": True},
}

failed = False

for name, params in tests.items():
    try:
        output = registry.get(name).execute(list(frames), params)
        array = np.ascontiguousarray(np.stack(output))

        metadata = {k: v for k, v in params.items() if k.startswith("_")}
        metadata_json = json.dumps(
            metadata, sort_keys=True, separators=(",", ":"), default=str
        )

        print(json.dumps({
            "operation": name,
            "status": "PASS",
            "shape": list(array.shape),
            "pixel_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
            "metadata_sha256": (
                hashlib.sha256(metadata_json.encode()).hexdigest()
                if metadata else "N/A"
            )
        }, sort_keys=True))
    except Exception as exc:
        failed = True
        print(json.dumps({
            "operation": name,
            "status": "ERROR",
            "error": f"{type(exc).__name__}: {exc}"
        }, sort_keys=True))

if failed:
    sys.exit(1)

print("FINAL_RESULT: ALL_OPERATIONS_EXECUTED_SUCCESSFULLY")
