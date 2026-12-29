"""M10 Multi-Camera Vehicle Re-Identification, Correlation & Investigation Module (Non-Biometric)."""

import os
import tempfile

# Prevent Windows OpenMP / OpenVINO telemetry initialization failures across mixed CV/Torch/FAISS stacks
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
if "LOCALAPPDATA" not in os.environ or not os.access(os.environ.get("LOCALAPPDATA", ""), os.W_OK):
    os.environ["LOCALAPPDATA"] = tempfile.gettempdir()
