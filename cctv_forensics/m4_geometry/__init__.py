"""
M4: Geometric Restoration Package.
Modules:
- schemas: TransformTable, TransformEntry, CameraLensModel, RollingShutterParams
- precision: float64 IEEE-754 hex precision vs Q16.16 fixed-point analysis
- models: backward mapping coordinate grid calculation
- resampler: single-resample engine and validity mask generator
- estimator: D1 deterministic motion estimator with OSD & object masking
- deinterlace: evidentiary field separation vs interpolated deinterlacing
- operations: M3 operations for geometric restoration
"""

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
    quantize_q16_16,
    quantize_matrix_q16_16,
    compute_projection_displacements,
    generate_perspective_rotation_matrix
)
from cctv_forensics.m4_geometry.models import (
    compute_backward_mapping_grid,
    compute_reversed_mapping_grid
)
from cctv_forensics.m4_geometry.resampler import (
    single_resample_warp,
    compute_validity_mask,
    GLOBAL_RESAMPLE_AUDITOR
)
from cctv_forensics.m4_geometry.estimator import MotionEstimator
from cctv_forensics.m4_geometry.alignment import SubjectAlignmentResult, align_subject_sequence
from cctv_forensics.m4_geometry.deinterlace import (
    compute_comb_metric,
    detect_interlacing,
    deinterlace_field_separation,
    deinterlace_spatial_interpolation
)
from cctv_forensics.m4_geometry.operations import (
    M4ComposeWarpOperation,
    M4StabilizeEstimateOperation,
    M4DetectInterlacingOperation,
    M4DeinterlaceEvidentiaryOperation,
    M4DeinterlaceInterpolatedOperation
)

