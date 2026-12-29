export type WorkspaceMode = "quick" | "professional" | "forensic";
export type RestorationMode = "conservative" | "general_neural" | "ai_lead" | "compare_all";
export type CompareViewMode = "side_by_side" | "slider" | "toggle";

export type FaceOutputClass =
  | "ORIGINAL_OBSERVATION"
  | "CONVENTIONAL_DERIVATIVE"
  | "MULTIFRAME_RECONSTRUCTION"
  | "AI_ASSISTED_LEAD_DERIVATIVE";

export interface FaceLandmarks5Pt {
  right_eye: [number, number];
  left_eye: [number, number];
  nose_tip: [number, number];
  mouth_right: [number, number];
  mouth_left: [number, number];
  reliability_score: number;
  accepted: boolean;
  rejection_reason?: string | null;
  inter_ocular_px: number;
  roll_deg: number;
  yaw_symmetry_ratio: number;
}

export interface FaceDetectionRecord {
  face_region_id: string;
  frame_index: number;
  pts_us?: number | null;
  bbox_xyxy: [number, number, number, number];
  raw_score: number;
  detector_id: string;
  detector_sha256: string;
  input_resolution: [number, number];
  coordinate_space: string;
  proposal_source: string;
  landmarks?: FaceLandmarks5Pt | null;
  limitations: string[];
}

export interface FaceGeometryRecord {
  applied_alignment: boolean;
  alignment_method: string;
  bypass_reason?: string | null;
  source_bbox_xyxy: number[];
  expanded_bbox_xyxy: number[];
  transform_matrix_2x3?: number[][] | null;
  inverse_matrix_2x3?: number[][] | null;
  interpolation: string;
  original_crop_wh: [number, number];
  aligned_wh: [number, number];
  margin_ratio: number;
  validity_coverage: number;
}

export interface FaceQualityMetrics {
  face_width_px: number;
  face_height_px: number;
  inter_ocular_px: number;
  laplacian_sharpness: number;
  blur_severity: number;
  exposure_mean: number;
  dynamic_range: number;
  contrast_std: number;
  noise_sigma: number;
  compression_blockiness: number;
  saturation_mean: number;
  highlight_clip_fraction: number;
  underexposed_fraction: number;
  occlusion_estimate: number;
  landmark_reliability: number;
  pose_distortion_score: number;
  texture_entropy: number;
  source_information_score: number;
  usability_verdict: string;
  insufficient_source_detail: boolean;
  composite_rank_score: number;
  rejection_reasons: string[];
}

export interface RestorationAlternativeRecord {
  variant_id: string;
  display_name: string;
  operation_or_model: string;
  model_sha256?: string | null;
  parameters: Record<string, unknown>;
  output_wh: [number, number];
  output_class: FaceOutputClass;
  effective_tier: "evidentiary" | "lead";
  watermarked: boolean;
  image_b64?: string | null;
  artifact_metrics: Record<string, unknown>;
  comparison_vs_original: Record<string, unknown>;
  forward_degradation_residual?: {
    degradation_model?: string;
    residual_mad?: number;
    residual_rms?: number;
    residual_max?: number;
    consistent_within_bound?: boolean;
    limitation?: string;
  } | null;
  warnings: string[];
  elapsed_ms: number;
  error?: string | null;
}

export interface M9CandidateFrame {
  frame_index: number;
  pts_us?: number | null;
  accepted: boolean;
  composite_rank_score: number;
  usability_verdict: string;
  laplacian_sharpness?: number;
  rejection_reasons?: string[];
  thumb_b64?: string | null;
}

export interface M9FaceObservation {
  observation_id: string;
  local_face_track_id?: string | null;
  local_scope_note: string;
  source_artifact_sha256: string;
  frame_indices_used: number[];
  timestamps_us: Array<number | null>;
  detection: FaceDetectionRecord;
  geometry: FaceGeometryRecord;
  quality: FaceQualityMetrics;
  candidate_frames: M9CandidateFrame[];
  rejected_frames: M9CandidateFrame[];
  alternatives: Record<string, RestorationAlternativeRecord>;
  multiframe_provenance?: {
    applied?: boolean;
    reason?: string;
    accepted_count?: number;
    rejected_count?: number;
    contributors?: Array<Record<string, unknown>>;
  } | null;
  temporal_consistency?: Record<string, unknown> | null;
  uncertainty_analysis: {
    insufficient_source_detail?: boolean;
    source_information_score?: number;
    max_unsupported_detail_fraction?: number;
    forward_inconsistent_variants?: string[];
    temporal_flicker_index?: number;
    statements?: string[];
    forensic_disclosure?: string;
  };
  operator_confirmation: {
    group_confirmed?: boolean;
    rejected_frame_indices?: number[];
    continuity_notes?: string[];
    note?: string;
  };
  provenance: Record<string, unknown>;
}

export interface M9AnalysisConfig {
  recipe_id: string;
  name: string;
  restoration_mode: string;
  detector_id: string;
  detector_runtime: string;
  device: string;
  detector_conf: number;
  detector_nms_iou: number;
  detector_input_size: number;
  enable_roi_filter: boolean;
  roi_box_xyxy: [number, number, number, number] | null;
  manual_bbox_xyxy: [number, number, number, number] | null;
  enable_alignment: boolean;
  crop_margin_ratio: number;
  aligned_size: number;
  alignment_interpolation: string;
  preserve_aspect_without_landmarks: boolean;
  photometric_ops: string[];
  exposure_gamma: number;
  clahe_clip_limit: number;
  denoise_strength: number;
  preserve_monochrome_ir: boolean;
  detail_ops: string[];
  sharpen_amount: number;
  deblur_kernel_size: number;
  deblur_iterations: number;
  detail_upscale_factor: number;
  enable_neural_general: boolean;
  neural_general_op: string;
  enable_gfpgan: boolean;
  gfpgan_blend: number;
  gfpgan_enhance_background: boolean;
  enable_codeformer: boolean;
  codeformer_fidelity_weights: number[];
  default_codeformer_fidelity: number;
  enable_multiframe_fusion: boolean;
  multiframe_method: string;
  top_k_frames: number;
  enable_temporal_smoothing: boolean;
  temporal_ema_alpha: number;
  watermark_lead_exports: boolean;
  sample_stride: number;
  enable_m7_person_zoom: boolean;
}

export interface M9VideoMetadata {
  filename: string;
  sha256: string;
  file_size_bytes: number;
  container: string;
  codec: string;
  pix_fmt: string;
  bit_depth: number;
  color_space: string;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_sec: number;
  is_vfr_candidate: boolean;
}

export interface M9RegisteredVideo {
  video_id: string;
  source_path: string;
  browser_video_path: string;
  stream_url: string;
  browser_proxy_generated?: boolean;
  metadata: M9VideoMetadata;
}

export interface M9SampleItem {
  sample_id: string;
  title: string;
  description: string;
  path: string;
}

export interface M9PresetItem {
  preset_id: string;
  name: string;
  description: string;
  restoration_mode: string;
  detector_id: string;
  enable_alignment: boolean;
  enable_multiframe_fusion: boolean;
  enable_gfpgan: boolean;
  gfpgan_blend?: number;
  enable_codeformer: boolean;
  codeformer_fidelity_weights?: number[];
  photometric_ops: string[];
  detail_ops: string[];
}

export interface M9JobRecord {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  progress_pct: number;
  stage: string;
  error?: string | null;
  telemetry?: Record<string, unknown>;
  result?: {
    job_id: string;
    observations: M9FaceObservation[];
    manifest: Record<string, unknown>;
    artifacts: Array<{ role: string; path: string; sha256?: string; size_bytes?: number; output_class?: string }>;
  } | null;
}
