export interface SampleMediaItem {
  group: string;
  name: string;
  path: string;
  size_bytes: number;
  ext: string;
}

export interface VideoMetadata {
  path: string;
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
  has_audio: boolean;
  is_vfr_candidate: boolean;
  first_pts_us: number | null;
  last_pts_us: number | null;
}

export interface OpenMediaResponse {
  media_id: string;
  metadata: VideoMetadata;
  browser_playable_native: boolean;
  high_bit_depth_notice: string | null;
}

export interface ParamFieldSchema {
  type: 'float' | 'int' | 'select' | 'bool';
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
  default: string | number | boolean;
  label: string;
}

export interface OperationSpec {
  name: string;
  display_name: string;
  category: string;
  version: string;
  tier: 'evidentiary' | 'lead';
  determinism_class: 'D0' | 'D1' | 'D2';
  provenance_class: string;
  is_temporal: boolean;
  is_super_resolution: boolean;
  requires_color: boolean;
  allowed_bit_depths: number[];
  param_schema: Record<string, ParamFieldSchema>;
  math_card: {
    algorithm: string;
    formula: string;
    assumptions: string;
  };
}

export interface PipelineStep {
  step_id: string;
  operation: string;
  params: Record<string, unknown>;
  param_source: string;
  enabled: boolean;
  runtime?: string;
  device?: string;
  tile_size?: number;
}

export interface PresetItem {
  preset_id: string;
  name: string;
  description: string;
  tier: string;
  steps: { operation: string; params: Record<string, unknown>; param_source: string }[];
}

export interface ROIBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface ModelSpec {
  model_id: string;
  operation_name: string;
  display_name: string;
  category: string;
  task_summary: string;
  weights_filename: string;
  onnx_filename: string;
  source_url: string;
  upstream_repo: string;
  paper_or_reference: string;
  license: string;
  commercial_use_allowed: boolean;
  expected_sha256: string;
  expected_size_bytes: number;
  native_scale: number;
  spatial_divisor: number;
  temporal_window: number;
  is_generative: boolean;
  is_onnx_native: boolean;
  default_tile_size: number;
  recommended_runtime: string;
  supported_runtimes: string[];
  limitations: string;
  weights_exists: boolean;
  onnx_exists: boolean;
  verification?: {
    status: string;
    verified: boolean;
    actual_size_bytes: number;
    actual_sha256: string | null;
    error: string | null;
  };
}

export interface ContributorRecord {
  frame_index: number;
  accepted: boolean;
  rejection_reason: string | null;
  alignment_residual?: number;
  registration_residual: number;
  registration_confidence: number;
  sharpness_score: number;
  blocking_score: number;
  subpixel_shift_xy: [number, number];
  fusion_weight: number;
  registration_method: string;
}

export interface PSFResponse {
  psf_png_b64: string;
  mtf_png_b64: string;
  kernel_size: [number, number];
  energy_sum: number;
  peak_value: number;
  mtf_half_cutoff_ratio: number;
  spec: Record<string, unknown>;
}

export interface BlurEstimateResponse {
  media_id: string;
  frame_index: number;
  blur_analysis: {
    laplacian_sharpness: number;
    hf_fft_energy_ratio: number;
    blur_severity: number;
    gradient_coherence: number;
    candidate_motion_angle_deg: number;
    dominant_blur_indicator: string;
    edge_spread: {
      sigma_est: number;
      confidence: number;
      edges_sampled: number;
      rejected: boolean;
      assumption: string;
    };
    recommended_kernel: {
      blur_type: string;
      kernel_size: number;
      sigma: number;
      defocus_radius: number;
      motion_length: number;
      motion_angle_deg: number;
      estimation_method: string;
      confidence: number;
    };
  };
  consistency_kernel_search?: Record<string, unknown> | null;
  psf_visualization: PSFResponse;
}

export interface PreviewResponse {
  media_id: string;
  source_frame_index: number;
  raw_png_b64: string;
  restored_png_b64: string;
  raw_width: number;
  raw_height: number;
  output_width: number;
  output_height: number;
  scale_factor: number;
  roi_applied: [number, number, number, number] | null;
  roi_stitched_to_canvas: boolean;
  effective_tier: 'evidentiary' | 'lead';
  effective_determinism: string;
  effective_provenance: string;
  is_ir_monochrome: boolean;
  watermark_applied: boolean;
  blur_kernel_used: Record<string, unknown> | null;
  step_records: Array<{
    step_id: string;
    operation: string;
    display_name: string;
    tier: string;
    determinism_class: string;
    step_scale: number;
    elapsed_ms: number;
    warnings: string[];
    telemetry: Record<string, unknown>;
  }>;
  ai_models_used: Array<Record<string, unknown>>;
  contributors: ContributorRecord[];
  multiframe_summary: Record<string, unknown> | null;
  consistency: {
    verdict: string;
    observation_residual_rms: number;
    observation_residual_max: number;
    noise_sigma_est: number;
    residual_tolerance_rms: number;
    residual_autocorrelation: number;
    color_drift: number;
    ambiguity_note: string;
    warnings: string[];
  };
  metrics_compare: {
    before: Record<string, unknown>;
    after: Record<string, unknown>;
    deltas: Record<string, number>;
    reference_note: string;
  };
  warnings: string[];
  elapsed_ms: number;
}

export interface MultiFrameInspectResponse {
  media_id: string;
  source_frame_index: number;
  mode: string;
  verdict: string;
  scale_factor?: number;
  raw_png_b64: string;
  restored_png_b64: string;
  support_map_png_b64: string;
  uncertainty_map_png_b64?: string | null;
  residual_map_png_b64?: string | null;
  bootstrap_map_png_b64?: string | null;
  contributors: ContributorRecord[];
  summary: Record<string, unknown>;
  warnings: string[];
}

export interface JobItem {
  job_id: string;
  media_id: string;
  status: string;
  created_at: string;
  execution_mode: string;
  progress: {
    percent?: number;
    processed_frames?: number;
    total_frames?: number;
    current_frame_index?: number;
    elapsed_sec?: number;
    output_width?: number;
    output_height?: number;
    scale_factor?: number;
  };
  effective_tier?: string | null;
  effective_determinism?: string | null;
  scale_factor?: number | null;
  output_dimensions?: { width: number; height: number } | null;
  artifacts: Array<{
    role: string;
    path: string;
    format_kind?: string;
    filename?: string;
    sha256: string;
    size_bytes: number;
    width?: number;
    height?: number;
    scale_factor?: number;
  }>;
  metrics_summary?: Record<string, unknown>;
  warnings: string[];
  error?: string | null;
  manifest?: Record<string, unknown> | null;
}
