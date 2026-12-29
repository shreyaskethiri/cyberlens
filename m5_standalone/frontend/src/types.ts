export interface ParamFieldSchema {
  type: "float" | "int" | "bool" | "select";
  min?: number;
  max?: number;
  step?: number;
  default: any;
  options?: string[];
  label?: string;
}

export interface OperationCatalogEntry {
  name: string;
  version: string;
  category: string;
  display_name: string;
  default_tier: "evidentiary" | "lead";
  determinism_class: "D0" | "D1" | "D2";
  provenance_class: string;
  is_temporal: boolean;
  requires_color: boolean;
  allowed_bit_depths: number[];
  param_schema: Record<string, ParamFieldSchema>;
  math_card: {
    algorithm: string;
    formula: string;
    assumptions: string;
    model_id?: string;
    license?: string;
    commercial_use_allowed?: boolean;
    expected_sha256?: string;
    upstream_repo?: string;
    paper_or_reference?: string;
  };
}

export interface PipelineStep {
  step_id: string;
  operation: string;
  enabled: boolean;
  params: Record<string, any>;
  param_source: string;
  operator_reason?: string | null;
  roi?: [number, number, number, number] | null;
  runtime?: string | null;
  device?: string | null;
}

export interface PipelineRecipe {
  recipe_id: string;
  name: string;
  description?: string;
  steps: PipelineStep[];
  temporal_consistency_enabled: boolean;
  preserve_bit_depth: boolean;
  allow_lead_operations: boolean;
  watermark_lead_outputs: boolean;
  ir_policy: string;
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

export interface VideoRecord {
  video_id: string;
  display_name: string;
  metadata: VideoMetadata;
  stream_path: string;
  proxy_used: boolean;
  registered_at: string;
}

export interface HistogramsSet {
  y: number[];
  r?: number[];
  g?: number[];
  b?: number[];
}

export interface AnalysisResponse {
  summary: Record<string, any>;
  representative_frame_index: number;
  representative_histograms: HistogramsSet;
  per_frame_metrics: Record<string, any>[];
  recommendations: {
    recommended_steps: {
      step_id: string;
      operation: string;
      params: Record<string, any>;
      param_source: string;
      reason: string;
      tier: string;
    }[];
    reasons: string[];
    warnings: string[];
    recommended_temporal_consistency: boolean;
    contains_lead_ai_steps: boolean;
  };
}

export interface ComparisonMetrics {
  before: Record<string, any>;
  after: Record<string, any>;
  deltas: Record<string, number>;
  histograms: {
    before: HistogramsSet;
    after: HistogramsSet;
  };
  reference_metrics: {
    reference_verified: boolean;
    psnr_db: number;
    ssim: number;
  } | null;
  reference_note: string;
  warnings: string[];
}

export interface PreviewResponse {
  preview_id: string;
  video_id: string;
  frame_index: number;
  pts_us: number | null;
  raw_image_url: string;
  enhanced_image_url: string;
  effective_tier: "evidentiary" | "lead";
  effective_determinism: string;
  effective_provenance: string;
  is_ir_input: boolean;
  watermark_applied: boolean;
  warnings: string[];
  elapsed_ms: number;
  step_records: any[];
  comparison: ComparisonMetrics;
}

export interface ModelSpecInfo {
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
  spatial_divisor: number;
  temporal_window: number;
  default_tile_size: number;
  default_tile_overlap: number;
  recommended_runtime: string;
  supported_runtimes: string[];
  limitations: string;
  weights_exists: boolean;
  onnx_exists: boolean;
  verification?: {
    status: string;
    verified: boolean;
    actual_sha256: string | null;
    actual_size_bytes: number;
    error: string | null;
  };
}

export interface JobRecord {
  job_id: string;
  video_id: string;
  source_name: string;
  source_path: string;
  mode: string;
  start_frame: number;
  end_frame: number;
  export_formats: string[];
  status: "QUEUED" | "RUNNING" | "COMPLETED" | "CANCELLED" | "FAILED" | "INTERRUPTED";
  created_at_utc: string;
  completed_at_utc?: string;
  progress: {
    frames_done: number;
    frames_total: number;
    progress_pct: number;
    current_frame_index?: number;
    elapsed_sec: number;
    fps: number;
    eta_sec: number;
    rss_mb: number;
    peak_rss_mb: number;
  };
  effective_tier?: "evidentiary" | "lead";
  effective_determinism?: string;
  effective_provenance?: string;
  is_ir_input?: boolean;
  watermark_applied?: boolean;
  warnings?: string[];
  error?: string;
  primary_video_path?: string;
  browser_video_path?: string;
  browser_proxy_generated?: boolean;
  manifest_path?: string;
  artifacts?: {
    role: string;
    path: string;
    format_kind?: string;
    frames_written?: number;
    size_bytes: number;
    sha256: string;
  }[];
  metrics_comparison?: ComparisonMetrics;
  recipe?: PipelineRecipe;
}
