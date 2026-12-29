export type WorkspaceMode = "quick" | "professional" | "forensic";

export interface VideoMetadata {
  filename: string;
  sha256: string;
  file_size_bytes: number;
  container: string;
  codec: string;
  pix_fmt: string;
  bit_depth: number;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_sec: number;
}

export interface MediaItem {
  media_id: string;
  label: string;
  metadata: VideoMetadata;
  stream_url: string;
}

export interface M8AnalysisConfig {
  recipe_id: string;
  name: string;
  detector_id: string;
  detector_runtime: string;
  device: string;
  detector_conf: number;
  detector_nms_iou: number;
  ocr_engine: string;
  use_dual_ocr: boolean;
  secondary_ocr_engine: string;
  include_tesseract_baseline: boolean;
  enable_rectification: boolean;
  rectification_interpolation: string;
  force_layout: string;
  restoration_mode: string;
  enable_multiframe_fusion: boolean;
  top_k_frames: number;
  use_m7_vehicle_proposals: boolean;
  enable_grammar: boolean;
  allowed_formats: string[];
  unknown_char_threshold: number;
  unknown_margin_threshold: number;
  temperature_scaling: number;
  top_n_hypotheses: number;
  sample_stride: number;
  source_artifact_tier: string;
  manual_bbox_xyxy?: number[] | null;
  manual_corners_px?: number[][] | null;
}

export interface CharProbabilityInfo {
  pos: number;
  char: string;
  display_char: string;
  raw_prob: number;
  calibrated_prob: number;
  top2_char: string;
  top2_prob: number;
  margin: number;
  is_uncertain: boolean;
  alternatives: [string, number][];
}

export interface PlateHypothesis {
  rank: number;
  text: string;
  pattern_text_with_unknowns: string;
  raw_score: number;
  calibrated_confidence: number;
  grammar_matched: boolean;
  format_type: string;
  per_char: CharProbabilityInfo[];
  unknown_positions: number[];
  notes: string[];
}

export interface M8PlateObservation {
  plate_observation_id: string;
  local_plate_track_id?: string | null;
  associated_m7_vehicle_track_id?: string | null;
  status: string;
  source_artifact_sha256: string;
  frame_indices_used: number[];
  timestamps_us: (number | null)[];
  bounding_boxes: number[][];
  rectification: {
    applied: boolean;
    bypass_reason?: string | null;
    layout_type: string;
    corners_px: number[][];
    interpolation: string;
    output_size_wh: [number, number];
    perspective_skew_deg: number;
  };
  quality: {
    width_px: number;
    height_px: number;
    char_height_est_px: number;
    laplacian_sharpness: number;
    motion_blur_score: number;
    glare_fraction: number;
    underexposed_fraction: number;
    contrast_std: number;
    perspective_skew_deg: number;
    usability_verdict: string;
    composite_rank_score: number;
    rejection_reasons: string[];
  };
  crops_b64: Record<string, string | null>;
  candidate_frames: Array<{
    frame_index: number;
    pts_us: number | null;
    bbox_xyxy: number[];
    det_score: number;
    quality: any;
    crop_b64?: string | null;
  }>;
  rejected_frames: Array<{ frame_index: number; reasons: string[]; quality: any }>;
  candidates: PlateHypothesis[];
  partial_pattern: string;
  native_script_evidence?: Array<{
    raw_text: string;
    normalized_text: string;
    has_han: boolean;
    structural_hint: string;
    verification_status: string;
    route: string;
    engine_id: string;
    model_sha256?: string | null;
    artifact_tier: string;
  }>;
  unconstrained_read: {
    text: string;
    engine_id: string;
    raw_score: number;
    calibrated_confidence: number;
    per_char: CharProbabilityInfo[];
  };
  grammar_influence: {
    enabled: boolean;
    differs_from_unconstrained: boolean;
    unconstrained_text: string;
    constrained_top_text: string;
    changed_positions: number[];
    edits: Array<{ pos: number; unconstrained: string; constrained: string }>;
  };
  engine_comparison: {
    engines_disagree: boolean;
    engines: Record<string, any>;
  };
  route_comparison: Record<string, any>;
  uncertainty_summary: Record<string, any>;
  classification: Record<string, any>;
  operator_review: {
    human_confirmed: boolean;
    edited_text?: string | null;
    review_note?: string | null;
    reviewer_id?: string | null;
    timestamp_utc?: string | null;
  };
  provenance: Record<string, any>;
}
