export type WorkspaceMode = "quick" | "professional" | "forensic";

export interface VideoMetadata {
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
  has_audio: boolean;
  is_vfr_candidate: boolean;
}

export interface MediaItem {
  media_id: string;
  label: string;
  metadata: VideoMetadata;
  stream_url: string;
}

export interface RegionConfig {
  region_id: string;
  name: string;
  shape: "rect" | "polygon";
  zone_type: "inclusion" | "exclusion" | "analytics";
  points: [number, number][];
  enabled: boolean;
}

export interface CountingLineConfig {
  line_id: string;
  name: string;
  p1: [number, number];
  p2: [number, number];
}

export interface M7AnalysisConfig {
  recipe_id: string;
  name: string;
  model_id: string;
  runtime: "onnxruntime" | "openvino" | "pytorch";
  device: "cpu" | "gpu";
  cpu_threads: number;
  enable_detection: boolean;
  enable_segmentation: boolean;
  seg_model_id: string;
  conf_threshold: number;
  nms_iou_threshold: number;
  input_size: number;
  target_group: "vehicles" | "people" | "vehicles_and_people" | "all" | "custom";
  custom_classes: string[];
  enable_tiling: boolean;
  tile_size: number;
  tile_overlap: number;
  multi_scale: boolean;
  tracker_type: "none" | "bytetrack" | "botsort";
  track_high_thresh: number;
  track_low_thresh: number;
  track_max_lost: number;
  track_iou_thresh: number;
  relink_enabled: boolean;
  motion_method: "none" | "frame_diff" | "mog2" | "knn";
  motion_sensitivity: number;
  motion_min_area: number;
  flow_method: "none" | "lucas_kanade" | "farneback";
  sample_stride: number;
  top_k_best_frames: number;
  min_best_frame_height_px: number;
  dedup_iou_threshold: number;
  regions: RegionConfig[];
  counting_lines: CountingLineConfig[];
  source_artifact_tier: "evidentiary" | "lead";
}

export interface DetectionRecord {
  detection_id: string;
  frame_index: number;
  pts_us: number | null;
  class_id: number;
  class_name: string;
  bbox_xyxy: [number, number, number, number];
  raw_score: number;
  model_id: string;
  model_sha256: string;
  inference_resolution: string;
  coordinate_space: string;
  mask_polygon?: [number, number][] | null;
  mask_area_px?: number | null;
  quality?: {
    laplacian_sharpness: number;
    motion_blur_px: number;
    occlusion_iou_max: number;
    composite_rank_score: number;
  } | null;
  source_classification: string;
  enhancement_status: string;
  warnings: string[];
}

export interface MotionRegionRecord {
  region_obs_id: string;
  frame_index: number;
  bbox_xyxy: [number, number, number, number];
  area_px: number;
  centroid_xy: [number, number];
  method: string;
  classification: string;
}

export interface FlowVectorRecord {
  frame_index: number;
  p1: [number, number];
  p2: [number, number];
  dx: number;
  dy: number;
  magnitude_px: number;
}

export interface BestFrameCandidate {
  frame_index: number;
  pts_us: number | null;
  track_id: number;
  class_name: string;
  bbox_xyxy: [number, number, number, number];
  raw_score: number;
  quality: {
    laplacian_sharpness: number;
    motion_blur_px: number;
    composite_rank_score: number;
    occlusion_iou_max: number;
  };
  crop_path?: string | null;
  crop_sha256?: string | null;
  crop_b64?: string | null;
  accepted: boolean;
  selection_reason: string;
  rejected_reasons: string[];
}

export interface TrackObservation {
  frame_index: number;
  pts_us: number | null;
  bbox_xyxy: [number, number, number, number];
  predicted_bbox_xyxy?: [number, number, number, number] | null;
  is_predicted: boolean;
  observed_status: string;
  detection_id?: string | null;
  raw_score?: number | null;
  velocity_px_per_frame: [number, number];
  speed_px_per_frame: number;
}

export interface TrackRecord {
  track_id: number;
  local_scope_note: string;
  class_id: number;
  class_name: string;
  status: string;
  start_frame: number;
  end_frame: number;
  duration_frames: number;
  observed_count: number;
  predicted_count: number;
  mean_raw_score: number;
  avg_velocity_px_per_frame: [number, number];
  avg_speed_px_per_frame: number;
  motion_direction_deg: number | null;
  scene_ids: number[];
  observations: TrackObservation[];
  best_frames: BestFrameCandidate[];
  rejected_candidates: BestFrameCandidate[];
  association_warnings: string[];
}

export interface RegionEventRecord {
  event_id: string;
  frame_index: number;
  pts_us: number | null;
  track_id: number;
  class_name: string;
  event_type: string;
  target_id: string;
  target_name: string;
}

export interface JobSummary {
  job_id: string;
  status: string;
  source_path: string;
  progress: {
    frames_done: number;
    frames_total: number;
    progress_pct: number;
    current_frame_index: number;
    elapsed_sec: number;
    fps: number;
    eta_sec: number;
    rss_mb: number;
    peak_rss_mb: number;
  };
  error?: string | null;
  summary?: Record<string, any>;
  coverage?: Record<string, any>;
  stage_timings_ms?: Record<string, number>;
  artifacts?: Array<{
    role: string;
    path: string;
    format_kind?: string;
    size_bytes: number;
    sha256: string;
  }>;
}
