export type WorkspaceId = 'evidence' | 'restore' | 'analyze' | 'compare' | 'integrity';

export type RestoreToolId = 'stabilize' | 'visibility' | 'details' | 'recipes' | 'workflows';
export type AnalyzeToolId = 'm7' | 'm8' | 'm9' | 'm10';
export type IntegrityToolId = 'm1' | 'm2' | 'validation' | 'models';

export type NavSectionId =
  | 'overview'
  | 'explorer'
  | 'm0'
  | 'm1'
  | 'm2'
  | 'm3'
  | 'm4'
  | 'm5'
  | 'm6'
  | 'm7'
  | 'm8'
  | 'm9'
  | 'workflows'
  | 'compare'
  | 'history'
  | 'reports'
  | 'diagnostics'
  | 'settings';

export type M4PhaseId =
  | 'overview'
  | 'p0'
  | 'p1'
  | 'p2'
  | 'p3'
  | 'p4'
  | 'p5'
  | 'p6'
  | 'p7'
  | 'p8'
  | 'p9'
  | 'p10'
  | 'p11'
  | 'p12'
  | 'p13';

export interface EvidenceItem {
  evidence_id: string;
  filename: string;
  source_path: string;
  size_bytes: number;
  sha256: string;
  import_time_utc: string;
  container: string;
  duration_seconds: number | null;
  video_codec: string | null;
  resolution: string | null;
  width: number | null;
  height: number | null;
  fps: number | null;
  r_frame_rate: string | null;
  avg_frame_rate: string | null;
  nb_frames: number | null;
  frame_count?: number | null;
  has_b_frames: number | null;
  audio_stream_count: number;
  available_timestamps: string;
  provenance_classification: string;
  verification_status: string;
  streams: any[];
  proxy: {
    proxy_url: string | null;
    proxy_path: string | null;
    label: string;
    error?: string;
  };
  notes?: string;
}

export interface DemoSession {
  session_id: string;
  session_name: string;
  case_label: string;
  notes: string;
  created_utc: string;
  status: string;
  evidence_items: EvidenceItem[];
  active_evidence_id: string | null;
}

export interface HistoryEntry {
  run_id: string;
  timestamp_utc: string;
  module: string;
  operation: string;
  status: string;
  session_id?: string | null;
  evidence_id?: string | null;
  duration_ms: number;
  parameters: Record<string, any>;
  inputs: Record<string, any>;
  outputs: Record<string, any>;
  artifacts: any[];
  warnings: string[];
  logs: string[];
  stdout: string;
  stderr: string;
  exit_code: number;
}

export interface WorkbenchContextState {
  active_workspace: WorkspaceId;
  active_restore_tab: RestoreToolId;
  active_analyze_tab: AnalyzeToolId;
  active_integrity_tab: IntegrityToolId;
  current_frame: number;
  roi: [number, number, number, number] | null;
  selected_input_artifact_by_evidence: Record<string, string | null>;
  selected_result_by_key: Record<string, string | null>;
  left_panel_open: boolean;
  right_panel_open: boolean;
  bottom_panel_open: boolean;
  timeline_open: boolean;
  inspector_level2_open: boolean;
  inspector_level3_open: boolean;
}

export interface WorkbenchPreferences {
  left_panel_width: number;
  right_panel_width: number;
  bottom_panel_height: number;
  timeline_height: number;
  default_playback_fps: number;
}

export interface WorkbenchState {
  schema: string;
  sessions: Record<string, DemoSession>;
  active_session_id: string | null;
  history: HistoryEntry[];
  annotations: Array<{
    annotation_id: string;
    session_id: string;
    evidence_id: string;
    frame_index: number;
    note: string;
    author: string;
    created_utc: string;
    storage_note: string;
  }>;
  preferences: WorkbenchPreferences;
  context?: WorkbenchContextState;
}

export interface BackendJobRecord {
  job_id: string;
  session_id: string;
  evidence_id: string;
  source_sha256: string;
  input_artifact_id: string | null;
  input_sha256: string;
  input_path: string;
  input_label: string;
  config_fingerprint: string;
  module: string;
  operation: string;
  display_name: string;
  scope: string;
  scope_summary: string;
  frame_range: Record<string, any>;
  roi: any;
  selected_track: string | null;
  model_id: string | null;
  model_weight_hash: string | null;
  runtime: string | null;
  version_tag: string;
  seed: number | null;
  determinism_mode: string;
  normalized_params: Record<string, any>;
  status: 'QUEUED' | 'PREPARING' | 'PROCESSING' | 'FINALIZING' | 'SUCCEEDED' | 'PARTIAL_FAILURE' | 'FAILED' | 'CANCELLED' | 'INTERRUPTED';
  stage: string;
  progress_pct: number;
  frames_processed: number;
  frames_accepted: number;
  frames_rejected: number;
  frames_failed: number;
  frames_total: number;
  elapsed_sec: number;
  fps: number | null;
  eta_sec: number | null;
  rss_mb: number | null;
  stage_steps?: Array<{ id: string; label: string; status: string; detail?: string }>;
  concurrency_class: 'light' | 'heavy';
  queue_reason: string;
  worker_mode: string;
  result_id: string | null;
  error_message: string | null;
  cancel_requested: boolean;
  created_utc: string;
  started_utc: string | null;
  completed_utc: string | null;
  updated_utc: string;
  result?: ResultRecord | null;
}

export interface ResultRecord {
  result_id: string;
  version: number;
  version_label: string;
  session_id: string;
  evidence_id: string;
  source_sha256: string;
  input_artifact_id: string | null;
  input_sha256: string;
  input_path: string;
  input_label: string;
  module: string;
  operation: string;
  display_name: string;
  scope: string;
  scope_summary: string;
  frame_range: Record<string, any>;
  roi: any;
  selected_track: string | null;
  model_id: string | null;
  model_weight_hash: string | null;
  runtime: string | null;
  version_tag: string;
  seed: number | null;
  determinism_mode: string;
  normalized_params: Record<string, any>;
  config_fingerprint: string;
  job_id: string | null;
  status: 'COMPLETED' | 'PARTIAL_FAILURE' | 'RESULT_UNAVAILABLE' | 'INVALIDATED';
  availability_note: string;
  primary_video_path: string | null;
  primary_video_url: string | null;
  primary_image_path: string | null;
  primary_image_url: string | null;
  output_artifacts: Array<{
    role: string;
    path: string;
    url: string | null;
    sha256: string;
    size_bytes: number;
    usable_as_input: boolean;
    kind: string;
  }>;
  payload: Record<string, any>;
  provenance: Record<string, any>;
  warnings: string[];
  created_utc: string;
  completed_utc: string;
  duration_ms: number;
}

export interface ConfigEvalResponse {
  match_status: 'ALREADY_PROCESSED' | 'SETTINGS_CHANGED' | 'NOT_PROCESSED' | 'RUNNING' | 'RESULT_UNAVAILABLE';
  message: string;
  changed_fields: string[];
  config_fingerprint: string;
  spec: Record<string, any>;
  matching_result: ResultRecord | null;
  unavailable_result: ResultRecord | null;
  active_job: BackendJobRecord | null;
  versions: ResultRecord[];
  latest_result: ResultRecord | null;
}

export interface DerivedInputOption {
  result_id: string;
  version_label: string;
  module: string;
  operation: string;
  display_name: string;
  scope_summary: string;
  input_artifact_id?: string | null;
  primary_video_url: string | null;
  primary_image_url: string | null;
  tier: string;
  completed_utc: string;
  outdated?: boolean;
  outdated_reason?: string | null;
  superseded_by_result_id?: string | null;
}

export interface NormalizedParamSchema {
  name: string;
  display_name: string;
  description: string;
  data_type: 'float' | 'int' | 'bool' | 'enum' | 'roi' | 'string';
  default_value: any;
  minimum?: number | null;
  maximum?: number | null;
  step?: number | null;
  unit?: string;
  allowed_values?: Array<{ value: any; label: string }> | null;
  expert_only?: boolean;
}

export interface NormalizedOperationSpec {
  module: 'M4' | 'M5' | 'M6' | 'M7' | 'M8' | 'M9';
  name: string;
  operation: string;
  display_name: string;
  category: string;
  description: string;
  default_tier: string;
  determinism_class: string;
  supported_runtimes: string[];
  requires_scope: string;
  params: NormalizedParamSchema[];
}

export interface LineageNode {
  node_id: string;
  case_id: string;
  evidence_id: string;
  parent_artifact_id: string | null;
  original_evidence_id: string;
  module: string;
  operation: string;
  operation_version: string;
  display_name: string;
  scope_summary?: string;
  parameters: Record<string, any>;
  model_version: string | null;
  model_hash: string | null;
  runtime: string | null;
  frame_scope: string;
  input_hash: string;
  output_hash: string | null;
  source_frame_mapping?: {
    frame_mapping_available?: boolean;
    source_frame_offset?: number;
    frames_processed?: number | null;
  };
  created_at: string;
  processing_duration_ms: number;
  status: string;
  tier: string;
  usable_as_input: boolean;
  outdated: boolean;
  outdated_reason: string | null;
  superseded_by_result_id: string | null;
  primary_video_url?: string | null;
  primary_image_url?: string | null;
}

export interface LineageGraph {
  session_id: string;
  evidence_id: string;
  active_input_artifact_id: string | null;
  active_input_label: string;
  active_chain_node_ids: string[];
  outdated_count: number;
  nodes: LineageNode[];
  edges: Array<{ from: string; to: string; outdated: boolean }>;
}

export interface EvidenceStatusSummary {
  session_id: string;
  evidence_id: string;
  total_results: number;
  derived_inputs: DerivedInputOption[];
  lineage?: LineageGraph;
  operations: Array<{
    operation: string;
    module: string;
    display_name: string;
    completed_count: number;
    unavailable_count: number;
    active_jobs: BackendJobRecord[];
    latest_result: ResultRecord | null;
    versions: ResultRecord[];
  }>;
}

export interface ContextMenuItem {
  id: string;
  label: string;
  disabled?: boolean;
  disabledReason?: string;
  separator?: boolean;
  danger?: boolean;
  onSelect: () => void;
}

export interface InspectorContext {
  title: string;
  subtitle?: string;
  selectedFrameIndex?: number;
  parameters?: Record<string, any>;
  metadata?: Record<string, any>;
  matrix?: number[][] | null;
  confidence?: Record<string, any>;
  rejectionReason?: string | null;
  provenance?: string | null;
  artifactLocations?: string[];
  warnings?: string[];
  rawJson?: any;
}

export type WorkflowStepId = 'input' | 'preprocessing' | 'detection' | 'review';
export type PreprocessMode = 'automatic' | 'manual';
export type DetectionTargetMode = 'plates' | 'person' | 'faces_and_plates';

export interface PreprocessStepDraft {
  id: string;
  module: 'M4' | 'M5' | 'M6';
  operation: string;
  label: string;
  description: string;
  enabled: boolean;
  params: Record<string, any>;
  tier: 'evidentiary' | 'lead';
}

export interface AutoPreprocessSettings {
  allow_lead: boolean;
  apply_detail_cleanup: boolean;
  enable_stabilization: boolean;
}

export interface ViewerBoxOverlay {
  bbox_xyxy: [number, number, number, number];
  frame_index?: number | null;
  label?: string;
  tone?: 'accent' | 'green' | 'amber' | 'slate';
}

export type OperatingMode = 'automatic' | 'manual';
export type ProcessingProfile = 'fast' | 'balanced' | 'thorough' | 'ai_assisted';
