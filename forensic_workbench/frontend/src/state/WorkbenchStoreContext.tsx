import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { workbenchApi } from '../api';
import {
  AnalyzeToolId,
  AutoPreprocessSettings,
  BackendJobRecord,
  ConfigEvalResponse,
  DemoSession,
  EvidenceItem,
  EvidenceStatusSummary,
  InspectorContext,
  IntegrityToolId,
  LineageGraph,
  NormalizedOperationSpec,
  OperatingMode,
  PreprocessMode,
  PreprocessStepDraft,
  RestoreToolId,
  ResultRecord,
  ViewerBoxOverlay,
  WorkbenchContextState,
  WorkbenchPreferences,
  WorkbenchState,
  WorkflowStepId,
  WorkspaceId,
} from '../types';
import { useWorkbenchFeedback } from './FeedbackContext';
import { createInitialManualSteps, DEFAULT_AUTO_PREPROCESS_SETTINGS } from './workflowDefaults';

export interface OperationDraftConfig {
  params: Record<string, any>;
  scope_mode?: 'single_frame' | 'frame_range' | 'full_video';
}

export const DEFAULT_OPERATION_CONFIGS: Record<string, OperationDraftConfig> = {
  m1_format_check: { params: { run_disposable_intake: false, max_timeline_frames: 120 } },
  m2_custody_verify: { params: { bundle_path: null, raw_video_path: null, tsa_ca_file: null } },
  m3_single: { params: { operation: 'clahe_gamma', params: { clip_limit: 2.5, gamma: 1.2, tile_size: 8 }, tier: 'evidentiary', start_frame: 0, max_frames: null, seed: 42 }, scope_mode: 'full_video' },
  m3_pipeline: {
    params: {
      tier: 'evidentiary',
      nodes: [
        { node_id: 'n1', operation: 'clahe_gamma', params: { clip_limit: 2.5, gamma: 1.2, tile_size: 8 }, inputs: ['SOURCE_EVIDENCE'] },
        { node_id: 'n2', operation: 'temporal_median_denoise', params: { window_radius: 1 }, inputs: ['n1'] },
      ],
      start_frame: 0,
      max_frames: null,
      seed: 42,
    },
    scope_mode: 'full_video',
  },
  m4_p1_transform: { params: { frame_index: 0, use_synthetic: true, synthetic_seed: 20261120, tx: 14, ty: -8, angle_deg: 3.5, scale_x: 1.0, scale_y: 1.0, resize_factor: 1.0 } },
  m4_p2_register: { params: { ref_frame_index: 0, target_frame_index: 1, use_synthetic: true, synthetic_seed: 1001, synthetic_kind: 'affine', synthetic_noise: 2.0, partial_overlap: false, detector: 'sift', estimator: 'RANSAC', ratio_threshold: 0.8, mutual_nearest: false, reproj_threshold_px: 3.0 } },
  m4_p4_evaluate: { params: { ref_frame_index: 0, target_frame_index: 1, use_synthetic: true, synthetic_seed: 1001, synthetic_kind: 'affine', detector: 'sift', force_wrong_estimate: false } },
  m4_p5_temporal: { params: { start_frame: 0, max_frames: 24, osd_roi: [0, 0, 140, 28], duplicate_tolerance: 0, cut_mean_difference: 30.0, gap_factor: 1.5, moving_threshold: 50 }, scope_mode: 'frame_range' },
  m4_p6_stabilize: { params: { start_frame: 0, max_frames: 24, reference_index: 0, detector: 'sift' }, scope_mode: 'frame_range' },
  m4_p7_interlace: { params: { frame_index: 0, declared_order: 'tff' }, scope_mode: 'single_frame' },
  m4_full_video: {
    params: {
      playback_codec: 'h264',
      clahe_gamma: false,
      infer_foreground: false,
      allow_high_bit_depth_downconversion: false,
      osd_roi: null,
      subject_roi: null,
      lens_calibration: null,
      rolling_shutter_calibration: null,
      interlace_mode: 'auto',
      interpolated_view_filter: null,
    },
    scope_mode: 'full_video',
  },
  m5_analyze: { params: { allow_ai: true } },
  m5_preview: {
    params: {
      frame_index: 0,
      steps: [
        { operation: 'gamma', params: { gamma: 1.4 } },
        { operation: 'clahe', params: { clip_limit: 2.0, tile_size: 8 } },
      ],
      allow_lead: false,
      watermark_lead: true,
    },
    scope_mode: 'single_frame',
  },
  m5_video: {
    params: {
      start_frame: 0,
      end_frame: null,
      steps: [
        { operation: 'gamma', params: { gamma: 1.4 } },
        { operation: 'clahe', params: { clip_limit: 2.0, tile_size: 8 } },
      ],
      allow_lead: false,
      watermark_lead: true,
    },
    scope_mode: 'full_video',
  },
  m6_preview: {
    params: {
      frame_index: 0,
      steps: [{ operation: 'edge_aware_sharpen', params: { amount: 0.45 } }],
      enable_multiframe: false,
      allow_lead: false,
      watermark_lead: true,
    },
    scope_mode: 'single_frame',
  },
  m6_video: {
    params: {
      start_frame: 0,
      end_frame: null,
      steps: [{ operation: 'edge_aware_sharpen', params: { strength: 0.9, radius: 1.4 } }],
      allow_lead: false,
      watermark_lead: true,
    },
    scope_mode: 'full_video',
  },
  auto_preprocess: {
    params: {
      start_frame: 0,
      end_frame: null,
      allow_lead: false,
      watermark_lead: true,
      apply_detail_cleanup: false,
      enable_stabilization: false,
      export_formats: ['h264_mp4'],
    },
    scope_mode: 'full_video',
  },
  manual_preprocess: {
    params: {
      start_frame: 0,
      end_frame: null,
      steps: [],
      allow_lead: false,
      watermark_lead: true,
      export_formats: ['h264_mp4'],
    },
    scope_mode: 'full_video',
  },
  m7_analyze: {
    params: {
      model_id: 'yolox_nano',
      tracker_type: 'bytetrack',
      motion_method: 'frame_diff',
      flow_method: 'lucas_kanade',
      conf_threshold: 0.25,
      start_frame: 0,
      end_frame: null,
      sample_stride: 1,
    },
    scope_mode: 'full_video',
  },
  m8_alpr: {
    params: {
      start_frame: 0,
      end_frame: null,
      sample_stride: 1,
      restoration_mode: 'compare_all',
      ocr_engine: 'ppocr_v4_rec',
      manual_bbox_xyxy: null,
    },
    scope_mode: 'full_video',
  },
  m9_restore: {
    params: {
      frame_index: 0,
      start_frame: 0,
      end_frame: null,
      restoration_mode: 'conservative',
      detector_id: 'yunet_2023mar',
      enable_gfpgan: false,
      gfpgan_blend: 0.8,
      enable_codeformer: false,
      codeformer_fidelity: 0.75,
      enable_multiframe: true,
      manual_bbox_xyxy: null,
    },
    scope_mode: 'full_video',
  },
  workflow_run: {
    params: {
      workflow: 'workflow_a_restoration',
      start_frame: 0,
      end_frame: null,
      sample_stride: 1,
      enable_m4: true,
      enable_m5: true,
      enable_m6: true,
      enable_m7: false,
      enable_m8: false,
      enable_m9: false,
      m4_detector: 'sift',
      m5_allow_lead: false,
      m6_allow_lead: false,
      m6_enable_multiframe: true,
      m7_model_id: 'yolox_nano',
      m7_conf_threshold: 0.25,
      m8_restoration_mode: 'conservative',
      m8_manual_roi_xyxy: null,
      m9_restoration_mode: 'conservative',
      m9_enable_gfpgan: false,
      m9_enable_codeformer: false,
      m9_enable_multiframe: true,
      m9_manual_roi_xyxy: null,
      export_formats: ['h264_mp4'],
      watermark_lead_outputs: true,
      unload_after_stage: false,
    },
    scope_mode: 'full_video',
  },
};

const DEFAULT_CONTEXT: WorkbenchContextState = {
  active_workspace: 'evidence',
  active_restore_tab: 'visibility',
  active_analyze_tab: 'm7',
  active_integrity_tab: 'm1',
  current_frame: 0,
  roi: null,
  selected_input_artifact_by_evidence: {},
  selected_result_by_key: {},
  left_panel_open: true,
  right_panel_open: true,
  bottom_panel_open: false,
  timeline_open: true,
  inspector_level2_open: false,
  inspector_level3_open: false,
};

const DEFAULT_PREFERENCES: WorkbenchPreferences = {
  left_panel_width: 268,
  right_panel_width: 368,
  bottom_panel_height: 230,
  timeline_height: 118,
  default_playback_fps: 25.0,
};

export interface ViewerTarget {
  mode: 'original' | 'processed' | 'side_by_side' | 'sync_playback' | 'slider' | 'overlay' | 'pixel_diff' | 'mask' | 'frame_step';
  result: ResultRecord | null;
  secondaryResult?: ResultRecord | null;
}

interface WorkbenchStoreValue {
  overview: any;
  state: WorkbenchState | null;
  activeSession: DemoSession | null;
  activeEvidence: EvidenceItem | null;
  context: WorkbenchContextState;
  preferences: WorkbenchPreferences;
  jobs: BackendJobRecord[];
  jobSummary: Record<string, any>;
  results: ResultRecord[];
  statusSummary: EvidenceStatusSummary | null;
  selectedOperation: string;
  activeOperationConfig: OperationDraftConfig;
  configEval: ConfigEvalResponse | null;
  viewerTarget: ViewerTarget;
  inspector: InspectorContext | null;
  canUndoOpConfig: boolean;

  // Stage 6 Guided Workflow & Phase 7 Operating Mode state
  operatingMode: OperatingMode;
  capabilities: Record<string, NormalizedOperationSpec[]> | null;
  lineage: LineageGraph | null;
  workflowStep: WorkflowStepId;
  guidedModeActive: boolean;
  activeNav: 'analysis' | 'cases' | 'history' | 'multicam' | 'reports' | 'settings';
  analysisSubView: 'setup' | 'manual' | 'review';
  objectives: string[];
  preprocessMode: PreprocessMode;
  autoPreprocessSettings: AutoPreprocessSettings;
  manualSteps: PreprocessStepDraft[];
  manualDirtySinceRun: boolean;
  highlightedBox: ViewerBoxOverlay | null;
  selectedPreprocessResultId: string | null;
  selectedDetectionResultId: string | null;
  reusedResultIds: Record<string, boolean>;

  setOperatingMode: (mode: OperatingMode) => void;
  setWorkflowStep: (step: WorkflowStepId) => void;
  setGuidedModeActive: (active: boolean) => void;
  setActiveNav: (nav: 'analysis' | 'cases' | 'history' | 'multicam' | 'reports' | 'settings') => void;
  setAnalysisSubView: (view: 'setup' | 'manual' | 'review') => void;
  toggleObjective: (objId: string) => void;
  setObjectives: (objs: string[]) => void;
  setPreprocessMode: (mode: PreprocessMode) => void;
  setAutoPreprocessSettings: (patch: Partial<AutoPreprocessSettings>) => void;
  setManualSteps: (steps: PreprocessStepDraft[], markDirty?: boolean) => void;
  setHighlightedBox: (box: ViewerBoxOverlay | null) => void;
  setSelectedPreprocessResultId: (resultId: string | null) => void;
  setSelectedDetectionResultId: (resultId: string | null) => void;
  submitGoalWorkflow: (
    goal: string,
    opts?: {
      objectives?: string[];
      mode?: 'automatic' | 'manual';
      manual_steps?: Array<Record<string, any>> | null;
      start_frame?: number;
      end_frame?: number | null;
      sample_stride?: number;
      roi_xyxy?: number[] | null;
      settings?: Record<string, any>;
      scope_mode?: string | null;
      input_artifact_id?: string | null;
      force_reprocess?: boolean;
    },
  ) => Promise<any>;

  setInspector: (ctx: InspectorContext | null) => void;
  setViewerTarget: (patch: Partial<ViewerTarget>) => void;
  setSelectedOperation: (op: string) => void;
  updateOperationConfig: (op: string, next: Partial<OperationDraftConfig>, pushUndo?: boolean) => void;
  undoOperationConfig: () => void;
  resetOperationConfig: (op?: string) => void;

  setWorkspace: (ws: WorkspaceId) => void;
  setRestoreTab: (tab: RestoreToolId) => void;
  setAnalyzeTab: (tab: AnalyzeToolId) => void;
  setIntegrityTab: (tab: IntegrityToolId) => void;
  updateContextPatch: (patch: Partial<WorkbenchContextState>) => void;
  updatePreferencesPatch: (patch: Partial<WorkbenchPreferences>) => void;
  setCurrentFrame: (frameIdx: number) => void;
  setRoi: (roi: [number, number, number, number] | null) => void;
  setDerivedInputForActiveEvidence: (artifactResultId: string | null) => void;

  selectEvidenceItem: (sessionId: string, evidenceId: string) => Promise<void>;
  refreshAll: () => Promise<void>;
  refreshJobsAndResults: () => Promise<void>;
  evaluateOperationConfig: (op?: string) => Promise<ConfigEvalResponse | null>;
  submitOperation: (
    op: string,
    overrideParams?: Record<string, any>,
    opts?: { scope_mode?: string; force_reprocess?: boolean; input_artifact_id?: string | null },
  ) => Promise<any>;
  cancelBackendJob: (jobId: string) => Promise<void>;
  retryBackendJob: (jobId: string) => Promise<void>;
  selectResultForDisplay: (res: ResultRecord, opts?: { openCompare?: boolean }) => void;
}

const StoreContext = createContext<WorkbenchStoreValue | null>(null);

export function operationForContext(ctx: WorkbenchContextState): string {
  if (ctx.active_workspace === 'restore') {
    if (ctx.active_restore_tab === 'stabilize') return 'm4_full_video';
    if (ctx.active_restore_tab === 'visibility') return 'm5_video';
    if (ctx.active_restore_tab === 'details') return 'm6_video';
    if (ctx.active_restore_tab === 'recipes') return 'm3_single';
    if (ctx.active_restore_tab === 'workflows') return 'workflow_run';
  }
  if (ctx.active_workspace === 'analyze') {
    if (ctx.active_analyze_tab === 'm7') return 'm7_analyze';
    if (ctx.active_analyze_tab === 'm8') return 'm8_alpr';
    if (ctx.active_analyze_tab === 'm9') return 'm9_restore';
  }
  if (ctx.active_workspace === 'integrity') {
    if (ctx.active_integrity_tab === 'm1') return 'm1_format_check';
    if (ctx.active_integrity_tab === 'm2') return 'm2_custody_verify';
  }
  return 'm5_video';
}

function loadSavedConfigsForEvidence(evidenceId: string): Record<string, OperationDraftConfig> {
  try {
    const raw = window.localStorage.getItem(`ps09.opconfigs.${evidenceId}`);
    if (raw) {
      const parsed = JSON.parse(raw);
      return { ...DEFAULT_OPERATION_CONFIGS, ...parsed };
    }
  } catch {
    // ignore storage errors
  }
  return JSON.parse(JSON.stringify(DEFAULT_OPERATION_CONFIGS));
}

export const WorkbenchStoreProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { notify } = useWorkbenchFeedback();
  const [overview, setOverview] = useState<any>(null);
  const [state, setState] = useState<WorkbenchState | null>(null);
  const [context, setContext] = useState<WorkbenchContextState>(DEFAULT_CONTEXT);
  const [preferences, setPreferences] = useState<WorkbenchPreferences>(DEFAULT_PREFERENCES);
  const [jobs, setJobs] = useState<BackendJobRecord[]>([]);
  const [jobSummary, setJobSummary] = useState<Record<string, any>>({});
  const [results, setResults] = useState<ResultRecord[]>([]);
  const [statusSummary, setStatusSummary] = useState<EvidenceStatusSummary | null>(null);
  const [selectedOperation, setSelectedOperation] = useState<string>('m5_video');
  const [configsByEvidence, setConfigsByEvidence] = useState<Record<string, Record<string, OperationDraftConfig>>>({});
  const [undoStacks, setUndoStacks] = useState<Record<string, OperationDraftConfig[]>>({});
  const [configEval, setConfigEval] = useState<ConfigEvalResponse | null>(null);
  const [viewerTarget, setViewerTargetState] = useState<ViewerTarget>({ mode: 'original', result: null, secondaryResult: null });
  const [inspector, setInspector] = useState<InspectorContext | null>(null);
  const [operatingMode, setOperatingMode] = useState<OperatingMode>('automatic');
  const [capabilities, setCapabilities] = useState<Record<string, NormalizedOperationSpec[]> | null>(null);
  const [workflowStep, setWorkflowStep] = useState<WorkflowStepId>('input');
  const [guidedModeActive, setGuidedModeActive] = useState<boolean>(true);
  const [activeNav, setActiveNav] = useState<'analysis' | 'cases' | 'history' | 'multicam' | 'reports' | 'settings'>('analysis');
  const [analysisSubView, setAnalysisSubView] = useState<'setup' | 'manual' | 'review'>('setup');
  const [objectivesByEvidence, setObjectivesByEvidence] = useState<Record<string, string[]>>({});
  const [preprocessModeByEvidence, setPreprocessModeByEvidence] = useState<Record<string, PreprocessMode>>({});
  const [autoPrepByEvidence, setAutoPrepByEvidence] = useState<Record<string, AutoPreprocessSettings>>({});
  const [manualStepsByEvidence, setManualStepsByEvidence] = useState<Record<string, PreprocessStepDraft[]>>({});
  const [manualDirtyByEvidence, setManualDirtyByEvidence] = useState<Record<string, boolean>>({});
  const [selectedPreprocessByEvidence, setSelectedPreprocessByEvidence] = useState<Record<string, string | null>>({});
  const [selectedDetectionByEvidence, setSelectedDetectionByEvidence] = useState<Record<string, string | null>>({});
  const [highlightedBox, setHighlightedBox] = useState<ViewerBoxOverlay | null>(null);
  const [reusedResultIds, setReusedResultIds] = useState<Record<string, boolean>>({});

  const prevJobStatusesRef = useRef<Record<string, string>>({});
  const evalTimerRef = useRef<number | null>(null);
  const ctxPushTimerRef = useRef<number | null>(null);

  const activeSession: DemoSession | null = useMemo(
    () => (state?.active_session_id && state.sessions ? state.sessions[state.active_session_id] || null : null),
    [state],
  );
  const activeEvidence: EvidenceItem | null = useMemo(
    () => activeSession?.evidence_items?.find((e) => e.evidence_id === activeSession.active_evidence_id) || null,
    [activeSession],
  );

  // Persist URL overrides on very first load if explicitly provided (?ws=restore&tool=visibility)
  const initializedRef = useRef(false);

  const refreshEvidenceScopedData = useCallback(async (sid: string, eid: string, opOverride?: string) => {
    try {
      const [resList, summary] = await Promise.all([
        workbenchApi.listResults({ session_id: sid, evidence_id: eid, verify_disk: true }),
        workbenchApi.evidenceStatusSummary(sid, eid),
      ]);
      const loadedResults: ResultRecord[] = resList.results || [];
      setResults(loadedResults);
      setStatusSummary(summary);
      return loadedResults;
    } catch {
      return [];
    }
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      const [ov, st, jobsResp, capsResp] = await Promise.all([
        workbenchApi.overview(),
        workbenchApi.state(),
        workbenchApi.listJobs({ limit: 120 }),
        capabilities ? Promise.resolve(null) : workbenchApi.m5m9Capabilities().catch(() => null),
      ]);
      if (capsResp?.normalized_catalog) {
        setCapabilities(capsResp.normalized_catalog);
      }
      setOverview(ov);
      setState(st);
      setJobs(jobsResp.jobs || []);
      setJobSummary(jobsResp.summary || {});

      if (!initializedRef.current) {
        initializedRef.current = true;
        const savedCtx: WorkbenchContextState = { ...DEFAULT_CONTEXT, ...(st.context || {}) };
        const searchParams = new URLSearchParams(window.location.search);
        const qMode = searchParams.get('mode');
        if (qMode === 'manual') {
          setOperatingMode('manual');
          setGuidedModeActive(true);
        }
        const qNav = searchParams.get('nav');
        if (qNav === 'multicam') {
          setActiveNav('multicam');
          setGuidedModeActive(true);
        } else if (qNav === 'cases' || qNav === 'history' || qNav === 'reports' || qNav === 'settings') {
          setActiveNav(qNav);
          setGuidedModeActive(true);
        }
        if (qNav === 'm4') { savedCtx.active_workspace = 'restore'; savedCtx.active_restore_tab = 'stabilize'; }
        else if (qNav === 'm5') { savedCtx.active_workspace = 'restore'; savedCtx.active_restore_tab = 'visibility'; }
        else if (qNav === 'm6') { savedCtx.active_workspace = 'restore'; savedCtx.active_restore_tab = 'details'; }
        else if (qNav === 'm3') { savedCtx.active_workspace = 'restore'; savedCtx.active_restore_tab = 'recipes'; }
        else if (qNav === 'workflows') { savedCtx.active_workspace = 'restore'; savedCtx.active_restore_tab = 'workflows'; }
        else if (qNav === 'm7') { savedCtx.active_workspace = 'analyze'; savedCtx.active_analyze_tab = 'm7'; }
        else if (qNav === 'm8') { savedCtx.active_workspace = 'analyze'; savedCtx.active_analyze_tab = 'm8'; }
        else if (qNav === 'm9') { savedCtx.active_workspace = 'analyze'; savedCtx.active_analyze_tab = 'm9'; }
        else if (qNav === 'compare') { savedCtx.active_workspace = 'compare'; }
        else if (qNav === 'm1') { savedCtx.active_workspace = 'integrity'; savedCtx.active_integrity_tab = 'm1'; }
        else if (qNav === 'm2') { savedCtx.active_workspace = 'integrity'; savedCtx.active_integrity_tab = 'm2'; }
        else if (qNav === 'diagnostics' || qNav === 'reports' || qNav === 'settings') {
          savedCtx.active_workspace = 'integrity';
          savedCtx.active_integrity_tab = qNav === 'diagnostics' || qNav === 'settings' ? 'models' : 'validation';
        }
        setContext(savedCtx);
        setPreferences({ ...DEFAULT_PREFERENCES, ...(st.preferences || {}) });
        setSelectedOperation(operationForContext(savedCtx));
        // Track initial job statuses so reload doesn't duplicate completion toasts for old historical jobs
        const initStatuses: Record<string, string> = {};
        for (const j of (jobsResp.jobs || []) as BackendJobRecord[]) {
          initStatuses[j.job_id] = j.status;
        }
        prevJobStatusesRef.current = initStatuses;
      }

      const sid = st.active_session_id;
      const eid = sid && st.sessions?.[sid]?.active_evidence_id;
      if (sid && eid) {
        const loaded = await refreshEvidenceScopedData(sid, eid);
        const keyMap = (st.context?.selected_result_by_key || {}) as Record<string, string | null>;
        const ctxOp = operationForContext({ ...DEFAULT_CONTEXT, ...(st.context || {}) });
        const lastResId = keyMap[`${eid}:${ctxOp}`];
        const matched = loaded.find((r) => r.result_id === lastResId) || loaded.find((r) => r.operation === ctxOp && r.status === 'COMPLETED') || null;
        if (matched && !viewerTarget.result) {
          setViewerTargetState((prev) => ({
            mode: prev.mode === 'original' && (matched.primary_video_url || matched.primary_image_url) ? 'side_by_side' : prev.mode,
            result: matched,
            secondaryResult: prev.secondaryResult,
          }));
        }
      } else {
        setResults([]);
        setStatusSummary(null);
      }
    } catch {
      // handled cleanly by health/UI states
    }
  }, [refreshEvidenceScopedData]);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  // Initialize per-evidence saved configs when switching evidence
  useEffect(() => {
    if (!activeEvidence) return;
    setConfigsByEvidence((prev) => {
      if (prev[activeEvidence.evidence_id]) return prev;
      return { ...prev, [activeEvidence.evidence_id]: loadSavedConfigsForEvidence(activeEvidence.evidence_id) };
    });
  }, [activeEvidence]);

  const activeEvidenceConfigs = useMemo(() => {
    if (!activeEvidence) return DEFAULT_OPERATION_CONFIGS;
    return configsByEvidence[activeEvidence.evidence_id] || loadSavedConfigsForEvidence(activeEvidence.evidence_id);
  }, [activeEvidence, configsByEvidence]);

  const activeOperationConfig = useMemo(
    () => activeEvidenceConfigs[selectedOperation] || DEFAULT_OPERATION_CONFIGS[selectedOperation] || { params: {} },
    [activeEvidenceConfigs, selectedOperation],
  );

  const selectedInputArtifactId = useMemo(() => {
    if (!activeEvidence) return null;
    return context.selected_input_artifact_by_evidence[activeEvidence.evidence_id] || null;
  }, [activeEvidence, context.selected_input_artifact_by_evidence]);

  const selectResultForDisplay = useCallback(
    (res: ResultRecord, opts?: { openCompare?: boolean }) => {
      const hasVisual = Boolean(res.primary_video_url || res.primary_image_url);
      setViewerTargetState({
        mode: opts?.openCompare ? 'slider' : hasVisual ? 'side_by_side' : 'original',
        result: res,
        secondaryResult: null,
      });
      if (activeEvidence) {
        const key = `${activeEvidence.evidence_id}:${res.operation}`;
        setContext((prev) => {
          const updated = {
            ...prev,
            selected_result_by_key: { ...prev.selected_result_by_key, [key]: res.result_id },
            ...(opts?.openCompare ? { active_workspace: 'compare' as WorkspaceId } : {}),
          };
          workbenchApi.updateContext(updated).catch(() => {});
          return updated;
        });
      }
      setInspector({
        title: `${res.display_name} (${res.version_label})`,
        subtitle: `${res.scope_summary} · ${res.provenance?.effective_tier || 'evidentiary'}`,
        parameters: res.normalized_params,
        metadata: {
          result_id: res.result_id,
          version: res.version_label,
          config_fingerprint: res.config_fingerprint,
          input: res.input_label,
          input_sha256: res.input_sha256,
          status: res.status,
          duration_ms: res.duration_ms,
        },
        warnings: res.warnings,
        artifactLocations: res.output_artifacts.map((a) => `${a.role}: ${a.path}`),
        rawJson: res,
      });
    },
    [activeEvidence],
  );

  // Persistent background polling for active/queued jobs (independent of route/workspace or reload!)
  const refreshJobsAndResults = useCallback(async () => {
    try {
      const jobsResp = await workbenchApi.listJobs({ limit: 120 });
      const nextJobs: BackendJobRecord[] = jobsResp.jobs || [];
      setJobs(nextJobs);
      setJobSummary(jobsResp.summary || {});

      const prevMap = prevJobStatusesRef.current;
      let anyFinished = false;
      let finishedToSelect: BackendJobRecord | null = null;

      for (const j of nextJobs) {
        const prevSt = prevMap[j.job_id];
        if (prevSt && ['QUEUED', 'PREPARING', 'PROCESSING', 'FINALIZING'].includes(prevSt)) {
          if (j.status === 'SUCCEEDED' || j.status === 'PARTIAL_FAILURE') {
            anyFinished = true;
            finishedToSelect = j;
            notify(
              j.status === 'PARTIAL_FAILURE'
                ? `${j.display_name} finished with partial branch failure.`
                : `${j.display_name} (${j.scope_summary}) finished.`,
              j.status === 'PARTIAL_FAILURE' ? 'warning' : 'success',
            );
          } else if (j.status === 'FAILED') {
            anyFinished = true;
            notify(`${j.display_name} failed: ${j.error_message || 'Check Processing Centre'}`, 'error');
          } else if (j.status === 'CANCELLED') {
            anyFinished = true;
            notify(`${j.display_name} cancelled.`, 'warning');
          }
        }
        prevMap[j.job_id] = j.status;
      }

      if (anyFinished) {
        if (activeSession && activeEvidence) {
          const updatedResults = await refreshEvidenceScopedData(activeSession.session_id, activeEvidence.evidence_id);
          if (finishedToSelect && finishedToSelect.result_id && finishedToSelect.evidence_id === activeEvidence.evidence_id) {
            const matched = updatedResults.find((r) => r.result_id === finishedToSelect!.result_id);
            if (matched) {
              selectResultForDisplay(matched);
              if (['auto_preprocess', 'manual_preprocess', 'm4_full_video', 'm5_video', 'm6_video'].includes(matched.operation)) {
                setSelectedPreprocessByEvidence((prev) => ({ ...prev, [activeEvidence.evidence_id]: matched.result_id }));
                if (matched.payload?.eligible_for_detection !== false) {
                  setDerivedInputForActiveEvidence(matched.result_id);
                }
                if (matched.operation === 'manual_preprocess') {
                  setManualDirtyByEvidence((prev) => ({ ...prev, [activeEvidence.evidence_id]: false }));
                }
              } else if (['unified_goal', 'm8_find_plates', 'm7_analyze', 'm8_alpr', 'm9_find_faces', 'm8_m9_find_faces_and_plates'].includes(matched.operation)) {
                setSelectedDetectionByEvidence((prev) => ({ ...prev, [activeEvidence.evidence_id]: matched.result_id }));
                setWorkflowStep('review');
                setAnalysisSubView('review');
              }
            }
          }
        }
        workbenchApi.state().then((st) => setState(st)).catch(() => {});
      }
    } catch {
      // ignore transient network errors
    }
  }, [activeEvidence, activeSession, notify, refreshEvidenceScopedData, selectResultForDisplay]);

  const hasActiveJobs = useMemo(
    () => jobs.some((j) => ['QUEUED', 'PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status)),
    [jobs],
  );

  useEffect(() => {
    const intervalMs = hasActiveJobs ? 900 : 5000;
    const id = window.setInterval(() => {
      refreshJobsAndResults();
    }, intervalMs);
    return () => window.clearInterval(id);
  }, [hasActiveJobs, refreshJobsAndResults]);

  // Evaluate active operation configuration whenever params, scope, evidence, or derived input changes
  const evaluateOperationConfig = useCallback(
    async (opOverride?: string): Promise<ConfigEvalResponse | null> => {
      if (!activeSession || !activeEvidence) {
        setConfigEval(null);
        return null;
      }
      const targetOp = opOverride || selectedOperation;
      const evCfgs = configsByEvidence[activeEvidence.evidence_id] || loadSavedConfigsForEvidence(activeEvidence.evidence_id);
      const draft = evCfgs[targetOp] || DEFAULT_OPERATION_CONFIGS[targetOp] || { params: {} };
      try {
        const res: ConfigEvalResponse = await workbenchApi.checkConfig({
          session_id: activeSession.session_id,
          evidence_id: activeEvidence.evidence_id,
          operation: targetOp,
          params: draft.params || {},
          scope_mode: draft.scope_mode || null,
          input_artifact_id: context.selected_input_artifact_by_evidence[activeEvidence.evidence_id] || null,
        });
        setConfigEval(res);
        return res;
      } catch {
        return null;
      }
    },
    [activeEvidence, activeSession, configsByEvidence, context.selected_input_artifact_by_evidence, selectedOperation],
  );

  const prevResultsCountRef = useRef(0);
  const prevHasActiveRef = useRef(false);

  useEffect(() => {
    evaluateOperationConfig();
    prevResultsCountRef.current = results.length;
    prevHasActiveRef.current = hasActiveJobs;
  }, [activeEvidence?.evidence_id, selectedOperation, configsByEvidence, selectedInputArtifactId, hasActiveJobs, results.length]);

  useEffect(() => {
    if (evalTimerRef.current) window.clearTimeout(evalTimerRef.current);
    evalTimerRef.current = window.setTimeout(() => {
      evaluateOperationConfig();
    }, 150);
    return () => {
      if (evalTimerRef.current) window.clearTimeout(evalTimerRef.current);
    };
  }, [activeOperationConfig]);

  const updateContextPatch = useCallback((patch: Partial<WorkbenchContextState>) => {
    setContext((prev) => {
      const next: WorkbenchContextState = {
        ...prev,
        ...patch,
        selected_input_artifact_by_evidence: patch.selected_input_artifact_by_evidence
          ? { ...prev.selected_input_artifact_by_evidence, ...patch.selected_input_artifact_by_evidence }
          : prev.selected_input_artifact_by_evidence,
        selected_result_by_key: patch.selected_result_by_key
          ? { ...prev.selected_result_by_key, ...patch.selected_result_by_key }
          : prev.selected_result_by_key,
      };
      if (ctxPushTimerRef.current) window.clearTimeout(ctxPushTimerRef.current);
      ctxPushTimerRef.current = window.setTimeout(() => {
        workbenchApi.updateContext(next).catch(() => {});
      }, 120);
      return next;
    });
  }, []);

  const updatePreferencesPatch = useCallback((patch: Partial<WorkbenchPreferences>) => {
    setPreferences((prev) => {
      const next = { ...prev, ...patch };
      workbenchApi.savePreferences(next).catch(() => {});
      return next;
    });
  }, []);

  const setWorkspace = useCallback(
    (ws: WorkspaceId) => {
      updateContextPatch({ active_workspace: ws });
      const nextCtx = { ...context, active_workspace: ws };
      const op = operationForContext(nextCtx);
      if (ws === 'restore' || ws === 'analyze' || (ws === 'integrity' && ['m1', 'm2'].includes(context.active_integrity_tab))) {
        setSelectedOperation(op);
      }
    },
    [context, updateContextPatch],
  );

  const setRestoreTab = useCallback(
    (tab: RestoreToolId) => {
      updateContextPatch({ active_workspace: 'restore', active_restore_tab: tab });
      setSelectedOperation(operationForContext({ ...context, active_workspace: 'restore', active_restore_tab: tab }));
    },
    [context, updateContextPatch],
  );

  const setAnalyzeTab = useCallback(
    (tab: AnalyzeToolId) => {
      updateContextPatch({ active_workspace: 'analyze', active_analyze_tab: tab });
      setSelectedOperation(operationForContext({ ...context, active_workspace: 'analyze', active_analyze_tab: tab }));
    },
    [context, updateContextPatch],
  );

  const setIntegrityTab = useCallback(
    (tab: IntegrityToolId) => {
      updateContextPatch({ active_workspace: 'integrity', active_integrity_tab: tab });
      if (tab === 'm1' || tab === 'm2') {
        setSelectedOperation(operationForContext({ ...context, active_workspace: 'integrity', active_integrity_tab: tab }));
      }
    },
    [context, updateContextPatch],
  );

  const setCurrentFrame = useCallback(
    (frameIdx: number) => {
      updateContextPatch({ current_frame: Math.max(0, Math.round(frameIdx)) });
    },
    [updateContextPatch],
  );

  const setRoi = useCallback(
    (roi: [number, number, number, number] | null) => {
      updateContextPatch({ roi });
    },
    [updateContextPatch],
  );

  const setDerivedInputForActiveEvidence = useCallback(
    (artifactResultId: string | null) => {
      if (!activeEvidence) return;
      updateContextPatch({
        selected_input_artifact_by_evidence: {
          [activeEvidence.evidence_id]: artifactResultId,
        },
      });
      notify(artifactResultId ? 'Chained derived output set as active input.' : 'Switched input back to Original Footage.', 'neutral');
    },
    [activeEvidence, notify, updateContextPatch],
  );

  const updateOperationConfig = useCallback(
    (op: string, nextPatch: Partial<OperationDraftConfig>, pushUndo = true) => {
      const eid = activeEvidence?.evidence_id || '__global__';
      setConfigsByEvidence((prev) => {
        const curEvMap = prev[eid] || loadSavedConfigsForEvidence(eid);
        const curOp = curEvMap[op] || DEFAULT_OPERATION_CONFIGS[op] || { params: {} };
        if (pushUndo) {
          const stackKey = `${eid}:${op}`;
          setUndoStacks((uPrev) => ({
            ...uPrev,
            [stackKey]: [JSON.parse(JSON.stringify(curOp)), ...(uPrev[stackKey] || [])].slice(0, 15),
          }));
        }
        const mergedOp: OperationDraftConfig = {
          params: nextPatch.params ? { ...(curOp.params || {}), ...nextPatch.params } : curOp.params,
          scope_mode: nextPatch.scope_mode !== undefined ? nextPatch.scope_mode : curOp.scope_mode,
        };
        const updatedEvMap = { ...curEvMap, [op]: mergedOp };
        if (activeEvidence) {
          try {
            window.localStorage.setItem(`ps09.opconfigs.${eid}`, JSON.stringify(updatedEvMap));
          } catch {
            // ignore
          }
        }
        return { ...prev, [eid]: updatedEvMap };
      });
    },
    [activeEvidence],
  );

  const undoOperationConfig = useCallback(() => {
    const eid = activeEvidence?.evidence_id || '__global__';
    const stackKey = `${eid}:${selectedOperation}`;
    const stack = undoStacks[stackKey] || [];
    if (stack.length === 0) return;
    const [top, ...rest] = stack;
    setUndoStacks((uPrev) => ({ ...uPrev, [stackKey]: rest }));
    setConfigsByEvidence((prev) => {
      const curEvMap = prev[eid] || loadSavedConfigsForEvidence(eid);
      const updated = { ...curEvMap, [selectedOperation]: top };
      try {
        window.localStorage.setItem(`ps09.opconfigs.${eid}`, JSON.stringify(updated));
      } catch {}
      return { ...prev, [eid]: updated };
    });
    notify('Reverted last parameter edit.', 'neutral');
  }, [activeEvidence, notify, selectedOperation, undoStacks]);

  const resetOperationConfig = useCallback(
    (op?: string) => {
      const targetOp = op || selectedOperation;
      const def = JSON.parse(JSON.stringify(DEFAULT_OPERATION_CONFIGS[targetOp] || { params: {} }));
      updateOperationConfig(targetOp, def, true);
      notify('Reset operation parameters to defaults.', 'neutral');
    },
    [notify, selectedOperation, updateOperationConfig],
  );

  const canUndoOpConfig = useMemo(() => {
    const eid = activeEvidence?.evidence_id || '__global__';
    return ((undoStacks[`${eid}:${selectedOperation}`] || []).length > 0);
  }, [activeEvidence, selectedOperation, undoStacks]);

  const selectEvidenceItem = useCallback(
    async (sessionId: string, evidenceId: string) => {
      await workbenchApi.selectEvidence(sessionId, evidenceId);
      setViewerTargetState({ mode: 'original', result: null, secondaryResult: null });
      setHighlightedBox(null);
      setConfigEval(null);
      await refreshAll();
    },
    [refreshAll],
  );

  // Sync guided step cleanly when active evidence changes
  useEffect(() => {
    setHighlightedBox(null);
    if (!activeEvidence) {
      setWorkflowStep('input');
    }
  }, [activeEvidence?.evidence_id]);

  const activeEid = activeEvidence?.evidence_id || '__none__';
  const objectives: string[] = useMemo(() => {
    if (objectivesByEvidence[activeEid]) return objectivesByEvidence[activeEid];
    return ['objects_people', 'plates'];
  }, [activeEid, objectivesByEvidence]);

  const setObjectives = useCallback((next: string[]) => {
    setObjectivesByEvidence((prev) => ({ ...prev, [activeEid]: next }));
  }, [activeEid]);

  const toggleObjective = useCallback((objId: string) => {
    setObjectivesByEvidence((prev) => {
      const cur = prev[activeEid] || ['objects_people', 'plates'];
      const exists = cur.includes(objId);
      const next = exists ? cur.filter((x) => x !== objId) : [...cur, objId];
      return { ...prev, [activeEid]: next };
    });
  }, [activeEid]);

  const preprocessMode: PreprocessMode = preprocessModeByEvidence[activeEid] || 'automatic';
  const autoPreprocessSettings: AutoPreprocessSettings = autoPrepByEvidence[activeEid] || DEFAULT_AUTO_PREPROCESS_SETTINGS;
  const manualSteps: PreprocessStepDraft[] = useMemo(() => {
    if (manualStepsByEvidence[activeEid]) return manualStepsByEvidence[activeEid];
    try {
      const saved = window.localStorage.getItem(`ps09.manualsteps.${activeEid}`);
      if (saved) return JSON.parse(saved);
    } catch {
      // ignore storage errors
    }
    return createInitialManualSteps();
  }, [activeEid, manualStepsByEvidence]);
  const manualDirtySinceRun = Boolean(manualDirtyByEvidence[activeEid]);
  const selectedPreprocessResultId = selectedPreprocessByEvidence[activeEid] ?? null;
  const selectedDetectionResultId = selectedDetectionByEvidence[activeEid] ?? null;

  const setPreprocessMode = useCallback((mode: PreprocessMode) => {
    setPreprocessModeByEvidence((prev) => ({ ...prev, [activeEid]: mode }));
  }, [activeEid]);

  const setAutoPreprocessSettings = useCallback((patch: Partial<AutoPreprocessSettings>) => {
    setAutoPrepByEvidence((prev) => ({
      ...prev,
      [activeEid]: { ...(prev[activeEid] || DEFAULT_AUTO_PREPROCESS_SETTINGS), ...patch },
    }));
  }, [activeEid]);

  const setManualSteps = useCallback((steps: PreprocessStepDraft[], markDirty = true) => {
    setManualStepsByEvidence((prev) => ({ ...prev, [activeEid]: steps }));
    try {
      window.localStorage.setItem(`ps09.manualsteps.${activeEid}`, JSON.stringify(steps));
    } catch {
      // ignore storage errors
    }
    if (markDirty) {
      setManualDirtyByEvidence((prev) => ({ ...prev, [activeEid]: true }));
    }
  }, [activeEid]);

  const setSelectedPreprocessResultId = useCallback((resultId: string | null) => {
    setSelectedPreprocessByEvidence((prev) => ({ ...prev, [activeEid]: resultId }));
  }, [activeEid]);

  const setSelectedDetectionResultId = useCallback((resultId: string | null) => {
    setSelectedDetectionByEvidence((prev) => ({ ...prev, [activeEid]: resultId }));
  }, [activeEid]);

  const submitOperation = useCallback(
    async (
      op: string,
      overrideParams?: Record<string, any>,
      opts?: { scope_mode?: string; force_reprocess?: boolean; input_artifact_id?: string | null },
    ) => {
      if (!activeSession || !activeEvidence) {
        notify('Import and select footage before starting a task.', 'warning');
        return null;
      }
      const evCfgs = configsByEvidence[activeEvidence.evidence_id] || loadSavedConfigsForEvidence(activeEvidence.evidence_id);
      const draft = evCfgs[op] || DEFAULT_OPERATION_CONFIGS[op] || { params: {} };
      const params = { ...(draft.params || {}), ...(overrideParams || {}) };
      const scope_mode = opts?.scope_mode || draft.scope_mode || null;
      const input_artifact_id =
        opts?.input_artifact_id !== undefined
          ? opts.input_artifact_id
          : context.selected_input_artifact_by_evidence[activeEvidence.evidence_id] || null;

      const resp = await workbenchApi.submitJob({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        operation: op,
        params,
        scope_mode,
        input_artifact_id,
        force_reprocess: Boolean(opts?.force_reprocess),
      });

      if (resp.reused && resp.result) {
        setReusedResultIds((prev) => ({ ...prev, [resp.result.result_id]: true }));
        notify(`Saved result reused: ${resp.result.version_label} (${resp.result.scope_summary}).`, 'success');
        selectResultForDisplay(resp.result);
        if (op === 'auto_preprocess' || op === 'manual_preprocess') {
          setSelectedPreprocessByEvidence((prev) => ({ ...prev, [activeEvidence.evidence_id]: resp.result.result_id }));
          if (resp.result.payload?.eligible_for_detection !== false) {
            setDerivedInputForActiveEvidence(resp.result.result_id);
          }
          if (op === 'manual_preprocess') {
            setManualDirtyByEvidence((prev) => ({ ...prev, [activeEvidence.evidence_id]: false }));
          }
        } else if (['m8_find_plates', 'm7_analyze', 'm8_alpr', 'm9_find_faces', 'm8_m9_find_faces_and_plates'].includes(op)) {
          setSelectedDetectionByEvidence((prev) => ({ ...prev, [activeEvidence.evidence_id]: resp.result.result_id }));
        }
        await evaluateOperationConfig(op);
        return resp;
      }
      if (resp.job && op === 'manual_preprocess') {
        setManualDirtyByEvidence((prev) => ({ ...prev, [activeEvidence.evidence_id]: false }));
      }
      if (resp.job) {
        prevJobStatusesRef.current[resp.job.job_id] = resp.job.status;
        if (resp.deduplicated) {
          notify(`Attached to existing running job (${resp.job.display_name}).`, 'neutral');
        } else {
          notify(`Queued background job: ${resp.job.display_name} (${resp.job.scope_summary}).`, 'neutral');
        }
        await refreshJobsAndResults();
      }
      return resp;
    },
    [
      activeEvidence,
      activeSession,
      configsByEvidence,
      context.selected_input_artifact_by_evidence,
      evaluateOperationConfig,
      notify,
      refreshJobsAndResults,
      selectResultForDisplay,
    ],
  );

  const cancelBackendJob = useCallback(
    async (jobId: string) => {
      await workbenchApi.cancelJob(jobId);
      notify('Cancellation signal sent to worker.', 'warning');
      await refreshJobsAndResults();
    },
    [notify, refreshJobsAndResults],
  );

  const submitGoalWorkflow = useCallback(
    async (
      goal: string,
      opts?: {
        objectives?: string[];
        mode?: 'automatic' | 'manual';
        manual_steps?: Array<Record<string, any>> | null;
        start_frame?: number;
        end_frame?: number | null;
        sample_stride?: number;
        roi_xyxy?: number[] | null;
        settings?: Record<string, any>;
        scope_mode?: string | null;
        input_artifact_id?: string | null;
        force_reprocess?: boolean;
      },
    ) => {
      if (!activeSession || !activeEvidence) {
        notify('Import and select footage before starting analysis.', 'warning');
        return null;
      }
      const input_artifact_id =
        opts?.input_artifact_id !== undefined
          ? opts.input_artifact_id
          : context.selected_input_artifact_by_evidence[activeEvidence.evidence_id] || null;
      const resp = await workbenchApi.submitGoal({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        goal,
        objectives: opts?.objectives,
        mode: opts?.mode,
        manual_steps: opts?.manual_steps,
        start_frame: opts?.start_frame ?? 0,
        end_frame: opts?.end_frame ?? null,
        sample_stride: opts?.sample_stride ?? 1,
        roi_xyxy: opts?.roi_xyxy ?? null,
        settings: opts?.settings ?? {},
        scope_mode: opts?.scope_mode ?? null,
        input_artifact_id,
        force_reprocess: Boolean(opts?.force_reprocess),
      });
      if (resp.reused && resp.result) {
        setReusedResultIds((prev) => ({ ...prev, [resp.result.result_id]: true }));
        setSelectedDetectionByEvidence((prev) => ({ ...prev, [activeEvidence.evidence_id]: resp.result.result_id }));
        selectResultForDisplay(resp.result);
        setWorkflowStep('review');
        setAnalysisSubView('review');
        notify(`Saved result reused: ${resp.result.version_label}.`, 'success');
        return resp;
      }
      if (resp.job) {
        prevJobStatusesRef.current[resp.job.job_id] = resp.job.status;
        notify(
          resp.deduplicated
            ? `Attached to active analysis job (${resp.job.display_name}).`
            : `Started analysis: ${resp.job.display_name}.`,
          'neutral',
        );
        await refreshJobsAndResults();
      }
      return resp;
    },
    [activeEvidence, activeSession, context.selected_input_artifact_by_evidence, notify, refreshJobsAndResults, selectResultForDisplay],
  );

  const retryBackendJob = useCallback(
    async (jobId: string) => {
      const resp = await workbenchApi.retryJob(jobId);
      if (resp?.job) {
        prevJobStatusesRef.current[resp.job.job_id] = resp.job.status;
        notify(`Requeued job: ${resp.job.display_name}.`, 'neutral');
      }
      await refreshJobsAndResults();
    },
    [notify, refreshJobsAndResults],
  );

  const value: WorkbenchStoreValue = {
    overview,
    state,
    activeSession,
    activeEvidence,
    context,
    preferences,
    jobs,
    jobSummary,
    results,
    statusSummary,
    selectedOperation,
    activeOperationConfig,
    configEval,
    viewerTarget,
    inspector,
    canUndoOpConfig,
    operatingMode,
    capabilities,
    lineage: statusSummary?.lineage || null,
    workflowStep,
    guidedModeActive,
    activeNav,
    analysisSubView,
    objectives,
    preprocessMode,
    autoPreprocessSettings,
    manualSteps,
    manualDirtySinceRun,
    highlightedBox,
    selectedPreprocessResultId,
    selectedDetectionResultId,
    reusedResultIds,
    setOperatingMode,
    setWorkflowStep,
    setGuidedModeActive,
    setActiveNav,
    setAnalysisSubView,
    toggleObjective,
    setObjectives,
    setPreprocessMode,
    setAutoPreprocessSettings,
    setManualSteps,
    setHighlightedBox,
    setSelectedPreprocessResultId,
    setSelectedDetectionResultId,
    submitGoalWorkflow,
    setInspector,
    setViewerTarget: (patch) => setViewerTargetState((prev) => ({ ...prev, ...patch })),
    setSelectedOperation,
    updateOperationConfig,
    undoOperationConfig,
    resetOperationConfig,
    setWorkspace,
    setRestoreTab,
    setAnalyzeTab,
    setIntegrityTab,
    updateContextPatch,
    updatePreferencesPatch,
    setCurrentFrame,
    setRoi,
    setDerivedInputForActiveEvidence,
    selectEvidenceItem,
    refreshAll,
    refreshJobsAndResults,
    evaluateOperationConfig,
    submitOperation,
    cancelBackendJob,
    retryBackendJob,
    selectResultForDisplay,
  };

  return <StoreContext.Provider value={value}>{children}</StoreContext.Provider>;
};

export function useWorkbenchStore(): WorkbenchStoreValue {
  const ctx = useContext(StoreContext);
  if (!ctx) throw new Error('useWorkbenchStore must be used inside WorkbenchStoreProvider');
  return ctx;
}
