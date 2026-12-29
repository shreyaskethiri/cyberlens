import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import type {
  AnalysisResponse,
  JobRecord,
  ModelSpecInfo,
  OperationCatalogEntry,
  PipelineRecipe,
  PipelineStep,
  PreviewResponse,
  VideoRecord,
} from "../types";
import {
  buildQuickEnhanceResult,
  type DegradationCategory,
  getRecipeSignature,
  getSchemaDefaults,
  OP_MODEL_ID_MAP,
  type QuickRestorationMode,
  type QuickStrengthPreset,
  scaleStepParamsWithFactor,
  STRENGTH_PRESET_SCALE,
  type WorkspaceId,
} from "../utils/recipeLogic";

const DEFAULT_RECIPE: PipelineRecipe = {
  recipe_id: "default_m5",
  name: "Conservative Low-Light Restoration",
  steps: [
    {
      step_id: "s1",
      operation: "gamma",
      enabled: true,
      params: { gamma: 1.45, luminance_only: true },
      param_source: "default",
      operator_reason: "Calibrated luminance lift preserving color chromaticity ratios.",
    },
    {
      step_id: "s2",
      operation: "clahe",
      enabled: true,
      params: { clip_limit: 1.8, tile_size: 8, strength: 0.9 },
      param_source: "default",
      operator_reason: "Bounded local contrast normalization.",
    },
  ],
  temporal_consistency_enabled: true,
  preserve_bit_depth: true,
  allow_lead_operations: true,
  watermark_lead_outputs: false,
  ir_policy: "exclude_and_warn",
};

export interface SampleVideoItem {
  name: string;
  path: string;
  size_bytes: number;
  group: string;
}

interface M5WorkbenchContextValue {
  // Navigation & layout
  workspace: WorkspaceId;
  setWorkspace: (ws: WorkspaceId) => void;
  sidebarCollapsed: boolean;
  setSidebarCollapsed: React.Dispatch<React.SetStateAction<boolean>>;
  sidebarWidth: number;
  setSidebarWidth: (w: number) => void;
  exportDialogOpen: boolean;
  setExportDialogOpen: (open: boolean) => void;

  // Catalogs & Hardware
  health: any;
  ops: OperationCatalogEntry[];
  opsByName: Record<string, OperationCatalogEntry>;
  presets: PipelineRecipe[];
  models: ModelSpecInfo[];
  loadedModels: any[];
  samples: SampleVideoItem[];
  refreshSystem: () => Promise<void>;

  // Footage & Viewport Synchronization
  video: VideoRecord | null;
  currentFrame: number;
  setCurrentFrame: (frame: number) => void;
  roi: [number, number, number, number] | null;
  setRoi: (roi: [number, number, number, number] | null) => void;
  rangeStart: number;
  setRangeStart: (f: number) => void;
  rangeEnd: number;
  setRangeEnd: (f: number) => void;
  openSampleOrPath: (path: string, autoAnalyzeClip?: boolean) => Promise<void>;
  uploadVideoFile: (file: File, autoAnalyzeClip?: boolean) => Promise<void>;

  // Analysis & Quick Enhance Workflow
  analysis: AnalysisResponse | null;
  allowAiRec: boolean;
  setAllowAiRec: (v: boolean) => void;
  runAnalyze: (allowAiOverride?: boolean, videoOverride?: VideoRecord) => Promise<AnalysisResponse | null>;
  selectedDegradations: DegradationCategory[];
  toggleDegradationCategory: (cat: DegradationCategory) => void;
  quickMode: QuickRestorationMode;
  setQuickMode: (mode: QuickRestorationMode) => void;
  quickStrengthPreset: QuickStrengthPreset;
  quickStrengthScale: number;
  setQuickStrengthPreset: (preset: QuickStrengthPreset) => void;
  setQuickStrengthScale: (scale: number) => void;
  quickReasons: string[];
  modelAutoLoadNotice: string | null;

  // Ordered Pipeline Recipe & Manipulation
  recipe: PipelineRecipe;
  setRecipe: React.Dispatch<React.SetStateAction<PipelineRecipe>>;
  selectedStepId: string;
  setSelectedStepId: (id: string) => void;
  applyRecommendedFromAnalysis: () => void;
  loadPresetRecipe: (presetId: string) => void;
  addOperationStep: (opName: string) => void;
  removeStep: (stepId: string) => void;
  reorderStep: (fromIdx: number, toIdx: number) => void;
  toggleStepEnabled: (stepId: string, enabled: boolean) => void;
  updateStepParam: (stepId: string, key: string, val: any) => void;
  updateStepField: (stepId: string, patch: Partial<PipelineStep>) => void;
  resetStepParams: (stepId: string) => void;
  effectiveRecipeStatus: {
    tier: "evidentiary" | "lead";
    determinism: string;
    hasLeadStep: boolean;
  };

  // Preview, Jobs & Exports
  preview: PreviewResponse | null;
  previewRecipeSig: string | null;
  isPreviewFreshForFrameAndRecipe: boolean;
  previewStaleReason: string | null;
  runFramePreview: (frameIdx?: number, useRoi?: boolean) => Promise<void>;
  jobs: JobRecord[];
  activeJob: JobRecord | null;
  setActiveJob: (job: JobRecord | null) => void;
  compareJob: JobRecord | null;
  setCompareJob: (job: JobRecord | null) => void;
  submitJob: (mode: "temporal_preview" | "range_process" | "full_video") => Promise<void>;
  cancelActiveJob: () => Promise<void>;
  exportFormats: string[];
  toggleExportFormat: (fmt: string) => void;
  exportPngs: boolean;
  setExportPngs: (v: boolean) => void;

  // Model lifecycle helpers
  loadModelWithStatus: (modelId: string, runtime?: string, device?: string) => Promise<void>;
  unloadModelWithStatus: (modelId: string) => Promise<void>;
  verifyModelWithStatus: (modelId: string) => Promise<void>;

  // Modals & Transient Status
  mathModalOp: OperationCatalogEntry | null;
  setMathModalOp: (op: OperationCatalogEntry | null) => void;
  manifestModal: any;
  setManifestModal: (m: any) => void;
  openJobManifestModal: (jobId: string) => Promise<void>;
  busyMsg: string | null;
  errorBanner: string | null;
  setErrorBanner: (msg: string | null) => void;
  resetWorkspace: () => void;
}

const M5WorkbenchContext = createContext<M5WorkbenchContextValue | null>(null);

export const M5WorkbenchProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [workspace, setWorkspace] = useState<WorkspaceId>("quick");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [sidebarWidth, setSidebarWidth] = useState(372);
  const [exportDialogOpen, setExportDialogOpen] = useState(false);

  const [health, setHealth] = useState<any>(null);
  const [ops, setOps] = useState<OperationCatalogEntry[]>([]);
  const [presets, setPresets] = useState<PipelineRecipe[]>([]);
  const [models, setModels] = useState<ModelSpecInfo[]>([]);
  const [loadedModels, setLoadedModels] = useState<any[]>([]);
  const [samples, setSamples] = useState<SampleVideoItem[]>([]);

  const [video, setVideo] = useState<VideoRecord | null>(null);
  const [currentFrame, setCurrentFrame] = useState(0);
  const [roi, setRoi] = useState<[number, number, number, number] | null>(null);
  const [rangeStart, setRangeStart] = useState(0);
  const [rangeEnd, setRangeEnd] = useState(29);

  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [allowAiRec, setAllowAiRec] = useState(true);
  const [selectedDegradations, setSelectedDegradations] = useState<DegradationCategory[]>(["auto"]);
  const [quickMode, setQuickModeState] = useState<QuickRestorationMode>("conservative");
  const [quickStrengthPreset, setQuickStrengthPresetState] = useState<QuickStrengthPreset>("balanced");
  const [quickStrengthScale, setQuickStrengthScaleState] = useState<number>(1.0);
  const [quickReasons, setQuickReasons] = useState<string[]>([
    "Default Evidentiary pipeline preserves chromatic ratios and bit depth.",
  ]);
  const [modelAutoLoadNotice, setModelAutoLoadNotice] = useState<string | null>(null);

  const [recipe, setRecipe] = useState<PipelineRecipe>(DEFAULT_RECIPE);
  const [selectedStepId, setSelectedStepId] = useState<string>("s1");

  const [preview, setPreview] = useState<PreviewResponse | null>(null);
  const [previewRecipeSig, setPreviewRecipeSig] = useState<string | null>(null);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [activeJob, setActiveJob] = useState<JobRecord | null>(null);
  const [compareJob, setCompareJob] = useState<JobRecord | null>(null);

  const [exportFormats, setExportFormats] = useState<string[]>(["h264_mp4"]);
  const [exportPngs, setExportPngs] = useState(false);

  const [mathModalOp, setMathModalOp] = useState<OperationCatalogEntry | null>(null);
  const [manifestModal, setManifestModal] = useState<any>(null);
  const [busyMsg, setBusyMsg] = useState<string | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const autoLoadingRef = useRef<Set<string>>(new Set());

  const opsByName = useMemo(() => {
    const map: Record<string, OperationCatalogEntry> = {};
    for (const o of ops) map[o.name] = o;
    return map;
  }, [ops]);

  const refreshSystem = useCallback(async () => {
    try {
      const [h, o, p, m, s, j] = await Promise.all([
        api.health(),
        api.operations(),
        api.presets(),
        api.models(),
        api.samples(),
        api.listJobs(),
      ]);
      setHealth(h);
      setOps(o.operations);
      setPresets(p.presets);
      setModels(m.models);
      setLoadedModels(m.loaded);
      setSamples(s.samples);
      setJobs(j.jobs);
    } catch (err: any) {
      setErrorBanner(err?.message || "Failed to connect to M5 API.");
    }
  }, []);

  useEffect(() => {
    refreshSystem();
  }, [refreshSystem]);

  // Poll active background job cleanly until completion/cancel/error
  useEffect(() => {
    if (!activeJob || (activeJob.status !== "QUEUED" && activeJob.status !== "RUNNING")) return;
    const timer = window.setInterval(async () => {
      try {
        const updated = await api.getJob(activeJob.job_id);
        setActiveJob(updated);
        if (updated.status !== "QUEUED" && updated.status !== "RUNNING") {
          const allJobs = await api.listJobs();
          setJobs(allJobs.jobs);
        }
      } catch {
        // Ignore transient polling failure
      }
    }, 650);
    return () => window.clearInterval(timer);
  }, [activeJob?.job_id, activeJob?.status]);

  const ensureModelsLoadedForRecipe = useCallback(
    async (targetRecipe: PipelineRecipe) => {
      const neededIds = Array.from(
        new Set(
          targetRecipe.steps
            .filter((s) => s.enabled)
            .map((s) => OP_MODEL_ID_MAP[s.operation])
            .filter((id): id is string => Boolean(id))
        )
      );
      if (neededIds.length === 0) return;

      const loadedSet = new Set(loadedModels.map((m) => m.model_id));
      const toLoad = neededIds.filter((id) => !loadedSet.has(id) && !autoLoadingRef.current.has(id));
      if (toLoad.length === 0) return;

      for (const mid of toLoad) {
        autoLoadingRef.current.add(mid);
      }
      setModelAutoLoadNotice(`Preparing AI weights (${toLoad.join(", ")})...`);
      try {
        for (const mid of toLoad) {
          const spec = models.find((m) => m.model_id === mid);
          await api.verifyModel(mid);
          await api.loadModel(mid, spec?.recommended_runtime || "onnxruntime", "cpu");
        }
        const m = await api.models();
        setModels(m.models);
        setLoadedModels(m.loaded);
      } catch (err: any) {
        setErrorBanner(`Model auto-load warning: ${err?.message || "unable to initialize AI runtime"}`);
      } finally {
        for (const mid of toLoad) {
          autoLoadingRef.current.delete(mid);
        }
        setModelAutoLoadNotice(null);
      }
    },
    [loadedModels, models]
  );

  // Recompute Quick Enhance pipeline whenever user changes Quick inputs inside Quick mode
  const syncQuickEnhanceRecipe = useCallback(
    (
      nextDegradations: DegradationCategory[],
      nextMode: QuickRestorationMode,
      nextScale: number,
      analysisData: AnalysisResponse | null,
      videoRec: VideoRecord | null,
      shouldAutoLoad = false
    ) => {
      if (Object.keys(opsByName).length === 0) return;
      const built = buildQuickEnhanceResult({
        selectedDegradations: nextDegradations,
        quickMode: nextMode,
        strengthScale: nextScale,
        analysis: analysisData,
        opsByName,
        isVideo: (videoRec?.metadata.frame_count ?? 10) > 1,
        baseFlags: {
          temporal_consistency_enabled: recipe.temporal_consistency_enabled,
          preserve_bit_depth: recipe.preserve_bit_depth,
          allow_lead_operations: nextMode === "ai_assisted" ? true : recipe.allow_lead_operations,
          watermark_lead_outputs: recipe.watermark_lead_outputs,
          ir_policy: recipe.ir_policy,
        },
      });
      setRecipe(built.recipe);
      setQuickReasons(built.summaryPoints);
      if (built.recipe.steps[0]) setSelectedStepId(built.recipe.steps[0].step_id);
      if (shouldAutoLoad && nextMode === "ai_assisted" && built.requiredModelIds.length > 0) {
        ensureModelsLoadedForRecipe(built.recipe);
      }
    },
    [
      opsByName,
      recipe.temporal_consistency_enabled,
      recipe.preserve_bit_depth,
      recipe.allow_lead_operations,
      recipe.watermark_lead_outputs,
      recipe.ir_policy,
      ensureModelsLoadedForRecipe,
    ]
  );

  const runAnalyze = useCallback(
    async (allowAiOverride?: boolean, videoOverride?: VideoRecord): Promise<AnalysisResponse | null> => {
      const targetVid = videoOverride || video;
      if (!targetVid) return null;
      const aiFlag = allowAiOverride !== undefined ? allowAiOverride : allowAiRec;
      setBusyMsg("Analyzing footage luminance, Poisson-Gaussian noise, IR signature, haze & flicker...");
      setErrorBanner(null);
      try {
        const res = await api.analyzeVideo(targetVid.video_id, 10, aiFlag);
        setAnalysis(res);
        return res;
      } catch (err: any) {
        setErrorBanner(err?.message || "Footage analysis failed.");
        return null;
      } finally {
        setBusyMsg(null);
      }
    },
    [video, allowAiRec]
  );

  const initializeLoadedVideo = useCallback(
    async (rec: VideoRecord, autoAnalyzeClip = true) => {
      setVideo(rec);
      setCurrentFrame(0);
      setRangeStart(0);
      setRangeEnd(Math.max(0, Math.min(rec.metadata.frame_count - 1, 29)));
      setRoi(null);
      setAnalysis(null);
      setPreview(null);
      setPreviewRecipeSig(null);
      setActiveJob(null);
      setErrorBanner(null);

      if (autoAnalyzeClip) {
        const res = await runAnalyze(quickMode === "ai_assisted" || allowAiRec, rec);
        if (res && selectedDegradations.includes("auto")) {
          syncQuickEnhanceRecipe(selectedDegradations, quickMode, quickStrengthScale, res, rec, quickMode === "ai_assisted");
        }
      }
    },
    [runAnalyze, quickMode, allowAiRec, selectedDegradations, syncQuickEnhanceRecipe, quickStrengthScale]
  );

  const openSampleOrPath = useCallback(
    async (path: string, autoAnalyzeClip = true) => {
      if (!path.trim()) return;
      setBusyMsg("Probing video container, bit depth, and generating H.264 browser viewing proxy if required...");
      setErrorBanner(null);
      try {
        const rec = await api.openLocalVideo(path.trim());
        await initializeLoadedVideo(rec, autoAnalyzeClip);
      } catch (err: any) {
        setErrorBanner(err?.message || "Failed to open local video.");
      } finally {
        setBusyMsg(null);
      }
    },
    [initializeLoadedVideo]
  );

  const uploadVideoFile = useCallback(
    async (file: File, autoAnalyzeClip = true) => {
      setBusyMsg(`Uploading and probing ${file.name}...`);
      setErrorBanner(null);
      try {
        const rec = await api.uploadVideo(file);
        await initializeLoadedVideo(rec, autoAnalyzeClip);
      } catch (err: any) {
        setErrorBanner(err?.message || "Failed to upload video.");
      } finally {
        setBusyMsg(null);
      }
    },
    [initializeLoadedVideo]
  );

  const toggleDegradationCategory = useCallback(
    (cat: DegradationCategory) => {
      let next: DegradationCategory[];
      if (cat === "auto") {
        next = ["auto"];
      } else {
        const withoutAuto = selectedDegradations.filter((c) => c !== "auto");
        if (withoutAuto.includes(cat)) {
          const reduced = withoutAuto.filter((c) => c !== cat);
          next = reduced.length > 0 ? reduced : ["auto"];
        } else {
          next = [...withoutAuto, cat];
        }
      }
      setSelectedDegradations(next);
      syncQuickEnhanceRecipe(next, quickMode, quickStrengthScale, analysis, video, quickMode === "ai_assisted");
    },
    [selectedDegradations, quickMode, quickStrengthScale, analysis, video, syncQuickEnhanceRecipe]
  );

  const setQuickMode = useCallback(
    (mode: QuickRestorationMode) => {
      setQuickModeState(mode);
      syncQuickEnhanceRecipe(selectedDegradations, mode, quickStrengthScale, analysis, video, mode === "ai_assisted");
    },
    [selectedDegradations, quickStrengthScale, analysis, video, syncQuickEnhanceRecipe]
  );

  const applyStrengthToCurrentRecipe = useCallback(
    (scale: number) => {
      // Scale relative to unscaled baseline when in Quick Enhance or rescale current steps around schema midpoint if edited
      if (workspace === "quick") {
        syncQuickEnhanceRecipe(selectedDegradations, quickMode, scale, analysis, video, false);
        return;
      }
      setRecipe((prev) => ({
        ...prev,
        steps: prev.steps.map((s) => scaleStepParamsWithFactor(s, opsByName[s.operation], scale)),
      }));
    },
    [workspace, syncQuickEnhanceRecipe, selectedDegradations, quickMode, analysis, video, opsByName]
  );

  const setQuickStrengthPreset = useCallback(
    (preset: QuickStrengthPreset) => {
      const scale = STRENGTH_PRESET_SCALE[preset];
      setQuickStrengthPresetState(preset);
      setQuickStrengthScaleState(scale);
      applyStrengthToCurrentRecipe(scale);
    },
    [applyStrengthToCurrentRecipe]
  );

  const setQuickStrengthScale = useCallback(
    (scale: number) => {
      setQuickStrengthScaleState(scale);
      if (scale <= 0.85) setQuickStrengthPresetState("conservative");
      else if (scale >= 1.15) setQuickStrengthPresetState("strong");
      else setQuickStrengthPresetState("balanced");
      applyStrengthToCurrentRecipe(scale);
    },
    [applyStrengthToCurrentRecipe]
  );

  const applyRecommendedFromAnalysis = useCallback(() => {
    if (!analysis) return;
    const recSteps: PipelineStep[] = analysis.recommendations.recommended_steps.map((rs, idx) => ({
      step_id: `rec_${Date.now()}_${idx}`,
      operation: rs.operation,
      enabled: true,
      params: { ...rs.params },
      param_source: rs.param_source || "auto_estimated",
      operator_reason: rs.reason,
    }));
    const nextRecipe: PipelineRecipe = {
      ...recipe,
      recipe_id: "recommended_auto",
      name: "Auto-Recommended M5 Pipeline",
      temporal_consistency_enabled: analysis.recommendations.recommended_temporal_consistency,
      steps: recSteps,
    };
    setRecipe(nextRecipe);
    if (recSteps[0]) setSelectedStepId(recSteps[0].step_id);
    ensureModelsLoadedForRecipe(nextRecipe);
  }, [analysis, recipe, ensureModelsLoadedForRecipe]);

  const loadPresetRecipe = useCallback(
    (presetId: string) => {
      const p = presets.find((x) => x.recipe_id === presetId);
      if (!p) return;
      const cloned: PipelineRecipe = JSON.parse(JSON.stringify(p));
      if (cloned.preserve_bit_depth === undefined) cloned.preserve_bit_depth = true;
      setRecipe(cloned);
      if (cloned.steps[0]) setSelectedStepId(cloned.steps[0].step_id);
      ensureModelsLoadedForRecipe(cloned);
    },
    [presets, ensureModelsLoadedForRecipe]
  );

  const addOperationStep = useCallback(
    (opName: string) => {
      const entry = opsByName[opName];
      if (!entry) return;
      const defaults = getSchemaDefaults(entry);
      const newId = `step_${Date.now()}_${Math.floor(Math.random() * 1000)}`;
      const step: PipelineStep = {
        step_id: newId,
        operation: opName,
        enabled: true,
        params: defaults,
        param_source: "default",
      };
      setRecipe((prev) => {
        const updated = { ...prev, steps: [...prev.steps, step] };
        if (entry.default_tier === "lead") {
          ensureModelsLoadedForRecipe(updated);
        }
        return updated;
      });
      setSelectedStepId(newId);
    },
    [opsByName, ensureModelsLoadedForRecipe]
  );

  const removeStep = useCallback((stepId: string) => {
    setRecipe((prev) => ({
      ...prev,
      steps: prev.steps.filter((s) => s.step_id !== stepId),
    }));
  }, []);

  const reorderStep = useCallback((fromIdx: number, toIdx: number) => {
    if (fromIdx === toIdx) return;
    setRecipe((prev) => {
      if (fromIdx < 0 || fromIdx >= prev.steps.length || toIdx < 0 || toIdx >= prev.steps.length) return prev;
      const copy = [...prev.steps];
      const [moved] = copy.splice(fromIdx, 1);
      copy.splice(toIdx, 0, moved);
      return { ...prev, steps: copy };
    });
  }, []);

  const toggleStepEnabled = useCallback((stepId: string, enabled: boolean) => {
    setRecipe((prev) => ({
      ...prev,
      steps: prev.steps.map((s) => (s.step_id === stepId ? { ...s, enabled } : s)),
    }));
  }, []);

  const updateStepParam = useCallback((stepId: string, key: string, val: any) => {
    setRecipe((prev) => ({
      ...prev,
      steps: prev.steps.map((s) =>
        s.step_id === stepId
          ? { ...s, params: { ...s.params, [key]: val }, param_source: "operator_set" }
          : s
      ),
    }));
  }, []);

  const updateStepField = useCallback((stepId: string, patch: Partial<PipelineStep>) => {
    setRecipe((prev) => ({
      ...prev,
      steps: prev.steps.map((s) => (s.step_id === stepId ? { ...s, ...patch } : s)),
    }));
  }, []);

  const resetStepParams = useCallback(
    (stepId: string) => {
      setRecipe((prev) => ({
        ...prev,
        steps: prev.steps.map((s) => {
          if (s.step_id !== stepId) return s;
          const defaults = getSchemaDefaults(opsByName[s.operation]);
          return { ...s, params: defaults, param_source: "default" };
        }),
      }));
    },
    [opsByName]
  );

  const effectiveRecipeStatus = useMemo(() => {
    let lead = false;
    let dClass: "D0" | "D1" = "D0";
    for (const s of recipe.steps) {
      if (!s.enabled) continue;
      const entry = opsByName[s.operation];
      if (entry?.default_tier === "lead") {
        lead = true;
        dClass = "D1";
      }
    }
    const isFresh =
      preview !== null &&
      preview.frame_index === currentFrame &&
      previewRecipeSig === getRecipeSignature(recipe);

    return {
      tier: ((isFresh ? preview?.effective_tier : undefined) || (lead ? "lead" : "evidentiary")) as "evidentiary" | "lead",
      determinism: (isFresh ? preview?.effective_determinism : undefined) || dClass,
      hasLeadStep: lead,
    };
  }, [recipe, opsByName, preview, currentFrame, previewRecipeSig]);

  const currentRecipeSig = useMemo(() => getRecipeSignature(recipe), [recipe]);
  const isPreviewFreshForFrameAndRecipe = useMemo(() => {
    if (!preview) return false;
    return preview.frame_index === currentFrame && previewRecipeSig === currentRecipeSig;
  }, [preview, currentFrame, previewRecipeSig, currentRecipeSig]);

  const previewStaleReason = useMemo(() => {
    if (!preview) return null;
    if (preview.frame_index !== currentFrame) {
      return `Enhanced frame preview was rendered for Frame #${preview.frame_index} (current timeline is at Frame #${currentFrame}).`;
    }
    if (previewRecipeSig !== currentRecipeSig) {
      return `Pipeline parameters changed since Frame #${preview.frame_index} was previewed.`;
    }
    return null;
  }, [preview, currentFrame, previewRecipeSig, currentRecipeSig]);

  const runFramePreview = useCallback(
    async (frameIdx?: number, useRoi = false) => {
      if (!video) return;
      const f = frameIdx ?? currentFrame;
      if (useRoi && !roi) {
        setErrorBanner("Select a region of interest (ROI) directly on the video viewport before running an ROI preview.");
        return;
      }
      setBusyMsg(`Rendering photometric preview on Frame #${f}...`);
      setErrorBanner(null);
      try {
        const res = await api.previewFrame(video.video_id, f, recipe, useRoi ? roi : null);
        setPreview(res);
        setPreviewRecipeSig(getRecipeSignature(recipe));
        // Refresh loaded model cache telemetry if an AI step ran
        if (recipe.steps.some((s) => s.enabled && opsByName[s.operation]?.default_tier === "lead")) {
          const m = await api.models();
          setModels(m.models);
          setLoadedModels(m.loaded);
        }
      } catch (err: any) {
        setErrorBanner(err?.message || "Preview execution failed.");
      } finally {
        setBusyMsg(null);
      }
    },
    [video, currentFrame, roi, recipe, opsByName]
  );

  const submitJob = useCallback(
    async (mode: "temporal_preview" | "range_process" | "full_video") => {
      if (!video) return;
      setErrorBanner(null);
      const fmts = exportFormats.length > 0 ? exportFormats : ["h264_mp4"];
      try {
        const j = await api.createJob({
          video_id: video.video_id,
          mode,
          start_frame: mode === "range_process" ? rangeStart : mode === "temporal_preview" ? currentFrame : 0,
          end_frame: mode === "range_process" ? rangeEnd : null,
          export_formats: fmts,
          export_png_frames: exportPngs,
          recipe,
        });
        setActiveJob(j);
        const list = await api.listJobs();
        setJobs(list.jobs);
      } catch (err: any) {
        setErrorBanner(err?.message || "Failed to queue processing job.");
      }
    },
    [video, exportFormats, rangeStart, rangeEnd, currentFrame, exportPngs, recipe]
  );

  const cancelActiveJob = useCallback(async () => {
    if (!activeJob) return;
    try {
      await api.cancelJob(activeJob.job_id);
    } catch (err: any) {
      setErrorBanner(err?.message || "Failed to cancel active job.");
    }
  }, [activeJob]);

  const toggleExportFormat = useCallback((fk: string) => {
    setExportFormats((prev) =>
      prev.includes(fk) ? (prev.length > 1 ? prev.filter((x) => x !== fk) : prev) : [...prev, fk]
    );
  }, []);

  const loadModelWithStatus = useCallback(
    async (modelId: string, runtime?: string, device?: string) => {
      setBusyMsg(`Loading ${modelId} (${runtime || "auto"} / ${device || "cpu"})...`);
      setErrorBanner(null);
      try {
        await api.loadModel(modelId, runtime, device);
        await refreshSystem();
      } catch (err: any) {
        setErrorBanner(err?.message || `Failed to load ${modelId}.`);
      } finally {
        setBusyMsg(null);
      }
    },
    [refreshSystem]
  );

  const unloadModelWithStatus = useCallback(
    async (modelId: string) => {
      await api.unloadModel(modelId);
      await refreshSystem();
    },
    [refreshSystem]
  );

  const verifyModelWithStatus = useCallback(
    async (modelId: string) => {
      setBusyMsg(`Verifying SHA-256 checksum for ${modelId}...`);
      try {
        await api.verifyModel(modelId);
        await refreshSystem();
      } catch (err: any) {
        setErrorBanner(err?.message || `Checksum check failed for ${modelId}.`);
      } finally {
        setBusyMsg(null);
      }
    },
    [refreshSystem]
  );

  const openJobManifestModal = useCallback(async (jobId: string) => {
    try {
      const mf = await api.getJobManifest(jobId);
      setManifestModal(mf);
    } catch (err: any) {
      setErrorBanner(err?.message || "Manifest not available for this job yet.");
    }
  }, []);

  const resetWorkspace = useCallback(() => {
    setVideo(null);
    setAnalysis(null);
    setPreview(null);
    setPreviewRecipeSig(null);
    setActiveJob(null);
    setRoi(null);
    setSelectedDegradations(["auto"]);
    setQuickModeState("conservative");
    setQuickStrengthPresetState("balanced");
    setQuickStrengthScaleState(1.0);
    setRecipe(DEFAULT_RECIPE);
    setSelectedStepId("s1");
    setErrorBanner(null);
  }, []);

  const value: M5WorkbenchContextValue = {
    workspace,
    setWorkspace,
    sidebarCollapsed,
    setSidebarCollapsed,
    sidebarWidth,
    setSidebarWidth,
    exportDialogOpen,
    setExportDialogOpen,
    health,
    ops,
    opsByName,
    presets,
    models,
    loadedModels,
    samples,
    refreshSystem,
    video,
    currentFrame,
    setCurrentFrame,
    roi,
    setRoi,
    rangeStart,
    setRangeStart,
    rangeEnd,
    setRangeEnd,
    openSampleOrPath,
    uploadVideoFile,
    analysis,
    allowAiRec,
    setAllowAiRec,
    runAnalyze,
    selectedDegradations,
    toggleDegradationCategory,
    quickMode,
    setQuickMode,
    quickStrengthPreset,
    quickStrengthScale,
    setQuickStrengthPreset,
    setQuickStrengthScale,
    quickReasons,
    modelAutoLoadNotice,
    recipe,
    setRecipe,
    selectedStepId,
    setSelectedStepId,
    applyRecommendedFromAnalysis,
    loadPresetRecipe,
    addOperationStep,
    removeStep,
    reorderStep,
    toggleStepEnabled,
    updateStepParam,
    updateStepField,
    resetStepParams,
    effectiveRecipeStatus,
    preview,
    previewRecipeSig,
    isPreviewFreshForFrameAndRecipe,
    previewStaleReason,
    runFramePreview,
    jobs,
    activeJob,
    setActiveJob,
    compareJob,
    setCompareJob,
    submitJob,
    cancelActiveJob,
    exportFormats,
    toggleExportFormat,
    exportPngs,
    setExportPngs,
    loadModelWithStatus,
    unloadModelWithStatus,
    verifyModelWithStatus,
    mathModalOp,
    setMathModalOp,
    manifestModal,
    setManifestModal,
    openJobManifestModal,
    busyMsg,
    errorBanner,
    setErrorBanner,
    resetWorkspace,
  };

  return <M5WorkbenchContext.Provider value={value}>{children}</M5WorkbenchContext.Provider>;
};

export function useM5Workbench(): M5WorkbenchContextValue {
  const ctx = useContext(M5WorkbenchContext);
  if (!ctx) {
    throw new Error("useM5Workbench must be used inside M5WorkbenchProvider.");
  }
  return ctx;
}
