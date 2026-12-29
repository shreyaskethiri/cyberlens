import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { m9Api } from "../api/client";
import {
  CompareViewMode,
  M9AnalysisConfig,
  M9FaceObservation,
  M9JobRecord,
  M9PresetItem,
  M9RegisteredVideo,
  M9SampleItem,
  WorkspaceMode,
} from "../types/m9";

export const DEFAULT_M9_CONFIG: M9AnalysisConfig = {
  recipe_id: "conservative_face_visibility",
  name: "Conservative Facial Visibility (Default)",
  restoration_mode: "conservative",
  detector_id: "yunet_2023mar",
  detector_runtime: "onnxruntime",
  device: "cpu",
  detector_conf: 0.45,
  detector_nms_iou: 0.4,
  detector_input_size: 640,
  enable_roi_filter: false,
  roi_box_xyxy: null,
  manual_bbox_xyxy: null,
  enable_alignment: true,
  crop_margin_ratio: 0.25,
  aligned_size: 512,
  alignment_interpolation: "bicubic",
  preserve_aspect_without_landmarks: true,
  photometric_ops: ["auto_gamma", "clahe", "nlm_denoise"],
  exposure_gamma: 1.0,
  clahe_clip_limit: 2.0,
  denoise_strength: 5.0,
  preserve_monochrome_ir: true,
  detail_ops: ["edge_aware_sharpen"],
  sharpen_amount: 0.45,
  deblur_kernel_size: 5,
  deblur_iterations: 6,
  detail_upscale_factor: 2.0,
  enable_neural_general: false,
  neural_general_op: "ai_deblur_opencv_nafnet",
  enable_gfpgan: false,
  gfpgan_blend: 0.8,
  gfpgan_enhance_background: false,
  enable_codeformer: false,
  codeformer_fidelity_weights: [0.5, 0.75, 1.0],
  default_codeformer_fidelity: 0.75,
  enable_multiframe_fusion: false,
  multiframe_method: "robust_weighted",
  top_k_frames: 6,
  enable_temporal_smoothing: false,
  temporal_ema_alpha: 0.35,
  watermark_lead_exports: true,
  sample_stride: 1,
  enable_m7_person_zoom: false,
};

interface M9WorkbenchState {
  workspace: WorkspaceMode;
  setWorkspace: (w: WorkspaceMode) => void;
  config: M9AnalysisConfig;
  setConfig: React.Dispatch<React.SetStateAction<M9AnalysisConfig>>;
  applyPreset: (preset: M9PresetItem) => void;

  presets: M9PresetItem[];
  generalModels: Array<{ op_id: string; display_name: string; trained_degradation: string; notes: string }>;
  samples: M9SampleItem[];
  modelsReport: Record<string, unknown> | null;
  refreshModels: (checkHash?: boolean) => Promise<void>;
  unloadModels: () => Promise<void>;

  video: M9RegisteredVideo | null;
  frameIndex: number;
  setFrameIndex: (idx: number) => void;
  busy: boolean;
  busyLabel: string;
  errorMsg: string | null;
  clearError: () => void;

  observations: M9FaceObservation[];
  selectedObsIndex: number;
  setSelectedObsIndex: (idx: number) => void;
  selectedObservation: M9FaceObservation | null;

  showBoxes: boolean;
  setShowBoxes: (v: boolean) => void;
  showLandmarks: boolean;
  setShowLandmarks: (v: boolean) => void;
  drawMode: "none" | "roi" | "manual_face";
  setDrawMode: (m: "none" | "roi" | "manual_face") => void;

  compareMode: CompareViewMode;
  setCompareMode: (m: CompareViewMode) => void;
  leftVariantKey: string;
  setLeftVariantKey: (k: string) => void;
  rightVariantKey: string;
  setRightVariantKey: (k: string) => void;
  cropZoom: number;
  setCropZoom: (z: number) => void;
  displayInterpNearest: boolean;
  setDisplayInterpNearest: (v: boolean) => void;

  excludedCandidateFrames: number[];
  toggleExcludeCandidate: (frameIndex: number) => void;

  activeJob: M9JobRecord | null;
  exportOpen: boolean;
  setExportOpen: (v: boolean) => void;

  loadSampleClip: (sampleId: string) => Promise<void>;
  uploadVideoFile: (file: File) => Promise<void>;
  runFrameRestore: (overrideFrame?: number, overrideConfig?: M9AnalysisConfig) => Promise<void>;
  runMultiFrameBurst: () => Promise<void>;
  runFullVideoJob: (exportFormats?: string[]) => Promise<void>;
  cancelActiveJob: () => Promise<void>;
  confirmGrouping: (confirmed: boolean, note?: string) => Promise<void>;
}

const Ctx = createContext<M9WorkbenchState | null>(null);

export const M9WorkbenchProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [workspace, setWorkspace] = useState<WorkspaceMode>("quick");
  const [config, setConfig] = useState<M9AnalysisConfig>(DEFAULT_M9_CONFIG);
  const [presets, setPresets] = useState<M9PresetItem[]>([]);
  const [generalModels, setGeneralModels] = useState<
    Array<{ op_id: string; display_name: string; trained_degradation: string; notes: string }>
  >([]);
  const [samples, setSamples] = useState<M9SampleItem[]>([]);
  const [modelsReport, setModelsReport] = useState<Record<string, unknown> | null>(null);

  const [video, setVideo] = useState<M9RegisteredVideo | null>(null);
  const [frameIndex, setFrameIndex] = useState<number>(0);
  const [busy, setBusy] = useState<boolean>(false);
  const [busyLabel, setBusyLabel] = useState<string>("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [observations, setObservations] = useState<M9FaceObservation[]>([]);
  const [selectedObsIndex, setSelectedObsIndex] = useState<number>(0);

  const [showBoxes, setShowBoxes] = useState<boolean>(true);
  const [showLandmarks, setShowLandmarks] = useState<boolean>(true);
  const [drawMode, setDrawMode] = useState<"none" | "roi" | "manual_face">("none");

  const [compareMode, setCompareMode] = useState<CompareViewMode>("side_by_side");
  const [leftVariantKey, setLeftVariantKey] = useState<string>("original_crop");
  const [rightVariantKey, setRightVariantKey] = useState<string>("conservative");
  const [cropZoom, setCropZoom] = useState<number>(1);
  const [displayInterpNearest, setDisplayInterpNearest] = useState<boolean>(false);
  const [excludedCandidateFrames, setExcludedCandidateFrames] = useState<number[]>([]);

  const [activeJob, setActiveJob] = useState<M9JobRecord | null>(null);
  const [exportOpen, setExportOpen] = useState<boolean>(false);

  const clearError = useCallback(() => setErrorMsg(null), []);

  const refreshModels = useCallback(async (checkHash = false) => {
    try {
      const m = await m9Api.models(checkHash);
      setModelsReport(m);
    } catch {
      /* keep non-fatal on initial mount */
    }
  }, []);

  const unloadModels = useCallback(async () => {
    await m9Api.unloadModels();
    await refreshModels(false);
  }, [refreshModels]);

  useEffect(() => {
    (async () => {
      try {
        const [p, s] = await Promise.all([m9Api.presets(), m9Api.samples()]);
        setPresets(p.presets);
        setGeneralModels(p.general_neural_models);
        setSamples(s.samples);
      } catch {
        /* wait for user actions */
      }
      await refreshModels(false);
    })();
  }, [refreshModels]);

  const pickBestRightKey = (obs: M9FaceObservation | undefined) => {
    if (!obs) return;
    const keys = Object.keys(obs.alternatives || {});
    if (keys.includes("codeformer_w075")) setRightVariantKey("codeformer_w075");
    else if (keys.includes("gfpgan_v1_4")) setRightVariantKey("gfpgan_v1_4");
    else if (keys.includes("multiframe_fused")) setRightVariantKey("multiframe_fused");
    else if (keys.includes("conservative")) setRightVariantKey("conservative");
    else if (keys.length > 0) setRightVariantKey(keys[keys.length - 1]);
  };

  const runFrameRestore = useCallback(
    async (overrideFrame?: number, overrideConfig?: M9AnalysisConfig, targetVideo?: M9RegisteredVideo) => {
      const v = targetVideo || video;
      if (!v) return;
      const fi = overrideFrame !== undefined ? overrideFrame : frameIndex;
      const cfg = overrideConfig || config;
      setBusy(true);
      setBusyLabel("Analyzing & restoring facial region...");
      setErrorMsg(null);
      try {
        const res = await m9Api.restoreFrame(v.video_id, fi, cfg);
        setObservations(res.observations);
        setSelectedObsIndex(0);
        pickBestRightKey(res.observations[0]);
      } catch (e: unknown) {
        setErrorMsg(e instanceof Error ? e.message : String(e));
      } finally {
        setBusy(false);
        setBusyLabel("");
      }
    },
    [video, frameIndex, config]
  );

  const loadSampleClip = useCallback(
    async (sampleId: string) => {
      setBusy(true);
      setBusyLabel(`Loading sample clip (${sampleId})...`);
      setErrorMsg(null);
      try {
        const v = await m9Api.loadSample(sampleId);
        setVideo(v);
        setFrameIndex(0);
        setActiveJob(null);
        setExcludedCandidateFrames([]);
        await runFrameRestore(0, config, v);
      } catch (e: unknown) {
        setErrorMsg(e instanceof Error ? e.message : String(e));
      } finally {
        setBusy(false);
        setBusyLabel("");
      }
    },
    [config, runFrameRestore]
  );

  const uploadVideoFile = useCallback(
    async (file: File) => {
      setBusy(true);
      setBusyLabel(`Importing ${file.name}...`);
      setErrorMsg(null);
      try {
        const v = await m9Api.importVideo(file);
        setVideo(v);
        setFrameIndex(0);
        setActiveJob(null);
        setExcludedCandidateFrames([]);
        await runFrameRestore(0, config, v);
      } catch (e: unknown) {
        setErrorMsg(e instanceof Error ? e.message : String(e));
      } finally {
        setBusy(false);
        setBusyLabel("");
      }
    },
    [config, runFrameRestore]
  );

  const applyPreset = useCallback(
    (preset: M9PresetItem) => {
      setConfig((prev) => {
        const isAiMotion = preset.detail_ops?.some((op) => op.startsWith("ai_"));
        const next: M9AnalysisConfig = {
          ...prev,
          recipe_id: preset.preset_id,
          name: preset.name,
          restoration_mode: preset.restoration_mode,
          detector_id: preset.detector_id,
          enable_alignment: preset.enable_alignment,
          enable_multiframe_fusion: preset.enable_multiframe_fusion,
          enable_gfpgan: preset.enable_gfpgan,
          gfpgan_blend: preset.gfpgan_blend ?? prev.gfpgan_blend,
          enable_codeformer: preset.enable_codeformer,
          codeformer_fidelity_weights: preset.codeformer_fidelity_weights ?? prev.codeformer_fidelity_weights,
          photometric_ops: preset.photometric_ops,
          detail_ops: isAiMotion ? ["edge_aware_sharpen"] : preset.detail_ops,
          enable_neural_general: Boolean(isAiMotion || preset.restoration_mode === "compare_all"),
          neural_general_op: isAiMotion ? preset.detail_ops[0] : prev.neural_general_op,
        };
        if (video) {
          void runFrameRestore(frameIndex, next, video);
        }
        return next;
      });
    },
    [video, frameIndex, runFrameRestore]
  );

  const runMultiFrameBurst = useCallback(async () => {
    if (!video) return;
    setBusy(true);
    setBusyLabel("Running compatible multi-frame facial reconstruction...");
    setErrorMsg(null);
    try {
      const total = Math.max(1, video.metadata.frame_count);
      const idxs: number[] = [];
      for (let k = -4; k <= 6; k += 1) {
        const cand = Math.max(0, Math.min(total - 1, frameIndex + k));
        if (!excludedCandidateFrames.includes(cand) && !idxs.includes(cand)) {
          idxs.push(cand);
        }
      }
      const burstCfg: M9AnalysisConfig = { ...config, enable_multiframe_fusion: true };
      const res = await m9Api.multiframeBurst(video.video_id, idxs, burstCfg);
      if (res.observations?.length) {
        setObservations(res.observations);
        setSelectedObsIndex(0);
        pickBestRightKey(res.observations[0]);
      } else if (res.warning) {
        setErrorMsg(res.warning);
      }
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
      setBusyLabel("");
    }
  }, [video, frameIndex, config, excludedCandidateFrames]);

  const runFullVideoJob = useCallback(
    async (exportFormats: string[] = ["h264_mp4"]) => {
      if (!video) return;
      setErrorMsg(null);
      try {
        const created = await m9Api.submitJob(video.video_id, config, exportFormats);
        setActiveJob(created);
      } catch (e: unknown) {
        setErrorMsg(e instanceof Error ? e.message : String(e));
      }
    },
    [video, config]
  );

  const cancelActiveJob = useCallback(async () => {
    if (!activeJob) return;
    await m9Api.cancelJob(activeJob.job_id);
  }, [activeJob]);

  useEffect(() => {
    if (!activeJob || (activeJob.status !== "queued" && activeJob.status !== "running")) return;
    const t = window.setInterval(async () => {
      try {
        const latest = await m9Api.getJob(activeJob.job_id);
        setActiveJob(latest);
        if (latest.status === "completed" && latest.result?.observations?.length) {
          setObservations(latest.result.observations);
          setSelectedObsIndex(0);
          pickBestRightKey(latest.result.observations[0]);
        }
        if (latest.status === "failed" && latest.error) {
          setErrorMsg(latest.error);
        }
      } catch {
        /* ignore transient poll hiccup */
      }
    }, 900);
    return () => window.clearInterval(t);
  }, [activeJob]);

  const toggleExcludeCandidate = useCallback((fi: number) => {
    setExcludedCandidateFrames((prev) => (prev.includes(fi) ? prev.filter((x) => x !== fi) : [...prev, fi]));
  }, []);

  const selectedObservation = observations[selectedObsIndex] || observations[0] || null;

  const confirmGrouping = useCallback(
    async (confirmed: boolean, note = "") => {
      if (activeJob?.job_id && selectedObservation) {
        await m9Api.confirmContinuity(activeJob.job_id, {
          observation_id: selectedObservation.observation_id,
          confirmed,
          rejected_frame_indices: excludedCandidateFrames,
          note,
        });
      }
      setObservations((prev) =>
        prev.map((o, i) =>
          i === selectedObsIndex
            ? {
                ...o,
                operator_confirmation: {
                  ...o.operator_confirmation,
                  group_confirmed: confirmed,
                  rejected_frame_indices: excludedCandidateFrames,
                  note,
                },
              }
            : o
        )
      );
    },
    [activeJob, selectedObservation, excludedCandidateFrames, selectedObsIndex]
  );

  return (
    <Ctx.Provider
      value={{
        workspace,
        setWorkspace,
        config,
        setConfig,
        applyPreset,
        presets,
        generalModels,
        samples,
        modelsReport,
        refreshModels,
        unloadModels,
        video,
        frameIndex,
        setFrameIndex,
        busy,
        busyLabel,
        errorMsg,
        clearError,
        observations,
        selectedObsIndex,
        setSelectedObsIndex,
        selectedObservation,
        showBoxes,
        setShowBoxes,
        showLandmarks,
        setShowLandmarks,
        drawMode,
        setDrawMode,
        compareMode,
        setCompareMode,
        leftVariantKey,
        setLeftVariantKey,
        rightVariantKey,
        setRightVariantKey,
        cropZoom,
        setCropZoom,
        displayInterpNearest,
        setDisplayInterpNearest,
        excludedCandidateFrames,
        toggleExcludeCandidate,
        activeJob,
        exportOpen,
        setExportOpen,
        loadSampleClip,
        uploadVideoFile,
        runFrameRestore,
        runMultiFrameBurst,
        runFullVideoJob,
        cancelActiveJob,
        confirmGrouping,
      }}
    >
      {children}
    </Ctx.Provider>
  );
};

export function useM9Workbench(): M9WorkbenchState {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error("useM9Workbench must be used within M9WorkbenchProvider");
  return ctx;
}
