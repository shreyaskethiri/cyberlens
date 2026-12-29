import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { m8Api } from "../api/client";
import { M8AnalysisConfig, M8PlateObservation, MediaItem, WorkspaceMode } from "../types/m8";

export const DEFAULT_M8_CONFIG: M8AnalysisConfig = {
  recipe_id: "quick_indian_alpr",
  name: "Quick Indian ALPR",
  detector_id: "yolov9_t384_plate",
  detector_runtime: "onnxruntime",
  device: "cpu",
  detector_conf: 0.22,
  detector_nms_iou: 0.45,
  ocr_engine: "ppocr_v4_rec",
  use_dual_ocr: true,
  secondary_ocr_engine: "parseq_tiny",
  include_tesseract_baseline: true,
  enable_rectification: true,
  rectification_interpolation: "bicubic",
  force_layout: "auto",
  restoration_mode: "compare_all",
  enable_multiframe_fusion: true,
  top_k_frames: 6,
  use_m7_vehicle_proposals: true,
  enable_grammar: true,
  allowed_formats: ["indian_standard", "bharat_bh", "indian_temp_commercial", "generic_alphanumeric"],
  unknown_char_threshold: 0.45,
  unknown_margin_threshold: 0.15,
  temperature_scaling: 1.15,
  top_n_hypotheses: 5,
  sample_stride: 1,
  source_artifact_tier: "evidentiary",
  manual_bbox_xyxy: null,
  manual_corners_px: null,
};

interface M8ContextValue {
  mode: WorkspaceMode;
  setMode: (m: WorkspaceMode) => void;
  capabilities: any;
  modelsInfo: any[];
  assetsInfo: any;
  hardware: any;
  samples: Array<{ name: string; path: string; size_bytes: number; folder: string }>;
  media: MediaItem | null;
  currentFrame: number;
  setCurrentFrame: (f: number) => void;
  startFrame: number;
  setStartFrame: (f: number) => void;
  endFrame: number;
  setEndFrame: (f: number) => void;
  exportFormats: string[];
  setExportFormats: (f: string[]) => void;
  config: M8AnalysisConfig;
  updateConfig: (patch: Partial<M8AnalysisConfig>) => void;
  applyPreset: (pid: string) => void;
  loadSamplePath: (path: string, label?: string) => Promise<void>;
  uploadVideoFile: (file: File) => Promise<void>;
  busy: boolean;
  observations: M8PlateObservation[];
  selectedObsIdx: number;
  setSelectedObsIdx: (i: number) => void;
  activeObservation: M8PlateObservation | null;
  runFrameAlpr: () => Promise<void>;
  activeJob: any;
  jobResult: any;
  runVideoJob: () => Promise<void>;
  cancelVideoJob: () => Promise<void>;
  recomputeWithFrames: (frameIndices: number[]) => Promise<void>;
  saveOperatorReview: (obsId: string, edited: string, note: string, confirmed: boolean) => Promise<void>;
  manualDrawMode: "none" | "bbox" | "corners";
  setManualDrawMode: (m: "none" | "bbox" | "corners") => void;
  exportOpen: boolean;
  setExportOpen: (b: boolean) => void;
  errorMsg: string | null;
  setErrorMsg: (s: string | null) => void;
  refreshModels: () => Promise<void>;
}

const M8WorkbenchContext = createContext<M8ContextValue | null>(null);

export const M8WorkbenchProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [mode, setMode] = useState<WorkspaceMode>("quick");
  const [capabilities, setCapabilities] = useState<any>(null);
  const [modelsInfo, setModelsInfo] = useState<any[]>([]);
  const [assetsInfo, setAssetsInfo] = useState<any>(null);
  const [hardware, setHardware] = useState<any>(null);
  const [samples, setSamples] = useState<Array<{ name: string; path: string; size_bytes: number; folder: string }>>([]);

  const [media, setMedia] = useState<MediaItem | null>(null);
  const [currentFrame, setCurrentFrame] = useState(0);
  const [startFrame, setStartFrame] = useState(0);
  const [endFrame, setEndFrame] = useState(30);
  const [exportFormats, setExportFormats] = useState<string[]>(["h264_mp4"]);
  const [config, setConfig] = useState<M8AnalysisConfig>(DEFAULT_M8_CONFIG);

  const [busy, setBusy] = useState(false);
  const [frameObs, setFrameObs] = useState<M8PlateObservation[]>([]);
  const [activeJob, setActiveJob] = useState<any>(null);
  const [jobResult, setJobResult] = useState<any>(null);
  const [selectedObsIdx, setSelectedObsIdx] = useState(0);
  const [manualDrawMode, setManualDrawMode] = useState<"none" | "bbox" | "corners">("none");
  const [exportOpen, setExportOpen] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const refreshModels = useCallback(async () => {
    const res = await m8Api.models();
    setModelsInfo(res.models || []);
    setAssetsInfo(res.assets || null);
    setHardware(res.hardware || null);
  }, []);

  useEffect(() => {
    (async () => {
      try {
        const [caps, mods, samp] = await Promise.all([m8Api.capabilities(), m8Api.models(), m8Api.listSamples()]);
        setCapabilities(caps);
        setModelsInfo(mods.models || []);
        setAssetsInfo(mods.assets || null);
        setHardware(mods.hardware || null);
        setSamples(samp.samples || []);
      } catch (e: any) {
        setErrorMsg(e?.message || "Failed to initialize M8 ALPR server");
      }
    })();
  }, []);

  const updateConfig = useCallback((patch: Partial<M8AnalysisConfig>) => {
    setConfig((prev) => ({ ...prev, ...patch }));
  }, []);

  const applyPreset = useCallback(
    (pid: string) => {
      const presets: any[] = capabilities?.presets || [];
      const found = presets.find((p) => p.preset_id === pid);
      if (!found) return;
      setConfig((prev) => ({
        ...prev,
        recipe_id: found.preset_id,
        name: found.name,
        detector_id: found.detector_id ?? prev.detector_id,
        detector_runtime: found.detector_runtime ?? prev.detector_runtime,
        ocr_engine: found.ocr_engine ?? prev.ocr_engine,
        use_dual_ocr: found.use_dual_ocr ?? prev.use_dual_ocr,
        enable_rectification: found.enable_rectification ?? prev.enable_rectification,
        force_layout: found.force_layout ?? prev.force_layout,
        restoration_mode: found.restoration_mode ?? prev.restoration_mode,
        enable_multiframe_fusion: found.enable_multiframe_fusion ?? prev.enable_multiframe_fusion,
        enable_grammar: found.enable_grammar ?? prev.enable_grammar,
      }));
    },
    [capabilities]
  );

  const onLoaded = (m: MediaItem) => {
    setMedia(m);
    setCurrentFrame(0);
    setStartFrame(0);
    setEndFrame(Math.min(40, Math.max(0, m.metadata.frame_count - 1)));
    setFrameObs([]);
    setJobResult(null);
    setActiveJob(null);
    setSelectedObsIdx(0);
    setErrorMsg(null);
  };

  const loadSamplePath = useCallback(async (path: string, label?: string) => {
    try {
      const m = await m8Api.registerPath(path, label);
      onLoaded(m);
    } catch (e: any) {
      setErrorMsg(e?.message || "Sample load failed");
    }
  }, []);

  const uploadVideoFile = useCallback(async (file: File) => {
    try {
      const m = await m8Api.uploadMedia(file);
      onLoaded(m);
    } catch (e: any) {
      setErrorMsg(e?.message || "Upload failed");
    }
  }, []);

  const runFrameAlpr = useCallback(async () => {
    if (!media) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await m8Api.analyzeFrame({ media_id: media.media_id, frame_index: currentFrame, config });
      setFrameObs(res.observations || []);
      setJobResult(null);
      setSelectedObsIdx(0);
    } catch (e: any) {
      setErrorMsg(e?.message || "Frame ALPR failed");
    } finally {
      setBusy(false);
    }
  }, [media, currentFrame, config]);

  const runVideoJob = useCallback(async () => {
    if (!media) return;
    setErrorMsg(null);
    setJobResult(null);
    try {
      const sub = await m8Api.submitJob({
        media_id: media.media_id,
        config,
        start_frame: startFrame,
        end_frame: endFrame,
        export_formats: exportFormats,
      });
      setActiveJob(sub);
    } catch (e: any) {
      setErrorMsg(e?.message || "Video ALPR job failed");
    }
  }, [media, config, startFrame, endFrame, exportFormats]);

  const cancelVideoJob = useCallback(async () => {
    if (!activeJob) return;
    const res = await m8Api.cancelJob(activeJob.job_id);
    setActiveJob(res);
  }, [activeJob]);

  useEffect(() => {
    if (!activeJob || !["queued", "running", "cancelling"].includes(activeJob.status)) return;
    const timer = window.setInterval(async () => {
      try {
        const st = await m8Api.jobStatus(activeJob.job_id);
        setActiveJob(st);
        if (st.status === "completed" || st.status === "cancelled") {
          window.clearInterval(timer);
          const full = await m8Api.jobResult(st.job_id);
          setJobResult(full);
          setSelectedObsIdx(0);
        } else if (st.status === "failed") {
          window.clearInterval(timer);
          setErrorMsg(st.error || "ALPR video job failed");
        }
      } catch (e: any) {
        window.clearInterval(timer);
        setErrorMsg(e?.message || "Job poll failed");
      }
    }, 600);
    return () => window.clearInterval(timer);
  }, [activeJob?.job_id, activeJob?.status]);

  const observations: M8PlateObservation[] = jobResult?.observations || frameObs;
  const activeObservation = observations[selectedObsIdx] || observations[0] || null;

  const recomputeWithFrames = useCallback(
    async (frameIndices: number[]) => {
      if (!media || !frameIndices.length) return;
      setBusy(true);
      try {
        const res = await m8Api.recomputeSelection({
          media_id: media.media_id,
          frame_indices: frameIndices,
          bbox_xyxy: activeObservation?.bounding_boxes?.[0] || config.manual_bbox_xyxy || null,
          config,
        });
        if (res.observation) {
          setFrameObs([res.observation]);
          setJobResult(null);
          setSelectedObsIdx(0);
        }
      } catch (e: any) {
        setErrorMsg(e?.message || "Recompute selection failed");
      } finally {
        setBusy(false);
      }
    },
    [media, activeObservation, config]
  );

  const saveOperatorReview = useCallback(
    async (obsId: string, edited: string, note: string, confirmed: boolean) => {
      if (activeJob && jobResult) {
        const res = await m8Api.saveReview(activeJob.job_id, {
          plate_observation_id: obsId,
          edited_text: edited || null,
          review_note: note || null,
          human_confirmed: confirmed,
        });
        if (res.observation) {
          setJobResult((prev: any) => ({
            ...prev,
            observations: prev.observations.map((o: any) => (o.plate_observation_id === obsId ? res.observation : o)),
          }));
        }
      } else {
        setFrameObs((prev) =>
          prev.map((o) =>
            o.plate_observation_id === obsId
              ? {
                  ...o,
                  operator_review: {
                    human_confirmed: confirmed,
                    edited_text: edited || null,
                    review_note: note || null,
                    reviewer_id: "operator",
                    timestamp_utc: new Date().toISOString(),
                  },
                }
              : o
          )
        );
      }
    },
    [activeJob, jobResult]
  );

  return (
    <M8WorkbenchContext.Provider
      value={{
        mode,
        setMode,
        capabilities,
        modelsInfo,
        assetsInfo,
        hardware,
        samples,
        media,
        currentFrame,
        setCurrentFrame,
        startFrame,
        setStartFrame,
        endFrame,
        setEndFrame,
        exportFormats,
        setExportFormats,
        config,
        updateConfig,
        applyPreset,
        loadSamplePath,
        uploadVideoFile,
        busy,
        observations,
        selectedObsIdx,
        setSelectedObsIdx,
        activeObservation,
        runFrameAlpr,
        activeJob,
        jobResult,
        runVideoJob,
        cancelVideoJob,
        recomputeWithFrames,
        saveOperatorReview,
        manualDrawMode,
        setManualDrawMode,
        exportOpen,
        setExportOpen,
        errorMsg,
        setErrorMsg,
        refreshModels,
      }}
    >
      {children}
    </M8WorkbenchContext.Provider>
  );
};

export function useM8() {
  const ctx = useContext(M8WorkbenchContext);
  if (!ctx) throw new Error("useM8 must be used within M8WorkbenchProvider");
  return ctx;
}
