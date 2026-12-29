import React, { createContext, useContext, useEffect, useState, useCallback } from "react";
import { m7Api } from "../api/client";
import {
  DetectionRecord,
  FlowVectorRecord,
  JobSummary,
  M7AnalysisConfig,
  MediaItem,
  MotionRegionRecord,
  RegionEventRecord,
  TrackRecord,
  WorkspaceMode,
} from "../types/m7";

export const DEFAULT_CONFIG: M7AnalysisConfig = {
  recipe_id: "quick_vehicles_people",
  name: "Vehicles & People (Fast CPU Default)",
  model_id: "yolox_s",
  runtime: "onnxruntime",
  device: "cpu",
  cpu_threads: 8,
  enable_detection: true,
  enable_segmentation: false,
  seg_model_id: "rtmdet_ins_tiny",
  conf_threshold: 0.30,
  nms_iou_threshold: 0.45,
  input_size: 640,
  target_group: "vehicles_and_people",
  custom_classes: [],
  enable_tiling: false,
  tile_size: 640,
  tile_overlap: 128,
  multi_scale: false,
  tracker_type: "bytetrack",
  track_high_thresh: 0.45,
  track_low_thresh: 0.12,
  track_max_lost: 12,
  track_iou_thresh: 0.28,
  relink_enabled: true,
  motion_method: "none",
  motion_sensitivity: 0.35,
  motion_min_area: 250,
  flow_method: "lucas_kanade",
  sample_stride: 1,
  top_k_best_frames: 10,
  min_best_frame_height_px: 20,
  dedup_iou_threshold: 0.92,
  regions: [],
  counting_lines: [],
  source_artifact_tier: "evidentiary",
};

interface M7ContextValue {
  mode: WorkspaceMode;
  setMode: (m: WorkspaceMode) => void;
  capabilities: any;
  modelsInfo: any[];
  hardware: any;
  samples: Array<{ name: string; path: string; size_bytes: number; folder: string }>;
  media: MediaItem | null;
  comparisonMedia: MediaItem | null;
  setComparisonMedia: (m: MediaItem | null) => void;
  currentFrame: number;
  setCurrentFrame: (f: number) => void;
  startFrame: number;
  setStartFrame: (f: number) => void;
  endFrame: number;
  setEndFrame: (f: number) => void;
  exportFormats: string[];
  setExportFormats: (fmts: string[]) => void;
  config: M7AnalysisConfig;
  updateConfig: (patch: Partial<M7AnalysisConfig>) => void;
  applyPreset: (presetId: string) => void;
  loadSamplePath: (path: string, label?: string) => Promise<void>;
  uploadVideoFile: (file: File) => Promise<void>;
  loadComparisonSamplePath: (path: string, label?: string) => Promise<void>;
  previewBusy: boolean;
  previewDetections: DetectionRecord[];
  previewMotion: MotionRegionRecord[];
  previewTelemetry: any;
  previewComparison: any;
  runFramePreview: (frameIdx?: number) => Promise<void>;
  activeJob: JobSummary | null;
  jobResult: any;
  tracks: TrackRecord[];
  events: RegionEventRecord[];
  selectedTrackId: number | null;
  setSelectedTrackId: (id: number | null) => void;
  runVideoJob: () => Promise<void>;
  cancelVideoJob: () => Promise<void>;
  drawTool: "none" | "polygon" | "line";
  setDrawTool: (t: "none" | "polygon" | "line") => void;
  showOverlays: { boxes: boolean; masks: boolean; tracks: boolean; motion: boolean; flow: boolean; regions: boolean; predicted: boolean };
  setShowOverlays: React.Dispatch<React.SetStateAction<{ boxes: boolean; masks: boolean; tracks: boolean; motion: boolean; flow: boolean; regions: boolean; predicted: boolean }>>;
  exportOpen: boolean;
  setExportOpen: (b: boolean) => void;
  errorMsg: string | null;
  setErrorMsg: (s: string | null) => void;
  refreshModels: () => Promise<void>;
}

const M7WorkbenchContext = createContext<M7ContextValue | null>(null);

export const M7WorkbenchProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [mode, setMode] = useState<WorkspaceMode>("quick");
  const [capabilities, setCapabilities] = useState<any>(null);
  const [modelsInfo, setModelsInfo] = useState<any[]>([]);
  const [hardware, setHardware] = useState<any>(null);
  const [samples, setSamples] = useState<Array<{ name: string; path: string; size_bytes: number; folder: string }>>([]);

  const [media, setMedia] = useState<MediaItem | null>(null);
  const [comparisonMedia, setComparisonMedia] = useState<MediaItem | null>(null);
  const [currentFrame, setCurrentFrame] = useState<number>(0);
  const [startFrame, setStartFrame] = useState<number>(0);
  const [endFrame, setEndFrame] = useState<number>(90);
  const [exportFormats, setExportFormats] = useState<string[]>(["h264_mp4"]);
  const [config, setConfig] = useState<M7AnalysisConfig>(DEFAULT_CONFIG);

  const [previewBusy, setPreviewBusy] = useState(false);
  const [previewDetections, setPreviewDetections] = useState<DetectionRecord[]>([]);
  const [previewMotion, setPreviewMotion] = useState<MotionRegionRecord[]>([]);
  const [previewTelemetry, setPreviewTelemetry] = useState<any>(null);
  const [previewComparison, setPreviewComparison] = useState<any>(null);

  const [activeJob, setActiveJob] = useState<JobSummary | null>(null);
  const [jobResult, setJobResult] = useState<any>(null);
  const [tracks, setTracks] = useState<TrackRecord[]>([]);
  const [events, setEvents] = useState<RegionEventRecord[]>([]);
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null);

  const [drawTool, setDrawTool] = useState<"none" | "polygon" | "line">("none");
  const [showOverlays, setShowOverlays] = useState({
    boxes: true,
    masks: true,
    tracks: true,
    motion: true,
    flow: true,
    regions: true,
    predicted: true,
  });
  const [exportOpen, setExportOpen] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const refreshModels = useCallback(async () => {
    const res = await m7Api.models();
    setModelsInfo(res.models || []);
    setHardware(res.hardware || null);
  }, []);

  useEffect(() => {
    (async () => {
      try {
        const [caps, mods, samp] = await Promise.all([m7Api.capabilities(), m7Api.models(), m7Api.listSamples()]);
        setCapabilities(caps);
        setModelsInfo(mods.models || []);
        setHardware(mods.hardware || null);
        setSamples(samp.samples || []);
      } catch (e: any) {
        setErrorMsg(e?.message || "Failed to initialize M7 backend");
      }
    })();
  }, []);

  const updateConfig = useCallback((patch: Partial<M7AnalysisConfig>) => {
    setConfig((prev) => ({ ...prev, ...patch }));
  }, []);

  const applyPreset = useCallback(
    (presetId: string) => {
      const presets: any[] = capabilities?.presets || [];
      const found = presets.find((p) => p.preset_id === presetId);
      if (!found) return;
      setConfig((prev) => ({
        ...prev,
        recipe_id: found.preset_id,
        name: found.name,
        model_id: found.model_id ?? prev.model_id,
        runtime: found.runtime ?? prev.runtime,
        device: found.device ?? prev.device,
        conf_threshold: found.conf_threshold ?? prev.conf_threshold,
        nms_iou_threshold: found.nms_iou_threshold ?? prev.nms_iou_threshold,
        input_size: found.input_size ?? prev.input_size,
        target_group: found.target_group ?? prev.target_group,
        enable_detection: found.enable_detection !== undefined ? found.enable_detection : true,
        enable_segmentation: Boolean(found.enable_segmentation),
        enable_tiling: Boolean(found.enable_tiling),
        tile_size: found.tile_size ?? prev.tile_size,
        tile_overlap: found.tile_overlap ?? prev.tile_overlap,
        tracker_type: found.tracker_type ?? prev.tracker_type,
        motion_method: found.motion_method ?? prev.motion_method,
        flow_method: found.flow_method ?? prev.flow_method,
      }));
    },
    [capabilities]
  );

  const onMediaLoaded = (m: MediaItem) => {
    setMedia(m);
    setCurrentFrame(Math.min(120, Math.max(0, m.metadata.frame_count - 1)));
    setStartFrame(0);
    setEndFrame(Math.min(150, Math.max(0, m.metadata.frame_count - 1)));
    setPreviewDetections([]);
    setPreviewMotion([]);
    setPreviewComparison(null);
    setJobResult(null);
    setActiveJob(null);
    setTracks([]);
    setEvents([]);
    setSelectedTrackId(null);
    setErrorMsg(null);
  };

  const loadSamplePath = useCallback(async (path: string, label?: string) => {
    try {
      setErrorMsg(null);
      const m = await m7Api.registerPath(path, label);
      onMediaLoaded(m);
    } catch (e: any) {
      setErrorMsg(e?.message || "Failed to load sample");
    }
  }, []);

  const loadComparisonSamplePath = useCallback(async (path: string, label?: string) => {
    try {
      setErrorMsg(null);
      const m = await m7Api.registerPath(path, label);
      setComparisonMedia(m);
    } catch (e: any) {
      setErrorMsg(e?.message || "Failed to load comparison source");
    }
  }, []);

  const uploadVideoFile = useCallback(async (file: File) => {
    try {
      setErrorMsg(null);
      const m = await m7Api.uploadMedia(file);
      onMediaLoaded(m);
    } catch (e: any) {
      setErrorMsg(e?.message || "Upload failed");
    }
  }, []);

  const runFramePreview = useCallback(
    async (frameOverride?: number) => {
      if (!media) return;
      const fidx = frameOverride !== undefined ? frameOverride : currentFrame;
      setPreviewBusy(true);
      setErrorMsg(null);
      try {
        const res = await m7Api.analyzeFrame({
          media_id: media.media_id,
          frame_index: fidx,
          config,
          comparison_media_id: comparisonMedia?.media_id || null,
          comparison_frame_index: fidx,
          enhanced_is_lead: true,
        });
        setPreviewDetections(res.detections || []);
        setPreviewMotion(res.motion_regions || []);
        setPreviewTelemetry(res.telemetry || null);
        setPreviewComparison(res.comparison || null);
      } catch (e: any) {
        setErrorMsg(e?.message || "Frame inference failed");
      } finally {
        setPreviewBusy(false);
      }
    },
    [media, currentFrame, config, comparisonMedia]
  );

  const runVideoJob = useCallback(async () => {
    if (!media) return;
    setErrorMsg(null);
    setJobResult(null);
    try {
      const sub = await m7Api.submitJob({
        media_id: media.media_id,
        config,
        start_frame: startFrame,
        end_frame: endFrame,
        export_formats: exportFormats,
      });
      setActiveJob(sub);
    } catch (e: any) {
      setErrorMsg(e?.message || "Job submission failed");
    }
  }, [media, config, startFrame, endFrame, exportFormats]);

  const cancelVideoJob = useCallback(async () => {
    if (!activeJob) return;
    try {
      const res = await m7Api.cancelJob(activeJob.job_id);
      setActiveJob(res);
    } catch (e: any) {
      setErrorMsg(e?.message || "Cancel failed");
    }
  }, [activeJob]);

  useEffect(() => {
    if (!activeJob) return;
    if (!["queued", "running", "cancelling"].includes(activeJob.status)) return;
    const timer = window.setInterval(async () => {
      try {
        const st = await m7Api.jobStatus(activeJob.job_id);
        setActiveJob(st);
        if (st.status === "completed" || st.status === "cancelled") {
          window.clearInterval(timer);
          const full = await m7Api.jobResult(st.job_id);
          setJobResult(full);
          setTracks(full.tracks || []);
          setEvents(full.events?.events || []);
          if (full.tracks?.length) {
            setSelectedTrackId(full.tracks[0].track_id);
          }
        } else if (st.status === "failed") {
          window.clearInterval(timer);
          setErrorMsg(st.error || "Video processing job failed");
        }
      } catch (e: any) {
        window.clearInterval(timer);
        setErrorMsg(e?.message || "Polling failed");
      }
    }, 600);
    return () => window.clearInterval(timer);
  }, [activeJob?.job_id, activeJob?.status]);

  return (
    <M7WorkbenchContext.Provider
      value={{
        mode,
        setMode,
        capabilities,
        modelsInfo,
        hardware,
        samples,
        media,
        comparisonMedia,
        setComparisonMedia,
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
        loadComparisonSamplePath,
        previewBusy,
        previewDetections,
        previewMotion,
        previewTelemetry,
        previewComparison,
        runFramePreview,
        activeJob,
        jobResult,
        tracks,
        events,
        selectedTrackId,
        setSelectedTrackId,
        runVideoJob,
        cancelVideoJob,
        drawTool,
        setDrawTool,
        showOverlays,
        setShowOverlays,
        exportOpen,
        setExportOpen,
        errorMsg,
        setErrorMsg,
        refreshModels,
      }}
    >
      {children}
    </M7WorkbenchContext.Provider>
  );
};

export function useM7() {
  const ctx = useContext(M7WorkbenchContext);
  if (!ctx) throw new Error("useM7 must be used within M7WorkbenchProvider");
  return ctx;
}
