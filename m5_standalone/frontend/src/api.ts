import type {
  AnalysisResponse,
  JobRecord,
  ModelSpecInfo,
  OperationCatalogEntry,
  PipelineRecipe,
  PreviewResponse,
  VideoRecord,
} from "./types";

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (err?.detail) msg = String(err.detail);
    } catch {
      msg = await res.text();
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => reqJson<{ status: string; hardware: Record<string, any>; operation_count: number }>("/api/health"),
  operations: () => reqJson<{ operations: OperationCatalogEntry[] }>("/api/operations"),
  presets: () => reqJson<{ presets: PipelineRecipe[] }>("/api/presets"),
  savePreset: (preset: PipelineRecipe) =>
    reqJson<{ saved: PipelineRecipe }>("/api/presets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(preset),
    }),
  models: () =>
    reqJson<{ models: ModelSpecInfo[]; loaded: any[]; hardware: Record<string, any> }>("/api/models"),
  verifyModel: (modelId: string) => reqJson<any>(`/api/models/${modelId}/verify`, { method: "POST" }),
  loadModel: (modelId: string, runtime?: string, device?: string) =>
    reqJson<any>(`/api/models/${modelId}/load`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ runtime: runtime || null, device: device || null }),
    }),
  unloadModel: (modelId: string) => reqJson<any>(`/api/models/${modelId}/unload`, { method: "POST" }),
  configureEngine: (cfg: { max_loaded_models?: number; cpu_threads?: number }) =>
    reqJson<{ hardware: Record<string, any> }>("/api/engine/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cfg),
    }),
  samples: () => reqJson<{ samples: { name: string; path: string; size_bytes: number; group: string }[] }>("/api/videos/samples"),
  openLocalVideo: (path: string) =>
    reqJson<VideoRecord>("/api/videos/open-local", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
    }),
  uploadVideo: async (file: File): Promise<VideoRecord> => {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/videos/upload", { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: `Upload HTTP ${res.status}` }));
      throw new Error(err.detail || "Upload failed");
    }
    return res.json();
  },
  analyzeVideo: (videoId: string, maxSamples = 10, allowAiRecommendation = true) =>
    reqJson<AnalysisResponse>(`/api/videos/${videoId}/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ max_samples: maxSamples, allow_ai_recommendation: allowAiRecommendation }),
    }),
  previewFrame: (videoId: string, frameIndex: number, recipe: PipelineRecipe, roi: [number, number, number, number] | null) =>
    reqJson<PreviewResponse>(`/api/videos/${videoId}/preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frame_index: frameIndex, roi, recipe }),
    }),
  createJob: (payload: {
    video_id: string;
    mode: string;
    start_frame: number;
    end_frame: number | null;
    export_formats: string[];
    export_png_frames: boolean;
    recipe: PipelineRecipe;
  }) =>
    reqJson<JobRecord>("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  listJobs: () => reqJson<{ jobs: JobRecord[] }>("/api/jobs"),
  getJob: (jobId: string) => reqJson<JobRecord>(`/api/jobs/${jobId}`),
  cancelJob: (jobId: string) => reqJson<any>(`/api/jobs/${jobId}/cancel`, { method: "POST" }),
  getJobManifest: (jobId: string) => reqJson<any>(`/api/jobs/${jobId}/manifest`),
};
