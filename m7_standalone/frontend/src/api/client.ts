import { M7AnalysisConfig, MediaItem, JobSummary } from "../types/m7";

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${res.status} ${res.statusText}: ${txt}`);
  }
  return (await res.json()) as T;
}

export const m7Api = {
  health: () => reqJson<any>("/api/health"),
  capabilities: () => reqJson<any>("/api/capabilities"),
  models: () => reqJson<any>("/api/models"),
  verifyModels: () => reqJson<any>("/api/models/verify", { method: "POST" }),
  listSamples: () => reqJson<{ samples: Array<{ name: string; path: string; size_bytes: number; folder: string }> }>("/api/media/samples"),
  registerPath: (path: string, label?: string) =>
    reqJson<MediaItem>("/api/media/register-path", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path, label }),
    }),
  uploadMedia: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return reqJson<MediaItem>("/api/media/upload", { method: "POST", body: fd });
  },
  frameImageUrl: (mediaId: string, frameIndex: number) => `/api/media/${mediaId}/frame/${frameIndex}?format=png`,
  analyzeFrame: (payload: {
    media_id: string;
    frame_index: number;
    config: M7AnalysisConfig;
    comparison_media_id?: string | null;
    comparison_frame_index?: number | null;
    enhanced_is_lead?: boolean;
  }) =>
    reqJson<any>("/api/analyze/frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  submitJob: (payload: {
    media_id: string;
    config: M7AnalysisConfig;
    start_frame: number;
    end_frame: number | null;
    export_formats: string[];
  }) =>
    reqJson<JobSummary>("/api/jobs/submit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  jobStatus: (jobId: string) => reqJson<JobSummary>(`/api/jobs/${jobId}`),
  cancelJob: (jobId: string) => reqJson<JobSummary>(`/api/jobs/${jobId}/cancel`, { method: "POST" }),
  jobResult: (jobId: string) => reqJson<any>(`/api/jobs/${jobId}/result?include_frames=true`),
  jobFrameOverlay: (jobId: string, frameIndex: number) => reqJson<any>(`/api/jobs/${jobId}/frame/${frameIndex}`),
  evaluateMetrics: (payload: { mode: string; predictions: any[]; ground_truth: any[]; iou_threshold: number }) =>
    reqJson<any>("/api/evaluate/metrics", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  artifactUrl: (jobId: string, fullPath: string) => {
    const base = fullPath.split(/[\\/]/).pop() || fullPath;
    return `/api/jobs/${jobId}/artifacts/${encodeURIComponent(base)}`;
  },
};
