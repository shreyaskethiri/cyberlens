import { M8AnalysisConfig, MediaItem } from "../types/m8";

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${res.status} ${res.statusText}: ${txt}`);
  }
  return (await res.json()) as T;
}

export const m8Api = {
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
  frameImageUrl: (mediaId: string, frameIndex: number) => `/api/media/${mediaId}/frame/${frameIndex}`,
  analyzeFrame: (payload: { media_id: string; frame_index: number; config: M8AnalysisConfig }) =>
    reqJson<any>("/api/analyze/frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  recomputeSelection: (payload: { media_id: string; frame_indices: number[]; bbox_xyxy?: number[] | null; config: M8AnalysisConfig }) =>
    reqJson<any>("/api/analyze/recompute-selection", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  submitJob: (payload: { media_id: string; config: M8AnalysisConfig; start_frame: number; end_frame: number | null; export_formats: string[] }) =>
    reqJson<any>("/api/jobs/submit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  jobStatus: (jobId: string) => reqJson<any>(`/api/jobs/${jobId}`),
  cancelJob: (jobId: string) => reqJson<any>(`/api/jobs/${jobId}/cancel`, { method: "POST" }),
  jobResult: (jobId: string) => reqJson<any>(`/api/jobs/${jobId}/result`),
  saveReview: (jobId: string, payload: { plate_observation_id: string; edited_text?: string | null; review_note?: string | null; human_confirmed: boolean }) =>
    reqJson<any>(`/api/jobs/${jobId}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  evaluateMetrics: (payload: { predictions: any[]; ground_truth: any[]; det_iou_threshold: number }) =>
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
