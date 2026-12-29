import {
  M9AnalysisConfig,
  M9FaceObservation,
  M9JobRecord,
  M9PresetItem,
  M9RegisteredVideo,
  M9SampleItem,
} from "../types/m9";

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  if (!resp.ok) {
    let msg = `${resp.status} ${resp.statusText}`;
    try {
      const body = await resp.json();
      if (body?.detail) msg = String(body.detail);
    } catch {
      /* noop */
    }
    throw new Error(msg);
  }
  return resp.json() as Promise<T>;
}

export const m9Api = {
  health: () => reqJson<Record<string, unknown>>("/api/health"),

  presets: () =>
    reqJson<{
      presets: M9PresetItem[];
      general_neural_models: Array<{
        op_id: string;
        display_name: string;
        trained_degradation: string;
        native_scale: number;
        notes: string;
      }>;
    }>("/api/presets"),

  models: (checkHash = false) => reqJson<Record<string, unknown>>(`/api/models?check_hash=${checkHash}`),

  unloadModels: (modelId?: string) =>
    reqJson<Record<string, unknown>>(
      modelId ? `/api/models/unload?model_id=${encodeURIComponent(modelId)}` : "/api/models/unload",
      { method: "POST" }
    ),

  samples: () => reqJson<{ samples: M9SampleItem[] }>("/api/samples"),

  loadSample: (sampleId: string) =>
    reqJson<M9RegisteredVideo>(`/api/samples/${encodeURIComponent(sampleId)}/load`, { method: "POST" }),

  importVideo: async (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return reqJson<M9RegisteredVideo>("/api/video/import", { method: "POST", body: fd });
  },

  detectFrame: (payload: {
    video_id: string;
    frame_index: number;
    detector_id: string;
    detector_runtime: string;
    detector_conf: number;
    roi_box_xyxy: [number, number, number, number] | null;
    manual_bbox_xyxy: [number, number, number, number] | null;
    enable_m7_person_zoom: boolean;
  }) =>
    reqJson<{
      video_id: string;
      frame_index: number;
      detections: Array<{ detection: M9FaceObservation["detection"]; quality: M9FaceObservation["quality"] | null }>;
    }>("/api/video/detect-frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  restoreFrame: (video_id: string, frame_index: number, config: M9AnalysisConfig) =>
    reqJson<{ video_id: string; frame_index: number; observations: M9FaceObservation[] }>("/api/face/restore-frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id, frame_index, config }),
    }),

  multiframeBurst: (video_id: string, frame_indices: number[], config: M9AnalysisConfig) =>
    reqJson<{ video_id: string; observations: M9FaceObservation[]; warning?: string }>("/api/face/multiframe-burst", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id, frame_indices, config }),
    }),

  submitJob: (video_id: string, config: M9AnalysisConfig, export_formats: string[] = ["h264_mp4"]) =>
    reqJson<M9JobRecord>("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id, config, export_formats }),
    }),

  getJob: (jobId: string) => reqJson<M9JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}`),

  cancelJob: (jobId: string) => reqJson<Record<string, unknown>>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" }),

  confirmContinuity: (
    jobId: string,
    payload: { observation_id: string; confirmed: boolean; rejected_frame_indices: number[]; note: string }
  ) =>
    reqJson<Record<string, unknown>>(`/api/jobs/${encodeURIComponent(jobId)}/confirm-continuity`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  artifactUrl: (jobId: string, idx: number) => `/api/jobs/${encodeURIComponent(jobId)}/artifact/${idx}`,
};
