import type {
  BlurEstimateResponse,
  JobItem,
  MultiFrameInspectResponse,
  OpenMediaResponse,
  PSFResponse,
  PipelineStep,
  PreviewResponse,
  ROIBox,
} from './types';

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const d = await res.json();
      msg = d.detail || JSON.stringify(d);
    } catch {
      msg = await res.text();
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => fetchJson<Record<string, unknown>>('/api/health'),
  samples: () => fetchJson<{ samples: Array<{ group: string; name: string; path: string; size_bytes: number; ext: string }> }>('/api/samples'),
  operations: () => fetchJson<{ operations: any[]; presets: any[]; categories: Array<{ id: string; label: string }> }>('/api/operations'),
  models: () => fetchJson<{ models: any[]; loaded: any[] }>('/api/models'),
  modelAction: (modelId: string, action: string, runtime = 'auto', device = 'cpu') =>
    fetchJson<{ result: Record<string, unknown> }>(`/api/models/${modelId}/action`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, runtime, device }),
    }),
  openLocal: (path: string) =>
    fetchJson<OpenMediaResponse>('/api/media/open', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path }),
    }),
  uploadFile: async (file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    return fetchJson<OpenMediaResponse>('/api/media/upload', { method: 'POST', body: fd });
  },
  makeProxy: (mediaId: string) => fetchJson<Record<string, unknown>>(`/api/media/${mediaId}/proxy`, { method: 'POST' }),
  analyze: (mediaId: string, frameIndex: number | null, allowAi = true) =>
    fetchJson<Record<string, unknown>>('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ media_id: mediaId, frame_index: frameIndex, max_samples: 8, allow_ai: allowAi }),
    }),
  blurEstimate: (mediaId: string, frameIndex: number, roi: ROIBox | null, searchConsistency = false) =>
    fetchJson<BlurEstimateResponse>('/api/blur/estimate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ media_id: mediaId, frame_index: frameIndex, roi, search_consistency: searchConsistency }),
    }),
  psfVisualize: (params: {
    blur_type: string;
    kernel_size: number;
    sigma: number;
    defocus_radius: number;
    motion_length: number;
    motion_angle_deg: number;
  }) =>
    fetchJson<PSFResponse>('/api/psf/visualize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    }),
  previewFrame: (payload: {
    media_id: string;
    frame_index: number;
    roi: ROIBox | null;
    steps: PipelineStep[];
    watermark_lead_outputs: boolean;
    apply_consistency_gate: boolean;
  }) =>
    fetchJson<PreviewResponse>('/api/preview/frame', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  multiframeInspect: (payload: Record<string, unknown>) =>
    fetchJson<MultiFrameInspectResponse>('/api/multiframe/inspect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  submitJob: (payload: Record<string, unknown>) =>
    fetchJson<{ job_id: string; status: string }>('/api/jobs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  listJobs: () => fetchJson<{ jobs: JobItem[] }>('/api/jobs'),
  getJob: (jobId: string) => fetchJson<JobItem>(`/api/jobs/${jobId}`),
  cancelJob: (jobId: string) => fetchJson<{ job_id: string; cancel_requested: boolean }>(`/api/jobs/${jobId}/cancel`, { method: 'POST' }),
};
