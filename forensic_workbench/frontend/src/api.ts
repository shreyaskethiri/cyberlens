const API_BASE = '/api/workbench';

const _cache = new Map<string, Promise<any>>();

function cachedReq<T>(key: string, loader: () => Promise<T>): Promise<T> {
  if (!_cache.has(key)) {
    const p = loader().catch((err) => {
      _cache.delete(key);
      throw err;
    });
    _cache.set(key, p);
  }
  return _cache.get(key) as Promise<T>;
}

function invalidateCache(prefix: string) {
  for (const k of Array.from(_cache.keys())) {
    if (k.startsWith(prefix)) _cache.delete(k);
  }
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  });
  const text = await res.text();
  let data: any = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    throw new Error(data?.detail || `HTTP ${res.status}`);
  }
  return data as T;
}

export const workbenchApi = {
  health: () => req<any>('/health'),
  overview: () => req<any>('/overview'),
  state: () => req<any>('/state'),
  getContext: () => req<any>('/context'),
  updateContext: (patch: Record<string, any>) =>
    req<any>('/context', { method: 'POST', body: JSON.stringify(patch) }),
  savePreferences: (prefs: Record<string, any>) =>
    req<any>('/preferences', { method: 'POST', body: JSON.stringify(prefs) }),
  createSession: (session_name: string, case_label?: string, notes?: string) =>
    req<any>('/sessions', { method: 'POST', body: JSON.stringify({ session_name, case_label, notes }) }),
  specimens: () => cachedReq('specimens', () => req<any>('/specimens')),
  importVideo: (session_id: string, file_path: string, provenance_label?: string) =>
    req<any>('/evidence/import', { method: 'POST', body: JSON.stringify({ session_id, file_path, provenance_label }) }),
  uploadVideo: (session_id: string, file: File, onProgress?: (pct: number) => void): Promise<any> =>
    new Promise((resolve, reject) => {
      const fd = new FormData();
      fd.append('session_id', session_id);
      fd.append('file', file);
      const xhr = new XMLHttpRequest();
      xhr.open('POST', `${API_BASE}/evidence/upload`);
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && onProgress) {
          onProgress(Math.min(99, Math.round((ev.loaded / ev.total) * 100)));
        }
      };
      xhr.onload = () => {
        const text = xhr.responseText || '';
        let data: any = {};
        try {
          data = text ? JSON.parse(text) : {};
        } catch {
          data = { detail: text };
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          onProgress?.(100);
          resolve(data);
        } else {
          reject(new Error(data?.detail || `HTTP ${xhr.status}`));
        }
      };
      xhr.onerror = () => reject(new Error('Network error while uploading file'));
      xhr.send(fd);
    }),
  generateSynthetic: (session_id: string, scenario: string, num_frames = 24, fps = 25) =>
    req<any>('/evidence/generate-synthetic', { method: 'POST', body: JSON.stringify({ session_id, scenario, num_frames, fps }) }),
  selectEvidence: (session_id: string, evidence_id: string) =>
    req<any>(`/sessions/${session_id}/select/${evidence_id}`, { method: 'POST' }),
  extractFrame: (session_id: string, evidence_id: string, frame_index: number) =>
    req<any>(`/evidence/${session_id}/${evidence_id}/frame/${frame_index}`),
  resultFrame: (resultId: string, frameIndex: number) =>
    req<any>(`/results/${resultId}/frame/${frameIndex}`),
  pixelDiff: (image_a_url: string, image_b_url: string, amplify = 4.0) =>
    req<any>('/tools/pixel-diff', { method: 'POST', body: JSON.stringify({ image_a_url, image_b_url, amplify }) }),
  exportSnapshot: (session_id: string, evidence_id: string, source_image_url: string, label: string, frame_index?: number) =>
    req<any>('/tools/export-snapshot', { method: 'POST', body: JSON.stringify({ session_id, evidence_id, source_image_url, label, frame_index }) }),
  listAnnotations: (session_id?: string, evidence_id?: string) => {
    const q = new URLSearchParams();
    if (session_id) q.set('session_id', session_id);
    if (evidence_id) q.set('evidence_id', evidence_id);
    const qs = q.toString();
    return req<any>(`/annotations${qs ? `?${qs}` : ''}`);
  },
  addAnnotation: (session_id: string, evidence_id: string, frame_index: number, note: string, author = 'Lab Analyst') =>
    req<any>('/annotations', { method: 'POST', body: JSON.stringify({ session_id, evidence_id, frame_index, note, author }) }),
  deleteAnnotation: (annotation_id: string) =>
    req<any>(`/annotations/${encodeURIComponent(annotation_id)}`, { method: 'DELETE' }),
  sessionSummary: (session_id: string) =>
    req<any>(`/sessions/${encodeURIComponent(session_id)}/summary`),
  exportSessionSummaryUrl: (session_id: string, fmt: 'json' | 'html' | 'md') =>
    `${API_BASE}/sessions/${encodeURIComponent(session_id)}/export-summary?fmt=${encodeURIComponent(fmt)}`,

  // Persistent Jobs, Result Reuse & Config Fingerprint Verification
  operationCatalog: () => cachedReq('opCatalog', () => req<any>('/operations')),
  submitJob: (payload: {
    session_id: string;
    evidence_id: string;
    operation: string;
    params: Record<string, any>;
    scope_mode?: string | null;
    input_artifact_id?: string | null;
    selected_track?: string | null;
    force_reprocess?: boolean;
  }) => req<any>('/jobs/submit', { method: 'POST', body: JSON.stringify(payload) }),
  listJobs: (params?: { session_id?: string; evidence_id?: string; status?: string; limit?: number }) => {
    const q = new URLSearchParams();
    if (params?.session_id) q.set('session_id', params.session_id);
    if (params?.evidence_id) q.set('evidence_id', params.evidence_id);
    if (params?.status) q.set('status', params.status);
    if (params?.limit) q.set('limit', String(params.limit));
    const qs = q.toString();
    return req<any>(`/jobs${qs ? `?${qs}` : ''}`);
  },
  getJob: (jobId: string, includeResult = true) =>
    req<any>(`/jobs/${jobId}?include_result=${includeResult ? 'true' : 'false'}`),
  cancelJob: (jobId: string) =>
    req<any>(`/jobs/${jobId}/cancel`, { method: 'POST' }),
  retryJob: (jobId: string) =>
    req<any>(`/jobs/${jobId}/retry`, { method: 'POST' }),
  checkConfig: (payload: {
    session_id: string;
    evidence_id: string;
    operation: string;
    params: Record<string, any>;
    scope_mode?: string | null;
    input_artifact_id?: string | null;
    selected_track?: string | null;
  }) => req<any>('/results/check-config', { method: 'POST', body: JSON.stringify(payload) }),
  listResults: (params?: { session_id?: string; evidence_id?: string; operation?: string; verify_disk?: boolean }) => {
    const q = new URLSearchParams();
    if (params?.session_id) q.set('session_id', params.session_id);
    if (params?.evidence_id) q.set('evidence_id', params.evidence_id);
    if (params?.operation) q.set('operation', params.operation);
    if (params?.verify_disk !== undefined) q.set('verify_disk', params.verify_disk ? 'true' : 'false');
    const qs = q.toString();
    return req<any>(`/results${qs ? `?${qs}` : ''}`);
  },
  getResult: (resultId: string, verifyDisk = true) =>
    req<any>(`/results/${resultId}?verify_disk=${verifyDisk ? 'true' : 'false'}`),
  verifyResult: (resultId: string) => req<any>(`/results/${resultId}/verify`),
  evidenceStatusSummary: (sessionId: string, evidenceId: string) =>
    req<any>(`/evidence/${sessionId}/${evidenceId}/status-summary`),

  // Legacy M0–M9 endpoints kept compatible
  m0Environment: () => req<any>('/m0/environment'),
  m1Analyze: (session_id: string, evidence_id: string, run_disposable_intake: boolean) =>
    req<any>('/m1/analyze', { method: 'POST', body: JSON.stringify({ session_id, evidence_id, run_disposable_intake }) }),
  m2VerifyBundle: (payload: Record<string, any>) =>
    req<any>('/m2/verify-bundle', { method: 'POST', body: JSON.stringify(payload) }),
  m3Operations: () => cachedReq('m3Operations', () => req<any>('/m3/operations')),
  m3Execute: (payload: Record<string, any>) =>
    req<any>('/m3/execute', { method: 'POST', body: JSON.stringify(payload) }),
  m3Pipeline: (payload: Record<string, any>) =>
    req<any>('/m3/pipeline', { method: 'POST', body: JSON.stringify(payload) }),
  m4Roadmap: () => cachedReq('m4Roadmap', () => req<any>('/m4/roadmap')),
  m4P1Transform: (payload: Record<string, any>) =>
    req<any>('/m4/p1/transform', { method: 'POST', body: JSON.stringify(payload) }),
  m4P2Register: (payload: Record<string, any>) =>
    req<any>('/m4/p2/register', { method: 'POST', body: JSON.stringify(payload) }),
  m4P3Songdo: () => req<any>('/m4/p3/songdo'),
  m4P4Evaluate: (payload: Record<string, any>) =>
    req<any>('/m4/p4/evaluate', { method: 'POST', body: JSON.stringify(payload) }),
  m4P5Temporal: (payload: Record<string, any>) =>
    req<any>('/m4/p5/temporal', { method: 'POST', body: JSON.stringify(payload) }),
  m4P6Stabilize: (payload: Record<string, any>) =>
    req<any>('/m4/p6/stabilize', { method: 'POST', body: JSON.stringify(payload) }),
  m4FullVideoStart: (payload: Record<string, any>) =>
    req<any>('/m4/full-video/jobs', { method: 'POST', body: JSON.stringify(payload) }),
  m4FullVideoStatus: (jobId: string) => req<any>(`/m4/full-video/jobs/${jobId}`),
  m4FullVideoHistory: () => req<any>('/m4/full-video/jobs'),
  m4FullVideoFrame: (jobId: string, frameIndex: number) =>
    req<any>(`/m4/full-video/jobs/${jobId}/frames/${frameIndex}`),
  m4FullVideoCancel: (jobId: string) =>
    req<any>(`/m4/full-video/jobs/${jobId}/cancel`, { method: 'POST' }),
  m4P7Interlace: (payload: Record<string, any>) =>
    req<any>('/m4/p7/interlace', { method: 'POST', body: JSON.stringify(payload) }),
  reportsList: () => req<any>('/reports'),
  reportRead: (path: string) => req<any>(`/reports/read?path=${encodeURIComponent(path)}`),
  preservation: () => req<any>('/diagnostics/preservation'),
  m5m9Capabilities: () => cachedReq('m5m9Capabilities', () => req<any>('/m5_m9/capabilities')),
  modelsCatalog: (checkHash = false) =>
    checkHash
      ? req<any>(`/models?check_hash=true`)
      : cachedReq('modelsCatalog:false', () => req<any>('/models?check_hash=false')),
  modelsUnload: async (target_module?: string) => {
    const res = await req<any>('/models/unload', { method: 'POST', body: JSON.stringify({ target_module: target_module || null }) });
    invalidateCache('modelsCatalog');
    return res;
  },
  m5Analyze: (payload: Record<string, any>) =>
    req<any>('/m5/analyze', { method: 'POST', body: JSON.stringify(payload) }),
  m5Preview: async (payload: Record<string, any>) => {
    const res = await req<any>('/m5/preview', { method: 'POST', body: JSON.stringify(payload) });
    invalidateCache('modelsCatalog');
    return res;
  },
  m5Video: async (payload: Record<string, any>) => {
    const res = await req<any>('/m5/video', { method: 'POST', body: JSON.stringify(payload) });
    invalidateCache('modelsCatalog');
    return res;
  },
  m6Preview: async (payload: Record<string, any>) => {
    const res = await req<any>('/m6/preview', { method: 'POST', body: JSON.stringify(payload) });
    invalidateCache('modelsCatalog');
    return res;
  },
  m6Video: async (payload: Record<string, any>) => {
    const res = await req<any>('/m6/video', { method: 'POST', body: JSON.stringify(payload) });
    invalidateCache('modelsCatalog');
    return res;
  },
  m7Analyze: async (payload: Record<string, any>) => {
    const res = await req<any>('/m7/analyze', { method: 'POST', body: JSON.stringify(payload) });
    invalidateCache('modelsCatalog');
    return res;
  },
  m8Alpr: async (payload: Record<string, any>) => {
    const res = await req<any>('/m8/alpr', { method: 'POST', body: JSON.stringify(payload) });
    invalidateCache('modelsCatalog');
    return res;
  },
  m9Restore: async (payload: Record<string, any>) => {
    const res = await req<any>('/m9/restore', { method: 'POST', body: JSON.stringify(payload) });
    invalidateCache('modelsCatalog');
    return res;
  },
  runWorkflow: async (payload: Record<string, any>) => {
    const res = await req<any>('/workflows/run', { method: 'POST', body: JSON.stringify(payload) });
    invalidateCache('modelsCatalog');
    return res;
  },
  m10SyncSession: (sessionId: string) =>
    req<any>(`/m10/sessions/${encodeURIComponent(sessionId)}/sync`, { method: 'POST' }),
  m10Overview: (sessionId: string) =>
    req<any>(`/m10/sessions/${encodeURIComponent(sessionId)}/overview`),
  m10AddCamera: (sessionId: string, payload: Record<string, any>) =>
    req<any>(`/m10/sessions/${encodeURIComponent(sessionId)}/cameras`, { method: 'POST', body: JSON.stringify(payload) }),
  m10RemoveCamera: (sessionId: string, cameraId: string) =>
    req<any>(`/m10/sessions/${encodeURIComponent(sessionId)}/cameras/${encodeURIComponent(cameraId)}`, { method: 'DELETE' }),
  m10UpdateClock: (cameraId: string, payload: Record<string, any>) =>
    req<any>(`/m10/cameras/${encodeURIComponent(cameraId)}/clock`, { method: 'POST', body: JSON.stringify(payload) }),
  m10AddRecording: (sessionId: string, payload: Record<string, any>) =>
    req<any>(`/m10/sessions/${encodeURIComponent(sessionId)}/recordings`, { method: 'POST', body: JSON.stringify(payload) }),
  m10SetRecordingStart: (recordingId: string, recording_start_iso: string | null) =>
    req<any>(`/m10/recordings/${encodeURIComponent(recordingId)}/start_time`, { method: 'POST', body: JSON.stringify({ recording_start_iso }) }),
  m10AddSyncAnchor: (sessionId: string, payload: Record<string, any>) =>
    req<any>(`/m10/sessions/${encodeURIComponent(sessionId)}/sync_anchors`, { method: 'POST', body: JSON.stringify(payload) }),
  m10UpsertTopology: (sessionId: string, payload: Record<string, any>) =>
    req<any>(`/m10/sessions/${encodeURIComponent(sessionId)}/topology`, { method: 'POST', body: JSON.stringify(payload) }),
  m10RunCorrelation: (sessionId: string, payload: Record<string, any>) =>
    req<any>(`/m10/sessions/${encodeURIComponent(sessionId)}/run`, { method: 'POST', body: JSON.stringify(payload) }),
  m10GetJob: (jobId: string) =>
    req<any>(`/m10/jobs/${encodeURIComponent(jobId)}`),
  m10SubmitReview: (sessionId: string, candidateId: string, payload: Record<string, any>) =>
    req<any>(`/m10/sessions/${encodeURIComponent(sessionId)}/candidates/${encodeURIComponent(candidateId)}/review`, { method: 'POST', body: JSON.stringify(payload) }),
  m10Timeline: (sessionId: string, queryTrackUid?: string) =>
    req<any>(`/m10/sessions/${encodeURIComponent(sessionId)}/timeline${queryTrackUid ? `?query_track_uid=${encodeURIComponent(queryTrackUid)}` : ''}`),
  m10Route: (sessionId: string, queryTrackUid: string, mode = 'all_candidates') =>
    req<any>(`/m10/sessions/${encodeURIComponent(sessionId)}/route?query_track_uid=${encodeURIComponent(queryTrackUid)}&mode=${encodeURIComponent(mode)}`),
  m10AddPersonBookmark: (sessionId: string, payload: Record<string, any>) =>
    req<any>(`/m10/sessions/${encodeURIComponent(sessionId)}/person_bookmarks`, { method: 'POST', body: JSON.stringify(payload) }),
  preprocessPreview: (payload: {
    session_id: string;
    evidence_id: string;
    frame_index: number;
    mode: 'automatic' | 'manual';
    steps?: Array<Record<string, any>> | null;
    allow_lead?: boolean;
    watermark_lead?: boolean;
    apply_detail_cleanup?: boolean;
    input_artifact_id?: string | null;
  }) =>
    req<any>('/preprocess/preview', { method: 'POST', body: JSON.stringify(payload) }),
  submitGoal: (payload: {
    session_id: string;
    evidence_id: string;
    goal: string;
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
  }) =>
    req<any>('/goals/submit', { method: 'POST', body: JSON.stringify(payload) }),
  getGoalJob: (jobId: string, includeResult = true) =>
    req<any>(`/goals/jobs/${encodeURIComponent(jobId)}?include_result=${includeResult}`),
  cancelGoalJob: (jobId: string) =>
    req<any>(`/goals/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' }),
  getLineage: (sessionId: string, evidenceId: string) =>
    req<any>(`/lineage/${encodeURIComponent(sessionId)}/${encodeURIComponent(evidenceId)}`),
  reprocessBranch: (payload: {
    session_id: string;
    evidence_id: string;
    outdated_result_id: string;
    new_input_artifact_id?: string | null;
  }) => req<any>('/lineage/reprocess-branch', { method: 'POST', body: JSON.stringify(payload) }),
};
