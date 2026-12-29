import React, { useCallback, useEffect, useState } from 'react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { useWorkbenchStore } from '../state/WorkbenchStoreContext';
import { StatusBadge } from './ForensicBadges';

type M10SubTab = 'cameras' | 'sync' | 'candidates' | 'compare' | 'timeline' | 'route' | 'history';

const SUB_TABS: Array<{ id: M10SubTab; label: string }> = [
  { id: 'cameras', label: 'Cameras & Topology' },
  { id: 'sync', label: 'Sync & Multi-View' },
  { id: 'candidates', label: 'Vehicle Candidates' },
  { id: 'compare', label: 'Side-by-Side Compare' },
  { id: 'timeline', label: 'Timeline' },
  { id: 'route', label: 'Route' },
  { id: 'history', label: 'Reviews & Bookmarks' },
];

export const MultiCameraWorkspaceView: React.FC = () => {
  const { activeSession } = useWorkbenchStore();
  const { notify } = useWorkbenchFeedback();
  const sid = activeSession?.session_id || '';

  const [subTab, setSubTab] = useState<M10SubTab>('candidates');
  const [overview, setOverview] = useState<any>(null);
  const [timeline, setTimeline] = useState<any>(null);
  const [routeData, setRouteData] = useState<any>(null);
  const [selectedCandId, setSelectedCandId] = useState<string>('');
  const [profile, setProfile] = useState<string>('balanced');
  const [modelId, setModelId] = useState<string>('osnet_ain_x1_0_vehicle_reid');
  const [activeJobId, setActiveJobId] = useState<string>('');
  const [syncEpochS, setSyncEpochS] = useState<string>('');
  const [reviewNote, setReviewNote] = useState<string>('');

  // Quick setup & calibration forms
  const [camName, setCamName] = useState('');
  const [camLoc, setCamLoc] = useState('');
  const [recCamId, setRecCamId] = useState('');
  const [recPath, setRecPath] = useState('');
  const [recStartIso, setRecStartIso] = useState('2026-12-05T10:00:00Z');
  const [edgeFrom, setEdgeFrom] = useState('');
  const [edgeTo, setEdgeTo] = useState('');
  const [edgeMinS, setEdgeMinS] = useState('2');
  const [edgeMaxS, setEdgeMaxS] = useState('60');
  const [editingClockCamId, setEditingClockCamId] = useState<string>('');
  const [clockOffsetInput, setClockOffsetInput] = useState<string>('0');
  const [clockDriftInput, setClockDriftInput] = useState<string>('0');
  const [editingStartRecId, setEditingStartRecId] = useState<string>('');
  const [editStartIsoInput, setEditStartIsoInput] = useState<string>('');
  const [anchorRecId, setAnchorRecId] = useState<string>('');
  const [anchorFrameIdx, setAnchorFrameIdx] = useState<string>('0');
  const [anchorRefIso, setAnchorRefIso] = useState<string>('2026-12-05T10:00:00Z');
  const [anchorNote, setAnchorNote] = useState<string>('');
  const [bmRecId, setBmRecId] = useState<string>('');
  const [bmFrameIdx, setBmFrameIdx] = useState<string>('0');
  const [bmNote, setBmNote] = useState<string>('');

  const refreshM10 = useCallback(async () => {
    if (!sid) return;
    try {
      const [ov, tl] = await Promise.all([
        workbenchApi.m10Overview(sid),
        workbenchApi.m10Timeline(sid),
      ]);
      setOverview(ov);
      setTimeline(tl);
      const cands = ov.candidates || [];
      if (cands.length && !selectedCandId) {
        setSelectedCandId(cands[0].candidate_id);
      }
      const jobs = ov.jobs || [];
      const running = jobs.find((j: any) => j.status === 'RUNNING' || j.status === 'QUEUED');
      if (running) setActiveJobId(running.job_id);
      else if (activeJobId) {
        const done = jobs.find((j: any) => j.job_id === activeJobId);
        if (done && done.status === 'COMPLETED') {
          setActiveJobId('');
          notify(`M10 completed: ${done.result?.candidate_count ?? 0} vehicle candidate matches.`, 'success');
        }
      }
      if (!syncEpochS && tl?.synchronized_events?.length) {
        const ev = tl.synchronized_events.find((e: any) => e.global_start_s != null);
        if (ev) setSyncEpochS(String(ev.global_start_s));
      }
    } catch (err: any) {
      notify(`M10 refresh error: ${err?.message || err}`, 'error');
    }
  }, [sid, selectedCandId, activeJobId, syncEpochS, notify]);

  useEffect(() => {
    if (!sid) return;
    workbenchApi.m10SyncSession(sid).then(() => refreshM10()).catch(() => refreshM10());
  }, [sid]);

  useEffect(() => {
    if (!activeJobId) return;
    const t = setInterval(() => {
      workbenchApi
        .m10GetJob(activeJobId)
        .then((res) => {
          const j = res?.job;
          if (j && j.status === 'FAILED') {
            setActiveJobId('');
            notify(`M10 correlation failed: ${j.error || j.message}`, 'error');
            refreshM10();
          } else if (j && j.status === 'COMPLETED') {
            setActiveJobId('');
            notify(`M10 completed: ${j.result?.candidate_count ?? 0} vehicle candidate matches.`, 'success');
            refreshM10();
          } else {
            refreshM10();
          }
        })
        .catch(() => refreshM10());
    }, 1000);
    return () => clearInterval(t);
  }, [activeJobId, refreshM10, notify]);

  if (!sid) {
    return (
      <div style={{ padding: 24, color: 'var(--text-muted)' }}>
        Open or create a Workbench Case Session in the Evidence workspace first.
      </div>
    );
  }

  const cameras: any[] = overview?.cameras || [];
  const recordings: any[] = overview?.recordings || [];
  const tracks: any[] = overview?.tracks || [];
  const candidates: any[] = overview?.candidates || [];
  const reviews: any[] = overview?.reviews || [];
  const bookmarks: any[] = overview?.person_bookmarks || [];
  const edges: any[] = overview?.topology_edges || [];
  const syncAnchors: any[] = overview?.sync_anchors || [];
  const jobs: any[] = overview?.jobs || [];
  const availModels: any[] = overview?.available_models || [];
  const isModelInstalled = (mid: string) => {
    const found = availModels.find((m) => m.model_id === mid);
    return found ? Boolean(found.installed) : mid === 'osnet_ain_x1_0_vehicle_reid';
  };
  const siglipInstalled = isModelInstalled('vehicle_reid_siglip2_naflex_512d');
  const dinoInstalled = isModelInstalled('vehicle_dino_dinov2_int8');
  const activeJob = jobs.find((j) => j.status === 'RUNNING' || j.status === 'QUEUED');

  const tracksByUid: Record<string, any> = {};
  for (const t of tracks) tracksByUid[t.global_track_uid] = t;
  const selectedCand = candidates.find((c) => c.candidate_id === selectedCandId) || candidates[0] || null;

  const runCorrelation = async () => {
    const res = await workbenchApi.m10RunCorrelation(sid, {
      profile,
      model_id: modelId,
      reuse_workbench_m7_m8: true,
      background: true,
    });
    if (res?.job?.job_id) {
      setActiveJobId(res.job.job_id);
      notify('M10 multi-camera vehicle correlation started in background.', 'neutral');
    }
    await refreshM10();
  };

  const handleReview = async (status: string) => {
    if (!selectedCand) return;
    await workbenchApi.m10SubmitReview(sid, selectedCand.candidate_id, {
      status,
      reviewer_id: 'investigator',
      note: reviewNote || `Marked ${status} in Workbench`,
    });
    setReviewNote('');
    notify(`Candidate updated: ${status}`, 'success');
    await refreshM10();
  };

  const openRouteFor = async (queryUid: string) => {
    const d = await workbenchApi.m10Route(sid, queryUid);
    setRouteData(d);
    setSubTab('route');
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', background: 'var(--bg-app)', color: 'var(--text-primary)', overflow: 'hidden' }}>
      {/* Compact Header Action Strip */}
      <div style={{ background: 'var(--bg-surface)', borderBottom: '1px solid var(--border-subtle)', padding: '8px 14px', display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
        <strong style={{ fontSize: 13 }}>M10 Multi-Camera Vehicle Re-ID</strong>
        <StatusBadge label={`${cameras.length} Cameras · ${tracks.length} Tracks · ${candidates.length} Candidates`} tone="slate" />
        <select className="input" value={profile} onChange={(e) => setProfile(e.target.value)} style={{ width: 220, height: 28, fontSize: 12 }}>
          <option value="fast">FAST (OSNet · 1 crop/track)</option>
          <option value="balanced">BALANCED (OSNet · 3 crops + ColorNorm)</option>
          <option value="maximum_recovery" disabled={!siglipInstalled}>
            MAXIMUM RECOVERY (SigLIP2 · 6 crops){!siglipInstalled ? ' [Not Installed]' : ''}
          </option>
        </select>
        <select className="input" value={modelId} onChange={(e) => setModelId(e.target.value)} style={{ width: 250, height: 28, fontSize: 12 }}>
          <option value="osnet_ain_x1_0_vehicle_reid">OSNet-AIN x1.0 (OpenVINO CPU)</option>
          <option value="vehicle_reid_siglip2_naflex_512d" disabled={!siglipInstalled}>
            SigLIP2-NaFlex 512d (ONNX){!siglipInstalled ? ' [Not Installed]' : ''}
          </option>
          <option value="vehicle_dino_dinov2_int8" disabled={!dinoInstalled}>
            VehicleDINO DINOv2 INT8 (ONNX 256d){!dinoInstalled ? ' [Not Installed]' : ''}
          </option>
        </select>
        <button type="button" className="btn btn-primary btn-xs" onClick={runCorrelation} disabled={recordings.length < 2}>
          {activeJob ? `Running (${activeJob.progress_pct}%)` : 'Run Multi-Camera Correlation'}
        </button>
        <div style={{ marginLeft: 'auto', display: 'flex', gap: 6 }}>
          <button type="button" className="btn btn-xs" onClick={() => workbenchApi.m10SyncSession(sid).then(refreshM10)}>Sync Case Media</button>
          <button type="button" className="btn btn-xs" onClick={() => window.open(`/api/workbench/m10/sessions/${encodeURIComponent(sid)}/export/json`, '_blank')}>JSON</button>
          <button type="button" className="btn btn-xs" onClick={() => window.open(`/api/workbench/m10/sessions/${encodeURIComponent(sid)}/export/csv`, '_blank')}>CSV</button>
        </div>
      </div>

      {/* Sub-Tabs */}
      <div style={{ background: 'var(--bg-nav)', borderBottom: '1px solid var(--border-subtle)', padding: '0 14px', display: 'flex', gap: 4 }}>
        {SUB_TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            className={`wb-subtab ${subTab === t.id ? 'active' : ''}`}
            onClick={() => setSubTab(t.id)}
          >
            {t.label}
          </button>
        ))}
        {activeJob && (
          <span style={{ marginLeft: 'auto', alignSelf: 'center', fontSize: 11.5, color: 'var(--text-secondary)', fontFamily: 'var(--font-mono)' }}>
            {activeJob.stage}: {activeJob.progress_pct}% — {activeJob.message}
          </span>
        )}
      </div>

      {/* Stage Body */}
      <div style={{ flex: 1, overflowY: 'auto', padding: 14 }}>
        {subTab === 'cameras' && (
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14 }}>
            <section className="panel" style={{ padding: 12 }}>
              <h4 style={{ marginTop: 0 }}>Registered Case Cameras ({cameras.length})</h4>
              <div style={{ display: 'flex', gap: 6, marginBottom: 10 }}>
                <input className="input" placeholder="Camera name" value={camName} onChange={(e) => setCamName(e.target.value)} />
                <input className="input" placeholder="Location label" value={camLoc} onChange={(e) => setCamLoc(e.target.value)} />
                <button type="button" className="btn btn-xs" onClick={async () => { if (!camName) return; await workbenchApi.m10AddCamera(sid, { name: camName, location_label: camLoc }); setCamName(''); setCamLoc(''); await refreshM10(); }}>Add</button>
              </div>
              {cameras.map((c) => (
                <div key={c.camera_id} style={{ borderTop: '1px solid var(--border-subtle)', padding: '8px 0', display: 'flex', flexDirection: 'column', gap: 6 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <div>
                      <strong>{c.name}</strong> <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-muted)' }}>{c.camera_id}</span>
                      <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                        Clock: {c.clock_config?.mode} (offset {c.clock_config?.offset_seconds}s, drift {c.clock_config?.drift_rate_ppm} ppm)
                      </div>
                    </div>
                    <div style={{ display: 'flex', gap: 4 }}>
                      <button
                        type="button"
                        className="btn btn-xs"
                        onClick={() => {
                          if (editingClockCamId === c.camera_id) {
                            setEditingClockCamId('');
                          } else {
                            setEditingClockCamId(c.camera_id);
                            setClockOffsetInput(String(c.clock_config?.offset_seconds ?? 0));
                            setClockDriftInput(String(c.clock_config?.drift_rate_ppm ?? 0));
                          }
                        }}
                      >
                        Clock
                      </button>
                      <button type="button" className="btn btn-xs" onClick={() => workbenchApi.m10RemoveCamera(sid, c.camera_id).then(refreshM10)}>Remove</button>
                    </div>
                  </div>
                  {editingClockCamId === c.camera_id && (
                    <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap', paddingTop: 4 }}>
                      <label style={{ fontSize: 11 }}>Offset (s):</label>
                      <input className="input mono" style={{ width: 80 }} value={clockOffsetInput} onChange={(e) => setClockOffsetInput(e.target.value)} />
                      <label style={{ fontSize: 11 }}>Drift (ppm):</label>
                      <input className="input mono" style={{ width: 80 }} value={clockDriftInput} onChange={(e) => setClockDriftInput(e.target.value)} />
                      <button
                        type="button"
                        className="btn btn-xs btn-primary"
                        onClick={async () => {
                          await workbenchApi.m10UpdateClock(c.camera_id, {
                            mode: 'manual_offset',
                            offset_seconds: Number(clockOffsetInput) || 0,
                            drift_rate_ppm: Number(clockDriftInput) || 0,
                          });
                          setEditingClockCamId('');
                          notify(`Updated clock offset for ${c.name}.`, 'success');
                          await refreshM10();
                        }}
                      >
                        Save Clock
                      </button>
                    </div>
                  )}
                </div>
              ))}
            </section>
            <section className="panel" style={{ padding: 12 }}>
              <h4 style={{ marginTop: 0 }}>Recordings & Camera Topology</h4>
              <div style={{ display: 'flex', gap: 6, marginBottom: 10, flexWrap: 'wrap' }}>
                <select className="input" value={recCamId} onChange={(e) => setRecCamId(e.target.value)} style={{ width: 150 }}>
                  <option value="">Camera...</option>
                  {cameras.map((c) => <option key={c.camera_id} value={c.camera_id}>{c.name}</option>)}
                </select>
                <input className="input" placeholder="Local recording path" value={recPath} onChange={(e) => setRecPath(e.target.value)} style={{ flex: 1 }} />
                <input className="input" placeholder="Start ISO" value={recStartIso} onChange={(e) => setRecStartIso(e.target.value)} style={{ width: 165 }} />
                <button type="button" className="btn btn-xs" onClick={async () => { if (!recCamId || !recPath) return; await workbenchApi.m10AddRecording(sid, { camera_id: recCamId, file_path: recPath, recording_start_iso: recStartIso || null }); setRecPath(''); await refreshM10(); }}>Link</button>
              </div>
              {recordings.map((r) => (
                <div key={r.recording_id} style={{ borderTop: '1px solid var(--border-subtle)', padding: '6px 0', fontSize: 11.5 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                    <div style={{ fontFamily: 'var(--font-mono)', overflow: 'hidden', textOverflow: 'ellipsis' }}>{r.camera_id} · {r.file_path}</div>
                    <button
                      type="button"
                      className="btn btn-xs"
                      onClick={() => {
                        if (editingStartRecId === r.recording_id) {
                          setEditingStartRecId('');
                        } else {
                          setEditingStartRecId(r.recording_id);
                          setEditStartIsoInput(r.recording_start_iso || '2026-12-05T10:00:00Z');
                        }
                      }}
                    >
                      Set Start Time
                    </button>
                  </div>
                  <div style={{ color: 'var(--text-muted)' }}>{r.width}x{r.height} @ {r.fps}fps · {r.duration_seconds?.toFixed(2)}s · Start {r.recording_start_iso || 'UNSET'}</div>
                  {editingStartRecId === r.recording_id && (
                    <div style={{ display: 'flex', gap: 6, marginTop: 6, alignItems: 'center' }}>
                      <input className="input mono" style={{ flex: 1 }} value={editStartIsoInput} onChange={(e) => setEditStartIsoInput(e.target.value)} placeholder="YYYY-MM-DDTHH:MM:SSZ" />
                      <button
                        type="button"
                        className="btn btn-xs btn-primary"
                        onClick={async () => {
                          await workbenchApi.m10SetRecordingStart(r.recording_id, editStartIsoInput.trim() || null);
                          setEditingStartRecId('');
                          notify('Updated recording start timestamp.', 'success');
                          await refreshM10();
                        }}
                      >
                        Apply ISO
                      </button>
                    </div>
                  )}
                </div>
              ))}
              <h4 style={{ marginBottom: 6 }}>Topology Travel Constraints ({edges.length})</h4>
              <div style={{ display: 'flex', gap: 6, marginBottom: 8, flexWrap: 'wrap' }}>
                <select className="input" value={edgeFrom} onChange={(e) => setEdgeFrom(e.target.value)} style={{ width: 130 }}>
                  <option value="">From Cam...</option>
                  {cameras.map((c) => <option key={c.camera_id} value={c.camera_id}>{c.name}</option>)}
                </select>
                <select className="input" value={edgeTo} onChange={(e) => setEdgeTo(e.target.value)} style={{ width: 130 }}>
                  <option value="">To Cam...</option>
                  {cameras.map((c) => <option key={c.camera_id} value={c.camera_id}>{c.name}</option>)}
                </select>
                <input className="input" value={edgeMinS} onChange={(e) => setEdgeMinS(e.target.value)} style={{ width: 60 }} title="Min travel seconds" />
                <input className="input" value={edgeMaxS} onChange={(e) => setEdgeMaxS(e.target.value)} style={{ width: 60 }} title="Max travel seconds" />
                <button type="button" className="btn btn-xs" onClick={async () => { if (!edgeFrom || !edgeTo) return; await workbenchApi.m10UpsertTopology(sid, { from_camera_id: edgeFrom, to_camera_id: edgeTo, min_travel_seconds: Number(edgeMinS), max_travel_seconds: Number(edgeMaxS) }); await refreshM10(); }}>Add Edge</button>
              </div>
              {edges.map((e) => (
                <div key={e.edge_id} style={{ fontSize: 11.5, color: 'var(--text-muted)', padding: '3px 0' }}>
                  {e.from_camera_id} ↔ {e.to_camera_id} · [{e.min_travel_seconds}s .. {e.max_travel_seconds}s]
                </div>
              ))}
            </section>
          </div>
        )}

        {subTab === 'sync' && (
          <section className="panel" style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              <strong>Synchronized Multi-Camera Time Viewer</strong>
              <label style={{ fontSize: 12, color: 'var(--text-muted)' }}>Global Epoch (s):</label>
              <input className="input" value={syncEpochS} onChange={(e) => setSyncEpochS(e.target.value)} style={{ width: 180, fontFamily: 'var(--font-mono)' }} />
              <span style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>Blank/unrecorded intervals are never gap-filled across cameras.</span>
            </div>
            <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap', padding: 8, background: 'var(--bg-elevated)', borderRadius: 4, fontSize: 12 }}>
              <strong>Add Sync Anchor:</strong>
              <select className="input" value={anchorRecId} onChange={(e) => setAnchorRecId(e.target.value)} style={{ width: 180 }}>
                <option value="">Select Recording...</option>
                {recordings.map((r) => <option key={r.recording_id} value={r.recording_id}>{r.camera_id}</option>)}
              </select>
              <input className="input mono" style={{ width: 70 }} value={anchorFrameIdx} onChange={(e) => setAnchorFrameIdx(e.target.value)} placeholder="Frame" title="Observed frame index" />
              <input className="input mono" style={{ width: 185 }} value={anchorRefIso} onChange={(e) => setAnchorRefIso(e.target.value)} placeholder="True Ref ISO (UTC)" />
              <input className="input" style={{ flex: 1, minWidth: 140 }} value={anchorNote} onChange={(e) => setAnchorNote(e.target.value)} placeholder="Calibration observation note" />
              <button
                type="button"
                className="btn btn-xs btn-primary"
                disabled={!anchorRecId || !anchorRefIso.trim()}
                onClick={async () => {
                  const recObj = recordings.find((r) => r.recording_id === anchorRecId);
                  if (!recObj) return;
                  await workbenchApi.m10AddSyncAnchor(sid, {
                    camera_id: recObj.camera_id,
                    recording_id: recObj.recording_id,
                    frame_index: Number(anchorFrameIdx) || 0,
                    reference_time_iso: anchorRefIso.trim(),
                    note: anchorNote || 'Manual visual sync anchor',
                  });
                  setAnchorNote('');
                  notify(`Calibrated sync anchor (${syncAnchors.length + 1} total).`, 'success');
                  await refreshM10();
                }}
              >
                Save Anchor ({syncAnchors.length})
              </button>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(270px, 1fr))', gap: 12 }}>
              {recordings.map((r) => (
                <div key={r.recording_id} style={{ background: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)', borderRadius: 4, padding: 8 }}>
                  <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>{r.camera_id}</div>
                  {syncEpochS ? (
                    <img
                      src={`/api/workbench/m10/recordings/${encodeURIComponent(r.recording_id)}/frame_at_time?global_time_s=${encodeURIComponent(syncEpochS)}&as_jpeg=true`}
                      alt="NO RECORDING AT TIME"
                      style={{ width: '100%', height: 165, objectFit: 'contain', background: '#0e0e0e' }}
                    />
                  ) : <div style={{ height: 165, display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)' }}>Set Global Epoch</div>}
                </div>
              ))}
            </div>
          </section>
        )}

        {subTab === 'candidates' && (
          <div className="panel" style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12.5 }}>
              <thead>
                <tr style={{ background: 'var(--bg-elevated)', color: 'var(--text-secondary)', textAlign: 'left' }}>
                  <th style={{ padding: 9 }}>Rank</th>
                  <th style={{ padding: 9 }}>Query Camera · Track</th>
                  <th style={{ padding: 9 }}>Candidate Camera · Track</th>
                  <th style={{ padding: 9 }}>Appearance (Raw / Norm)</th>
                  <th style={{ padding: 9 }}>Temporal Feasibility</th>
                  <th style={{ padding: 9 }}>Plate Check</th>
                  <th style={{ padding: 9 }}>Score</th>
                  <th style={{ padding: 9 }}>Status</th>
                  <th style={{ padding: 9 }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {candidates.map((c) => (
                  <tr key={c.candidate_id} style={{ borderTop: '1px solid var(--border-subtle)', background: selectedCand?.candidate_id === c.candidate_id ? 'var(--bg-selected)' : 'transparent' }}>
                    <td style={{ padding: 9, fontFamily: 'var(--font-mono)' }}>#{c.rank}</td>
                    <td style={{ padding: 9 }}>{c.query_camera_name} (#{c.query_local_track_id})</td>
                    <td style={{ padding: 9 }}>{c.target_camera_name} (#{c.target_local_track_id})</td>
                    <td style={{ padding: 9, fontFamily: 'var(--font-mono)' }}>{c.score.raw_appearance_similarity.toFixed(3)} / {c.score.normalized_appearance_similarity != null ? c.score.normalized_appearance_similarity.toFixed(3) : '—'}</td>
                    <td style={{ padding: 9 }}>{c.temporal.status}</td>
                    <td style={{ padding: 9 }}>{c.score.plate_match_status}</td>
                    <td style={{ padding: 9, fontWeight: 700, fontFamily: 'var(--font-mono)' }}>{c.score.final_rank_score.toFixed(3)}</td>
                    <td style={{ padding: 9 }}>{c.review_status}</td>
                    <td style={{ padding: 9, display: 'flex', gap: 6 }}>
                      <button type="button" className="btn btn-xs" onClick={() => { setSelectedCandId(c.candidate_id); setSubTab('compare'); }}>Compare</button>
                      <button type="button" className="btn btn-xs" onClick={() => openRouteFor(c.query_global_track_uid)}>Route</button>
                    </td>
                  </tr>
                ))}
                {!candidates.length && (
                  <tr>
                    <td colSpan={9} style={{ padding: 24, textAlign: 'center', color: 'var(--text-muted)' }}>
                      No cross-camera candidates computed yet. Import 2+ camera videos into this session and run Multi-Camera Correlation.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}

        {subTab === 'compare' && (
          selectedCand ? (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 310px', gap: 14 }}>
              <section className="panel" style={{ padding: 12 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 10 }}>
                  <strong>Candidate {selectedCand.candidate_id} ({selectedCand.model_id})</strong>
                  <StatusBadge label="Candidate Lead — Human Verification Required" tone="amber" />
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
                  {[tracksByUid[selectedCand.query_global_track_uid], tracksByUid[selectedCand.target_global_track_uid]].map((tr, i) => (
                    <div key={i} style={{ background: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)', borderRadius: 4, padding: 10 }}>
                      <div style={{ fontWeight: 600, marginBottom: 6 }}>{i === 0 ? 'QUERY' : 'CANDIDATE'}: {tr?.camera_name} (#{tr?.local_track_id})</div>
                      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, marginBottom: 8 }}>
                        <div>
                          <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Original Crop</div>
                          {tr?.representative_crop_path && <img src={`/api/workbench/m10/crop?path=${encodeURIComponent(tr.representative_crop_path)}`} style={{ width: '100%', height: 140, objectFit: 'contain', background: '#0e0e0e' }} />}
                        </div>
                        <div>
                          <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Color-Normalized View</div>
                          {tr?.representative_norm_crop_path && <img src={`/api/workbench/m10/crop?path=${encodeURIComponent(tr.representative_norm_crop_path)}`} style={{ width: '100%', height: 140, objectFit: 'contain', background: '#0e0e0e' }} />}
                        </div>
                      </div>
                      <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>UTC: {tr?.global_start_iso || 'UNSYNCHRONIZED'}</div>
                      {tr?.global_start_ist && <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>IST: {tr.global_start_ist}</div>}
                      <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>Independent Cam Plate: {tr?.plate?.top_text || tr?.plate?.partial_pattern || 'None / Unreadable'} ({tr?.plate?.status || 'NO_PLATE'})</div>
                    </div>
                  ))}
                </div>
                <div style={{ marginTop: 12, fontSize: 12, color: 'var(--text-secondary)' }}>
                  <strong>Score Breakdown:</strong>
                  <ul style={{ margin: '6px 0 0 18px' }}>
                    {(selectedCand.score.reasons || []).map((r: string, i: number) => <li key={i}>{r}</li>)}
                  </ul>
                </div>
              </section>
              <aside className="panel" style={{ padding: 12 }}>
                <h4 style={{ marginTop: 0 }}>Investigator Review</h4>
                <div style={{ marginBottom: 8, fontSize: 12 }}>Current: <strong>{selectedCand.review_status}</strong></div>
                <textarea className="input" value={reviewNote} onChange={(e) => setReviewNote(e.target.value)} placeholder="Evidence & visual rationale note..." style={{ width: '100%', height: 76, marginBottom: 10 }} />
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                  <button type="button" className="btn btn-xs" onClick={() => handleReview('ASSOCIATION_ACCEPTED')}>Accept</button>
                  <button type="button" className="btn btn-xs" onClick={() => handleReview('ASSOCIATION_REJECTED')}>Reject</button>
                  <button type="button" className="btn btn-xs" onClick={() => handleReview('UNRESOLVED')}>Unresolved</button>
                  <button type="button" className="btn btn-xs" onClick={() => handleReview('CONFLICTING_EVIDENCE')}>Conflict</button>
                </div>
                <button type="button" className="btn btn-xs" style={{ marginTop: 10, width: '100%' }} onClick={() => window.open(`/api/workbench/m10/sessions/${encodeURIComponent(sid)}/export/png?candidate_id=${encodeURIComponent(selectedCand.candidate_id)}`, '_blank')}>
                  Export Comparison PNG
                </button>
              </aside>
            </div>
          ) : <div style={{ color: 'var(--text-muted)' }}>Select a candidate to compare side by side.</div>
        )}

        {subTab === 'timeline' && (
          <section className="panel" style={{ padding: 12 }}>
            <h4 style={{ marginTop: 0 }}>Cross-Camera Event Timeline ({timeline?.counts?.synchronized || 0} synchronized · {timeline?.counts?.unsynchronized || 0} unsynchronized)</h4>
            {(timeline?.synchronized_events || []).map((e: any) => (
              <div key={e.event_id} style={{ borderTop: '1px solid var(--border-subtle)', padding: '7px 0', display: 'flex', justifyContent: 'space-between', fontSize: 12 }}>
                <div><strong>{e.label}</strong> <span style={{ color: 'var(--text-muted)' }}>· {e.event_type}</span></div>
                <div style={{ fontFamily: 'var(--font-mono)', textAlign: 'right' }}>
                  <div>UTC: {e.global_start_iso} (±{e.timing_uncertainty_seconds}s)</div>
                  {e.global_start_ist && <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>IST: {e.global_start_ist}</div>}
                </div>
              </div>
            ))}
          </section>
        )}

        {subTab === 'route' && (
          <section className="panel" style={{ padding: 12 }}>
            <h4 style={{ marginTop: 0 }}>Schematic Multi-Hypothesis Route</h4>
            <p style={{ fontSize: 12, color: 'var(--text-muted)' }}>{routeData?.schematic_only_notice || 'Select Route from any candidate row.'}</p>
            {(routeData?.hypotheses || []).map((h: any) => (
              <div key={h.hypothesis_id} style={{ background: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)', borderRadius: 4, padding: 10, marginBottom: 8 }}>
                <strong>{h.title}</strong> · <span style={{ color: 'var(--text-muted)', fontSize: 12 }}>{h.confidence_note}</span>
                <div style={{ display: 'flex', gap: 8, marginTop: 8, flexWrap: 'wrap' }}>
                  {(h.steps || []).map((s: any, idx: number) => (
                    <div key={idx} style={{ background: 'var(--bg-surface)', border: `1px ${s.is_gap_unknown ? 'dashed' : 'solid'} var(--border-subtle)`, padding: '6px 10px', borderRadius: 4, fontSize: 12 }}>
                      <div style={{ fontWeight: 600 }}>{s.camera_name}</div>
                      <div style={{ color: 'var(--text-muted)', fontSize: 11 }}>{s.is_gap_unknown ? `Gap ${s.transit_gap_seconds ?? '?'}s` : `${s.global_start_ist || s.global_start_iso || ''}`}</div>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </section>
        )}

        {subTab === 'history' && (
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14 }}>
            <section className="panel" style={{ padding: 12 }}>
              <h4 style={{ marginTop: 0 }}>Review Audit History ({reviews.length})</h4>
              {reviews.map((r) => (
                <div key={r.review_id} style={{ borderTop: '1px solid var(--border-subtle)', padding: '6px 0', fontSize: 12 }}>
                  <strong>{r.previous_status} → {r.status}</strong> ({r.candidate_id})
                  <div style={{ color: 'var(--text-muted)' }}>{r.reviewer_id} · {r.reviewed_at_utc} · {r.note}</div>
                </div>
              ))}
            </section>
            <section className="panel" style={{ padding: 12 }}>
              <h4 style={{ marginTop: 0 }}>Local Person Bookmarks ({bookmarks.length})</h4>
              <p style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>Non-biometric safeguard active: cross-camera person matching is not implemented.</p>
              <div style={{ display: 'flex', gap: 6, marginBottom: 10, flexWrap: 'wrap' }}>
                <select className="input" value={bmRecId} onChange={(e) => setBmRecId(e.target.value)} style={{ width: 145 }}>
                  <option value="">Recording...</option>
                  {recordings.map((r) => <option key={r.recording_id} value={r.recording_id}>{r.camera_id}</option>)}
                </select>
                <input className="input mono" style={{ width: 65 }} value={bmFrameIdx} onChange={(e) => setBmFrameIdx(e.target.value)} placeholder="Frame" />
                <input className="input" style={{ flex: 1 }} value={bmNote} onChange={(e) => setBmNote(e.target.value)} placeholder="Local appearance note (non-biometric)..." />
                <button
                  type="button"
                  className="btn btn-xs btn-primary"
                  disabled={!bmRecId || !bmNote.trim()}
                  onClick={async () => {
                    const recObj = recordings.find((r) => r.recording_id === bmRecId);
                    if (!recObj) return;
                    await workbenchApi.m10AddPersonBookmark(sid, {
                      camera_id: recObj.camera_id,
                      recording_id: recObj.recording_id,
                      frame_index: Number(bmFrameIdx) || 0,
                      note: bmNote.trim(),
                      created_by: 'investigator',
                    });
                    setBmNote('');
                    notify('Saved non-biometric local person bookmark.', 'success');
                    await refreshM10();
                  }}
                >
                  Bookmark
                </button>
              </div>
              {bookmarks.map((b) => (
                <div key={b.bookmark_id} style={{ borderTop: '1px solid var(--border-subtle)', padding: '6px 0', fontSize: 12 }}>
                  <strong>{b.camera_id}</strong> · Frame {b.frame_index}
                  <div style={{ color: 'var(--text-muted)' }}>{b.note}</div>
                </div>
              ))}
            </section>
          </div>
        )}
      </div>
    </div>
  );
};
