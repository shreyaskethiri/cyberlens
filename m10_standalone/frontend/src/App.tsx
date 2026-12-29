import React, { useEffect, useState } from 'react';

type TabId = 'cameras' | 'sync' | 'candidates' | 'compare' | 'timeline' | 'route' | 'history';

const TABS: { id: TabId; label: string }[] = [
  { id: 'cameras', label: 'Cameras & Topology' },
  { id: 'sync', label: 'Sync & Multi-View' },
  { id: 'candidates', label: 'Vehicle Candidates' },
  { id: 'compare', label: 'Compare' },
  { id: 'timeline', label: 'Timeline' },
  { id: 'route', label: 'Route' },
  { id: 'history', label: 'Reviews & Bookmarks' },
];

const C = {
  bg: '#141414',
  nav: '#191919',
  surf: '#212121',
  elev: '#2B2B2B',
  border: '#383838',
  text: '#EBEBEB',
  muted: '#ADADAD',
  action: '#D9D9D9',
  ok: '#84B89A',
  warn: '#D2AA65',
  bad: '#C97B78',
};

export default function App() {
  const [tab, setTab] = useState<TabId>('candidates');
  const [cases, setCases] = useState<any[]>([]);
  const [caseId, setCaseId] = useState<string>('');
  const [bundle, setBundle] = useState<any>(null);
  const [tracks, setTracks] = useState<any[]>([]);
  const [candidates, setCandidates] = useState<any[]>([]);
  const [timeline, setTimeline] = useState<any>(null);
  const [reviews, setReviews] = useState<any[]>([]);
  const [bookmarks, setBookmarks] = useState<any[]>([]);
  const [routeData, setRouteData] = useState<any>(null);
  const [selectedCandId, setSelectedCandId] = useState<string>('');
  const [jobs, setJobs] = useState<any[]>([]);
  const [profile, setProfile] = useState<string>('balanced');
  const [modelId, setModelId] = useState<string>('osnet_ain_x1_0_vehicle_reid');
  const [syncEpochS, setSyncEpochS] = useState<string>('');
  const [statusMsg, setStatusMsg] = useState<string>('Ready');

  // Forms
  const [newCaseName, setNewCaseName] = useState('');
  const [newCamName, setNewCamName] = useState('');
  const [newCamLoc, setNewCamLoc] = useState('');
  const [recCamId, setRecCamId] = useState('');
  const [recPath, setRecPath] = useState('');
  const [recStartIso, setRecStartIso] = useState('2026-12-05T10:00:00Z');
  const [reviewNote, setReviewNote] = useState('');

  async function api(url: string, opts?: RequestInit) {
    const r = await fetch(url, opts);
    if (!r.ok) throw new Error(await r.text());
    return r.json();
  }

  async function loadCases() {
    const d = await api('/api/m10/cases');
    setCases(d.cases || []);
    if (!caseId && d.cases?.length) {
      setCaseId(d.cases[0].case_id);
    }
  }

  async function refreshCase(cid: string) {
    if (!cid) return;
    try {
      const [b, tr, cands, tl, rev, bm, jb] = await Promise.all([
        api(`/api/m10/cases/${cid}`),
        api(`/api/m10/cases/${cid}/tracks`),
        api(`/api/m10/cases/${cid}/candidates`),
        api(`/api/m10/cases/${cid}/timeline`),
        api(`/api/m10/cases/${cid}/reviews`),
        api(`/api/m10/cases/${cid}/person_bookmarks`),
        api(`/api/m10/jobs?case_id=${encodeURIComponent(cid)}`),
      ]);
      setBundle(b);
      setTracks(tr.tracks || []);
      setCandidates(cands.candidates || []);
      setTimeline(tl);
      setReviews(rev.reviews || []);
      setBookmarks(bm.bookmarks || []);
      setJobs(jb.jobs || []);
      if (cands.candidates?.length && !selectedCandId) {
        setSelectedCandId(cands.candidates[0].candidate_id);
      }
      if (!syncEpochS && tl?.synchronized_events?.length) {
        const firstT = tl.synchronized_events.find((e: any) => e.global_start_s != null);
        if (firstT) setSyncEpochS(String(firstT.global_start_s));
      }
    } catch (e: any) {
      setStatusMsg(String(e));
    }
  }

  useEffect(() => {
    loadCases();
  }, []);

  useEffect(() => {
    if (caseId) refreshCase(caseId);
  }, [caseId]);

  useEffect(() => {
    const active = jobs.some((j) => j.status === 'RUNNING' || j.status === 'QUEUED');
    if (!active || !caseId) return;
    const t = setInterval(() => refreshCase(caseId), 1200);
    return () => clearInterval(t);
  }, [jobs, caseId]);

  const tracksByUid: Record<string, any> = {};
  for (const t of tracks) tracksByUid[t.global_track_uid] = t;
  const selectedCand = candidates.find((c) => c.candidate_id === selectedCandId) || candidates[0] || null;

  async function runCorrelation() {
    if (!caseId) return;
    setStatusMsg('Submitting M10 vehicle correlation job...');
    await api(`/api/m10/cases/${caseId}/run`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ profile, model_id: modelId, background: true }),
    });
    await refreshCase(caseId);
    setStatusMsg('M10 job running in background.');
  }

  async function submitReview(status: string) {
    if (!caseId || !selectedCand) return;
    await api(`/api/m10/cases/${caseId}/candidates/${selectedCand.candidate_id}/review`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status, reviewer_id: 'investigator', note: reviewNote || `Marked ${status}` }),
    });
    setReviewNote('');
    await refreshCase(caseId);
    setStatusMsg(`Recorded investigator decision: ${status}`);
  }

  async function loadRoute(queryUid: string) {
    if (!caseId || !queryUid) return;
    const d = await api(`/api/m10/cases/${caseId}/route?query_track_uid=${encodeURIComponent(queryUid)}`);
    setRouteData(d);
    setTab('route');
  }

  const activeJob = jobs.find((j) => j.status === 'RUNNING' || j.status === 'QUEUED');

  return (
    <div style={{ minHeight: '100vh', background: C.bg, color: C.text, display: 'flex', flexDirection: 'column', fontSize: 13 }}>
      {/* Top Bar */}
      <header style={{ background: C.nav, borderBottom: `1px solid ${C.border}`, padding: '10px 16px', display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
        <strong style={{ letterSpacing: '0.03em' }}>PS-09 · M10 Multi-Camera Vehicle Re-ID</strong>
        <span style={{ color: C.muted, fontSize: 11, border: `1px solid ${C.border}`, padding: '2px 8px', borderRadius: 4 }}>
          Vehicle-Only · Non-Biometric Safeguard Active
        </span>
        <select
          value={caseId}
          onChange={(e) => { setSelectedCandId(''); setCaseId(e.target.value); }}
          style={{ background: C.surf, color: C.text, border: `1px solid ${C.border}`, padding: '4px 8px', borderRadius: 4 }}
        >
          <option value="">Select case...</option>
          {cases.map((c) => <option key={c.case_id} value={c.case_id}>{c.name} ({c.case_id})</option>)}
        </select>
        <select value={profile} onChange={(e) => setProfile(e.target.value)} style={{ background: C.surf, color: C.text, border: `1px solid ${C.border}`, padding: '4px 8px', borderRadius: 4 }}>
          <option value="fast">FAST (OSNet · 1 crop/track)</option>
          <option value="balanced">BALANCED (OSNet · 3 crops + ColorNorm)</option>
          <option value="maximum_recovery">MAXIMUM RECOVERY (SigLIP2 · 6 crops)</option>
        </select>
        <select value={modelId} onChange={(e) => setModelId(e.target.value)} style={{ background: C.surf, color: C.text, border: `1px solid ${C.border}`, padding: '4px 8px', borderRadius: 4 }}>
          <option value="osnet_ain_x1_0_vehicle_reid">OSNet-AIN x1.0 (OpenVINO)</option>
          <option value="vehicle_reid_siglip2_naflex_512d">SigLIP2-NaFlex 512d (ONNX)</option>
        </select>
        <button onClick={runCorrelation} disabled={!caseId} style={{ background: C.action, color: '#111', border: 'none', padding: '5px 12px', borderRadius: 4, fontWeight: 600, cursor: 'pointer' }}>
          Run Vehicle Correlation
        </button>
        {caseId && (
          <div style={{ marginLeft: 'auto', display: 'flex', gap: 6 }}>
            <button onClick={() => window.open(`/api/m10/cases/${caseId}/export/json`, '_blank')} style={{ background: C.elev, color: C.text, border: `1px solid ${C.border}`, padding: '4px 10px', borderRadius: 4, cursor: 'pointer' }}>Export JSON</button>
            <button onClick={() => window.open(`/api/m10/cases/${caseId}/export/csv`, '_blank')} style={{ background: C.elev, color: C.text, border: `1px solid ${C.border}`, padding: '4px 10px', borderRadius: 4, cursor: 'pointer' }}>Export CSV</button>
          </div>
        )}
      </header>

      {/* Secondary Workspace Navigation */}
      <nav style={{ background: C.nav, borderBottom: `1px solid ${C.border}`, padding: '0 16px', display: 'flex', gap: 4 }}>
        {TABS.map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            style={{
              background: tab === t.id ? C.elev : 'transparent',
              color: tab === t.id ? C.text : C.muted,
              border: 'none',
              borderBottom: tab === t.id ? `2px solid ${C.action}` : '2px solid transparent',
              padding: '9px 14px',
              cursor: 'pointer',
              fontSize: 12.5,
            }}
          >
            {t.label}
          </button>
        ))}
      </nav>

      {/* Main Content */}
      <main style={{ flex: 1, padding: 16, overflowY: 'auto' }}>
        {tab === 'cameras' && (
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
            <section style={{ background: C.surf, border: `1px solid ${C.border}`, borderRadius: 6, padding: 14 }}>
              <h3 style={{ marginTop: 0 }}>Case Setup & Camera Registry</h3>
              <div style={{ display: 'flex', gap: 8, marginBottom: 12 }}>
                <input placeholder="New case name" value={newCaseName} onChange={(e) => setNewCaseName(e.target.value)} style={{ flex: 1, background: C.bg, color: C.text, border: `1px solid ${C.border}`, padding: 6 }} />
                <button onClick={async () => { if (!newCaseName) return; const d = await api('/api/m10/cases', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: newCaseName }) }); setNewCaseName(''); await loadCases(); setCaseId(d.case.case_id); }} style={{ background: C.action, color: '#111', border: 'none', padding: '6px 12px', cursor: 'pointer' }}>Create Case</button>
              </div>
              <div style={{ display: 'flex', gap: 8, marginBottom: 14 }}>
                <input placeholder="Camera name" value={newCamName} onChange={(e) => setNewCamName(e.target.value)} style={{ flex: 1, background: C.bg, color: C.text, border: `1px solid ${C.border}`, padding: 6 }} />
                <input placeholder="Location label" value={newCamLoc} onChange={(e) => setNewCamLoc(e.target.value)} style={{ flex: 1, background: C.bg, color: C.text, border: `1px solid ${C.border}`, padding: 6 }} />
                <button onClick={async () => { if (!caseId || !newCamName) return; await api(`/api/m10/cases/${caseId}/cameras`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: newCamName, location_label: newCamLoc }) }); setNewCamName(''); setNewCamLoc(''); await refreshCase(caseId); }} style={{ background: C.elev, color: C.text, border: `1px solid ${C.border}`, padding: '6px 12px', cursor: 'pointer' }}>Add Camera</button>
              </div>
              {(bundle?.cameras || []).map((c: any) => (
                <div key={c.camera_id} style={{ borderTop: `1px solid ${C.border}`, padding: '8px 0', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <div>
                    <strong>{c.name}</strong> <span style={{ color: C.muted, fontFamily: 'monospace', fontSize: 11 }}>{c.camera_id}</span>
                    <div style={{ color: C.muted, fontSize: 12 }}>{c.location_label || 'No location'} · Clock: {c.clock_config?.mode} ({c.clock_config?.offset_seconds}s, {c.clock_config?.drift_rate_ppm} ppm)</div>
                  </div>
                  <button onClick={async () => { await api(`/api/m10/cases/${caseId}/cameras/${c.camera_id}`, { method: 'DELETE' }); await refreshCase(caseId); }} style={{ background: 'transparent', color: C.bad, border: `1px solid ${C.border}`, padding: '3px 8px', cursor: 'pointer' }}>Remove</button>
                </div>
              ))}
            </section>
            <section style={{ background: C.surf, border: `1px solid ${C.border}`, borderRadius: 6, padding: 14 }}>
              <h3 style={{ marginTop: 0 }}>Recordings & Camera Topology</h3>
              <div style={{ display: 'flex', gap: 6, marginBottom: 12, flexWrap: 'wrap' }}>
                <select value={recCamId} onChange={(e) => setRecCamId(e.target.value)} style={{ background: C.bg, color: C.text, border: `1px solid ${C.border}`, padding: 6 }}>
                  <option value="">Camera...</option>
                  {(bundle?.cameras || []).map((c: any) => <option key={c.camera_id} value={c.camera_id}>{c.name}</option>)}
                </select>
                <input placeholder="Local video file path" value={recPath} onChange={(e) => setRecPath(e.target.value)} style={{ flex: 1, background: C.bg, color: C.text, border: `1px solid ${C.border}`, padding: 6 }} />
                <input placeholder="Start UTC ISO" value={recStartIso} onChange={(e) => setRecStartIso(e.target.value)} style={{ width: 170, background: C.bg, color: C.text, border: `1px solid ${C.border}`, padding: 6 }} />
                <button onClick={async () => { if (!caseId || !recCamId || !recPath) return; await api(`/api/m10/cases/${caseId}/recordings`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ camera_id: recCamId, file_path: recPath, recording_start_iso: recStartIso || null }) }); setRecPath(''); await refreshCase(caseId); }} style={{ background: C.elev, color: C.text, border: `1px solid ${C.border}`, padding: '6px 12px', cursor: 'pointer' }}>Link Video</button>
              </div>
              {(bundle?.recordings || []).map((r: any) => (
                <div key={r.recording_id} style={{ borderTop: `1px solid ${C.border}`, padding: '6px 0', fontSize: 12 }}>
                  <div style={{ fontFamily: 'monospace' }}>{r.file_path}</div>
                  <div style={{ color: C.muted }}>{r.width}x{r.height} @ {r.fps}fps · {r.duration_seconds?.toFixed(2)}s · SHA {r.source_sha256.slice(0, 12)}… · Start {r.recording_start_iso || 'UNSET'}</div>
                </div>
              ))}
              <h4 style={{ marginBottom: 6 }}>Topology Edges ({bundle?.topology_edges?.length || 0})</h4>
              {(bundle?.topology_edges || []).map((e: any) => (
                <div key={e.edge_id} style={{ color: C.muted, fontSize: 12, padding: '3px 0' }}>
                  {e.from_camera_id} ↔ {e.to_camera_id} · Transit window [{e.min_travel_seconds}s, {e.max_travel_seconds}s]
                </div>
              ))}
            </section>
          </div>
        )}

        {tab === 'sync' && (
          <section style={{ background: C.surf, border: `1px solid ${C.border}`, borderRadius: 6, padding: 14 }}>
            <h3 style={{ marginTop: 0 }}>Synchronized Multi-Camera Time Inspection</h3>
            <div style={{ display: 'flex', gap: 10, alignItems: 'center', marginBottom: 14 }}>
              <label>Global Epoch (s):</label>
              <input value={syncEpochS} onChange={(e) => setSyncEpochS(e.target.value)} style={{ background: C.bg, color: C.text, border: `1px solid ${C.border}`, padding: 6, width: 180, fontFamily: 'monospace' }} />
              <span style={{ color: C.muted }}>Unrecorded gaps remain visibly marked as NO RECORDING AT TIME.</span>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(280px, 1fr))', gap: 12 }}>
              {(bundle?.recordings || []).map((r: any) => (
                <div key={r.recording_id} style={{ background: C.elev, border: `1px solid ${C.border}`, borderRadius: 4, padding: 8 }}>
                  <div style={{ fontWeight: 600, marginBottom: 6 }}>{r.camera_id} · {r.recording_id}</div>
                  {syncEpochS ? (
                    <img
                      src={`/api/m10/recordings/${r.recording_id}/frame_at_time?global_time_s=${encodeURIComponent(syncEpochS)}&as_jpeg=true`}
                      alt="Synced frame (or NO RECORDING)"
                      style={{ width: '100%', height: 170, objectFit: 'contain', background: '#0e0e0e' }}
                    />
                  ) : <div style={{ height: 170, display: 'flex', alignItems: 'center', justifyContent: 'center', color: C.muted }}>Set Global Epoch to preview</div>}
                </div>
              ))}
            </div>
          </section>
        )}

        {tab === 'candidates' && (
          <div style={{ background: C.surf, border: `1px solid ${C.border}`, borderRadius: 6, overflow: 'hidden' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12.5 }}>
              <thead>
                <tr style={{ background: C.elev, textAlign: 'left', color: C.muted }}>
                  <th style={{ padding: 10 }}>Candidate</th>
                  <th style={{ padding: 10 }}>Query Cam · Track</th>
                  <th style={{ padding: 10 }}>Target Cam · Track</th>
                  <th style={{ padding: 10 }}>Appearance (Raw / Norm)</th>
                  <th style={{ padding: 10 }}>Temporal Feasibility</th>
                  <th style={{ padding: 10 }}>Plate Evidence</th>
                  <th style={{ padding: 10 }}>Score</th>
                  <th style={{ padding: 10 }}>Status</th>
                  <th style={{ padding: 10 }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {candidates.map((c) => (
                  <tr key={c.candidate_id} style={{ borderTop: `1px solid ${C.border}`, background: selectedCand?.candidate_id === c.candidate_id ? '#2a2a2a' : 'transparent' }}>
                    <td style={{ padding: 10, fontFamily: 'monospace' }}>#{c.rank} · {c.candidate_id.slice(0, 12)}</td>
                    <td style={{ padding: 10 }}>{c.query_camera_name} (#{c.query_local_track_id})</td>
                    <td style={{ padding: 10 }}>{c.target_camera_name} (#{c.target_local_track_id})</td>
                    <td style={{ padding: 10, fontFamily: 'monospace' }}>{c.score.raw_appearance_similarity.toFixed(3)} / {c.score.normalized_appearance_similarity != null ? c.score.normalized_appearance_similarity.toFixed(3) : '—'}</td>
                    <td style={{ padding: 10, color: c.temporal.status === 'TEMPORALLY_INCOMPATIBLE' ? C.bad : c.temporal.status === 'TEMPORALLY_COMPATIBLE' ? C.ok : C.warn }}>{c.temporal.status}</td>
                    <td style={{ padding: 10 }}>{c.score.plate_match_status}</td>
                    <td style={{ padding: 10, fontWeight: 700, fontFamily: 'monospace' }}>{c.score.final_rank_score.toFixed(3)}</td>
                    <td style={{ padding: 10 }}>{c.review_status}</td>
                    <td style={{ padding: 10, display: 'flex', gap: 6 }}>
                      <button onClick={() => { setSelectedCandId(c.candidate_id); setTab('compare'); }} style={{ background: C.elev, color: C.text, border: `1px solid ${C.border}`, padding: '3px 8px', cursor: 'pointer' }}>Inspect</button>
                      <button onClick={() => loadRoute(c.query_global_track_uid)} style={{ background: C.elev, color: C.text, border: `1px solid ${C.border}`, padding: '3px 8px', cursor: 'pointer' }}>Route</button>
                    </td>
                  </tr>
                ))}
                {!candidates.length && <tr><td colSpan={9} style={{ padding: 24, textAlign: 'center', color: C.muted }}>No candidate associations computed yet. Select a case with 2+ cameras and run vehicle correlation.</td></tr>}
              </tbody>
            </table>
          </div>
        )}

        {tab === 'compare' && (
          selectedCand ? (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 340px', gap: 16 }}>
              <section style={{ background: C.surf, border: `1px solid ${C.border}`, borderRadius: 6, padding: 14 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 12 }}>
                  <strong>Side-by-Side Candidate Inspection · {selectedCand.candidate_id}</strong>
                  <span style={{ color: C.warn }}>Decision-support lead only — human confirmation required</span>
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
                  {[tracksByUid[selectedCand.query_global_track_uid], tracksByUid[selectedCand.target_global_track_uid]].map((tr, i) => (
                    <div key={i} style={{ background: C.elev, border: `1px solid ${C.border}`, borderRadius: 4, padding: 12 }}>
                      <div style={{ fontWeight: 600, marginBottom: 6 }}>{i === 0 ? 'QUERY' : 'CANDIDATE'}: {tr?.camera_name} (Track #{tr?.local_track_id})</div>
                      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, marginBottom: 8 }}>
                        <div>
                          <div style={{ fontSize: 11, color: C.muted }}>Original Crop</div>
                          {tr?.representative_crop_path && <img src={`/api/m10/crop?path=${encodeURIComponent(tr.representative_crop_path)}`} style={{ width: '100%', height: 150, objectFit: 'contain', background: '#0e0e0e' }} />}
                        </div>
                        <div>
                          <div style={{ fontSize: 11, color: C.muted }}>Color-Normalized View</div>
                          {tr?.representative_norm_crop_path && <img src={`/api/m10/crop?path=${encodeURIComponent(tr.representative_norm_crop_path)}`} style={{ width: '100%', height: 150, objectFit: 'contain', background: '#0e0e0e' }} />}
                        </div>
                      </div>
                      <div style={{ fontSize: 12, color: C.muted }}>Global Time: {tr?.global_start_iso || 'UNSYNCHRONIZED'}</div>
                      <div style={{ fontSize: 12, color: C.muted }}>Plate: {tr?.plate?.top_text || tr?.plate?.partial_pattern || 'None / Unreadable'} ({tr?.plate?.status || 'N/A'})</div>
                    </div>
                  ))}
                </div>
                <div style={{ marginTop: 14, background: C.elev, padding: 10, borderRadius: 4 }}>
                  <strong>Explainable Score Breakdown</strong>
                  <ul style={{ margin: '6px 0 0 18px', color: C.muted }}>
                    {(selectedCand.score.reasons || []).map((r: string, i: number) => <li key={i}>{r}</li>)}
                  </ul>
                </div>
              </section>
              <aside style={{ background: C.surf, border: `1px solid ${C.border}`, borderRadius: 6, padding: 14 }}>
                <h4 style={{ marginTop: 0 }}>Investigator Decision</h4>
                <div style={{ marginBottom: 8 }}>Current Status: <strong>{selectedCand.review_status}</strong></div>
                <textarea value={reviewNote} onChange={(e) => setReviewNote(e.target.value)} placeholder="Investigator review note / visual evidence checked..." style={{ width: '100%', height: 80, background: C.bg, color: C.text, border: `1px solid ${C.border}`, padding: 8, marginBottom: 10, boxSizing: 'border-box' }} />
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                  <button onClick={() => submitReview('ASSOCIATION_ACCEPTED')} style={{ background: C.ok, color: '#111', border: 'none', padding: 8, fontWeight: 600, cursor: 'pointer' }}>Accept</button>
                  <button onClick={() => submitReview('ASSOCIATION_REJECTED')} style={{ background: C.bad, color: '#111', border: 'none', padding: 8, fontWeight: 600, cursor: 'pointer' }}>Reject</button>
                  <button onClick={() => submitReview('UNRESOLVED')} style={{ background: C.elev, color: C.text, border: `1px solid ${C.border}`, padding: 8, cursor: 'pointer' }}>Unresolved</button>
                  <button onClick={() => submitReview('CONFLICTING_EVIDENCE')} style={{ background: C.warn, color: '#111', border: 'none', padding: 8, fontWeight: 600, cursor: 'pointer' }}>Conflict</button>
                </div>
                <button onClick={() => window.open(`/api/m10/cases/${caseId}/export/png?candidate_id=${encodeURIComponent(selectedCand.candidate_id)}`, '_blank')} style={{ marginTop: 12, width: '100%', background: C.elev, color: C.text, border: `1px solid ${C.border}`, padding: 8, cursor: 'pointer' }}>Export Comparison PNG</button>
              </aside>
            </div>
          ) : <div style={{ color: C.muted }}>Select a candidate row first to inspect side by side.</div>
        )}

        {tab === 'timeline' && (
          <section style={{ background: C.surf, border: `1px solid ${C.border}`, borderRadius: 6, padding: 14 }}>
            <h3 style={{ marginTop: 0 }}>Cross-Camera Event Timeline ({timeline?.counts?.synchronized || 0} synchronized · {timeline?.counts?.unsynchronized || 0} unsynchronized)</h3>
            {(timeline?.synchronized_events || []).map((e: any) => (
              <div key={e.event_id} style={{ borderTop: `1px solid ${C.border}`, padding: '8px 0', display: 'flex', justifyContent: 'space-between' }}>
                <div>
                  <strong>{e.label}</strong>
                  <div style={{ color: C.muted, fontSize: 12 }}>{e.event_type} · {e.camera_name}</div>
                </div>
                <div style={{ fontFamily: 'monospace', textAlign: 'right' }}>
                  <div>{e.global_start_iso}</div>
                  <div style={{ fontSize: 11, color: C.muted }}>±{e.timing_uncertainty_seconds}s</div>
                </div>
              </div>
            ))}
          </section>
        )}

        {tab === 'route' && (
          <section style={{ background: C.surf, border: `1px solid ${C.border}`, borderRadius: 6, padding: 14 }}>
            <h3 style={{ marginTop: 0 }}>Multi-Hypothesis Schematic Route View</h3>
            <p style={{ color: C.muted }}>{routeData?.schematic_only_notice || 'Click Route on any candidate in Vehicle Candidates to inspect its schematic sequence.'}</p>
            {(routeData?.hypotheses || []).map((h: any) => (
              <div key={h.hypothesis_id} style={{ background: C.elev, border: `1px solid ${C.border}`, borderRadius: 4, padding: 12, marginBottom: 10 }}>
                <strong>{h.title}</strong> <span style={{ color: C.muted }}>· {h.status} · {h.confidence_note}</span>
                <div style={{ display: 'flex', gap: 10, alignItems: 'center', marginTop: 10, flexWrap: 'wrap' }}>
                  {(h.steps || []).map((s: any, idx: number) => (
                    <div key={idx} style={{ background: s.is_gap_unknown ? '#191919' : C.surf, border: `1px ${s.is_gap_unknown ? 'dashed' : 'solid'} ${C.border}`, padding: '8px 12px', borderRadius: 4 }}>
                      <div style={{ fontWeight: 600 }}>{s.camera_name}</div>
                      <div style={{ fontSize: 11, color: C.muted }}>{s.is_gap_unknown ? `Transit gap: ${s.transit_gap_seconds ?? '?'}s` : s.global_start_iso}</div>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </section>
        )}

        {tab === 'history' && (
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
            <section style={{ background: C.surf, border: `1px solid ${C.border}`, borderRadius: 6, padding: 14 }}>
              <h3 style={{ marginTop: 0 }}>Investigator Review Audit Log ({reviews.length})</h3>
              {reviews.map((r) => (
                <div key={r.review_id} style={{ borderTop: `1px solid ${C.border}`, padding: '8px 0', fontSize: 12 }}>
                  <div><strong>{r.previous_status} → {r.status}</strong> ({r.candidate_id})</div>
                  <div style={{ color: C.muted }}>{r.reviewer_id} · {r.reviewed_at_utc} · {r.note}</div>
                </div>
              ))}
            </section>
            <section style={{ background: C.surf, border: `1px solid ${C.border}`, borderRadius: 6, padding: 14 }}>
              <h3 style={{ marginTop: 0 }}>Local Person Bookmarks (Strictly Non-Biometric: {bookmarks.length})</h3>
              <p style={{ color: C.muted, fontSize: 12 }}>Automated cross-camera person identification is blocked by safety policy. Only recording-local observations are logged.</p>
              {bookmarks.map((b) => (
                <div key={b.bookmark_id} style={{ borderTop: `1px solid ${C.border}`, padding: '8px 0', fontSize: 12 }}>
                  <div><strong>{b.camera_id}</strong> · Frame {b.frame_index}</div>
                  <div style={{ color: C.muted }}>{b.note}</div>
                </div>
              ))}
            </section>
          </div>
        )}
      </main>

      {/* Bottom Status Tray */}
      <footer style={{ background: C.nav, borderTop: `1px solid ${C.border}`, padding: '6px 16px', display: 'flex', justifyContent: 'space-between', fontSize: 12, color: C.muted }}>
        <span>{statusMsg}</span>
        <span>
          {activeJob ? `${activeJob.stage}: ${activeJob.progress_pct}% (${activeJob.message})` : `Tracks: ${tracks.length} · Candidates: ${candidates.length} · Schema: ps09.m10.v1`}
        </span>
      </footer>
    </div>
  );
}
