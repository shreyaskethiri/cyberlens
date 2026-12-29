import React, { useState } from 'react';
import {
  AlertTriangle,
  Cpu,
  Download,
  FileSearch,
  FolderPlus,
  RotateCcw,
  ShieldCheck,
  Sliders,
  Upload,
} from 'lucide-react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { useWorkbenchStore } from '../state/WorkbenchStoreContext';
import {
  ProcessingHistoryView,
  SettingsView,
  SystemDiagnosticsView,
  VerificationReportsView,
} from './HistoryReportsDiagnosticsSettings';
import { M1IngestionView, M2IntegrityView } from './M1AndM2Views';
import { StatusBadge } from './ForensicBadges';

export const CyberlensCasesView: React.FC = () => {
  const { notify } = useWorkbenchFeedback();
  const {
    state,
    activeSession,
    activeEvidence,
    refreshAll,
    selectEvidenceItem,
    setActiveNav,
    setAnalysisSubView,
  } = useWorkbenchStore();

  const [newCaseName, setNewCaseName] = useState('');
  const [filePath, setFilePath] = useState('');
  const [busy, setBusy] = useState(false);
  const [devFixturesOpen, setDevFixturesOpen] = useState(false);
  const [scenario, setScenario] = useState('shake_grid');

  const ensureSession = async () => {
    if (activeSession) return activeSession.session_id;
    const s = await workbenchApi.createSession('Local case', 'PS-09 Workbench');
    return s.session_id;
  };

  const handleImport = async () => {
    if (!filePath.trim()) return;
    setBusy(true);
    try {
      const sid = await ensureSession();
      await workbenchApi.importVideo(sid, filePath.trim());
      setFilePath('');
      await refreshAll();
      notify('Imported source recording read-only.', 'success');
    } catch (e: any) {
      notify(e.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleUpload = async (files: FileList | null) => {
    const arr = files ? Array.from(files) : [];
    if (!arr.length) return;
    setBusy(true);
    try {
      const sid = await ensureSession();
      for (const f of arr) {
        await workbenchApi.uploadVideo(sid, f);
      }
      await refreshAll();
      notify(`Imported ${arr.length} file(s) cleanly.`, 'success');
    } catch (e: any) {
      notify(e.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const sessions = Object.values(state?.sessions || {});

  return (
    <div style={{ flex: 1, overflowY: 'auto', padding: 20, display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 18, fontWeight: 600 }}>Cases &amp; recordings</h1>
          <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 2 }}>
            Manage investigation cases, add read-only recordings, or verify source metadata.
          </div>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          {activeSession && (
            <>
              <button
                type="button"
                className="btn btn-sm"
                title="Download consolidated M1–M10 technical summary (HTML — not a BSA Sec 63 court certificate)"
                onClick={() => window.open(workbenchApi.exportSessionSummaryUrl(activeSession.session_id, 'html'), '_blank')}
              >
                <Download size={13} /> Case Summary (HTML)
              </button>
              <button
                type="button"
                className="btn btn-sm"
                title="Download consolidated M1–M10 technical summary (Markdown)"
                onClick={() => window.open(workbenchApi.exportSessionSummaryUrl(activeSession.session_id, 'md'), '_blank')}
              >
                MD
              </button>
              <button
                type="button"
                className="btn btn-sm"
                title="Download consolidated M1–M10 technical summary (JSON)"
                onClick={() => window.open(workbenchApi.exportSessionSummaryUrl(activeSession.session_id, 'json'), '_blank')}
              >
                JSON
              </button>
            </>
          )}
          <input
            type="text"
            className="input"
            placeholder="New case name..."
            value={newCaseName}
            onChange={(e) => setNewCaseName(e.target.value)}
            style={{ width: 190, minHeight: 34 }}
          />
          <button
            type="button"
            className="btn btn-sm btn-primary"
            disabled={!newCaseName.trim()}
            onClick={async () => {
              await workbenchApi.createSession(newCaseName.trim(), 'Investigation Case');
              setNewCaseName('');
              await refreshAll();
              notify('Created case.', 'success');
            }}
          >
            <FolderPlus size={13} /> New case
          </button>
        </div>
      </div>

      {/* Add Recording Panel */}
      <div className="panel" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ fontSize: 13, fontWeight: 600 }}>Add footage to active case</div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <label className="btn btn-sm" style={{ cursor: 'pointer' }}>
            <Upload size={13} /> Upload MP4 / Image
            <input type="file" accept="video/*,image/*" multiple style={{ display: 'none' }} onChange={(e) => handleUpload(e.target.files)} />
          </label>
          <input
            type="text"
            className="input mono"
            style={{ flex: 1, minWidth: 240, minHeight: 34, fontSize: 12 }}
            placeholder="Open local read-only file path..."
            value={filePath}
            onChange={(e) => setFilePath(e.target.value)}
          />
          <button type="button" className="btn btn-sm btn-primary" disabled={busy || !filePath.trim()} onClick={handleImport}>
            Open
          </button>
        </div>
      </div>

      {/* Case List & Evidence */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: 12 }}>
        {sessions.map((s) => (
          <div key={s.session_id} className="panel" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontWeight: 600, fontSize: 13.5 }}>{s.session_name}</span>
              <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>{s.evidence_items.length} clips</span>
            </div>
            {s.evidence_items.map((ev) => {
              const selected = activeEvidence?.evidence_id === ev.evidence_id;
              return (
                <div
                  key={ev.evidence_id}
                  className="panel-elevated"
                  style={{
                    padding: '8px 10px',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    gap: 8,
                    borderColor: selected ? 'var(--accent-border)' : 'var(--border-subtle)',
                  }}
                >
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontSize: 12.5, fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {ev.filename}
                    </div>
                    <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                      {ev.width || '?'}×{ev.height || '?'} · {ev.video_codec || 'MP4'} · SHA {String(ev.sha256 || '').slice(0, 10)}
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: 5 }}>
                    <button
                      type="button"
                      className="btn btn-xs btn-primary"
                      onClick={async () => {
                        await selectEvidenceItem(s.session_id, ev.evidence_id);
                        setAnalysisSubView('setup');
                        setActiveNav('analysis');
                      }}
                    >
                      Analyze
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        ))}
      </div>

      {/* Strictly Separated Developer Test Fixtures (Slide 11) */}
      <div className="panel" style={{ padding: 12 }}>
        <button
          type="button"
          className="btn btn-xs"
          onClick={() => setDevFixturesOpen((v) => !v)}
        >
          {devFixturesOpen ? 'Hide Developer Fixtures' : 'Developer test fixtures (synthetic)'}
        </button>
        {devFixturesOpen && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 10 }}>
            <select className="select" value={scenario} onChange={(e) => setScenario(e.target.value)} style={{ minHeight: 32 }}>
              <option value="shake_grid">Camera Shake Grid (24f)</option>
              <option value="clean_static">Clean Static Reference (24f)</option>
            </select>
            <button
              type="button"
              className="btn btn-sm"
              disabled={busy}
              onClick={async () => {
                setBusy(true);
                try {
                  const sid = await ensureSession();
                  await workbenchApi.generateSynthetic(sid, scenario, 24, 25);
                  await refreshAll();
                  notify('Generated synthetic clip inside Developer Fixtures.', 'success');
                } finally {
                  setBusy(false);
                }
              }}
            >
              Generate synthetic clip
            </button>
          </div>
        )}
      </div>
    </div>
  );
};

export const CyberlensHistoryView: React.FC = () => {
  const { jobs, results, overview, cancelBackendJob, retryBackendJob, selectResultForDisplay, setActiveNav, setAnalysisSubView, setSelectedDetectionResultId } = useWorkbenchStore();
  const [filter, setFilter] = useState<'all' | 'active' | 'succeeded' | 'failed'>('all');

  const filteredJobs = jobs.filter((j) => {
    if (filter === 'active') return ['QUEUED', 'PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status);
    if (filter === 'succeeded') return j.status === 'SUCCEEDED' || j.status === 'PARTIAL_FAILURE';
    if (filter === 'failed') return j.status === 'FAILED' || j.status === 'CANCELLED';
    return true;
  });

  return (
    <div style={{ flex: 1, overflowY: 'auto', padding: 20, display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 18, fontWeight: 600 }}>History &amp; saved runs</h1>
          <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 2 }}>
            Monitor active background execution, review saved versions, cancel or retry jobs.
          </div>
        </div>
        <div className="wb-seg-group">
          {(['all', 'active', 'succeeded', 'failed'] as const).map((k) => (
            <button key={k} type="button" className={`wb-seg-btn ${filter === k ? 'active' : ''}`} onClick={() => setFilter(k)}>
              {k.charAt(0).toUpperCase() + k.slice(1)}
            </button>
          ))}
        </div>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
        {filteredJobs.map((j) => (
          <div key={j.job_id} className="panel" style={{ padding: '10px 14px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
            <div style={{ minWidth: 0 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <span style={{ fontWeight: 600, fontSize: 13 }}>{j.display_name}</span>
                <StatusBadge
                  label={j.status}
                  tone={j.status === 'SUCCEEDED' ? 'green' : j.status === 'FAILED' ? 'red' : 'amber'}
                />
              </div>
              <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)', marginTop: 2 }}>
                {j.scope_summary} · {j.elapsed_sec ? `${j.elapsed_sec.toFixed(1)}s` : `~${Math.round(j.progress_pct || 0)}% estimated`} · {j.input_label}
              </div>
              {j.error_message && (
                <div style={{ fontSize: 11.5, color: 'var(--status-error)', marginTop: 3 }}>
                  <AlertTriangle size={11} /> {j.error_message}
                </div>
              )}
            </div>

            <div style={{ display: 'flex', gap: 6 }}>
              {['QUEUED', 'PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status) && (
                <button type="button" className="btn btn-xs btn-danger" onClick={() => cancelBackendJob(j.job_id)}>
                  Cancel
                </button>
              )}
              {['FAILED', 'CANCELLED', 'INTERRUPTED'].includes(j.status) && (
                <button type="button" className="btn btn-xs" onClick={() => retryBackendJob(j.job_id)}>
                  <RotateCcw size={11} /> Retry
                </button>
              )}
              {j.result_id && (
                <button
                  type="button"
                  className="btn btn-xs btn-primary"
                  onClick={() => {
                    const matched = results.find((r) => r.result_id === j.result_id);
                    if (matched) {
                      setSelectedDetectionResultId(matched.result_id);
                      selectResultForDisplay(matched);
                      setAnalysisSubView('review');
                      setActiveNav('analysis');
                    }
                  }}
                >
                  Open in Review
                </button>
              )}
            </div>
          </div>
        ))}
      </div>

      {overview?.history?.length > 0 && (
        <div className="panel" style={{ padding: 12 }}>
          <ProcessingHistoryView history={overview.history} />
        </div>
      )}
    </div>
  );
};

export const CyberlensReportsView: React.FC = () => {
  const { activeSession, activeEvidence, setInspector } = useWorkbenchStore();
  const { notify } = useWorkbenchFeedback();
  const [tab, setTab] = useState<'reports' | 'integrity' | 'models'>('reports');

  return (
    <div style={{ flex: 1, overflowY: 'auto', padding: 20, display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <h1 style={{ margin: 0, fontSize: 18, fontWeight: 600 }}>Reports &amp; integrity</h1>
        <div className="wb-seg-group">
          <button type="button" className={`wb-seg-btn ${tab === 'reports' ? 'active' : ''}`} onClick={() => setTab('reports')}>
            <FileSearch size={12} /> Validation Reports
          </button>
          <button type="button" className={`wb-seg-btn ${tab === 'integrity' ? 'active' : ''}`} onClick={() => setTab('integrity')}>
            <ShieldCheck size={12} /> Source Verification
          </button>
          <button type="button" className={`wb-seg-btn ${tab === 'models' ? 'active' : ''}`} onClick={() => setTab('models')}>
            <Cpu size={12} /> Models &amp; Hardware
          </button>
        </div>
      </div>

      {tab === 'reports' && <VerificationReportsView />}
      {tab === 'integrity' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <M1IngestionView activeSession={activeSession} activeEvidence={activeEvidence} onInspect={setInspector} onNote={(m) => notify(m, 'neutral')} />
          <M2IntegrityView activeSession={activeSession} activeEvidence={activeEvidence} onInspect={setInspector} onNote={(m) => notify(m, 'neutral')} />
        </div>
      )}
      {tab === 'models' && <SystemDiagnosticsView />}
    </div>
  );
};

export const CyberlensSettingsView: React.FC = () => {
  const { notify } = useWorkbenchFeedback();
  const { state, refreshAll, setGuidedModeActive, setWorkspace, setRestoreTab } = useWorkbenchStore();
  return (
    <div style={{ flex: 1, overflowY: 'auto', padding: 20, display: 'flex', flexDirection: 'column', gap: 16 }}>
      <h1 style={{ margin: 0, fontSize: 18, fontWeight: 600 }}>Settings</h1>
      <SettingsView state={state} onRefreshState={refreshAll} onNote={(m) => notify(m, 'neutral')} />

      {/* Collapsible Specialist Escape Hatch (Slide 2 & 11) */}
      <div className="panel" style={{ padding: 14, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
        <div>
          <div style={{ fontWeight: 600, fontSize: 13.5 }}>Specialist &amp; Multi-Camera Modules</div>
          <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 2 }}>
            Open individual M4–M10 diagnostic views when specialist inspection is explicitly required.
          </div>
        </div>
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => {
            setGuidedModeActive(false);
            setWorkspace('restore');
            setRestoreTab('visibility');
          }}
        >
          <Sliders size={13} /> Open Specialist Tools
        </button>
      </div>
    </div>
  );
};
