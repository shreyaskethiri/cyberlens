import React, { useEffect, useState } from 'react';
import { CheckCircle2, Download, RefreshCw, Search, ShieldAlert } from 'lucide-react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { useWorkbenchStore } from '../state/WorkbenchStoreContext';
import { HistoryEntry, WorkbenchState } from '../types';
import { EmptyStatePanel, OperationStateCard, PageHeader } from './FeedbackPrimitives';
import { CollapsibleSection, JsonViewer, PaginationControls, StatTile, StatusBadge } from './ForensicBadges';

export const ProcessingHistoryView: React.FC<{ history: HistoryEntry[] }> = ({ history }) => {
  const [query, setQuery] = useState('');
  const [page, setPage] = useState(0);
  const filtered = history.filter(
    (h) =>
      !query.trim() ||
      h.module.toLowerCase().includes(query.toLowerCase()) ||
      h.operation.toLowerCase().includes(query.toLowerCase()) ||
      h.status.toLowerCase().includes(query.toLowerCase()),
  );
  const paged = filtered.slice(page * 7, (page + 1) * 7);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="Run History"
        description={`Audit log of operations performed inside this session (${filtered.length} recorded runs).`}
        actions={
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Search size={15} color="var(--text-secondary)" aria-hidden="true" />
            <input
              aria-label="Filter run history"
              className="input"
              placeholder="Search module, action or status..."
              value={query}
              onChange={(e) => { setQuery(e.target.value); setPage(0); }}
            />
          </div>
        }
      />

      {filtered.length === 0 ? (
        <EmptyStatePanel
          kind="empty"
          title="No matching run history"
          description={history.length === 0 ? 'No processing steps have been executed yet in this session.' : 'Adjust the search filter above to view recorded runs.'}
        />
      ) : (
        <div className="panel" style={{ padding: 14 }}>
          <table className="dense-table">
            <thead><tr><th>Time (UTC)</th><th>Module</th><th>Operation</th><th>Status</th><th>Runtime</th><th>Summary</th></tr></thead>
            <tbody>
              {paged.map((h) => (
                <tr key={h.run_id}>
                  <td className="mono">{h.timestamp_utc.slice(11, 19)}Z</td>
                  <td className="mono">{h.module}</td>
                  <td>{h.operation}</td>
                  <td><StatusBadge label={h.status} /></td>
                  <td className="mono">{Math.round(h.duration_ms)} ms</td>
                  <td style={{ color: 'var(--text-secondary)', fontSize: 13 }}>{h.stderr || h.logs?.[0] || '-'}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <PaginationControls page={page} pageSize={7} totalItems={filtered.length} onPageChange={setPage} />
        </div>
      )}
    </div>
  );
};

export const VerificationReportsView: React.FC = () => {
  const { activeSession } = useWorkbenchStore();
  const [reports, setReports] = useState<any[]>([]);
  const [selected, setSelected] = useState<any>(null);
  const [filterText, setFilterText] = useState('');
  const [page, setPage] = useState(0);

  useEffect(() => {
    workbenchApi.reportsList().then((r) => {
      const list = r.reports || [];
      setReports(list);
      const firstAvail = list.find((item: any) => item.exists) || list[0];
      if (firstAvail && firstAvail.exists) {
        workbenchApi.reportRead(firstAvail.relative_path).then(setSelected).catch(() => {});
      }
    }).catch(() => {});
  }, []);

  const filtered = reports.filter(
    (r) => !filterText || r.title.toLowerCase().includes(filterText.toLowerCase()) || r.relative_path.toLowerCase().includes(filterText.toLowerCase()),
  );
  const paged = filtered.slice(page * 7, (page + 1) * 7);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="Consolidated Case Summary & Verification Reports"
        description="Export a verified M1–M10 technical dossier for the active case or inspect repository acceptance documentation."
        actions={
          activeSession ? (
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <button
                type="button"
                className="btn btn-sm btn-primary"
                onClick={() => window.open(workbenchApi.exportSessionSummaryUrl(activeSession.session_id, 'html'), '_blank')}
              >
                <Download size={13} /> Export Case Dossier (HTML)
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => window.open(workbenchApi.exportSessionSummaryUrl(activeSession.session_id, 'md'), '_blank')}
              >
                Markdown (.md)
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => window.open(workbenchApi.exportSessionSummaryUrl(activeSession.session_id, 'json'), '_blank')}
              >
                JSON
              </button>
            </div>
          ) : undefined
        }
      />
      <div
        className="panel"
        style={{
          padding: '9px 14px',
          borderColor: 'var(--status-warning-border)',
          background: 'var(--status-warning-bg)',
          fontSize: 12.5,
          color: 'var(--status-warning)',
        }}
      >
        <strong>Scope Distinction:</strong> The Consolidated Case Dossier summarizes M1–M10 hashes, findings, and annotations stored in this workbench. It is a <strong>technical summary only — NOT an official BSA 2023 Section 63 court certificate</strong> (Module M12 remains an unimplemented stub).
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(260px, 320px) minmax(0, 1fr)', gap: 16 }}>
        <div className="panel" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 8 }}>
          <input
            aria-label="Filter reports"
            className="input"
            placeholder="Search reports..."
            value={filterText}
            onChange={(e) => { setFilterText(e.target.value); setPage(0); }}
          />
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            {paged.map((r) => {
              const active = selected?.relative_path === r.relative_path;
              return (
                <button
                  type="button"
                  key={r.relative_path}
                  disabled={!r.exists}
                  className="btn btn-sm"
                  style={{
                    justifyContent: 'space-between',
                    textAlign: 'left',
                    opacity: r.exists ? 1 : 0.52,
                    background: active ? 'var(--bg-selected)' : 'var(--bg-elevated)',
                    borderColor: active ? 'var(--border-strong)' : 'var(--border-subtle)',
                  }}
                  onClick={() => r.exists && workbenchApi.reportRead(r.relative_path).then(setSelected).catch(() => {})}
                >
                  <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{r.title}</span>
                  <span className="mono" style={{ color: 'var(--text-secondary)', fontSize: 11 }}>
                    {r.exists ? `${Math.round(r.size_bytes / 1024)}K` : 'Excluded'}
                  </span>
                </button>
              );
            })}
          </div>
          <PaginationControls page={page} pageSize={7} totalItems={filtered.length} onPageChange={setPage} />
        </div>

        <div className="panel" style={{ padding: 14 }}>
          {selected ? (
            <>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, flexWrap: 'wrap', gap: 8 }}>
                <span className="mono" style={{ fontWeight: 600 }}>{selected.relative_path}</span>
                <span className="mono" style={{ color: 'var(--text-secondary)' }}>SHA-256: {selected.sha256.slice(0, 16)}...</span>
              </div>
              <JsonViewer data={selected.content} maxHeight={580} />
            </>
          ) : (
            <div style={{ color: 'var(--text-secondary)', padding: 16 }}>Select a report on the left to inspect its contents.</div>
          )}
        </div>
      </div>
    </div>
  );
};

export const SystemDiagnosticsView: React.FC = () => {
  const { notify } = useWorkbenchFeedback();
  const [pres, setPres] = useState<any>(null);
  const [health, setHealth] = useState<any>(null);
  const [hub, setHub] = useState<any>(null);
  const [m0, setM0] = useState<any>(null);
  const [modelPage, setModelPage] = useState(0);
  const [busy, setBusy] = useState(false);

  const load = (verifyHashes = false) => {
    setBusy(true);
    Promise.all([
      workbenchApi.preservation().then(setPres).catch(() => {}),
      workbenchApi.health().then(setHealth).catch(() => {}),
      workbenchApi.modelsCatalog(verifyHashes).then(setHub).catch(() => {}),
      workbenchApi.m0Environment().then(setM0).catch(() => {}),
    ]).finally(() => setBusy(false));
  };

  useEffect(() => {
    load(false);
  }, []);

  const handleUnload = async (mod?: string) => {
    const res = await workbenchApi.modelsUnload(mod);
    notify(`Released model caches (${mod || 'ALL'}): freed ${res.freed_mb ?? 0} MB -> ${res.rss_after_mb ?? '?'} MB RSS`, 'success');
    load(false);
  };

  const models = hub?.models || [];
  const pagedModels = models.slice(modelPage * 7, (modelPage + 1) * 7);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="System Health, Model Readiness & Core Integrity"
        description="Inspect installed AI model states, manage memory caches, and verify protected core SHA-256 baselines."
        actions={
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button type="button" className="btn" onClick={() => handleUnload()} disabled={busy}>Unload M5–M10 Caches</button>
            <button type="button" className="btn btn-primary" onClick={() => load(true)} disabled={busy}>
              <RefreshCw size={14} aria-hidden="true" /> Verify Weights &amp; Core Hashes
            </button>
          </div>
        }
      />

      {busy && (
        <OperationStateCard
          state="loading"
          title="Verifying system diagnostics"
          detail="Checking protected core baseline SHA-256 digests and AI model readiness."
        />
      )}

      {pres && (
        <div
          className="panel"
          style={{
            padding: 16,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 12,
            borderColor: pres.intact ? 'var(--status-success-border)' : 'var(--status-error-border)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            {pres.intact ? <CheckCircle2 size={20} color="var(--status-success)" aria-hidden="true" /> : <ShieldAlert size={20} color="var(--status-error)" aria-hidden="true" />}
            <div>
              <div style={{ fontWeight: 600, fontSize: 15 }}>
                {pres.intact ? 'Protected Core Baseline Intact' : 'Core File Changes Detected'}
              </div>
              <div style={{ fontSize: 13.5, color: 'var(--text-secondary)' }}>
                <span className="mono">{pres.present_checked_count ?? pres.checked_count}</span> present checked · <span className="mono">{pres.modified_count}</span> modified · <span className="mono">{pres.excluded_distribution_count ?? 0}</span> distribution-excluded · <span className="mono">{pres.concurrent_external_m4_count || 0}</span> concurrent M4 files
              </div>
            </div>
          </div>
          <StatusBadge label={pres.intact ? '100% Preserved' : 'Check Needed'} tone={pres.intact ? 'green' : 'red'} />
        </div>
      )}

      {hub && (
        <div className="panel" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
            <h2 className="ui-section-title">Unified M5–M10 Model Registry ({hub.total_models} Models)</h2>
            <StatusBadge label={`Process RSS: ${hub.process_rss_mb} MB`} tone="slate" />
          </div>
          <table className="dense-table">
            <thead><tr><th>Module</th><th>Model ID</th><th>Task</th><th>Tier</th><th>Disk Status</th><th>Memory State</th></tr></thead>
            <tbody>
              {pagedModels.map((m: any) => (
                <tr key={`${m.module}-${m.model_id}`}>
                  <td className="mono">{m.module}</td>
                  <td className="mono">{m.model_id}</td>
                  <td>{m.task}</td>
                  <td><StatusBadge label={m.tier} tone={m.tier === 'lead' ? 'amber' : 'slate'} /></td>
                  <td><StatusBadge label={m.exists ? 'Installed' : 'Not installed'} tone={m.exists ? 'green' : 'red'} /></td>
                  <td><StatusBadge label={m.loaded_in_cache ? 'Ready in memory' : 'Not loaded'} tone={m.loaded_in_cache ? 'green' : 'slate'} /></td>
                </tr>
              ))}
            </tbody>
          </table>
          <PaginationControls page={modelPage} pageSize={7} totalItems={models.length} onPageChange={setModelPage} />
        </div>
      )}

      {pres && m0 && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: 12 }}>
          <StatTile label="Files Verified" value={pres.checked_count} />
          <StatTile label="Python Runtime" value={m0.python_version?.split(' ')[0] || 'Python'} />
          <StatTile label="FFmpeg" value={m0.binaries?.ffmpeg?.available ? 'Ready' : 'Missing'} tone={m0.binaries?.ffmpeg?.available ? 'green' : 'red'} />
          <StatTile label="Backend Status" value={health?.status || 'Healthy'} tone="green" />
        </div>
      )}

      <CollapsibleSection title="Show Technical Details (Raw Health, SHA-256 Preservation & M0 Environment)">
        <JsonViewer data={{ health, preservation: pres, model_hub: hub, environment: m0 }} maxHeight={320} />
      </CollapsibleSection>
    </div>
  );
};

export const SettingsView: React.FC<{
  state: WorkbenchState | null;
  onRefreshState: () => Promise<void>;
  onNote: (msg: string) => void;
}> = ({ state, onRefreshState, onNote }) => {
  const [fps, setFps] = useState(state?.preferences?.default_playback_fps ?? 25);
  const [rightW, setRightW] = useState(state?.preferences?.right_panel_width ?? 340);
  const [bottomH, setBottomH] = useState(state?.preferences?.bottom_panel_height ?? 236);
  const [busy, setBusy] = useState(false);

  const save = async () => {
    setBusy(true);
    try {
      await workbenchApi.savePreferences({
        default_playback_fps: Number(fps),
        right_panel_width: Number(rightW),
        bottom_panel_height: Number(bottomH),
      });
      await onRefreshState();
      onNote('Settings saved.');
    } finally {
      setBusy(false);
    }
  };

  const resetDefaults = () => {
    setFps(25);
    setRightW(340);
    setBottomH(236);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="Workbench Settings"
        description="Configure playback defaults, drawer dimensions, and inspect keyboard navigation shortcuts."
        actions={
          <div style={{ display: 'flex', gap: 8 }}>
            <button type="button" className="btn" onClick={resetDefaults}>Reset Defaults</button>
            <button type="button" className="btn btn-primary" onClick={save} disabled={busy}>
              {busy ? 'Saving...' : 'Save Settings'}
            </button>
          </div>
        }
      />

      <div className="panel" style={{ padding: 16, maxWidth: 520, display: 'flex', flexDirection: 'column', gap: 14 }}>
        <label style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
          <span>Default Playback FPS</span>
          <input type="number" className="input mono" style={{ width: 120 }} min={1} max={120} value={fps} onChange={(e) => setFps(Number(e.target.value))} />
        </label>
        <label style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
          <span>Technical Details Drawer Width (px)</span>
          <input type="number" className="input mono" style={{ width: 120 }} min={260} max={600} value={rightW} onChange={(e) => setRightW(Number(e.target.value))} />
        </label>
        <label style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
          <span>Job & Activity Tray Height (px)</span>
          <input type="number" className="input mono" style={{ width: 120 }} min={160} max={480} value={bottomH} onChange={(e) => setBottomH(Number(e.target.value))} />
        </label>
      </div>

      <CollapsibleSection title="Keyboard Shortcuts Reference">
        <table className="dense-table">
          <thead><tr><th>Shortcut</th><th>Action</th></tr></thead>
          <tbody>
            <tr><td className="mono">Space</td><td>Play / Pause video inside viewer</td></tr>
            <tr><td className="mono">Left Arrow / [</td><td>Step one frame backward</td></tr>
            <tr><td className="mono">Right Arrow / ]</td><td>Step one frame forward</td></tr>
            <tr><td className="mono">+ / - / 0</td><td>Zoom in, zoom out, reset viewer fit</td></tr>
            <tr><td className="mono">Alt + 1..5</td><td>Jump to Footage, Visibility, Stabilize, Detection, Custody</td></tr>
            <tr><td className="mono">? (Shift+/)</td><td>Open or close Help & Definitions dialog</td></tr>
          </tbody>
        </table>
      </CollapsibleSection>
    </div>
  );
};
