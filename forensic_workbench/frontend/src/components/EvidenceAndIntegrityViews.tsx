import React, { useEffect, useState } from 'react';
import { FolderOpen, Plus, Sparkles, Upload } from 'lucide-react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { useWorkbenchStore } from '../state/WorkbenchStoreContext';
import { ContextMenuItem } from '../types';
import { StatusBadge } from './ForensicBadges';
import {
  ProcessingHistoryView,
  SettingsView,
  SystemDiagnosticsView,
  VerificationReportsView,
} from './HistoryReportsDiagnosticsSettings';
import { M1IngestionView, M2IntegrityView } from './M1AndM2Views';
import { M4WorkspaceView } from './M4WorkspaceView';
import { SharedViewerAndTimeline } from './SharedViewerAndTimeline';

export const EvidenceWorkspaceCenter: React.FC<{
  showImportStrip: boolean;
  onToggleImportStrip: (open: boolean) => void;
  onOpenContextMenu: (x: number, y: number, title: string, items: ContextMenuItem[]) => void;
}> = ({ showImportStrip, onToggleImportStrip, onOpenContextMenu }) => {
  const { notify } = useWorkbenchFeedback();
  const {
    state,
    activeSession,
    activeEvidence,
    guidedModeActive,
    refreshAll,
    selectEvidenceItem,
    setWorkspace,
    setGuidedModeActive,
    setIntegrityTab,
    setRestoreTab,
    setAnalyzeTab,
  } = useWorkbenchStore();

  const [filePath, setFilePath] = useState('');
  const [scenario, setScenario] = useState('shake_grid');
  const [specimens, setSpecimens] = useState<any[]>([]);
  const [newCaseName, setNewCaseName] = useState('');
  const [busy, setBusy] = useState(false);
  const [uploadProgressText, setUploadProgressText] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);

  useEffect(() => {
    workbenchApi.specimens().then((r) => setSpecimens(r.catalog || [])).catch(() => {});
  }, []);

  const ensureSession = async (): Promise<string> => {
    if (activeSession) return activeSession.session_id;
    const s = await workbenchApi.createSession('Case Investigation', 'Local Workbench');
    return s.session_id;
  };

  const handleImportPath = async (explicitPath?: string) => {
    const p = (explicitPath ?? filePath).trim();
    if (!p) return;
    setBusy(true);
    try {
      const sid = await ensureSession();
      await workbenchApi.importVideo(sid, p);
      setFilePath('');
      await refreshAll();
      onToggleImportStrip(false);
      notify('Video opened read-only without copying original bytes.', 'success');
    } catch (e: any) {
      notify(e.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleUpload = async (files: FileList | null) => {
    const list = files ? Array.from(files) : [];
    if (!list.length) return;
    setBusy(true);
    try {
      const sid = await ensureSession();
      for (let i = 0; i < list.length; i++) {
        const f = list[i];
        setUploadProgressText(`Uploading ${f.name} (0%)...`);
        await workbenchApi.uploadVideo(sid, f, (pct) => {
          setUploadProgressText(
            pct < 99
              ? `Uploading ${f.name} (${pct}%)...`
              : `Preparing viewing proxy for ${f.name}...`,
          );
        });
      }
      await refreshAll();
      onToggleImportStrip(false);
      notify(
        list.length === 1
          ? `Uploaded ${list[0].name} into isolated workspace.`
          : `Uploaded ${list.length} files into isolated workspace.`,
        'success',
      );
    } catch (e: any) {
      notify(e.message, 'error');
    } finally {
      setBusy(false);
      setUploadProgressText(null);
    }
  };

  const handleGenerateSynth = async () => {
    setBusy(true);
    try {
      const sid = await ensureSession();
      await workbenchApi.generateSynthetic(sid, scenario, 24, 25);
      await refreshAll();
      onToggleImportStrip(false);
      notify('Generated 24-frame synthetic H.264 specimen.', 'success');
    } catch (e: any) {
      notify(e.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleCreateCase = async () => {
    if (!newCaseName.trim()) return;
    await workbenchApi.createSession(newCaseName.trim(), 'Investigation Case');
    setNewCaseName('');
    await refreshAll();
    notify('Created new investigation case.', 'success');
  };

  const sessionsList = Object.values(state?.sessions || {});
  const shouldShowStrip = showImportStrip || !activeEvidence;

  return (
    <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
      {/* Compact Evidence Action Bar */}
      <div
        style={{
          padding: '8px 12px',
          borderBottom: '1px solid var(--border-subtle)',
          background: 'var(--bg-surface)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          flexWrap: 'wrap',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <select
            aria-label="Active investigation case"
            className="select"
            style={{ minHeight: 30, padding: '3px 8px', fontSize: 12.5 }}
            value={activeSession?.session_id || ''}
            onChange={(e) => {
              const sid = e.target.value;
              const s = state?.sessions?.[sid];
              if (s?.active_evidence_id) selectEvidenceItem(sid, s.active_evidence_id);
              else workbenchApi.updateContext({ active_session_id: sid }).then(() => refreshAll());
            }}
          >
            {sessionsList.length === 0 && <option value="">No case session</option>}
            {sessionsList.map((s) => (
              <option key={s.session_id} value={s.session_id}>
                {s.session_name} ({s.evidence_items.length} clips)
              </option>
            ))}
          </select>

          <button type="button" className="btn btn-xs btn-primary" onClick={() => onToggleImportStrip(!showImportStrip)}>
            <Plus size={12} /> {shouldShowStrip ? 'Close Import Controls' : 'Import / Generate Footage'}
          </button>
        </div>

        {activeEvidence && !guidedModeActive && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <button type="button" className="btn btn-xs" onClick={() => { setGuidedModeActive(false); setWorkspace('integrity'); setIntegrityTab('m1'); }}>
              Check Format
            </button>
            <button type="button" className="btn btn-xs" onClick={() => { setGuidedModeActive(false); setWorkspace('restore'); setRestoreTab('visibility'); }}>
              Restore
            </button>
            <button type="button" className="btn btn-xs" onClick={() => { setGuidedModeActive(false); setWorkspace('analyze'); setAnalyzeTab('m7'); }}>
              Analyze
            </button>
          </div>
        )}
      </div>

      {/* Collapsible Compact Import / Synthetic / Case Intake Panel */}
      {shouldShowStrip && (
        <div
          style={{
            padding: 14,
            borderBottom: '1px solid var(--border-subtle)',
            background: 'var(--bg-nav)',
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
            gap: 12,
          }}
        >
          <div
            onDragEnter={(e) => {
              if (e.dataTransfer.types?.includes('Files')) setDragActive(true);
            }}
            onDragLeave={(e) => {
              if (!e.currentTarget.contains(e.relatedTarget as Node)) setDragActive(false);
            }}
            onDrop={() => setDragActive(false)}
            style={{
              padding: 10,
              background: dragActive ? 'var(--bg-elevated)' : 'var(--bg-surface)',
              borderRadius: 6,
              border: dragActive ? '1px dashed var(--text-primary)' : '1px solid var(--border-subtle)',
              display: 'flex',
              flexDirection: 'column',
              gap: 8,
              transition: 'border-color 0.15s, background 0.15s',
            }}
          >
            <div style={{ fontWeight: 600, fontSize: 13 }}>Open Local File (Read-Only) or Drop / Upload</div>
            <div style={{ display: 'flex', gap: 6 }}>
              <input
                className="input mono"
                placeholder="Z:\path\to\footage.mp4 or image.jpg"
                value={filePath}
                onChange={(e) => setFilePath(e.target.value)}
                style={{ flex: 1, minHeight: 32, fontSize: 12.5 }}
              />
              <button type="button" className="btn btn-xs btn-primary" disabled={busy || !filePath.trim()} onClick={() => handleImportPath()}>
                <FolderOpen size={12} /> Open
              </button>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <label className="btn btn-xs" style={{ cursor: busy ? 'not-allowed' : 'pointer', opacity: busy ? 0.6 : 1 }}>
                <Upload size={12} /> {uploadProgressText || 'Upload Video / Image'}
                <input
                  type="file"
                  multiple
                  disabled={busy}
                  accept="video/*,image/*,.mp4,.mkv,.avi,.mov,.h264,.h265,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff"
                  style={{ display: 'none' }}
                  onChange={(e) => {
                    const fs = e.currentTarget.files;
                    handleUpload(fs);
                    e.currentTarget.value = '';
                  }}
                />
              </label>
              <span style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                {dragActive ? 'Release to upload into case' : 'or drag & drop videos / images here'}
              </span>
            </div>
          </div>

          <div style={{ padding: 10, background: 'var(--bg-surface)', borderRadius: 6, border: '1px solid var(--border-subtle)', display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ fontWeight: 600, fontSize: 13 }}>Generate Synthetic Test Footage</div>
            <div style={{ display: 'flex', gap: 6 }}>
              <select className="select" value={scenario} onChange={(e) => setScenario(e.target.value)} style={{ flex: 1, minHeight: 32, fontSize: 12.5 }}>
                <option value="shake_grid">Camera Shake Grid (24f)</option>
                <option value="interlaced_sweep">Interlaced Motion Sweep (24f)</option>
                <option value="clean_static">Clean Static Reference (24f)</option>
              </select>
              <button type="button" className="btn btn-xs btn-primary" disabled={busy} onClick={handleGenerateSynth}>
                <Sparkles size={12} /> Generate
              </button>
            </div>
            <div style={{ display: 'flex', gap: 6 }}>
              <input
                className="input"
                placeholder="New case label..."
                value={newCaseName}
                onChange={(e) => setNewCaseName(e.target.value)}
                style={{ flex: 1, minHeight: 30, fontSize: 12 }}
              />
              <button type="button" className="btn btn-xs" disabled={!newCaseName.trim()} onClick={handleCreateCase}>
                New Case
              </button>
            </div>
          </div>

          {specimens.some((g) => (g.files || []).length > 0) && (
            <div style={{ padding: 10, background: 'var(--bg-surface)', borderRadius: 6, border: '1px solid var(--border-subtle)', display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 150, overflowY: 'auto' }}>
              <div style={{ fontWeight: 600, fontSize: 13 }}>Authorized Project Specimens</div>
              {specimens.flatMap((g) => (g.files || []).slice(0, 6)).slice(0, 6).map((f: any) => (
                <button
                  key={f.path}
                  type="button"
                  className="wb-tree-row"
                  onClick={() => handleImportPath(f.path)}
                >
                  <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{f.name}</span>
                  <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>Load</span>
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Central Shared Footage Viewer + Timeline */}
      <SharedViewerAndTimeline
        onOpenContextMenu={onOpenContextMenu}
        onImportTrigger={() => onToggleImportStrip(true)}
      />
    </div>
  );
};

export const IntegrityWorkspaceCenter: React.FC = () => {
  const { notify } = useWorkbenchFeedback();
  const {
    overview,
    state,
    activeSession,
    activeEvidence,
    context,
    setInspector,
    refreshAll,
    submitOperation,
  } = useWorkbenchStore();

  const [subValidationTab, setSubValidationTab] = useState<'reports' | 'm4_audits' | 'history'>('reports');

  if (context.active_integrity_tab === 'm1') {
    return (
      <div style={{ flex: 1, overflowY: 'auto', padding: 18 }}>
        <div style={{ marginBottom: 12, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <StatusBadge label="Persistent Job Integration Enabled" tone="slate" />
          <button
            type="button"
            className="btn btn-sm btn-primary"
            disabled={!activeEvidence}
            onClick={() => submitOperation('m1_format_check')}
          >
            Run Background Format Check
          </button>
        </div>
        <M1IngestionView
          activeSession={activeSession}
          activeEvidence={activeEvidence}
          onInspect={setInspector}
          onNote={(m) => notify(m, 'neutral')}
        />
      </div>
    );
  }

  if (context.active_integrity_tab === 'm2') {
    return (
      <div style={{ flex: 1, overflowY: 'auto', padding: 18 }}>
        <div style={{ marginBottom: 12, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <StatusBadge label="Local Dev Signatures · TIMESTAMP_NOT_INDEPENDENT" tone="amber" />
          <button
            type="button"
            className="btn btn-sm btn-primary"
            disabled={!activeEvidence}
            onClick={() => submitOperation('m2_custody_verify')}
          >
            Run Background Custody Check
          </button>
        </div>
        <M2IntegrityView
          activeSession={activeSession}
          activeEvidence={activeEvidence}
          onInspect={setInspector}
          onNote={(m) => notify(m, 'neutral')}
        />
      </div>
    );
  }

  if (context.active_integrity_tab === 'validation') {
    return (
      <div style={{ flex: 1, overflowY: 'auto', padding: 18, display: 'flex', flexDirection: 'column', gap: 14 }}>
        <div style={{ display: 'flex', gap: 6, borderBottom: '1px solid var(--border-subtle)', paddingBottom: 10 }}>
          <button type="button" className={`btn btn-xs ${subValidationTab === 'reports' ? 'btn-primary' : ''}`} onClick={() => setSubValidationTab('reports')}>
            Verification Reports ({overview?.reports_count ?? 'Docs'})
          </button>
          <button type="button" className={`btn btn-xs ${subValidationTab === 'm4_audits' ? 'btn-primary' : ''}`} onClick={() => setSubValidationTab('m4_audits')}>
            M4 Engineering Audits (P0–P13 & Songdo)
          </button>
          <button type="button" className={`btn btn-xs ${subValidationTab === 'history' ? 'btn-primary' : ''}`} onClick={() => setSubValidationTab('history')}>
            Session Run Log
          </button>
        </div>
        {subValidationTab === 'reports' && <VerificationReportsView />}
        {subValidationTab === 'm4_audits' && (
          <M4WorkspaceView
            activeSession={activeSession}
            activeEvidence={activeEvidence}
            onInspect={setInspector}
            onNote={(m) => notify(m, 'neutral')}
          />
        )}
        {subValidationTab === 'history' && <ProcessingHistoryView history={state?.history || []} />}
      </div>
    );
  }

  // models & diagnostics + settings
  return (
    <div style={{ flex: 1, overflowY: 'auto', padding: 18, display: 'flex', flexDirection: 'column', gap: 18 }}>
      <SystemDiagnosticsView />
      <SettingsView
        state={state}
        onRefreshState={refreshAll}
        onNote={(m) => notify(m, 'neutral')}
      />
    </div>
  );
};
