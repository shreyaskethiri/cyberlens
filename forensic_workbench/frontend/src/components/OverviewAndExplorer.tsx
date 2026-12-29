import React, { useEffect, useRef, useState } from 'react';
import { ArrowRight, CheckCircle2, FolderOpen, Play, Plus, RefreshCw, Sparkles, Upload } from 'lucide-react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { DemoSession, EvidenceItem, InspectorContext, NavSectionId } from '../types';
import {
  EmptyStatePanel,
  ErrorRecoveryCard,
  OperationStateCard,
  PageHeader,
} from './FeedbackPrimitives';
import { CollapsibleSection, CopyValueButton, JsonViewer, PaginationControls, StatTile, StatusBadge } from './ForensicBadges';
import { ForensicMediaViewer } from './ForensicMediaViewer';

export const CaseOverviewView: React.FC<{
  overview: any;
  activeEvidence?: EvidenceItem | null;
  onNavigate: (tab: NavSectionId) => void;
}> = ({ overview, activeEvidence, onNavigate }) => {
  if (!overview) {
    return (
      <OperationStateCard
        state="loading"
        title="Loading case overview"
        detail="Checking module availability and active workspace status."
      />
    );
  }

  const allStages = [
    ...(overview.modules || []),
    {
      id: 'M5',
      name: 'Improve Visibility (M5)',
      route: 'm5',
      status: 'Available',
      badge_tone: 'green',
      purpose: 'Address low light, grain, fog/haze, glare, and IR monochrome footage with conservative or AI-assisted models.',
    },
    {
      id: 'M6',
      name: 'Enhance Details (M6)',
      route: 'm6',
      status: 'Available',
      badge_tone: 'green',
      purpose: 'Sharpen edges, reduce motion blur, fuse multiple frames, or perform AI upscaling with consistency checks.',
    },
    {
      id: 'M7',
      name: 'Detect & Track Objects (M7)',
      route: 'm7',
      status: 'Available',
      badge_tone: 'green',
      purpose: 'Identify people and vehicles with local tracking trajectories and zone events (no cross-camera re-ID).',
    },
    {
      id: 'M8',
      name: 'Read Number Plate (M8)',
      route: 'm8',
      status: 'Available',
      badge_tone: 'green',
      purpose: 'Compare restoration hypotheses, run dual OCR with masked unknown characters, and inspect alternative readings.',
    },
    {
      id: 'M9',
      name: 'Enhance Facial Region (M9)',
      route: 'm9',
      status: 'No Biometrics',
      badge_tone: 'amber',
      purpose: 'Perform conservative or clearly labeled neural region restoration without biometric identity matching.',
    },
    {
      id: 'Workflows',
      name: 'Integrated Workflows A–F',
      route: 'workflows',
      status: 'End-to-End',
      badge_tone: 'slate',
      purpose: 'Run multi-stage pipelines automatically from one imported evidence file without manual file transfers.',
    },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="Case Investigation Overview"
        description="Inspect video containers safely without altering original bytes, check integrity, stabilize or enhance footage, and run investigation tools."
        classification={`Local Prototype · ${overview.b06_verified_files ?? 18} Specimen Records`}
        actions={
          <button type="button" className="btn btn-primary" onClick={() => onNavigate('explorer')}>
            {activeEvidence ? 'Review Loaded Footage' : 'Load Footage'} <ArrowRight size={15} aria-hidden="true" />
          </button>
        }
      />

      {/* Primary T2 Summary Action Strip */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))', gap: 16 }}>
        <div className="panel" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 10 }}>
          <h2 className="ui-section-title">1. Footage & Intake</h2>
          <p style={{ margin: 0, color: 'var(--text-secondary)', fontSize: 13.5 }}>
            {activeEvidence
              ? `Active video: ${activeEvidence.filename} (${activeEvidence.resolution || 'unknown'}, ${activeEvidence.video_codec || activeEvidence.container})`
              : 'No video is currently loaded. Import a local recording or start with a built-in synthetic clip.'}
          </p>
          <button type="button" className="btn" style={{ marginTop: 'auto' }} onClick={() => onNavigate('explorer')}>
            {activeEvidence ? 'Switch or Inspect Clip' : 'Open Footage Loader'} <ArrowRight size={14} aria-hidden="true" />
          </button>
        </div>

        <div className="panel" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 10 }}>
          <h2 className="ui-section-title">2. Format & Custody Check</h2>
          <p style={{ margin: 0, color: 'var(--text-secondary)', fontSize: 13.5 }}>
            Inspect container framing and timestamps (M1) or verify local hash chains and custody bundles (M2).
          </p>
          <div style={{ display: 'flex', gap: 8, marginTop: 'auto' }}>
            <button type="button" className="btn" style={{ flex: 1 }} onClick={() => onNavigate('m1')}>Format Check</button>
            <button type="button" className="btn" style={{ flex: 1 }} onClick={() => onNavigate('m2')}>Custody Check</button>
          </div>
        </div>

        <div className="panel" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 10 }}>
          <h2 className="ui-section-title">3. Restore & Analyze</h2>
          <p style={{ margin: 0, color: 'var(--text-secondary)', fontSize: 13.5 }}>
            Improve visibility (M5), stabilize jitter (M4), enhance details (M6), or run integrated workflows A–F.
          </p>
          <div style={{ display: 'flex', gap: 8, marginTop: 'auto' }}>
            <button type="button" className="btn" style={{ flex: 1 }} onClick={() => onNavigate('m5')}>Improve Visibility</button>
            <button type="button" className="btn" style={{ flex: 1 }} onClick={() => onNavigate('workflows')}>Workflows A–F</button>
          </div>
        </div>
      </div>

      {/* Unified Module Matrix (Compact, Level 3 collapsed) */}
      <CollapsibleSection title="All M0–M9 Investigation Capabilities" badge={`${allStages.length} modules`} defaultOpen={true}>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(290px, 1fr))', gap: 12 }}>
          {allStages.map((m: any) => (
            <div key={m.id} className="panel-elevated" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 8 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                <span style={{ fontWeight: 600, fontSize: 14, color: 'var(--text-primary)' }}>{m.name}</span>
                <StatusBadge label={m.status} tone={m.badge_tone} />
              </div>
              <p style={{ margin: 0, fontSize: 13, color: 'var(--text-secondary)' }}>{m.purpose}</p>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 'auto', paddingTop: 6 }}>
                <span style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>
                  {m.acceptance_status ? `Gate: ${m.acceptance_status}` : 'Integrated module'}
                </span>
                <button type="button" className="btn btn-sm" onClick={() => onNavigate(m.route as NavSectionId)}>
                  Open <ArrowRight size={13} aria-hidden="true" />
                </button>
              </div>
            </div>
          ))}
        </div>
      </CollapsibleSection>
    </div>
  );
};

export const EvidenceExplorerView: React.FC<{
  activeSession: DemoSession | null;
  activeEvidence: EvidenceItem | null;
  onRefreshState: () => Promise<void>;
  onInspect: (ctx: InspectorContext) => void;
  onNote: (msg: string) => void;
}> = ({ activeSession, activeEvidence, onRefreshState, onInspect, onNote }) => {
  const { startJob, updateJob, finishJob, notify } = useWorkbenchFeedback();
  const [manualPath, setManualPath] = useState('');
  const [catalog, setCatalog] = useState<any[]>([]);
  const [activeGroupIdx, setActiveGroupIdx] = useState(0);
  const [catalogFilter, setCatalogFilter] = useState('');
  const [clipPage, setClipPage] = useState(0);
  const [busy, setBusy] = useState(false);
  const [loadStage, setLoadStage] = useState<{
    state: 'not_loaded' | 'loading' | 'completed' | 'completed_with_warnings' | 'failed';
    stepLabel: string;
    detail: string;
  } | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadCatalog = async () => {
    try {
      const res = await workbenchApi.specimens();
      setCatalog(res.catalog || []);
    } catch {
      setCatalog([]);
    }
  };

  useEffect(() => {
    loadCatalog();
  }, []);

  const ensureSessionId = async (): Promise<string> => {
    if (activeSession) return activeSession.session_id;
    const s = await workbenchApi.createSession('Investigation Case Session');
    await onRefreshState();
    return s.session_id;
  };

  const formatDuration = (sec: number | null) => {
    if (sec === null || !Number.isFinite(sec)) return 'Unknown';
    if (sec < 60) return `${sec.toFixed(2)} s`;
    const m = Math.floor(sec / 60);
    const s = (sec % 60).toFixed(1).padStart(4, '0');
    return `${m}:${s}`;
  };

  const handleImportPath = async (targetPath: string, prov?: string) => {
    if (!targetPath.trim()) {
      setErrorMsg('Enter a local video file path or select a file from your computer.');
      return;
    }
    setBusy(true);
    setErrorMsg(null);
    const jid = startJob({ module: 'Intake', operation: 'Load local video', stage: 'Selecting file & reading metadata' });
    setLoadStage({
      state: 'loading',
      stepLabel: 'Step 2–4: Reading metadata, validating format & computing SHA-256 fingerprint',
      detail: 'Inspecting source file read-only and preparing viewing proxy if required.',
    });
    try {
      const sid = await ensureSessionId();
      updateJob(jid, { status: 'processing', stage: 'Hashing & preparing playback proxy' });
      const ev = await workbenchApi.importVideo(sid, targetPath, prov);
      if (ev.proxy?.label === 'PROXY_UNAVAILABLE') {
        setLoadStage({
          state: 'completed_with_warnings',
          stepLabel: 'Step 6: Footage metadata loaded with playback warnings',
          detail: `Loaded ${ev.filename}, but browser proxy decoding failed (${ev.proxy?.error || 'unsupported container or codec'}). Use Frame-by-Frame or M1 Format Check to inspect.`,
        });
        finishJob(jid, 'completed_with_warnings', { warnings: [ev.proxy?.error || 'Proxy unavailable'] });
        notify(`Loaded ${ev.filename} with preview warning`, 'warning');
      } else {
        setLoadStage({
          state: 'completed',
          stepLabel: 'Step 6: Footage ready',
          detail: `Imported ${ev.filename} cleanly (original bytes remain read-only).`,
        });
        finishJob(jid, 'completed');
        onNote(`Footage imported successfully: ${ev.filename}`);
      }
      onInspect({ title: `Evidence: ${ev.filename}`, metadata: ev, provenance: ev.provenance_classification });
      await onRefreshState();
    } catch (e: any) {
      setLoadStage({ state: 'failed', stepLabel: 'Import failed', detail: e.message });
      setErrorMsg(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  const handleFileUpload = async (file: File | null | undefined) => {
    if (!file) return;
    setBusy(true);
    setErrorMsg(null);
    const jid = startJob({ module: 'Intake', operation: `Upload ${file.name}`, stage: 'Receiving file & reading metadata' });
    setLoadStage({
      state: 'loading',
      stepLabel: `Step 1–5: Receiving ${file.name}, computing fingerprint & preparing playback`,
      detail: 'Uploading read-only working copy to isolated session workspace.',
    });
    try {
      const sid = await ensureSessionId();
      const ev = await workbenchApi.uploadVideo(sid, file);
      if (ev.proxy?.label === 'PROXY_UNAVAILABLE') {
        setLoadStage({
          state: 'completed_with_warnings',
          stepLabel: 'Step 6: Footage loaded with playback warning',
          detail: `Uploaded ${ev.filename}, but browser playback proxy could not decode stream (${ev.proxy?.error || 'unsupported codec'}).`,
        });
        finishJob(jid, 'completed_with_warnings');
        notify(`Uploaded ${ev.filename} with preview warning`, 'warning');
      } else {
        setLoadStage({
          state: 'completed',
          stepLabel: 'Step 6: Footage ready',
          detail: `Uploaded and verified ${ev.filename} (${ev.video_codec || ev.container}, ${ev.resolution || 'unknown resolution'}).`,
        });
        finishJob(jid, 'completed');
        onNote(`Footage imported successfully: ${ev.filename}`);
      }
      onInspect({ title: `Uploaded Footage: ${ev.filename}`, metadata: ev, provenance: ev.provenance_classification });
      await onRefreshState();
    } catch (e: any) {
      setLoadStage({ state: 'failed', stepLabel: 'Upload failed', detail: e.message });
      setErrorMsg(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      if (fileInputRef.current) fileInputRef.current.value = '';
      setBusy(false);
    }
  };

  const handleQuickSynthetic = async (scenario: string) => {
    setBusy(true);
    setErrorMsg(null);
    const jid = startJob({ module: 'Intake', operation: `Generate ${scenario}`, stage: 'Generating test frames & fingerprint' });
    setLoadStage({
      state: 'loading',
      stepLabel: 'Preparing built-in synthetic test footage',
      detail: 'Encoding deterministic test sequence and preparing playback proxy.',
    });
    try {
      const sid = await ensureSessionId();
      const ev = await workbenchApi.generateSynthetic(sid, scenario, 24, 25);
      setLoadStage({
        state: 'completed',
        stepLabel: 'Step 6: Footage ready',
        detail: `Created test footage ${ev.filename} cleanly.`,
      });
      finishJob(jid, 'completed');
      onNote(`Footage ready: ${ev.filename}`);
      onInspect({ title: `Test Clip: ${ev.filename}`, metadata: ev, provenance: ev.provenance_classification });
      await onRefreshState();
    } catch (e: any) {
      setLoadStage({ state: 'failed', stepLabel: 'Generation failed', detail: e.message });
      setErrorMsg(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  const clips = activeSession?.evidence_items || [];
  const pagedClips = clips.slice(clipPage * 7, (clipPage + 1) * 7);
  const selectedGroup = catalog[activeGroupIdx];
  const filteredFiles = (selectedGroup?.files || []).filter(
    (f: any) => !catalogFilter.trim() || f.name.toLowerCase().includes(catalogFilter.toLowerCase()),
  );

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="Load & Review Footage"
        description="Import footage once into the active case session. All M1–M9 tools reuse the same read-only evidence record."
        classification={activeEvidence ? 'Footage Loaded' : 'No Footage Loaded'}
        classificationTone={activeEvidence ? 'green' : 'slate'}
        actions={
          !activeSession ? (
            <button type="button" className="btn btn-primary" onClick={() => ensureSessionId()} disabled={busy}>
              <Plus size={15} aria-hidden="true" /> Start Case Session
            </button>
          ) : (
            <button type="button" className="btn btn-primary" disabled={busy} onClick={() => fileInputRef.current?.click()}>
              <Upload size={15} aria-hidden="true" /> Import Video File
            </button>
          )
        }
      />

      {/* Block 2: T1 Intake Sources */}
      <div className="panel" style={{ padding: 16, display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))', gap: 12 }}>
        <div
          className="panel-elevated"
          style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 8 }}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            handleFileUpload(e.dataTransfer.files?.[0]);
          }}
        >
          <div style={{ fontWeight: 600, fontSize: 14 }}>Upload from Computer</div>
          <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>Drag and drop a file here or browse local folders.</div>
          <input
            ref={fileInputRef}
            type="file"
            accept="video/*,image/*,.mp4,.avi,.mkv,.mov,.mpg,.ts,.h264,.h265,.264,.265,.hevc,.dav,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff"
            style={{ display: 'none' }}
            onChange={(e) => handleFileUpload(e.target.files?.[0])}
          />
          <button type="button" className="btn" style={{ marginTop: 'auto' }} disabled={busy} onClick={() => fileInputRef.current?.click()}>
            <Upload size={14} aria-hidden="true" /> {busy ? 'Importing...' : 'Choose Video / Image'}
          </button>
        </div>

        <div className="panel-elevated" style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div style={{ fontWeight: 600, fontSize: 14 }}>Open Local File Path (Read-Only)</div>
          <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>Inspect large local footage in place without copying source bytes.</div>
          <div style={{ display: 'flex', gap: 8, marginTop: 'auto' }}>
            <input
              aria-label="Local video file path"
              className="input mono"
              style={{ flex: 1, minWidth: 0 }}
              value={manualPath}
              onChange={(e) => setManualPath(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') handleImportPath(manualPath);
              }}
              placeholder="C:\Videos\clip.mp4"
            />
            <button type="button" className="btn" onClick={() => handleImportPath(manualPath)} disabled={busy}>
              <FolderOpen size={14} aria-hidden="true" /> Open
            </button>
          </div>
        </div>

        <div className="panel-elevated" style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div style={{ fontWeight: 600, fontSize: 14 }}>Built-In Verification Clips</div>
          <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>Generate quick synthetic footage to test tools immediately.</div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 'auto' }}>
            <button type="button" className="btn btn-sm" disabled={busy} onClick={() => handleQuickSynthetic('shake_grid')}>
              <Sparkles size={13} aria-hidden="true" /> Camera Shake
            </button>
            <button type="button" className="btn btn-sm" disabled={busy} onClick={() => handleQuickSynthetic('interlaced_sweep')}>
              Interlaced
            </button>
            <button type="button" className="btn btn-sm" disabled={busy} onClick={() => handleQuickSynthetic('clean_static')}>
              Static
            </button>
          </div>
        </div>
      </div>

      {/* Real Video Loading Feedback */}
      {loadStage && (
        <OperationStateCard
          state={loadStage.state}
          title={loadStage.stepLabel}
          detail={loadStage.detail}
          progressPct={loadStage.state === 'completed' ? 100 : null}
        />
      )}

      {errorMsg && (
        <ErrorRecoveryCard
          error={errorMsg}
          contextLabel="Video import"
          onRetry={() => (manualPath.trim() ? handleImportPath(manualPath) : fileInputRef.current?.click())}
          onDismiss={() => setErrorMsg(null)}
        />
      )}

      {/* Block 3: Central Footage Viewer + Concise 6-field Summary */}
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1.55fr) minmax(280px, 1fr)', gap: 16, alignItems: 'start' }}>
        <ForensicMediaViewer sessionId={activeSession?.session_id} evidence={activeEvidence} onArtifactNote={onNote} />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="panel" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
            <h2 className="ui-section-title">Loaded Footage Summary</h2>
            {activeEvidence ? (
              <>
                <div style={{ fontSize: 14, fontWeight: 600, color: 'var(--text-primary)', wordBreak: 'break-word' }}>
                  {activeEvidence.filename}
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                  <StatTile label="Duration" value={formatDuration(activeEvidence.duration_seconds)} />
                  <StatTile label="Resolution" value={activeEvidence.resolution || 'Unknown'} />
                  <StatTile label="Frame Rate" value={activeEvidence.fps ? `${activeEvidence.fps} fps` : 'Unknown'} />
                  <StatTile label="Format / Codec" value={`${activeEvidence.container} / ${activeEvidence.video_codec || '?'}`} />
                  <StatTile label="Integrity Status" value={activeEvidence.verification_status} tone="amber" />
                  <StatTile label="Timestamps" value={activeEvidence.available_timestamps} />
                </div>
                <CollapsibleSection title="Show Details (SHA-256 Digest & Streams)">
                  <div className="mono" style={{ display: 'flex', flexDirection: 'column', gap: 8, marginTop: 4 }}>
                    <div style={{ wordBreak: 'break-all', color: 'var(--text-secondary)' }}>Source: {activeEvidence.source_path}</div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                      <span style={{ wordBreak: 'break-all' }}>SHA-256: {activeEvidence.sha256}</span>
                      <CopyValueButton value={activeEvidence.sha256} label="Copy" />
                    </div>
                  </div>
                </CollapsibleSection>
              </>
            ) : (
              <p style={{ margin: 0, color: 'var(--text-secondary)', fontSize: 13.5 }}>
                Import a recording or select a built-in test clip above to inspect video metadata and integrity status.
              </p>
            )}
          </div>

          {clips.length > 0 && (
            <div className="panel" style={{ padding: 14 }}>
              <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 8 }}>Session Clips ({clips.length})</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {pagedClips.map((ev) => {
                  const selected = ev.evidence_id === activeEvidence?.evidence_id;
                  return (
                    <button
                      type="button"
                      key={ev.evidence_id}
                      className="btn"
                      style={{
                        justifyContent: 'space-between',
                        background: selected ? 'var(--bg-selected)' : 'var(--bg-elevated)',
                        borderColor: selected ? 'var(--border-strong)' : 'var(--border-subtle)',
                      }}
                      onClick={async () => {
                        await workbenchApi.selectEvidence(activeSession!.session_id, ev.evidence_id);
                        await onRefreshState();
                        notify(`Selected ${ev.filename}`, 'success');
                      }}
                    >
                      <span className="mono" style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{ev.filename}</span>
                      {selected ? (
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4, color: 'var(--status-success)', fontSize: 12.5 }}>
                          <CheckCircle2 size={14} aria-hidden="true" /> Active
                        </span>
                      ) : (
                        <span style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>Select</span>
                      )}
                    </button>
                  );
                })}
              </div>
              <PaginationControls page={clipPage} pageSize={7} totalItems={clips.length} onPageChange={setClipPage} />
            </div>
          )}
        </div>
      </div>

      {/* Block 4: Level 2 Collapsed Sample Browser (not expanded as a wall of buttons!) */}
      <CollapsibleSection
        title="Browse Repository Samples & Specimen Directories"
        badge={`${catalog.reduce((acc, g) => acc + (g.files?.length || 0), 0)} files`}
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {catalog.map((g, i) => (
                <button
                  type="button"
                  key={g.path}
                  className={`btn btn-sm ${activeGroupIdx === i ? 'btn-primary' : ''}`}
                  onClick={() => setActiveGroupIdx(i)}
                >
                  {g.label} ({g.files?.length || 0})
                </button>
              ))}
            </div>
            <div style={{ display: 'flex', gap: 6 }}>
              <input
                className="input"
                style={{ minHeight: 32, padding: '4px 10px' }}
                placeholder="Filter filenames..."
                value={catalogFilter}
                onChange={(e) => setCatalogFilter(e.target.value)}
              />
              <button type="button" className="btn btn-sm" onClick={loadCatalog}>
                <RefreshCw size={13} aria-hidden="true" /> Refresh
              </button>
            </div>
          </div>

          {selectedGroup && (
            selectedGroup.accessible ? (
              filteredFiles.length > 0 ? (
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                  {filteredFiles.slice(0, 21).map((f: any) => (
                    <button key={f.path} type="button" className="btn btn-sm" disabled={busy} onClick={() => handleImportPath(f.path, selectedGroup.provenance)}>
                      <Play size={12} aria-hidden="true" /> {f.name}
                    </button>
                  ))}
                  {filteredFiles.length > 21 && (
                    <span style={{ fontSize: 12.5, color: 'var(--text-secondary)', alignSelf: 'center' }}>
                      Showing 21 of {filteredFiles.length} — refine search above to narrow results.
                    </span>
                  )}
                </div>
              ) : (
                <div style={{ fontSize: 13.5, color: 'var(--text-secondary)' }}>No files match the current filter in this folder.</div>
              )
            ) : (
              <div style={{ fontSize: 13.5, color: 'var(--text-secondary)' }}>
                Launch the workbench from a desktop Normal PowerShell session with host folder access to browse this directory directly.
              </div>
            )
          )}
        </div>
      </CollapsibleSection>
    </div>
  );
};

export const M0FoundationView: React.FC = () => {
  const [data, setData] = useState<any>(null);
  const load = () => workbenchApi.m0Environment().then(setData).catch(() => {});
  useEffect(() => {
    load();
  }, []);
  if (!data) {
    return (
      <OperationStateCard
        state="loading"
        title="Inspecting system environment"
        detail="Checking Python runtime, FFmpeg, FFprobe, OpenSSL, Tesseract, and module imports."
      />
    );
  }
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="System Environment & Foundation (M0)"
        description={data.m0_formal_plan_status || 'Local forensic runtime dependencies and module availability.'}
        actions={
          <button type="button" className="btn" onClick={load}>
            <RefreshCw size={14} aria-hidden="true" /> Re-check Environment
          </button>
        }
      />

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
        <StatTile label="Python Runtime" value={data.python_version?.split(' ')[0] || 'Python'} />
        {Object.entries(data.binaries || {}).map(([name, info]: any) => (
          <StatTile key={name} label={name} value={info.available ? 'Ready' : 'Missing'} tone={info.available ? 'green' : 'red'} />
        ))}
      </div>

      <CollapsibleSection title="Show Details (Python Packages & Module Imports)">
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
          <div className="mono" style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            {Object.entries(data.packages || {}).map(([pkg, ver]: any) => (
              <div key={pkg} style={{ display: 'flex', justifyContent: 'space-between', padding: '6px 8px', borderBottom: '1px solid var(--border-subtle)' }}>
                <span>{pkg}</span><span style={{ color: 'var(--text-secondary)' }}>{ver}</span>
              </div>
            ))}
          </div>
          <div className="mono" style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            {Object.entries(data.module_imports || {}).map(([mod, status]: any) => (
              <div key={mod} style={{ display: 'flex', justifyContent: 'space-between', padding: '6px 8px', borderBottom: '1px solid var(--border-subtle)' }}>
                <span>{mod}</span><StatusBadge label={status} tone={status === 'IMPORTABLE' ? 'green' : 'red'} />
              </div>
            ))}
          </div>
        </div>
      </CollapsibleSection>

      <CollapsibleSection title="Show Documentation Inventory & Security Config">
        <JsonViewer data={{ docs: data.docs_inventory, production_security_posture: data.production_security_posture }} maxHeight={260} />
      </CollapsibleSection>
    </div>
  );
};
