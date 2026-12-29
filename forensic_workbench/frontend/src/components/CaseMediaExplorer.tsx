import React, { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Circle,
  Film,
  Loader2,
  Plus,
  RefreshCw,
} from 'lucide-react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { useWorkbenchStore } from '../state/WorkbenchStoreContext';
import { ContextMenuItem, EvidenceItem, ResultRecord } from '../types';

export const CaseMediaExplorer: React.FC<{
  width: number;
  onOpenContextMenu: (x: number, y: number, title: string, items: ContextMenuItem[]) => void;
  onOpenImport: () => void;
}> = ({ width, onOpenContextMenu, onOpenImport }) => {
  const { notify } = useWorkbenchFeedback();
  const {
    activeSession,
    activeEvidence,
    statusSummary,
    jobs,
    context,
    selectEvidenceItem,
    selectResultForDisplay,
    setDerivedInputForActiveEvidence,
    submitOperation,
    setWorkspace,
    setRestoreTab,
    setAnalyzeTab,
    setIntegrityTab,
    setInspector,
    refreshJobsAndResults,
  } = useWorkbenchStore();

  const [expandedOps, setExpandedOps] = useState<Record<string, boolean>>({});
  const [dragOver, setDragOver] = useState(false);
  const selectedInputId = activeEvidence
    ? context.selected_input_artifact_by_evidence[activeEvidence.evidence_id] || null
    : null;

  const navigateForOp = (opKey: string) => {
    if (opKey === 'm4_full_video' || opKey.startsWith('m4_p')) { setWorkspace('restore'); setRestoreTab('stabilize'); }
    else if (opKey.startsWith('m5_')) { setWorkspace('restore'); setRestoreTab('visibility'); }
    else if (opKey.startsWith('m6_')) { setWorkspace('restore'); setRestoreTab('details'); }
    else if (opKey.startsWith('m3_')) { setWorkspace('restore'); setRestoreTab('recipes'); }
    else if (opKey === 'workflow_run') { setWorkspace('restore'); setRestoreTab('workflows'); }
    else if (opKey === 'm7_analyze') { setWorkspace('analyze'); setAnalyzeTab('m7'); }
    else if (opKey === 'm8_alpr') { setWorkspace('analyze'); setAnalyzeTab('m8'); }
    else if (opKey === 'm9_restore') { setWorkspace('analyze'); setAnalyzeTab('m9'); }
    else if (opKey === 'm1_format_check') { setWorkspace('integrity'); setIntegrityTab('m1'); }
    else if (opKey === 'm2_custody_verify') { setWorkspace('integrity'); setIntegrityTab('m2'); }
  };

  const handleClipContextMenu = (e: React.MouseEvent, ev: EvidenceItem) => {
    e.preventDefault();
    if (!activeSession) return;
    const isSel = activeEvidence?.evidence_id === ev.evidence_id;
    onOpenContextMenu(e.clientX, e.clientY, ev.filename, [
      {
        id: 'select',
        label: isSel ? 'Loaded in Active Viewer' : 'Load in Viewer',
        disabled: isSel,
        onSelect: () => selectEvidenceItem(activeSession.session_id, ev.evidence_id),
      },
      { id: 's1', label: '', separator: true, onSelect: () => {} },
      {
        id: 'm1',
        label: 'Run Format Check',
        onSelect: async () => {
          if (!isSel) await selectEvidenceItem(activeSession.session_id, ev.evidence_id);
          setWorkspace('integrity');
          setIntegrityTab('m1');
          await submitOperation('m1_format_check');
        },
      },
      {
        id: 'm2',
        label: 'Verify Custody & Integrity',
        onSelect: async () => {
          if (!isSel) await selectEvidenceItem(activeSession.session_id, ev.evidence_id);
          setWorkspace('integrity');
          setIntegrityTab('m2');
          await submitOperation('m2_custody_verify');
        },
      },
      {
        id: 'm5',
        label: 'Improve Visibility...',
        onSelect: async () => {
          if (!isSel) await selectEvidenceItem(activeSession.session_id, ev.evidence_id);
          setWorkspace('restore');
          setRestoreTab('visibility');
        },
      },
      {
        id: 'compare',
        label: 'Open Compare Workspace',
        onSelect: async () => {
          if (!isSel) await selectEvidenceItem(activeSession.session_id, ev.evidence_id);
          setWorkspace('compare');
        },
      },
      { id: 's2', label: '', separator: true, onSelect: () => {} },
      {
        id: 'meta',
        label: 'Inspect Metadata & SHA-256',
        onSelect: () =>
          setInspector({
            title: ev.filename,
            subtitle: `${ev.container} · ${ev.resolution || '?'} · ${ev.nb_frames || '?'} frames`,
            metadata: {
              evidence_id: ev.evidence_id,
              sha256: ev.sha256,
              source_path: ev.source_path,
              codec: ev.video_codec,
              fps: ev.fps,
              provenance: ev.provenance_classification,
            },
            rawJson: ev,
          }),
      },
    ]);
  };

  const handleResultContextMenu = (e: React.MouseEvent, res: ResultRecord) => {
    e.preventDefault();
    const canUseAsInput = res.status === 'COMPLETED' && Boolean(res.primary_video_path || res.primary_image_path) && !['m7_analyze', 'm8_alpr'].includes(res.operation);
    onOpenContextMenu(e.clientX, e.clientY, `${res.display_name} (${res.version_label})`, [
      {
        id: 'open',
        label: 'Open Result in Viewer',
        disabled: res.status !== 'COMPLETED',
        disabledReason: res.availability_note || 'Result artifact unavailable',
        onSelect: () => {
          navigateForOp(res.operation);
          selectResultForDisplay(res);
        },
      },
      {
        id: 'cmp',
        label: 'Compare with Original',
        disabled: res.status !== 'COMPLETED' || !(res.primary_video_url || res.primary_image_url),
        disabledReason: 'Requires visual video or frame artifact',
        onSelect: () => selectResultForDisplay(res, { openCompare: true }),
      },
      {
        id: 'use_inp',
        label: 'Use as Pipeline Input',
        disabled: !canUseAsInput,
        disabledReason: canUseAsInput ? undefined : 'Only clean restored clips can be chained as downstream input',
        onSelect: () => setDerivedInputForActiveEvidence(res.result_id),
      },
      { id: 's1', label: '', separator: true, onSelect: () => {} },
      {
        id: 'verify',
        label: 'Verify Disk Checksum',
        onSelect: async () => {
          const r = await workbenchApi.verifyResult(res.result_id);
          await refreshJobsAndResults();
          notify(r.valid ? `Verified SHA-256 intact for ${res.version_label}.` : `Integrity check failed: ${r.reason}`, r.valid ? 'success' : 'error');
        },
      },
      {
        id: 'reproc',
        label: 'Reprocess New Version',
        onSelect: async () => {
          await submitOperation(res.operation, res.normalized_params, {
            scope_mode: res.scope,
            input_artifact_id: res.input_artifact_id,
            force_reprocess: true,
          });
        },
      },
      {
        id: 'prov',
        label: 'Inspect Provenance & Config Hash',
        onSelect: () => selectResultForDisplay(res),
      },
    ]);
  };

  const clips = activeSession?.evidence_items || [];
  const treeOps = (statusSummary?.operations || []).filter((op) =>
    ['m4_full_video', 'm5_video', 'm5_preview', 'm6_video', 'm6_preview', 'm3_single', 'workflow_run', 'm7_analyze', 'm8_alpr', 'm9_restore', 'm1_format_check', 'm2_custody_verify'].includes(op.operation),
  );

  return (
    <aside
      className="wb-dock-pane"
      aria-label="Case Media & Processing Explorer"
      onDragEnter={(e) => {
        if (e.dataTransfer.types?.includes('Files')) setDragOver(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node)) setDragOver(false);
      }}
      onDrop={() => setDragOver(false)}
      style={{
        width,
        minWidth: 210,
        maxWidth: 420,
        borderRight: dragOver ? '2px dashed var(--text-primary)' : '1px solid var(--border-subtle)',
        background: dragOver ? 'var(--bg-elevated)' : undefined,
      }}
    >
      <div className="wb-dock-header">
        <span>Case Explorer</span>
        <div style={{ display: 'flex', gap: 4 }}>
          <button type="button" className="btn btn-xs" onClick={onOpenImport} title="Import Video">
            <Plus size={12} /> Import
          </button>
          <button type="button" className="btn btn-xs" onClick={() => refreshJobsAndResults()} title="Refresh Explorer">
            <RefreshCw size={12} />
          </button>
        </div>
      </div>

      <div style={{ flex: 1, overflowY: 'auto', padding: 8, display: 'flex', flexDirection: 'column', gap: 12 }}>
        {/* Case Media Clips */}
        <div>
          <div style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--text-muted)', padding: '2px 4px 6px', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
            Case Media ({clips.length})
          </div>
          {clips.length === 0 ? (
            <div style={{ padding: '10px 8px', background: 'var(--bg-surface)', borderRadius: 6, border: '1px dashed var(--border-subtle)', fontSize: 12.5, color: 'var(--text-secondary)' }}>
              No clips loaded in active case.
              <button type="button" className="btn btn-xs" style={{ marginTop: 8, width: '100%' }} onClick={onOpenImport}>
                Load / Generate Footage
              </button>
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
              {clips.map((ev) => {
                const isActive = activeEvidence?.evidence_id === ev.evidence_id;
                const activeJobsCount = jobs.filter((j) => j.evidence_id === ev.evidence_id && ['QUEUED', 'PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status)).length;
                return (
                  <button
                    key={ev.evidence_id}
                    type="button"
                    data-evidence-id={ev.evidence_id}
                    className={`wb-tree-row ${isActive ? 'active' : ''}`}
                    onClick={() => activeSession && selectEvidenceItem(activeSession.session_id, ev.evidence_id)}
                    onContextMenu={(e) => handleClipContextMenu(e, ev)}
                  >
                    <span style={{ display: 'flex', alignItems: 'center', gap: 7, minWidth: 0 }}>
                      <Film size={13} color={isActive ? 'var(--text-primary)' : 'var(--text-muted)'} aria-hidden="true" />
                      <span style={{ display: 'flex', flexDirection: 'column', minWidth: 0 }}>
                        <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', fontWeight: isActive ? 600 : 400 }}>
                          {ev.filename}
                        </span>
                        <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                          {ev.resolution || '?'} · {ev.nb_frames || ev.frame_count || '?'}f
                        </span>
                      </span>
                    </span>
                    <span style={{ display: 'flex', alignItems: 'center', gap: 4, flexShrink: 0 }}>
                      {activeJobsCount > 0 && <Loader2 size={12} className="ui-spin" color="var(--text-secondary)" />}
                      {isActive && (
                        <span style={{ fontSize: 11, color: 'var(--status-success)', fontWeight: 600 }}>Loaded</span>
                      )}
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Pipeline Input Chain Switcher ("Use as input") */}
        {activeEvidence && (statusSummary?.derived_inputs?.length || 0) > 0 && (
          <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: 10 }}>
            <div style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--text-muted)', padding: '0 4px 5px', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
              Active Pipeline Input
            </div>
            <select
              aria-label="Select pipeline input source"
              className="select"
              style={{ width: '100%', minHeight: 32, padding: '4px 8px', fontSize: 12.5 }}
              value={selectedInputId || ''}
              onChange={(e) => setDerivedInputForActiveEvidence(e.target.value || null)}
            >
              <option value="">Original: {activeEvidence.filename}</option>
              {statusSummary!.derived_inputs.map((di) => (
                <option key={di.result_id} value={di.result_id}>
                  Derived: {di.module} {di.version_label} ({di.tier.toUpperCase()})
                </option>
              ))}
            </select>
          </div>
        )}

        {/* Per-Clip Processing Results Tree */}
        {activeEvidence && (
          <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: 10 }}>
            <div style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--text-muted)', padding: '0 4px 6px', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
              Processing Results
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
              {treeOps.map((node) => {
                const liveActive = activeEvidence
                  ? jobs.find(
                      (j) =>
                        j.evidence_id === activeEvidence.evidence_id &&
                        j.operation === node.operation &&
                        ['QUEUED', 'PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status),
                    ) || null
                  : null;
                const running = liveActive || node.active_jobs?.[0] || null;
                const latest = node.latest_result;
                const isExp = Boolean(expandedOps[node.operation]);
                const hasVersions = (node.versions?.length || 0) > 0;

                return (
                  <div key={node.operation} style={{ display: 'flex', flexDirection: 'column' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 2 }}>
                      <button
                        type="button"
                        aria-label={`Toggle ${node.display_name} versions`}
                        style={{ background: 'transparent', border: 'none', color: 'var(--text-muted)', padding: 4, cursor: hasVersions ? 'pointer' : 'default', visibility: hasVersions ? 'visible' : 'hidden' }}
                        onClick={() => setExpandedOps((p) => ({ ...p, [node.operation]: !p[node.operation] }))}
                      >
                        {isExp ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                      </button>

                      <button
                        type="button"
                        className="wb-tree-row"
                        style={{ flex: 1, padding: '5px 6px' }}
                        onClick={() => {
                          navigateForOp(node.operation);
                          if (latest && latest.status === 'COMPLETED') {
                            selectResultForDisplay(latest);
                          }
                        }}
                        onContextMenu={(e) => {
                          if (latest) handleResultContextMenu(e, latest);
                        }}
                      >
                        <span style={{ display: 'flex', alignItems: 'center', gap: 6, minWidth: 0 }}>
                          {running ? (
                            <Loader2 size={12} className="ui-spin" color="var(--text-primary)" />
                          ) : latest?.status === 'COMPLETED' ? (
                            <CheckCircle2 size={12} color="var(--status-success)" />
                          ) : latest?.status === 'RESULT_UNAVAILABLE' ? (
                            <AlertTriangle size={12} color="var(--status-error)" />
                          ) : (
                            <Circle size={11} color="var(--text-muted)" />
                          )}
                          <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', color: latest || running ? 'var(--text-primary)' : 'var(--text-secondary)' }}>
                            {node.display_name.replace(' (Video Restoration)', '').replace(' (Single Frame)', '').replace(' (Full Clip)', '').replace(' (Zero Biometrics)', '')}
                          </span>
                        </span>

                        <span className="mono" style={{ fontSize: 11, color: running ? 'var(--text-primary)' : latest?.status === 'COMPLETED' ? 'var(--status-success)' : latest?.status === 'RESULT_UNAVAILABLE' ? 'var(--status-error)' : 'var(--text-muted)', flexShrink: 0 }}>
                          {running
                            ? `~${Math.round(running.progress_pct)}%`
                            : latest?.status === 'COMPLETED'
                              ? latest.version_label
                              : latest?.status === 'RESULT_UNAVAILABLE'
                                ? 'missing'
                                : '—'}
                        </span>
                      </button>
                    </div>

                    {isExp && hasVersions && (
                      <div style={{ paddingLeft: 22, display: 'flex', flexDirection: 'column', gap: 2, marginBottom: 4 }}>
                        {node.versions.map((ver) => (
                          <button
                            key={ver.result_id}
                            type="button"
                            className="wb-tree-row"
                            style={{ padding: '4px 6px', fontSize: 11.5 }}
                            onClick={() => {
                              navigateForOp(ver.operation);
                              if (ver.status === 'COMPLETED') selectResultForDisplay(ver);
                              else notify(ver.availability_note || 'Result artifact unavailable', 'warning');
                            }}
                            onContextMenu={(e) => handleResultContextMenu(e, ver)}
                          >
                            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', color: ver.status === 'COMPLETED' ? 'var(--text-secondary)' : 'var(--status-error)' }}>
                              {ver.version_label} · {ver.scope_summary}
                            </span>
                            <span className="mono" style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>
                              {ver.status === 'COMPLETED' ? 'OK' : 'UNAVAIL'}
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};
