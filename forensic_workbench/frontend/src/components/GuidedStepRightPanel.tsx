import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  CarFront,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Columns,
  Cpu,
  Eye,
  FileCheck2,
  Loader2,
  Play,
  RotateCcw,
  ScanFace,
  Sliders,
  Sparkles,
  Upload,
  Users,
  XCircle,
} from 'lucide-react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { MANUAL_PREPROCESS_CATALOG } from '../state/workflowDefaults';
import { useWorkbenchStore } from '../state/WorkbenchStoreContext';
import { PreprocessStepDraft, ResultRecord } from '../types';
import { StatusBadge } from './ForensicBadges';

const DETECTION_OPS = new Set([
  'm8_find_plates',
  'm7_analyze',
  'm8_alpr',
  'm9_find_faces',
  'm8_m9_find_faces_and_plates',
]);

function formatPtsMs(ptsUs?: number | null, frameIdx?: number | null, fps?: number | null): string {
  if (typeof ptsUs === 'number' && Number.isFinite(ptsUs)) {
    const sec = ptsUs / 1_000_000;
    return `${sec.toFixed(2)}s`;
  }
  if (typeof frameIdx === 'number' && fps && fps > 0) {
    return `${(frameIdx / fps).toFixed(2)}s`;
  }
  return '—';
}

function plateOutcomeLabel(obs: any): { label: string; tone: 'green' | 'amber' | 'red' | 'slate' } {
  const out = String(obs?.typed_outcome || '');
  const fc = String(obs?.failure_classification || '');
  if (out === 'READABLE_CANDIDATE') return { label: 'Readable candidate', tone: 'green' };
  if (fc === 'OCR_NOT_ATTEMPTED_BUDGET') return { label: 'OCR deferred', tone: 'amber' };
  if (out === 'PARTIAL_OR_CONFLICTING') return { label: 'Partial / conflicting', tone: 'amber' };
  if (out === 'CANDIDATE_FOUND_UNREADABLE') return { label: 'Unreadable plate crop', tone: 'slate' };
  return { label: out || 'Detected plate', tone: 'slate' };
}

export const GuidedStepRightPanel: React.FC<{
  width: number;
  onOpenImport: () => void;
}> = ({ width, onOpenImport }) => {
  const { notify } = useWorkbenchFeedback();
  const {
    activeSession,
    activeEvidence,
    context,
    jobs,
    results,
    workflowStep,
    preprocessMode,
    autoPreprocessSettings,
    manualSteps,
    manualDirtySinceRun,
    selectedPreprocessResultId,
    selectedDetectionResultId,
    reusedResultIds,
    setWorkflowStep,
    setPreprocessMode,
    setAutoPreprocessSettings,
    setManualSteps,
    setSelectedPreprocessResultId,
    setSelectedDetectionResultId,
    setDerivedInputForActiveEvidence,
    setCurrentFrame,
    setViewerTarget,
    setHighlightedBox,
    setGuidedModeActive,
    setWorkspace,
    submitOperation,
    submitGoalWorkflow,
    cancelBackendJob,
    retryBackendJob,
    selectResultForDisplay,
  } = useWorkbenchStore();

  const [autoOptsOpen, setAutoOptsOpen] = useState(false);
  const [expandedParamOp, setExpandedParamOp] = useState<string | null>(null);
  const [previewBusy, setPreviewBusy] = useState(false);
  const [previewData, setPreviewData] = useState<any>(null);
  const [detOptsOpen, setDetOptsOpen] = useState(false);
  const [secondaryOpen, setSecondaryOpen] = useState(false);
  const [sampleStride, setSampleStride] = useState<number>(2);
  const [personConf, setPersonConf] = useState<number>(0.25);
  const [provOpen, setProvOpen] = useState(false);
  const [useOriginalOverride, setUseOriginalOverride] = useState<boolean>(false);

  const eid = activeEvidence?.evidence_id || null;
  const activeDerivedId = eid ? context.selected_input_artifact_by_evidence[eid] || null : null;

  // Preprocessing results and jobs scoped to active recording
  const prepResults = useMemo(
    () =>
      results.filter(
        (r) => (r.operation === 'auto_preprocess' || r.operation === 'manual_preprocess') && r.status === 'COMPLETED',
      ),
    [results],
  );

  const selectedPrepResult: ResultRecord | null = useMemo(() => {
    if (useOriginalOverride || !activeDerivedId) return null;
    if (selectedPreprocessResultId) {
      const m = prepResults.find((r) => r.result_id === selectedPreprocessResultId);
      if (m) return m;
    }
    return prepResults.find((r) => r.result_id === activeDerivedId) || prepResults[0] || null;
  }, [prepResults, selectedPreprocessResultId, activeDerivedId, useOriginalOverride]);

  const activePrepJob = useMemo(
    () =>
      jobs.find(
        (j) =>
          j.evidence_id === eid &&
          (j.operation === 'auto_preprocess' || j.operation === 'manual_preprocess') &&
          ['QUEUED', 'PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status),
      ) || null,
    [jobs, eid],
  );

  const latestFailedPrepJob = useMemo(
    () =>
      jobs.find(
        (j) =>
          j.evidence_id === eid &&
          (j.operation === 'auto_preprocess' || j.operation === 'manual_preprocess') &&
          ['FAILED', 'CANCELLED'].includes(j.status),
      ) || null,
    [jobs, eid],
  );

  // Detection jobs & results scoped to active recording
  const detResults = useMemo(
    () => results.filter((r) => DETECTION_OPS.has(r.operation) && r.status === 'COMPLETED'),
    [results],
  );

  const selectedDetResult: ResultRecord | null = useMemo(() => {
    if (selectedDetectionResultId) {
      const exact = detResults.find((r) => r.result_id === selectedDetectionResultId);
      if (exact) return exact;
    }
    return detResults[0] || null;
  }, [detResults, selectedDetectionResultId]);

  const activeDetJob = useMemo(
    () =>
      jobs.find(
        (j) =>
          j.evidence_id === eid &&
          DETECTION_OPS.has(j.operation) &&
          ['QUEUED', 'PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status),
      ) || null,
    [jobs, eid],
  );

  const latestDetJobForEvidence = useMemo(
    () => jobs.find((j) => j.evidence_id === eid && DETECTION_OPS.has(j.operation)) || null,
    [jobs, eid],
  );

  const manualDirtyForActiveSelection =
    preprocessMode === 'manual' &&
    !useOriginalOverride &&
    manualDirtySinceRun &&
    (!selectedPrepResult || selectedPrepResult.operation === 'manual_preprocess');

  const effectiveDetectionInputId: string | null = useMemo(() => {
    if (useOriginalOverride) return null;
    if (selectedPrepResult && selectedPrepResult.payload?.eligible_for_detection !== false) {
      return selectedPrepResult.result_id;
    }
    return null;
  }, [useOriginalOverride, selectedPrepResult]);

  const upstreamPrepForDetResult = useMemo(() => {
    if (!selectedDetResult?.input_artifact_id) return null;
    return results.find((r) => r.result_id === selectedDetResult.input_artifact_id) || null;
  }, [selectedDetResult, results]);

  const handlePreviewPreprocess = async () => {
    if (!activeSession || !activeEvidence) return;
    setPreviewBusy(true);
    try {
      const stepsPayload =
        preprocessMode === 'manual'
          ? manualSteps.map((s) => ({
              module: s.module,
              operation: s.operation,
              enabled: s.enabled,
              params: s.params,
            }))
          : null;
      const res = await workbenchApi.preprocessPreview({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        frame_index: context.current_frame || 0,
        mode: preprocessMode,
        steps: stepsPayload,
        allow_lead: autoPreprocessSettings.allow_lead,
        watermark_lead: true,
        apply_detail_cleanup: autoPreprocessSettings.apply_detail_cleanup,
      });
      setPreviewData(res);
      notify(`Generated single-frame preview for Frame #${res.frame_index}.`, 'success');
    } catch (e: any) {
      notify(e.message || 'Preview generation failed', 'error');
    } finally {
      setPreviewBusy(false);
    }
  };

  const handleRunPreprocessing = async () => {
    if (!activeSession || !activeEvidence) return;
    setUseOriginalOverride(false);
    if (preprocessMode === 'automatic') {
      await submitOperation(
        'auto_preprocess',
        {
          start_frame: 0,
          end_frame: null,
          allow_lead: autoPreprocessSettings.allow_lead,
          apply_detail_cleanup: autoPreprocessSettings.apply_detail_cleanup,
          enable_stabilization: autoPreprocessSettings.enable_stabilization,
          watermark_lead: true,
        },
        { input_artifact_id: null, scope_mode: 'full_video' },
      );
    } else {
      const enabledCount = manualSteps.filter((s) => s.enabled).length;
      if (enabledCount === 0) {
        notify('Enable at least one preprocessing operation first.', 'warning');
        return;
      }
      await submitOperation(
        'manual_preprocess',
        {
          start_frame: 0,
          end_frame: null,
          steps: manualSteps.map((s) => ({
            module: s.module,
            operation: s.operation,
            enabled: s.enabled,
            params: s.params,
          })),
          allow_lead: autoPreprocessSettings.allow_lead,
          watermark_lead: true,
        },
        { input_artifact_id: null, scope_mode: 'full_video' },
      );
    }
  };

  const moveManualStep = (index: number, delta: -1 | 1) => {
    const nextIdx = index + delta;
    if (nextIdx < 0 || nextIdx >= manualSteps.length) return;
    const copy = [...manualSteps];
    const [item] = copy.splice(index, 1);
    copy.splice(nextIdx, 0, item);
    setManualSteps(copy, true);
  };

  const toggleManualStep = (id: string) => {
    setManualSteps(
      manualSteps.map((s) => (s.id === id ? { ...s, enabled: !s.enabled } : s)),
      true,
    );
  };

  const updateManualParam = (id: string, key: string, val: any) => {
    setManualSteps(
      manualSteps.map((s) => (s.id === id ? { ...s, params: { ...s.params, [key]: val } } : s)),
      true,
    );
  };

  const handleStartPlateDetection = async () => {
    if (manualDirtyForActiveSelection) {
      notify('Manual preprocessing settings changed. Run preprocessing again or switch to Original Recording.', 'warning');
      return;
    }
    await submitGoalWorkflow('find_plates', {
      start_frame: 0,
      end_frame: null,
      sample_stride: sampleStride,
      input_artifact_id: effectiveDetectionInputId,
      scope_mode: 'full_video',
    });
  };

  const handleStartPersonDetection = async () => {
    if (manualDirtyForActiveSelection) {
      notify('Manual preprocessing settings changed. Run preprocessing again or switch to Original Recording.', 'warning');
      return;
    }
    const resp = await submitOperation(
      'm7_analyze',
      {
        model_id: 'yolox_nano',
        runtime: 'onnxruntime',
        target_group: 'people',
        custom_classes: [],
        tracker_type: 'bytetrack',
        motion_method: 'none',
        conf_threshold: personConf,
        start_frame: 0,
        end_frame: null,
        sample_stride: sampleStride,
      },
      {
        input_artifact_id: effectiveDetectionInputId,
        scope_mode: 'full_video',
      },
    );
    if (resp?.reused && resp?.result) {
      setWorkflowStep('review');
    }
  };

  const handleStartCombinedSecondary = async () => {
    if (manualDirtyForActiveSelection) {
      notify('Manual preprocessing settings changed. Run preprocessing again or switch to Original Recording.', 'warning');
      return;
    }
    await submitGoalWorkflow('find_faces_and_plates', {
      start_frame: 0,
      end_frame: null,
      sample_stride: sampleStride,
      input_artifact_id: effectiveDetectionInputId,
      scope_mode: 'full_video',
    });
  };

  const seekAndHighlight = (
    rawFrameIdx: number,
    bbox?: number[] | null,
    label?: string,
    tone: 'accent' | 'green' | 'amber' = 'accent',
    showProcessed = false,
  ) => {
    const offset = Number(upstreamPrepForDetResult?.payload?.source_frame_offset || 0);
    const frameMapped = upstreamPrepForDetResult?.payload?.frame_mapping_available !== false;
    const mappedFrame = frameMapped ? rawFrameIdx + offset : rawFrameIdx;
    setCurrentFrame(Math.max(0, mappedFrame));
    if (showProcessed && upstreamPrepForDetResult) {
      selectResultForDisplay(upstreamPrepForDetResult);
      setViewerTarget({ mode: 'processed', result: upstreamPrepForDetResult });
    } else {
      setViewerTarget({ mode: 'original', result: upstreamPrepForDetResult || selectedDetResult });
    }
    if (Array.isArray(bbox) && bbox.length === 4) {
      setHighlightedBox({
        bbox_xyxy: [Number(bbox[0]), Number(bbox[1]), Number(bbox[2]), Number(bbox[3])],
        frame_index: mappedFrame,
        label,
        tone,
      });
    } else {
      setHighlightedBox(null);
    }
  };

  const panelWrapStyle: React.CSSProperties = {
    width,
    minWidth: width,
    background: 'var(--bg-nav)',
    borderLeft: '1px solid var(--border-subtle)',
    display: 'flex',
    flexDirection: 'column',
    overflow: 'hidden',
  };

  if (!activeEvidence) {
    return (
      <aside aria-label="Workflow inspector" style={panelWrapStyle}>
        <div style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ fontWeight: 600, fontSize: 14 }}>Step 1 · Input Footage</div>
          <p style={{ margin: 0, fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.5 }}>
            Import or drop a surveillance recording to start the workflow. Original files stay read-only while previews and outputs are linked per case.
          </p>
          <button type="button" className="btn btn-primary" onClick={onOpenImport}>
            <Upload size={14} /> Import footage
          </button>
        </div>
      </aside>
    );
  }

  // ==================== STEP 1: INPUT ====================
  if (workflowStep === 'input') {
    const durSec =
      activeEvidence.fps && activeEvidence.fps > 0 && activeEvidence.nb_frames
        ? (activeEvidence.nb_frames / activeEvidence.fps).toFixed(2)
        : activeEvidence.duration_seconds
          ? Number(activeEvidence.duration_seconds).toFixed(2)
          : '—';

    return (
      <aside aria-label="Step 1 Input" style={panelWrapStyle}>
        <div style={{ padding: '12px 14px', borderBottom: '1px solid var(--border-subtle)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span style={{ fontWeight: 600, fontSize: 13.5 }}>1. Input Footage</span>
          <StatusBadge label={activeEvidence.proxy?.proxy_url ? 'Preview Ready' : activeEvidence.proxy?.error ? 'Preview Issue' : 'Loaded'} tone={activeEvidence.proxy?.proxy_url ? 'green' : 'amber'} />
        </div>

        <div style={{ flex: 1, overflowY: 'auto', padding: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="panel" style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ fontSize: 13, fontWeight: 600, wordBreak: 'break-all' }}>{activeEvidence.filename}</div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, fontSize: 12 }}>
              <div><span style={{ color: 'var(--text-muted)' }}>Case</span><div>{activeSession?.session_name || '—'}</div></div>
              <div><span style={{ color: 'var(--text-muted)' }}>Duration</span><div className="mono">{durSec}s ({activeEvidence.nb_frames || activeEvidence.frame_count || '?'}f)</div></div>
              <div><span style={{ color: 'var(--text-muted)' }}>Dimensions</span><div className="mono">{activeEvidence.width || '?'}×{activeEvidence.height || '?'}</div></div>
              <div><span style={{ color: 'var(--text-muted)' }}>Codec / FPS</span><div className="mono">{activeEvidence.video_codec || activeEvidence.container || 'MP4'} · {activeEvidence.fps ? Number(activeEvidence.fps).toFixed(1) : '?'} fps</div></div>
            </div>
            <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', borderTop: '1px solid var(--border-subtle)', paddingTop: 8 }}>
              <div>Originals remain read-only. SHA-256: <span className="mono">{String(activeEvidence.sha256 || '').slice(0, 16)}...</span></div>
              <div style={{ marginTop: 4, color: 'var(--text-muted)' }}>
                {activeEvidence.proxy?.proxy_url
                  ? 'Viewer plays a seek-indexed viewing proxy; backend jobs read the verified original.'
                  : activeEvidence.proxy?.error
                    ? `Preview warning: ${activeEvidence.proxy.error}`
                    : 'Preparing viewing proxy or displaying original image directly.'}
              </div>
            </div>
          </div>

          <button type="button" className="btn" onClick={onOpenImport}>
            <Upload size={14} /> Import or switch recording
          </button>

          <button
            type="button"
            className="btn btn-primary"
            onClick={() => setWorkflowStep('preprocessing')}
          >
            Continue to Preprocessing
          </button>
        </div>
      </aside>
    );
  }

  // ==================== STEP 2: PREPROCESSING ====================
  if (workflowStep === 'preprocessing') {
    const appliedOps: any[] = selectedPrepResult?.payload?.applied_operations || [];
    const skippedOps: any[] = selectedPrepResult?.payload?.skipped_operations || [];
    const isReused = Boolean(selectedPrepResult && reusedResultIds[selectedPrepResult.result_id]);

    return (
      <aside aria-label="Step 2 Preprocessing" style={panelWrapStyle}>
        <div style={{ padding: '12px 14px', borderBottom: '1px solid var(--border-subtle)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span style={{ fontWeight: 600, fontSize: 13.5 }}>2. Preprocessing</span>
          {selectedPrepResult ? (
            <StatusBadge
              label={manualDirtyForActiveSelection ? 'Config Edited (Re-run Needed)' : `${selectedPrepResult.version_label} Ready`}
              tone={manualDirtyForActiveSelection ? 'amber' : 'green'}
            />
          ) : (
            <StatusBadge label={preprocessMode === 'automatic' ? 'Automatic Mode' : 'Manual Mode'} tone="slate" />
          )}
        </div>

        <div style={{ flex: 1, overflowY: 'auto', padding: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
          {/* Mode Chooser */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
            <button
              type="button"
              className={`wb-mode-card ${preprocessMode === 'automatic' ? 'active' : ''}`}
              onClick={() => setPreprocessMode('automatic')}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 600, fontSize: 13 }}>
                <Sparkles size={13} style={{ color: 'var(--accent)' }} /> Automatic
              </div>
              <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 3 }}>
                Metric-guided conservative preset from recording photometry.
              </div>
            </button>

            <button
              type="button"
              className={`wb-mode-card ${preprocessMode === 'manual' ? 'active' : ''}`}
              onClick={() => setPreprocessMode('manual')}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 600, fontSize: 13 }}>
                <Sliders size={13} style={{ color: 'var(--accent)' }} /> Manual
              </div>
              <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 3 }}>
                Select, order, and tune supported operations.
              </div>
            </button>
          </div>

          {/* Automatic Mode Body */}
          {preprocessMode === 'automatic' ? (
            <div className="panel" style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 8 }}>
              <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.45 }}>
                Samples representative frames to detect underexposure, highlight glare, contrast compression, color casts, or noise, then selects a conservative preset (or a nominal contrast preset if balanced).
              </div>
              <button
                type="button"
                className="wb-tree-row"
                aria-expanded={autoOptsOpen}
                onClick={() => setAutoOptsOpen((v) => !v)}
                style={{ fontSize: 12, fontWeight: 600 }}
              >
                <span>Options</span>
                {autoOptsOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
              </button>
              {autoOptsOpen && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 7, paddingTop: 4, fontSize: 12 }}>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={autoPreprocessSettings.apply_detail_cleanup}
                      onChange={(e) => setAutoPreprocessSettings({ apply_detail_cleanup: e.target.checked })}
                    />
                    <span>Include compression deblocking cleanup</span>
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={autoPreprocessSettings.enable_stabilization}
                      onChange={(e) => setAutoPreprocessSettings({ enable_stabilization: e.target.checked })}
                    />
                    <span>Enable full-clip camera stabilization</span>
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={autoPreprocessSettings.allow_lead}
                      onChange={(e) => setAutoPreprocessSettings({ allow_lead: e.target.checked })}
                    />
                    <span>Allow AI low-light lead preset when dark</span>
                  </label>
                </div>
              )}
            </div>
          ) : (
            /* Manual Mode Operation Stack */
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {manualDirtyForActiveSelection && (
                <div style={{ padding: '8px 10px', borderRadius: 6, background: 'var(--status-warning-bg)', border: '1px solid var(--status-warning-border)', fontSize: 12, color: 'var(--status-warning)' }}>
                  Configuration edited after <strong>{selectedPrepResult?.version_label}</strong>. Preview or run preprocessing to apply these settings before detection.
                </div>
              )}

              {manualSteps.map((step: PreprocessStepDraft, idx: number) => {
                const spec = MANUAL_PREPROCESS_CATALOG.find((c) => c.operation === step.operation);
                const isExpanded = expandedParamOp === step.id;
                return (
                  <div
                    key={step.id}
                    className="panel"
                    style={{
                      padding: '8px 10px',
                      opacity: step.enabled ? 1 : 0.72,
                      borderColor: step.enabled ? 'var(--border-strong)' : 'var(--border-subtle)',
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                      <label style={{ display: 'flex', alignItems: 'center', gap: 7, cursor: 'pointer', fontSize: 12.5, fontWeight: 600 }}>
                        <input type="checkbox" checked={step.enabled} onChange={() => toggleManualStep(step.id)} />
                        <span>{step.label}</span>
                      </label>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 2 }}>
                        <button type="button" className="btn btn-xs" disabled={idx === 0} onClick={() => moveManualStep(idx, -1)} title="Move step earlier">
                          <ArrowUp size={11} />
                        </button>
                        <button type="button" className="btn btn-xs" disabled={idx === manualSteps.length - 1} onClick={() => moveManualStep(idx, 1)} title="Move step later">
                          <ArrowDown size={11} />
                        </button>
                      </div>
                    </div>
                    <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 3 }}>{step.description}</div>

                    {spec && spec.fields.length > 0 && (
                      <div style={{ marginTop: 6 }}>
                        <button
                          type="button"
                          className="btn btn-xs"
                          aria-expanded={isExpanded}
                          onClick={() => setExpandedParamOp(isExpanded ? null : step.id)}
                        >
                          {isExpanded ? 'Hide Expert Parameters' : 'Expert Parameters'}
                        </button>
                        {isExpanded && (
                          <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 8, paddingTop: 6, borderTop: '1px solid var(--border-subtle)' }}>
                            {spec.fields.map((f) => (
                              <label key={f.key} className="compact-field-label" style={{ fontSize: 11.5 }}>
                                <span>{f.label}</span>
                                {f.type === 'boolean' ? (
                                  <input
                                    type="checkbox"
                                    checked={Boolean(step.params[f.key])}
                                    onChange={(e) => updateManualParam(step.id, f.key, e.target.checked)}
                                  />
                                ) : f.type === 'select' ? (
                                  <select
                                    className="select"
                                    value={String(step.params[f.key] ?? f.options?.[0]?.value ?? '')}
                                    onChange={(e) => updateManualParam(step.id, f.key, e.target.value)}
                                  >
                                    {(f.options || []).map((o) => (
                                      <option key={o.value} value={o.value}>{o.label}</option>
                                    ))}
                                  </select>
                                ) : (
                                  <input
                                    type="number"
                                    className="input mono"
                                    min={f.min}
                                    max={f.max}
                                    step={f.step || 'any'}
                                    value={Number(step.params[f.key] ?? 0)}
                                    onChange={(e) => updateManualParam(step.id, f.key, Number(e.target.value))}
                                  />
                                )}
                              </label>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}

          {/* Action Buttons */}
          <div style={{ display: 'flex', gap: 8 }}>
            <button type="button" className="btn btn-sm" style={{ flex: 1 }} disabled={previewBusy} onClick={handlePreviewPreprocess}>
              {previewBusy ? <Loader2 size={13} className="spin" /> : <Eye size={13} />} Preview Frame #{context.current_frame || 0}
            </button>
            <button
              id="wb-btn-run-preprocessing"
              type="button"
              className="btn btn-sm btn-primary"
              style={{ flex: 1 }}
              disabled={Boolean(activePrepJob)}
              onClick={handleRunPreprocessing}
            >
              {activePrepJob ? <Loader2 size={13} className="spin" /> : <Play size={13} />} Run preprocessing
            </button>
          </div>

          {/* Original / Processed Single-Frame Preview Card */}
          {previewData && (
            <div className="panel" style={{ padding: 10, display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontSize: 12, fontWeight: 600 }}>Single-Frame Preview (#{previewData.frame_index})</span>
                <StatusBadge label={previewData.preset_name || previewData.mode} tone="slate" />
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                <div>
                  <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 3 }}>Original</div>
                  <img src={previewData.raw_url} alt="Original frame preview" style={{ width: '100%', borderRadius: 4, border: '1px solid var(--border-subtle)' }} />
                </div>
                <div>
                  <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 3 }}>Processed</div>
                  <img src={previewData.processed_url} alt="Processed frame preview" style={{ width: '100%', borderRadius: 4, border: '1px solid var(--accent-border)' }} />
                </div>
              </div>
            </div>
          )}

          {/* Active Preprocessing Job Progress */}
          {activePrepJob && (
            <div className="panel" style={{ padding: 10, display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12 }}>
                <span style={{ fontWeight: 600 }}>{activePrepJob.stage || 'Preprocessing footage...'}</span>
                <span className="mono" title="Estimated overall progress">~{Math.round(activePrepJob.progress_pct || 0)}%</span>
              </div>
              <div style={{ height: 5, background: 'var(--bg-app)', borderRadius: 3, overflow: 'hidden' }}>
                <div style={{ width: `${Math.min(100, activePrepJob.progress_pct || 0)}%`, height: '100%', background: 'var(--accent)' }} />
              </div>
              <button type="button" className="btn btn-xs btn-danger" onClick={() => cancelBackendJob(activePrepJob.job_id)}>
                Cancel Job
              </button>
            </div>
          )}

          {latestFailedPrepJob && !activePrepJob && !selectedPrepResult && (
            <div style={{ padding: 10, borderRadius: 6, background: 'var(--status-error-bg)', border: '1px solid var(--status-error-border)', fontSize: 12, color: 'var(--status-error)' }}>
              Last preprocessing run {latestFailedPrepJob.status.toLowerCase()}: {latestFailedPrepJob.error_message || 'No valid output produced.'}
            </div>
          )}

          {/* Completed Preprocessing Summary & Eligibility */}
          {selectedPrepResult && (
            <div className="panel" style={{ padding: 10, display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                <span style={{ fontSize: 12.5, fontWeight: 600 }}>
                  {selectedPrepResult.payload?.preset_name || selectedPrepResult.display_name}
                </span>
                <div style={{ display: 'flex', gap: 4 }}>
                  {isReused && <StatusBadge label="Saved result reused" tone="green" />}
                  <StatusBadge
                    label={selectedPrepResult.payload?.eligible_for_detection !== false ? 'Eligible for Detection' : 'Not Eligible'}
                    tone={selectedPrepResult.payload?.eligible_for_detection !== false ? 'green' : 'red'}
                  />
                </div>
              </div>
              <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                Output ID: {selectedPrepResult.result_id} · {selectedPrepResult.payload?.frames_processed || 0}f
              </div>
              {appliedOps.length > 0 && (
                <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                  Applied: {appliedOps.map((o) => o.display_name || o.operation).join(' → ')}
                </div>
              )}
              {skippedOps.length > 0 && (
                <div style={{ fontSize: 11.5, color: 'var(--status-warning)' }}>
                  Skipped: {skippedOps.map((s) => `${s.operation} (${s.reason})`).join('; ')}
                </div>
              )}
              {selectedPrepResult.payload?.eligible_for_detection !== false && !manualDirtyForActiveSelection && (
                <button type="button" className="btn btn-sm btn-primary" onClick={() => setWorkflowStep('detection')}>
                  Continue to Detection
                </button>
              )}
            </div>
          )}

          <button
            type="button"
            className="btn btn-xs"
            onClick={() => {
              setUseOriginalOverride(true);
              setDerivedInputForActiveEvidence(null);
              setWorkflowStep('detection');
            }}
          >
            Skip preprocessing and detect on Original Recording
          </button>
        </div>
      </aside>
    );
  }

  // ==================== STEP 3: DETECTION ====================
  if (workflowStep === 'detection') {
    const activeInputLabel = effectiveDetectionInputId && selectedPrepResult
      ? `${selectedPrepResult.operation === 'auto_preprocess' ? 'Automatic' : 'Manual'} Output (${selectedPrepResult.payload?.preset_name || selectedPrepResult.version_label})`
      : 'Original Recording (No preprocessing derivative)';

    return (
      <aside aria-label="Step 3 Detection" style={panelWrapStyle}>
        <div style={{ padding: '12px 14px', borderBottom: '1px solid var(--border-subtle)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span style={{ fontWeight: 600, fontSize: 13.5 }}>3. Detection</span>
          <StatusBadge label={effectiveDetectionInputId ? 'Using Preprocessed Input' : 'Using Original'} tone={effectiveDetectionInputId ? 'green' : 'slate'} />
        </div>

        <div style={{ flex: 1, overflowY: 'auto', padding: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
          {/* Explicit Input Source Card BEFORE Submission */}
          <div className="panel" style={{ padding: 10, display: 'flex', flexDirection: 'column', gap: 6 }}>
            <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase' }}>Input Sent to Detector</div>
            <div style={{ fontSize: 12.5, fontWeight: 600 }}>{activeInputLabel}</div>
            {effectiveDetectionInputId && selectedPrepResult && (
              <div className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                Artifact ID: {selectedPrepResult.result_id}
              </div>
            )}
            <div style={{ display: 'flex', gap: 6, marginTop: 2 }}>
              <button
                type="button"
                className="btn btn-xs"
                onClick={() => {
                  setUseOriginalOverride(!effectiveDetectionInputId ? false : true);
                  if (effectiveDetectionInputId) {
                    setDerivedInputForActiveEvidence(null);
                  } else if (selectedPrepResult) {
                    setDerivedInputForActiveEvidence(selectedPrepResult.result_id);
                  }
                }}
                disabled={!selectedPrepResult}
              >
                {effectiveDetectionInputId ? 'Switch to Original' : 'Use Latest Preprocessed'}
              </button>
              <button type="button" className="btn btn-xs" onClick={() => setWorkflowStep('preprocessing')}>
                Edit Preprocessing
              </button>
            </div>
          </div>

          {manualDirtyForActiveSelection && (
            <div style={{ padding: 10, borderRadius: 6, background: 'var(--status-warning-bg)', border: '1px solid var(--status-warning-border)', fontSize: 12, color: 'var(--status-warning)' }}>
              Manual preprocessing configuration has unapplied edits. Re-run preprocessing in Step 2 or switch input to Original Recording.
            </div>
          )}

          {/* Detection Target 1: Number Plate */}
          <div className="panel" style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontWeight: 600, fontSize: 13.5 }}>
                <CarFront size={15} style={{ color: 'var(--accent)' }} /> Number Plate Detection
              </span>
            </div>
            <p style={{ margin: 0, fontSize: 12, color: 'var(--text-secondary)', lineHeight: 1.45 }}>
              Searches frames for license plates, filters track crops, and runs Indian OCR recognition while preserving readable, partial, conflicting, or unreadable states.
            </p>
            <button
              id="wb-btn-primary-detection"
              type="button"
              className="btn btn-primary"
              disabled={Boolean(activeDetJob) || manualDirtyForActiveSelection}
              onClick={handleStartPlateDetection}
            >
              Start Number Plate Detection
            </button>
          </div>

          {/* Detection Target 2: Person */}
          <div className="panel" style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontWeight: 600, fontSize: 13.5 }}>
                <Users size={15} style={{ color: 'var(--accent)' }} /> Person Detection
              </span>
            </div>
            <p style={{ margin: 0, fontSize: 12, color: 'var(--text-secondary)', lineHeight: 1.45 }}>
              Runs ONNX Runtime object detection filtered to the person class with ByteTrack sequence tracking. Locates people even when faces are obscured or out of frame.
            </p>
            <button
              id="wb-btn-person-detection"
              type="button"
              className="btn btn-sm"
              style={{ borderColor: 'var(--accent-border)' }}
              disabled={Boolean(activeDetJob) || manualDirtyForActiveSelection}
              onClick={handleStartPersonDetection}
            >
              Start Person Detection
            </button>
          </div>

          {/* Detection Settings */}
          <button
            type="button"
            className="wb-tree-row"
            aria-expanded={detOptsOpen}
            onClick={() => setDetOptsOpen((v) => !v)}
            style={{ fontSize: 12, fontWeight: 600 }}
          >
            <span>Detection Options</span>
            {detOptsOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          </button>
          {detOptsOpen && (
            <div className="panel" style={{ padding: 10, display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
              <label className="compact-field-label">
                <span>Frame Stride</span>
                <input
                  type="number"
                  className="input mono"
                  min={1}
                  max={30}
                  value={sampleStride}
                  onChange={(e) => setSampleStride(Math.max(1, Number(e.target.value) || 1))}
                />
              </label>
              <label className="compact-field-label">
                <span>Person Confidence</span>
                <input
                  type="number"
                  className="input mono"
                  min={0.1}
                  max={0.9}
                  step={0.05}
                  value={personConf}
                  onChange={(e) => setPersonConf(Math.min(0.95, Math.max(0.05, Number(e.target.value) || 0.25)))}
                />
              </label>
            </div>
          )}

          {/* Active Detection Job Progress */}
          {activeDetJob && (
            <div className="panel" style={{ padding: 10, display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12 }}>
                <span style={{ fontWeight: 600 }}>{activeDetJob.stage || activeDetJob.display_name}</span>
                <span className="mono" title="Estimated overall progress">~{Math.round(activeDetJob.progress_pct || 0)}%</span>
              </div>
              <div style={{ height: 5, background: 'var(--bg-app)', borderRadius: 3, overflow: 'hidden' }}>
                <div style={{ width: `${Math.min(100, activeDetJob.progress_pct || 0)}%`, height: '100%', background: 'var(--accent)' }} />
              </div>
              <button type="button" className="btn btn-xs btn-danger" onClick={() => cancelBackendJob(activeDetJob.job_id)}>
                Cancel Detection Job
              </button>
            </div>
          )}

          {/* Secondary Tool: Combined Faces & Plates */}
          <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: 8 }}>
            <button
              type="button"
              className="wb-tree-row"
              aria-expanded={secondaryOpen}
              onClick={() => setSecondaryOpen((v) => !v)}
              style={{ fontSize: 12, color: 'var(--text-secondary)' }}
            >
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <ScanFace size={13} /> Secondary: Analyze faces &amp; plates
              </span>
              {secondaryOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            </button>
            {secondaryOpen && (
              <div className="panel" style={{ padding: 10, marginTop: 6, display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                  Runs the joint face + plate goal endpoint (`find_faces_and_plates`) with conservative facial enhancement.
                </div>
                <button
                  type="button"
                  className="btn btn-xs"
                  disabled={Boolean(activeDetJob) || manualDirtyForActiveSelection}
                  onClick={handleStartCombinedSecondary}
                >
                  Run Analyze faces &amp; plates
                </button>
              </div>
            )}
          </div>
        </div>
      </aside>
    );
  }

  // ==================== STEP 4: REVIEW ====================
  const isPlateResult = selectedDetResult?.operation === 'm8_find_plates' || selectedDetResult?.operation === 'm8_alpr';
  const isPersonResult = selectedDetResult?.operation === 'm7_analyze';
  const isCombinedResult = selectedDetResult?.operation === 'm8_m9_find_faces_and_plates';

  const plateObservations: any[] = isPlateResult
    ? (selectedDetResult?.payload?.observations || selectedDetResult?.payload?.detections || [])
    : isCombinedResult
      ? (selectedDetResult?.payload?.m8_result?.observations || [])
      : [];

  const personTracks: any[] = isPersonResult ? (selectedDetResult?.payload?.tracks || []) : [];
  const personDetections: any[] = isPersonResult ? (selectedDetResult?.payload?.detections || []) : [];
  const faceObservations: any[] = isCombinedResult ? (selectedDetResult?.payload?.m9_result?.observations || []) : [];

  const showJobTerminalAlert =
    latestDetJobForEvidence &&
    !activeDetJob &&
    ['FAILED', 'CANCELLED', 'PARTIAL_FAILURE'].includes(latestDetJobForEvidence.status);

  return (
    <aside aria-label="Step 4 Review" style={panelWrapStyle}>
      <div style={{ padding: '12px 14px', borderBottom: '1px solid var(--border-subtle)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <span style={{ fontWeight: 600, fontSize: 13.5 }}>4. Review Findings</span>
        {selectedDetResult && reusedResultIds[selectedDetResult.result_id] && (
          <StatusBadge label="Saved result reused" tone="green" />
        )}
      </div>

      <div style={{ flex: 1, overflowY: 'auto', padding: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
        {/* Run Switcher scoped to Active Recording */}
        {detResults.length > 0 && (
          <label className="compact-field-label">
            <span>Saved Detection Run ({activeEvidence.filename})</span>
            <select
              className="select"
              value={selectedDetResult?.result_id || ''}
              onChange={(e) => {
                const chosen = detResults.find((r) => r.result_id === e.target.value);
                if (chosen) {
                  setSelectedDetectionResultId(chosen.result_id);
                  setHighlightedBox(null);
                  selectResultForDisplay(chosen);
                }
              }}
            >
              {detResults.map((r) => (
                <option key={r.result_id} value={r.result_id}>
                  {r.version_label} · {r.display_name} ({r.input_artifact_id ? `Input ${r.input_artifact_id.slice(0, 8)}` : 'Original'})
                </option>
              ))}
            </select>
          </label>
        )}

        {/* Active Job / Failed / Cancelled / Partial Alerts */}
        {activeDetJob && (
          <div className="panel" style={{ padding: 10, display: 'flex', flexDirection: 'column', gap: 6 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12 }}>
              <span>{activeDetJob.stage || 'Running detection...'}</span>
              <span className="mono" title="Estimated overall progress">~{Math.round(activeDetJob.progress_pct || 0)}%</span>
            </div>
            <button type="button" className="btn btn-xs btn-danger" onClick={() => cancelBackendJob(activeDetJob.job_id)}>
              Cancel
            </button>
          </div>
        )}

        {showJobTerminalAlert && (
          <div
            style={{
              padding: 10,
              borderRadius: 6,
              background: latestDetJobForEvidence!.status === 'FAILED' ? 'var(--status-error-bg)' : 'var(--status-warning-bg)',
              border: `1px solid ${latestDetJobForEvidence!.status === 'FAILED' ? 'var(--status-error-border)' : 'var(--status-warning-border)'}`,
              fontSize: 12,
              display: 'flex',
              flexDirection: 'column',
              gap: 6,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 600 }}>
              {latestDetJobForEvidence!.status === 'FAILED' ? <XCircle size={14} /> : <AlertTriangle size={14} />}
              <span>
                Latest job status: {latestDetJobForEvidence!.status} ({latestDetJobForEvidence!.display_name})
              </span>
            </div>
            {latestDetJobForEvidence!.error_message && <div>{latestDetJobForEvidence!.error_message}</div>}
            <button type="button" className="btn btn-xs" onClick={() => retryBackendJob(latestDetJobForEvidence!.job_id)}>
              <RotateCcw size={11} /> Retry Job
            </button>
          </div>
        )}

        {!selectedDetResult && !activeDetJob ? (
          <div className="panel" style={{ padding: 12, fontSize: 12.5, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div>No completed detection findings for this recording yet.</div>
            <button type="button" className="btn btn-sm btn-primary" onClick={() => setWorkflowStep('detection')}>
              Go to Detection
            </button>
          </div>
        ) : null}

        {/* NUMBER PLATE RESULTS */}
        {selectedDetResult && (isPlateResult || isCombinedResult) && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-secondary)' }}>
              Number Plate Findings ({plateObservations.length})
            </div>
            {plateObservations.length === 0 ? (
              <div className="panel" style={{ padding: 10, fontSize: 12, color: 'var(--text-muted)' }}>
                Completed search with zero number plate candidates detected.
              </div>
            ) : (
              plateObservations.map((obs: any, idx: number) => {
                const badge = plateOutcomeLabel(obs);
                const firstCrop = obs.saved_crops
                  ? (obs.saved_crops.raw || (Object.values(obs.saved_crops)[0] as any))
                  : null;
                const ocrText = obs.top_candidate_text || obs.raw_ocr_text || obs.partial_pattern || null;
                const hasOcrConf =
                  Array.isArray(obs.ocr_attempts) &&
                  obs.ocr_attempts.length > 0 &&
                  typeof obs.calibrated_confidence === 'number' &&
                  obs.calibrated_confidence > 0;
                const fIdx = Number(obs.best_source_frame_index ?? obs.frame_index ?? 0);
                const bbox = obs.best_bbox_xyxy || obs.bbox_xyxy;

                return (
                  <div key={obs.local_plate_track_id || idx} className="panel" style={{ padding: 10, display: 'flex', flexDirection: 'column', gap: 6 }}>
                    <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                      {firstCrop?.url && (
                        <img
                          src={firstCrop.url}
                          alt={`Plate crop ${obs.local_plate_track_id || idx}`}
                          style={{ width: 78, height: 34, objectFit: 'contain', background: '#000', borderRadius: 4, border: '1px solid var(--border-subtle)' }}
                        />
                      )}
                      <div style={{ flex: 1, minWidth: 0 }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 4 }}>
                          <span className="mono" style={{ fontSize: 13, fontWeight: 700, color: 'var(--text-primary)' }}>
                            {ocrText || 'Unresolved text'}
                          </span>
                          <StatusBadge label={badge.label} tone={badge.tone} />
                        </div>
                        <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 2 }}>
                          Frame #{fIdx} · {formatPtsMs(obs.best_source_pts_us, fIdx, activeEvidence.fps)}
                          {hasOcrConf ? ` · OCR ${(obs.calibrated_confidence * 100).toFixed(0)}%` : ''}
                        </div>
                      </div>
                    </div>

                    <div style={{ display: 'flex', gap: 6 }}>
                      <button
                        type="button"
                        className="btn btn-xs"
                        style={{ flex: 1 }}
                        onClick={() =>
                          seekAndHighlight(fIdx, bbox, ocrText || obs.local_plate_track_id, badge.tone === 'green' ? 'green' : 'accent', false)
                        }
                      >
                        Jump to Original Frame
                      </button>
                      {upstreamPrepForDetResult && (
                        <button
                          type="button"
                          className="btn btn-xs"
                          onClick={() =>
                            seekAndHighlight(fIdx, bbox, ocrText || obs.local_plate_track_id, 'amber', true)
                          }
                        >
                          Processed Frame
                        </button>
                      )}
                    </div>
                  </div>
                );
              })
            )}
          </div>
        )}

        {/* PERSON RESULTS */}
        {selectedDetResult && isPersonResult && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div className="panel" style={{ padding: 10, display: 'flex', flexDirection: 'column', gap: 4 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12 }}>
                <span style={{ color: 'var(--text-secondary)' }}>Person detections (frames):</span>
                <span className="mono" style={{ fontWeight: 700 }}>
                  {selectedDetResult.payload?.person_detection_count ?? personDetections.length}
                </span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12 }}>
                <span style={{ color: 'var(--text-secondary)' }}>Tracked sequences (ByteTrack):</span>
                <span className="mono" style={{ fontWeight: 700 }}>
                  {selectedDetResult.payload?.person_track_count ?? personTracks.length}
                </span>
              </div>
              <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                Note: Sequence tracks reflect continuous frame overlap, not unique-person identity across cuts.
              </div>
            </div>

            {personDetections.length === 0 ? (
              <div className="panel" style={{ padding: 10, fontSize: 12, color: 'var(--text-muted)' }}>
                Completed scan with zero person detections.
              </div>
            ) : (
              personDetections.slice(0, 40).map((d: any, idx: number) => {
                const fIdx = Number(d.frame_index ?? 0);
                const trk = d.track_id ? `Track #${d.track_id}` : `Person #${idx + 1}`;
                const confStr = typeof d.confidence === 'number' ? `${(d.confidence * 100).toFixed(0)}%` : '—';
                return (
                  <button
                    key={`${fIdx}-${idx}`}
                    type="button"
                    className="panel"
                    style={{ padding: '8px 10px', textAlign: 'left', cursor: 'pointer', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}
                    onClick={() => seekAndHighlight(fIdx, d.bbox_xyxy, `${trk} (${confStr})`, 'accent', Boolean(upstreamPrepForDetResult))}
                  >
                    <div>
                      <div style={{ fontSize: 12.5, fontWeight: 600 }}>{trk}</div>
                      <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                        Frame #{fIdx} · {formatPtsMs(d.timestamp_us, fIdx, activeEvidence.fps)} · Box [{(d.bbox_xyxy || []).map((v: number) => Math.round(v)).join(', ')}]
                      </div>
                    </div>
                    <StatusBadge label={confStr} tone="slate" />
                  </button>
                );
              })
            )}
          </div>
        )}

        {/* SECONDARY COMBINED FACE OBSERVATIONS */}
        {selectedDetResult && isCombinedResult && faceObservations.length > 0 && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-secondary)' }}>
              Face Observations ({faceObservations.length})
            </div>
            {faceObservations.map((fobs: any, i: number) => (
              <div key={fobs.face_track_id || i} className="panel" style={{ padding: 8, fontSize: 12 }}>
                <div style={{ fontWeight: 600 }}>{fobs.face_track_id || `Face ${i + 1}`} · {fobs.typed_outcome}</div>
                <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  Frame #{fobs.best_source_frame_index ?? '?'}
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Provenance & Technical Details (Expandable) */}
        {selectedDetResult && (
          <div className="panel" style={{ overflow: 'hidden' }}>
            <button
              type="button"
              className="collapsible-header"
              aria-expanded={provOpen}
              onClick={() => setProvOpen((v) => !v)}
              style={{ padding: '8px 12px', fontSize: 12.5 }}
            >
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <FileCheck2 size={13} /> Provenance &amp; Technical Details
              </span>
              {provOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            </button>
            {provOpen && (
              <div style={{ padding: '8px 12px 12px', borderTop: '1px solid var(--border-subtle)', fontSize: 11.5, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 4 }}>
                <div><strong>Recording:</strong> {activeEvidence.filename}</div>
                <div>
                  <strong>Preprocessing Input:</strong>{' '}
                  {upstreamPrepForDetResult
                    ? `${upstreamPrepForDetResult.display_name} (${upstreamPrepForDetResult.payload?.preset_name || upstreamPrepForDetResult.version_label}) [${upstreamPrepForDetResult.result_id}]`
                    : 'Original Recording (unmodified)'}
                </div>
                <div><strong>Detector / Model:</strong> {selectedDetResult.model_id || selectedDetResult.display_name} ({selectedDetResult.runtime || 'cpu'})</div>
                <div className="mono"><strong>Result ID:</strong> {selectedDetResult.result_id}</div>
                <div className="mono"><strong>Job ID:</strong> {selectedDetResult.job_id || '—'}</div>
                <div className="mono"><strong>Input SHA-256:</strong> {String(selectedDetResult.input_sha256 || '').slice(0, 16)}...</div>
                <div>
                  <strong>Frame Time Reference:</strong>{' '}
                  {upstreamPrepForDetResult?.payload?.frame_mapping_available === false
                    ? 'Processed timestamp (stabilized geometry differs from source frame cadence)'
                    : `Mapped to original frame cadence (+${upstreamPrepForDetResult?.payload?.source_frame_offset || 0}f offset)`}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Compare & Next Actions */}
        {selectedDetResult && (
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              type="button"
              className="btn btn-xs"
              style={{ flex: 1 }}
              onClick={() => {
                setGuidedModeActive(false);
                setWorkspace('compare');
              }}
            >
              <Columns size={12} /> Open in Compare
            </button>
            <button type="button" className="btn btn-xs" style={{ flex: 1 }} onClick={() => setWorkflowStep('detection')}>
              New Detection Run
            </button>
          </div>
        )}
      </div>
    </aside>
  );
};
