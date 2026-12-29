import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  CarFront,
  Check,
  ChevronDown,
  ChevronRight,
  Eye,
  FileCheck2,
  FolderUp,
  Loader2,
  Plus,
  RotateCcw,
  ScanFace,
  Sliders,
  Upload,
  Users,
  X,
  XCircle,
} from 'lucide-react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { MANUAL_PREPROCESS_CATALOG } from '../state/workflowDefaults';
import { useWorkbenchStore } from '../state/WorkbenchStoreContext';
import { ContextMenuItem, PreprocessStepDraft, ResultRecord } from '../types';
import { StatusBadge } from './ForensicBadges';
import { AnalysisDecisionsModal } from './AnalysisDecisionsModal';
import { SharedViewerAndTimeline } from './SharedViewerAndTimeline';

const RELEVANT_VEHICLE_CLASSES = new Set(['car', 'motorcycle', 'motorbike', 'bus', 'truck', 'bicycle', 'auto-rickshaw', 'van', 'suv', 'vehicle']);
const RELEVANT_PERSON_CLASSES = new Set(['person', 'pedestrian']);

function classifyPlateObservation(obs: any): 'supported' | 'partial' | 'ambiguous' | 'unreadable' | 'unsupported' {
  const out = String(obs?.typed_outcome || '').toUpperCase();
  const txt = String(obs?.top_candidate_text || obs?.raw_ocr_text || '').replace(/[^A-Z0-9]/gi, '');
  if (out === 'READABLE_CANDIDATE' && txt.length >= 6) return 'supported';
  if (out === 'CANDIDATE_FOUND_UNREADABLE' || !txt) return 'unreadable';
  if (txt.length <= 3) return 'partial';
  if (out === 'PARTIAL_OR_CONFLICTING') return 'ambiguous';
  return txt.length >= 4 && txt.length <= 12 ? 'supported' : 'unsupported';
}

const RESULT_OPS = new Set([
  'unified_goal',
  'm8_find_plates',
  'm7_analyze',
  'm8_alpr',
  'm9_find_faces',
  'm8_m9_find_faces_and_plates',
]);

function formatPtsSeconds(ptsUs?: number | null, frameIdx?: number | null, fps?: number | null): string {
  if (typeof ptsUs === 'number' && Number.isFinite(ptsUs)) {
    return `${(ptsUs / 1_000_000).toFixed(2)}s`;
  }
  if (typeof frameIdx === 'number' && fps && fps > 0) {
    return `${(frameIdx / fps).toFixed(2)}s`;
  }
  return '—';
}

function plateBadge(obs: any): { label: string; tone: 'green' | 'amber' | 'slate' } {
  const out = String(obs?.typed_outcome || '');
  const fc = String(obs?.failure_classification || '');
  if (out === 'READABLE_CANDIDATE') return { label: 'READABLE', tone: 'green' };
  if (fc === 'OCR_NOT_ATTEMPTED_BUDGET') return { label: 'OCR DEFERRED', tone: 'amber' };
  if (out === 'PARTIAL_OR_CONFLICTING') return { label: 'PARTIAL', tone: 'amber' };
  if (out === 'CANDIDATE_FOUND_UNREADABLE') return { label: 'UNREADABLE', tone: 'slate' };
  return { label: out || 'DETECTED', tone: 'slate' };
}

export const ChangeFootageModal: React.FC<{
  open: boolean;
  onClose: () => void;
}> = ({ open, onClose }) => {
  const { notify } = useWorkbenchFeedback();
  const { state, activeSession, activeEvidence, refreshAll, selectEvidenceItem } = useWorkbenchStore();
  const [filePath, setFilePath] = useState('');
  const [busy, setBusy] = useState(false);
  const [uploadPct, setUploadPct] = useState<string | null>(null);

  if (!open) return null;

  const ensureSession = async () => {
    if (activeSession) return activeSession.session_id;
    const s = await workbenchApi.createSession('Local case', 'PS-09 Workbench');
    return s.session_id;
  };

  const handleImportPath = async () => {
    if (!filePath.trim()) return;
    setBusy(true);
    try {
      const sid = await ensureSession();
      await workbenchApi.importVideo(sid, filePath.trim());
      setFilePath('');
      await refreshAll();
      onClose();
      notify('Opened source recording read-only.', 'success');
    } catch (e: any) {
      notify(e.message || 'Import failed', 'error');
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
        setUploadPct(`Uploading ${f.name} (0%)...`);
        await workbenchApi.uploadVideo(sid, f, (p) => {
          setUploadPct(p < 99 ? `Uploading ${f.name} (${p}%)...` : `Preparing proxy for ${f.name}...`);
        });
      }
      await refreshAll();
      onClose();
      notify('Uploaded footage into isolated case workspace.', 'success');
    } catch (e: any) {
      notify(e.message || 'Upload failed', 'error');
    } finally {
      setBusy(false);
      setUploadPct(null);
    }
  };

  const sessions = Object.values(state?.sessions || {});

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Change or import footage"
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 900,
        background: 'rgba(6, 10, 12, 0.72)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 16,
      }}
    >
      <div className="panel" style={{ width: 'min(540px, 95vw)', padding: 18, display: 'flex', flexDirection: 'column', gap: 14 }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <h3 style={{ margin: 0, fontSize: 15, fontWeight: 600 }}>Change footage</h3>
          <button type="button" className="btn btn-xs" onClick={onClose} aria-label="Close modal">
            <X size={13} />
          </button>
        </div>

        {/* Upload or drop MP4 */}
        <label
          style={{
            border: '1px dashed var(--border-strong)',
            borderRadius: 8,
            padding: '16px 14px',
            textAlign: 'center',
            cursor: 'pointer',
            background: 'var(--bg-canvas)',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            gap: 6,
          }}
        >
          <Upload size={18} style={{ color: 'var(--accent)' }} />
          <span style={{ fontSize: 13, fontWeight: 500 }}>
            {uploadPct || 'Choose MP4 / image file or drop anywhere in workbench'}
          </span>
          <span style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>Originals stay read-only; supported H.264 / H.265 MP4</span>
          <input
            type="file"
            accept="video/*,image/*"
            multiple
            style={{ display: 'none' }}
            onChange={(e) => handleUpload(e.target.files)}
          />
        </label>

        {/* Local Path Read-Only Open */}
        <div style={{ display: 'flex', gap: 8 }}>
          <input
            type="text"
            className="input mono"
            style={{ flex: 1, fontSize: 12 }}
            placeholder="Open local file path read-only (e.g. Z:\path\clip.mp4)"
            value={filePath}
            onChange={(e) => setFilePath(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') handleImportPath();
            }}
          />
          <button type="button" className="btn btn-sm btn-primary" disabled={busy || !filePath.trim()} onClick={handleImportPath}>
            Open
          </button>
        </div>

        {/* Case Recordings Quick Switch */}
        {sessions.some((s) => s.evidence_items.length > 0) && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 190, overflowY: 'auto' }}>
            <div style={{ fontSize: 11.5, color: 'var(--text-muted)', fontWeight: 600 }}>Case recordings</div>
            {sessions.flatMap((s) =>
              s.evidence_items.map((ev) => {
                const isCur = activeEvidence?.evidence_id === ev.evidence_id;
                return (
                  <button
                    key={ev.evidence_id}
                    type="button"
                    className={`wb-tree-row ${isCur ? 'active' : ''}`}
                    onClick={async () => {
                      await selectEvidenceItem(s.session_id, ev.evidence_id);
                      onClose();
                    }}
                  >
                    <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', fontSize: 12.5 }}>
                      {ev.filename}
                    </span>
                    <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                      {ev.width || '?'}×{ev.height || '?'} · {ev.nb_frames || ev.frame_count || '?'}f
                    </span>
                  </button>
                );
              }),
            )}
          </div>
        )}
      </div>
    </div>
  );
};

export const CyberlensAnalysisView: React.FC<{
  onOpenContextMenu: (x: number, y: number, title: string, items: ContextMenuItem[]) => void;
}> = ({ onOpenContextMenu }) => {
  const { notify } = useWorkbenchFeedback();
  const {
    activeSession,
    activeEvidence,
    context,
    jobs,
    results,
    viewerTarget,
    analysisSubView,
    objectives,
    manualSteps,
    manualDirtySinceRun,
    selectedPreprocessResultId,
    selectedDetectionResultId,
    reusedResultIds,
    setAnalysisSubView,
    toggleObjective,
    setManualSteps,
    setSelectedDetectionResultId,
    setDerivedInputForActiveEvidence,
    setCurrentFrame,
    setViewerTarget,
    setHighlightedBox,
    submitOperation,
    submitGoalWorkflow,
    cancelBackendJob,
    retryBackendJob,
    selectResultForDisplay,
  } = useWorkbenchStore();

  const [changeOpen, setChangeOpen] = useState(false);
  const [advOpen, setAdvOpen] = useState(false);
  const [modelOpen, setModelOpen] = useState(false);
  const [openManualGroup, setOpenManualGroup] = useState<'Geometry' | 'Visibility' | 'Detail' | null>('Visibility');
  const [provOpen, setProvOpen] = useState(false);
  const [startFrame, setStartFrame] = useState<number>(0);
  const [endFrameText, setEndFrameText] = useState<string>('');
  const [sampleStride, setSampleStride] = useState<number>(2);
  const [allowLead, setAllowLead] = useState<boolean>(false);
  const [processingProfile, setProcessingProfile] = useState<'fast' | 'balanced' | 'thorough' | 'ai_assisted'>('balanced');
  const [wantVehicles, setWantVehicles] = useState<boolean>(true);
  const [wantPeople, setWantPeople] = useState<boolean>(true);
  const [decisionsOpen, setDecisionsOpen] = useState<boolean>(false);
  const [showUncertainPlates, setShowUncertainPlates] = useState<boolean>(false);
  const [showBgObjects, setShowBgObjects] = useState<boolean>(false);
  const [previewBusy, setPreviewBusy] = useState(false);
  const [previewData, setPreviewData] = useState<any>(null);
  const [manualViewMode, setManualViewMode] = useState<'original' | 'preview'>('preview');

  const eid = activeEvidence?.evidence_id || null;
  const activeDerivedId = eid ? context.selected_input_artifact_by_evidence[eid] || null : null;

  const manualPrepResults = useMemo(
    () => results.filter((r) => r.operation === 'manual_preprocess' && r.status === 'COMPLETED'),
    [results],
  );

  const activeManualResult: ResultRecord | null = useMemo(() => {
    if (!activeDerivedId) return null;
    if (selectedPreprocessResultId) {
      const m = manualPrepResults.find((r) => r.result_id === selectedPreprocessResultId);
      if (m) return m;
    }
    return manualPrepResults.find((r) => r.result_id === activeDerivedId) || null;
  }, [manualPrepResults, selectedPreprocessResultId, activeDerivedId]);

  const analysisResults = useMemo(
    () => results.filter((r) => RESULT_OPS.has(r.operation) && (r.status === 'COMPLETED' || r.status === 'PARTIAL_FAILURE')),
    [results],
  );

  const activeAnalysisResult: ResultRecord | null = useMemo(() => {
    if (selectedDetectionResultId) {
      const m = analysisResults.find((r) => r.result_id === selectedDetectionResultId);
      if (m) return m;
    }
    return analysisResults[0] || null;
  }, [analysisResults, selectedDetectionResultId]);

  const activeRootJob = useMemo(
    () =>
      jobs.find(
        (j) =>
          j.evidence_id === eid &&
          (RESULT_OPS.has(j.operation) || j.operation === 'manual_preprocess') &&
          ['QUEUED', 'PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status),
      ) || null,
    [jobs, eid],
  );

  const latestTerminalJob = useMemo(
    () => jobs.find((j) => j.evidence_id === eid && RESULT_OPS.has(j.operation)) || null,
    [jobs, eid],
  );

  const parsedEndFrame = endFrameText.trim() !== '' && Number.isFinite(Number(endFrameText)) ? Number(endFrameText) : null;

  const handleStartAutomaticAnalysis = async () => {
    const effObjs = Array.from(
      new Set([
        ...(wantVehicles || wantPeople ? ['objects_people'] : []),
        ...objectives.filter((o) => o !== 'objects_people'),
      ]),
    );
    if (effObjs.length === 0) {
      notify('Select at least one target checkbox first.', 'warning');
      return;
    }
    setDerivedInputForActiveEvidence(null);
    await submitGoalWorkflow('unified_analysis', {
      objectives: effObjs,
      mode: 'automatic',
      start_frame: startFrame,
      end_frame: parsedEndFrame,
      sample_stride: sampleStride,
      roi_xyxy: context.roi || null,
      settings: {
        processing_profile: processingProfile,
        allow_ai_lead: allowLead || processingProfile === 'ai_assisted',
        enable_auto_restoration: processingProfile !== 'fast',
        watermark_lead_outputs: true,
        want_vehicles: wantVehicles,
        want_people: wantPeople,
      },
      scope_mode: parsedEndFrame === null && startFrame === 0 ? 'full_video' : 'frame_range',
      input_artifact_id: null,
    });
  };

  const handleStartManualAnalysis = async () => {
    if (objectives.length === 0) {
      notify('Select at least one objective in Analysis settings first.', 'warning');
      return;
    }
    const enabledSteps = manualSteps.filter((s) => s.enabled);
    if (!activeManualResult && enabledSteps.length === 0) {
      notify('Enable at least one operation or run a manual recipe first.', 'warning');
      return;
    }
    if (activeManualResult && !manualDirtySinceRun) {
      await submitGoalWorkflow('unified_analysis', {
        objectives,
        mode: 'manual',
        start_frame: 0,
        end_frame: null,
        sample_stride: sampleStride,
        roi_xyxy: context.roi || null,
        settings: { allow_ai_lead: allowLead },
        scope_mode: 'full_video',
        input_artifact_id: activeManualResult.result_id,
      });
    } else {
      await submitGoalWorkflow('unified_analysis', {
        objectives,
        mode: 'manual',
        manual_steps: enabledSteps.map((s) => ({
          module: s.module,
          operation: s.operation,
          enabled: s.enabled,
          params: s.params,
        })),
        start_frame: startFrame,
        end_frame: parsedEndFrame,
        sample_stride: sampleStride,
        roi_xyxy: context.roi || null,
        settings: { allow_ai_lead: allowLead },
        scope_mode: parsedEndFrame === null && startFrame === 0 ? 'full_video' : 'frame_range',
        input_artifact_id: null,
      });
    }
  };

  const handlePreviewManual = async () => {
    if (!activeSession || !activeEvidence) return;
    setPreviewBusy(true);
    try {
      const res = await workbenchApi.preprocessPreview({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        frame_index: context.current_frame || 0,
        mode: 'manual',
        steps: manualSteps.map((s) => ({
          module: s.module,
          operation: s.operation,
          enabled: s.enabled,
          params: s.params,
        })),
        allow_lead: allowLead,
        watermark_lead: true,
      });
      setPreviewData(res);
      setManualViewMode('preview');
      notify(`Preview rendered for Frame #${res.frame_index}.`, 'success');
    } catch (e: any) {
      notify(e.message || 'Preview failed', 'error');
    } finally {
      setPreviewBusy(false);
    }
  };

  const handleRunManualRecipe = async () => {
    const enabled = manualSteps.filter((s) => s.enabled);
    if (enabled.length === 0) {
      notify('Enable at least one operation in the recipe.', 'warning');
      return;
    }
    await submitOperation(
      'manual_preprocess',
      {
        start_frame: startFrame,
        end_frame: parsedEndFrame,
        steps: enabled.map((s) => ({
          module: s.module,
          operation: s.operation,
          enabled: s.enabled,
          params: s.params,
        })),
        allow_lead: allowLead,
        watermark_lead: true,
      },
      { input_artifact_id: null, scope_mode: parsedEndFrame === null && startFrame === 0 ? 'full_video' : 'frame_range' },
    );
  };

  const seekAndFocus = (frameIdx: number, bbox?: number[] | null, label?: string, tone: 'accent' | 'green' | 'amber' = 'accent') => {
    setCurrentFrame(Math.max(0, Number(frameIdx) || 0));
    if (Array.isArray(bbox) && bbox.length === 4) {
      setHighlightedBox({
        bbox_xyxy: [Number(bbox[0]), Number(bbox[1]), Number(bbox[2]), Number(bbox[3])],
        frame_index: frameIdx,
        label,
        tone,
      });
    } else {
      setHighlightedBox(null);
    }
  };

  const durText = activeEvidence
    ? activeEvidence.fps && activeEvidence.fps > 0 && activeEvidence.nb_frames
      ? `${(activeEvidence.nb_frames / activeEvidence.fps).toFixed(1)}s`
      : activeEvidence.duration_seconds
        ? `${Number(activeEvidence.duration_seconds).toFixed(1)}s`
        : '—'
    : '—';

  // Extract normalized findings across either unified_goal OR single-goal results seamlessly
  const plateList: any[] = useMemo(() => {
    if (!activeAnalysisResult) return [];
    const p = activeAnalysisResult.payload || {};
    if (activeAnalysisResult.operation === 'unified_goal') {
      return p.m8_result?.observations || [];
    }
    if (activeAnalysisResult.operation === 'm8_m9_find_faces_and_plates') {
      return p.m8_result?.observations || [];
    }
    if (activeAnalysisResult.operation === 'm8_find_plates' || activeAnalysisResult.operation === 'm8_alpr') {
      return p.observations || p.detections || [];
    }
    return [];
  }, [activeAnalysisResult]);

  const objectResult: any = useMemo(() => {
    if (!activeAnalysisResult) return null;
    const p = activeAnalysisResult.payload || {};
    if (activeAnalysisResult.operation === 'unified_goal') return p.objects_people_result || null;
    if (activeAnalysisResult.operation === 'm7_analyze') return p;
    return null;
  }, [activeAnalysisResult]);

  const faceList: any[] = useMemo(() => {
    if (!activeAnalysisResult) return [];
    const p = activeAnalysisResult.payload || {};
    if (activeAnalysisResult.operation === 'unified_goal' || activeAnalysisResult.operation === 'm8_m9_find_faces_and_plates') {
      return p.m9_result?.observations || [];
    }
    if (activeAnalysisResult.operation === 'm9_find_faces') {
      return p.observations || [];
    }
    return [];
  }, [activeAnalysisResult]);

  return (
    <div style={{ flex: 1, minHeight: 0, display: 'flex', overflow: 'hidden', background: 'var(--bg-app)' }}>
      {/* ================= CENTER STAGE: FOOTAGE FIRST ================= */}
      <div style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', padding: '14px 18px 10px', gap: 10, overflow: 'hidden' }}>
        {/* Clean Contextual Canvas Title Row */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexShrink: 0 }}>
          <div>
            <h1 style={{ margin: 0, fontSize: 18, fontWeight: 600, letterSpacing: '-0.01em', color: 'var(--text-primary)' }}>
              {analysisSubView === 'review'
                ? 'Review findings'
                : analysisSubView === 'manual'
                  ? 'Manual preprocessing'
                  : 'Analyze footage'}
            </h1>
            <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 2 }}>
              {analysisSubView === 'review'
                ? 'Inspect evidence-supported candidates linked back to original frames.'
                : analysisSubView === 'manual'
                  ? 'Preview selected operations before creating a derived version.'
                  : 'Select what you want to inspect.'}
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            {analysisSubView === 'review' && activeAnalysisResult && (
              <div className="wb-seg-group" role="tablist" aria-label="Result viewer mode">
                <button
                  type="button"
                  className={`wb-seg-btn ${viewerTarget.mode === 'original' ? 'active' : ''}`}
                  onClick={() => setViewerTarget({ mode: 'original', result: activeAnalysisResult })}
                >
                  Original
                </button>
                <button
                  type="button"
                  className={`wb-seg-btn ${viewerTarget.mode === 'processed' ? 'active' : ''}`}
                  disabled={!activeAnalysisResult.primary_video_url && !activeAnalysisResult.primary_image_url}
                  onClick={() => {
                    selectResultForDisplay(activeAnalysisResult);
                    setViewerTarget({ mode: 'processed', result: activeAnalysisResult });
                  }}
                >
                  Result
                </button>
                <button
                  type="button"
                  className={`wb-seg-btn ${['slider', 'side_by_side', 'overlay', 'pixel_diff'].includes(viewerTarget.mode) ? 'active' : ''}`}
                  disabled={!activeAnalysisResult.primary_video_url && !activeAnalysisResult.primary_image_url}
                  onClick={() => {
                    selectResultForDisplay(activeAnalysisResult);
                    setViewerTarget({ mode: 'slider', result: activeAnalysisResult });
                  }}
                >
                  Compare
                </button>
              </div>
            )}

            {analysisResults.length > 0 && analysisSubView !== 'review' && (
              <button type="button" className="btn btn-sm" onClick={() => setAnalysisSubView('review')}>
                Review findings ({analysisResults.length})
              </button>
            )}

            {analysisSubView !== 'setup' && (
              <button type="button" className="btn btn-sm" onClick={() => setAnalysisSubView('setup')}>
                Analyze setup
              </button>
            )}

            <button type="button" className="btn btn-sm" onClick={() => setChangeOpen(true)}>
              <FolderUp size={13} /> Change footage
            </button>
          </div>
        </div>

        {/* Dominant Media Viewport */}
        <div
          className="panel"
          style={{
            flex: 1,
            minHeight: 0,
            display: 'flex',
            flexDirection: 'column',
            overflow: 'hidden',
            position: 'relative',
          }}
        >
          {!activeEvidence ? (
            <div style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 12, padding: 24 }}>
              <Upload size={26} style={{ color: 'var(--accent)' }} />
              <div style={{ fontSize: 15, fontWeight: 600 }}>No footage selected</div>
              <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', maxWidth: 380, textAlign: 'center' }}>
                Drop an H.264 / H.265 MP4 recording anywhere or open a local recording to begin. Originals stay read-only.
              </div>
              <button type="button" className="btn btn-primary" onClick={() => setChangeOpen(true)}>
                <Upload size={14} /> Add footage
              </button>
            </div>
          ) : analysisSubView === 'manual' && previewData ? (
            <div style={{ flex: 1, minHeight: 0, position: 'relative', background: 'var(--bg-canvas)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <img
                src={manualViewMode === 'preview' ? previewData.processed_url : previewData.raw_url}
                alt={manualViewMode === 'preview' ? 'Manual preview' : 'Original frame'}
                style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain' }}
              />
              <div style={{ position: 'absolute', bottom: 14, left: 14, display: 'flex', alignItems: 'center', gap: 8 }}>
                <div className="wb-seg-group">
                  <button type="button" className={`wb-seg-btn ${manualViewMode === 'original' ? 'active' : ''}`} onClick={() => setManualViewMode('original')}>
                    Original
                  </button>
                  <button type="button" className={`wb-seg-btn ${manualViewMode === 'preview' ? 'active' : ''}`} onClick={() => setManualViewMode('preview')}>
                    Preview
                  </button>
                </div>
                <span className="mono" style={{ fontSize: 11, background: 'rgba(15,20,22,0.88)', padding: '4px 8px', borderRadius: 5, border: '1px solid var(--border-subtle)' }}>
                  Frame #{previewData.frame_index}
                </span>
              </div>
            </div>
          ) : (
            <SharedViewerAndTimeline
              onOpenContextMenu={onOpenContextMenu}
              onImportTrigger={() => setChangeOpen(true)}
              minimalToolbar={analysisSubView === 'setup' || (analysisSubView === 'review' && !['slider', 'side_by_side', 'overlay', 'pixel_diff'].includes(viewerTarget.mode))}
            />
          )}
        </div>

        {/* Concise Recording Footer Strip */}
        {activeEvidence && (
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: 12, color: 'var(--text-secondary)', flexShrink: 0, padding: '0 2px' }}>
            <span className="mono">
              {activeEvidence.filename} &nbsp;|&nbsp; {activeEvidence.width || '?'}×{activeEvidence.height || '?'} &nbsp;|&nbsp; {activeEvidence.video_codec || activeEvidence.container || 'MP4'} &nbsp;|&nbsp; {durText}
            </span>
            <span style={{ color: 'var(--text-muted)' }}>
              {activeEvidence.proxy?.proxy_url ? 'Viewing proxy active' : 'Direct source'}
            </span>
          </div>
        )}
      </div>

      {/* ================= CONTEXTUAL RIGHT PANEL ================= */}
      <aside
        aria-label="Analysis controls and findings"
        style={{
          width: 356,
          minWidth: 340,
          background: 'var(--bg-nav)',
          borderLeft: '1px solid var(--border-subtle)',
          display: 'flex',
          flexDirection: 'column',
          overflow: 'hidden',
          flexShrink: 0,
        }}
      >
        {/* ---------- PANEL A: ANALYSIS SETTINGS (SLIDE 8) ---------- */}
        {analysisSubView === 'setup' && (
          <div style={{ flex: 1, overflowY: 'auto', padding: 16, display: 'flex', flexDirection: 'column', gap: 16 }}>
            <div style={{ fontSize: 15, fontWeight: 600 }}>Analysis settings</div>

            {/* Objectives */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
              <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-secondary)' }}>What to analyze</div>
              {[
                {
                  id: 'vehicles',
                  label: 'Vehicles',
                  checked: wantVehicles,
                  toggle: () => {
                    const next = !wantVehicles;
                    setWantVehicles(next);
                    if (next && !objectives.includes('objects_people')) toggleObjective('objects_people');
                  },
                  icon: <CarFront size={14} />,
                  hint: 'Detect & track cars, motorcycles, buses, and trucks',
                },
                {
                  id: 'people',
                  label: 'People',
                  checked: wantPeople,
                  toggle: () => {
                    const next = !wantPeople;
                    setWantPeople(next);
                    if (next && !objectives.includes('objects_people')) toggleObjective('objects_people');
                  },
                  icon: <Users size={14} />,
                  hint: 'Recording-local pedestrian observations (no biometrics)',
                },
                {
                  id: 'plates',
                  label: 'Number plates',
                  checked: objectives.includes('plates'),
                  toggle: () => toggleObjective('plates'),
                  icon: <CarFront size={14} />,
                  hint: 'Indian plate localization, OCR & honest uncertainty',
                },
                {
                  id: 'faces',
                  label: 'Face regions',
                  checked: objectives.includes('faces'),
                  toggle: () => toggleObjective('faces'),
                  icon: <ScanFace size={14} />,
                  hint: 'Non-biometric localization & conservative enhancement',
                },
              ].map((obj) => (
                <button
                  key={obj.id}
                  type="button"
                  aria-pressed={obj.checked}
                  onClick={obj.toggle}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 10,
                    padding: '8px 11px',
                    borderRadius: 7,
                    border: `1px solid ${obj.checked ? 'var(--accent-border)' : 'var(--border-subtle)'}`,
                    background: obj.checked ? 'var(--accent-subtle)' : 'var(--bg-surface)',
                    color: 'var(--text-primary)',
                    cursor: 'pointer',
                    textAlign: 'left',
                  }}
                >
                  <span
                    style={{
                      width: 18,
                      height: 18,
                      borderRadius: 4,
                      display: 'inline-flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      background: obj.checked ? 'var(--accent)' : 'var(--bg-canvas)',
                      color: obj.checked ? 'var(--accent-fg)' : 'var(--text-muted)',
                      border: `1px solid ${obj.checked ? 'var(--accent)' : 'var(--border-strong)'}`,
                      flexShrink: 0,
                    }}
                  >
                    {obj.checked ? <Check size={12} strokeWidth={2.8} /> : <Plus size={12} />}
                  </span>
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div style={{ fontSize: 13, fontWeight: 600, display: 'flex', alignItems: 'center', gap: 6 }}>
                      {obj.icon}
                      <span>{obj.label}</span>
                    </div>
                    <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 1 }}>{obj.hint}</div>
                  </div>
                </button>
              ))}
            </div>

            {/* Processing Profile */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <label htmlFor="wb-auto-profile" style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-secondary)' }}>
                Processing profile
              </label>
              <select
                id="wb-auto-profile"
                className="select"
                value={processingProfile}
                onChange={(e) => setProcessingProfile(e.target.value as any)}
                style={{ width: '100%', fontSize: 12.5 }}
              >
                <option value="fast">Fast — Original frames + rapid sparse scan</option>
                <option value="balanced">Balanced — Adaptive quality checks (Recommended)</option>
                <option value="thorough">Thorough — Multi-segment enhancement + deep scan</option>
                <option value="ai_assisted">AI-assisted — Include watermarked AI leads</option>
              </select>
              <div style={{ fontSize: 11, color: 'var(--text-muted)', lineHeight: 1.4 }}>
                Automatically evaluates brightness, blur, and compression; avoids redundant processing on clean footage.
              </div>
            </div>

            {/* Advanced Settings (Collapsed by Default) */}
            <div className="panel" style={{ overflow: 'hidden' }}>
              <button
                type="button"
                className="collapsible-header"
                aria-expanded={advOpen}
                onClick={() => setAdvOpen((v) => !v)}
                style={{ padding: '9px 12px', fontSize: 12.5 }}
              >
                <span>Advanced settings</span>
                {advOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
              </button>
              {advOpen && (
                <div style={{ padding: '8px 12px 12px', borderTop: '1px solid var(--border-subtle)', display: 'flex', flexDirection: 'column', gap: 9 }}>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 6 }}>
                    <label className="compact-field-label" style={{ fontSize: 11.5 }}>
                      <span>Start frame</span>
                      <input type="number" className="input mono" min={0} value={startFrame} onChange={(e) => setStartFrame(Math.max(0, Number(e.target.value) || 0))} />
                    </label>
                    <label className="compact-field-label" style={{ fontSize: 11.5 }}>
                      <span>End frame</span>
                      <input type="number" className="input mono" min={0} placeholder="End" value={endFrameText} onChange={(e) => setEndFrameText(e.target.value)} />
                    </label>
                    <label className="compact-field-label" style={{ fontSize: 11.5 }}>
                      <span>Stride</span>
                      <input type="number" className="input mono" min={1} max={30} value={sampleStride} onChange={(e) => setSampleStride(Math.max(1, Number(e.target.value) || 1))} />
                    </label>
                  </div>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, cursor: 'pointer' }}>
                    <input type="checkbox" checked={allowLead} onChange={(e) => setAllowLead(e.target.checked)} />
                    <span>Allow AI-assisted crop/face visualization (marked as lead)</span>
                  </label>
                </div>
              )}
            </div>

            {/* Active Background Job Multi-Step Progress Card */}
            {activeRootJob && (
              <div className="panel" style={{ padding: 10, display: 'flex', flexDirection: 'column', gap: 7 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12 }}>
                  <span style={{ fontWeight: 600 }}>Analysis in progress · estimated overall</span>
                  <span className="mono">~{Math.round(activeRootJob.progress_pct || 0)}%</span>
                </div>
                <div style={{ height: 5, background: 'var(--bg-canvas)', borderRadius: 3, overflow: 'hidden' }}>
                  <div style={{ width: `${Math.min(100, activeRootJob.progress_pct || 0)}%`, height: '100%', background: 'var(--accent)' }} />
                </div>
                <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>{activeRootJob.stage || activeRootJob.display_name}</div>
                {Array.isArray(activeRootJob.stage_steps) && activeRootJob.stage_steps.length > 0 && (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 3, paddingTop: 2 }}>
                    {activeRootJob.stage_steps.map((st) => (
                      <div key={st.id} style={{ fontSize: 11, color: st.status === 'done' ? 'var(--status-success)' : st.status === 'running' ? 'var(--text-primary)' : 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: 5 }}>
                        <span>{st.status === 'done' ? '✓' : st.status === 'running' ? '⟳' : st.status === 'skipped' ? '—' : '⏳'}</span>
                        <span>{st.label}</span>
                      </div>
                    ))}
                  </div>
                )}
                <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 4 }}>
                  <span>Frames: {activeRootJob.frames_processed || 0}{activeRootJob.frames_total ? ` / ${activeRootJob.frames_total}` : ''}</span>
                  <span>Elapsed: {Number(activeRootJob.elapsed_sec || 0).toFixed(1)}s</span>
                  {activeRootJob.eta_sec !== null && activeRootJob.frames_processed > 0 && (
                    <span>ETA: ~{Number(activeRootJob.eta_sec).toFixed(0)}s</span>
                  )}
                </div>
                <button type="button" className="btn btn-xs btn-danger" onClick={() => cancelBackendJob(activeRootJob.job_id)}>
                  Cancel
                </button>
              </div>
            )}

            {activeAnalysisResult && (
              <button type="button" className="btn btn-sm" onClick={() => setDecisionsOpen(true)}>
                View analysis decisions
              </button>
            )}

            {/* Primary CTA */}
            <button
              id="wb-btn-start-analysis"
              type="button"
              className="btn btn-primary"
              disabled={!activeEvidence || (!wantVehicles && !wantPeople && objectives.length === 0) || Boolean(activeRootJob)}
              onClick={handleStartAutomaticAnalysis}
              style={{ marginTop: 'auto', width: '100%' }}
            >
              {activeRootJob ? <Loader2 size={14} className="spin" /> : null}
              <span>{activeRootJob ? 'Analysis running...' : 'Start Analysis'}</span>
            </button>
          </div>
        )}

        {/* ---------- PANEL B: MANUAL RECIPE (SLIDE 10) ---------- */}
        {analysisSubView === 'manual' && (
          <div style={{ flex: 1, overflowY: 'auto', padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div>
              <div style={{ fontSize: 15, fontWeight: 600 }}>Manual recipe</div>
              <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)', marginTop: 2 }}>
                Scope: {parsedEndFrame !== null || startFrame > 0 ? `Frames ${startFrame}–${parsedEndFrame ?? 'end'}` : 'Full recording'}
              </div>
            </div>

            {manualDirtySinceRun && activeManualResult && (
              <div style={{ padding: '8px 10px', borderRadius: 6, background: 'var(--status-warning-bg)', border: '1px solid var(--status-warning-border)', fontSize: 11.5, color: 'var(--status-warning)' }}>
                Settings edited after {activeManualResult.version_label}. Run recipe to create a new version.
              </div>
            )}

            {(
              [
                { group: 'Geometry', ops: MANUAL_PREPROCESS_CATALOG.filter((c) => c.category === 'Stabilization') },
                { group: 'Visibility', ops: MANUAL_PREPROCESS_CATALOG.filter((c) => ['Denoising', 'Low-Light & Exposure', 'Contrast & Haze'].includes(c.category)) },
                { group: 'Detail', ops: MANUAL_PREPROCESS_CATALOG.filter((c) => c.category === 'Sharpen & Deblur') },
              ] as const
            ).map(({ group, ops }) => {
              const isOpen = openManualGroup === group;
              const enabledInGroup = manualSteps.filter((s) => s.enabled && ops.some((o) => o.operation === s.operation)).length;
              return (
                <div key={group} className="panel" style={{ overflow: 'hidden' }}>
                  <button
                    type="button"
                    className="collapsible-header"
                    aria-expanded={isOpen}
                    onClick={() => setOpenManualGroup(isOpen ? null : group)}
                    style={{ padding: '10px 12px', fontSize: 13, fontWeight: 600 }}
                  >
                    <span>
                      {group} {enabledInGroup > 0 ? <span style={{ color: 'var(--accent)', fontSize: 11.5 }}>({enabledInGroup} active)</span> : null}
                    </span>
                    {isOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                  </button>
                  {isOpen && (
                    <div style={{ padding: '8px 10px', borderTop: '1px solid var(--border-subtle)', display: 'flex', flexDirection: 'column', gap: 10 }}>
                      {ops.map((spec) => {
                        const draft = manualSteps.find((s) => s.operation === spec.operation);
                        if (!draft) return null;
                        return (
                          <div key={spec.operation} style={{ borderBottom: '1px solid var(--border-subtle)', paddingBottom: 8 }}>
                            <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer', fontSize: 12.5, fontWeight: 600 }}>
                              <input
                                type="checkbox"
                                checked={draft.enabled}
                                onChange={() =>
                                  setManualSteps(
                                    manualSteps.map((s) => (s.operation === spec.operation ? { ...s, enabled: !s.enabled } : s)),
                                    true,
                                  )
                                }
                              />
                              <span>{spec.label}</span>
                            </label>
                            <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 2 }}>{spec.description}</div>
                            {draft.enabled && spec.fields.length > 0 && (
                              <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 6, paddingLeft: 20 }}>
                                {spec.fields.map((f) => (
                                  <label key={f.key} className="compact-field-label" style={{ fontSize: 11 }}>
                                    <span>{f.label}</span>
                                    {f.type === 'boolean' ? (
                                      <input
                                        type="checkbox"
                                        checked={Boolean(draft.params[f.key])}
                                        onChange={(e) =>
                                          setManualSteps(
                                            manualSteps.map((s) =>
                                              s.operation === spec.operation ? { ...s, params: { ...s.params, [f.key]: e.target.checked } } : s,
                                            ),
                                            true,
                                          )
                                        }
                                      />
                                    ) : f.type === 'select' ? (
                                      <select
                                        className="select"
                                        value={String(draft.params[f.key] ?? f.options?.[0]?.value ?? '')}
                                        onChange={(e) =>
                                          setManualSteps(
                                            manualSteps.map((s) =>
                                              s.operation === spec.operation ? { ...s, params: { ...s.params, [f.key]: e.target.value } } : s,
                                            ),
                                            true,
                                          )
                                        }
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
                                        value={Number(draft.params[f.key] ?? 0)}
                                        onChange={(e) =>
                                          setManualSteps(
                                            manualSteps.map((s) =>
                                              s.operation === spec.operation ? { ...s, params: { ...s.params, [f.key]: Number(e.target.value) } } : s,
                                            ),
                                            true,
                                          )
                                        }
                                      />
                                    )}
                                  </label>
                                ))}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })}

            {/* Collapsed Model & Runtime */}
            <div className="panel" style={{ overflow: 'hidden' }}>
              <button
                type="button"
                className="collapsible-header"
                aria-expanded={modelOpen}
                onClick={() => setModelOpen((v) => !v)}
                style={{ padding: '9px 12px', fontSize: 12.5 }}
              >
                <span>Model &amp; runtime</span>
                {modelOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
              </button>
              {modelOpen && (
                <div style={{ padding: '8px 12px 12px', borderTop: '1px solid var(--border-subtle)', fontSize: 11.5, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 6 }}>
                  <div>Detector runtime: ONNX Runtime CPU (validated default)</div>
                  <div>Frame Stride: {sampleStride}</div>
                </div>
              )}
            </div>

            {activeRootJob && (
              <div className="panel" style={{ padding: 10, fontSize: 12 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span>{activeRootJob.stage || 'Running recipe...'}</span>
                  <span className="mono" title="Estimated overall progress">~{Math.round(activeRootJob.progress_pct || 0)}%</span>
                </div>
              </div>
            )}

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, marginTop: 'auto' }}>
              <button type="button" className="btn btn-sm" disabled={!activeEvidence || previewBusy} onClick={handlePreviewManual}>
                {previewBusy ? <Loader2 size={13} className="spin" /> : <Eye size={13} />} Preview
              </button>
              <button type="button" className="btn btn-sm btn-primary" disabled={!activeEvidence || Boolean(activeRootJob)} onClick={handleRunManualRecipe}>
                Run recipe
              </button>
            </div>

            <button
              type="button"
              className="btn btn-sm"
              disabled={!activeEvidence || objectives.length === 0 || Boolean(activeRootJob)}
              onClick={handleStartManualAnalysis}
            >
              Run selected objectives with manual recipe
            </button>

            <div style={{ fontSize: 11, color: 'var(--text-muted)', textAlign: 'center' }}>
              Changes create a new result version.
            </div>
          </div>
        )}

        {/* ---------- PANEL C: REVIEW FINDINGS (SLIDE 9) ---------- */}
        {analysisSubView === 'review' && (
          <div style={{ flex: 1, overflowY: 'auto', padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
              <span style={{ fontSize: 15, fontWeight: 600 }}>Findings</span>
              {activeAnalysisResult && reusedResultIds[activeAnalysisResult.result_id] && (
                <StatusBadge label="Saved result reused" tone="green" />
              )}
            </div>

            {analysisResults.length > 1 && (
              <select
                aria-label="Select saved result version"
                className="select"
                style={{ fontSize: 12, minHeight: 32 }}
                value={activeAnalysisResult?.result_id || ''}
                onChange={(e) => {
                  const chosen = analysisResults.find((r) => r.result_id === e.target.value);
                  if (chosen) {
                    setSelectedDetectionResultId(chosen.result_id);
                    setHighlightedBox(null);
                    selectResultForDisplay(chosen);
                  }
                }}
              >
                {analysisResults.map((r) => (
                  <option key={r.result_id} value={r.result_id}>
                    {r.version_label} · {r.display_name} ({r.scope_summary})
                  </option>
                ))}
              </select>
            )}

            {latestTerminalJob && ['FAILED', 'CANCELLED', 'PARTIAL_FAILURE'].includes(latestTerminalJob.status) && !activeRootJob && (
              <div
                style={{
                  padding: 10,
                  borderRadius: 7,
                  background: latestTerminalJob.status === 'FAILED' ? 'var(--status-error-bg)' : 'var(--status-warning-bg)',
                  border: `1px solid ${latestTerminalJob.status === 'FAILED' ? 'var(--status-error-border)' : 'var(--status-warning-border)'}`,
                  fontSize: 12,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 6,
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 600 }}>
                  {latestTerminalJob.status === 'FAILED' ? <XCircle size={14} /> : <AlertTriangle size={14} />}
                  <span>{latestTerminalJob.status}</span>
                </div>
                {latestTerminalJob.error_message && <div>{latestTerminalJob.error_message}</div>}
                <button type="button" className="btn btn-xs" onClick={() => retryBackendJob(latestTerminalJob.job_id)}>
                  <RotateCcw size={11} /> Retry
                </button>
              </div>
            )}

            {!activeAnalysisResult ? (
              <div className="panel" style={{ padding: 12, fontSize: 12.5, color: 'var(--text-secondary)' }}>
                No completed analysis result for this recording yet.
              </div>
            ) : (
              <>
                <button type="button" className="btn btn-xs" onClick={() => setDecisionsOpen(true)}>
                  View analysis decisions
                </button>

                {/* Categorized Plate Findings (Phase 8C: India supported vs partial/ambiguous/unreadable) */}
                {(() => {
                  const supportedPlates = plateList.filter((o: any) => classifyPlateObservation(o) === 'supported');
                  const uncertainPlates = plateList.filter((o: any) => classifyPlateObservation(o) !== 'supported');
                  const visiblePlates = showUncertainPlates ? [...supportedPlates, ...uncertainPlates] : supportedPlates;
                  return (
                    <>
                      {visiblePlates.map((obs: any, idx: number) => {
                        const b = plateBadge(obs);
                        const cat = classifyPlateObservation(obs);
                        const cropObj = obs.saved_crops ? (obs.saved_crops.raw || (Object.values(obs.saved_crops)[0] as any)) : null;
                        const txt = obs.top_candidate_text || obs.raw_ocr_text || obs.partial_pattern || null;
                        const fIdx = Number(obs.best_source_frame_index ?? obs.frame_index ?? 0);
                        const detConf = typeof obs.detector_confidence === 'number' ? obs.detector_confidence : obs.best_detector_score;
                        const hasOcr = Array.isArray(obs.ocr_attempts) && obs.ocr_attempts.length > 0 && obs.calibrated_confidence > 0;
                        return (
                          <button
                            key={obs.local_plate_track_id || idx}
                            type="button"
                            className="panel"
                            onClick={() => seekAndFocus(fIdx, obs.best_bbox_xyxy || obs.bbox_xyxy, txt || 'Plate region', cat === 'supported' ? 'green' : 'amber')}
                            style={{ padding: 11, textAlign: 'left', cursor: 'pointer', display: 'flex', flexDirection: 'column', gap: 6 }}
                          >
                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                              <span style={{ fontSize: 12, color: 'var(--text-secondary)', fontWeight: 600 }}>
                                {cat === 'supported' ? 'Supported plate candidate' : cat.toUpperCase()}
                              </span>
                              <StatusBadge label={b.label} tone={b.tone} />
                            </div>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                              {cropObj?.url && (
                                <img src={cropObj.url} alt="Plate source crop" style={{ width: 72, height: 32, objectFit: 'contain', background: '#000', borderRadius: 4 }} />
                              )}
                              <div>
                                <div className="mono" style={{ fontSize: 13.5, fontWeight: 700, color: 'var(--text-primary)' }}>
                                  {txt || 'Source crop available'}
                                </div>
                                <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                                  Frame #{fIdx} · {formatPtsSeconds(obs.best_source_pts_us, fIdx, activeEvidence?.fps)}
                                  {typeof detConf === 'number' ? ` · Loc ${(detConf * 100).toFixed(0)}%` : ''}
                                  {hasOcr ? ` · OCR ${(obs.calibrated_confidence * 100).toFixed(0)}%` : ''}
                                </div>
                              </div>
                            </div>
                          </button>
                        );
                      })}
                      {uncertainPlates.length > 0 && (
                        <button
                          type="button"
                          className="btn btn-xs"
                          onClick={() => setShowUncertainPlates((v) => !v)}
                        >
                          {showUncertainPlates ? 'Hide partial and uncertain observations' : `Show partial and uncertain observations (${uncertainPlates.length})`}
                        </button>
                      )}
                    </>
                  );
                })()}

                {/* Filtered Object / Person Observations (Phase 8C: hide non-relevant COCO classes by default) */}
                {objectResult && (() => {
                  const rawDets: any[] = objectResult.detections || [];
                  const relDets = rawDets.filter((d) => {
                    const cls = String(d.class_name || '').toLowerCase();
                    return RELEVANT_PERSON_CLASSES.has(cls) || RELEVANT_VEHICLE_CLASSES.has(cls);
                  });
                  const bgDets = rawDets.filter((d) => {
                    const cls = String(d.class_name || '').toLowerCase();
                    return !RELEVANT_PERSON_CLASSES.has(cls) && !RELEVANT_VEHICLE_CLASSES.has(cls);
                  });
                  const shown = showBgObjects ? rawDets : relDets;
                  return (
                    <div className="panel" style={{ padding: 11, display: 'flex', flexDirection: 'column', gap: 8 }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <span style={{ fontSize: 12, color: 'var(--text-secondary)', fontWeight: 600 }}>People &amp; Vehicles</span>
                        <StatusBadge label={relDets.length > 0 ? 'DETECTED' : 'NONE FOUND'} tone={relDets.length > 0 ? 'green' : 'slate'} />
                      </div>
                      <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                        {relDets.length} frame detections across {objectResult.track_count ?? 0} local tracks (track count, not unique-person identity)
                      </div>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 4, maxHeight: 160, overflowY: 'auto' }}>
                        {shown.slice(0, 14).map((d: any, i: number) => (
                          <button
                            key={`${d.frame_index}-${i}`}
                            type="button"
                            className="wb-tree-row"
                            onClick={() =>
                              seekAndFocus(Number(d.frame_index || 0), d.bbox_xyxy, `${d.class_name || 'object'} ${d.track_id ? `#${d.track_id}` : ''}`, 'accent')
                            }
                          >
                            <span style={{ fontSize: 12 }}>{d.class_name || 'object'} {d.track_id ? `track #${d.track_id}` : ''}</span>
                            <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                              f{d.frame_index} · {typeof d.confidence === 'number' ? `${(d.confidence * 100).toFixed(0)}%` : '—'}
                            </span>
                          </button>
                        ))}
                      </div>
                      {bgDets.length > 0 && (
                        <button type="button" className="btn btn-xs" onClick={() => setShowBgObjects((v) => !v)}>
                          {showBgObjects ? 'Hide background classes' : `Show filtered non-target classes (${bgDets.length})`}
                        </button>
                      )}
                    </div>
                  );
                })()}

                {/* Face Observations */}
                {faceList.map((fobs: any, idx: number) => {
                  const isLead = fobs.effective_tier === 'lead' || fobs.watermark_applied;
                  const fIdx = Number(fobs.best_source_frame_index ?? 0);
                  const lbl =
                    fobs.typed_outcome === 'DETECTED_USABLE_FACE'
                      ? 'DETECTED'
                      : fobs.typed_outcome === 'INSUFFICIENT_SOURCE_DETAIL'
                        ? 'INSUFFICIENT DETAIL'
                        : 'UNCERTAIN';
                  return (
                    <button
                      key={fobs.local_face_track_id || idx}
                      type="button"
                      className="panel"
                      onClick={() => seekAndFocus(fIdx, fobs.best_bbox_xyxy, 'Face region', fobs.typed_outcome === 'DETECTED_USABLE_FACE' ? 'green' : 'amber')}
                      style={{ padding: 11, textAlign: 'left', cursor: 'pointer', display: 'flex', flexDirection: 'column', gap: 5 }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <span style={{ fontSize: 12, color: 'var(--text-secondary)', fontWeight: 600 }}>Face region</span>
                        <StatusBadge label={lbl} tone={fobs.typed_outcome === 'DETECTED_USABLE_FACE' ? 'green' : 'amber'} />
                      </div>
                      <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                        Review source evidence · Frame #{fIdx} · {formatPtsSeconds(fobs.best_source_pts_us, fIdx, activeEvidence?.fps)}
                      </div>
                      {isLead && (
                        <div style={{ fontSize: 11, color: 'var(--status-warning)', fontWeight: 600 }}>
                          AI-RECONSTRUCTED — NOT FOR IDENTIFICATION
                        </div>
                      )}
                    </button>
                  );
                })}

                {plateList.length === 0 && !objectResult && faceList.length === 0 && (
                  <div className="panel" style={{ padding: 12, fontSize: 12.5, color: 'var(--text-muted)' }}>
                    Job completed cleanly with zero detections in the analyzed scope.
                  </div>
                )}

                {/* Expandable Evidence & Provenance */}
                <div className="panel" style={{ overflow: 'hidden', marginTop: 'auto' }}>
                  <button
                    type="button"
                    className="collapsible-header"
                    aria-expanded={provOpen}
                    onClick={() => setProvOpen((v) => !v)}
                    style={{ padding: '9px 12px', fontSize: 12.5 }}
                  >
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                      <FileCheck2 size={13} /> Evidence &amp; provenance
                    </span>
                    {provOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                  </button>
                  {provOpen && (
                    <div style={{ padding: '8px 12px 12px', borderTop: '1px solid var(--border-subtle)', fontSize: 11.5, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 5 }}>
                      <div><strong>Result ID:</strong> <span className="mono">{activeAnalysisResult.result_id}</span></div>
                      <div><strong>Version:</strong> {activeAnalysisResult.version_label} · {activeAnalysisResult.scope_summary}</div>
                      <div><strong>Model / Runtime:</strong> {activeAnalysisResult.model_id || '—'} ({activeAnalysisResult.runtime || 'cpu'})</div>
                      <div><strong>Input SHA-256:</strong> <span className="mono">{String(activeAnalysisResult.input_sha256 || '').slice(0, 16)}...</span></div>
                      {Array.isArray(activeAnalysisResult.payload?.decision_trace) && (
                        <div style={{ marginTop: 4, paddingTop: 4, borderTop: '1px solid var(--border-subtle)' }}>
                          <strong>Decision trace:</strong>
                          {activeAnalysisResult.payload.decision_trace.map((d: any, i: number) => (
                            <div key={i} style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 2 }}>
                              • {d.decision}: {d.reason}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        )}
      </aside>

      <ChangeFootageModal open={changeOpen} onClose={() => setChangeOpen(false)} />
      <AnalysisDecisionsModal open={decisionsOpen} onClose={() => setDecisionsOpen(false)} result={activeAnalysisResult} />
    </div>
  );
};
