import React, { useMemo, useState } from 'react';
import {
  Activity,
  Camera,
  Check,
  ChevronDown,
  ChevronRight,
  Columns,
  Cpu,
  FileSearch,
  FolderOpen,
  Layers,
  ScanLine,
  ShieldCheck,
  Sliders,
  Sparkles,
  Upload,
} from 'lucide-react';
import { useWorkbenchStore } from '../state/WorkbenchStoreContext';
import {
  AnalyzeToolId,
  IntegrityToolId,
  RestoreToolId,
  WorkflowStepId,
} from '../types';
import { StatusBadge } from './ForensicBadges';

const WORKFLOW_STEPS: Array<{ id: WorkflowStepId; num: number; label: string }> = [
  { id: 'input', num: 1, label: 'Input' },
  { id: 'preprocessing', num: 2, label: 'Preprocessing' },
  { id: 'detection', num: 3, label: 'Detection' },
  { id: 'review', num: 4, label: 'Review' },
];

export const WorkflowHeader: React.FC<{
  onOpenImport: () => void;
  onExportSnapshot: () => void;
}> = ({ onOpenImport, onExportSnapshot }) => {
  const {
    activeSession,
    activeEvidence,
    results,
    jobs,
    workflowStep,
    guidedModeActive,
    preprocessMode,
    manualDirtySinceRun,
    selectedPreprocessResultId,
    selectedDetectionResultId,
    setWorkflowStep,
    setGuidedModeActive,
    setWorkspace,
  } = useWorkbenchStore();

  const hasValidPreprocess = useMemo(() => {
    const prep = results.find(
      (r) =>
        (selectedPreprocessResultId ? r.result_id === selectedPreprocessResultId : r.operation === 'auto_preprocess' || r.operation === 'manual_preprocess') &&
        r.status === 'COMPLETED' &&
        r.payload?.eligible_for_detection !== false,
    );
    if (!prep) return false;
    if (prep.operation === 'manual_preprocess' && manualDirtySinceRun) return false;
    return true;
  }, [results, selectedPreprocessResultId, manualDirtySinceRun]);

  const hasDetectionResult = useMemo(
    () =>
      results.some(
        (r) =>
          (selectedDetectionResultId
            ? r.result_id === selectedDetectionResultId
            : ['m8_find_plates', 'm7_analyze', 'm8_alpr', 'm9_find_faces', 'm8_m9_find_faces_and_plates'].includes(r.operation)) &&
          r.status === 'COMPLETED',
      ),
    [results, selectedDetectionResultId],
  );

  const activeEvidenceJobs = useMemo(
    () =>
      jobs.filter(
        (j) =>
          (!activeEvidence || j.evidence_id === activeEvidence.evidence_id) &&
          ['QUEUED', 'PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status),
      ),
    [jobs, activeEvidence],
  );

  const stepDone: Record<WorkflowStepId, boolean> = {
    input: Boolean(activeEvidence),
    preprocessing: hasValidPreprocess,
    detection: hasDetectionResult,
    review: hasDetectionResult,
  };

  const primaryAction = useMemo(() => {
    if (!activeEvidence || workflowStep === 'input') {
      return {
        label: activeEvidence ? 'Continue to Preprocessing' : 'Import footage',
        disabled: false,
        onClick: () => {
          if (!activeEvidence) {
            onOpenImport();
          } else {
            setGuidedModeActive(true);
            setWorkspace('evidence');
            setWorkflowStep('preprocessing');
          }
        },
      };
    }
    if (workflowStep === 'preprocessing') {
      return {
        label: hasValidPreprocess ? 'Continue to Detection' : 'Run preprocessing',
        disabled: false,
        onClick: () => {
          if (hasValidPreprocess) {
            setWorkflowStep('detection');
          } else {
            document.getElementById('wb-btn-run-preprocessing')?.click();
          }
        },
      };
    }
    if (workflowStep === 'detection') {
      return {
        label: hasDetectionResult ? 'Review findings' : 'Start detection',
        disabled: false,
        onClick: () => {
          if (hasDetectionResult) {
            setWorkflowStep('review');
          } else {
            document.getElementById('wb-btn-primary-detection')?.click();
          }
        },
      };
    }
    return {
      label: 'Review findings',
      disabled: !activeEvidence,
      onClick: () => {
        setGuidedModeActive(true);
        setWorkspace('evidence');
        setWorkflowStep('review');
      },
    };
  }, [activeEvidence, workflowStep, hasValidPreprocess, hasDetectionResult, onOpenImport, setGuidedModeActive, setWorkspace, setWorkflowStep]);

  return (
    <header
      style={{
        height: 46,
        minHeight: 46,
        background: 'var(--bg-nav)',
        borderBottom: '1px solid var(--border-subtle)',
        padding: '0 14px',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: 12,
        flexShrink: 0,
      }}
    >
      {/* Left: Brand & Active Recording Identity */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, minWidth: 0 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 7, fontWeight: 700, fontSize: 13.5, color: 'var(--text-primary)', flexShrink: 0 }}>
          <Layers size={15} style={{ color: 'var(--accent)' }} aria-hidden="true" />
          <span>PS-09 Workbench</span>
        </div>

        <nav aria-label="Primary workflow steps" style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
          {WORKFLOW_STEPS.map((st, idx) => {
            const isActive = guidedModeActive && workflowStep === st.id;
            const isDone = stepDone[st.id];
            const disabled = st.id !== 'input' && !activeEvidence;
            return (
              <React.Fragment key={st.id}>
                <button
                  type="button"
                  disabled={disabled}
                  aria-current={isActive ? 'step' : undefined}
                  className={`wb-step-pill ${isActive ? 'active' : ''} ${isDone ? 'done' : ''}`}
                  onClick={() => {
                    setGuidedModeActive(true);
                    setWorkspace('evidence');
                    setWorkflowStep(st.id);
                  }}
                >
                  <span
                    style={{
                      width: 17,
                      height: 17,
                      borderRadius: '50%',
                      fontSize: 11,
                      fontWeight: 700,
                      display: 'inline-flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      background: isActive ? 'var(--accent)' : isDone ? 'var(--status-success-bg)' : 'var(--bg-hover)',
                      color: isActive ? '#0f141a' : isDone ? 'var(--status-success)' : 'var(--text-secondary)',
                    }}
                  >
                    {isDone && !isActive ? <Check size={11} strokeWidth={2.8} /> : st.num}
                  </span>
                  <span>{st.label}</span>
                </button>
                {idx < WORKFLOW_STEPS.length - 1 && (
                  <ChevronRight size={13} style={{ color: 'var(--text-muted)', flexShrink: 0 }} aria-hidden="true" />
                )}
              </React.Fragment>
            );
          })}
        </nav>
      </div>

      {/* Right: Recording status pill + Active Job badge + Contextual Primary Action */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexShrink: 0 }}>
        {activeEvidence ? (
          <span
            className="mono"
            title={`${activeSession?.session_name || 'Case'} / ${activeEvidence.filename}`}
            style={{
              fontSize: 11.5,
              color: 'var(--text-secondary)',
              maxWidth: 240,
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap',
            }}
          >
            {activeEvidence.filename} · {activeEvidence.nb_frames || '?'}f
          </span>
        ) : (
          <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>No recording selected</span>
        )}

        {activeEvidenceJobs.length > 0 && (
          <StatusBadge
            label={`Running (~${Math.round(activeEvidenceJobs[0].progress_pct || 0)}% estimated)`}
            tone="amber"
          />
        )}

        {!guidedModeActive && (
          <button
            type="button"
            className="btn btn-xs"
            onClick={() => {
              setGuidedModeActive(true);
              setWorkspace('evidence');
            }}
          >
            Back to Guided Flow
          </button>
        )}

        {activeEvidence && (
          <button type="button" className="btn btn-xs" onClick={onExportSnapshot} title="Export Labeled Frame Snapshot">
            <Camera size={12} /> Snapshot
          </button>
        )}

        <button
          type="button"
          className="btn btn-xs btn-primary"
          disabled={primaryAction.disabled}
          onClick={primaryAction.onClick}
        >
          {primaryAction.label}
        </button>
      </div>
    </header>
  );
};

export const GuidedLeftSidebar: React.FC<{
  width: number;
  onOpenImport: () => void;
}> = ({ width, onOpenImport }) => {
  const {
    state,
    activeSession,
    activeEvidence,
    jobs,
    context,
    guidedModeActive,
    workflowStep,
    setGuidedModeActive,
    setWorkflowStep,
    setWorkspace,
    setRestoreTab,
    setAnalyzeTab,
    setIntegrityTab,
    updateContextPatch,
    selectEvidenceItem,
  } = useWorkbenchStore();

  const [advancedOpen, setAdvancedOpen] = useState(false);

  const runningCount = useMemo(
    () => jobs.filter((j) => ['QUEUED', 'PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status)).length,
    [jobs],
  );

  const openSpecialistRestore = (tab: RestoreToolId) => {
    setGuidedModeActive(false);
    setWorkspace('restore');
    setRestoreTab(tab);
  };

  const openSpecialistAnalyze = (tab: AnalyzeToolId) => {
    setGuidedModeActive(false);
    setWorkspace('analyze');
    setAnalyzeTab(tab);
  };

  const openIntegrity = (tab: IntegrityToolId) => {
    setGuidedModeActive(false);
    setWorkspace('integrity');
    setIntegrityTab(tab);
  };

  const isNavActive = (id: 'cases' | 'analysis' | 'jobs' | 'compare' | 'integrity') => {
    if (id === 'jobs') return context.bottom_panel_open;
    if (id === 'compare') return context.active_workspace === 'compare';
    if (id === 'integrity') return !guidedModeActive && context.active_workspace === 'integrity';
    if (id === 'cases') return guidedModeActive && context.active_workspace === 'evidence' && workflowStep === 'input';
    return guidedModeActive && context.active_workspace === 'evidence' && workflowStep !== 'input';
  };

  const evidenceList = activeSession?.evidence_items || [];
  const sessions = Object.values(state?.sessions || {});

  return (
    <aside
      aria-label="Workbench navigation and cases"
      style={{
        width,
        minWidth: width,
        background: 'var(--bg-nav)',
        borderRight: '1px solid var(--border-subtle)',
        display: 'flex',
        flexDirection: 'column',
        overflow: 'hidden',
      }}
    >
      {/* Primary Sidebar Navigation */}
      <div style={{ padding: '10px 8px', borderBottom: '1px solid var(--border-subtle)', display: 'flex', flexDirection: 'column', gap: 3 }}>
        <button
          type="button"
          className={`wb-tree-row ${isNavActive('cases') ? 'active' : ''}`}
          onClick={() => {
            setGuidedModeActive(true);
            setWorkspace('evidence');
            setWorkflowStep('input');
          }}
        >
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <FolderOpen size={14} /> Cases &amp; Evidence
          </span>
          <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>{evidenceList.length}</span>
        </button>

        <button
          type="button"
          className={`wb-tree-row ${isNavActive('analysis') ? 'active' : ''}`}
          onClick={() => {
            setGuidedModeActive(true);
            setWorkspace('evidence');
            if (workflowStep === 'input' && activeEvidence) setWorkflowStep('preprocessing');
          }}
        >
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <ScanLine size={14} /> Analysis
          </span>
          <span style={{ fontSize: 11, color: 'var(--accent)' }}>4-Step</span>
        </button>

        <button
          type="button"
          className={`wb-tree-row ${isNavActive('jobs') ? 'active' : ''}`}
          onClick={() => updateContextPatch({ bottom_panel_open: !context.bottom_panel_open })}
        >
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <Activity size={14} /> Processing Jobs
          </span>
          <span className="mono" style={{ fontSize: 11, color: runningCount > 0 ? 'var(--status-warning)' : 'var(--text-muted)' }}>
            {runningCount > 0 ? `${runningCount} active` : jobs.length}
          </span>
        </button>

        <button
          type="button"
          className={`wb-tree-row ${isNavActive('compare') ? 'active' : ''}`}
          onClick={() => {
            setGuidedModeActive(false);
            setWorkspace('compare');
          }}
        >
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <Columns size={14} /> Compare
          </span>
        </button>

        <button
          type="button"
          className={`wb-tree-row ${isNavActive('integrity') ? 'active' : ''}`}
          onClick={() => openIntegrity('m2')}
        >
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <ShieldCheck size={14} /> Integrity
          </span>
        </button>
      </div>

      {/* Case Switcher & Evidence List */}
      <div style={{ flex: 1, minHeight: 0, overflowY: 'auto', padding: '10px 8px', display: 'flex', flexDirection: 'column', gap: 8 }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '0 4px' }}>
          <span style={{ fontSize: 11, fontWeight: 600, letterSpacing: '0.06em', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
            Case Recordings
          </span>
          <button type="button" className="btn btn-xs" onClick={onOpenImport}>
            <Upload size={11} /> Import
          </button>
        </div>

        {sessions.length > 1 && (
          <select
            aria-label="Select investigation case"
            className="select"
            style={{ width: '100%', fontSize: 12, minHeight: 30, padding: '3px 8px' }}
            value={activeSession?.session_id || ''}
            onChange={(e) => {
              const sid = e.target.value;
              const s = state?.sessions?.[sid];
              if (s?.evidence_items?.length) {
                selectEvidenceItem(sid, s.active_evidence_id || s.evidence_items[0].evidence_id);
              }
            }}
          >
            {sessions.map((s) => (
              <option key={s.session_id} value={s.session_id}>
                {s.session_name} ({s.evidence_items.length})
              </option>
            ))}
          </select>
        )}

        <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
          {evidenceList.length === 0 ? (
            <div style={{ fontSize: 12, color: 'var(--text-muted)', padding: '8px 6px' }}>
              Drop video anywhere or click Import to begin.
            </div>
          ) : (
            evidenceList.map((ev) => {
              const selected = activeEvidence?.evidence_id === ev.evidence_id;
              return (
                <button
                  key={ev.evidence_id}
                  type="button"
                  className={`wb-tree-row ${selected ? 'active' : ''}`}
                  onClick={() => activeSession && selectEvidenceItem(activeSession.session_id, ev.evidence_id)}
                  style={{ flexDirection: 'column', alignItems: 'flex-start', gap: 2, padding: '6px 8px' }}
                >
                  <span style={{ width: '100%', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', fontSize: 12.5, fontWeight: selected ? 600 : 400 }}>
                    {ev.filename}
                  </span>
                  <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                    {ev.width || '?'}×{ev.height || '?'} · {ev.video_codec || ev.container || 'MP4'} · {ev.nb_frames || ev.frame_count || '?'}f
                  </span>
                </button>
              );
            })
          )}
        </div>

        {/* Collapsible Specialist & Advanced Tools */}
        <div style={{ marginTop: 'auto', borderTop: '1px solid var(--border-subtle)', paddingTop: 8 }}>
          <button
            type="button"
            aria-expanded={advancedOpen}
            className="wb-tree-row"
            onClick={() => setAdvancedOpen((v) => !v)}
            style={{ width: '100%', fontWeight: 600, fontSize: 12 }}
          >
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7 }}>
              <Sliders size={13} /> Specialist &amp; Advanced
            </span>
            {advancedOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          </button>

          {advancedOpen && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 2, paddingLeft: 6, marginTop: 4 }}>
              <button type="button" className="wb-tree-row" onClick={() => openSpecialistRestore('visibility')}>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}><Sparkles size={12} /> Photometric Visibility</span>
              </button>
              <button type="button" className="wb-tree-row" onClick={() => openSpecialistRestore('stabilize')}>
                <span>Stabilization &amp; Motion</span>
              </button>
              <button type="button" className="wb-tree-row" onClick={() => openSpecialistRestore('details')}>
                <span>Detail Restoration</span>
              </button>
              <button type="button" className="wb-tree-row" onClick={() => openSpecialistRestore('recipes')}>
                <span>Recipe Graph</span>
              </button>
              <button type="button" className="wb-tree-row" onClick={() => openSpecialistRestore('workflows')}>
                <span>Multi-Stage Workflows</span>
              </button>
              <button type="button" className="wb-tree-row" onClick={() => openSpecialistAnalyze('m7')}>
                <span>Object Detection &amp; Tracking</span>
              </button>
              <button type="button" className="wb-tree-row" onClick={() => openSpecialistAnalyze('m8')}>
                <span>Plate Reader Specialist</span>
              </button>
              <button type="button" className="wb-tree-row" onClick={() => openSpecialistAnalyze('m9')}>
                <span>Facial Region Enhancement</span>
              </button>
              <button type="button" className="wb-tree-row" onClick={() => openSpecialistAnalyze('m10')}>
                <span>Multi-Camera Re-ID</span>
              </button>
              <button type="button" className="wb-tree-row" onClick={() => openIntegrity('models')}>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}><Cpu size={12} /> Models &amp; Audit</span>
              </button>
              <button type="button" className="wb-tree-row" onClick={() => openIntegrity('validation')}>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}><FileSearch size={12} /> Validation Reports</span>
              </button>
            </div>
          )}
        </div>
      </div>
    </aside>
  );
};
