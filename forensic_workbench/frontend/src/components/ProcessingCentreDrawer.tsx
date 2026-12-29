import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Loader2,
  Play,
  RotateCcw,
  XCircle,
} from 'lucide-react';
import { useWorkbenchStore } from '../state/WorkbenchStoreContext';
import { BackendJobRecord } from '../types';
import { StatusBadge } from './ForensicBadges';

type JobFilter = 'all' | 'active' | 'queued' | 'completed' | 'failed' | 'cancelled';

export const ProcessingCentreDrawer: React.FC<{
  height: number;
  hideStatusBar?: boolean;
}> = ({ height, hideStatusBar = false }) => {
  const {
    jobs,
    jobSummary,
    results,
    context,
    updateContextPatch,
    cancelBackendJob,
    retryBackendJob,
    selectResultForDisplay,
    setGuidedModeActive,
    setActiveNav,
    setAnalysisSubView,
    setSelectedDetectionResultId,
    setWorkflowStep,
    setWorkspace,
    setRestoreTab,
    setAnalyzeTab,
  } = useWorkbenchStore();

  const [filter, setFilter] = useState<JobFilter>('all');
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);

  const runningJobs = useMemo(
    () => jobs.filter((j) => ['PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status)),
    [jobs],
  );
  const queuedJobs = useMemo(() => jobs.filter((j) => j.status === 'QUEUED'), [jobs]);
  const primaryActive = runningJobs[0] || queuedJobs[0] || null;

  const filteredJobs = useMemo(() => {
    if (filter === 'active') return jobs.filter((j) => ['PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status));
    if (filter === 'queued') return jobs.filter((j) => j.status === 'QUEUED');
    if (filter === 'completed') return jobs.filter((j) => j.status === 'SUCCEEDED');
    if (filter === 'failed') return jobs.filter((j) => j.status === 'FAILED');
    if (filter === 'cancelled') return jobs.filter((j) => ['CANCELLED', 'INTERRUPTED'].includes(j.status));
    return jobs;
  }, [jobs, filter]);

  const openJobResult = (job: BackendJobRecord) => {
    const matched = results.find((r) => r.result_id === job.result_id);
    if (!matched) return;
    if (matched.operation === 'auto_preprocess' || matched.operation === 'manual_preprocess') {
      setGuidedModeActive(true);
      setActiveNav('analysis');
      setAnalysisSubView('manual');
    } else if (['unified_goal', 'm8_find_plates', 'm9_find_faces', 'm8_m9_find_faces_and_plates'].includes(matched.operation)) {
      setGuidedModeActive(true);
      setSelectedDetectionResultId(matched.result_id);
      setActiveNav('analysis');
      setAnalysisSubView('review');
    } else if (matched.operation === 'm4_full_video' || matched.operation.startsWith('m4_p')) { setWorkspace('restore'); setRestoreTab('stabilize'); }
    else if (matched.operation.startsWith('m5_')) { setWorkspace('restore'); setRestoreTab('visibility'); }
    else if (matched.operation.startsWith('m6_')) { setWorkspace('restore'); setRestoreTab('details'); }
    else if (matched.operation === 'm7_analyze') { setWorkspace('analyze'); setAnalyzeTab('m7'); }
    else if (matched.operation === 'm8_alpr') { setWorkspace('analyze'); setAnalyzeTab('m8'); }
    else if (matched.operation === 'm9_restore') { setWorkspace('analyze'); setAnalyzeTab('m9'); }
    selectResultForDisplay(matched);
  };

  const detailJob = filteredJobs.find((j) => j.job_id === selectedJobId) || null;

  return (
    <div style={{ flexShrink: 0, background: 'var(--bg-nav)' }}>
      {/* Expanded Processing Centre Panel */}
      {context.bottom_panel_open && (
        <div
          role="region"
          aria-label="Processing Centre"
          style={{
            height,
            borderTop: '1px solid var(--border-subtle)',
            background: 'var(--bg-nav)',
            display: 'flex',
            flexDirection: 'column',
            overflow: 'hidden',
          }}
        >
          <div
            style={{
              height: 36,
              padding: '0 12px',
              borderBottom: '1px solid var(--border-subtle)',
              background: 'var(--bg-surface)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 10,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <span style={{ fontWeight: 600, fontSize: 12.5, marginRight: 6 }}>Processing Centre</span>
              {(
                [
                  ['all', `All (${jobs.length})`],
                  ['active', `Active (${runningJobs.length})`],
                  ['queued', `Queued (${queuedJobs.length})`],
                  ['completed', `Completed (${jobs.filter((j) => j.status === 'SUCCEEDED').length})`],
                  ['failed', `Failed (${jobs.filter((j) => j.status === 'FAILED').length})`],
                  ['cancelled', `Cancelled / Int (${jobs.filter((j) => ['CANCELLED', 'INTERRUPTED'].includes(j.status)).length})`],
                ] as Array<[JobFilter, string]>
              ).map(([fk, lbl]) => (
                <button
                  key={fk}
                  type="button"
                  className={`btn btn-xs ${filter === fk ? 'btn-primary' : ''}`}
                  onClick={() => setFilter(fk)}
                >
                  {lbl}
                </button>
              ))}
            </div>

            <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
              Free RAM: {jobSummary.ram_available_mb ? `${Math.round(jobSummary.ram_available_mb)} MB` : '—'} · Worker: ThreadPool + SQLite Persistence
            </div>
          </div>

          <div style={{ flex: 1, display: 'flex', minHeight: 0, overflow: 'hidden' }}>
            <div style={{ flex: 1, overflowY: 'auto', padding: 8 }}>
              {filteredJobs.length === 0 ? (
                <div style={{ padding: 16, fontSize: 13, color: 'var(--text-muted)' }}>
                  No background jobs in this filter view.
                </div>
              ) : (
                <table className="dense-table">
                  <thead>
                    <tr>
                      <th>Module / Task</th>
                      <th>Scope</th>
                      <th>Status / Stage</th>
                      <th>Progress</th>
                      <th>Frames (Acc/Rej/Fail)</th>
                      <th>Timing</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredJobs.map((j) => {
                      const isActive = ['QUEUED', 'PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status);
                      return (
                        <tr key={j.job_id} onClick={() => setSelectedJobId(j.job_id)} style={{ cursor: 'pointer' }}>
                          <td>
                            <div style={{ fontWeight: 600, fontSize: 12.5 }}>{j.display_name}</div>
                            <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                              {j.module} · {j.job_id}
                            </div>
                          </td>
                          <td style={{ fontSize: 12 }}>{j.scope_summary}</td>
                          <td>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                              <StatusBadge
                                label={j.status}
                                tone={
                                  j.status === 'SUCCEEDED'
                                    ? 'green'
                                    : j.status === 'FAILED'
                                      ? 'red'
                                      : ['QUEUED', 'CANCELLED', 'INTERRUPTED'].includes(j.status)
                                        ? 'amber'
                                        : 'slate'
                                }
                              />
                            </div>
                            <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 2 }}>
                              {j.queue_reason || j.stage}
                            </div>
                          </td>
                          <td style={{ minWidth: 130 }}>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                              <div className="ui-progress-track" style={{ width: 90 }}>
                                <div className="ui-progress-fill" style={{ width: `${Math.min(100, Math.max(0, j.progress_pct))}%` }} />
                              </div>
                              <span className="mono" style={{ fontSize: 11.5 }} title="Estimated overall progress">~{j.progress_pct.toFixed(0)}%</span>
                            </div>
                          </td>
                          <td className="mono" style={{ fontSize: 11.5 }}>
                            {j.frames_processed}/{j.frames_total || '?'} ({j.frames_accepted}/{j.frames_rejected}/{j.frames_failed})
                          </td>
                          <td className="mono" style={{ fontSize: 11.5 }}>
                            {j.elapsed_sec.toFixed(1)}s{j.fps ? ` · ${j.fps.toFixed(1)} fps` : ''}{j.eta_sec !== null && isActive ? ` · ETA ${j.eta_sec.toFixed(1)}s` : ''}
                          </td>
                          <td>
                            <div style={{ display: 'flex', gap: 4 }}>
                              {isActive && (
                                <button
                                  type="button"
                                  className="btn btn-xs"
                                  onClick={(e) => { e.stopPropagation(); cancelBackendJob(j.job_id); }}
                                >
                                  Cancel
                                </button>
                              )}
                              {j.status === 'SUCCEEDED' && j.result_id && (
                                <button
                                  type="button"
                                  className="btn btn-xs btn-primary"
                                  onClick={(e) => { e.stopPropagation(); openJobResult(j); }}
                                >
                                  View Result
                                </button>
                              )}
                              {['FAILED', 'CANCELLED', 'INTERRUPTED'].includes(j.status) && (
                                <button
                                  type="button"
                                  className="btn btn-xs"
                                  onClick={(e) => { e.stopPropagation(); retryBackendJob(j.job_id); }}
                                >
                                  <RotateCcw size={11} /> Retry
                                </button>
                              )}
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>

            {detailJob && (
              <div style={{ width: 320, borderLeft: '1px solid var(--border-subtle)', padding: 10, overflowY: 'auto', background: 'var(--bg-surface)', fontSize: 12 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                  <strong>Job Telemetry</strong>
                  <button type="button" className="btn btn-xs" onClick={() => setSelectedJobId(null)}>Close</button>
                </div>
                <div className="mono" style={{ display: 'flex', flexDirection: 'column', gap: 4, color: 'var(--text-secondary)', fontSize: 11.5 }}>
                  <div>Job ID: {detailJob.job_id}</div>
                  <div>Config Hash: {detailJob.config_fingerprint.slice(0, 16)}…</div>
                  <div>Input: {detailJob.input_label}</div>
                  <div>Class: {detailJob.concurrency_class} · {detailJob.worker_mode}</div>
                  {detailJob.rss_mb && <div>Peak RSS: {detailJob.rss_mb} MB</div>}
                  {detailJob.error_message && (
                    <div style={{ marginTop: 6, padding: 8, background: 'var(--status-error-bg)', color: 'var(--status-error)', borderRadius: 4 }}>
                      {detailJob.error_message}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Always-Visible Compact Bottom Status Bar (30px) */}
      {!hideStatusBar && <div className="wb-status-bar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
          <button
            type="button"
            className="btn btn-xs"
            onClick={() => updateContextPatch({ bottom_panel_open: !context.bottom_panel_open })}
            title="Toggle Processing Centre"
          >
            {context.bottom_panel_open ? <ChevronDown size={12} /> : <ChevronUp size={12} />}
            <span>Jobs</span>
          </button>
          <span className="mono" style={{ fontSize: 11.5 }}>
            {runningJobs.length} running · {queuedJobs.length} queued · {jobs.filter((j) => j.status === 'SUCCEEDED').length} completed
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
          {primaryActive ? (
            <>
              <Loader2 size={12} className="ui-spin" />
              <span style={{ maxWidth: 260, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {primaryActive.display_name}: {primaryActive.queue_reason || primaryActive.stage}
              </span>
              <div className="ui-progress-track" style={{ width: 110 }}>
                <div className="ui-progress-fill" style={{ width: `${Math.min(100, Math.max(0, primaryActive.progress_pct))}%` }} />
              </div>
              <span className="mono" style={{ fontSize: 11.5 }}>
                ~{primaryActive.progress_pct.toFixed(0)}% estimated
              </span>
              <button
                type="button"
                className="btn btn-xs"
                onClick={() => cancelBackendJob(primaryActive.job_id)}
                title="Cancel active job"
              >
                <XCircle size={11} /> Cancel
              </button>
            </>
          ) : (
            <span style={{ color: 'var(--text-muted)', fontSize: 12 }}>
              <CheckCircle2 size={12} style={{ verticalAlign: 'middle', marginRight: 5 }} />
              Backend worker idle · Results persistent across navigation & reload
            </span>
          )}
        </div>
      </div>}
    </div>
  );
};
