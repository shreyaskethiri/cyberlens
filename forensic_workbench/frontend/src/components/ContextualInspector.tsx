import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  GitCompare,
  Loader2,
  Play,
  RotateCcw,
  ShieldAlert,
  XCircle,
} from 'lucide-react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { DEFAULT_OPERATION_CONFIGS, useWorkbenchStore } from '../state/WorkbenchStoreContext';
import { StatusBadge } from './ForensicBadges';

const M5_CATEGORIES = [
  { id: 'auto', label: 'Automatic Balanced', ops: [{ operation: 'gamma', params: { gamma: 1.4 } }, { operation: 'clahe', params: { clip_limit: 2.0, tile_size: 8 } }] },
  { id: 'low_light', label: 'Low Light / Dark Shadow', ops: [{ operation: 'exposure', params: { ev: 0.45 } }, { operation: 'gamma', params: { gamma: 1.5 } }, { operation: 'clahe', params: { clip_limit: 2.2, tile_size: 8 } }] },
  { id: 'noise', label: 'Reduce Grain & Noise', ops: [{ operation: 'nlm_denoise', params: { h: 7.5 } }, { operation: 'clahe', params: { clip_limit: 1.8, tile_size: 8 } }] },
  { id: 'fog_haze', label: 'Haze / Fog Contrast', ops: [{ operation: 'dark_channel_prior', params: { omega: 0.75 } }] },
  { id: 'rain', label: 'Rain Streak Suppression', ops: [{ operation: 'bilateral_denoise', params: { d: 7, sigma_color: 0.18, sigma_space: 5 } }] },
  { id: 'exposure', label: 'Highlight / Glare Control', ops: [{ operation: 'gamma', params: { gamma: 0.78 } }] },
];

export const ContextualInspector: React.FC<{ width: number }> = ({ width }) => {
  const { notify } = useWorkbenchFeedback();
  const {
    activeEvidence,
    context,
    results,
    jobs,
    selectedOperation,
    activeOperationConfig,
    configEval,
    viewerTarget,
    inspector,
    setSelectedOperation,
    updateOperationConfig,
    updateContextPatch,
    setCurrentFrame,
    setRoi,
    setDerivedInputForActiveEvidence,
    setViewerTarget,
    selectResultForDisplay,
    submitOperation,
    cancelBackendJob,
  } = useWorkbenchStore();

  const [caps, setCaps] = useState<any>(null);
  const [m3Ops, setM3Ops] = useState<any[]>([]);
  const [models, setModels] = useState<any[]>([]);
  const [m5CustomOp, setM5CustomOp] = useState('clahe');
  const [m5Cat, setM5Cat] = useState('auto');

  useEffect(() => {
    workbenchApi.m5m9Capabilities().then((r) => setCaps(r)).catch(() => {});
    workbenchApi.m3Operations().then((r) => setM3Ops(r.operations || [])).catch(() => {});
    workbenchApi.modelsCatalog(false).then((r) => setModels(r.models || [])).catch(() => {});
  }, []);

  const totalFrames = activeEvidence?.nb_frames || activeEvidence?.frame_count || 24;
  const maxFrameIdx = Math.max(0, totalFrames - 1);
  const params = activeOperationConfig.params || {};
  const scopeMode = activeOperationConfig.scope_mode || 'full_video';

  // Sync ROI drawn on viewer into tool params automatically
  useEffect(() => {
    if (!context.roi) return;
    if (selectedOperation === 'm8_alpr') {
      updateOperationConfig('m8_alpr', { params: { manual_bbox_xyxy: context.roi } }, false);
    } else if (selectedOperation === 'm9_restore') {
      updateOperationConfig('m9_restore', { params: { manual_bbox_xyxy: context.roi } }, false);
    } else if (selectedOperation === 'm4_full_video') {
      updateOperationConfig('m4_full_video', { params: { subject_roi: context.roi } }, false);
    }
  }, [context.roi, selectedOperation, updateOperationConfig]);

  const activeMatchingResult = configEval?.matching_result || null;
  const liveRunningJob =
    jobs.find(
      (j) =>
        j.evidence_id === activeEvidence?.evidence_id &&
        j.operation === selectedOperation &&
        ['QUEUED', 'PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status),
    ) || null;
  const runningJob = liveRunningJob || configEval?.active_job || null;
  const opVersions = useMemo(
    () => (configEval?.versions || results.filter((r) => r.operation === selectedOperation && r.evidence_id === activeEvidence?.evidence_id)),
    [configEval, results, selectedOperation, activeEvidence?.evidence_id],
  );
  const shownResult = activeMatchingResult || opVersions.find((v) => v.result_id === viewerTarget.result?.result_id) || opVersions[0] || null;

  const patchParams = (patch: Record<string, any>, nextScope?: 'single_frame' | 'frame_range' | 'full_video') => {
    updateOperationConfig(selectedOperation, {
      params: patch,
      ...(nextScope ? { scope_mode: nextScope } : {}),
    });
  };

  const renderConfigMatchBanner = () => {
    if (!activeEvidence) return null;
    if (runningJob) {
      return (
        <div style={{ padding: 10, borderRadius: 6, background: 'var(--status-neutral-bg)', border: '1px solid var(--border-subtle)', display: 'flex', flexDirection: 'column', gap: 7 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12.5, fontWeight: 600 }}>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <Loader2 size={13} className="ui-spin" /> {runningJob.status === 'QUEUED' ? 'Queued' : 'Processing'} (~{runningJob.progress_pct.toFixed(0)}% estimated)
            </span>
            <button type="button" className="btn btn-xs" onClick={() => cancelBackendJob(runningJob.job_id)}>
              <XCircle size={12} /> Cancel
            </button>
          </div>
          <div className="ui-progress-track">
            <div className="ui-progress-fill" style={{ width: `${Math.min(100, runningJob.progress_pct)}%` }} />
          </div>
          <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
            {runningJob.queue_reason || runningJob.stage}
          </div>
          {(runningJob.frames_total > 0 || runningJob.fps !== null) && (
            <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
              {runningJob.frames_processed}/{runningJob.frames_total || '?'}f
              {runningJob.fps ? ` · ${runningJob.fps.toFixed(1)} fps` : ''}
              {runningJob.eta_sec !== null && runningJob.eta_sec > 0 ? ` · ETA ${runningJob.eta_sec.toFixed(0)}s` : ''}
            </div>
          )}
        </div>
      );
    }

    const ms = configEval?.match_status || 'NOT_PROCESSED';
    if (ms === 'ALREADY_PROCESSED' && activeMatchingResult) {
      const canChain = !['m7_analyze', 'm8_alpr'].includes(selectedOperation) && Boolean(activeMatchingResult.primary_video_path || activeMatchingResult.primary_image_path);
      return (
        <div style={{ padding: 10, borderRadius: 6, background: 'var(--status-success-bg)', border: '1px solid var(--status-success-border)', display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12.5, fontWeight: 600, color: 'var(--status-success)' }}>
            <CheckCircle2 size={14} /> Already processed — {activeMatchingResult.version_label} available
          </div>
          <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
            Scope: {activeMatchingResult.scope_summary} · Match verified on disk
          </div>
          <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
            <button type="button" className="btn btn-xs btn-primary" onClick={() => selectResultForDisplay(activeMatchingResult)}>
              View Result
            </button>
            <button type="button" className="btn btn-xs" onClick={() => selectResultForDisplay(activeMatchingResult, { openCompare: true })}>
              Compare
            </button>
            {canChain && (
              <button type="button" className="btn btn-xs" onClick={() => setDerivedInputForActiveEvidence(activeMatchingResult.result_id)}>
                Use as Input
              </button>
            )}
            <button
              type="button"
              className="btn btn-xs"
              onClick={() => submitOperation(selectedOperation, undefined, { force_reprocess: true })}
            >
              <RotateCcw size={11} /> Reprocess
            </button>
          </div>
        </div>
      );
    }

    if (ms === 'RESULT_UNAVAILABLE') {
      return (
        <div style={{ padding: 10, borderRadius: 6, background: 'var(--status-error-bg)', border: '1px solid var(--status-error-border)', display: 'flex', flexDirection: 'column', gap: 7 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12.5, fontWeight: 600, color: 'var(--status-error)' }}>
            <AlertTriangle size={14} /> Result Unavailable
          </div>
          <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>{configEval?.message}</div>
          <button
            type="button"
            className="btn btn-xs btn-primary"
            onClick={() => submitOperation(selectedOperation, undefined, { force_reprocess: true })}
          >
            Reprocess & Restore Artifact
          </button>
        </div>
      );
    }

    if (ms === 'SETTINGS_CHANGED' && configEval?.latest_result) {
      const prev = configEval.latest_result;
      return (
        <div style={{ padding: 10, borderRadius: 6, background: 'var(--status-warning-bg)', border: '1px solid var(--status-warning-border)', display: 'flex', flexDirection: 'column', gap: 7 }}>
          <div style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--status-warning)' }}>
            Settings changed vs {prev.version_label}
          </div>
          <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
            Changed: {configEval.changed_fields?.join(', ') || 'parameters'} (previous {prev.version_label} preserved)
          </div>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button type="button" className="btn btn-xs btn-primary" onClick={() => submitOperation(selectedOperation)}>
              <Play size={11} /> Run New Version
            </button>
            <button
              type="button"
              className="btn btn-xs"
              onClick={() => {
                updateOperationConfig(selectedOperation, { params: prev.normalized_params, scope_mode: prev.scope as any }, false);
                selectResultForDisplay(prev);
                notify(`Reverted settings to ${prev.version_label}.`, 'neutral');
              }}
            >
              Revert to {prev.version_label}
            </button>
          </div>
        </div>
      );
    }

    return (
      <button
        type="button"
        className="btn btn-primary"
        style={{ width: '100%' }}
        onClick={() => submitOperation(selectedOperation)}
      >
        <Play size={14} /> Run Operation
      </button>
    );
  };

  const renderScopeControls = (allowSingle: boolean, singleOp?: string, fullOp?: string) => {
    const sf = Number(params.start_frame ?? 0);
    const ef = params.end_frame ?? maxFrameIdx;
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 6, padding: 8, background: 'var(--bg-surface)', borderRadius: 6, border: '1px solid var(--border-subtle)' }}>
        <div style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--text-secondary)' }}>Processing Scope</div>
        <div style={{ display: 'flex', gap: 4 }}>
          {allowSingle && singleOp && (
            <button
              type="button"
              className={`btn btn-xs ${selectedOperation === singleOp ? 'btn-primary' : ''}`}
              onClick={() => {
                setSelectedOperation(singleOp);
                updateOperationConfig(singleOp, { params: { frame_index: context.current_frame || 0 }, scope_mode: 'single_frame' }, false);
              }}
            >
              Single Frame
            </button>
          )}
          <button
            type="button"
            className={`btn btn-xs ${(!singleOp || selectedOperation === fullOp) && scopeMode === 'frame_range' ? 'btn-primary' : ''}`}
            onClick={() => {
              const target = fullOp || selectedOperation;
              if (target !== selectedOperation) setSelectedOperation(target);
              updateOperationConfig(target, { params: { start_frame: sf, end_frame: ef ?? Math.min(maxFrameIdx, 14) }, scope_mode: 'frame_range' }, false);
            }}
          >
            Frame Range
          </button>
          <button
            type="button"
            className={`btn btn-xs ${(!singleOp || selectedOperation === fullOp) && scopeMode === 'full_video' ? 'btn-primary' : ''}`}
            onClick={() => {
              const target = fullOp || selectedOperation;
              if (target !== selectedOperation) setSelectedOperation(target);
              updateOperationConfig(target, { params: { start_frame: 0, end_frame: null }, scope_mode: 'full_video' }, false);
            }}
          >
            Full Video ({totalFrames}f)
          </button>
        </div>

        {scopeMode === 'single_frame' || selectedOperation === singleOp ? (
          <label className="compact-field-label">
            Frame Index (0–{maxFrameIdx})
            <input
              type="number"
              min={0}
              max={maxFrameIdx}
              value={Number(params.frame_index ?? context.current_frame ?? 0)}
              onChange={(e) => {
                const v = Math.max(0, Math.min(maxFrameIdx, Number(e.target.value) || 0));
                patchParams({ frame_index: v }, 'single_frame');
                setCurrentFrame(v);
              }}
            />
          </label>
        ) : scopeMode === 'frame_range' ? (
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
            <label className="compact-field-label">
              Start Frame
              <input
                type="number"
                min={0}
                max={maxFrameIdx}
                value={sf}
                onChange={(e) => patchParams({ start_frame: Math.max(0, Number(e.target.value) || 0) }, 'frame_range')}
              />
            </label>
            <label className="compact-field-label">
              End Frame
              <input
                type="number"
                min={sf}
                max={maxFrameIdx}
                value={Number(ef ?? maxFrameIdx)}
                onChange={(e) => patchParams({ end_frame: Math.min(maxFrameIdx, Math.max(sf, Number(e.target.value) || 0)) }, 'frame_range')}
              />
            </label>
          </div>
        ) : null}
        {['m5_video', 'm6_video', 'm7_analyze', 'm8_alpr', 'm9_restore'].includes(selectedOperation)
          && !(selectedOperation === 'm8_alpr' && params.manual_bbox_xyxy)
          && !(selectedOperation === 'm9_restore' && params.enable_multiframe === false) && (
          <label className="compact-field-label">
            Derived Video Codec
            <select
              value={params.export_formats?.[0] || 'h264_mp4'}
              onChange={(e) => patchParams({ export_formats: [e.target.value] })}
            >
              <option value="h264_mp4">H.264 MP4</option>
              <option value="h265_mp4">H.265 MP4</option>
            </select>
          </label>
        )}
      </div>
    );
  };

  const renderOperationControls = () => {
    // Compare Workspace Inspector
    if (context.active_workspace === 'compare') {
      const completed = results.filter((r) => r.evidence_id === activeEvidence?.evidence_id && r.status === 'COMPLETED' && (r.primary_video_url || r.primary_image_url));
      return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ fontSize: 13, fontWeight: 600 }}>Compare Outputs</div>
          <label className="compact-field-label">
            Comparison Target (vs Original)
            <select
              value={viewerTarget.result?.result_id || ''}
              onChange={(e) => {
                const picked = completed.find((r) => r.result_id === e.target.value);
                if (picked) selectResultForDisplay(picked, { openCompare: true });
              }}
            >
              <option value="">Select completed result...</option>
              {completed.map((r) => (
                <option key={r.result_id} value={r.result_id}>
                  {r.module} {r.version_label} · {r.display_name} ({r.scope_summary})
                </option>
              ))}
            </select>
          </label>
          <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
            {(['slider', 'side_by_side', 'overlay', 'pixel_diff', 'frame_step'] as const).map((m) => (
              <button
                key={m}
                type="button"
                className={`btn btn-xs ${viewerTarget.mode === m ? 'btn-primary' : ''}`}
                onClick={() => setViewerTarget({ mode: m })}
              >
                {m.replace('_', ' ')}
              </button>
            ))}
          </div>
        </div>
      );
    }

    // M4 Stabilization
    if (selectedOperation === 'm4_full_video' || selectedOperation.startsWith('m4_p')) {
      return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <label className="compact-field-label">
            Stabilization & Field Action
            <select value={selectedOperation} onChange={(e) => setSelectedOperation(e.target.value)}>
              <option value="m4_full_video">Stabilize Full Clip (Authoritative)</option>
              <option value="m4_p6_stabilize">Stabilize Short Window Preview</option>
              <option value="m4_p7_interlace">Field Separation (Interlaced Footage)</option>
              <option value="m4_p5_temporal">Temporal Timing & Moving Mask</option>
              <option value="m4_p2_register">Pairwise Feature Match Check</option>
              <option value="m4_p4_evaluate">Registration Reliability Gate</option>
            </select>
          </label>

          {selectedOperation === 'm4_full_video' && (
            <>
              <label className="compact-field-label">
                Playback Codec
                <select value={params.playback_codec || 'h264'} onChange={(e) => patchParams({ playback_codec: e.target.value })}>
                  <option value="h264">H.264 MP4 (Compatible)</option>
                  <option value="h265">H.265 / HEVC MP4</option>
                </select>
              </label>
              <label className="compact-field-label">
                Interlace Handling
                <select value={params.interlace_mode || 'auto'} onChange={(e) => patchParams({ interlace_mode: e.target.value })}>
                  <option value="auto">Auto Detect / Field Separation</option>
                  <option value="reject">Reject Interlaced Streams</option>
                </select>
              </label>
              {context.inspector_level2_open && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6, paddingTop: 4 }}>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12.5 }}>
                    <input type="checkbox" checked={Boolean(params.clahe_gamma)} onChange={(e) => patchParams({ clahe_gamma: e.target.checked })} />
                    Apply Viewing Contrast Assist
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12.5 }}>
                    <input type="checkbox" checked={Boolean(params.infer_foreground)} onChange={(e) => patchParams({ infer_foreground: e.target.checked })} />
                    Background / Foreground Masking
                  </label>
                  {context.roi && (
                    <div className="mono" style={{ fontSize: 11.5, color: 'var(--status-warning)' }}>
                      Subject ROI: [{context.roi.join(', ')}]
                    </div>
                  )}
                </div>
              )}
            </>
          )}

          {selectedOperation === 'm4_p6_stabilize' && (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
              <label className="compact-field-label">
                Max Frames
                <input type="number" min={4} max={60} value={Number(params.max_frames ?? 24)} onChange={(e) => patchParams({ max_frames: Number(e.target.value) || 24 })} />
              </label>
              <label className="compact-field-label">
                Detector
                <select value={params.detector || 'sift'} onChange={(e) => patchParams({ detector: e.target.value })}>
                  <option value="sift">SIFT (Accepted)</option>
                  <option value="orb">ORB (Diagnostic Only)</option>
                </select>
              </label>
            </div>
          )}

          {selectedOperation === 'm4_p7_interlace' && (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
              <label className="compact-field-label">
                Frame Index
                <input type="number" min={0} max={maxFrameIdx} value={Number(params.frame_index ?? 0)} onChange={(e) => patchParams({ frame_index: Number(e.target.value) || 0 })} />
              </label>
              <label className="compact-field-label">
                Field Order
                <select value={params.declared_order || 'tff'} onChange={(e) => patchParams({ declared_order: e.target.value })}>
                  <option value="tff">Top Field First (TFF)</option>
                  <option value="bff">Bottom Field First (BFF)</option>
                  <option value="progressive">Progressive</option>
                </select>
              </label>
            </div>
          )}
        </div>
      );
    }

    // M5 Improve Visibility
    if (selectedOperation === 'm5_video' || selectedOperation === 'm5_preview' || selectedOperation === 'm5_analyze') {
      const steps: Array<{ operation: string; params: Record<string, any> }> = params.steps || DEFAULT_OPERATION_CONFIGS.m5_video.params.steps;
      const m5List: any[] = caps?.m5_operations || [];
      return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {renderScopeControls(true, 'm5_preview', 'm5_video')}
          <label className="compact-field-label">
            Enhancement Preset
            <select
              value={m5Cat}
              onChange={(e) => {
                setM5Cat(e.target.value);
                const found = M5_CATEGORIES.find((c) => c.id === e.target.value);
                if (found) patchParams({ steps: found.ops });
              }}
            >
              {M5_CATEGORIES.map((c) => <option key={c.id} value={c.id}>{c.label}</option>)}
            </select>
          </label>
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              type="button"
              className="btn btn-xs"
              onClick={() => submitOperation('m5_analyze', { allow_ai: true })}
              title="Inspect exposure, contrast, noise & IR characteristics"
            >
              Run Visibility Diagnostics
            </button>
          </div>
          {steps.map((st, idx) => (
            <div key={idx} style={{ padding: 7, background: 'var(--bg-surface)', borderRadius: 5, border: '1px solid var(--border-subtle)', fontSize: 12 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                <span className="mono" style={{ fontWeight: 600 }}>{idx + 1}. {st.operation}</span>
                {steps.length > 1 && (
                  <button
                    type="button"
                    className="btn btn-xs"
                    onClick={() => patchParams({ steps: steps.filter((_, i) => i !== idx) })}
                  >
                    Remove
                  </button>
                )}
              </div>
              {Object.entries(st.params || {}).map(([pk, pv]) =>
                typeof pv === 'number' ? (
                  <label key={pk} className="compact-field-label" style={{ marginTop: 4 }}>
                    {pk}: {pv}
                    <input
                      type="range"
                      min={pk === 'tile_size' ? 2 : 0.1}
                      max={pk === 'tile_size' ? 16 : pk === 'gamma' ? 3.0 : pk === 'h' || pk === 'd' ? 20 : 6.0}
                      step={pk === 'tile_size' || pk === 'd' ? 1 : 0.05}
                      value={pv}
                      onChange={(e) => {
                        const next = steps.map((s, i) => (i === idx ? { ...s, params: { ...s.params, [pk]: Number(e.target.value) } } : s));
                        patchParams({ steps: next });
                      }}
                    />
                  </label>
                ) : null,
              )}
            </div>
          ))}

          {context.inspector_level2_open && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6, paddingTop: 4, borderTop: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--text-secondary)' }}>Add Custom Step (All {m5List.length || 44} M5 Ops)</div>
              <div style={{ display: 'flex', gap: 5 }}>
                <select value={m5CustomOp} onChange={(e) => setM5CustomOp(e.target.value)} style={{ flex: 1 }}>
                  {(m5List.length ? m5List : [{ operation: 'clahe' }, { operation: 'gamma' }]).map((o: any) => (
                    <option key={o.operation || o.name} value={o.operation || o.name}>
                      {o.operation || o.name} ({o.tier || 'evidentiary'})
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => patchParams({ steps: [...steps, { operation: m5CustomOp, params: {} }] })}
                >
                  Add
                </button>
              </div>
              <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12 }}>
                <input type="checkbox" checked={Boolean(params.allow_lead)} onChange={(e) => patchParams({ allow_lead: e.target.checked })} />
                Allow AI-Assisted (LEAD Tier)
              </label>
              <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12 }}>
                <input type="checkbox" checked={params.watermark_lead !== false} onChange={(e) => patchParams({ watermark_lead: e.target.checked })} />
                Watermark LEAD Outputs
              </label>
            </div>
          )}
        </div>
      );
    }

    // M6 Enhance Details
    if (selectedOperation === 'm6_video' || selectedOperation === 'm6_preview') {
      const steps: Array<{ operation: string; params: Record<string, any> }> = params.steps || DEFAULT_OPERATION_CONFIGS.m6_video.params.steps;
      const m6List: any[] = caps?.m6_operations || [];
      return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {renderScopeControls(true, 'm6_preview', 'm6_video')}
          <label className="compact-field-label">
            Detail Method
            <select
              value={steps[0]?.operation || 'edge_aware_sharpen'}
              onChange={(e) => patchParams({ steps: [{ operation: e.target.value, params: e.target.value === 'edge_aware_sharpen' ? { amount: 0.45 } : {} }] })}
            >
              {(m6List.length ? m6List : [{ operation: 'edge_aware_sharpen' }, { operation: 'unsharp_mask' }, { operation: 'wiener_deblur' }]).map((o: any) => (
                <option key={o.operation || o.name} value={o.operation || o.name}>
                  {o.operation || o.name} ({o.tier || 'evidentiary'})
                </option>
              ))}
            </select>
          </label>
          {steps[0]?.params && typeof steps[0].params.amount === 'number' && (
            <label className="compact-field-label">
              Strength ({steps[0].params.amount})
              <input
                type="range"
                min={0.1}
                max={1.5}
                step={0.05}
                value={steps[0].params.amount}
                onChange={(e) => patchParams({ steps: [{ ...steps[0], params: { ...steps[0].params, amount: Number(e.target.value) } }] })}
              />
            </label>
          )}
          {context.inspector_level2_open && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12 }}>
                <input type="checkbox" checked={Boolean(params.allow_lead)} onChange={(e) => patchParams({ allow_lead: e.target.checked })} />
                Allow Super-Resolution (LEAD Tier)
              </label>
              <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12 }}>
                <input type="checkbox" checked={params.watermark_lead !== false} onChange={(e) => patchParams({ watermark_lead: e.target.checked })} />
                Watermark LEAD Outputs
              </label>
            </div>
          )}
        </div>
      );
    }

    // M3 Recipes
    if (selectedOperation === 'm3_single' || selectedOperation === 'm3_pipeline') {
      return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', gap: 4 }}>
            <button type="button" className={`btn btn-xs ${selectedOperation === 'm3_single' ? 'btn-primary' : ''}`} onClick={() => setSelectedOperation('m3_single')}>
              Single Operation
            </button>
            <button type="button" className={`btn btn-xs ${selectedOperation === 'm3_pipeline' ? 'btn-primary' : ''}`} onClick={() => setSelectedOperation('m3_pipeline')}>
              Multi-Node Pipeline
            </button>
          </div>
          {selectedOperation === 'm3_single' && (
            <label className="compact-field-label">
              M3 Registered Operation
              <select value={params.operation || 'clahe_gamma'} onChange={(e) => patchParams({ operation: e.target.value })}>
                {(m3Ops.length ? m3Ops : [{ name: 'clahe_gamma' }]).map((o: any) => (
                  <option key={o.name} value={o.name}>{o.name} ({o.default_tier})</option>
                ))}
              </select>
            </label>
          )}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
            <label className="compact-field-label">
              Tier
              <select value={params.tier || 'evidentiary'} onChange={(e) => patchParams({ tier: e.target.value })}>
                <option value="evidentiary">Evidentiary</option>
                <option value="lead">LEAD</option>
              </select>
            </label>
            <label className="compact-field-label">
              Max Frames (optional)
              <input
                type="number"
                min={1}
                placeholder="All"
                value={params.max_frames ?? ''}
                onChange={(e) => patchParams({ max_frames: e.target.value ? Number(e.target.value) : null }, e.target.value ? 'frame_range' : 'full_video')}
              />
            </label>
          </div>
        </div>
      );
    }

    // Integrated Workflows A-F
    if (selectedOperation === 'workflow_run') {
      return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {renderScopeControls(false, undefined, 'workflow_run')}
          <label className="compact-field-label">
            Workflow Preset
            <select value={params.workflow || 'workflow_a_restoration'} onChange={(e) => patchParams({ workflow: e.target.value })}>
              <option value="workflow_a_restoration">A — Restoration Pipeline (M4→M5→M6)</option>
              <option value="workflow_b_object_investigation">B — Object Detection on Original</option>
              <option value="workflow_c_restored_objects">C — Restored Object Detection</option>
              <option value="workflow_d_plate_alpr">D — Number Plate Reading Pipeline</option>
              <option value="workflow_e_facial_restoration">E — Facial Region Pipeline (No Biometrics)</option>
              <option value="workflow_f_multiframe_reconstruction">F — Complete Multi-Stage Investigation</option>
            </select>
          </label>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 4, fontSize: 12 }}>
            {(['m4', 'm5', 'm6', 'm7', 'm8', 'm9'] as const).map((st) => (
              <label key={st} style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <input
                  type="checkbox"
                  checked={Boolean(params[`enable_${st}`])}
                  onChange={(e) => patchParams({ [`enable_${st}`]: e.target.checked })}
                />
                Stage {st.toUpperCase()}
              </label>
            ))}
          </div>
        </div>
      );
    }

    // M7 Detect & Track
    if (selectedOperation === 'm7_analyze') {
      const m7Mods = models.filter((m) => m.module === 'M7');
      return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {renderScopeControls(false, undefined, 'm7_analyze')}
          <label className="compact-field-label">
            Detector Model
            <select value={params.model_id || 'yolox_nano'} onChange={(e) => patchParams({ model_id: e.target.value })}>
              {(m7Mods.length ? m7Mods : [{ model_id: 'yolox_nano' }]).map((m: any) => (
                <option key={m.model_id} value={m.model_id}>{m.model_id}</option>
              ))}
            </select>
          </label>
          <label className="compact-field-label">
            Confidence Threshold ({Number(params.conf_threshold ?? 0.25).toFixed(2)})
            <input
              type="range"
              min={0.1}
              max={0.85}
              step={0.05}
              value={Number(params.conf_threshold ?? 0.25)}
              onChange={(e) => patchParams({ conf_threshold: Number(e.target.value) })}
            />
          </label>
          {context.inspector_level2_open && (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
              <label className="compact-field-label">
                Tracker
                <select value={params.tracker_type || 'bytetrack'} onChange={(e) => patchParams({ tracker_type: e.target.value })}>
                  <option value="bytetrack">ByteTrack (Local)</option>
                  <option value="iou_simple">IOU Association</option>
                </select>
              </label>
              <label className="compact-field-label">
                Motion
                <select value={params.motion_method || 'frame_diff'} onChange={(e) => patchParams({ motion_method: e.target.value })}>
                  <option value="frame_diff">Frame Diff</option>
                  <option value="mog2">MOG2</option>
                  <option value="none">None</option>
                </select>
              </label>
            </div>
          )}
        </div>
      );
    }

    // M8 Number Plate ALPR
    if (selectedOperation === 'm8_alpr') {
      return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {renderScopeControls(false, undefined, 'm8_alpr')}
          <label className="compact-field-label">
            Plate Restoration Strategy
            <select value={params.restoration_mode || 'compare_all'} onChange={(e) => patchParams({ restoration_mode: e.target.value })}>
              <option value="compare_all">Compare Raw vs Restored</option>
              <option value="conventional">Conservative Classical</option>
              <option value="none">No Restoration (Raw OCR)</option>
            </select>
          </label>
          <label className="compact-field-label">
            OCR Engine
            <select value={params.ocr_engine || 'ppocr_v4_rec'} onChange={(e) => patchParams({ ocr_engine: e.target.value })}>
              <option value="ppocr_v4_rec">PP-OCR v4 Rec</option>
              <option value="parseq_tiny">PARSeq Tiny</option>
            </select>
          </label>
          {context.roi && (
            <div style={{ padding: 6, background: 'var(--bg-surface)', borderRadius: 4, fontSize: 11.5, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span className="mono">ROI: [{context.roi.join(', ')}]</span>
              <button type="button" className="btn btn-xs" onClick={() => { setRoi(null); patchParams({ manual_bbox_xyxy: null }); }}>Clear</button>
            </div>
          )}
        </div>
      );
    }

    // M9 Facial Region Enhancement (Biometrics Strictly OFF)
    if (selectedOperation === 'm9_restore') {
      return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ padding: 8, borderRadius: 5, background: 'var(--bg-surface)', border: '1px solid var(--border-subtle)', fontSize: 11.5, color: 'var(--text-secondary)', display: 'flex', alignItems: 'center', gap: 7 }}>
            <ShieldAlert size={14} color="var(--status-warning)" />
            <span>Facial restoration only — biometric recognition & matching strictly disabled.</span>
          </div>
          {renderScopeControls(false, undefined, 'm9_restore')}
          <label className="compact-field-label">
            Restoration Mode
            <select value={params.restoration_mode || 'conservative'} onChange={(e) => patchParams({ restoration_mode: e.target.value })}>
              <option value="conservative">Conservative Evidentiary</option>
              <option value="general_neural">General Neural (M6 Deblur — LEAD)</option>
              <option value="ai_lead">AI-Assisted LEAD (GFPGAN / CodeFormer)</option>
              <option value="compare_all">Compare All Routes (Side-by-Side)</option>
            </select>
          </label>
          <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12.5 }}>
            <input
              type="checkbox"
              checked={params.enable_multiframe !== false}
              onChange={(e) => patchParams({ enable_multiframe: e.target.checked }, e.target.checked ? 'full_video' : 'single_frame')}
            />
            Multi-Frame Fusion Stream
          </label>
          {context.inspector_level2_open && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12 }}>
                <input type="checkbox" checked={Boolean(params.enable_gfpgan)} onChange={(e) => patchParams({ enable_gfpgan: e.target.checked })} />
                Enable GFPGAN (LEAD)
              </label>
              <label style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12 }}>
                <input type="checkbox" checked={Boolean(params.enable_codeformer)} onChange={(e) => patchParams({ enable_codeformer: e.target.checked })} />
                Enable CodeFormer (LEAD)
              </label>
            </div>
          )}
        </div>
      );
    }

    return (
      <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>
        Select a Restore or Analyze tool in the sub-bar or inspect an active result.
      </div>
    );
  };

  return (
    <aside
      className="wb-dock-pane"
      aria-label="Contextual Operation Inspector"
      style={{ width, minWidth: 270, maxWidth: 480, borderLeft: '1px solid var(--border-subtle)' }}
    >
      <div className="wb-dock-header">
        <span>Inspector</span>
        <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', textTransform: 'none' }}>
          {selectedOperation}
        </span>
      </div>

      <div style={{ flex: 1, overflowY: 'auto', padding: 12, display: 'flex', flexDirection: 'column', gap: 12 }}>
        {renderConfigMatchBanner()}

        {/* Operation Controls (Level 1 + collapsible Level 2) */}
        <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: 10 }}>
          {renderOperationControls()}
          <button
            type="button"
            className="btn btn-xs"
            style={{ marginTop: 10, width: '100%', justifyContent: 'space-between' }}
            onClick={() => updateContextPatch({ inspector_level2_open: !context.inspector_level2_open })}
          >
            <span>Advanced Settings & Model Options</span>
            {context.inspector_level2_open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          </button>
        </div>

        {/* Version Switcher for Current Operation */}
        {opVersions.length > 0 && (
          <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: 10, display: 'flex', flexDirection: 'column', gap: 6 }}>
            <div style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase' }}>
              Saved Versions ({opVersions.length})
            </div>
            {opVersions.slice(0, 6).map((v) => {
              const isSelected = viewerTarget.result?.result_id === v.result_id;
              return (
                <div
                  key={v.result_id}
                  style={{
                    padding: '6px 8px',
                    borderRadius: 5,
                    border: `1px solid ${isSelected ? 'var(--border-strong)' : 'var(--border-subtle)'}`,
                    background: isSelected ? 'var(--bg-selected)' : 'var(--bg-surface)',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    gap: 6,
                    fontSize: 12,
                  }}
                >
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontWeight: 600 }}>{v.version_label} · {v.scope_summary}</div>
                    <div className="mono" style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>
                      {v.status === 'COMPLETED' ? `${Math.round(v.duration_ms)} ms` : v.status}
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: 4 }}>
                    <button
                      type="button"
                      className="btn btn-xs"
                      disabled={v.status !== 'COMPLETED'}
                      onClick={() => selectResultForDisplay(v)}
                    >
                      Load
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {/* Active Analysis Results Summary (Tracks / Plates / Faces) */}
        {shownResult && shownResult.status === 'COMPLETED' && (
          <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: 10, display: 'flex', flexDirection: 'column', gap: 6 }}>
            <div style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase' }}>
              Result Highlights ({shownResult.version_label})
            </div>
            {(shownResult.payload?.warnings || []).map((warning: string, i: number) => (
              <div key={`result-warning-${i}`} style={{ fontSize: 11.5, color: 'var(--status-warning)', padding: 6, border: '1px solid var(--status-warning)', borderRadius: 4 }}>
                {warning}
              </div>
            ))}

            {shownResult.operation === 'm7_analyze' && (
              <div style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 4 }}>
                <div>Detections: <strong>{shownResult.payload?.detection_count ?? 0}</strong> · Tracks: <strong>{shownResult.payload?.track_count ?? 0}</strong></div>
                {(shownResult.payload?.tracks || []).slice(0, 8).map((t: any) => (
                  <button
                    key={t.track_id}
                    type="button"
                    className="wb-tree-row"
                    style={{ background: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
                    onClick={() => setCurrentFrame(t.start_frame || 0)}
                  >
                    <span className="mono">#{t.track_id} {t.class_name}</span>
                    <span className="mono" style={{ fontSize: 11 }}>F{t.start_frame}–{t.end_frame}</span>
                  </button>
                ))}
              </div>
            )}

            {shownResult.operation === 'm8_alpr' && (
              <div style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 4 }}>
                {(shownResult.payload?.observations || []).slice(0, 6).map((o: any, i: number) => (
                  <div key={i} style={{ padding: 6, background: 'var(--bg-surface)', borderRadius: 4, border: '1px solid var(--border-subtle)' }}>
                    <div className="mono" style={{ fontWeight: 600 }}>
                      {o.candidates?.[0]?.text || o.partial_pattern || 'UNREADABLE'}
                    </div>
                    <div style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                      {o.status} · frames: {(o.frame_indices_used || []).slice(0, 6).join(', ')}
                    </div>
                  </div>
                ))}
                {(shownResult.payload?.observations || []).length === 0 && (
                  <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>No license plate candidates met detection threshold.</div>
                )}
              </div>
            )}

            {shownResult.operation === 'm9_restore' && (
              <div style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 4 }}>
                <div>Facial regions: <strong>{(shownResult.payload?.observations || []).length}</strong> · Biometrics: <strong>OFF</strong></div>
                {(shownResult.payload?.comparison_images || []).slice(0, 6).map((pair: any, i: number) => (
                  <div key={`comparison-${i}`} style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                    <div><div>Source crop</div><img src={pair.source_url} alt={`Source face crop ${i + 1}`} style={{ width: '100%', height: 'auto' }} /></div>
                    <div><div>Conservative restoration</div><img src={pair.restored_url} alt={`Restored face crop ${i + 1}`} style={{ width: '100%', height: 'auto' }} /></div>
                  </div>
                ))}
                {(shownResult.payload?.observations || []).slice(0, 6).map((o: any, i: number) => (
                  <div key={i} style={{ padding: 6, background: 'var(--bg-surface)', borderRadius: 4, border: '1px solid var(--border-subtle)' }}>
                    <div style={{ fontWeight: 600 }}>{o.local_face_track_id || `Region ${i + 1}`}</div>
                    <div style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                      Quality: {o.quality?.usability_verdict || '—'} · {(o.quality?.face_width_px || 0)}×{(o.quality?.face_height_px || 0)} px
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Level 3: Provenance, Config Fingerprint & Technical Metadata */}
        <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: 10 }}>
          <button
            type="button"
            className="btn btn-xs"
            style={{ width: '100%', justifyContent: 'space-between' }}
            onClick={() => updateContextPatch({ inspector_level3_open: !context.inspector_level3_open })}
          >
            <span>Provenance & Technical Details</span>
            {context.inspector_level3_open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          </button>

          {context.inspector_level3_open && (
            <div className="mono" style={{ marginTop: 8, padding: 8, background: 'var(--bg-surface)', borderRadius: 6, border: '1px solid var(--border-subtle)', fontSize: 11, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 5, wordBreak: 'break-all' }}>
              {configEval?.config_fingerprint && <div>Config Hash: {configEval.config_fingerprint}</div>}
              {shownResult && (
                <>
                  <div>Result ID: {shownResult.result_id}</div>
                  <div>Source SHA: {shownResult.source_sha256}</div>
                  <div>Input SHA: {shownResult.input_sha256}</div>
                  <div>Tier: {(shownResult.provenance?.effective_tier || 'evidentiary').toUpperCase()}</div>
                  <div>Determinism: {shownResult.determinism_mode}</div>
                  {shownResult.output_artifacts.length > 0 && (
                    <div style={{ marginTop: 4 }}>
                      <strong>Artifacts:</strong>
                      {shownResult.output_artifacts.map((a, idx) => (
                        <div key={idx}>
                          {a.url ? (
                            <a href={a.url} target="_blank" rel="noreferrer">{a.role}</a>
                          ) : (
                            <span>{a.role}</span>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </>
              )}
              {inspector?.metadata && !shownResult && (
                <pre style={{ margin: 0, whiteSpace: 'pre-wrap' }}>{JSON.stringify(inspector.metadata, null, 2)}</pre>
              )}
            </div>
          )}
        </div>
      </div>
    </aside>
  );
};
