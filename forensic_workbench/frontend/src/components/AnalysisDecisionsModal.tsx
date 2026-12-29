import React from 'react';
import { Check, Info, ShieldCheck, X } from 'lucide-react';
import { ResultRecord } from '../types';

export const AnalysisDecisionsModal: React.FC<{
  open: boolean;
  onClose: () => void;
  result: ResultRecord | null;
}> = ({ open, onClose, result }) => {
  if (!open || !result) return null;

  const trace: Array<Record<string, any>> = result.payload?.decision_trace || [];
  const prep = result.payload?.preprocessing_summary || {};
  const prof = prep.analysis_summary || {};
  const evalRep = prep.quality_evaluation || null;
  const integrity = result.payload?.source_integrity || {};

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Analysis Decisions"
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 920,
        background: 'rgba(6, 10, 12, 0.76)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 16,
      }}
    >
      <div className="panel" style={{ width: 'min(680px, 95vw)', maxHeight: '88vh', display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
        <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--border-subtle)', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Info size={16} style={{ color: 'var(--accent)' }} />
            <span style={{ fontSize: 15, fontWeight: 600 }}>Analysis Decisions &amp; Quality Trace</span>
          </div>
          <button type="button" className="btn btn-xs" onClick={onClose} aria-label="Close decisions modal">
            <X size={13} />
          </button>
        </div>

        <div style={{ flex: 1, overflowY: 'auto', padding: 16, display: 'flex', flexDirection: 'column', gap: 14 }}>
          {/* Measured Footage Condition */}
          {Object.keys(prof).length > 0 && (
            <div className="panel" style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--text-primary)' }}>Measured Footage Profile</div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 8, fontSize: 11.5 }}>
                <div>
                  <div style={{ color: 'var(--text-muted)' }}>Brightness</div>
                  <div className="mono" style={{ fontWeight: 600 }}>{prof.luminance_mean ?? '—'}</div>
                </div>
                <div>
                  <div style={{ color: 'var(--text-muted)' }}>Contrast</div>
                  <div className="mono" style={{ fontWeight: 600 }}>{prof.rms_contrast ?? '—'}</div>
                </div>
                <div>
                  <div style={{ color: 'var(--text-muted)' }}>Sharpness</div>
                  <div className="mono" style={{ fontWeight: 600 }}>{prof.sharpness_lap_var ?? '—'}</div>
                </div>
                <div>
                  <div style={{ color: 'var(--text-muted)' }}>Noise MAD</div>
                  <div className="mono" style={{ fontWeight: 600 }}>{prof.noise_mad ?? '—'}</div>
                </div>
              </div>
              {Array.isArray(prof.degradations) && (
                <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 2 }}>
                  Detected conditions: <span className="mono">{prof.degradations.join(', ')}</span>
                </div>
              )}
            </div>
          )}

          {/* Before/After Evaluation (when preprocessing executed) */}
          {evalRep && (
            <div className="panel" style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 4 }}>
              <div style={{ fontSize: 12.5, fontWeight: 600, color: evalRep.accepted ? 'var(--status-success)' : 'var(--status-warning)' }}>
                Enhancement Evaluation · {evalRep.accepted ? 'Accepted' : 'Withheld'}
              </div>
              <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{evalRep.verdict_note}</div>
            </div>
          )}

          {/* Chronological Decision Timeline */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--text-secondary)' }}>Decision Timeline</div>
            {trace.map((step, i) => (
              <div
                key={i}
                style={{
                  padding: '9px 11px',
                  borderRadius: 7,
                  border: '1px solid var(--border-subtle)',
                  background: 'var(--bg-canvas)',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 3,
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                  <span style={{ fontSize: 12, fontWeight: 600, color: 'var(--accent)', display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                    <Check size={12} /> {step.decision || step.stage}
                  </span>
                  <span className="mono" style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>{step.stage}</span>
                </div>
                <div style={{ fontSize: 12, color: 'var(--text-primary)', lineHeight: 1.4 }}>
                  {step.plain_summary || step.reason}
                </div>
                {Array.isArray(step.actions) && step.actions.length > 0 && (
                  <div className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                    Actions: {step.actions.join(', ')}
                  </div>
                )}
              </div>
            ))}
          </div>

          {/* Read-Only Source Check */}
          {integrity.sha256_before && (
            <div style={{ padding: '8px 10px', borderRadius: 6, background: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)', fontSize: 11.5, display: 'flex', alignItems: 'center', gap: 8 }}>
              <ShieldCheck size={14} style={{ color: 'var(--status-success)', flexShrink: 0 }} />
              <span className="mono">
                Original file verified unmodified ({String(integrity.sha256_before).slice(0, 16)}…)
              </span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
