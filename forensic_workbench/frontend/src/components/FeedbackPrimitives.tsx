import React, { useEffect, useRef } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Cpu,
  Film,
  HelpCircle,
  Info,
  Loader2,
  ShieldAlert,
  Slash,
  X,
  XCircle,
} from 'lucide-react';
import { formatForensicError } from '../utils/errorMessages';
import { CollapsibleSection, JsonViewer, StatusBadge } from './ForensicBadges';

export type OperationStateKind =
  | 'not_loaded'
  | 'loading'
  | 'loaded'
  | 'ready'
  | 'queued'
  | 'preparing'
  | 'processing'
  | 'completed'
  | 'completed_with_warnings'
  | 'failed'
  | 'cancelled'
  | 'unavailable'
  | 'unsupported'
  | 'insufficient_information';

export const STATE_META: Record<
  OperationStateKind,
  { label: string; tone: 'neutral' | 'green' | 'amber' | 'red'; spinning?: boolean }
> = {
  not_loaded: { label: 'Not loaded', tone: 'neutral' },
  loading: { label: 'Loading', tone: 'neutral', spinning: true },
  loaded: { label: 'Loaded', tone: 'green' },
  ready: { label: 'Ready', tone: 'green' },
  queued: { label: 'Queued', tone: 'neutral' },
  preparing: { label: 'Preparing', tone: 'neutral', spinning: true },
  processing: { label: 'Processing', tone: 'neutral', spinning: true },
  completed: { label: 'Completed', tone: 'green' },
  completed_with_warnings: { label: 'Completed with warnings', tone: 'amber' },
  failed: { label: 'Failed', tone: 'red' },
  cancelled: { label: 'Cancelled', tone: 'amber' },
  unavailable: { label: 'Unavailable', tone: 'amber' },
  unsupported: { label: 'Unsupported', tone: 'red' },
  insufficient_information: { label: 'Insufficient information', tone: 'amber' },
};

export const PageHeader: React.FC<{
  title: string;
  description: string;
  classification?: string;
  classificationTone?: 'slate' | 'green' | 'amber' | 'red';
  actions?: React.ReactNode;
}> = ({ title, description, classification, classificationTone = 'slate', actions }) => (
  <div
    className="panel"
    style={{
      padding: '16px 20px',
      display: 'flex',
      justifyContent: 'space-between',
      alignItems: 'center',
      flexWrap: 'wrap',
      gap: 16,
    }}
  >
    <div style={{ minWidth: 260, flex: '1 1 420px' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
        <h1 className="ui-page-title">{title}</h1>
        {classification && <StatusBadge label={classification} tone={classificationTone} />}
      </div>
      <p className="ui-subtitle">{description}</p>
    </div>
    {actions && (
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
        {actions}
      </div>
    )}
  </div>
);

export const OperationStateCard: React.FC<{
  state: OperationStateKind;
  title: string;
  detail: string;
  progressPct?: number | null;
  framesDone?: number | null;
  framesTotal?: number | null;
  elapsedLabel?: string | null;
  etaLabel?: string | null;
  runtimeLabel?: string | null;
  cancelRequested?: boolean;
  onCancel?: () => void;
  action?: React.ReactNode;
}> = ({
  state,
  title,
  detail,
  progressPct = null,
  framesDone = null,
  framesTotal = null,
  elapsedLabel = null,
  etaLabel = null,
  runtimeLabel = null,
  cancelRequested = false,
  onCancel,
  action,
}) => {
  const meta = STATE_META[state];
  const isSpinning = Boolean(meta.spinning);
  const borderColor =
    meta.tone === 'green'
      ? 'var(--status-success-border)'
      : meta.tone === 'amber'
        ? 'var(--status-warning-border)'
        : meta.tone === 'red'
          ? 'var(--status-error-border)'
          : 'var(--border-subtle)';

  const IconEl = isSpinning ? (
    <Loader2 size={18} className="ui-spin" color="var(--text-primary)" aria-hidden="true" />
  ) : meta.tone === 'green' ? (
    <CheckCircle2 size={18} color="var(--status-success)" aria-hidden="true" />
  ) : meta.tone === 'amber' ? (
    <AlertTriangle size={18} color="var(--status-warning)" aria-hidden="true" />
  ) : meta.tone === 'red' ? (
    <XCircle size={18} color="var(--status-error)" aria-hidden="true" />
  ) : (
    <Clock size={18} color="var(--text-secondary)" aria-hidden="true" />
  );

  return (
    <div
      className="panel"
      role="status"
      aria-live="polite"
      style={{
        padding: 16,
        borderColor,
        display: 'flex',
        flexDirection: 'column',
        gap: 10,
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
        <div style={{ display: 'flex', alignItems: 'flex-start', gap: 10 }}>
          <div style={{ marginTop: 2 }}>{IconEl}</div>
          <div>
            <div style={{ fontSize: 15, fontWeight: 600, color: 'var(--text-primary)' }}>
              {cancelRequested ? `${title} (Cancellation requested)` : title}
            </div>
            <div style={{ fontSize: 13.5, color: 'var(--text-secondary)', marginTop: 2 }}>{detail}</div>
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <StatusBadge label={meta.label} tone={meta.tone === 'neutral' ? 'slate' : meta.tone} />
          {onCancel && !cancelRequested && (
            <button type="button" className="btn btn-sm" onClick={onCancel}>
              Cancel
            </button>
          )}
          {action}
        </div>
      </div>

      {isSpinning && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <div className="ui-progress-track" aria-label={title}>
            {progressPct !== null && Number.isFinite(progressPct) ? (
              <div className="ui-progress-fill" style={{ width: `${Math.max(2, Math.min(100, progressPct))}%` }} />
            ) : (
              <div className="ui-progress-indeterminate" />
            )}
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10, fontSize: 12.5, color: 'var(--text-secondary)' }}>
            <span className="mono">
              {progressPct !== null && Number.isFinite(progressPct)
                ? `${progressPct.toFixed(1)}%${framesTotal ? ` · Frame ${framesDone ?? 0} of ${framesTotal}` : ''}`
                : 'Progress percentage unavailable'}
            </span>
            <span className="mono">
              {[elapsedLabel && `Elapsed ${elapsedLabel}`, etaLabel && `ETA ${etaLabel}`, runtimeLabel]
                .filter(Boolean)
                .join(' · ')}
            </span>
          </div>
        </div>
      )}
    </div>
  );
};

export type ModelReadinessState =
  | 'not_installed'
  | 'downloading'
  | 'installed_unloaded'
  | 'verifying'
  | 'loading'
  | 'ready'
  | 'running'
  | 'unloading'
  | 'failed'
  | 'unsupported_runtime';

export const ModelReadinessRow: React.FC<{
  modelId: string;
  displayName?: string;
  tier?: string;
  exists?: boolean;
  loadedInCache?: boolean;
  busyState?: ModelReadinessState;
  runtimeLabel?: string;
  errorDetail?: string;
}> = ({ modelId, displayName, tier, exists, loadedInCache, busyState, runtimeLabel, errorDetail }) => {
  let label = 'Installed (not loaded)';
  let tone: 'slate' | 'green' | 'amber' | 'red' = 'slate';
  let explanation = 'Model weights exist on disk and load into memory when required.';

  if (busyState === 'loading') {
    label = 'Loading into memory';
    tone = 'amber';
    explanation = 'Initializing inference runtime and model weights.';
  } else if (busyState === 'running') {
    label = 'Running inference';
    tone = 'amber';
    explanation = 'Applying neural model to video frames.';
  } else if (busyState === 'verifying') {
    label = 'Verifying weights';
    tone = 'amber';
    explanation = 'Checking SHA-256 weight integrity before loading.';
  } else if (busyState === 'failed' || errorDetail) {
    label = 'Failed to load';
    tone = 'red';
    explanation = errorDetail || 'Model failed to initialize. Check runtime compatibility in Settings.';
  } else if (busyState === 'unsupported_runtime') {
    label = 'Unsupported runtime';
    tone = 'red';
    explanation = 'Selected hardware runtime is not supported on this device.';
  } else if (exists === false) {
    label = 'Not installed';
    tone = 'red';
    explanation = 'Weight file was not found on local disk.';
  } else if (loadedInCache) {
    label = 'Ready';
    tone = 'green';
    explanation = 'Weights verified and loaded in memory for inference.';
  }

  return (
    <div
      className="panel-elevated"
      style={{
        padding: '10px 14px',
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        flexWrap: 'wrap',
        gap: 10,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <Cpu size={16} color="var(--text-secondary)" aria-hidden="true" />
        <div>
          <div style={{ fontSize: 13.5, fontWeight: 600, color: 'var(--text-primary)' }}>
            {displayName || modelId}{' '}
            <span className="mono" style={{ color: 'var(--text-secondary)', fontWeight: 400 }}>
              ({modelId})
            </span>
          </div>
          <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>{explanation}</div>
        </div>
      </div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
        {runtimeLabel && <StatusBadge label={runtimeLabel} tone="slate" />}
        {tier && <StatusBadge label={tier.toUpperCase()} tone={tier.toLowerCase() === 'lead' ? 'amber' : 'slate'} />}
        <StatusBadge label={label} tone={tone} />
      </div>
    </div>
  );
};

export const EmptyStatePanel: React.FC<{
  title: string;
  description: string;
  kind?: 'no_footage' | 'empty' | 'insufficient' | 'unavailable';
  actionLabel?: string;
  onAction?: () => void;
}> = ({ title, description, kind = 'empty', actionLabel, onAction }) => {
  const Icon =
    kind === 'no_footage'
      ? Film
      : kind === 'insufficient'
        ? AlertTriangle
        : kind === 'unavailable'
          ? Slash
          : Info;
  const iconColor =
    kind === 'insufficient' || kind === 'unavailable' ? 'var(--status-warning)' : 'var(--text-secondary)';
  return (
    <div
      className="panel"
      style={{
        padding: 24,
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'flex-start',
        gap: 10,
        borderColor: kind === 'insufficient' ? 'var(--status-warning-border)' : 'var(--border-subtle)',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <Icon size={20} color={iconColor} aria-hidden="true" />
        <h2 className="ui-section-title">{title}</h2>
      </div>
      <p style={{ margin: 0, color: 'var(--text-secondary)', fontSize: 14, maxWidth: '68ch' }}>{description}</p>
      {actionLabel && onAction && (
        <button type="button" className="btn btn-primary" onClick={onAction} style={{ marginTop: 4 }}>
          {actionLabel}
        </button>
      )}
    </div>
  );
};

export const ErrorRecoveryCard: React.FC<{
  error: string;
  contextLabel?: string;
  onRetry?: () => void;
  onChooseVideo?: () => void;
  onDismiss?: () => void;
  extraAction?: React.ReactNode;
}> = ({ error, contextLabel = 'Operation', onRetry, onChooseVideo, onDismiss, extraAction }) => {
  const formatted = formatForensicError(error, contextLabel);
  return (
    <div
      className="panel"
      role="alert"
      style={{
        padding: 16,
        borderColor: 'var(--status-error-border)',
        background: 'var(--bg-surface)',
        display: 'flex',
        flexDirection: 'column',
        gap: 12,
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 12 }}>
        <div style={{ display: 'flex', gap: 10, alignItems: 'flex-start' }}>
          <ShieldAlert size={20} color="var(--status-error)" style={{ marginTop: 2, flexShrink: 0 }} aria-hidden="true" />
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            <div style={{ fontSize: 15, fontWeight: 600, color: 'var(--status-error)' }}>
              {formatted.summary}
            </div>
            <div style={{ fontSize: 13.5, color: 'var(--text-primary)' }}>{formatted.unchangedNote}</div>
            <div style={{ fontSize: 13.5, color: 'var(--text-secondary)' }}>Next step: {formatted.recoveryHint}</div>
          </div>
        </div>
        {onDismiss && (
          <button type="button" className="btn btn-sm btn-ghost" onClick={onDismiss} aria-label="Dismiss error message">
            <X size={15} aria-hidden="true" />
          </button>
        )}
      </div>

      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
        {onRetry && (
          <button type="button" className="btn btn-primary" onClick={onRetry}>
            Retry
          </button>
        )}
        {onChooseVideo && (
          <button type="button" className="btn" onClick={onChooseVideo}>
            Choose Another Video
          </button>
        )}
        {extraAction}
      </div>

      <CollapsibleSection title="Show Technical Error Details">
        <JsonViewer data={formatted.technicalDetails} maxHeight={180} />
      </CollapsibleSection>
    </div>
  );
};

export const TemplateDialog: React.FC<{
  open: boolean;
  title: string;
  onClose: () => void;
  children: React.ReactNode;
}> = ({ open, title, onClose, children }) => {
  const panelRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    panelRef.current?.focus();
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={title}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 200,
        background: 'rgba(10, 10, 10, 0.78)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 20,
      }}
    >
      <div
        ref={panelRef}
        tabIndex={-1}
        className="panel"
        style={{
          width: '100%',
          maxWidth: 720,
          maxHeight: '85vh',
          display: 'flex',
          flexDirection: 'column',
          overflow: 'hidden',
        }}
      >
        <div
          style={{
            padding: '14px 18px',
            borderBottom: '1px solid var(--border-subtle)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            background: 'var(--bg-nav)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <HelpCircle size={17} color="var(--text-secondary)" aria-hidden="true" />
            <h2 className="ui-section-title">{title}</h2>
          </div>
          <button type="button" className="btn btn-sm" onClick={onClose} aria-label={`Close ${title}`}>
            <X size={15} aria-hidden="true" /> Close
          </button>
        </div>
        <div style={{ padding: 20, overflowY: 'auto' }}>{children}</div>
      </div>
    </div>
  );
};
