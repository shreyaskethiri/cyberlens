import React, { useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Clock,
  Copy,
  Info,
  XCircle,
} from 'lucide-react';

export function toneClass(status: string, explicitTone?: string): string {
  if (explicitTone === 'green') return 'badge-green';
  if (explicitTone === 'amber') return 'badge-amber';
  if (explicitTone === 'red') return 'badge-red';
  if (explicitTone === 'cyan' || explicitTone === 'slate') return 'badge-slate';
  const s = (status || '').toUpperCase();
  if (
    s === 'PASS' ||
    s === 'SUPPORTED' ||
    s === 'ESTIMATED' ||
    s === 'RELIABLE' ||
    s === 'IDENTICAL' ||
    s === 'HEALTHY' ||
    s === 'READY' ||
    s === 'LOADED' ||
    s === 'COMPLETED' ||
    s === 'COMPLETE'
  ) {
    return 'badge-green';
  }
  if (
    s.includes('NO-GO') ||
    s.includes('FAIL') ||
    s.includes('REJECT') ||
    s.includes('BLOCKED') ||
    s === 'UNRELIABLE' ||
    s === 'ERROR' ||
    s === 'MISSING'
  ) {
    return 'badge-red';
  }
  if (
    s.includes('QUALIFIED') ||
    s.includes('PROCEDURAL') ||
    s.includes('PARTIAL') ||
    s.includes('DEFERRED') ||
    s.includes('SIMULATED') ||
    s.includes('TIMESTAMP') ||
    s.includes('IMPLEMENTED') ||
    s.includes('WARN') ||
    s.includes('LEAD') ||
    s.includes('INSUFFICIENT')
  ) {
    return 'badge-amber';
  }
  return 'badge-slate';
}

function StatusIcon({ cls }: { cls: string }) {
  if (cls === 'badge-green') return <CheckCircle2 size={13} aria-hidden="true" />;
  if (cls === 'badge-amber') return <AlertTriangle size={13} aria-hidden="true" />;
  if (cls === 'badge-red') return <XCircle size={13} aria-hidden="true" />;
  return <Clock size={13} aria-hidden="true" />;
}

export const StatusBadge: React.FC<{ label: string; tone?: string; title?: string }> = ({ label, tone, title }) => {
  const cls = toneClass(label, tone);
  return (
    <span className={`badge ${cls}`} title={title}>
      <StatusIcon cls={cls} />
      <span>{label}</span>
    </span>
  );
};

export const MetricTooltip: React.FC<{ text: string }> = ({ text }) => (
  <span
    title={text}
    aria-label={text}
    tabIndex={0}
    style={{ cursor: 'help', display: 'inline-flex', alignItems: 'center', color: 'var(--text-secondary)' }}
  >
    <Info size={14} aria-hidden="true" />
  </span>
);

export const CopyValueButton: React.FC<{ value: string; label?: string }> = ({ value, label }) => {
  const [copied, setCopied] = useState(false);
  const doCopy = () => {
    navigator.clipboard?.writeText(value).then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    });
  };
  return (
    <button
      type="button"
      className="btn btn-sm"
      onClick={doCopy}
      title={`Copy ${label || 'value'}`}
      aria-label={`Copy ${label || 'value'}`}
    >
      {copied ? <Check size={13} color="var(--status-success)" aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
      {label ? <span>{copied ? 'Copied' : label}</span> : null}
    </button>
  );
};

export const JsonViewer: React.FC<{ data: any; maxHeight?: number }> = ({ data, maxHeight = 280 }) => (
  <pre
    className="mono"
    style={{
      margin: 0,
      padding: 12,
      background: 'var(--bg-app)',
      border: '1px solid var(--border-subtle)',
      borderRadius: 6,
      overflow: 'auto',
      maxHeight,
      fontSize: 12,
      lineHeight: 1.5,
      color: 'var(--text-primary)',
      whiteSpace: 'pre-wrap',
      wordBreak: 'break-word',
    }}
  >
    {typeof data === 'string' ? data : JSON.stringify(data, null, 2)}
  </pre>
);

export const CollapsibleSection: React.FC<{
  title: React.ReactNode;
  badge?: string;
  defaultOpen?: boolean;
  children: React.ReactNode;
}> = ({ title, badge, defaultOpen = false, children }) => {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="panel" style={{ overflow: 'hidden' }}>
      <button
        type="button"
        className="collapsible-header"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
      >
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
          {open ? <ChevronDown size={15} aria-hidden="true" /> : <ChevronRight size={15} aria-hidden="true" />}
          <span>{title}</span>
        </span>
        {badge && <StatusBadge label={badge} tone="slate" />}
      </button>
      {open && (
        <div style={{ padding: '12px 16px 16px 16px', borderTop: '1px solid var(--border-subtle)' }}>
          {children}
        </div>
      )}
    </div>
  );
};

export const StatTile: React.FC<{
  label: string;
  value: string | number;
  sub?: string;
  tone?: 'cyan' | 'green' | 'amber' | 'red' | 'default';
}> = ({ label, value, sub, tone = 'default' }) => {
  const colorMap: Record<string, string> = {
    cyan: 'var(--text-primary)',
    green: 'var(--status-success)',
    amber: 'var(--status-warning)',
    red: 'var(--status-error)',
    default: 'var(--text-primary)',
  };
  return (
    <div className="panel-elevated" style={{ padding: '12px 14px' }}>
      <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginBottom: 4 }}>{label}</div>
      <div className="mono" style={{ fontSize: 14, fontWeight: 600, color: colorMap[tone] || 'var(--text-primary)', overflowWrap: 'anywhere', wordBreak: 'break-word' }}>
        {value}
      </div>
      {sub && <div style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 4 }}>{sub}</div>}
    </div>
  );
};

export interface ChartSeries {
  name: string;
  color: string;
  values: number[];
}

export const SimpleLineChart: React.FC<{
  title: string;
  xLabels?: Array<string | number>;
  series: ChartSeries[];
  height?: number;
}> = ({ title, xLabels, series, height = 160 }) => {
  const width = 600;
  const padL = 48;
  const padR = 16;
  const padT = 18;
  const padB = 24;
  const allVals = series.flatMap((s) => s.values).filter((v) => Number.isFinite(v));
  if (allVals.length === 0) {
    return (
      <div className="panel-elevated" style={{ padding: 14, color: 'var(--text-secondary)' }}>
        {title}: No numerical measurements available.
      </div>
    );
  }
  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);
  const span = maxV - minV || 1;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;
  const count = Math.max(...series.map((s) => s.values.length), 1);

  return (
    <div className="panel-elevated" style={{ padding: 12 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, flexWrap: 'wrap', gap: 8 }}>
        <span style={{ fontSize: 13.5, fontWeight: 600, color: 'var(--text-primary)' }}>{title}</span>
        <div style={{ display: 'flex', gap: 12, fontSize: 12.5 }}>
          {series.map((s) => (
            <span key={s.name} style={{ display: 'inline-flex', alignItems: 'center', gap: 6, color: 'var(--text-secondary)' }}>
              <span style={{ width: 10, height: 3, background: s.color, display: 'inline-block' }} />
              {s.name}
            </span>
          ))}
        </div>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: '100%', height: height, display: 'block', background: 'var(--bg-canvas)', borderRadius: 4, border: '1px solid var(--border-subtle)' }}
        role="img"
        aria-label={title}
      >
        <line x1={padL} y1={padT} x2={padL} y2={height - padB} stroke="#383838" strokeWidth="1" />
        <line x1={padL} y1={height - padB} x2={width - padR} y2={height - padB} stroke="#383838" strokeWidth="1" />
        <text x={6} y={padT + 8} fill="#ADADAD" fontSize="10" fontFamily="IBM Plex Mono, monospace">{maxV.toFixed(2)}</text>
        <text x={6} y={height - padB} fill="#ADADAD" fontSize="10" fontFamily="IBM Plex Mono, monospace">{minV.toFixed(2)}</text>
        <text x={padL} y={height - 6} fill="#ADADAD" fontSize="10" fontFamily="IBM Plex Mono, monospace">{xLabels?.[0] ?? 0}</text>
        <text x={width - padR - 32} y={height - 6} fill="#ADADAD" fontSize="10" fontFamily="IBM Plex Mono, monospace">{xLabels?.[count - 1] ?? count - 1}</text>
        {series.map((s) => {
          const pts = s.values
            .map((v, i) => {
              const x = padL + (count > 1 ? (i / (count - 1)) * innerW : innerW / 2);
              const y = padT + (1 - (v - minV) / span) * innerH;
              return `${x.toFixed(1)},${y.toFixed(1)}`;
            })
            .join(' ');
          return <polyline key={s.name} fill="none" stroke={s.color} strokeWidth="1.75" points={pts} />;
        })}
      </svg>
    </div>
  );
};

export const PaginationControls: React.FC<{
  page: number;
  pageSize: number;
  totalItems: number;
  onPageChange: (nextPage: number) => void;
}> = ({ page, pageSize, totalItems, onPageChange }) => {
  const totalPages = Math.max(1, Math.ceil(totalItems / pageSize));
  if (totalItems <= pageSize) return null;
  const start = page * pageSize + 1;
  const end = Math.min(totalItems, (page + 1) * pageSize);
  return (
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, paddingTop: 10 }}>
      <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
        Showing <span className="mono">{start}–{end}</span> of <span className="mono">{totalItems}</span> rows
      </span>
      <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
        <button
          type="button"
          className="btn btn-sm"
          disabled={page <= 0}
          onClick={() => onPageChange(Math.max(0, page - 1))}
          aria-label="Previous page"
        >
          <ChevronLeft size={14} aria-hidden="true" /> Previous
        </button>
        <span className="mono" style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>
          {page + 1} / {totalPages}
        </span>
        <button
          type="button"
          className="btn btn-sm"
          disabled={page >= totalPages - 1}
          onClick={() => onPageChange(Math.min(totalPages - 1, page + 1))}
          aria-label="Next page"
        >
          Next <ChevronRight size={14} aria-hidden="true" />
        </button>
      </div>
    </div>
  );
};
