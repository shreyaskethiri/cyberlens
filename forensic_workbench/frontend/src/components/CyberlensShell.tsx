import React, { useMemo } from 'react';
import {
  Activity,
  BarChart3,
  Briefcase,
  Camera,
  FileText,
  FolderOpen,
  Settings,
  X,
} from 'lucide-react';
import { useWorkbenchStore } from '../state/WorkbenchStoreContext';

const NAV_ITEMS: Array<{
  id: 'analysis' | 'cases' | 'history' | 'multicam' | 'reports' | 'settings';
  label: string;
  icon: React.ReactNode;
}> = [
  { id: 'analysis', label: 'Analysis', icon: <Activity size={15} /> },
  { id: 'cases', label: 'Cases', icon: <FolderOpen size={15} /> },
  { id: 'history', label: 'History', icon: <Briefcase size={15} /> },
  { id: 'multicam', label: 'Multi-Camera', icon: <Camera size={15} /> },
  { id: 'reports', label: 'Reports', icon: <FileText size={15} /> },
  { id: 'settings', label: 'Settings', icon: <Settings size={15} /> },
];

export const CyberlensTopBar: React.FC = () => {
  const {
    activeSession,
    activeEvidence,
    guidedModeActive,
    setGuidedModeActive,
    operatingMode,
    setOperatingMode,
    activeNav,
    setActiveNav,
  } = useWorkbenchStore();

  return (
    <header
      style={{
        height: 44,
        minHeight: 44,
        background: 'var(--bg-nav)',
        borderBottom: '1px solid var(--border-subtle)',
        padding: '0 16px',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: 12,
        flexShrink: 0,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 14, minWidth: 0 }}>
        <span style={{ fontWeight: 700, fontSize: 13.5, letterSpacing: '0.06em', color: 'var(--text-primary)' }}>
          CYBERLENS
        </span>
        <div className="wb-seg-group" role="group" aria-label="Operating mode">
          <button
            type="button"
            className={`wb-seg-btn ${operatingMode === 'automatic' ? 'active' : ''}`}
            aria-pressed={operatingMode === 'automatic'}
            onClick={() => {
              setOperatingMode('automatic');
              setGuidedModeActive(true);
              if (activeNav !== 'analysis') setActiveNav('analysis');
            }}
          >
            Automatic
          </button>
          <button
            type="button"
            className={`wb-seg-btn ${operatingMode === 'manual' ? 'active' : ''}`}
            aria-pressed={operatingMode === 'manual'}
            onClick={() => {
              setOperatingMode('manual');
              setGuidedModeActive(true);
              if (activeNav !== 'analysis') setActiveNav('analysis');
            }}
          >
            Manual
          </button>
        </div>
        <span style={{ color: 'var(--border-strong)' }}>/</span>
        <span
          style={{
            fontSize: 12.5,
            color: 'var(--text-secondary)',
            whiteSpace: 'nowrap',
            overflow: 'hidden',
            textOverflow: 'ellipsis',
            maxWidth: 380,
          }}
        >
          PS-09 · {activeSession?.session_name || 'Local case'}
          {activeEvidence ? ` · ${activeEvidence.filename}` : ''}
        </span>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexShrink: 0 }}>
        {!guidedModeActive && (
          <button
            type="button"
            className="btn btn-xs"
            onClick={() => setGuidedModeActive(true)}
          >
            Return to Analysis Flow
          </button>
        )}
        <span
          style={{
            fontSize: 11.5,
            color: 'var(--text-secondary)',
            padding: '2px 9px',
            borderRadius: 999,
            border: '1px solid var(--border-subtle)',
            background: 'var(--bg-surface)',
          }}
        >
          Original read-only
        </span>
      </div>
    </header>
  );
};

export const CyberlensLeftNav: React.FC = () => {
  const { activeNav, setActiveNav, setGuidedModeActive, jobs, results } = useWorkbenchStore();
  const activeCount = useMemo(
    () => jobs.filter((j) => ['QUEUED', 'PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status)).length,
    [jobs],
  );

  return (
    <aside
      aria-label="Primary sections"
      style={{
        width: 184,
        minWidth: 184,
        background: 'var(--bg-nav)',
        borderRight: '1px solid var(--border-subtle)',
        padding: '12px 10px',
        display: 'flex',
        flexDirection: 'column',
        gap: 4,
        flexShrink: 0,
      }}
    >
      {NAV_ITEMS.map((item) => {
        const isActive = activeNav === item.id;
        return (
          <button
            key={item.id}
            type="button"
            aria-current={isActive ? 'page' : undefined}
            className={`wb-sidebar-item ${isActive ? 'active' : ''}`}
            onClick={() => {
              setGuidedModeActive(true);
              setActiveNav(item.id);
            }}
          >
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 9 }}>
              {item.icon}
              <span>{item.label}</span>
            </span>
            {item.id === 'history' && (activeCount > 0 || results.length > 0) && (
              <span
                className="mono"
                style={{
                  fontSize: 11,
                  color: activeCount > 0 ? 'var(--status-warning)' : 'var(--text-muted)',
                }}
              >
                {activeCount > 0 ? activeCount : results.length}
              </span>
            )}
          </button>
        );
      })}
    </aside>
  );
};

export const CyberlensBottomBar: React.FC = () => {
  const { jobs, context, updateContextPatch, cancelBackendJob } = useWorkbenchStore();
  const activeJob = useMemo(
    () => jobs.find((j) => ['PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status)) || jobs.find((j) => j.status === 'QUEUED') || null,
    [jobs],
  );

  return (
    <footer
      style={{
        height: 28,
        minHeight: 28,
        background: 'var(--bg-nav)',
        borderTop: '1px solid var(--border-subtle)',
        padding: '0 14px',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        fontSize: 12,
        color: 'var(--text-secondary)',
        flexShrink: 0,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
        {activeJob ? (
          <>
            <span style={{ width: 7, height: 7, borderRadius: '50%', background: 'var(--status-warning)', flexShrink: 0 }} />
            <span style={{ color: 'var(--text-primary)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
              Running · {activeJob.stage || activeJob.display_name} (~{Math.round(activeJob.progress_pct || 0)}% estimated)
            </span>
            <button
              type="button"
              onClick={() => cancelBackendJob(activeJob.job_id)}
              style={{
                background: 'transparent',
                border: '1px solid var(--border-subtle)',
                borderRadius: 4,
                color: 'var(--status-error)',
                fontSize: 11,
                padding: '1px 6px',
                cursor: 'pointer',
                display: 'inline-flex',
                alignItems: 'center',
                gap: 3,
              }}
            >
              <X size={10} /> Cancel
            </button>
          </>
        ) : (
          <>
            <span style={{ width: 7, height: 7, borderRadius: '50%', background: 'var(--status-success)', flexShrink: 0 }} />
            <span>Local worker ready</span>
          </>
        )}
      </div>

      <button
        type="button"
        onClick={() => updateContextPatch({ bottom_panel_open: !context.bottom_panel_open })}
        style={{
          background: 'transparent',
          border: 'none',
          color: context.bottom_panel_open ? 'var(--accent)' : 'var(--text-secondary)',
          fontSize: 12,
          fontWeight: 500,
          cursor: 'pointer',
          display: 'inline-flex',
          alignItems: 'center',
          gap: 5,
        }}
      >
        <BarChart3 size={12} />
        <span>Jobs</span>
      </button>
    </footer>
  );
};
