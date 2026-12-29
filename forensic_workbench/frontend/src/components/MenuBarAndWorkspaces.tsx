import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  ChevronDown,
  FolderSearch,
  GitCompare,
  HelpCircle,
  Layers,
  PanelBottomClose,
  PanelBottomOpen,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightClose,
  PanelRightOpen,
  ShieldCheck,
  SlidersHorizontal,
} from 'lucide-react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { useWorkbenchStore } from '../state/WorkbenchStoreContext';
import { AnalyzeToolId, IntegrityToolId, RestoreToolId, WorkspaceId } from '../types';
import { StatusBadge } from './ForensicBadges';

type MenuKey = 'file' | 'edit' | 'view' | 'tools' | 'window' | 'help' | null;

const WORKSPACES: Array<{ id: WorkspaceId; label: string; icon: React.ReactNode }> = [
  { id: 'evidence', label: 'Evidence', icon: <FolderSearch size={14} aria-hidden="true" /> },
  { id: 'restore', label: 'Restore', icon: <SlidersHorizontal size={14} aria-hidden="true" /> },
  { id: 'analyze', label: 'Analyze', icon: <Activity size={14} aria-hidden="true" /> },
  { id: 'compare', label: 'Compare', icon: <GitCompare size={14} aria-hidden="true" /> },
  { id: 'integrity', label: 'Integrity', icon: <ShieldCheck size={14} aria-hidden="true" /> },
];

const RESTORE_TOOLS: Array<{ id: RestoreToolId; label: string; op: string }> = [
  { id: 'stabilize', label: 'Stabilize', op: 'm4_full_video' },
  { id: 'visibility', label: 'Improve Visibility', op: 'm5_video' },
  { id: 'details', label: 'Enhance Details', op: 'm6_video' },
  { id: 'recipes', label: 'Recipes', op: 'm3_single' },
  { id: 'workflows', label: 'Workflows', op: 'workflow_run' },
];

const ANALYZE_TOOLS: Array<{ id: AnalyzeToolId; label: string; op: string }> = [
  { id: 'm7', label: 'Detect & Track', op: 'm7_analyze' },
  { id: 'm8', label: 'Read Number Plate', op: 'm8_alpr' },
  { id: 'm9', label: 'Facial Region', op: 'm9_restore' },
  { id: 'm10', label: 'Multi-Camera', op: 'm10_correlate' },
];

const INTEGRITY_TOOLS: Array<{ id: IntegrityToolId; label: string }> = [
  { id: 'm1', label: 'Format Check' },
  { id: 'm2', label: 'Custody & Integrity' },
  { id: 'validation', label: 'Validation & Reports' },
  { id: 'models', label: 'Models & Diagnostics' },
];

export const MenuBarAndWorkspaces: React.FC<{
  onOpenImportModal: () => void;
  onOpenHelp: () => void;
  onOpenNewCase: () => void;
  onExportSnapshot?: () => void;
}> = ({ onOpenImportModal, onOpenHelp, onOpenNewCase, onExportSnapshot }) => {
  const { notify } = useWorkbenchFeedback();
  const {
    activeSession,
    activeEvidence,
    context,
    jobs,
    canUndoOpConfig,
    statusSummary,
    setWorkspace,
    setRestoreTab,
    setAnalyzeTab,
    setIntegrityTab,
    updateContextPatch,
    updatePreferencesPatch,
    undoOperationConfig,
    resetOperationConfig,
    setRoi,
    setDerivedInputForActiveEvidence,
    refreshAll,
  } = useWorkbenchStore();

  const [openMenu, setOpenMenu] = useState<MenuKey>(null);
  const barRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      if (barRef.current && !barRef.current.contains(e.target as Node)) {
        setOpenMenu(null);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpenMenu(null);
    };
    window.addEventListener('mousedown', onDown);
    window.addEventListener('click', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('click', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, []);

  const runningCount = jobs.filter((j) => ['PREPARING', 'PROCESSING', 'FINALIZING'].includes(j.status)).length;
  const queuedCount = jobs.filter((j) => j.status === 'QUEUED').length;

  const selectedDerivedInputId = activeEvidence
    ? context.selected_input_artifact_by_evidence[activeEvidence.evidence_id] || null
    : null;
  const selectedDerivedObj =
    selectedDerivedInputId && statusSummary
      ? statusSummary.derived_inputs.find((d) => d.result_id === selectedDerivedInputId) || null
      : null;

  const menuItems: Record<Exclude<MenuKey, null>, Array<{ id: string; label: string; shortcut?: string; disabled?: boolean; sep?: boolean; onClick?: () => void }>> = {
    file: [
      { id: 'import', label: 'Import Video...', shortcut: 'Ctrl+O', onClick: () => { setWorkspace('evidence'); onOpenImportModal(); } },
      { id: 'new_case', label: 'New Investigation Case...', onClick: onOpenNewCase },
      { id: 'synth', label: 'Generate Synthetic Test Clip', onClick: async () => {
        let sid = activeSession?.session_id;
        if (!sid) {
          const s = await workbenchApi.createSession('Case Workbench', 'Lab Demo');
          sid = s.session_id;
        }
        await workbenchApi.generateSynthetic(sid!, 'shake_grid', 24, 25);
        await refreshAll();
        setWorkspace('evidence');
        notify('Generated 24-frame synthetic H.264 clip.', 'success');
      }},
      { id: 'sep1', label: '', sep: true },
      { id: 'snap', label: 'Export Frame Snapshot PNG', disabled: !activeEvidence, onClick: () => onExportSnapshot?.() },
    ],
    edit: [
      { id: 'undo', label: 'Undo Last Parameter Edit', disabled: !canUndoOpConfig, onClick: undoOperationConfig },
      { id: 'reset_op', label: 'Reset Active Tool Defaults', onClick: () => resetOperationConfig() },
      { id: 'sep2', label: '', sep: true },
      { id: 'clear_roi', label: 'Clear Active ROI Selection', disabled: !context.roi, onClick: () => setRoi(null) },
      { id: 'reset_inp', label: 'Use Original Footage as Input', disabled: !selectedDerivedInputId, onClick: () => setDerivedInputForActiveEvidence(null) },
    ],
    view: [
      { id: 'tl', label: `${context.left_panel_open ? 'Hide' : 'Show'} Case Media & Results Explorer`, onClick: () => updateContextPatch({ left_panel_open: !context.left_panel_open }) },
      { id: 'tr', label: `${context.right_panel_open ? 'Hide' : 'Show'} Operation Inspector`, onClick: () => updateContextPatch({ right_panel_open: !context.right_panel_open }) },
      { id: 'tt', label: `${context.timeline_open ? 'Hide' : 'Show'} Shared Timeline`, onClick: () => updateContextPatch({ timeline_open: !context.timeline_open }) },
      { id: 'tb', label: `${context.bottom_panel_open ? 'Hide' : 'Show'} Processing Centre`, onClick: () => updateContextPatch({ bottom_panel_open: !context.bottom_panel_open }) },
      { id: 'sep3', label: '', sep: true },
      { id: 'reset_layout', label: 'Reset Default Panel Layout', onClick: () => {
        updateContextPatch({ left_panel_open: true, right_panel_open: true, timeline_open: true, bottom_panel_open: false });
        updatePreferencesPatch({ left_panel_width: 268, right_panel_width: 368, bottom_panel_height: 230, timeline_height: 118 });
        notify('Restored default workbench layout.', 'neutral');
      }},
    ],
    tools: [
      { id: 'models', label: 'Inspect Models & Checksums', onClick: () => { setWorkspace('integrity'); setIntegrityTab('models'); } },
      { id: 'unload', label: 'Unload Idle AI Model Caches', onClick: async () => {
        const res = await workbenchApi.modelsUnload();
        if (res.deferred_active_modules && Object.keys(res.deferred_active_modules).length > 0) {
          notify(`Protected active models in use: ${Object.keys(res.deferred_active_modules).join(', ')}`, 'warning');
        } else {
          notify('Cleared idle AI model caches cleanly.', 'success');
        }
      }},
      { id: 'pres', label: 'Verify Core Preservation Status', onClick: async () => {
        const r = await workbenchApi.preservation();
        notify(r.intact ? `Core intact (${r.checked_count} protected files verified).` : 'Preservation check flagged changes!', r.intact ? 'success' : 'error');
      }},
    ],
    window: [
      { id: 'w_ev', label: 'Evidence Workspace', shortcut: 'Alt+1', onClick: () => setWorkspace('evidence') },
      { id: 'w_re', label: 'Restore Workspace', shortcut: 'Alt+2', onClick: () => setWorkspace('restore') },
      { id: 'w_an', label: 'Analyze Workspace', shortcut: 'Alt+3', onClick: () => setWorkspace('analyze') },
      { id: 'w_co', label: 'Compare Workspace', shortcut: 'Alt+4', onClick: () => setWorkspace('compare') },
      { id: 'w_in', label: 'Integrity & Audits', shortcut: 'Alt+5', onClick: () => setWorkspace('integrity') },
    ],
    help: [
      { id: 'guide', label: 'Investigator Guide & Shortcuts', shortcut: '?', onClick: onOpenHelp },
      { id: 'scope', label: 'Verification Reports & Specs', onClick: () => { setWorkspace('integrity'); setIntegrityTab('validation'); } },
    ],
  };

  return (
    <div ref={barRef} style={{ flexShrink: 0 }}>
      {/* Top Application Menu Bar (34px) */}
      <div className="wb-menubar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
          <span style={{ fontWeight: 700, fontSize: 13.5, letterSpacing: '0.02em', color: 'var(--text-primary)', padding: '0 8px 0 2px', display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <Layers size={14} aria-hidden="true" />
            PS-09
          </span>

          {(['file', 'edit', 'view', 'tools', 'window', 'help'] as Array<Exclude<MenuKey, null>>).map((key) => (
            <div key={key} style={{ position: 'relative' }}>
              <button
                type="button"
                className="wb-menu-trigger"
                aria-expanded={openMenu === key}
                onClick={() => setOpenMenu((cur) => (cur === key ? null : key))}
              >
                {key.charAt(0).toUpperCase() + key.slice(1)}
              </button>
              {openMenu === key && (
                <div className="wb-menu-dropdown" role="menu">
                  {menuItems[key].map((item) =>
                    item.sep ? (
                      <div key={item.id} className="wb-menu-sep" />
                    ) : (
                      <button
                        key={item.id}
                        type="button"
                        role="menuitem"
                        className="wb-menu-item"
                        disabled={item.disabled}
                        onClick={() => {
                          item.onClick?.();
                          setOpenMenu(null);
                        }}
                      >
                        <span>{item.label}</span>
                        {item.shortcut && <span className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>{item.shortcut}</span>}
                      </button>
                    ),
                  )}
                </div>
              )}
            </div>
          ))}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          {activeEvidence ? (
            <span className="mono" style={{ fontSize: 12, color: 'var(--text-secondary)', maxWidth: 300, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {activeSession?.case_label || activeSession?.session_name || 'Case'} · {activeEvidence.filename} ({activeEvidence.nb_frames || '?'}f)
            </span>
          ) : (
            <span style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>No footage loaded</span>
          )}
          <StatusBadge label="Originals Read-Only" tone="slate" />
        </div>
      </div>

      {/* Primary Task Workspace Bar (40px) */}
      <div className="wb-wsbar" role="navigation" aria-label="Primary workspaces">
        <div className="wb-ws-tabs">
          {WORKSPACES.map((ws) => {
            const active = context.active_workspace === ws.id;
            return (
              <button
                key={ws.id}
                type="button"
                data-workspace={ws.id}
                className={`wb-ws-tab ${active ? 'active' : ''}`}
                aria-current={active ? 'page' : undefined}
                onClick={() => setWorkspace(ws.id)}
              >
                {ws.icon}
                <span>{ws.label}</span>
              </button>
            );
          })}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <button
            type="button"
            className="btn btn-xs"
            title="Toggle Case Media Explorer"
            aria-label="Toggle Case Media Explorer"
            onClick={() => updateContextPatch({ left_panel_open: !context.left_panel_open })}
          >
            {context.left_panel_open ? <PanelLeftClose size={13} /> : <PanelLeftOpen size={13} />}
          </button>
          <button
            type="button"
            className="btn btn-xs"
            title="Toggle Operation Inspector"
            aria-label="Toggle Operation Inspector"
            onClick={() => updateContextPatch({ right_panel_open: !context.right_panel_open })}
          >
            {context.right_panel_open ? <PanelRightClose size={13} /> : <PanelRightOpen size={13} />}
          </button>
          <button
            type="button"
            className="btn btn-xs"
            title="Toggle Processing Centre"
            aria-label="Toggle Processing Centre"
            onClick={() => updateContextPatch({ bottom_panel_open: !context.bottom_panel_open })}
          >
            {context.bottom_panel_open ? <PanelBottomClose size={13} /> : <PanelBottomOpen size={13} />}
            <span>Jobs{runningCount + queuedCount > 0 ? ` (${runningCount + queuedCount})` : ''}</span>
          </button>
          <button type="button" className="btn btn-xs" onClick={onOpenHelp} title="Help & Keyboard Shortcuts (?)">
            <HelpCircle size={13} />
          </button>
        </div>
      </div>

      {/* Contextual Sub-Toolbar (Only when workspace has sub-modes) */}
      {(context.active_workspace === 'restore' || context.active_workspace === 'analyze' || context.active_workspace === 'integrity') && (
        <div className="wb-subbar">
          <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
            {context.active_workspace === 'restore' &&
              RESTORE_TOOLS.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  data-tool={t.id}
                  className={`wb-subtab ${context.active_restore_tab === t.id ? 'active' : ''}`}
                  onClick={() => setRestoreTab(t.id)}
                >
                  {t.label}
                </button>
              ))}
            {context.active_workspace === 'analyze' &&
              ANALYZE_TOOLS.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  data-tool={t.id}
                  className={`wb-subtab ${context.active_analyze_tab === t.id ? 'active' : ''}`}
                  onClick={() => setAnalyzeTab(t.id)}
                >
                  {t.label}
                </button>
              ))}
            {context.active_workspace === 'integrity' &&
              INTEGRITY_TOOLS.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  data-tool={t.id}
                  className={`wb-subtab ${context.active_integrity_tab === t.id ? 'active' : ''}`}
                  onClick={() => setIntegrityTab(t.id)}
                >
                  {t.label}
                </button>
              ))}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            {activeEvidence && (context.active_workspace === 'restore' || context.active_workspace === 'analyze') && (
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12 }}>
                <span style={{ color: 'var(--text-muted)' }}>Input:</span>
                <span className="badge badge-slate" style={{ padding: '1px 7px', fontSize: 11.5 }}>
                  {selectedDerivedObj ? `${selectedDerivedObj.module} ${selectedDerivedObj.version_label}` : 'Original Recording'}
                </span>
                {selectedDerivedObj && (
                  <button
                    type="button"
                    className="btn btn-xs"
                    onClick={() => setDerivedInputForActiveEvidence(null)}
                    title="Revert pipeline input back to original unedited video"
                  >
                    Use Original
                  </button>
                )}
              </div>
            )}
            {context.active_analyze_tab === 'm9' && context.active_workspace === 'analyze' && (
              <StatusBadge label="Biometrics OFF" tone="slate" />
            )}
            {context.active_analyze_tab === 'm10' && context.active_workspace === 'analyze' && (
              <StatusBadge label="Vehicle-Only Re-ID · Person Biometrics Disabled" tone="slate" />
            )}
          </div>
        </div>
      )}
    </div>
  );
};
