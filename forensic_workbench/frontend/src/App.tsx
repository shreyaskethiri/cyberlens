import React, { useEffect, useState } from 'react';
import { X } from 'lucide-react';
import { workbenchApi } from './api';
import { CaseMediaExplorer } from './components/CaseMediaExplorer';
import { ContextMenu, ContextMenuState } from './components/ContextMenu';
import { ContextualInspector } from './components/ContextualInspector';
import { CyberlensAnalysisView } from './components/CyberlensAnalysisView';
import {
  CyberlensCasesView,
  CyberlensHistoryView,
  CyberlensReportsView,
  CyberlensSettingsView,
} from './components/CyberlensSecondaryViews';
import {
  CyberlensBottomBar,
  CyberlensLeftNav,
  CyberlensTopBar,
} from './components/CyberlensShell';
import { EvidenceWorkspaceCenter, IntegrityWorkspaceCenter } from './components/EvidenceAndIntegrityViews';
import { MultiCameraWorkspaceView } from './components/MultiCameraWorkspaceView';
import { ManualWorkspaceView } from './components/ManualWorkspaceView';
import { TemplateDialog } from './components/FeedbackPrimitives';
import { StatusBadge } from './components/ForensicBadges';
import { MenuBarAndWorkspaces } from './components/MenuBarAndWorkspaces';
import { ProcessingCentreDrawer } from './components/ProcessingCentreDrawer';
import { SharedViewerAndTimeline } from './components/SharedViewerAndTimeline';
import { WorkbenchFeedbackProvider, useWorkbenchFeedback } from './state/FeedbackContext';
import { useWorkbenchStore, WorkbenchStoreProvider } from './state/WorkbenchStoreContext';
import { ContextMenuItem } from './types';

const WorkbenchProLayout: React.FC = () => {
  const { toasts, dismissToast, notify } = useWorkbenchFeedback();
  const {
    activeSession,
    activeEvidence,
    context,
    preferences,
    viewerTarget,
    guidedModeActive,
    activeNav,
    operatingMode,
    setGuidedModeActive,
    setWorkspace,
    updatePreferencesPatch,
    refreshAll,
  } = useWorkbenchStore();

  const [ctxMenu, setCtxMenu] = useState<ContextMenuState | null>(null);
  const [showImportStrip, setShowImportStrip] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const [newCaseModalOpen, setNewCaseModalOpen] = useState(false);
  const [newCaseTitle, setNewCaseTitle] = useState('');
  const [helpQuery, setHelpQuery] = useState('');
  const [resizingSide, setResizingSide] = useState<'left' | 'right' | 'bottom' | null>(null);

  const openContextMenu = (x: number, y: number, title: string, items: ContextMenuItem[]) => {
    setCtxMenu({ x, y, title, items });
  };

  // Smooth mouse drag resizing for Left Explorer, Right Inspector, and Bottom Processing Centre
  useEffect(() => {
    if (!resizingSide) return;
    const onMove = (e: MouseEvent) => {
      if (resizingSide === 'left') {
        const w = Math.max(210, Math.min(420, e.clientX));
        updatePreferencesPatch({ left_panel_width: w });
      } else if (resizingSide === 'right') {
        const w = Math.max(270, Math.min(480, window.innerWidth - e.clientX));
        updatePreferencesPatch({ right_panel_width: w });
      } else if (resizingSide === 'bottom') {
        const h = Math.max(140, Math.min(440, window.innerHeight - e.clientY - 30));
        updatePreferencesPatch({ bottom_panel_height: h });
      }
    };
    const onUp = () => setResizingSide(null);
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [resizingSide, updatePreferencesPatch]);

  // Global keyboard workspace & Help shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === '?' || (e.shiftKey && e.key === '/')) {
        e.preventDefault();
        setHelpOpen((o) => !o);
      } else if (e.altKey && e.key === '1') {
        e.preventDefault();
        setWorkspace('evidence');
      } else if (e.altKey && e.key === '2') {
        e.preventDefault();
        setWorkspace('restore');
      } else if (e.altKey && e.key === '3') {
        e.preventDefault();
        setWorkspace('analyze');
      } else if (e.altKey && e.key === '4') {
        e.preventDefault();
        setWorkspace('compare');
      } else if (e.altKey && e.key === '5') {
        e.preventDefault();
        setWorkspace('integrity');
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [setWorkspace]);

  const handleExportSnapshot = async () => {
    if (!activeSession || !activeEvidence) return;
    try {
      const srcUrl =
        viewerTarget.result?.primary_image_url ||
        (await workbenchApi.extractFrame(activeSession.session_id, activeEvidence.evidence_id, context.current_frame || 0)).url;
      const out = await workbenchApi.exportSnapshot(
        activeSession.session_id,
        activeEvidence.evidence_id,
        srcUrl,
        'workbench_snapshot',
        context.current_frame || 0,
      );
      notify(`Saved labeled snapshot ${out.filename}`, 'success');
      await refreshAll();
    } catch (e: any) {
      notify(e.message, 'error');
    }
  };

  const helpEntries = [
    { topic: '1. Workspaces & Dock Layout', body: 'Switch between Evidence, Restore, Analyze, Compare, and Integrity. Drag panel dividers to resize Left Explorer, Right Inspector, and Bottom Processing Centre.' },
    { topic: '2. Result Reuse & Versioning', body: 'Matching configurations show "Already processed" with View/Compare/Use-as-Input/Reprocess options instead of recomputing unnecessarily. Parameter edits preserve prior versions (v1, v2).' },
    { topic: '3. Persistent Background Processing', body: 'Video and AI jobs continue on the backend across navigation or page reloads. Overall progress is a stage-weighted estimate; available frame counts are reported separately.' },
    { topic: '4. Forensic Tier & Biometric Locks', body: 'LEAD AI operations are disclosed and watermarked as investigative leads only. Cross-camera tracking and facial biometric matching remain strictly disabled.' },
    { topic: '5. Keyboard Shortcuts', body: 'Alt+1..5: Switch Workspaces · [ / ] or Arrows: Step Frame · Space: Play/Pause · + / -: Zoom · 0: Reset Zoom · Right-Click: Contextual Actions · ?: Help.' },
  ].filter(
    (h) =>
      !helpQuery.trim() ||
      h.topic.toLowerCase().includes(helpQuery.toLowerCase()) ||
      h.body.toLowerCase().includes(helpQuery.toLowerCase()),
  );

  const [dragOverlay, setDragOverlay] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const dragDepthRef = React.useRef(0);
  const handleWindowFileDropRef = React.useRef<(files: FileList | null) => void>(() => {});

  const handleWindowFileDrop = async (files: FileList | null) => {
    const list = files ? Array.from(files) : [];
    if (!list.length) return;
    try {
      let sid = activeSession?.session_id;
      if (!sid) {
        const created = await workbenchApi.createSession('Case 001', 'Investigation Case');
        sid = created.session_id;
      }
      for (let i = 0; i < list.length; i++) {
        const f = list[i];
        setUploadStatus(`Uploading ${f.name} (${i + 1}/${list.length}) — 0%`);
        await workbenchApi.uploadVideo(sid!, f, (pct) => {
          setUploadStatus(
            pct < 99
              ? `Uploading ${f.name} (${i + 1}/${list.length}) — ${pct}%`
              : `Preparing viewing proxy for ${f.name}...`,
          );
        });
      }
      await refreshAll();
      notify(
        list.length === 1 ? `Uploaded ${list[0].name} into case.` : `Uploaded ${list.length} files into case.`,
        'success',
      );
    } catch (err: any) {
      notify(err?.message || 'Drop upload failed', 'error');
    } finally {
      setUploadStatus(null);
    }
  };
  handleWindowFileDropRef.current = handleWindowFileDrop;

  useEffect(() => {
    const hasFiles = (e: DragEvent) => Array.from(e.dataTransfer?.types || []).includes('Files');
    const clearDrag = () => {
      dragDepthRef.current = 0;
      setDragOverlay(false);
    };
    const onDragEnter = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepthRef.current += 1;
      setDragOverlay(true);
    };
    const onDragOver = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
    };
    const onDragLeave = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
      if (dragDepthRef.current === 0 || (e.clientX <= 0 && e.clientY <= 0)) {
        clearDrag();
      }
    };
    const onDrop = (e: DragEvent) => {
      if (!hasFiles(e) && !(e.dataTransfer?.files?.length)) {
        clearDrag();
        return;
      }
      e.preventDefault();
      clearDrag();
      if (e.dataTransfer?.files?.length) {
        handleWindowFileDropRef.current(e.dataTransfer.files);
      }
    };
    window.addEventListener('dragenter', onDragEnter);
    window.addEventListener('dragover', onDragOver);
    window.addEventListener('dragleave', onDragLeave);
    window.addEventListener('drop', onDrop);
    window.addEventListener('dragend', clearDrag);
    window.addEventListener('blur', clearDrag);
    return () => {
      window.removeEventListener('dragenter', onDragEnter);
      window.removeEventListener('dragover', onDragOver);
      window.removeEventListener('dragleave', onDragLeave);
      window.removeEventListener('drop', onDrop);
      window.removeEventListener('dragend', clearDrag);
      window.removeEventListener('blur', clearDrag);
    };
  }, []);

  return (
    <div className="wb-shell">
      {dragOverlay && (
        <div
          onClick={() => { dragDepthRef.current = 0; setDragOverlay(false); }}
          style={{
            position: 'fixed',
            inset: 10,
            zIndex: 1200,
            pointerEvents: 'none',
            border: '2px dashed var(--text-primary)',
            borderRadius: 8,
            background: 'rgba(20, 20, 20, 0.72)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            fontSize: 15,
            fontWeight: 600,
            color: 'var(--text-primary)',
          }}
        >
          Drop video or image files anywhere to import into active case
        </div>
      )}
      {uploadStatus && (
        <div
          style={{
            position: 'fixed',
            bottom: 48,
            left: '50%',
            transform: 'translateX(-50%)',
            zIndex: 1150,
            background: 'var(--bg-elevated)',
            border: '1px solid var(--border-strong)',
            borderRadius: 6,
            padding: '8px 14px',
            fontSize: 12.5,
            fontWeight: 500,
            color: 'var(--text-primary)',
            boxShadow: '0 8px 24px rgba(0,0,0,0.45)',
          }}
        >
          {uploadStatus}
        </div>
      )}
      <a className="skip-link" href="#main-workbench">Skip to workbench canvas</a>

      {guidedModeActive ? (
        <>
          <CyberlensTopBar />
          <div className="wb-dock-body">
            <CyberlensLeftNav />
            <main id="main-workbench" className="wb-center-col" style={{ flexDirection: 'row' }}>
              {activeNav === 'analysis' && operatingMode === 'manual' && (
                <ManualWorkspaceView onOpenContextMenu={openContextMenu} />
              )}
              {activeNav === 'analysis' && operatingMode === 'automatic' && (
                <CyberlensAnalysisView onOpenContextMenu={openContextMenu} />
              )}
              {activeNav === 'cases' && <CyberlensCasesView />}
              {activeNav === 'history' && <CyberlensHistoryView />}
              {activeNav === 'multicam' && <MultiCameraWorkspaceView />}
              {activeNav === 'reports' && <CyberlensReportsView />}
              {activeNav === 'settings' && <CyberlensSettingsView />}
            </main>
          </div>
          {context.bottom_panel_open && (
            <>
              <div
                className="wb-resizer-h"
                role="separator"
                aria-orientation="horizontal"
                aria-label="Resize processing centre"
                onMouseDown={() => setResizingSide('bottom')}
              />
              <ProcessingCentreDrawer height={preferences.bottom_panel_height || 220} hideStatusBar />
            </>
          )}
          <CyberlensBottomBar />
        </>
      ) : (
        <>
          <div
            style={{
              height: 36,
              background: 'var(--bg-nav)',
              borderBottom: '1px solid var(--border-subtle)',
              padding: '0 14px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexShrink: 0,
            }}
          >
            <span style={{ fontWeight: 700, fontSize: 13 }}>CYBERLENS · Specialist Modules (Advanced)</span>
            <button type="button" className="btn btn-xs btn-primary" onClick={() => setGuidedModeActive(true)}>
              Return to Guided Analysis
            </button>
          </div>

          <MenuBarAndWorkspaces
            onOpenImportModal={() => {
              setWorkspace('evidence');
              setShowImportStrip(true);
            }}
            onOpenHelp={() => setHelpOpen(true)}
            onOpenNewCase={() => setNewCaseModalOpen(true)}
            onExportSnapshot={handleExportSnapshot}
          />

          <div className="wb-dock-body">
            {context.left_panel_open && (
              <>
                <CaseMediaExplorer
                  width={preferences.left_panel_width || 268}
                  onOpenContextMenu={openContextMenu}
                  onOpenImport={() => {
                    setWorkspace('evidence');
                    setShowImportStrip(true);
                  }}
                />
                <div
                  className="wb-resizer-v"
                  role="separator"
                  aria-orientation="vertical"
                  aria-label="Resize left explorer"
                  onMouseDown={() => setResizingSide('left')}
                />
              </>
            )}

            <main id="main-workbench" className="wb-center-col">
              {context.active_workspace === 'evidence' && (
                <EvidenceWorkspaceCenter
                  showImportStrip={showImportStrip}
                  onToggleImportStrip={setShowImportStrip}
                  onOpenContextMenu={openContextMenu}
                />
              )}

              {(context.active_workspace === 'restore' ||
                (context.active_workspace === 'analyze' && context.active_analyze_tab !== 'm10') ||
                context.active_workspace === 'compare') && (
                <SharedViewerAndTimeline
                  onOpenContextMenu={openContextMenu}
                  onImportTrigger={() => {
                    setWorkspace('evidence');
                    setShowImportStrip(true);
                  }}
                />
              )}

              {context.active_workspace === 'analyze' && context.active_analyze_tab === 'm10' && (
                <MultiCameraWorkspaceView />
              )}

              {context.active_workspace === 'integrity' && <IntegrityWorkspaceCenter />}
            </main>

            {context.right_panel_open &&
              context.active_workspace !== 'integrity' &&
              !(context.active_workspace === 'analyze' && context.active_analyze_tab === 'm10') && (
              <>
                <div
                  className="wb-resizer-v"
                  role="separator"
                  aria-orientation="vertical"
                  aria-label="Resize right panel"
                  onMouseDown={() => setResizingSide('right')}
                />
                <ContextualInspector width={preferences.right_panel_width || 368} />
              </>
            )}
          </div>

          {context.bottom_panel_open && (
            <div
              className="wb-resizer-h"
              role="separator"
              aria-orientation="horizontal"
              aria-label="Resize processing centre"
              onMouseDown={() => setResizingSide('bottom')}
            />
          )}
          <ProcessingCentreDrawer height={preferences.bottom_panel_height || 230} />
        </>
      )}

      {/* Right-Click Floating Context Menu */}
      <ContextMenu menu={ctxMenu} onClose={() => setCtxMenu(null)} />

      {/* Toast Stack */}
      {toasts.length > 0 && (
        <div style={{ position: 'fixed', bottom: 44, right: 16, zIndex: 800, display: 'flex', flexDirection: 'column', gap: 6, maxWidth: 380 }}>
          {toasts.map((t) => (
            <div
              key={t.id}
              style={{
                background: 'var(--bg-elevated)',
                border: `1px solid ${t.tone === 'error' ? 'var(--status-error-border)' : t.tone === 'success' ? 'var(--status-success-border)' : t.tone === 'warning' ? 'var(--status-warning-border)' : 'var(--border-strong)'}`,
                padding: '9px 12px',
                borderRadius: 6,
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                gap: 10,
                boxShadow: '0 8px 24px rgba(0,0,0,0.45)',
              }}
            >
              <span style={{ fontSize: 12.5 }}>{t.message}</span>
              <button type="button" onClick={() => dismissToast(t.id)} style={{ background: 'transparent', border: 'none', color: 'var(--text-muted)', cursor: 'pointer' }}>
                <X size={13} />
              </button>
            </div>
          ))}
        </div>
      )}

      {/* Help Modal */}
      <TemplateDialog
        open={helpOpen}
        title="Investigator Guide & Keyboard Shortcuts"
        onClose={() => setHelpOpen(false)}
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>PS-09 Pro Forensic Workbench Architecture</div>
          <input
            aria-label="Search help topics"
            className="input"
            placeholder="Search guidance, result reuse, or shortcuts..."
            value={helpQuery}
            onChange={(e) => setHelpQuery(e.target.value)}
          />
          {helpEntries.map((entry) => (
            <div key={entry.topic} className="panel" style={{ padding: 12 }}>
              <div style={{ fontWeight: 600, fontSize: 13.5, marginBottom: 4 }}>{entry.topic}</div>
              <div style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.5 }}>{entry.body}</div>
            </div>
          ))}
        </div>
      </TemplateDialog>

      {/* New Case Modal */}
      <TemplateDialog
        open={newCaseModalOpen}
        title="Create Investigation Case"
        onClose={() => setNewCaseModalOpen(false)}
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>Creates an isolated session in local workspace storage without altering source footage.</div>
          <input
            className="input"
            placeholder="Case name (e.g. Case 002 — Highway Entry)"
            value={newCaseTitle}
            onChange={(e) => setNewCaseTitle(e.target.value)}
          />
          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
            <StatusBadge label="Read-Only Case Isolation" tone="slate" />
            <button
              type="button"
              className="btn btn-primary"
              disabled={!newCaseTitle.trim()}
              onClick={async () => {
                await workbenchApi.createSession(newCaseTitle.trim(), 'Investigation Case');
                setNewCaseTitle('');
                setNewCaseModalOpen(false);
                await refreshAll();
                notify('Created new investigation case.', 'success');
              }}
            >
              Create Case
            </button>
          </div>
        </div>
      </TemplateDialog>
    </div>
  );
};

export function App() {
  return (
    <WorkbenchFeedbackProvider>
      <WorkbenchStoreProvider>
        <WorkbenchProLayout />
      </WorkbenchStoreProvider>
    </WorkbenchFeedbackProvider>
  );
}

export default App;
