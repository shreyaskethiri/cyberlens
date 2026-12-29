import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Bookmark,
  Camera,
  CarFront,
  Compass,
  FolderUp,
  Layers,
  RefreshCw,
  ScanFace,
  Search,
  Sparkles,
  Sun,
  Users,
  Wrench,
} from 'lucide-react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { useWorkbenchStore } from '../state/WorkbenchStoreContext';
import { ContextMenuItem, LineageNode, NormalizedOperationSpec } from '../types';
import { ParameterInspector } from './ParameterInspector';
import { SharedViewerAndTimeline } from './SharedViewerAndTimeline';
import { ChangeFootageModal } from './CyberlensAnalysisView';

interface SavedManualPreset {
  id: string;
  name: string;
  module: string;
  operation: string;
  params: Record<string, any>;
  created_utc: string;
}

const PRESET_STORAGE_KEY = 'cyberlens.manual.presets.v1';

const RACK_TABS: Array<{
  id: 'M4' | 'M5' | 'M6' | 'M7' | 'M8' | 'M9';
  label: string;
  shortLabel: string;
  icon: React.ReactNode;
}> = [
  { id: 'M4', label: 'Geometry (M4)', shortLabel: 'Geometry', icon: <Compass size={13} /> },
  { id: 'M5', label: 'Visibility (M5)', shortLabel: 'Visibility', icon: <Sun size={13} /> },
  { id: 'M6', label: 'Detail (M6)', shortLabel: 'Detail', icon: <Sparkles size={13} /> },
  { id: 'M7', label: 'Objects (M7)', shortLabel: 'Objects', icon: <Users size={13} /> },
  { id: 'M8', label: 'Plates (M8)', shortLabel: 'Plates', icon: <CarFront size={13} /> },
  { id: 'M9', label: 'Faces (M9)', shortLabel: 'Faces', icon: <ScanFace size={13} /> },
];

function defaultsFromSpec(spec: NormalizedOperationSpec): Record<string, any> {
  const out: Record<string, any> = {};
  for (const p of spec.params || []) {
    out[p.name] = p.default_value;
  }
  return out;
}

export const ManualWorkspaceView: React.FC<{
  onOpenContextMenu: (x: number, y: number, title: string, items: ContextMenuItem[]) => void;
}> = ({ onOpenContextMenu }) => {
  const { notify } = useWorkbenchFeedback();
  const {
    activeSession,
    activeEvidence,
    capabilities,
    lineage,
    results,
    context,
    viewerTarget,
    setViewerTarget,
    setDerivedInputForActiveEvidence,
    submitOperation,
    selectResultForDisplay,
    refreshJobsAndResults,
  } = useWorkbenchStore();

  const [rackGroup, setRackGroup] = useState<'M4' | 'M5' | 'M6' | 'M7' | 'M8' | 'M9'>('M5');
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedSpec, setSelectedSpec] = useState<NormalizedOperationSpec | null>(null);
  const [paramsByOp, setParamsByOp] = useState<Record<string, Record<string, any>>>({});
  const [undoByOp, setUndoByOp] = useState<Record<string, Array<Record<string, any>>>>({});
  const [redoByOp, setRedoByOp] = useState<Record<string, Array<Record<string, any>>>>({});
  const [bypassByOp, setBypassByOp] = useState<Record<string, boolean>>({});
  const [scopeMode, setScopeMode] = useState<'single_frame' | 'frame_range' | 'full_video'>('frame_range');
  const [startFrame, setStartFrame] = useState(0);
  const [endFrame, setEndFrame] = useState('24');
  const [manualInputOverride, setManualInputOverride] = useState<string | null | undefined>(undefined);

  const [showLeftRack, setShowLeftRack] = useState(true);
  const [showInspector, setShowInspector] = useState(true);
  const [showChainStrip, setShowChainStrip] = useState(true);
  const [changeOpen, setChangeOpen] = useState(false);

  const [previewBusy, setPreviewBusy] = useState(false);
  const [applyBusy, setApplyBusy] = useState(false);
  const [reprocessBusyId, setReprocessBusyId] = useState<string | null>(null);
  const [framePreview, setFramePreview] = useState<{
    raw_url: string;
    processed_url: string;
    frame_index: number;
    label: string;
  } | null>(null);
  const [framePreviewSide, setFramePreviewSide] = useState<'original' | 'processed'>('processed');

  const [presets, setPresets] = useState<SavedManualPreset[]>(() => {
    try {
      const raw = window.localStorage.getItem(PRESET_STORAGE_KEY);
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  });

  const groupOps = useMemo(() => {
    const list = (capabilities && capabilities[rackGroup]) || [];
    const q = searchQuery.trim().toLowerCase();
    if (!q) return list;
    return list.filter(
      (op) =>
        op.display_name.toLowerCase().includes(q) ||
        op.name.toLowerCase().includes(q) ||
        op.category.toLowerCase().includes(q),
    );
  }, [capabilities, rackGroup, searchQuery]);

  // Select first tool in active group automatically if none selected yet
  useEffect(() => {
    if (!selectedSpec && capabilities && capabilities[rackGroup]?.length) {
      const first = capabilities[rackGroup][0];
      setSelectedSpec(first);
      setParamsByOp((prev) => (prev[first.name] ? prev : { ...prev, [first.name]: defaultsFromSpec(first) }));
    }
  }, [capabilities, rackGroup, selectedSpec]);

  const effectiveInputId = useMemo(() => {
    if (manualInputOverride !== undefined) return manualInputOverride;
    if (activeEvidence && context.selected_input_artifact_by_evidence[activeEvidence.evidence_id]) {
      return context.selected_input_artifact_by_evidence[activeEvidence.evidence_id];
    }
    return lineage?.active_input_artifact_id ?? null;
  }, [manualInputOverride, activeEvidence, context.selected_input_artifact_by_evidence, lineage]);

  const activeOpParams = useMemo(() => {
    if (!selectedSpec) return {};
    return paramsByOp[selectedSpec.name] || defaultsFromSpec(selectedSpec);
  }, [selectedSpec, paramsByOp]);

  const handleSelectSpec = (op: NormalizedOperationSpec) => {
    setSelectedSpec(op);
    setFramePreview(null);
    setParamsByOp((prev) => (prev[op.name] ? prev : { ...prev, [op.name]: defaultsFromSpec(op) }));
    if (op.requires_scope === 'full_video') setScopeMode('full_video');
    else setScopeMode('frame_range');
  };

  const handleChangeParams = (next: Record<string, any>, pushUndo = true) => {
    if (!selectedSpec) return;
    const key = selectedSpec.name;
    if (pushUndo) {
      const cur = paramsByOp[key] || defaultsFromSpec(selectedSpec);
      setUndoByOp((prev) => ({ ...prev, [key]: [...(prev[key] || []).slice(-19), cur] }));
      setRedoByOp((prev) => ({ ...prev, [key]: [] }));
    }
    setParamsByOp((prev) => ({ ...prev, [key]: next }));
  };

  const handleUndo = () => {
    if (!selectedSpec) return;
    const key = selectedSpec.name;
    const stack = undoByOp[key] || [];
    if (!stack.length) return;
    const prevParams = stack[stack.length - 1];
    const cur = paramsByOp[key] || defaultsFromSpec(selectedSpec);
    setUndoByOp((u) => ({ ...u, [key]: stack.slice(0, -1) }));
    setRedoByOp((r) => ({ ...r, [key]: [...(r[key] || []), cur] }));
    setParamsByOp((p) => ({ ...p, [key]: prevParams }));
  };

  const handleRedo = () => {
    if (!selectedSpec) return;
    const key = selectedSpec.name;
    const stack = redoByOp[key] || [];
    if (!stack.length) return;
    const nextParams = stack[stack.length - 1];
    const cur = paramsByOp[key] || defaultsFromSpec(selectedSpec);
    setRedoByOp((r) => ({ ...r, [key]: stack.slice(0, -1) }));
    setUndoByOp((u) => ({ ...u, [key]: [...(u[key] || []), cur] }));
    setParamsByOp((p) => ({ ...p, [key]: nextParams }));
  };

  const handleResetDefaults = () => {
    if (!selectedSpec) return;
    handleChangeParams(defaultsFromSpec(selectedSpec), true);
  };

  const handlePreviewFrame = async () => {
    if (!activeSession || !activeEvidence || !selectedSpec) return;
    setPreviewBusy(true);
    const curF = Math.max(0, context.current_frame || 0);
    try {
      let rawUrl = '';
      let procUrl = '';
      let usedFrame = curF;
      let msg = `Rendered single-frame preview for ${selectedSpec.display_name}.`;

      if (selectedSpec.module === 'M5' || selectedSpec.module === 'M6') {
        const resp = await workbenchApi.preprocessPreview({
          session_id: activeSession.session_id,
          evidence_id: activeEvidence.evidence_id,
          frame_index: curF,
          mode: 'manual',
          steps: [{ module: selectedSpec.module, operation: selectedSpec.name, enabled: true, params: activeOpParams }],
          allow_lead: selectedSpec.default_tier === 'lead',
          watermark_lead: true,
          input_artifact_id: effectiveInputId,
        });
        rawUrl = resp.raw_url;
        procUrl = resp.processed_url;
        usedFrame = resp.frame_index ?? curF;
      } else if (selectedSpec.module === 'M4') {
        if (selectedSpec.operation === 'm4_p7_interlace') {
          const resp = await workbenchApi.m4P7Interlace({
            session_id: activeSession.session_id,
            evidence_id: activeEvidence.evidence_id,
            frame_index: curF,
            declared_order: activeOpParams.declared_order || 'tff',
          });
          rawUrl = resp.original_image?.url || '';
          procUrl = resp.top_field_image?.url || resp.original_image?.url || '';
          msg = `Rendered interlace field preview (comb=${resp.comb_score}).`;
        } else if (selectedSpec.operation === 'm4_p2_register') {
          const resp = await workbenchApi.m4P2Register({
            session_id: activeSession.session_id,
            evidence_id: activeEvidence.evidence_id,
            ref_frame_index: curF,
            target_frame_index: curF + 1,
            use_synthetic: false,
            detector: activeOpParams.detector || 'sift',
            estimator: activeOpParams.estimator || 'RANSAC',
            ratio_threshold: activeOpParams.ratio_threshold ?? 0.8,
            reproj_threshold_px: activeOpParams.reproj_threshold_px ?? 3.0,
          });
          rawUrl = resp.source_image?.url || '';
          procUrl = resp.aligned_image?.url || resp.matches_visualization?.url || '';
          msg = `Rendered M4 registration check (${resp.status}, inliers=${resp.inlier_count ?? 0}).`;
        } else if (selectedSpec.operation === 'm4_p5_temporal') {
          const resp = await workbenchApi.m4P5Temporal({
            session_id: activeSession.session_id,
            evidence_id: activeEvidence.evidence_id,
            start_frame: curF,
            max_frames: 6,
            cut_mean_difference: activeOpParams.cut_mean_difference ?? 30.0,
            gap_factor: activeOpParams.gap_factor ?? 1.5,
            moving_threshold: activeOpParams.moving_threshold ?? 50,
          });
          rawUrl = resp.sample_original?.url || '';
          procUrl = resp.sample_mask_overlay?.url || '';
          usedFrame = resp.sample_frame_index ?? curF;
          msg = `Rendered 6-frame M4 temporal mask preview.`;
        } else {
          const resp = await workbenchApi.m4P6Stabilize({
            session_id: activeSession.session_id,
            evidence_id: activeEvidence.evidence_id,
            start_frame: curF,
            max_frames: 6,
            reference_index: 0,
            detector: 'sift',
          });
          rawUrl = resp.sample_original?.url || '';
          procUrl = resp.sample_stabilized?.url || '';
          msg = `Rendered 6-frame M4 stabilization preview (${resp.accepted_count ?? 0}/${resp.frames_total ?? 0} accepted).`;
        }
      } else if (selectedSpec.module === 'M7') {
        const resp = await workbenchApi.m7Analyze({
          session_id: activeSession.session_id,
          evidence_id: activeEvidence.evidence_id,
          ...activeOpParams,
          start_frame: curF,
          end_frame: curF,
          sample_stride: 1,
        });
        const origF = await workbenchApi.extractFrame(activeSession.session_id, activeEvidence.evidence_id, curF);
        rawUrl = origF.url;
        const vidUrl = resp.video_url;
        const imgArt = (resp.artifacts || []).find((a: any) => String(a.url || '').match(/\.(png|jpg|jpeg)$/i));
        procUrl = imgArt?.url || origF.url;
        msg = `Frame ${curF} M7 preview: ${resp.detection_count ?? 0} detections` + (vidUrl ? ' (annotated clip saved).' : '.');
      } else if (selectedSpec.module === 'M8') {
        const resp = await workbenchApi.m8Alpr({
          session_id: activeSession.session_id,
          evidence_id: activeEvidence.evidence_id,
          ...activeOpParams,
          start_frame: curF,
          end_frame: curF,
          sample_stride: 1,
          manual_bbox_xyxy: context.roi || undefined,
        });
        const origF = await workbenchApi.extractFrame(activeSession.session_id, activeEvidence.evidence_id, curF);
        const obs0 = (resp.observations || [])[0];
        const comp0 = obs0?.comparison_images?.[0];
        rawUrl = comp0?.source_url || origF.url;
        procUrl = comp0?.restored_url || (resp.artifacts || []).find((a: any) => String(a.url || '').match(/\.(png|jpg|jpeg)$/i))?.url || origF.url;
        msg = `Frame ${curF} M8 ALPR preview: ${(resp.observations || []).length} plate candidate(s).`;
      } else if (selectedSpec.module === 'M9') {
        const resp = await workbenchApi.m9Restore({
          session_id: activeSession.session_id,
          evidence_id: activeEvidence.evidence_id,
          ...activeOpParams,
          frame_index: curF,
          start_frame: curF,
          end_frame: curF,
          enable_multiframe: false,
          manual_bbox_xyxy: context.roi || undefined,
        });
        const origF = await workbenchApi.extractFrame(activeSession.session_id, activeEvidence.evidence_id, curF);
        const comp0 = resp.comparison_images?.[0];
        rawUrl = comp0?.source_url || origF.url;
        procUrl = comp0?.restored_url || origF.url;
        msg = `Frame ${curF} M9 preview: ${(resp.observations || []).length} face region(s).`;
      }

      if (!rawUrl && !procUrl) {
        throw new Error(`No preview image returned for ${selectedSpec.display_name}`);
      }
      setFramePreview({
        raw_url: rawUrl || procUrl,
        processed_url: procUrl || rawUrl,
        frame_index: usedFrame,
        label: selectedSpec.display_name,
      });
      setFramePreviewSide('processed');
      notify(msg, 'success');
    } catch (e: any) {
      notify(e.message || 'Preview failed', 'error');
    } finally {
      setPreviewBusy(false);
    }
  };

  const handleApplyToChain = async () => {
    if (!activeEvidence || !selectedSpec) return;
    setApplyBusy(true);
    setFramePreview(null);
    try {
      const curF = Math.max(0, Number(context.current_frame || 0));
      const parsedEnd =
        scopeMode === 'single_frame'
          ? curF
          : scopeMode === 'frame_range' && endFrame.trim() !== ''
            ? Number(endFrame)
            : null;
      const sf = scopeMode === 'single_frame' ? curF : scopeMode === 'frame_range' ? startFrame : 0;
      let targetOp = selectedSpec.operation;
      let payloadParams: Record<string, any> = { ...activeOpParams };

      if (selectedSpec.module === 'M5') {
        targetOp = 'm5_video';
        payloadParams = {
          start_frame: sf,
          end_frame: parsedEnd,
          steps: [{ operation: selectedSpec.name, params: activeOpParams }],
          allow_lead: selectedSpec.default_tier === 'lead',
          watermark_lead: true,
        };
      } else if (selectedSpec.module === 'M6') {
        targetOp = 'm6_video';
        payloadParams = {
          start_frame: sf,
          end_frame: parsedEnd,
          steps: [{ operation: selectedSpec.name, params: activeOpParams }],
          allow_lead: selectedSpec.default_tier === 'lead',
          watermark_lead: true,
        };
      } else if (selectedSpec.operation === 'm4_p5_temporal' || selectedSpec.operation === 'm4_p6_stabilize') {
        const rangeFrames = parsedEnd !== null && parsedEnd >= sf ? Math.max(2, parsedEnd - sf + 1) : 24;
        payloadParams = {
          ...activeOpParams,
          start_frame: sf,
          max_frames: Math.min(200, rangeFrames),
        };
      } else if (selectedSpec.operation === 'm4_p2_register') {
        payloadParams = {
          ...activeOpParams,
          ref_frame_index: sf,
          target_frame_index: parsedEnd !== null && parsedEnd > sf ? parsedEnd : sf + 1,
          use_synthetic: false,
        };
      } else if (selectedSpec.operation === 'm4_p7_interlace') {
        payloadParams = {
          ...activeOpParams,
          frame_index: curF,
        };
      } else if (selectedSpec.module === 'M9') {
        payloadParams = {
          ...activeOpParams,
          frame_index: curF,
          start_frame: sf,
          end_frame: parsedEnd,
          ...(scopeMode === 'single_frame' ? { enable_multiframe: false } : {}),
          ...(context.roi ? { manual_bbox_xyxy: context.roi } : {}),
        };
      } else if (selectedSpec.module === 'M8') {
        payloadParams = {
          ...activeOpParams,
          start_frame: sf,
          end_frame: parsedEnd,
          ...(context.roi ? { manual_bbox_xyxy: context.roi } : {}),
        };
      } else {
        payloadParams = {
          ...activeOpParams,
          start_frame: sf,
          end_frame: parsedEnd,
        };
      }

      await submitOperation(targetOp, payloadParams, {
        scope_mode: scopeMode,
        input_artifact_id: effectiveInputId,
        force_reprocess: true,
      });
      setManualInputOverride(undefined);
    } catch (e: any) {
      notify(e.message || 'Apply failed', 'error');
    } finally {
      setApplyBusy(false);
    }
  };

  const handleReprocessOutdated = async (node: LineageNode) => {
    if (!activeSession || !activeEvidence) return;
    setReprocessBusyId(node.node_id);
    try {
      await workbenchApi.reprocessBranch({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        outdated_result_id: node.node_id,
      });
      await refreshJobsAndResults();
      notify(`Re-queued ${node.display_name} on updated upstream input.`, 'success');
    } catch (e: any) {
      notify(e.message || 'Reprocess failed', 'error');
    } finally {
      setReprocessBusyId(null);
    }
  };

  const handleSavePreset = () => {
    if (!selectedSpec) return;
    const name = `${selectedSpec.display_name} (${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })})`;
    const next: SavedManualPreset = {
      id: `preset_${Date.now()}`,
      name,
      module: selectedSpec.module,
      operation: selectedSpec.name,
      params: activeOpParams,
      created_utc: new Date().toISOString(),
    };
    const updated = [next, ...presets].slice(0, 18);
    setPresets(updated);
    window.localStorage.setItem(PRESET_STORAGE_KEY, JSON.stringify(updated));
    notify(`Saved manual preset "${name}".`, 'success');
  };

  const handleLoadPreset = (p: SavedManualPreset) => {
    const list = (capabilities && capabilities[p.module]) || [];
    const found = list.find((op) => op.name === p.operation);
    if (!found) {
      notify(`Operation ${p.operation} unavailable in capabilities.`, 'warning');
      return;
    }
    setRackGroup(p.module as any);
    setSelectedSpec(found);
    setParamsByOp((prev) => ({ ...prev, [found.name]: { ...p.params } }));
    notify(`Loaded preset "${p.name}".`, 'neutral');
  };

  const handleSnapshot = async () => {
    if (!activeSession || !activeEvidence) return;
    try {
      const fIdx = context.current_frame || 0;
      const fr = await workbenchApi.extractFrame(activeSession.session_id, activeEvidence.evidence_id, fIdx);
      const imgUrl = framePreview?.processed_url || fr.url;
      const snap = await workbenchApi.exportSnapshot(
        activeSession.session_id,
        activeEvidence.evidence_id,
        imgUrl,
        selectedSpec ? `${selectedSpec.module}_${selectedSpec.name}` : 'manual_snapshot',
        fIdx,
      );
      notify(`Exported frame PNG snapshot (${snap.filename || 'saved'}).`, 'success');
    } catch (e: any) {
      notify(e.message || 'Snapshot export failed', 'error');
    }
  };

  const chainNodes = useMemo(() => (lineage?.nodes || []).filter((n) => n.status === 'COMPLETED' || n.status === 'PARTIAL_FAILURE'), [lineage]);

  return (
    <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column', gap: 6, padding: 8, overflow: 'hidden' }}>
      <ChangeFootageModal open={changeOpen} onClose={() => setChangeOpen(false)} />

      {/* NLE Top Command Bar */}
      <div
        className="panel"
        style={{
          padding: '5px 10px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          flexWrap: 'wrap',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          <button type="button" className="btn btn-xs" onClick={() => setChangeOpen(true)}>
            <FolderUp size={12} /> File · Open Footage
          </button>
          <button type="button" className="btn btn-xs" disabled={!selectedSpec || !(undoByOp[selectedSpec.name]?.length)} onClick={handleUndo}>
            Edit · Undo
          </button>
          <button type="button" className="btn btn-xs" disabled={!selectedSpec || !(redoByOp[selectedSpec.name]?.length)} onClick={handleRedo}>
            Redo
          </button>
          <div className="wb-seg-group" role="group" aria-label="Viewer comparison mode">
            {(['original', 'side_by_side', 'slider', 'pixel_diff'] as const).map((m) => (
              <button
                key={m}
                type="button"
                className={`wb-seg-btn ${viewerTarget.mode === m ? 'active' : ''}`}
                onClick={() => {
                  setFramePreview(null);
                  setViewerTarget({ mode: m });
                }}
              >
                {m === 'original' ? 'Original' : m === 'side_by_side' ? 'Side-by-Side' : m === 'slider' ? 'Wipe' : 'Diff'}
              </button>
            ))}
          </div>
          <button type="button" className={`btn btn-xs ${showLeftRack ? 'btn-primary' : ''}`} onClick={() => setShowLeftRack((v) => !v)}>
            Rack
          </button>
          <button type="button" className={`btn btn-xs ${showInspector ? 'btn-primary' : ''}`} onClick={() => setShowInspector((v) => !v)}>
            Inspector
          </button>
          <button type="button" className={`btn btn-xs ${showChainStrip ? 'btn-primary' : ''}`} onClick={() => setShowChainStrip((v) => !v)}>
            Chain
          </button>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <button type="button" className="btn btn-xs" disabled={!selectedSpec} onClick={handleSavePreset}>
            <Bookmark size={12} /> Save Preset
          </button>
          <button type="button" className="btn btn-xs" disabled={!activeEvidence} onClick={handleSnapshot}>
            <Camera size={12} /> Export PNG
          </button>
        </div>
      </div>

      {/* Main 3-Pane NLE Workstation */}
      <div style={{ flex: 1, minHeight: 0, display: 'flex', gap: 8, overflow: 'hidden' }}>
        {/* Left Rack */}
        {showLeftRack && (
          <aside className="panel" style={{ width: 278, minWidth: 248, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
            <div style={{ padding: 8, borderBottom: '1px solid var(--border-subtle)', display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                {RACK_TABS.map((t) => {
                  const cnt = capabilities?.[t.id]?.length || 0;
                  const active = rackGroup === t.id;
                  return (
                    <button
                      key={t.id}
                      type="button"
                      className={`btn btn-xs ${active ? 'btn-primary' : ''}`}
                      onClick={() => {
                        setRackGroup(t.id);
                        const first = capabilities?.[t.id]?.[0];
                        if (first) handleSelectSpec(first);
                      }}
                      style={{ flex: '1 1 30%', justifyContent: 'center' }}
                    >
                      {t.icon} {t.shortLabel} ({cnt})
                    </button>
                  );
                })}
              </div>
              <div style={{ position: 'relative' }}>
                <Search size={12} style={{ position: 'absolute', left: 8, top: 8, color: 'var(--text-muted)' }} />
                <input
                  type="text"
                  aria-label="Filter operations"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder={`Search ${rackGroup} tools...`}
                  style={{ width: '100%', paddingLeft: 26, fontSize: 12 }}
                />
              </div>
            </div>

            <div style={{ flex: 1, overflowY: 'auto', padding: 6, display: 'flex', flexDirection: 'column', gap: 4 }}>
              {groupOps.map((op) => {
                const isSel = selectedSpec?.name === op.name && selectedSpec?.module === op.module;
                const bypassed = Boolean(bypassByOp[op.name]);
                return (
                  <button
                    key={`${op.module}-${op.name}`}
                    type="button"
                    onClick={() => handleSelectSpec(op)}
                    style={{
                      textAlign: 'left',
                      padding: '7px 9px',
                      borderRadius: 6,
                      border: `1px solid ${isSel ? 'var(--accent)' : 'var(--border-subtle)'}`,
                      background: isSel ? 'rgba(56, 189, 248, 0.08)' : 'var(--bg-canvas)',
                      cursor: 'pointer',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 2,
                      opacity: bypassed ? 0.55 : 1,
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                      <span style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-primary)' }}>{op.display_name}</span>
                      {op.default_tier === 'lead' && (
                        <span style={{ fontSize: 10, padding: '1px 5px', borderRadius: 4, background: 'rgba(217,155,38,0.2)', color: 'var(--status-warning)' }}>
                          LEAD
                        </span>
                      )}
                    </div>
                    <div style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>
                      {op.category} · {op.params.length} params
                    </div>
                  </button>
                );
              })}
              {groupOps.length === 0 && (
                <div style={{ padding: 12, fontSize: 12, color: 'var(--text-muted)', textAlign: 'center' }}>
                  No tools match "{searchQuery}".
                </div>
              )}
            </div>

            {presets.length > 0 && (
              <div style={{ borderTop: '1px solid var(--border-subtle)', padding: 8, maxHeight: 130, overflowY: 'auto' }}>
                <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 4 }}>
                  Saved Presets ({presets.length})
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                  {presets.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      className="btn btn-xs"
                      onClick={() => handleLoadPreset(p)}
                      style={{ justifyContent: 'flex-start', textOverflow: 'ellipsis', overflow: 'hidden', whiteSpace: 'nowrap' }}
                    >
                      <Wrench size={11} /> {p.name}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </aside>
        )}

        {/* Center Video Viewport */}
        <div className="panel" style={{ flex: 1, minWidth: 0, minHeight: 0, display: 'flex', flexDirection: 'column', overflow: 'hidden', position: 'relative' }}>
          {framePreview ? (
            <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column', background: 'var(--bg-canvas)' }}>
              <div style={{ padding: '6px 12px', borderBottom: '1px solid var(--border-subtle)', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <div className="wb-seg-group">
                    <button type="button" className={`wb-seg-btn ${framePreviewSide === 'original' ? 'active' : ''}`} onClick={() => setFramePreviewSide('original')}>
                      Original Frame #{framePreview.frame_index}
                    </button>
                    <button type="button" className={`wb-seg-btn ${framePreviewSide === 'processed' ? 'active' : ''}`} onClick={() => setFramePreviewSide('processed')}>
                      Preview: {framePreview.label}
                    </button>
                  </div>
                </div>
                <button type="button" className="btn btn-xs" onClick={() => setFramePreview(null)}>
                  Back to Video Player
                </button>
              </div>
              <div style={{ flex: 1, minHeight: 0, display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 12 }}>
                <img
                  src={framePreviewSide === 'processed' ? framePreview.processed_url : framePreview.raw_url}
                  alt={framePreviewSide === 'processed' ? framePreview.label : 'Original frame'}
                  style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain' }}
                />
              </div>
            </div>
          ) : (
            <SharedViewerAndTimeline
              onOpenContextMenu={onOpenContextMenu}
              onImportTrigger={() => setChangeOpen(true)}
            />
          )}
        </div>

        {/* Right Schema-Driven Inspector */}
        {showInspector && (
          <ParameterInspector
            spec={selectedSpec}
            params={activeOpParams}
            bypassed={selectedSpec ? Boolean(bypassByOp[selectedSpec.name]) : false}
            onToggleBypass={() =>
              selectedSpec && setBypassByOp((prev) => ({ ...prev, [selectedSpec.name]: !prev[selectedSpec.name] }))
            }
            onChangeParams={handleChangeParams}
            onUndo={handleUndo}
            onRedo={handleRedo}
            canUndo={Boolean(selectedSpec && (undoByOp[selectedSpec.name]?.length || 0) > 0)}
            canRedo={Boolean(selectedSpec && (redoByOp[selectedSpec.name]?.length || 0) > 0)}
            onResetDefaults={handleResetDefaults}
            scopeMode={scopeMode}
            onScopeModeChange={setScopeMode}
            startFrame={startFrame}
            endFrame={endFrame}
            onRangeChange={(sf, ef) => {
              setStartFrame(sf);
              setEndFrame(ef);
            }}
            inputArtifactId={effectiveInputId}
            onInputArtifactChange={(id) => {
              setManualInputOverride(id);
              setDerivedInputForActiveEvidence(id);
            }}
            onPreviewFrame={handlePreviewFrame}
            onApplyToChain={handleApplyToChain}
            previewBusy={previewBusy}
            applyBusy={applyBusy}
          />
        )}
      </div>

      {/* Bottom Non-Destructive Lineage Chain Bar */}
      {showChainStrip && (
        <div
          className="panel"
          style={{
            padding: '7px 10px',
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            overflowX: 'auto',
            flexShrink: 0,
          }}
        >
          <span style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-secondary)', display: 'inline-flex', alignItems: 'center', gap: 4, flexShrink: 0 }}>
            <Layers size={12} /> Active Chain ({chainNodes.length}):
          </span>
          {chainNodes.map((n) => {
            const isSelectedTip = effectiveInputId === n.node_id || (!effectiveInputId && n.node_id === 'source_v0');
            const matchedRes = results.find((r) => r.result_id === n.node_id);
            return (
              <div
                key={n.node_id}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 6,
                  padding: '4px 8px',
                  borderRadius: 6,
                  border: `1px solid ${n.outdated ? 'var(--status-warning)' : isSelectedTip ? 'var(--accent)' : 'var(--border-subtle)'}`,
                  background: isSelectedTip ? 'rgba(56, 189, 248, 0.1)' : 'var(--bg-canvas)',
                  flexShrink: 0,
                }}
              >
                <button
                  type="button"
                  onClick={() => {
                    if (n.usable_as_input) {
                      const nextId = n.node_id === 'source_v0' ? null : n.node_id;
                      setManualInputOverride(nextId);
                      setDerivedInputForActiveEvidence(nextId);
                    }
                    if (matchedRes) selectResultForDisplay(matchedRes);
                  }}
                  style={{
                    background: 'transparent',
                    border: 'none',
                    padding: 0,
                    cursor: 'pointer',
                    color: 'var(--text-primary)',
                    fontSize: 11.5,
                    fontWeight: 500,
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 5,
                  }}
                >
                  <span className="mono" style={{ color: 'var(--accent)' }}>{n.operation_version}</span>
                  <span>{n.display_name}</span>
                </button>
                {n.outdated && (
                  <button
                    type="button"
                    className="btn btn-xs"
                    title={n.outdated_reason || 'Outdated downstream result'}
                    disabled={reprocessBusyId === n.node_id}
                    onClick={() => handleReprocessOutdated(n)}
                    style={{ color: 'var(--status-warning)', borderColor: 'var(--status-warning)' }}
                  >
                    {reprocessBusyId === n.node_id ? (
                      <RefreshCw size={10} />
                    ) : (
                      <>
                        <AlertTriangle size={10} /> Reprocess
                      </>
                    )}
                  </button>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
