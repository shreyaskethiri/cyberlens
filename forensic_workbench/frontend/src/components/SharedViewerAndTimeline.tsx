import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  ChevronLeft,
  ChevronRight,
  Crop,
  Maximize2,
  MessageSquarePlus,
  Minimize2,
  Pause,
  Play,
  RotateCcw,
  SkipBack,
  Trash2,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { useWorkbenchStore } from '../state/WorkbenchStoreContext';
import { ContextMenuItem, ResultRecord } from '../types';
import { EmptyStatePanel } from './FeedbackPrimitives';
import { StatusBadge } from './ForensicBadges';

type ViewerModeId = 'original' | 'processed' | 'side_by_side' | 'slider' | 'overlay' | 'pixel_diff' | 'frame_step';

const MODE_LABELS: Array<{ id: ViewerModeId; label: string }> = [
  { id: 'original', label: 'Original' },
  { id: 'processed', label: 'Result' },
  { id: 'slider', label: 'Split' },
  { id: 'side_by_side', label: 'Side-by-Side' },
  { id: 'overlay', label: 'Overlay' },
  { id: 'pixel_diff', label: 'Diff' },
  { id: 'frame_step', label: 'Step' },
];

function formatTimecode(frameIdx: number, fps: number): string {
  const sec = frameIdx / Math.max(1, fps);
  const mins = Math.floor(sec / 60);
  const remSec = sec - mins * 60;
  return `${String(mins).padStart(2, '0')}:${remSec.toFixed(3).padStart(6, '0')}`;
}

import { ViewerFindingOverlay } from './ViewerFindingOverlay';

export const SharedViewerAndTimeline: React.FC<{
  onOpenContextMenu: (x: number, y: number, title: string, items: ContextMenuItem[]) => void;
  onImportTrigger: () => void;
  minimalToolbar?: boolean;
}> = ({ onOpenContextMenu, onImportTrigger, minimalToolbar = false }) => {
  const { notify } = useWorkbenchFeedback();
  const {
    state,
    activeSession,
    activeEvidence,
    context,
    results,
    selectedOperation,
    viewerTarget,
    setViewerTarget,
    setCurrentFrame,
    setRoi,
    setWorkspace,
    setRestoreTab,
    setAnalyzeTab,
    updateContextPatch,
    submitOperation,
    refreshAll,
  } = useWorkbenchStore();

  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [dragOrigin, setDragOrigin] = useState({ x: 0, y: 0 });
  const [roiDrawing, setRoiDrawing] = useState(false);
  const [roiStart, setRoiStart] = useState<{ x: number; y: number } | null>(null);
  const [roiCss, setRoiCss] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  const [sliderPct, setSliderPct] = useState(50);
  const [overlayAlpha, setOverlayAlpha] = useState(0.5);
  const [speed, setSpeed] = useState(1);
  const [isPlaying, setIsPlaying] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);
  const [extractedOrigUrl, setExtractedOrigUrl] = useState<string | null>(null);
  const [extractedProcUrl, setExtractedProcUrl] = useState<string | null>(null);
  const [diffResult, setDiffResult] = useState<any>(null);
  const [frameJumpText, setFrameJumpText] = useState(String(context.current_frame || 0));
  const [annotationsOpen, setAnnotationsOpen] = useState(false);
  const [noteText, setNoteText] = useState('');
  const [noteAuthor, setNoteAuthor] = useState('Lab Analyst');
  const [annBusy, setAnnBusy] = useState(false);

  const origVideoRef = useRef<HTMLVideoElement | null>(null);
  const procVideoRef = useRef<HTMLVideoElement | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);

  const activeResult: ResultRecord | null = viewerTarget.result;
  const compareSecondary: ResultRecord | null = viewerTarget.secondaryResult || null;
  const origProxyUrl = activeEvidence?.proxy?.proxy_url || null;
  const procVideoUrl = activeResult?.primary_video_url || null;
  const procImageUrl = activeResult?.primary_image_url || null;
  const compMeta = activeResult?.payload?.comparison_metadata || null;
  const compImg0 = activeResult?.payload?.comparison_images?.[0] || null;
  const isCropResult = Boolean(compMeta?.is_crop || (compImg0?.source_url && compImg0?.restored_url && !procVideoUrl));
  const originalCropUrl: string | null = compMeta?.original_crop_url || compImg0?.source_url || null;
  const processedCropUrl: string | null = compMeta?.processed_crop_url || compImg0?.restored_url || procImageUrl;
  const sourceFrameOffset = Number(
    compMeta?.source_frame_offset ??
      activeResult?.payload?.source_frame_offset ??
      activeResult?.provenance?.source_frame_mapping?.source_frame_offset ??
      0,
  );
  const frameMappingMissing = Boolean(
    activeResult &&
      (compMeta?.frame_mapping_available === false || activeResult.payload?.frame_mapping_available === false),
  );
  const fps = activeEvidence?.fps || 25;
  const totalFrames = Math.max(1, activeEvidence?.nb_frames || activeEvidence?.frame_count || 1);
  const maxFrameIdx = Math.max(0, totalFrames - 1);
  const frameIndex = Math.min(maxFrameIdx, Math.max(0, context.current_frame || 0));

  const roiSupported = ['m4_full_video', 'm4_p5_temporal', 'm8_alpr', 'm9_restore', 'workflow_run'].includes(selectedOperation);

  const evidenceAnnotations = useMemo(
    () =>
      (state?.annotations || []).filter(
        (a) => a.session_id === activeSession?.session_id && a.evidence_id === activeEvidence?.evidence_id,
      ),
    [state?.annotations, activeSession?.session_id, activeEvidence?.evidence_id],
  );

  const handleAddAnnotation = async () => {
    if (!activeSession || !activeEvidence || !noteText.trim()) return;
    setAnnBusy(true);
    try {
      await workbenchApi.addAnnotation(
        activeSession.session_id,
        activeEvidence.evidence_id,
        frameIndex,
        noteText.trim(),
        noteAuthor.trim() || 'Lab Analyst',
      );
      setNoteText('');
      await refreshAll();
      notify(`Saved annotation on Frame ${frameIndex}.`, 'success');
    } catch (e: any) {
      notify(e.message || 'Failed to save annotation', 'error');
    } finally {
      setAnnBusy(false);
    }
  };

  const handleDeleteAnnotation = async (annotationId: string) => {
    try {
      await workbenchApi.deleteAnnotation(annotationId);
      await refreshAll();
      notify('Removed annotation.', 'neutral');
    } catch (e: any) {
      notify(e.message || 'Failed to remove annotation', 'error');
    }
  };

  useEffect(() => {
    setFrameJumpText(String(frameIndex));
  }, [frameIndex]);

  useEffect(() => {
    setExtractedOrigUrl(null);
    setExtractedProcUrl(null);
    setDiffResult(null);
    setIsPlaying(false);
  }, [activeEvidence?.evidence_id, activeResult?.result_id]);

  // Keep video playback synced to current frame using exact source_frame_offset
  const seekFrame = async (targetIdx: number) => {
    const clamped = Math.max(0, Math.min(maxFrameIdx, targetIdx));
    setCurrentFrame(clamped);
    setFrameJumpText(String(clamped));
    const tSec = clamped / fps;
    const procIdx = Math.max(0, clamped - sourceFrameOffset);
    const tProcSec = procIdx / fps;
    if (origVideoRef.current) origVideoRef.current.currentTime = tSec;
    if (procVideoRef.current) procVideoRef.current.currentTime = tProcSec;

    if (activeSession && activeEvidence && (viewerTarget.mode === 'frame_step' || viewerTarget.mode === 'pixel_diff' || !origProxyUrl)) {
      try {
        const res = await workbenchApi.extractFrame(activeSession.session_id, activeEvidence.evidence_id, clamped);
        setExtractedOrigUrl(res.url);
      } catch {
        // retain prior image
      }
      if (activeResult?.status === 'COMPLETED' && activeResult.primary_video_url) {
        try {
          const rres = await workbenchApi.resultFrame(activeResult.result_id, procIdx);
          setExtractedProcUrl(rres.url);
        } catch {
          // ignore if beyond scope end
        }
      }
    }
  };

  // Update current frame while playing video naturally
  useEffect(() => {
    if (!isPlaying) return;
    const tId = window.setInterval(() => {
      const v = origVideoRef.current || procVideoRef.current;
      if (v && !v.paused) {
        const idx = Math.min(maxFrameIdx, Math.round(v.currentTime * fps));
        setCurrentFrame(idx);
      }
    }, 120);
    return () => window.clearInterval(tId);
  }, [isPlaying, fps, maxFrameIdx, setCurrentFrame]);

  const handlePlayPause = () => {
    const v1 = origVideoRef.current;
    const v2 = procVideoRef.current;
    if (!v1 && !v2) return;
    if (isPlaying) {
      v1?.pause();
      v2?.pause();
      setIsPlaying(false);
    } else {
      const tSec = frameIndex / fps;
      const tProcSec = Math.max(0, frameIndex - sourceFrameOffset) / fps;
      if (v1) {
        if (Math.abs(v1.currentTime - tSec) > 0.15) v1.currentTime = tSec;
        v1.playbackRate = speed;
        v1.play().catch(() => {});
      }
      if (v2) {
        if (Math.abs(v2.currentTime - tProcSec) > 0.15) v2.currentTime = tProcSec;
        v2.playbackRate = speed;
        v2.play().catch(() => {});
      }
      setIsPlaying(true);
    }
  };

  const handleStopAndRewind = () => {
    origVideoRef.current?.pause();
    procVideoRef.current?.pause();
    setIsPlaying(false);
    seekFrame(0);
  };

  const handleComputeDiff = async () => {
    if (!activeSession || !activeEvidence) return;
    try {
      const origImg =
        (isCropResult && originalCropUrl) ||
        extractedOrigUrl ||
        (await workbenchApi.extractFrame(activeSession.session_id, activeEvidence.evidence_id, frameIndex)).url;
      if (!isCropResult) setExtractedOrigUrl(origImg);
      let procImg = (isCropResult && processedCropUrl) || procImageUrl || extractedProcUrl;
      if (!procImg && activeResult?.primary_video_url) {
        const procIdx = Math.max(0, frameIndex - sourceFrameOffset);
        procImg = (await workbenchApi.resultFrame(activeResult.result_id, procIdx)).url;
        setExtractedProcUrl(procImg);
      }
      if (!procImg) {
        notify('Select a processed result first to compute pixel difference.', 'warning');
        return;
      }
      const d = await workbenchApi.pixelDiff(origImg, procImg, 4.0);
      setDiffResult(d);
    } catch (e: any) {
      notify(e.message, 'error');
    }
  };

  const handleExportSnapshot = async () => {
    if (!activeSession || !activeEvidence) return;
    try {
      const srcUrl =
        extractedProcUrl ||
        procImageUrl ||
        extractedOrigUrl ||
        (await workbenchApi.extractFrame(activeSession.session_id, activeEvidence.evidence_id, frameIndex)).url;
      const out = await workbenchApi.exportSnapshot(
        activeSession.session_id,
        activeEvidence.evidence_id,
        srcUrl,
        activeResult ? `${activeResult.module}_${activeResult.version_label}` : 'original_frame',
        frameIndex,
      );
      notify(`Saved labeled snapshot ${out.filename}`, 'success');
      await refreshAll();
    } catch (e: any) {
      notify(e.message, 'error');
    }
  };

  // Timeline scope markers & analysis events across active clip
  const timelineMarkers = useMemo(() => {
    const completed = results.filter((r) => r.evidence_id === activeEvidence?.evidence_id && r.status === 'COMPLETED');
    const spans: Array<{ id: string; label: string; startFrac: number; widthFrac: number; color: string; res: ResultRecord }> = [];
    for (const r of completed.slice(0, 6)) {
      const fr = r.frame_range || {};
      const sf = Number(fr.start_frame ?? fr.frame_index ?? 0);
      const ef =
        r.scope === 'single_frame'
          ? sf
          : r.scope === 'full_video'
            ? maxFrameIdx
            : Number(fr.end_frame ?? (fr.max_frames ? sf + fr.max_frames - 1 : maxFrameIdx));
      const startFrac = Math.min(1, Math.max(0, sf / Math.max(1, maxFrameIdx)));
      const endFrac = Math.min(1, Math.max(startFrac, ef / Math.max(1, maxFrameIdx)));
      spans.push({
        id: r.result_id,
        label: `${r.module} ${r.version_label} (${r.scope_summary})`,
        startFrac,
        widthFrac: Math.max(0.03, endFrac - startFrac),
        color: r.provenance?.effective_tier === 'lead' ? 'var(--status-warning)' : 'var(--status-success)',
        res: r,
      });
    }
    return spans;
  }, [results, activeEvidence?.evidence_id, maxFrameIdx]);

  const handleCanvasContextMenu = (e: React.MouseEvent) => {
    if (!activeEvidence) return;
    e.preventDefault();
    onOpenContextMenu(e.clientX, e.clientY, `${activeEvidence.filename} · Frame ${frameIndex}`, [
      {
        id: 'cmp',
        label: 'Compare Original vs Active Result',
        disabled: !activeResult,
        disabledReason: 'Run or select a processed result first',
        onSelect: () => {
          setViewerTarget({ mode: 'slider' });
          setWorkspace('compare');
        },
      },
      { id: 's0', label: '', separator: true, onSelect: () => {} },
      { id: 'vis', label: 'Improve Visibility (M5)...', onSelect: () => { setWorkspace('restore'); setRestoreTab('visibility'); } },
      { id: 'stab', label: 'Stabilize Footage (M4)...', onSelect: () => { setWorkspace('restore'); setRestoreTab('stabilize'); } },
      { id: 'det', label: 'Enhance Details (M6)...', onSelect: () => { setWorkspace('restore'); setRestoreTab('details'); } },
      { id: 'm7', label: 'Detect & Track Objects (M7)...', onSelect: () => { setWorkspace('analyze'); setAnalyzeTab('m7'); } },
      { id: 'm8', label: 'Read Number Plate (M8)...', onSelect: () => { setWorkspace('analyze'); setAnalyzeTab('m8'); } },
      { id: 'm9', label: 'Enhance Facial Region (M9)...', onSelect: () => { setWorkspace('analyze'); setAnalyzeTab('m9'); } },
      { id: 's1', label: '', separator: true, onSelect: () => {} },
      {
        id: 'roi_clr',
        label: 'Clear ROI Selection',
        disabled: !context.roi,
        onSelect: () => { setRoi(null); setRoiCss(null); },
      },
      { id: 'snap', label: 'Export Labeled Snapshot PNG', onSelect: handleExportSnapshot },
      { id: 'ann', label: 'Annotate Current Frame...', onSelect: () => setAnnotationsOpen(true) },
    ]);
  };

  if (!activeEvidence) {
    return (
      <div style={{ flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 24 }}>
        <EmptyStatePanel
          kind="no_footage"
          title="No footage loaded in workbench"
          description="Open or upload a local video file, or generate a synthetic test clip to activate the shared viewer and timeline."
          actionLabel="Load or Generate Video"
          onAction={onImportTrigger}
        />
      </div>
    );
  }

  const effectiveMode: ViewerModeId =
    viewerTarget.mode === 'processed' && !procVideoUrl && !procImageUrl
      ? 'original'
      : (viewerTarget.mode as ViewerModeId);

  const staleWarning =
    activeResult &&
    activeResult.scope === 'single_frame' &&
    typeof activeResult.frame_range?.frame_index === 'number' &&
    activeResult.frame_range.frame_index !== frameIndex &&
    ['processed', 'side_by_side', 'slider', 'overlay'].includes(effectiveMode);

  const onMouseDown = (e: React.MouseEvent) => {
    if (e.button !== 0 || !viewportRef.current) return;
    const rect = viewportRef.current.getBoundingClientRect();
    if (roiDrawing) {
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      setRoiStart({ x: sx, y: sy });
      setRoiCss({ x: sx, y: sy, w: 0, h: 0 });
    } else if (zoom > 1) {
      setDragging(true);
      setDragOrigin({ x: e.clientX - pan.x, y: e.clientY - pan.y });
    }
  };

  const onMouseMove = (e: React.MouseEvent) => {
    if (roiDrawing && roiStart && viewportRef.current) {
      const rect = viewportRef.current.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;
      setRoiCss({
        x: Math.min(roiStart.x, cx),
        y: Math.min(roiStart.y, cy),
        w: Math.abs(cx - roiStart.x),
        h: Math.abs(cy - roiStart.y),
      });
    } else if (dragging) {
      setPan({ x: e.clientX - dragOrigin.x, y: e.clientY - dragOrigin.y });
    }
  };

  const onMouseUp = () => {
    if (roiDrawing && roiCss && viewportRef.current && activeEvidence.width && activeEvidence.height) {
      const rect = viewportRef.current.getBoundingClientRect();
      const sx = activeEvidence.width / Math.max(1, rect.width);
      const sy = activeEvidence.height / Math.max(1, rect.height);
      const bbox: [number, number, number, number] = [
        Math.round(roiCss.x * sx),
        Math.round(roiCss.y * sy),
        Math.round((roiCss.x + roiCss.w) * sx),
        Math.round((roiCss.y + roiCss.h) * sy),
      ];
      if (bbox[2] - bbox[0] > 8 && bbox[3] - bbox[1] > 8) {
        setRoi(bbox);
        notify(`ROI captured: [${bbox.join(', ')}] px`, 'success');
      }
      setRoiDrawing(false);
      setRoiStart(null);
    }
    setDragging(false);
  };

  const renderOriginalMedia = () => {
    if (isCropResult && originalCropUrl && effectiveMode !== 'original') {
      return <img src={originalCropUrl} alt="Matching original crop region" style={{ width: '100%', height: '100%', objectFit: 'contain' }} />;
    }
    const imgUrl = extractedOrigUrl || activeResult?.payload?.original_image?.url || activeResult?.payload?.raw_url;
    if (effectiveMode === 'frame_step' || (!origProxyUrl && imgUrl)) {
      return imgUrl ? (
        <img src={imgUrl} alt="Original frame" style={{ width: '100%', height: '100%', objectFit: 'contain' }} />
      ) : (
        <div style={{ color: 'var(--text-muted)', fontSize: 13 }}>Scrub timeline or step frame to view decoded PNG</div>
      );
    }
    return origProxyUrl ? (
      <video
        ref={origVideoRef}
        src={origProxyUrl}
        controls={false}
        playsInline
        muted
        style={{ width: '100%', height: '100%', objectFit: 'contain' }}
      />
    ) : null;
  };

  const renderProcessedMedia = () => {
    if (!activeResult) {
      return <div style={{ color: 'var(--text-muted)', fontSize: 13 }}>No processed result selected for display</div>;
    }
    if (activeResult.status === 'RESULT_UNAVAILABLE') {
      return (
        <div style={{ color: 'var(--status-error)', fontSize: 13, padding: 16, textAlign: 'center' }}>
          {activeResult.availability_note || 'Result artifact missing on disk'}
        </div>
      );
    }
    const showImg = effectiveMode === 'frame_step' ? extractedProcUrl || procImageUrl : procImageUrl;
    if (procVideoUrl && effectiveMode !== 'frame_step') {
      return (
        <video
          ref={procVideoRef}
          src={procVideoUrl}
          controls={false}
          playsInline
          muted
          style={{ width: '100%', height: '100%', objectFit: 'contain' }}
        />
      );
    }
    if (showImg) {
      return <img src={showImg} alt="Processed frame" style={{ width: '100%', height: '100%', objectFit: 'contain' }} />;
    }
    return <div style={{ color: 'var(--text-muted)', fontSize: 13 }}>Result has telemetry/table outputs (no video stream). See Inspector.</div>;
  };

  return (
    <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column', overflow: 'hidden', background: 'var(--bg-app)' }}>
      {/* Viewer Mode & Optical Controls Strip (hidden in clean Analysis setup unless comparing) */}
      {!minimalToolbar && (
      <div
        style={{
          height: 36,
          minHeight: 36,
          borderBottom: '1px solid var(--border-subtle)',
          background: 'var(--bg-nav)',
          padding: '0 10px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 8,
          overflowX: 'auto',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
          {MODE_LABELS.map((m) => {
            const isCompareMode = ['side_by_side', 'slider', 'overlay', 'pixel_diff'].includes(m.id);
            const blockedByMissingMap = frameMappingMissing && isCompareMode;
            return (
              <button
                key={m.id}
                type="button"
                className={`btn btn-xs ${effectiveMode === m.id ? 'btn-primary' : ''}`}
                disabled={(m.id !== 'original' && m.id !== 'frame_step' && !activeResult) || blockedByMissingMap}
                title={blockedByMissingMap ? 'Synchronized comparison disabled: source frame mapping unavailable' : m.label}
                onClick={() => {
                  setViewerTarget({ mode: m.id });
                  if (m.id === 'frame_step') seekFrame(frameIndex);
                }}
              >
                {m.label}
              </button>
            );
          })}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 5, flexShrink: 0 }}>
          <StatusBadge
            label={
              effectiveMode === 'processed' && activeResult
                ? activeResult.payload?.frame_mapping_available === false
                  ? 'Processed Derivative · Processed Timestamp'
                  : 'Processed Derivative · Original Frame Link'
                : activeEvidence.proxy?.proxy_url
                  ? 'Viewing Proxy · Original Read-Only'
                  : 'Original Image'
            }
            tone={effectiveMode === 'processed' && activeResult?.payload?.frame_mapping_available === false ? 'amber' : 'slate'}
          />
          {activeResult && (
            <StatusBadge
              label={`${activeResult.version_label} · ${activeResult.provenance?.effective_tier === 'lead' ? 'AI Lead' : 'Source-Supported'}`}
              tone={activeResult.provenance?.effective_tier === 'lead' ? 'amber' : 'green'}
            />
          )}
          <button type="button" className="btn btn-xs" onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))} title="Zoom Out">
            <ZoomOut size={12} />
          </button>
          <span className="mono" style={{ fontSize: 11.5, minWidth: 40, textAlign: 'center' }}>{Math.round(zoom * 100)}%</span>
          <button type="button" className="btn btn-xs" onClick={() => setZoom((z) => Math.min(8, Number((z + 0.25).toFixed(2))))} title="Zoom In">
            <ZoomIn size={12} />
          </button>
          <button type="button" className="btn btn-xs" onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); }} title="Reset View">
            <RotateCcw size={12} />
          </button>
          {roiSupported && (
            <button
              type="button"
              className={`btn btn-xs ${roiDrawing || context.roi ? 'btn-primary' : ''}`}
              onClick={() => setRoiDrawing((r) => !r)}
              title="Draw Region of Interest on canvas"
            >
              <Crop size={12} /> {roiDrawing ? 'Drag ROI...' : context.roi ? 'ROI Active' : 'ROI'}
            </button>
          )}
          <button type="button" className="btn btn-xs" onClick={handleExportSnapshot} title="Export Labeled Snapshot">
            <Camera size={12} />
          </button>
          <button
            type="button"
            className={`btn btn-xs ${annotationsOpen ? 'btn-primary' : ''}`}
            onClick={() => setAnnotationsOpen((v) => !v)}
            title="Frame Annotations (Non-Destructive Investigator Notes)"
          >
            <MessageSquarePlus size={12} /> {evidenceAnnotations.length}
          </button>
          <button type="button" className="btn btn-xs" onClick={() => setFullscreen((f) => !f)} title="Maximize Viewer">
            {fullscreen ? <Minimize2 size={12} /> : <Maximize2 size={12} />}
          </button>
        </div>
      </div>
      )}

      {frameMappingMissing && ['side_by_side', 'slider', 'overlay', 'pixel_diff'].includes(effectiveMode) && (
        <div style={{ padding: '4px 12px', background: 'var(--status-error-bg)', borderBottom: '1px solid var(--status-error-border)', fontSize: 12, color: 'var(--status-error)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span>Synchronization unavailable — source frame mapping missing for this derivative; switch to Processed only view.</span>
          <button type="button" className="btn btn-xs" onClick={() => setViewerTarget({ mode: 'processed' })}>
            View Processed Only
          </button>
        </div>
      )}
      {isCropResult && effectiveMode !== 'original' && (
        <div style={{ padding: '4px 12px', background: 'rgba(56, 189, 248, 0.1)', borderBottom: '1px solid var(--border-subtle)', fontSize: 11.5, color: 'var(--text-primary)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span>
            Cropped Region Comparison (Source Frame #{compMeta?.source_frame_index ?? activeResult?.frame_range?.frame_index ?? frameIndex}) — left &amp; right panes show aligned crop regions.
          </span>
          <button type="button" className="btn btn-xs" onClick={() => setViewerTarget({ mode: 'original' })}>
            View Full Source Frame
          </button>
        </div>
      )}
      {staleWarning && (
        <div style={{ padding: '4px 12px', background: 'var(--status-warning-bg)', borderBottom: '1px solid var(--status-warning-border)', fontSize: 12, color: 'var(--status-warning)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span>
            Viewing single-frame preview processed for Frame {activeResult!.frame_range.frame_index}; scrub timeline is at Frame {frameIndex}.
          </span>
          <button type="button" className="btn btn-xs" onClick={() => seekFrame(activeResult!.frame_range.frame_index)}>
            Jump to Frame {activeResult!.frame_range.frame_index}
          </button>
        </div>
      )}

      {/* Primary Video Canvas */}
      <div
        ref={viewportRef}
        data-viewer-canvas="1"
        onContextMenu={handleCanvasContextMenu}
        onMouseDown={onMouseDown}
        onMouseMove={onMouseMove}
        onMouseUp={onMouseUp}
        style={{
          flex: 1,
          minHeight: 160,
          background: 'var(--bg-canvas)',
          position: 'relative',
          overflow: 'hidden',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          cursor: roiDrawing ? 'crosshair' : zoom > 1 ? 'grab' : 'default',
          ...(fullscreen ? { position: 'fixed', inset: 34, zIndex: 200 } : {}),
        }}
      >
        <div
          style={{
            width: '100%',
            height: '100%',
            transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
            transformOrigin: 'center center',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
          }}
        >
          {effectiveMode === 'original' && <div style={{ width: '100%', height: '100%' }}>{renderOriginalMedia()}</div>}
          {effectiveMode === 'processed' && <div style={{ width: '100%', height: '100%' }}>{renderProcessedMedia()}</div>}
          {effectiveMode === 'frame_step' && (
            <div style={{ display: 'grid', gridTemplateColumns: activeResult ? '1fr 1fr' : '1fr', gap: 6, width: '100%', height: '100%', padding: 6 }}>
              <div style={{ position: 'relative', height: '100%' }}>
                {renderOriginalMedia()}
                <span style={{ position: 'absolute', top: 6, left: 6, background: 'rgba(20,20,20,0.85)', padding: '2px 7px', borderRadius: 4, fontSize: 11 }}>Original #{frameIndex}</span>
              </div>
              {activeResult && (
                <div style={{ position: 'relative', height: '100%' }}>
                  {renderProcessedMedia()}
                  <span style={{ position: 'absolute', top: 6, left: 6, background: 'rgba(20,20,20,0.85)', padding: '2px 7px', borderRadius: 4, fontSize: 11 }}>
                    {activeResult.module} {activeResult.version_label}
                  </span>
                </div>
              )}
            </div>
          )}
          {effectiveMode === 'side_by_side' && (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, width: '100%', height: '100%', padding: 6 }}>
              <div style={{ position: 'relative', height: '100%' }}>
                {renderOriginalMedia()}
                <span style={{ position: 'absolute', top: 6, left: 6, background: 'rgba(20,20,20,0.85)', padding: '2px 7px', borderRadius: 4, fontSize: 11 }}>Original</span>
              </div>
              <div style={{ position: 'relative', height: '100%' }}>
                {renderProcessedMedia()}
                <span style={{ position: 'absolute', top: 6, left: 6, background: 'rgba(20,20,20,0.85)', padding: '2px 7px', borderRadius: 4, fontSize: 11 }}>
                  {activeResult ? `${activeResult.display_name} (${activeResult.version_label})` : 'Result'}
                </span>
              </div>
            </div>
          )}
          {effectiveMode === 'slider' && (
            <div style={{ position: 'relative', width: '100%', height: '100%' }}>
              <div style={{ position: 'absolute', inset: 0 }}>{renderProcessedMedia()}</div>
              <div style={{ position: 'absolute', inset: 0, clipPath: `inset(0 ${100 - sliderPct}% 0 0)` }}>{renderOriginalMedia()}</div>
              <div style={{ position: 'absolute', top: 0, bottom: 0, left: `${sliderPct}%`, width: 2, background: 'var(--btn-primary-bg)', pointerEvents: 'none' }} />
              <span style={{ position: 'absolute', top: 8, left: 8, background: 'rgba(20,20,20,0.85)', padding: '2px 7px', borderRadius: 4, fontSize: 11 }}>Original</span>
              <span style={{ position: 'absolute', top: 8, right: 8, background: 'rgba(20,20,20,0.85)', padding: '2px 7px', borderRadius: 4, fontSize: 11 }}>
                {activeResult ? activeResult.version_label : 'Result'}
              </span>
            </div>
          )}
          {effectiveMode === 'overlay' && (
            <div style={{ position: 'relative', width: '100%', height: '100%' }}>
              <div style={{ position: 'absolute', inset: 0 }}>{renderOriginalMedia()}</div>
              <div style={{ position: 'absolute', inset: 0, opacity: overlayAlpha }}>{renderProcessedMedia()}</div>
            </div>
          )}
          {effectiveMode === 'pixel_diff' && (
            <div style={{ width: '100%', height: '100%', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 10 }}>
              {diffResult ? (
                <div style={{ width: '100%', height: '100%', position: 'relative' }}>
                  <img src={diffResult.diff_heatmap_url} alt="Difference heatmap" style={{ width: '100%', height: '100%', objectFit: 'contain' }} />
                  <span className="mono" style={{ position: 'absolute', top: 8, left: 8, background: 'rgba(20,20,20,0.88)', padding: '3px 8px', borderRadius: 4, fontSize: 11.5 }}>
                    MAE={diffResult.mae} · RMSE={diffResult.rmse} · PSNR={diffResult.psnr_db} dB
                  </span>
                </div>
              ) : (
                <button type="button" className="btn btn-primary" onClick={handleComputeDiff}>
                  Compute Frame {frameIndex} Difference Heatmap
                </button>
              )}
            </div>
          )}
        </div>

        {/* Inline Split Slider / Overlay Sliders */}
        {effectiveMode === 'slider' && (
          <div style={{ position: 'absolute', bottom: 10, left: '50%', transform: 'translateX(-50%)', background: 'rgba(20,20,20,0.88)', padding: '4px 12px', borderRadius: 6, border: '1px solid var(--border-subtle)', display: 'flex', alignItems: 'center', gap: 8 }}>
            <span style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>Split {sliderPct}%</span>
            <input type="range" min={5} max={95} value={sliderPct} onChange={(e) => setSliderPct(Number(e.target.value))} style={{ width: 140 }} />
          </div>
        )}
        {effectiveMode === 'overlay' && (
          <div style={{ position: 'absolute', bottom: 10, left: '50%', transform: 'translateX(-50%)', background: 'rgba(20,20,20,0.88)', padding: '4px 12px', borderRadius: 6, border: '1px solid var(--border-subtle)', display: 'flex', alignItems: 'center', gap: 8 }}>
            <span style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>Blend {Math.round(overlayAlpha * 100)}%</span>
            <input type="range" min={0} max={1} step={0.05} value={overlayAlpha} onChange={(e) => setOverlayAlpha(Number(e.target.value))} style={{ width: 140 }} />
          </div>
        )}

        {roiCss && roiCss.w > 4 && roiCss.h > 4 && (
          <div style={{ position: 'absolute', left: roiCss.x, top: roiCss.y, width: roiCss.w, height: roiCss.h, border: '2px solid var(--status-warning)', background: 'rgba(208,176,120,0.12)', pointerEvents: 'none' }} />
        )}
        <ViewerFindingOverlay viewportRef={viewportRef} frameIndex={frameIndex} />
      </div>

      {/* Unified Shared Transport Bar & Collapsible Timeline Ruler (ZERO Duplicate Play Bars) */}
      <div
        style={{
          borderTop: '1px solid var(--border-subtle)',
          background: 'var(--bg-nav)',
          padding: '6px 10px',
          display: 'flex',
          flexDirection: 'column',
          gap: 6,
          flexShrink: 0,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
            <button type="button" className="btn btn-xs" onClick={handleStopAndRewind} title="Rewind to Frame 0">
              <SkipBack size={12} />
            </button>
            <button type="button" className="btn btn-xs" onClick={() => seekFrame(frameIndex - 1)} title="Previous Frame ([)">
              <ChevronLeft size={13} />
            </button>
            <button type="button" className="btn btn-xs btn-primary" onClick={handlePlayPause} title="Play / Pause Synced (Space)">
              {isPlaying ? <Pause size={12} /> : <Play size={12} />}
              <span>{isPlaying ? 'Pause' : 'Play'}</span>
            </button>
            <button type="button" className="btn btn-xs" onClick={() => seekFrame(frameIndex + 1)} title="Next Frame (])">
              <ChevronRight size={13} />
            </button>
            <select
              aria-label="Playback speed"
              className="select"
              style={{ minHeight: 26, padding: '2px 6px', fontSize: 12 }}
              value={speed}
              onChange={(e) => {
                const sp = Number(e.target.value);
                setSpeed(sp);
                if (origVideoRef.current) origVideoRef.current.playbackRate = sp;
                if (procVideoRef.current) procVideoRef.current.playbackRate = sp;
              }}
            >
              <option value={0.25}>0.25×</option>
              <option value={0.5}>0.5×</option>
              <option value={1}>1.0×</option>
              <option value={2}>2.0×</option>
            </select>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <span className="mono" style={{ fontSize: 12, color: 'var(--text-primary)' }}>
              {formatTimecode(frameIndex, fps)} · Frame {frameIndex}/{maxFrameIdx}
            </span>
            <input
              aria-label="Jump to frame"
              type="number"
              className="input mono"
              min={0}
              max={maxFrameIdx}
              style={{ width: 62, minHeight: 24, padding: '2px 6px', fontSize: 12 }}
              value={frameJumpText}
              onChange={(e) => setFrameJumpText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') seekFrame(Number(frameJumpText) || 0);
              }}
              onBlur={() => seekFrame(Number(frameJumpText) || 0)}
            />
            <button
              type="button"
              className="btn btn-xs"
              onClick={() => updateContextPatch({ timeline_open: !context.timeline_open })}
            >
              {context.timeline_open ? 'Hide Ruler' : 'Show Ruler'}
            </button>
          </div>
        </div>

        {context.timeline_open && (
          <div
            className="wb-timeline-ruler"
            role="slider"
            aria-label="Clip frame scrubber"
            aria-valuemin={0}
            aria-valuemax={maxFrameIdx}
            aria-valuenow={frameIndex}
            tabIndex={0}
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));
              seekFrame(Math.round(frac * maxFrameIdx));
            }}
          >
            {/* Completed Result Frame-Range Spans */}
            {timelineMarkers.map((mk, idx) => (
              <div
                key={mk.id}
                title={mk.label}
                style={{
                  position: 'absolute',
                  left: `${mk.startFrac * 100}%`,
                  width: `${mk.widthFrac * 100}%`,
                  top: 4 + (idx % 3) * 8,
                  height: 5,
                  borderRadius: 2,
                  background: mk.color,
                  opacity: activeResult?.result_id === mk.id ? 0.95 : 0.45,
                }}
              />
            ))}
            {/* Active Playhead */}
            <div
              style={{
                position: 'absolute',
                top: 0,
                bottom: 0,
                left: `${(frameIndex / Math.max(1, maxFrameIdx)) * 100}%`,
                width: 2,
                background: 'var(--text-primary)',
                pointerEvents: 'none',
              }}
            />
          </div>
        )}

        {annotationsOpen && activeSession && activeEvidence && (
          <div
            style={{
              borderTop: '1px solid var(--border-subtle)',
              paddingTop: 8,
              display: 'flex',
              flexDirection: 'column',
              gap: 6,
            }}
          >
            <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
              <span className="mono" style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                Frame #{frameIndex} Note:
              </span>
              <input
                type="text"
                className="input"
                style={{ flex: 1, minWidth: 180, minHeight: 26, fontSize: 12 }}
                placeholder="Enter non-destructive observation for current frame..."
                value={noteText}
                onChange={(e) => setNoteText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') handleAddAnnotation();
                }}
              />
              <input
                type="text"
                className="input"
                style={{ width: 120, minHeight: 26, fontSize: 12 }}
                placeholder="Author"
                value={noteAuthor}
                onChange={(e) => setNoteAuthor(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-xs btn-primary"
                disabled={annBusy || !noteText.trim()}
                onClick={handleAddAnnotation}
              >
                {annBusy ? 'Saving...' : 'Save Note'}
              </button>
            </div>
            {evidenceAnnotations.length > 0 && (
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', maxHeight: 74, overflowY: 'auto' }}>
                {evidenceAnnotations.map((a) => (
                  <div
                    key={a.annotation_id}
                    className="panel-elevated"
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 6,
                      padding: '3px 8px',
                      fontSize: 11.5,
                      borderRadius: 4,
                    }}
                  >
                    <button
                      type="button"
                      className="mono"
                      style={{ background: 'none', border: 'none', color: 'var(--status-warning)', cursor: 'pointer', padding: 0, fontWeight: 600 }}
                      onClick={() => seekFrame(a.frame_index)}
                      title="Jump to annotated frame"
                    >
                      #{a.frame_index}
                    </button>
                    <span>{a.note}</span>
                    <span style={{ color: 'var(--text-muted)', fontSize: 10.5 }}>({a.author})</span>
                    <button
                      type="button"
                      style={{ background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer', padding: 0 }}
                      onClick={() => handleDeleteAnnotation(a.annotation_id)}
                      title="Delete note"
                    >
                      <Trash2 size={11} />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
