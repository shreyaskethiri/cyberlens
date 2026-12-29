import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  ChevronLeft,
  ChevronRight,
  Crop,
  Maximize2,
  Minimize2,
  Pause,
  Play,
  RotateCcw,
  Square,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { workbenchApi } from '../api';
import { EvidenceItem } from '../types';
import { EmptyStatePanel } from './FeedbackPrimitives';
import { StatusBadge } from './ForensicBadges';

export type ViewerMode =
  | 'original'
  | 'processed'
  | 'side_by_side'
  | 'sync_playback'
  | 'slider'
  | 'overlay'
  | 'pixel_diff'
  | 'mask'
  | 'frame_step';

interface Props {
  sessionId?: string | null;
  evidence?: EvidenceItem | null;
  processedVideoUrl?: string | null;
  originalImageUrl?: string | null;
  processedImageUrl?: string | null;
  processedForFrame?: number | null;
  maskImageUrl?: string | null;
  initialMode?: ViewerMode;
  onFrameSelected?: (idx: number) => void;
  onRoiSelected?: (bbox: [number, number, number, number]) => void;
  onArtifactNote?: (msg: string) => void;
}

const MODE_OPTIONS: Array<{ id: ViewerMode; label: string }> = [
  { id: 'original', label: 'Original Footage' },
  { id: 'processed', label: 'Processed Output' },
  { id: 'side_by_side', label: 'Side-by-Side' },
  { id: 'sync_playback', label: 'Synced Playback' },
  { id: 'slider', label: 'Split Comparison' },
  { id: 'overlay', label: 'Overlay Blend' },
  { id: 'pixel_diff', label: 'Pixel Difference' },
  { id: 'mask', label: 'Mask Overlay' },
  { id: 'frame_step', label: 'Frame-by-Frame' },
];

export const ForensicMediaViewer: React.FC<Props> = ({
  sessionId,
  evidence,
  processedVideoUrl,
  originalImageUrl,
  processedImageUrl,
  processedForFrame = null,
  maskImageUrl,
  initialMode = 'original',
  onFrameSelected,
  onRoiSelected,
  onArtifactNote,
}) => {
  const [mode, setMode] = useState<ViewerMode>(initialMode);
  const [frameIndex, setFrameIndex] = useState(0);
  const [frameInput, setFrameInput] = useState('0');
  const [extractedFrameUrl, setExtractedFrameUrl] = useState<string | null>(null);
  const [speed, setSpeed] = useState(1);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [dragOrigin, setDragOrigin] = useState({ x: 0, y: 0 });
  const [roiMode, setRoiMode] = useState(false);
  const [roiStart, setRoiStart] = useState<{ x: number; y: number } | null>(null);
  const [roiBoxCss, setRoiBoxCss] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  const [sliderPct, setSliderPct] = useState(50);
  const [overlayAlpha, setOverlayAlpha] = useState(0.5);
  const [fullscreen, setFullscreen] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [diffResult, setDiffResult] = useState<any>(null);
  const [busyMsg, setBusyMsg] = useState<string | null>(null);
  const [proxyBroken, setProxyBroken] = useState(false);

  const origVideoRef = useRef<HTMLVideoElement | null>(null);
  const procVideoRef = useRef<HTMLVideoElement | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);

  const origProxyUrl = evidence?.proxy?.proxy_url || null;
  const effectiveOrigImg =
    (extractedFrameUrl && frameIndex > 0) ? extractedFrameUrl : originalImageUrl || extractedFrameUrl;
  const effectiveProcImg = processedImageUrl;
  const fps = evidence?.fps || 25;
  const maxFrames = evidence?.nb_frames ? Math.max(0, evidence.nb_frames - 1) : 500;

  const isStaleFramePreview =
    processedForFrame !== null &&
    processedForFrame !== undefined &&
    effectiveProcImg &&
    !processedVideoUrl &&
    frameIndex !== processedForFrame &&
    ['processed', 'side_by_side', 'slider', 'overlay'].includes(mode);

  useEffect(() => {
    setDiffResult(null);
    setProxyBroken(false);
    setExtractedFrameUrl(null);
    setFrameIndex(processedForFrame ?? 0);
    setFrameInput(String(processedForFrame ?? 0));
  }, [evidence?.evidence_id, origProxyUrl, originalImageUrl, processedImageUrl, processedForFrame]);

  useEffect(() => {
    setMode(initialMode);
  }, [initialMode]);

  const seekFrame = async (targetIdx: number) => {
    const clamped = Math.max(0, Math.min(maxFrames, targetIdx));
    setFrameIndex(clamped);
    setFrameInput(String(clamped));
    onFrameSelected?.(clamped);
    const tSec = clamped / fps;
    if (origVideoRef.current) origVideoRef.current.currentTime = tSec;
    if (procVideoRef.current) procVideoRef.current.currentTime = tSec;

    if (sessionId && evidence && (mode === 'frame_step' || mode === 'original' || !origProxyUrl)) {
      try {
        setBusyMsg(`Loading frame #${clamped}...`);
        const res = await workbenchApi.extractFrame(sessionId, evidence.evidence_id, clamped);
        setExtractedFrameUrl(res.url);
      } catch {
        // retain prior extracted frame if out of bounds
      } finally {
        setBusyMsg(null);
      }
    }
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === '[' || e.key === 'ArrowLeft') {
        e.preventDefault();
        seekFrame(frameIndex - 1);
      } else if (e.key === ']' || e.key === 'ArrowRight') {
        e.preventDefault();
        seekFrame(frameIndex + 1);
      } else if (e.key === ' ' && (origVideoRef.current || procVideoRef.current)) {
        e.preventDefault();
        handlePlayPause();
      } else if (e.key === '=' || e.key === '+') {
        setZoom((z) => Math.min(8, Number((z + 0.25).toFixed(2))));
      } else if (e.key === '-') {
        setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))));
      } else if (e.key === '0') {
        setZoom(1);
        setPan({ x: 0, y: 0 });
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  const handlePlayPause = () => {
    const v1 = origVideoRef.current;
    const v2 = procVideoRef.current;
    if (!v1 && !v2) return;
    if (isPlaying) {
      v1?.pause();
      v2?.pause();
      setIsPlaying(false);
    } else {
      if (v1) {
        v1.playbackRate = speed;
        v1.play().catch(() => {});
      }
      if (v2) {
        v2.playbackRate = speed;
        if (v1) v2.currentTime = v1.currentTime;
        v2.play().catch(() => {});
      }
      setIsPlaying(true);
    }
  };

  const handleStop = () => {
    origVideoRef.current?.pause();
    procVideoRef.current?.pause();
    setIsPlaying(false);
    seekFrame(0);
  };

  const handleComputeDiff = async () => {
    if (!effectiveOrigImg || !effectiveProcImg) return;
    setBusyMsg('Computing pixel-level difference...');
    try {
      const res = await workbenchApi.pixelDiff(effectiveOrigImg, effectiveProcImg, 4.0);
      setDiffResult(res);
      setMode('pixel_diff');
    } catch (e: any) {
      onArtifactNote?.(`Pixel difference failed: ${e.message}`);
    } finally {
      setBusyMsg(null);
    }
  };

  const handleExportSnapshot = async () => {
    if (!sessionId || !evidence) return;
    const src = mode === 'original' ? effectiveOrigImg : effectiveProcImg || effectiveOrigImg;
    if (!src) {
      await seekFrame(frameIndex);
      return;
    }
    try {
      const saved = await workbenchApi.exportSnapshot(sessionId, evidence.evidence_id, src, `mode_${mode}`, frameIndex);
      onArtifactNote?.(`Saved snapshot to workspace: ${saved.filename}`);
    } catch (e: any) {
      onArtifactNote?.(`Snapshot export failed: ${e.message}`);
    }
  };

  const finalizeRoiDrag = () => {
    if (!roiMode || !roiStart || !roiBoxCss || !viewportRef.current) {
      setRoiStart(null);
      return;
    }
    const imgEl = viewportRef.current.querySelector('img, video') as HTMLElement | null;
    if (imgEl && evidence?.width && evidence?.height && roiBoxCss.w > 6 && roiBoxCss.h > 6) {
      const rect = imgEl.getBoundingClientRect();
      const vpRect = viewportRef.current.getBoundingClientRect();
      const relX1 = Math.max(0, Math.min(1, (vpRect.left + roiBoxCss.x - rect.left) / Math.max(1, rect.width)));
      const relY1 = Math.max(0, Math.min(1, (vpRect.top + roiBoxCss.y - rect.top) / Math.max(1, rect.height)));
      const relX2 = Math.max(0, Math.min(1, (vpRect.left + roiBoxCss.x + roiBoxCss.w - rect.left) / Math.max(1, rect.width)));
      const relY2 = Math.max(0, Math.min(1, (vpRect.top + roiBoxCss.y + roiBoxCss.h - rect.top) / Math.max(1, rect.height)));
      const box: [number, number, number, number] = [
        Math.round(relX1 * evidence.width),
        Math.round(relY1 * evidence.height),
        Math.round(relX2 * evidence.width),
        Math.round(relY2 * evidence.height),
      ];
      onRoiSelected?.(box);
      onArtifactNote?.(`Selected region box: [${box.join(', ')}]`);
    }
    setRoiStart(null);
    setRoiMode(false);
  };

  const transformStyle: React.CSSProperties = {
    transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
    transformOrigin: 'center center',
    maxWidth: '100%',
    maxHeight: fullscreen ? '76vh' : 430,
    objectFit: 'contain',
    userSelect: 'none',
  };

  const renderCanvasContent = () => {
    if (!evidence && !effectiveOrigImg && !effectiveProcImg) {
      return (
        <div style={{ padding: 24, maxWidth: 460 }}>
          <EmptyStatePanel
            kind="no_footage"
            title="No footage loaded"
            description="Import a video file or generate a built-in test clip to inspect frames, run stabilization, or compare enhancement outputs."
          />
        </div>
      );
    }

    if (mode === 'original') {
      if (origProxyUrl && !proxyBroken) {
        return (
          <video
            key={origProxyUrl}
            ref={origVideoRef}
            src={origProxyUrl}
            style={transformStyle}
            controls
            playsInline
            onEnded={() => setIsPlaying(false)}
            onError={() => {
              setProxyBroken(true);
              seekFrame(0);
            }}
          />
        );
      }
      return effectiveOrigImg ? (
        <img src={effectiveOrigImg} alt="Decoded source frame" style={transformStyle} />
      ) : (
        <div style={{ padding: 28, color: 'var(--status-warning)', textAlign: 'center' }}>
          Browser proxy playback is unavailable for this container. Use Next/Prev frame buttons or Frame-by-Frame mode to inspect decoded frames.
        </div>
      );
    }

    if (mode === 'processed') {
      if (processedVideoUrl) {
        return <video ref={procVideoRef} src={processedVideoUrl} style={transformStyle} controls playsInline />;
      }
      if (effectiveProcImg) {
        return <img src={effectiveProcImg} alt="Processed frame output" style={transformStyle} />;
      }
      return (
        <div style={{ padding: 28, color: 'var(--text-secondary)', textAlign: 'center' }}>
          No processed output has been generated for this step yet. Run the operation to review the resulting frames.
        </div>
      );
    }

    if (mode === 'sync_playback' || mode === 'side_by_side') {
      const useVideo = mode === 'sync_playback' && origProxyUrl && processedVideoUrl;
      return (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, width: '100%', padding: 10 }}>
          <div style={{ background: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)', padding: 6, textAlign: 'center', borderRadius: 4 }}>
            <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 6 }}>Original Source</div>
            {useVideo ? (
              <video ref={origVideoRef} src={origProxyUrl!} style={{ ...transformStyle, maxHeight: 380 }} />
            ) : effectiveOrigImg ? (
              <img src={effectiveOrigImg} alt="Original frame" style={{ ...transformStyle, maxHeight: 380 }} />
            ) : origProxyUrl ? (
              <video ref={origVideoRef} src={origProxyUrl} style={{ ...transformStyle, maxHeight: 380 }} />
            ) : (
              <div style={{ padding: 28, color: 'var(--text-secondary)' }}>Original source unavailable</div>
            )}
          </div>
          <div style={{ background: 'var(--bg-canvas)', border: '1px solid var(--border-subtle)', padding: 6, textAlign: 'center', borderRadius: 4 }}>
            <div style={{ fontSize: 12, color: 'var(--text-primary)', marginBottom: 6, fontWeight: 600 }}>Processed Output</div>
            {useVideo ? (
              <video ref={procVideoRef} src={processedVideoUrl!} style={{ ...transformStyle, maxHeight: 380 }} />
            ) : effectiveProcImg ? (
              <img src={effectiveProcImg} alt="Processed output" style={{ ...transformStyle, maxHeight: 380 }} />
            ) : (
              <div style={{ padding: 28, color: 'var(--text-secondary)' }}>Run processing to compare processed output.</div>
            )}
          </div>
        </div>
      );
    }

    if (mode === 'slider') {
      if (!effectiveOrigImg || !effectiveProcImg) {
        return (
          <div style={{ padding: 28, color: 'var(--text-secondary)' }}>
            Split comparison requires both an original frame image and a processed frame image.
          </div>
        );
      }
      return (
        <div style={{ position: 'relative', display: 'inline-block', maxHeight: 430, overflow: 'hidden', border: '1px solid var(--border-subtle)' }}>
          <img src={effectiveOrigImg} alt="Original frame" style={{ ...transformStyle, display: 'block' }} />
          <div
            style={{
              position: 'absolute',
              inset: 0,
              clipPath: `inset(0 ${100 - sliderPct}% 0 0)`,
              pointerEvents: 'none',
            }}
          >
            <img src={effectiveProcImg} alt="Processed frame" style={{ ...transformStyle, display: 'block' }} />
          </div>
          <div
            style={{
              position: 'absolute',
              top: 0,
              bottom: 0,
              left: `${sliderPct}%`,
              width: 2,
              background: '#EBEBEB',
              pointerEvents: 'none',
            }}
          />
        </div>
      );
    }

    if (mode === 'overlay') {
      if (!effectiveOrigImg || !effectiveProcImg) {
        return <div style={{ padding: 28, color: 'var(--text-secondary)' }}>Overlay blend requires both original and processed frame images.</div>;
      }
      return (
        <div style={{ position: 'relative', display: 'inline-block', border: '1px solid var(--border-subtle)' }}>
          <img src={effectiveOrigImg} alt="Original base frame" style={{ ...transformStyle, display: 'block' }} />
          <img
            src={effectiveProcImg}
            alt="Processed overlay"
            style={{ ...transformStyle, position: 'absolute', top: 0, left: 0, opacity: overlayAlpha }}
          />
        </div>
      );
    }

    if (mode === 'pixel_diff') {
      if (diffResult?.url) {
        return (
          <div style={{ textAlign: 'center', padding: 10 }}>
            <img src={diffResult.url} alt="Amplified pixel difference visualization" style={transformStyle} />
            <div className="mono" style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 8 }}>
              max_abs_diff={diffResult.max_abs_diff} · mean_abs_diff={diffResult.mean_abs_diff} · changed_fraction={diffResult.changed_pixel_fraction}
            </div>
          </div>
        );
      }
      return (
        <div style={{ padding: 28, textAlign: 'center' }}>
          <p style={{ color: 'var(--text-secondary)', marginBottom: 12 }}>Compute exact pixel-level differences between original and processed frames.</p>
          <button type="button" className="btn btn-primary" onClick={handleComputeDiff} disabled={!effectiveOrigImg || !effectiveProcImg || Boolean(busyMsg)}>
            Compute Pixel Difference
          </button>
        </div>
      );
    }

    if (mode === 'mask') {
      if (!maskImageUrl) {
        return <div style={{ padding: 28, color: 'var(--text-secondary)' }}>No validity or region mask has been generated yet.</div>;
      }
      return <img src={maskImageUrl} alt="Validity or exclusion mask" style={transformStyle} />;
    }

    return (
      <div style={{ textAlign: 'center' }}>
        {extractedFrameUrl || effectiveOrigImg ? (
          <img src={extractedFrameUrl || effectiveOrigImg!} alt={`Frame ${frameIndex}`} style={transformStyle} />
        ) : (
          <div style={{ padding: 28, color: 'var(--text-secondary)' }}>Select Next Frame or enter a frame index to inspect decoded frame #{frameIndex}.</div>
        )}
      </div>
    );
  };

  return (
    <div
      className="panel"
      style={
        fullscreen
          ? { position: 'fixed', inset: 16, zIndex: 120, display: 'flex', flexDirection: 'column', padding: 14, gap: 10 }
          : { display: 'flex', flexDirection: 'column', padding: 12, gap: 10 }
      }
    >
      {/* Top Toolbar */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center', justifyContent: 'space-between' }}>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <select
            className="input"
            aria-label="Viewer display mode"
            value={mode}
            onChange={(e) => setMode(e.target.value as ViewerMode)}
          >
            {MODE_OPTIONS.map((m) => (
              <option key={m.id} value={m.id}>{m.label}</option>
            ))}
          </select>
          {mode !== 'original' && (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setMode('original')}
              title="Switch immediately back to original footage"
            >
              View Original
            </button>
          )}
          {evidence?.proxy?.label === 'VIEWING_PROXY_H264_NOT_ORIGINAL_EVIDENCE' && (
            <StatusBadge label="Viewing Proxy" tone="amber" title="Browser playback copy only — original source bytes are never modified" />
          )}
          {busyMsg && <StatusBadge label={busyMsg} tone="slate" />}
        </div>

        <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
          {onRoiSelected && (
            <button
              type="button"
              className={`btn btn-sm ${roiMode ? 'btn-primary' : ''}`}
              onClick={() => {
                setRoiMode((v) => !v);
                setRoiBoxCss(null);
              }}
              title="Drag across video frame to select a region of interest"
            >
              <Crop size={14} aria-hidden="true" /> {roiMode ? 'Draw Box on Frame...' : 'Select Region'}
            </button>
          )}
          <button type="button" className="btn btn-sm" onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))} aria-label="Zoom out" title="Zoom out (-)">
            <ZoomOut size={14} aria-hidden="true" />
          </button>
          <span className="mono" style={{ minWidth: 44, textAlign: 'center', color: 'var(--text-secondary)' }}>
            {Math.round(zoom * 100)}%
          </span>
          <button type="button" className="btn btn-sm" onClick={() => setZoom((z) => Math.min(8, Number((z + 0.25).toFixed(2))))} aria-label="Zoom in" title="Zoom in (+)">
            <ZoomIn size={14} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              setZoom(1);
              setPan({ x: 0, y: 0 });
              setRoiBoxCss(null);
            }}
            title="Reset zoom and pan (0)"
          >
            <RotateCcw size={14} aria-hidden="true" /> Fit
          </button>
          <button type="button" className="btn btn-sm" onClick={handleExportSnapshot} disabled={!sessionId || !evidence} title="Save PNG snapshot to workspace">
            <Camera size={14} aria-hidden="true" /> Snapshot
          </button>
          <button type="button" className="btn btn-sm" onClick={() => setFullscreen((f) => !f)} aria-label={fullscreen ? 'Exit fullscreen' : 'Fullscreen viewer'}>
            {fullscreen ? <Minimize2 size={14} aria-hidden="true" /> : <Maximize2 size={14} aria-hidden="true" />}
          </button>
        </div>
      </div>

      {/* Explicit Stale Frame Guard */}
      {isStaleFramePreview && (
        <div
          role="status"
          style={{
            padding: '8px 12px',
            borderRadius: 6,
            border: '1px solid var(--status-warning-border)',
            background: 'var(--status-warning-bg)',
            color: 'var(--status-warning)',
            fontSize: 13,
            display: 'flex',
            alignItems: 'center',
            gap: 8,
          }}
        >
          <AlertTriangle size={15} aria-hidden="true" />
          <span>
            Viewing source Frame #{frameIndex}, while the processed preview image is from Frame #{processedForFrame}. Re-run preview on Frame #{frameIndex} to avoid mismatching frames.
          </span>
        </div>
      )}

      {/* Mode Sliders */}
      {mode === 'slider' && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, fontSize: 13, color: 'var(--text-secondary)' }}>
          <label htmlFor="viewer-split-slider">Comparison Split: <span className="mono">{sliderPct}%</span></label>
          <input id="viewer-split-slider" type="range" min={0} max={100} value={sliderPct} onChange={(e) => setSliderPct(Number(e.target.value))} style={{ flex: 1 }} />
        </div>
      )}
      {mode === 'overlay' && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, fontSize: 13, color: 'var(--text-secondary)' }}>
          <label htmlFor="viewer-overlay-slider">Overlay Opacity: <span className="mono">{Math.round(overlayAlpha * 100)}%</span></label>
          <input id="viewer-overlay-slider" type="range" min={0} max={100} value={Math.round(overlayAlpha * 100)} onChange={(e) => setOverlayAlpha(Number(e.target.value) / 100)} style={{ flex: 1 }} />
        </div>
      )}

      {/* Deep Charcoal Video Canvas */}
      <div
        ref={viewportRef}
        onMouseDown={(e) => {
          if (roiMode && viewportRef.current) {
            const rect = viewportRef.current.getBoundingClientRect();
            const sx = e.clientX - rect.left;
            const sy = e.clientY - rect.top;
            setRoiStart({ x: sx, y: sy });
            setRoiBoxCss({ x: sx, y: sy, w: 0, h: 0 });
            return;
          }
          setDragging(true);
          setDragOrigin({ x: e.clientX - pan.x, y: e.clientY - pan.y });
        }}
        onMouseMove={(e) => {
          if (roiMode && roiStart && viewportRef.current) {
            const rect = viewportRef.current.getBoundingClientRect();
            const cx = e.clientX - rect.left;
            const cy = e.clientY - rect.top;
            setRoiBoxCss({
              x: Math.min(roiStart.x, cx),
              y: Math.min(roiStart.y, cy),
              w: Math.abs(cx - roiStart.x),
              h: Math.abs(cy - roiStart.y),
            });
            return;
          }
          if (dragging && zoom > 1) setPan({ x: e.clientX - dragOrigin.x, y: e.clientY - dragOrigin.y });
        }}
        onMouseUp={() => {
          if (roiMode && roiStart) finalizeRoiDrag();
          setDragging(false);
        }}
        onMouseLeave={() => {
          if (roiMode && roiStart) finalizeRoiDrag();
          setDragging(false);
        }}
        style={{
          position: 'relative',
          background: 'var(--bg-canvas)',
          border: '1px solid var(--border-subtle)',
          borderRadius: 6,
          minHeight: fullscreen ? '74vh' : 300,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          overflow: 'hidden',
          cursor: roiMode ? 'crosshair' : zoom > 1 ? 'grab' : 'default',
        }}
      >
        {renderCanvasContent()}
        {roiBoxCss && roiBoxCss.w > 2 && roiBoxCss.h > 2 && (
          <div
            style={{
              position: 'absolute',
              left: roiBoxCss.x,
              top: roiBoxCss.y,
              width: roiBoxCss.w,
              height: roiBoxCss.h,
              border: '2px dashed #EBEBEB',
              background: 'rgba(235, 235, 235, 0.12)',
              pointerEvents: 'none',
            }}
          />
        )}
      </div>

      {/* Transport & Timeline Controls */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center', justifyContent: 'space-between' }}>
        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
          <button type="button" className="btn btn-sm" onClick={handlePlayPause} disabled={!origProxyUrl && !processedVideoUrl} title="Play or Pause (Space)">
            {isPlaying ? <Pause size={14} aria-hidden="true" /> : <Play size={14} aria-hidden="true" />}
            <span>{isPlaying ? 'Pause' : 'Play'}</span>
          </button>
          <button type="button" className="btn btn-sm" onClick={handleStop} title="Stop and reset to Frame 0">
            <Square size={14} aria-hidden="true" /> Stop
          </button>
          <button type="button" className="btn btn-sm" onClick={() => seekFrame(frameIndex - 1)} title="Previous Frame ([ or Left Arrow)">
            <ChevronLeft size={14} aria-hidden="true" /> Prev
          </button>
          <button type="button" className="btn btn-sm" onClick={() => seekFrame(frameIndex + 1)} title="Next Frame (] or Right Arrow)">
            Next <ChevronRight size={14} aria-hidden="true" />
          </button>
        </div>

        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <label htmlFor="viewer-frame-input" className="mono" style={{ color: 'var(--text-secondary)' }}>Frame</label>
          <input
            id="viewer-frame-input"
            className="input mono"
            style={{ width: 68, minHeight: 32, padding: '4px 8px' }}
            value={frameInput}
            onChange={(e) => setFrameInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') seekFrame(Number(frameInput) || 0);
            }}
          />
          <button type="button" className="btn btn-sm" onClick={() => seekFrame(Number(frameInput) || 0)}>Go</button>
          <span className="mono" style={{ color: 'var(--text-secondary)' }}>t={(frameIndex / fps).toFixed(3)}s</span>
          <select
            className="input mono"
            aria-label="Playback speed"
            style={{ minHeight: 32, padding: '4px 8px' }}
            value={speed}
            onChange={(e) => {
              const s = Number(e.target.value);
              setSpeed(s);
              if (origVideoRef.current) origVideoRef.current.playbackRate = s;
              if (procVideoRef.current) procVideoRef.current.playbackRate = s;
            }}
          >
            <option value={0.25}>0.25x</option>
            <option value={0.5}>0.5x</option>
            <option value={1}>1.0x</option>
            <option value={2}>2.0x</option>
          </select>
          {effectiveOrigImg && effectiveProcImg && (
            <button type="button" className="btn btn-sm" onClick={handleComputeDiff}>Pixel Diff</button>
          )}
        </div>
      </div>
    </div>
  );
};
