import React, { useEffect, useRef, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Eye,
  Film,
  Grid,
  Maximize2,
  Pause,
  Play,
  SlidersHorizontal,
  ZoomIn,
} from 'lucide-react';
import type { PreviewResponse, ROIBox, VideoMetadata } from '../types';

interface Props {
  mediaId: string | null;
  meta: VideoMetadata | null;
  frameIndex: number;
  setFrameIndex: (idx: number) => void;
  roi: ROIBox | null;
  setRoi: (r: ROIBox | null) => void;
  preview: PreviewResponse | null;
  browserPlayableNative: boolean;
  proxyReady: boolean;
  onCreateProxy: () => void;
  busyPreview: boolean;
  onRunFramePreview: () => void;
}

type CompareMode = 'side_by_side' | 'wipe' | 'toggle' | 'diff' | 'video';
type ZoomLevel = 1 | 2 | 4 | 8;

export const DualViewerAndLoupe: React.FC<Props> = ({
  mediaId,
  meta,
  frameIndex,
  setFrameIndex,
  roi,
  setRoi,
  preview,
  browserPlayableNative,
  proxyReady,
  onCreateProxy,
  busyPreview,
  onRunFramePreview,
}) => {
  const [mode, setMode] = useState<CompareMode>('side_by_side');
  const [wipePct, setWipePct] = useState(50);
  const [showRawInToggle, setShowRawInToggle] = useState(false);
  const [diffUrl, setDiffUrl] = useState<string | null>(null);

  // Video transport
  const [playing, setPlaying] = useState(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  // ROI drawing state
  const [drawRoiMode, setDrawRoiMode] = useState(false);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [dragCurrent, setDragCurrent] = useState<{ x: number; y: number } | null>(null);
  const rawImgRef = useRef<HTMLImageElement | null>(null);

  // Section C: Pixel Loupe
  const [loupeZoom, setLoupeZoom] = useState<ZoomLevel>(4);
  const [pixelGrid, setPixelGrid] = useState(true);
  const [scaleMatchDisplay, setScaleMatchDisplay] = useState(true);
  const [inspectPt, setInspectPt] = useState<{ rx: number; ry: number }>({ rx: 0.5, ry: 0.5 });
  const [pixelReadout, setPixelReadout] = useState<{ x: number; y: number; rawRgb: string; restRgb: string } | null>(null);
  const loupeRawCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const loupeRestCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const totalFrames = Math.max(1, meta?.frame_count || 1);
  const rawFrameUrl = mediaId ? `/api/media/${mediaId}/frame/${frameIndex}` : '';
  const hasMatchingPreview = preview !== null && preview.media_id === mediaId && preview.source_frame_index === frameIndex;
  const hasAnyPreviewForMedia = preview !== null && preview.media_id === mediaId;
  const stalePreview = hasAnyPreviewForMedia && preview!.source_frame_index !== frameIndex;

  // Build |After - Before| visual amplification map cleanly on canvas
  useEffect(() => {
    if (!preview || mode !== 'diff') {
      setDiffUrl(null);
      return;
    }
    const i1 = new Image();
    const i2 = new Image();
    let loaded = 0;
    const onLoad = () => {
      loaded += 1;
      if (loaded < 2) return;
      const w = i1.naturalWidth || 1;
      const h = i1.naturalHeight || 1;
      const c1 = document.createElement('canvas');
      const c2 = document.createElement('canvas');
      c1.width = w; c1.height = h;
      c2.width = w; c2.height = h;
      const g1 = c1.getContext('2d')!;
      const g2 = c2.getContext('2d')!;
      g1.drawImage(i1, 0, 0, w, h);
      g2.drawImage(i2, 0, 0, w, h);
      const d1 = g1.getImageData(0, 0, w, h).data;
      const d2 = g2.getImageData(0, 0, w, h).data;
      const out = g1.createImageData(w, h);
      for (let i = 0; i < d1.length; i += 4) {
        out.data[i] = Math.min(255, Math.abs(d2[i] - d1[i]) * 5);
        out.data[i + 1] = Math.min(255, Math.abs(d2[i + 1] - d1[i + 1]) * 5);
        out.data[i + 2] = Math.min(255, Math.abs(d2[i + 2] - d1[i + 2]) * 5);
        out.data[i + 3] = 255;
      }
      g1.putImageData(out, 0, 0);
      setDiffUrl(c1.toDataURL('image/png'));
    };
    i1.onload = onLoad;
    i2.onload = onLoad;
    i1.src = preview.raw_png_b64;
    i2.src = preview.restored_png_b64;
  }, [preview, mode]);

  // Draw synchronized Section C Pixel Loupe
  useEffect(() => {
    const rawSrc = preview?.media_id === mediaId ? preview.raw_png_b64 : rawFrameUrl;
    const restSrc = preview?.media_id === mediaId ? preview.restored_png_b64 : '';
    if (!rawSrc) return;

    const rawImg = new Image();
    rawImg.crossOrigin = 'anonymous';
    rawImg.onload = () => {
      const cvRaw = loupeRawCanvasRef.current;
      if (!cvRaw) return;
      const cw = 320;
      const ch = 180;
      cvRaw.width = cw;
      cvRaw.height = ch;
      const ctx = cvRaw.getContext('2d')!;
      ctx.imageSmoothingEnabled = !pixelGrid;
      const patchW = Math.max(8, cw / loupeZoom);
      const patchH = Math.max(6, ch / loupeZoom);
      const cx = Math.round(inspectPt.rx * rawImg.naturalWidth);
      const cy = Math.round(inspectPt.ry * rawImg.naturalHeight);
      const sx = Math.max(0, Math.min(rawImg.naturalWidth - patchW, cx - patchW / 2));
      const sy = Math.max(0, Math.min(rawImg.naturalHeight - patchH, cy - patchH / 2));
      ctx.clearRect(0, 0, cw, ch);
      ctx.drawImage(rawImg, sx, sy, patchW, patchH, 0, 0, cw, ch);
      ctx.strokeStyle = 'rgba(56,189,248,0.8)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cw / 2, 0); ctx.lineTo(cw / 2, ch);
      ctx.moveTo(0, ch / 2); ctx.lineTo(cw, ch / 2);
      ctx.stroke();

      // Sample center pixel RGB cleanly
      const tmp = document.createElement('canvas');
      tmp.width = 1; tmp.height = 1;
      const tg = tmp.getContext('2d')!;
      tg.drawImage(rawImg, cx, cy, 1, 1, 0, 0, 1, 1);
      const p1 = tg.getImageData(0, 0, 1, 1).data;
      const rawRgbStr = `${p1[0]},${p1[1]},${p1[2]}`;

      if (restSrc && loupeRestCanvasRef.current) {
        const restImg = new Image();
        restImg.onload = () => {
          const cvRest = loupeRestCanvasRef.current;
          if (!cvRest) return;
          cvRest.width = cw;
          cvRest.height = ch;
          const rctx = cvRest.getContext('2d')!;
          rctx.imageSmoothingEnabled = !pixelGrid;
          const scX = restImg.naturalWidth / Math.max(1, rawImg.naturalWidth);
          const scY = restImg.naturalHeight / Math.max(1, rawImg.naturalHeight);
          const rPatchW = scaleMatchDisplay ? patchW * scX : Math.max(8, cw / loupeZoom);
          const rPatchH = scaleMatchDisplay ? patchH * scY : Math.max(6, ch / loupeZoom);
          const rCx = Math.round(inspectPt.rx * restImg.naturalWidth);
          const rCy = Math.round(inspectPt.ry * restImg.naturalHeight);
          const rSx = Math.max(0, Math.min(restImg.naturalWidth - rPatchW, rCx - rPatchW / 2));
          const rSy = Math.max(0, Math.min(restImg.naturalHeight - rPatchH, rCy - rPatchH / 2));
          rctx.clearRect(0, 0, cw, ch);
          rctx.drawImage(restImg, rSx, rSy, rPatchW, rPatchH, 0, 0, cw, ch);
          rctx.strokeStyle = 'rgba(20,184,166,0.85)';
          rctx.beginPath();
          rctx.moveTo(cw / 2, 0); rctx.lineTo(cw / 2, ch);
          rctx.moveTo(0, ch / 2); rctx.lineTo(cw, ch / 2);
          rctx.stroke();

          const tmp2 = document.createElement('canvas');
          tmp2.width = 1; tmp2.height = 1;
          const tg2 = tmp2.getContext('2d')!;
          tg2.drawImage(restImg, rCx, rCy, 1, 1, 0, 0, 1, 1);
          const p2 = tg2.getImageData(0, 0, 1, 1).data;
          setPixelReadout({ x: cx, y: cy, rawRgb: rawRgbStr, restRgb: `${p2[0]},${p2[1]},${p2[2]}` });
        };
        restImg.src = restSrc;
      } else {
        setPixelReadout({ x: cx, y: cy, rawRgb: rawRgbStr, restRgb: '--' });
      }
    };
    rawImg.src = rawSrc;
  }, [mediaId, rawFrameUrl, preview, loupeZoom, pixelGrid, scaleMatchDisplay, inspectPt]);

  const toImgCoords = (e: React.MouseEvent<HTMLImageElement>) => {
    const el = rawImgRef.current;
    if (!el || !meta) return { px: 0, py: 0, rx: 0.5, ry: 0.5 };
    const rect = el.getBoundingClientRect();
    const rx = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const ry = Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height)));
    const refW = preview && !preview.roi_stitched_to_canvas && preview.roi_applied ? preview.raw_width : meta.width;
    const refH = preview && !preview.roi_stitched_to_canvas && preview.roi_applied ? preview.raw_height : meta.height;
    return { px: Math.round(rx * refW), py: Math.round(ry * refH), rx, ry };
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLImageElement>) => {
    const pt = toImgCoords(e);
    setInspectPt({ rx: pt.rx, ry: pt.ry });
    if (drawRoiMode && meta) {
      setDragStart({ x: Math.round(pt.rx * meta.width), y: Math.round(pt.ry * meta.height) });
      setDragCurrent({ x: Math.round(pt.rx * meta.width), y: Math.round(pt.ry * meta.height) });
    }
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLImageElement>) => {
    if (!drawRoiMode || !dragStart || !meta) return;
    const pt = toImgCoords(e);
    setDragCurrent({ x: Math.round(pt.rx * meta.width), y: Math.round(pt.ry * meta.height) });
  };

  const handleMouseUp = () => {
    if (drawRoiMode && dragStart && dragCurrent) {
      const x = Math.min(dragStart.x, dragCurrent.x);
      const y = Math.min(dragStart.y, dragCurrent.y);
      const w = Math.abs(dragCurrent.x - dragStart.x);
      const h = Math.abs(dragCurrent.y - dragStart.y);
      if (w >= 16 && h >= 16) {
        setRoi({ x, y, w, h });
      }
      setDragStart(null);
      setDragCurrent(null);
      setDrawRoiMode(false);
    }
  };

  const togglePlay = () => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      v.play();
      setPlaying(true);
    } else {
      v.pause();
      setPlaying(false);
    }
  };

  const displayRawSrc = hasMatchingPreview ? preview!.raw_png_b64 : rawFrameUrl;
  const displayRestSrc = hasAnyPreviewForMedia ? preview!.restored_png_b64 : '';

  return (
    <div className="card">
      <h2>
        <span className="row">
          <Eye size={15} /> Section B — Synchronized Dual / Wipe / Toggle Viewer
          {meta && (
            <span className="mono muted">
              ({meta.width}x{meta.height} · {meta.bit_depth}-bit {meta.codec.toUpperCase()} · {meta.fps}fps)
            </span>
          )}
        </span>
        <span className="row">
          {(['side_by_side', 'wipe', 'toggle', 'diff', 'video'] as CompareMode[]).map((m) => (
            <button
              key={m}
              className={mode === m ? 'primary' : ''}
              style={{ padding: '4px 8px', fontSize: 11.5 }}
              onClick={() => setMode(m)}
            >
              {m === 'side_by_side' ? 'Side-by-Side' : m === 'wipe' ? 'Wipe' : m === 'toggle' ? 'Toggle' : m === 'diff' ? '|Diff| x5' : 'Video Player'}
            </button>
          ))}
        </span>
      </h2>

      {/* Frame Transport & ROI Controls */}
      <div className="row" style={{ marginBottom: 10, justifyContent: 'space-between' }}>
        <div className="row">
          <button disabled={!mediaId || frameIndex <= 0} onClick={() => setFrameIndex(Math.max(0, frameIndex - 1))}>
            <ChevronLeft size={14} /> Prev
          </button>
          <span className="mono">
            Frame <strong>{frameIndex}</strong> / {totalFrames - 1}
          </span>
          <button disabled={!mediaId || frameIndex >= totalFrames - 1} onClick={() => setFrameIndex(Math.min(totalFrames - 1, frameIndex + 1))}>
            Next <ChevronRight size={14} />
          </button>
          <input
            type="range"
            min={0}
            max={Math.max(0, totalFrames - 1)}
            value={frameIndex}
            disabled={!mediaId}
            onChange={(e) => setFrameIndex(Number(e.target.value))}
            style={{ width: 160 }}
          />
          <button className="primary" disabled={!mediaId || busyPreview} onClick={onRunFramePreview}>
            {busyPreview ? 'Restoring...' : `Restore Frame #${frameIndex}`}
          </button>
        </div>

        <div className="row">
          <button
            className={drawRoiMode ? 'warn-btn' : ''}
            disabled={!mediaId}
            onClick={() => setDrawRoiMode(!drawRoiMode)}
            title="Drag directly on the Raw image to crop an ROI (ideal for plates/faces/signs)"
          >
            <Crosshair size={13} /> {drawRoiMode ? 'Dragging ROI on Raw...' : 'Draw ROI'}
          </button>
          {roi && (
            <span className="mono pill pill-standalone">
              ROI {roi.x},{roi.y} [{roi.w}x{roi.h}]
              <button
                onClick={() => setRoi(null)}
                style={{ padding: '0 4px', marginLeft: 4, fontSize: 10, borderRadius: 4 }}
              >
                ×
              </button>
            </span>
          )}
        </div>
      </div>

      {/* CRITICAL Anti-Stale Frame Banner */}
      {stalePreview && (
        <div
          style={{
            background: 'rgba(217, 119, 6, 0.16)',
            border: '1px solid #d97706',
            color: '#fde68a',
            padding: '6px 10px',
            borderRadius: 6,
            marginBottom: 8,
            fontSize: 12,
          }}
        >
          Restored pane still holds Frame <strong>#{preview!.source_frame_index}</strong>, while Raw pane scrubbed to Frame <strong>#{frameIndex}</strong>. Click <strong>Restore Frame #{frameIndex}</strong> to refresh.
        </div>
      )}

      {!mediaId ? (
        <div className="frame-box muted">Load or upload an MP4/AVI video clip in Section A to inspect frames.</div>
      ) : mode === 'video' ? (
        <div className="frame-box" style={{ flexDirection: 'column', padding: 10 }}>
          {!browserPlayableNative && !proxyReady ? (
            <div className="row" style={{ flexDirection: 'column', padding: 18 }}>
              <p className="muted">
                Source uses <strong className="mono">{meta?.codec} ({meta?.pix_fmt})</strong> which Chromium may not decode natively inside &lt;video&gt;.
              </p>
              <button className="primary" onClick={onCreateProxy}>
                <Film size={14} /> Build 8-bit H.264 Viewing Proxy
              </button>
            </div>
          ) : (
            <>
              <video
                ref={videoRef}
                controls
                style={{ maxHeight: 440, maxWidth: '100%' }}
                src={`/api/media/${mediaId}/stream?proxy=${proxyReady ? 1 : 0}`}
              />
              <div className="row" style={{ marginTop: 8 }}>
                <button onClick={togglePlay}>{playing ? <Pause size={13} /> : <Play size={13} />} {playing ? 'Pause' : 'Play'}</button>
                <span className="muted mono">HTTP 206 Byte-Range streaming active</span>
              </div>
            </>
          )}
        </div>
      ) : mode === 'side_by_side' ? (
        <div className="dual-stage">
          <div className="frame-box" style={{ flexDirection: 'column' }}>
            <div style={{ width: '100%', padding: '4px 8px', background: '#0e1422', borderBottom: '1px solid var(--border)', display: 'flex', justifyContent: 'space-between' }}>
              <span className="mono">RAW INPUT · Frame #{frameIndex}</span>
              <span className="mono muted">{preview && !preview.roi_stitched_to_canvas && preview.roi_applied ? `${preview.raw_width}x${preview.raw_height} crop` : `${meta?.width}x${meta?.height}`}</span>
            </div>
            <div style={{ position: 'relative', display: 'inline-block' }}>
              <img
                ref={rawImgRef}
                src={displayRawSrc}
                className={pixelGrid ? 'pixelated' : ''}
                style={{ cursor: drawRoiMode ? 'crosshair' : 'zoom-in' }}
                onMouseDown={handleMouseDown}
                onMouseMove={handleMouseMove}
                onMouseUp={handleMouseUp}
                draggable={false}
              />
              {roi && meta && (!preview || preview.roi_stitched_to_canvas || stalePreview) && (
                <div
                  style={{
                    position: 'absolute',
                    left: `${(roi.x / meta.width) * 100}%`,
                    top: `${(roi.y / meta.height) * 100}%`,
                    width: `${(roi.w / meta.width) * 100}%`,
                    height: `${(roi.h / meta.height) * 100}%`,
                    border: '2px solid #38bdf8',
                    boxShadow: '0 0 0 9999px rgba(0,0,0,0.22)',
                    pointerEvents: 'none',
                  }}
                />
              )}
              {dragStart && dragCurrent && meta && (
                <div
                  style={{
                    position: 'absolute',
                    left: `${(Math.min(dragStart.x, dragCurrent.x) / meta.width) * 100}%`,
                    top: `${(Math.min(dragStart.y, dragCurrent.y) / meta.height) * 100}%`,
                    width: `${(Math.abs(dragCurrent.x - dragStart.x) / meta.width) * 100}%`,
                    height: `${(Math.abs(dragCurrent.y - dragStart.y) / meta.height) * 100}%`,
                    border: '2px dashed #f59e0b',
                    pointerEvents: 'none',
                  }}
                />
              )}
            </div>
          </div>

          <div className="frame-box" style={{ flexDirection: 'column', opacity: stalePreview ? 0.55 : 1 }}>
            <div style={{ width: '100%', padding: '4px 8px', background: '#0e1422', borderBottom: '1px solid var(--border)', display: 'flex', justifyContent: 'space-between' }}>
              <span className="mono">
                M6 RESTORED {hasAnyPreviewForMedia ? `· Frame #${preview!.source_frame_index} (${preview!.scale_factor}x)` : ''}
              </span>
              {hasAnyPreviewForMedia && (
                <span className={`pill ${preview!.effective_tier === 'lead' ? 'pill-lead' : 'pill-evidentiary'}`} style={{ padding: '1px 7px', fontSize: 10 }}>
                  {preview!.effective_tier.toUpperCase()} · {preview!.output_width}x{preview!.output_height}
                </span>
              )}
            </div>
            {displayRestSrc ? (
              <img
                src={displayRestSrc}
                className={pixelGrid ? 'pixelated' : ''}
                onClick={(e) => {
                  const rect = (e.currentTarget as HTMLImageElement).getBoundingClientRect();
                  setInspectPt({
                    rx: Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width))),
                    ry: Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height))),
                  });
                }}
              />
            ) : (
              <div className="muted" style={{ padding: 30 }}>Click <strong>Restore Frame #{frameIndex}</strong> to run M6 preview.</div>
            )}
          </div>
        </div>
      ) : mode === 'wipe' ? (
        <div>
          <div className="row" style={{ marginBottom: 6 }}>
            <SlidersHorizontal size={13} /> Wipe Split ({wipePct}%)
            <input type="range" min={0} max={100} value={wipePct} onChange={(e) => setWipePct(Number(e.target.value))} style={{ flex: 1 }} />
          </div>
          <div className="frame-box" style={{ position: 'relative', overflow: 'hidden', minHeight: 320 }}>
            <img src={displayRawSrc} style={{ width: '100%', objectFit: 'contain' }} />
            {displayRestSrc && (
              <img
                src={displayRestSrc}
                style={{
                  position: 'absolute',
                  inset: 0,
                  margin: 'auto',
                  width: '100%',
                  height: '100%',
                  objectFit: 'contain',
                  clipPath: `inset(0 ${100 - wipePct}% 0 0)`,
                }}
              />
            )}
          </div>
        </div>
      ) : mode === 'toggle' ? (
        <div>
          <div className="row" style={{ marginBottom: 6 }}>
            <button className={showRawInToggle ? 'primary' : ''} onClick={() => setShowRawInToggle(true)}>Show RAW</button>
            <button className={!showRawInToggle ? 'primary' : ''} onClick={() => setShowRawInToggle(false)} disabled={!displayRestSrc}>Show M6 RESTORED</button>
          </div>
          <div className="frame-box">
            <img src={showRawInToggle || !displayRestSrc ? displayRawSrc : displayRestSrc} className={pixelGrid ? 'pixelated' : ''} />
          </div>
        </div>
      ) : (
        <div className="frame-box" style={{ flexDirection: 'column' }}>
          <div className="mono muted" style={{ padding: 6 }}>|Restored - Raw| × 5 Amplified Difference (Structural Shift Check)</div>
          {diffUrl ? <img src={diffUrl} /> : <div className="muted" style={{ padding: 30 }}>Restore a frame first to compute |Diff|.</div>}
        </div>
      )}

      {/* Section C: Precision Pixel Loupe */}
      <div style={{ marginTop: 12, paddingTop: 10, borderTop: '1px solid var(--border)' }}>
        <div className="row" style={{ justifyContent: 'space-between', marginBottom: 6 }}>
          <span className="row" style={{ fontWeight: 700 }}>
            <ZoomIn size={14} /> Section C — Pixel Loupe (Click anywhere on image to inspect pixels)
            {pixelReadout && (
              <span className="mono muted">
                @(x={pixelReadout.x}, y={pixelReadout.y}) · Raw RGB({pixelReadout.rawRgb}) · Restored RGB({pixelReadout.restRgb})
              </span>
            )}
          </span>
          <div className="row">
            {([1, 2, 4, 8] as ZoomLevel[]).map((z) => (
              <button
                key={z}
                className={loupeZoom === z ? 'primary' : ''}
                style={{ padding: '3px 7px', fontSize: 11 }}
                onClick={() => setLoupeZoom(z)}
              >
                {z}x
              </button>
            ))}
            <button
              className={pixelGrid ? 'primary' : ''}
              style={{ padding: '3px 8px', fontSize: 11 }}
              onClick={() => setPixelGrid(!pixelGrid)}
            >
              <Grid size={12} /> Nearest-Neighbor
            </button>
            <button
              className={scaleMatchDisplay ? 'primary' : ''}
              style={{ padding: '3px 8px', fontSize: 11 }}
              onClick={() => setScaleMatchDisplay(!scaleMatchDisplay)}
              title="Match spatial field-of-view across Raw 1x vs SR 2x/4x outputs"
            >
              <Maximize2 size={12} /> {scaleMatchDisplay ? 'FOV Matched' : 'Native 1:1 Px'}
            </button>
          </div>
        </div>

        <div className="loupe-row">
          <div className="loupe-box">
            <div className="mono muted" style={{ marginBottom: 4 }}>RAW LOUPE ({loupeZoom}x)</div>
            <canvas ref={loupeRawCanvasRef} className="loupe-canvas" />
          </div>
          <div className="loupe-box">
            <div className="mono muted" style={{ marginBottom: 4 }}>
              RESTORED LOUPE ({loupeZoom}x · {preview?.scale_factor ? `${preview.scale_factor}x SR` : '1x'})
            </div>
            <canvas ref={loupeRestCanvasRef} className="loupe-canvas" />
          </div>
        </div>
      </div>
    </div>
  );
};
