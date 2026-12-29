import React, { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Crop,
  Eye,
  Film,
  Image as ImageIcon,
  Maximize2,
  Minimize2,
  Move,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  SplitSquareHorizontal,
  Trash2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { Badge, Button, SegmentedControl } from "../../design-system";
import { useM5Workbench } from "../../state/M5WorkbenchContext";

export const VideoComparisonViewer: React.FC = () => {
  const {
    video,
    preview,
    isPreviewFreshForFrameAndRecipe,
    previewStaleReason,
    activeJob,
    currentFrame,
    setCurrentFrame,
    roi,
    setRoi,
    runFramePreview,
    busyMsg,
  } = useM5Workbench();

  const stageRef = useRef<HTMLDivElement>(null);
  const frameBoxRef = useRef<HTMLDivElement>(null);
  const rawVidRef = useRef<HTMLVideoElement>(null);
  const enhVidRef = useRef<HTMLVideoElement>(null);

  const [viewMode, setViewMode] = useState<"side" | "wipe" | "toggle">("side");
  const [sourceKind, setSourceKind] = useState<"frame" | "video_job">("frame");
  const [wipePct, setWipePct] = useState(50);
  const [toggleOrig, setToggleOrig] = useState(false);

  // Zoom & Pan state
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [panStart, setPanStart] = useState<{ mx: number; my: number; px: number; py: number } | null>(null);

  // ROI Selection
  const [roiDrawActive, setRoiDrawActive] = useState(false);
  const [dragBox, setDragBox] = useState<{ sx: number; sy: number; cx: number; cy: number } | null>(null);

  // Playback & Transport
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1.0);
  const [fullscreen, setFullscreen] = useState(false);

  const meta = video?.metadata;
  const fps = meta && meta.fps > 0 ? meta.fps : 25;
  const totalFrames = Math.max(1, meta?.frame_count || 1);

  const hasJobVideo = Boolean(activeJob?.status === "COMPLETED" && activeJob?.browser_video_path);
  const jobCoversCurrentFrame =
    hasJobVideo &&
    activeJob != null &&
    currentFrame >= Number(activeJob.start_frame || 0) &&
    (activeJob.end_frame == null || currentFrame <= Number(activeJob.end_frame));

  const enhAvailableFrame = Boolean(preview);
  const activeEnhancedAvailable = sourceKind === "video_job" ? hasJobVideo : enhAvailableFrame;

  useEffect(() => {
    if (hasJobVideo) {
      setSourceKind("video_job");
    } else if (preview) {
      setSourceKind("frame");
    }
  }, [hasJobVideo, preview?.enhanced_image_url]);

  useEffect(() => {
    const onFsChange = () => setFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

  // Reset pan when returning to 1x
  useEffect(() => {
    if (zoom <= 1.01) {
      setPan({ x: 0, y: 0 });
    }
  }, [zoom]);

  // Synchronized frame playback timer (advances timeline in frame mode)
  useEffect(() => {
    if (!video || !playing || sourceKind === "video_job") return;
    const intervalMs = Math.max(30, Math.round(1000 / (fps * speed)));
    const id = window.setInterval(() => {
      setCurrentFrame((currentFrame + 1) % totalFrames);
    }, intervalMs);
    return () => window.clearInterval(id);
  }, [video, playing, sourceKind, fps, speed, currentFrame, totalFrames, setCurrentFrame]);

  useEffect(() => {
    if (rawVidRef.current) rawVidRef.current.playbackRate = speed;
    if (enhVidRef.current) enhVidRef.current.playbackRate = speed;
  }, [speed, sourceKind, viewMode]);

  const seekVideos = (targetFrame: number) => {
    const t = Math.max(0, targetFrame) / fps;
    if (rawVidRef.current && Math.abs(rawVidRef.current.currentTime - t) > 0.04) {
      rawVidRef.current.currentTime = t;
    }
    if (enhVidRef.current && activeJob) {
      const offsetT = Math.max(0, targetFrame - (activeJob.start_frame || 0)) / fps;
      if (Math.abs(enhVidRef.current.currentTime - offsetT) > 0.04) {
        enhVidRef.current.currentTime = offsetT;
      }
    }
  };

  const togglePlay = () => {
    const next = !playing;
    setPlaying(next);
    if (sourceKind === "video_job") {
      if (next) {
        rawVidRef.current?.play().catch(() => {});
        enhVidRef.current?.play().catch(() => {});
      } else {
        rawVidRef.current?.pause();
        enhVidRef.current?.pause();
      }
    }
  };

  const stepFrame = (delta: number) => {
    setPlaying(false);
    rawVidRef.current?.pause();
    enhVidRef.current?.pause();
    const nf = Math.max(0, Math.min(totalFrames - 1, currentFrame + delta));
    setCurrentFrame(nf);
    seekVideos(nf);
  };

  const seekToFrame = (f: number) => {
    const clamped = Math.max(0, Math.min(totalFrames - 1, f));
    setCurrentFrame(clamped);
    seekVideos(clamped);
  };

  // Keyboard shortcuts: Space (Play/Pause), Left/Right (Step frame)
  useEffect(() => {
    if (!video) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") return;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepFrame(-1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        stepFrame(1);
      } else if (e.key === " ") {
        e.preventDefault();
        togglePlay();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  });

  // If no footage loaded, present quiet clean empty viewport inviting upload/sample
  if (!video || !meta) {
    return (
      <div
        style={{
          flex: 1,
          minHeight: 420,
          margin: 12,
          background: "var(--bg-canvas)",
          border: "1px solid var(--border-subtle)",
          borderRadius: "var(--radius-lg)",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          padding: 32,
          textAlign: "center",
        }}
      >
        <div
          style={{
            width: 48,
            height: 48,
            borderRadius: "var(--radius-lg)",
            background: "var(--bg-panel)",
            border: "1px solid var(--border-subtle)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            marginBottom: 14,
          }}
        >
          <Film size={22} color="var(--accent)" />
        </div>
        <h2 style={{ margin: "0 0 6px", fontSize: 18, fontWeight: 600, color: "var(--text-primary)" }}>
          Load Evidence Footage to Inspect & Enhance
        </h2>
        <p style={{ margin: 0, maxWidth: 460, fontSize: 13, color: "var(--text-secondary)" }}>
          Drop an MP4, H.265/HEVC, MKV, or AVI file in the sidebar or select a calibrated sample clip. Original evidence remains read-only with verified SHA-256 checksums.
        </p>
      </div>
    );
  }

  const rawFrameUrl = `/api/videos/${video.video_id}/frame/${currentFrame}`;
  const rawStreamUrl = `/api/videos/${video.video_id}/stream`;
  // Exact frame match enforcement: never render an enhanced PNG silently if frame_index doesn't match without flagging,
  // and let user clearly inspect or click "Update Preview"
  const enhFrameUrl = preview ? preview.enhanced_image_url : null;
  const enhStreamUrl = activeJob ? `/api/jobs/${activeJob.job_id}/stream` : null;

  const fmtTime = (frameIdx: number) => {
    const sec = frameIdx / fps;
    const mins = Math.floor(sec / 60);
    const rem = (sec % 60).toFixed(2).padStart(5, "0");
    return `${String(mins).padStart(2, "0")}:${rem}`;
  };

  const toggleFullscreen = async () => {
    try {
      if (!document.fullscreenElement && stageRef.current) {
        await stageRef.current.requestFullscreen();
      } else if (document.fullscreenElement) {
        await document.exitFullscreen();
      }
    } catch {
      setFullscreen((f) => !f);
    }
  };

  // Mouse handlers on viewport for either ROI draw OR Zoom Panning
  const handleStageMouseDown = (e: React.MouseEvent) => {
    if (!frameBoxRef.current) return;
    if (roiDrawActive) {
      const rect = frameBoxRef.current.getBoundingClientRect();
      const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
      const y = Math.max(0, Math.min(rect.height, e.clientY - rect.top));
      setDragBox({ sx: x, sy: y, cx: x, cy: y });
      return;
    }
    if (zoom > 1.01) {
      setPanStart({ mx: e.clientX, my: e.clientY, px: pan.x, py: pan.y });
    }
  };

  const handleStageMouseMove = (e: React.MouseEvent) => {
    if (roiDrawActive && dragBox && frameBoxRef.current) {
      const rect = frameBoxRef.current.getBoundingClientRect();
      const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
      const y = Math.max(0, Math.min(rect.height, e.clientY - rect.top));
      setDragBox({ ...dragBox, cx: x, cy: y });
      return;
    }
    if (panStart) {
      const dx = e.clientX - panStart.mx;
      const dy = e.clientY - panStart.my;
      setPan({ x: panStart.px + dx, y: panStart.py + dy });
    }
  };

  const handleStageMouseUp = () => {
    if (roiDrawActive && dragBox && frameBoxRef.current) {
      const rect = frameBoxRef.current.getBoundingClientRect();
      const x0 = Math.min(dragBox.sx, dragBox.cx);
      const y0 = Math.min(dragBox.sy, dragBox.cy);
      const x1 = Math.max(dragBox.sx, dragBox.cx);
      const y1 = Math.max(dragBox.sy, dragBox.cy);
      if (x1 - x0 > 12 && y1 - y0 > 12) {
        const rx = Math.round((x0 / rect.width) * meta.width);
        const ry = Math.round((y0 / rect.height) * meta.height);
        const rw = Math.max(16, Math.round(((x1 - x0) / rect.width) * meta.width));
        const rh = Math.max(16, Math.round(((y1 - y0) / rect.height) * meta.height));
        setRoi([rx, ry, Math.min(meta.width - rx, rw), Math.min(meta.height - ry, rh)]);
      }
      setDragBox(null);
      setRoiDrawActive(false);
    }
    setPanStart(null);
  };

  const mediaTransform: React.CSSProperties = {
    transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
    transformOrigin: "center center",
    transition: panStart ? "none" : "transform 0.12s ease",
  };

  const renderFrameMedia = (url: string, alt: string, isOriginalSurface = false) => {
    const showOverlay = isOriginalSurface && roiDrawActive;
    return (
      <div
        ref={isOriginalSurface ? frameBoxRef : undefined}
        onMouseDown={isOriginalSurface ? handleStageMouseDown : handleStageMouseDown}
        onMouseMove={handleStageMouseMove}
        onMouseUp={handleStageMouseUp}
        onMouseLeave={handleStageMouseUp}
        style={{
          position: "relative",
          width: "100%",
          overflow: "hidden",
          background: "#040506",
          cursor: showOverlay ? "crosshair" : zoom > 1.01 ? "grab" : "default",
          userSelect: "none",
        }}
      >
        <img
          src={url}
          alt={alt}
          draggable={false}
          style={{
            width: "100%",
            display: "block",
            maxHeight: fullscreen ? "78vh" : 490,
            objectFit: "contain",
            ...mediaTransform,
          }}
        />
        {isOriginalSurface && roi && (
          <div
            style={{
              position: "absolute",
              left: `${(roi[0] / meta.width) * 100}%`,
              top: `${(roi[1] / meta.height) * 100}%`,
              width: `${(roi[2] / meta.width) * 100}%`,
              height: `${(roi[3] / meta.height) * 100}%`,
              border: "1.5px dashed var(--accent)",
              background: "rgba(120, 146, 173, 0.14)",
              pointerEvents: "none",
            }}
          />
        )}
        {isOriginalSurface && dragBox && (
          <div
            style={{
              position: "absolute",
              left: Math.min(dragBox.sx, dragBox.cx),
              top: Math.min(dragBox.sy, dragBox.cy),
              width: Math.abs(dragBox.cx - dragBox.sx),
              height: Math.abs(dragBox.cy - dragBox.sy),
              border: "1.5px solid var(--status-warning)",
              background: "rgba(197, 163, 106, 0.16)",
              pointerEvents: "none",
            }}
          />
        )}
      </div>
    );
  };

  return (
    <div
      ref={stageRef}
      className="ds-panel"
      style={{
        display: "flex",
        flexDirection: "column",
        ...(fullscreen && !document.fullscreenElement
          ? { position: "fixed", inset: 12, zIndex: 55, background: "var(--bg-panel)" }
          : {}),
      }}
    >
      {/* Top Viewport Toolbar */}
      <div
        style={{
          padding: "8px 12px",
          background: "var(--bg-sidebar)",
          borderBottom: "1px solid var(--border-subtle)",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 8,
          flexWrap: "wrap",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <SegmentedControl
            ariaLabel="Comparison Layout"
            value={viewMode}
            onChange={setViewMode}
            options={[
              { value: "side", label: "Side-by-Side", icon: <Columns2 size={12} /> },
              { value: "wipe", label: "Split Wipe", icon: <SplitSquareHorizontal size={12} /> },
              { value: "toggle", label: "Toggle View", icon: <Eye size={12} /> },
            ]}
          />

          {viewMode === "toggle" && activeEnhancedAvailable && (
            <Button size="sm" variant="secondary" onClick={() => setToggleOrig((o) => !o)}>
              {toggleOrig ? "Showing: Original" : "Showing: Enhanced"} (Switch)
            </Button>
          )}

          {hasJobVideo && (
            <SegmentedControl
              ariaLabel="Viewport Source"
              value={sourceKind}
              onChange={(k) => {
                setPlaying(false);
                setSourceKind(k);
              }}
              options={[
                { value: "frame", label: "Frame", icon: <ImageIcon size={12} /> },
                { value: "video_job", label: "Video Result", icon: <Film size={12} /> },
              ]}
            />
          )}
        </div>

        {/* Zoom, Pan Reset, ROI & Fullscreen Tools */}
        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
            <Button size="sm" onClick={() => setZoom((z) => Math.max(1, Number((z - 0.5).toFixed(1))))} disabled={zoom <= 1} title="Zoom Out">
              <ZoomOut size={13} />
            </Button>
            <span className="mono" style={{ fontSize: 11, minWidth: 34, textAlign: "center", color: "var(--text-secondary)" }}>
              {zoom}x
            </span>
            <Button size="sm" onClick={() => setZoom((z) => Math.min(8, Number((z + 0.5).toFixed(1))))} disabled={zoom >= 8} title="Zoom In (up to 8x)">
              <ZoomIn size={13} />
            </Button>
            {zoom > 1 && (
              <Button
                size="sm"
                variant="ghost"
                onClick={() => {
                  setZoom(1);
                  setPan({ x: 0, y: 0 });
                }}
                title="Reset zoom and pan"
              >
                <RotateCcw size={12} />
                <span>Fit</span>
              </Button>
            )}
          </div>

          {zoom > 1 && (
            <Badge tone="neutral" title="Drag image directly to pan while zoomed">
              <Move size={11} />
              <span>Drag to Pan</span>
            </Badge>
          )}

          <Button
            size="sm"
            variant={roiDrawActive ? "secondary" : "default"}
            onClick={() => {
              setSourceKind("frame");
              setRoiDrawActive((v) => !v);
            }}
            title="Draw Region of Interest box on Original frame"
          >
            <Crop size={13} />
            <span>{roiDrawActive ? "Draw Box on Original..." : roi ? "Redraw ROI" : "Select ROI"}</span>
          </Button>

          {roi && (
            <Badge tone="accent" mono>
              ROI {roi[2]}×{roi[3]}
              <button
                type="button"
                onClick={() => setRoi(null)}
                style={{ background: "none", border: "none", color: "inherit", cursor: "pointer", padding: 0, marginLeft: 4, display: "inline-flex" }}
                title="Clear ROI"
              >
                <Trash2 size={11} />
              </button>
            </Badge>
          )}

          <Button size="sm" onClick={toggleFullscreen} title="Toggle viewport fullscreen">
            {fullscreen ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
          </Button>
        </div>
      </div>

      {/* Exact Frame / Recipe Staleness Guardrail Banner */}
      {sourceKind === "frame" && preview && !isPreviewFreshForFrameAndRecipe && previewStaleReason && (
        <div
          style={{
            padding: "6px 12px",
            background: "var(--status-warning-dim)",
            borderBottom: "1px solid var(--status-warning-border)",
            color: "#E2CA9E",
            fontSize: 12,
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 10,
            flexWrap: "wrap",
          }}
        >
          <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <AlertCircle size={14} />
            <span>{previewStaleReason}</span>
          </span>
          <Button size="sm" variant="primary" disabled={Boolean(busyMsg)} onClick={() => runFramePreview(currentFrame, false)}>
            <RefreshCw size={12} />
            <span>Update Preview (Frame #{currentFrame})</span>
          </Button>
        </div>
      )}

      {sourceKind === "video_job" && hasJobVideo && !jobCoversCurrentFrame && activeJob && (
        <div
          style={{
            padding: "6px 12px",
            background: "var(--status-warning-dim)",
            borderBottom: "1px solid var(--status-warning-border)",
            color: "#E2CA9E",
            fontSize: 12,
          }}
        >
          Processed video clip covers frames {activeJob.start_frame}–{activeJob.end_frame ?? totalFrames - 1}; current timeline Frame #{currentFrame} lies outside processed segment.
        </div>
      )}

      {/* Main Dark Inspection Canvas */}
      <div
        style={{
          background: "var(--bg-canvas)",
          padding: 12,
          minHeight: fullscreen ? "70vh" : 400,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          overflow: "hidden",
        }}
      >
        {viewMode === "side" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, width: "100%" }}>
            {/* BEFORE PANE */}
            <div style={{ border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-md)", overflow: "hidden", background: "#040506" }}>
              <div
                style={{
                  padding: "6px 10px",
                  background: "var(--bg-sidebar)",
                  borderBottom: "1px solid var(--border-subtle)",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  fontSize: 12,
                }}
              >
                <span style={{ fontWeight: 500, color: "var(--text-secondary)" }}>Original (Immutable)</span>
                <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                  Frame #{currentFrame} · {meta.width}×{meta.height}
                </span>
              </div>
              {sourceKind === "video_job" ? (
                <video
                  ref={rawVidRef}
                  src={rawStreamUrl}
                  muted
                  playsInline
                  style={{ width: "100%", display: "block", maxHeight: fullscreen ? "76vh" : 480, objectFit: "contain", ...mediaTransform }}
                />
              ) : (
                renderFrameMedia(rawFrameUrl, `Original Frame ${currentFrame}`, true)
              )}
            </div>

            {/* AFTER PANE */}
            <div style={{ border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-md)", overflow: "hidden", background: "#040506" }}>
              <div
                style={{
                  padding: "6px 10px",
                  background: "var(--bg-sidebar)",
                  borderBottom: "1px solid var(--border-subtle)",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  fontSize: 12,
                }}
              >
                <span style={{ fontWeight: 500, color: "var(--text-primary)" }}>
                  Enhanced Output
                </span>
                <span className="mono" style={{ fontSize: 11, color: isPreviewFreshForFrameAndRecipe || sourceKind === "video_job" ? "var(--status-success)" : "var(--status-warning)" }}>
                  {sourceKind === "video_job" && activeJob
                    ? `${activeJob.mode} · Frames ${activeJob.start_frame}–${activeJob.end_frame ?? totalFrames - 1}`
                    : preview
                    ? `Rendered Frame #${preview.frame_index}${roi ? " (ROI Available)" : ""}`
                    : "Awaiting Preview"}
                </span>
              </div>

              {sourceKind === "video_job" && enhStreamUrl ? (
                <video
                  ref={enhVidRef}
                  src={enhStreamUrl}
                  muted
                  playsInline
                  style={{ width: "100%", display: "block", maxHeight: fullscreen ? "76vh" : 480, objectFit: "contain", ...mediaTransform }}
                />
              ) : enhFrameUrl ? (
                <div style={{ opacity: isPreviewFreshForFrameAndRecipe ? 1 : 0.72, position: "relative" }}>
                  {renderFrameMedia(enhFrameUrl, `Enhanced Preview Frame ${preview?.frame_index}`, false)}
                </div>
              ) : (
                <div
                  style={{
                    height: 360,
                    display: "flex",
                    flexDirection: "column",
                    alignItems: "center",
                    justifyContent: "center",
                    padding: 20,
                    textAlign: "center",
                    color: "var(--text-secondary)",
                    gap: 10,
                  }}
                >
                  <span style={{ fontSize: 13 }}>No enhanced preview computed yet.</span>
                  <Button size="sm" variant="primary" disabled={Boolean(busyMsg)} onClick={() => runFramePreview(currentFrame, false)}>
                    Preview Frame #{currentFrame}
                  </Button>
                </div>
              )}
            </div>
          </div>
        )}

        {viewMode === "wipe" && activeEnhancedAvailable && (
          <div style={{ width: "100%", maxWidth: 960 }}>
            <div
              style={{
                position: "relative",
                width: "100%",
                border: "1px solid var(--border-strong)",
                borderRadius: "var(--radius-md)",
                overflow: "hidden",
                background: "#040506",
              }}
            >
              {sourceKind === "video_job" ? (
                <>
                  <video
                    ref={rawVidRef}
                    src={rawStreamUrl}
                    muted
                    playsInline
                    style={{ width: "100%", display: "block", maxHeight: 500, objectFit: "contain", ...mediaTransform }}
                  />
                  <video
                    ref={enhVidRef}
                    src={enhStreamUrl!}
                    muted
                    playsInline
                    style={{
                      position: "absolute",
                      inset: 0,
                      width: "100%",
                      height: "100%",
                      objectFit: "contain",
                      clipPath: `inset(0 0 0 ${wipePct}%)`,
                      ...mediaTransform,
                    }}
                  />
                </>
              ) : (
                <>
                  <img
                    src={rawFrameUrl}
                    alt="Original"
                    style={{ width: "100%", display: "block", maxHeight: 500, objectFit: "contain", ...mediaTransform }}
                  />
                  <img
                    src={enhFrameUrl!}
                    alt="Enhanced"
                    style={{
                      position: "absolute",
                      inset: 0,
                      width: "100%",
                      height: "100%",
                      objectFit: "contain",
                      clipPath: `inset(0 0 0 ${wipePct}%)`,
                      ...mediaTransform,
                    }}
                  />
                </>
              )}

              {/* Crisp vertical divider without neon glow */}
              <div
                style={{
                  position: "absolute",
                  top: 0,
                  bottom: 0,
                  left: `${wipePct}%`,
                  width: 1.5,
                  background: "#E8EAED",
                  pointerEvents: "none",
                }}
              />
              <Badge style={{ position: "absolute", top: 10, left: 10 }}>
                Original #{currentFrame}
              </Badge>
              <Badge tone="accent" style={{ position: "absolute", top: 10, right: 10 }}>
                {sourceKind === "video_job" ? "Enhanced Stream" : `Enhanced #${preview?.frame_index}`}
              </Badge>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 10, marginTop: 8 }}>
              <span style={{ fontSize: 12, color: "var(--text-secondary)" }}>Split Position</span>
              <input
                type="range"
                min={0}
                max={100}
                value={wipePct}
                onChange={(e) => setWipePct(Number(e.target.value))}
                style={{ flex: 1 }}
              />
              <span className="mono" style={{ fontSize: 11, color: "var(--text-secondary)", minWidth: 34 }}>
                {wipePct}%
              </span>
            </div>
          </div>
        )}

        {viewMode === "wipe" && !activeEnhancedAvailable && (
          <div style={{ color: "var(--text-secondary)", fontSize: 13 }}>
            Run a frame preview or video job to compare Original vs Enhanced in Split Wipe view.
          </div>
        )}

        {viewMode === "toggle" && (
          <div
            style={{
              width: "100%",
              maxWidth: 960,
              position: "relative",
              border: "1px solid var(--border-strong)",
              borderRadius: "var(--radius-md)",
              overflow: "hidden",
              background: "#040506",
            }}
          >
            <Badge
              tone={toggleOrig || !activeEnhancedAvailable ? "neutral" : "accent"}
              style={{ position: "absolute", top: 10, left: 10, zIndex: 4 }}
            >
              {toggleOrig || !activeEnhancedAvailable ? `Original Frame #${currentFrame}` : `Enhanced Output`}
            </Badge>
            {sourceKind === "video_job" && activeEnhancedAvailable ? (
              <video
                ref={toggleOrig ? rawVidRef : enhVidRef}
                src={toggleOrig ? rawStreamUrl : enhStreamUrl!}
                muted
                playsInline
                style={{ width: "100%", display: "block", maxHeight: 500, objectFit: "contain", ...mediaTransform }}
              />
            ) : (
              renderFrameMedia(
                !toggleOrig && enhFrameUrl ? enhFrameUrl : rawFrameUrl,
                "Comparison Frame",
                toggleOrig || !enhFrameUrl
              )
            )}
          </div>
        )}
      </div>

      {/* Synchronized Timeline Scrubber & Transport */}
      <div
        style={{
          padding: "8px 12px",
          borderTop: "1px solid var(--border-subtle)",
          background: "var(--bg-sidebar)",
          display: "flex",
          alignItems: "center",
          gap: 10,
          flexWrap: "wrap",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
          <Button size="sm" onClick={togglePlay} title="Play / Pause (Space)">
            {playing ? <Pause size={13} /> : <Play size={13} />}
            <span>{playing ? "Pause" : "Play"}</span>
          </Button>
          <Button size="sm" onClick={() => stepFrame(-1)} title="Step back 1 frame (Left Arrow)">
            <ChevronLeft size={13} />
            <span>-1f</span>
          </Button>
          <Button size="sm" onClick={() => stepFrame(1)} title="Step forward 1 frame (Right Arrow)">
            <span>+1f</span>
            <ChevronRight size={13} />
          </Button>
        </div>

        <input
          type="range"
          min={0}
          max={Math.max(0, totalFrames - 1)}
          value={currentFrame}
          onChange={(e) => seekToFrame(Number(e.target.value))}
          aria-label="Timeline frame scrubber"
          style={{ flex: 1, minWidth: 160 }}
        />

        <div className="mono" style={{ fontSize: 12, color: "var(--text-secondary)", display: "flex", alignItems: "center", gap: 10 }}>
          <span>
            Frame <strong style={{ color: "var(--text-primary)" }}>{currentFrame}</strong> / {totalFrames - 1}
          </span>
          <span>{fmtTime(currentFrame)}</span>
          <span>{meta.fps} fps</span>
          <select
            aria-label="Playback Speed"
            className="ds-select ds-select--sm mono"
            value={speed}
            onChange={(e) => setSpeed(Number(e.target.value))}
            style={{ width: 68 }}
          >
            <option value={0.25}>0.25x</option>
            <option value={0.5}>0.5x</option>
            <option value={1}>1x</option>
            <option value={2}>2x</option>
          </select>
        </div>
      </div>
    </div>
  );
};
