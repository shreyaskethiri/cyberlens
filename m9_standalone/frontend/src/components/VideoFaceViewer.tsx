import React, { useEffect, useRef, useState } from "react";
import {
  BoxSelect,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Film,
  Maximize2,
  Pause,
  Play,
  RotateCcw,
  Upload,
} from "lucide-react";
import { Badge, Button, Panel } from "../design-system/primitives";
import { useM9Workbench } from "../state/M9WorkbenchContext";

export const VideoFaceViewer: React.FC = () => {
  const {
    video,
    samples,
    loadSampleClip,
    uploadVideoFile,
    frameIndex,
    setFrameIndex,
    observations,
    selectedObsIndex,
    setSelectedObsIndex,
    showBoxes,
    setShowBoxes,
    showLandmarks,
    setShowLandmarks,
    drawMode,
    setDrawMode,
    config,
    setConfig,
    runFrameRestore,
  } = useM9Workbench();

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [playing, setPlaying] = useState(false);
  const [videoZoom, setVideoZoom] = useState(1);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [dragCurr, setDragCurr] = useState<{ x: number; y: number } | null>(null);

  const fps = video?.metadata.fps || 12;
  const totalFrames = Math.max(1, video?.metadata.frame_count || 1);
  const vw = video?.metadata.width || 640;
  const vh = video?.metadata.height || 360;

  // Seek video cleanly when frameIndex changes while paused
  useEffect(() => {
    const el = videoRef.current;
    if (!el || !video || playing) return;
    const targetTime = Math.min(Math.max(0, (frameIndex + 0.02) / fps), Math.max(0, el.duration || 100));
    if (Math.abs(el.currentTime - targetTime) > 0.02) {
      el.currentTime = targetTime;
    }
  }, [frameIndex, fps, playing, video]);

  const stepFrame = (delta: number) => {
    setPlaying(false);
    videoRef.current?.pause();
    const next = Math.max(0, Math.min(totalFrames - 1, frameIndex + delta));
    setFrameIndex(next);
    if (video) void runFrameRestore(next);
  };

  const togglePlay = () => {
    const el = videoRef.current;
    if (!el) return;
    if (el.paused) {
      void el.play();
      setPlaying(true);
    } else {
      el.pause();
      setPlaying(false);
      const fi = Math.max(0, Math.min(totalFrames - 1, Math.round(el.currentTime * fps)));
      setFrameIndex(fi);
    }
  };

  const clientToVideoCoords = (clientX: number, clientY: number): [number, number] | null => {
    const rect = stageRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return null;
    const rx = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const ry = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
    return [Math.round(rx * vw), Math.round(ry * vh)];
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    if (drawMode === "none" || !video) return;
    const pt = clientToVideoCoords(e.clientX, e.clientY);
    if (!pt) return;
    setDragStart({ x: pt[0], y: pt[1] });
    setDragCurr({ x: pt[0], y: pt[1] });
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!dragStart) return;
    const pt = clientToVideoCoords(e.clientX, e.clientY);
    if (pt) setDragCurr({ x: pt[0], y: pt[1] });
  };

  const handleMouseUp = () => {
    if (!dragStart || !dragCurr || !video) {
      setDragStart(null);
      setDragCurr(null);
      return;
    }
    const x1 = Math.min(dragStart.x, dragCurr.x);
    const y1 = Math.min(dragStart.y, dragCurr.y);
    const x2 = Math.max(dragStart.x, dragCurr.x);
    const y2 = Math.max(dragStart.y, dragCurr.y);
    setDragStart(null);
    setDragCurr(null);

    if (x2 - x1 >= 10 && y2 - y1 >= 10) {
      const box: [number, number, number, number] = [x1, y1, x2, y2];
      const nextCfg =
        drawMode === "manual_face"
          ? { ...config, manual_bbox_xyxy: box, roi_box_xyxy: null, enable_roi_filter: false }
          : { ...config, roi_box_xyxy: box, manual_bbox_xyxy: null, enable_roi_filter: true };
      setConfig(nextCfg);
      setDrawMode("none");
      void runFrameRestore(frameIndex, nextCfg);
    }
  };

  const formatPts = (fi: number) => {
    const sec = fi / Math.max(1, fps);
    return `${sec.toFixed(2)}s · f${fi}`;
  };

  const toggleFullscreen = () => {
    const el = stageRef.current;
    if (!el) return;
    if (document.fullscreenElement) {
      void document.exitFullscreen();
    } else {
      void el.requestFullscreen?.();
    }
  };

  return (
    <Panel
      title={
        <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <Film size={15} color="var(--accent)" />
          <span>Source Video & Facial ROI</span>
          {video && (
            <Badge mono tone="accent">
              {video.metadata.width}x{video.metadata.height} · {video.metadata.codec.toUpperCase()}
            </Badge>
          )}
        </span>
      }
      actions={
        video && (
          <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <Button size="sm" variant={showBoxes ? "primary" : "default"} onClick={() => setShowBoxes(!showBoxes)}>
              Boxes
            </Button>
            <Button size="sm" variant={showLandmarks ? "primary" : "default"} onClick={() => setShowLandmarks(!showLandmarks)}>
              5-Pt Landmarks
            </Button>
            <Button
              size="sm"
              variant={drawMode === "roi" ? "primary" : "default"}
              onClick={() => setDrawMode(drawMode === "roi" ? "none" : "roi")}
              title="Draw a search ROI on the video frame"
            >
              <BoxSelect size={13} />
              ROI
            </Button>
            <Button
              size="sm"
              variant={drawMode === "manual_face" ? "primary" : "default"}
              onClick={() => setDrawMode(drawMode === "manual_face" ? "none" : "manual_face")}
              title="Draw a manual facial bounding box directly"
            >
              <Crosshair size={13} />
              Manual Box
            </Button>
            {(config.roi_box_xyxy || config.manual_bbox_xyxy) && (
              <Button
                size="sm"
                onClick={() => {
                  const next = { ...config, roi_box_xyxy: null, manual_bbox_xyxy: null, enable_roi_filter: false };
                  setConfig(next);
                  void runFrameRestore(frameIndex, next);
                }}
                title="Clear manual ROI / box"
              >
                <RotateCcw size={13} />
              </Button>
            )}
            <select
              className="ds-select mono"
              style={{ width: 66, padding: "3px 6px", fontSize: 11 }}
              value={videoZoom}
              onChange={(e) => setVideoZoom(Number(e.target.value))}
              title="Video zoom level"
            >
              <option value={1}>1x</option>
              <option value={2}>2x</option>
              <option value={4}>4x</option>
            </select>
            <Button size="sm" onClick={toggleFullscreen} title="Toggle fullscreen">
              <Maximize2 size={13} />
            </Button>
          </div>
        )
      }
      bodyStyle={{ padding: 10 }}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="video/*,.mp4,.mkv,.avi,.mov,.hevc,.h264,.h265"
        style={{ display: "none" }}
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void uploadVideoFile(f);
        }}
      />

      {!video ? (
        <div
          style={{
            minHeight: 250,
            background: "var(--bg-canvas)",
            border: "1px dashed var(--border-strong)",
            borderRadius: "var(--radius-md)",
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            gap: 14,
            padding: 20,
            textAlign: "center",
          }}
        >
          <div style={{ color: "var(--text-primary)", fontWeight: 500, fontSize: 14 }}>
            Import CCTV Footage or Select an Evaluation Clip
          </div>
          <div style={{ color: "var(--text-secondary)", fontSize: 12, maxWidth: 480 }}>
            Supports H.264 / H.265 MP4, MKV, and raw streams. Original footage stays bit-exact immutable on disk.
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", justifyContent: "center" }}>
            <Button variant="primary" onClick={() => fileInputRef.current?.click()}>
              <Upload size={14} />
              Upload Video File
            </Button>
            {samples.map((s) => (
              <Button key={s.sample_id} onClick={() => void loadSampleClip(s.sample_id)} title={s.description}>
                {s.sample_id.replace("cctv_", "").replace(/_/g, " ")}
              </Button>
            ))}
          </div>
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div
            style={{
              background: "var(--bg-canvas)",
              borderRadius: "var(--radius-md)",
              border: "1px solid var(--border-subtle)",
              overflow: "auto",
              maxHeight: 330,
              display: "flex",
              justifyContent: "center",
              alignItems: "center",
            }}
          >
            <div
              ref={stageRef}
              onMouseDown={handleMouseDown}
              onMouseMove={handleMouseMove}
              onMouseUp={handleMouseUp}
              style={{
                position: "relative",
                width: `${videoZoom * 100}%`,
                maxWidth: videoZoom === 1 ? "100%" : "none",
                aspectRatio: `${vw} / ${vh}`,
                cursor: drawMode !== "none" ? "crosshair" : "default",
                userSelect: "none",
              }}
            >
              <video
                ref={videoRef}
                src={video.stream_url}
                muted
                playsInline
                onTimeUpdate={() => {
                  const el = videoRef.current;
                  if (el && playing) {
                    setFrameIndex(Math.max(0, Math.min(totalFrames - 1, Math.round(el.currentTime * fps))));
                  }
                }}
                onEnded={() => setPlaying(false)}
                style={{ width: "100%", height: "100%", display: "block", objectFit: "contain" }}
              />

              <svg
                viewBox={`0 0 ${vw} ${vh}`}
                style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: drawMode !== "none" ? "none" : "auto" }}
              >
                {config.roi_box_xyxy && (
                  <rect
                    x={config.roi_box_xyxy[0]}
                    y={config.roi_box_xyxy[1]}
                    width={config.roi_box_xyxy[2] - config.roi_box_xyxy[0]}
                    height={config.roi_box_xyxy[3] - config.roi_box_xyxy[1]}
                    fill="rgba(120,146,173,0.12)"
                    stroke="#7892AD"
                    strokeDasharray="6 4"
                    strokeWidth={2}
                  />
                )}
                {showBoxes &&
                  observations.map((obs, idx) => {
                    const [x1, y1, x2, y2] = obs.detection.bbox_xyxy;
                    const active = idx === selectedObsIndex;
                    const lowDet = obs.quality.insufficient_source_detail;
                    const stroke = lowDet ? "#C5A36A" : active ? "#739781" : "#7892AD";
                    const lm = obs.detection.landmarks;
                    return (
                      <g key={obs.observation_id} style={{ cursor: "pointer" }} onClick={() => setSelectedObsIndex(idx)}>
                        <rect
                          x={x1}
                          y={y1}
                          width={Math.max(2, x2 - x1)}
                          height={Math.max(2, y2 - y1)}
                          fill="transparent"
                          stroke={stroke}
                          strokeWidth={active ? 2.5 : 1.5}
                        />
                        <rect x={x1} y={Math.max(0, y1 - 18)} width={Math.max(85, x2 - x1)} height={18} fill="rgba(17,19,21,0.85)" />
                        <text x={x1 + 4} y={Math.max(12, y1 - 5)} fill="#E8EAED" fontSize={10} fontFamily="IBM Plex Mono">
                          {`${obs.quality.face_width_px}x${obs.quality.face_height_px} ${lowDet ? "LOW-DET" : "OK"}`}
                        </text>
                        {showLandmarks && lm && (
                          <>
                            {[lm.right_eye, lm.left_eye, lm.nose_tip, lm.mouth_right, lm.mouth_left].map(([px, py], pi) => (
                              <circle
                                key={pi}
                                cx={px}
                                cy={py}
                                r={2.8}
                                fill={lm.accepted ? "#739781" : "#C47878"}
                                stroke="#08090A"
                                strokeWidth={0.8}
                              />
                            ))}
                          </>
                        )}
                      </g>
                    );
                  })}
                {dragStart && dragCurr && (
                  <rect
                    x={Math.min(dragStart.x, dragCurr.x)}
                    y={Math.min(dragStart.y, dragCurr.y)}
                    width={Math.abs(dragCurr.x - dragStart.x)}
                    height={Math.abs(dragCurr.y - dragStart.y)}
                    fill="rgba(197,163,106,0.16)"
                    stroke="#C5A36A"
                    strokeWidth={2}
                  />
                )}
              </svg>
            </div>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <Button size="sm" onClick={togglePlay} aria-label={playing ? "Pause" : "Play"}>
              {playing ? <Pause size={13} /> : <Play size={13} />}
            </Button>
            <Button size="sm" onClick={() => stepFrame(-5)} title="Back 5 frames">
              <ChevronLeft size={13} />5
            </Button>
            <Button size="sm" onClick={() => stepFrame(-1)} title="Previous frame">
              <ChevronLeft size={13} />1
            </Button>
            <Button size="sm" onClick={() => stepFrame(1)} title="Next frame">
              1<ChevronRight size={13} />
            </Button>
            <Button size="sm" onClick={() => stepFrame(5)} title="Forward 5 frames">
              5<ChevronRight size={13} />
            </Button>
            <input
              type="range"
              min={0}
              max={Math.max(0, totalFrames - 1)}
              value={frameIndex}
              onChange={(e) => {
                const idx = Number(e.target.value);
                setPlaying(false);
                videoRef.current?.pause();
                setFrameIndex(idx);
              }}
              onMouseUp={() => void runFrameRestore(frameIndex)}
              style={{ flex: 1, accentColor: "var(--accent)" }}
            />
            <span className="mono" style={{ fontSize: 11, color: "var(--text-secondary)", minWidth: 96, textAlign: "right" }}>
              {formatPts(frameIndex)} / f{totalFrames - 1}
            </span>
          </div>
        </div>
      )}
    </Panel>
  );
};
