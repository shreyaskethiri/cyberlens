import React, { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Crosshair, Film, Maximize2, Minimize2, RotateCcw, Trash2, ZoomIn, ZoomOut } from "lucide-react";
import { m8Api } from "../api/client";
import { Badge, Button, SegmentedControl } from "../design-system/primitives";
import { useM8 } from "../state/M8WorkbenchContext";

export const AlprFrameViewer: React.FC = () => {
  const {
    media,
    currentFrame,
    setCurrentFrame,
    observations,
    selectedObsIdx,
    setSelectedObsIdx,
    config,
    updateConfig,
    manualDrawMode,
    setManualDrawMode,
    jobResult,
  } = useM8();

  const [viewMode, setViewMode] = useState<"frame" | "video">("frame");
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [dragOrigin, setDragOrigin] = useState({ x: 0, y: 0 });
  const [draftPts, setDraftPts] = useState<[number, number][]>([]);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [isFs, setIsFs] = useState(false);

  useEffect(() => {
    const onFs = () => setIsFs(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", onFs);
    return () => document.removeEventListener("fullscreenchange", onFs);
  }, []);

  if (!media) {
    return (
      <div
        style={{
          minHeight: 360,
          background: "var(--bg-canvas)",
          border: "1px solid var(--border-subtle)",
          borderRadius: "var(--radius-lg)",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          color: "var(--text-secondary)",
          gap: 8,
        }}
      >
        <Film size={28} strokeWidth={1.5} />
        <div style={{ fontSize: 14, color: "var(--text-primary)", fontWeight: 500 }}>No CCTV Footage Loaded</div>
        <div style={{ fontSize: 12 }}>Load an MP4 sample or upload CCTV evidence from the left panel to begin plate recognition.</div>
      </div>
    );
  }

  const W = media.metadata.width;
  const H = media.metadata.height;
  const maxF = Math.max(0, media.metadata.frame_count - 1);

  const clientToXY = (e: React.MouseEvent<SVGSVGElement>): [number, number] | null => {
    const svg = svgRef.current;
    if (!svg) return null;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    return [
      Math.max(0, Math.min(W, Math.round(((e.clientX - rect.left) / rect.width) * W))),
      Math.max(0, Math.min(H, Math.round(((e.clientY - rect.top) / rect.height) * H))),
    ];
  };

  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (manualDrawMode === "none") return;
    const pt = clientToXY(e);
    if (!pt) return;
    const next = [...draftPts, pt];
    if (manualDrawMode === "bbox" && next.length === 2) {
      const x1 = Math.min(next[0][0], next[1][0]);
      const y1 = Math.min(next[0][1], next[1][1]);
      const x2 = Math.max(next[0][0], next[1][0]);
      const y2 = Math.max(next[0][1], next[1][1]);
      updateConfig({ manual_bbox_xyxy: [x1, y1, x2, y2], detector_id: "manual_only" });
      setDraftPts([]);
      setManualDrawMode("none");
      return;
    }
    if (manualDrawMode === "corners" && next.length === 4) {
      updateConfig({ manual_corners_px: next });
      setDraftPts([]);
      setManualDrawMode("none");
      return;
    }
    setDraftPts(next);
  };

  return (
    <div
      ref={containerRef}
      style={{
        display: "flex",
        flexDirection: "column",
        background: "var(--bg-panel)",
        border: "1px solid var(--border-subtle)",
        borderRadius: "var(--radius-lg)",
        overflow: "hidden",
        minHeight: 360,
      }}
    >
      {/* Top Toolbar */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 8,
          padding: "7px 10px",
          background: "var(--bg-sidebar)",
          borderBottom: "1px solid var(--border-subtle)",
          flexWrap: "wrap",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <SegmentedControl
            value={viewMode}
            onChange={setViewMode}
            options={[
              { value: "frame", label: "Frame Inspector" },
              { value: "video", label: "Video Stream" },
            ]}
          />
          <Badge mono>Frame {currentFrame} / {maxF}</Badge>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <Button
            size="sm"
            variant={manualDrawMode === "bbox" ? "secondary" : "default"}
            onClick={() => {
              setDraftPts([]);
              setManualDrawMode(manualDrawMode === "bbox" ? "none" : "bbox");
            }}
            title="Click 2 corners to supply manual plate bounding box"
          >
            <Crosshair size={12} /> Manual Plate Box
          </Button>
          <Button
            size="sm"
            variant={manualDrawMode === "corners" ? "secondary" : "default"}
            onClick={() => {
              setDraftPts([]);
              setManualDrawMode(manualDrawMode === "corners" ? "none" : "corners");
            }}
            title="Click 4 plate corners for precise homography rectification"
          >
            <Crosshair size={12} /> 4-Corner Quad
          </Button>
          {(config.manual_bbox_xyxy || config.manual_corners_px) && (
            <Button
              size="sm"
              variant="ghost"
              onClick={() => updateConfig({ manual_bbox_xyxy: null, manual_corners_px: null, detector_id: "yolov9_t384_plate" })}
            >
              <Trash2 size={12} /> Clear Manual
            </Button>
          )}
          <div style={{ width: 1, height: 16, background: "var(--border-subtle)" }} />
          <Button size="sm" onClick={() => setZoom((z) => Math.max(1, Number((z - 0.5).toFixed(1))))}><ZoomOut size={13} /></Button>
          <span className="mono" style={{ fontSize: 11 }}>{zoom.toFixed(1)}x</span>
          <Button size="sm" onClick={() => setZoom((z) => Math.min(8, Number((z + 0.5).toFixed(1))))}><ZoomIn size={13} /></Button>
          <Button size="sm" onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); }}><RotateCcw size={12} /></Button>
          <Button size="sm" onClick={() => (document.fullscreenElement ? document.exitFullscreen() : containerRef.current?.requestFullscreen())}>
            {isFs ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
          </Button>
        </div>
      </div>

      {/* Canvas Viewport */}
      <div
        style={{
          flex: 1,
          minHeight: 280,
          maxHeight: 440,
          background: "var(--bg-canvas)",
          position: "relative",
          overflow: "hidden",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          cursor: manualDrawMode !== "none" ? "crosshair" : zoom > 1 ? (dragging ? "grabbing" : "grab") : "default",
        }}
        onMouseDown={(e) => {
          if (manualDrawMode === "none" && zoom > 1) {
            setDragging(true);
            setDragOrigin({ x: e.clientX - pan.x, y: e.clientY - pan.y });
          }
        }}
        onMouseMove={(e) => dragging && setPan({ x: e.clientX - dragOrigin.x, y: e.clientY - dragOrigin.y })}
        onMouseUp={() => setDragging(false)}
        onMouseLeave={() => setDragging(false)}
      >
        {viewMode === "video" ? (
          <video
            src={
              jobResult?.artifacts?.find((a: any) => a.role === "ANNOTATED_H264_MP4")
                ? m8Api.artifactUrl(jobResult.job_id, jobResult.artifacts.find((a: any) => a.role === "ANNOTATED_H264_MP4").path)
                : media.stream_url
            }
            controls
            style={{ maxWidth: "100%", maxHeight: "100%", objectFit: "contain" }}
          />
        ) : (
          <div
            style={{
              position: "relative",
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
              transformOrigin: "center center",
              maxWidth: "100%",
              maxHeight: "100%",
              aspectRatio: `${W} / ${H}`,
            }}
          >
            <img
              src={m8Api.frameImageUrl(media.media_id, currentFrame)}
              alt={`Frame ${currentFrame}`}
              draggable={false}
              style={{ width: "100%", height: "100%", display: "block", objectFit: "contain", userSelect: "none" }}
            />
            <svg
              ref={svgRef}
              viewBox={`0 0 ${W} ${H}`}
              onClick={handleSvgClick}
              style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }}
            >
              {config.manual_bbox_xyxy && (
                <rect
                  x={config.manual_bbox_xyxy[0]}
                  y={config.manual_bbox_xyxy[1]}
                  width={config.manual_bbox_xyxy[2] - config.manual_bbox_xyxy[0]}
                  height={config.manual_bbox_xyxy[3] - config.manual_bbox_xyxy[1]}
                  fill="none"
                  stroke="#C5A36A"
                  strokeDasharray="6,4"
                  strokeWidth={Math.max(2, W / 450)}
                />
              )}
              {draftPts.map((pt, i) => (
                <circle key={i} cx={pt[0]} cy={pt[1]} r={Math.max(4, W / 240)} fill="#E8EAED" />
              ))}
              {observations.map((obs, oi) => {
                const box = obs.bounding_boxes?.[0];
                if (!box) return null;
                const isSel = oi === selectedObsIdx;
                const col = isSel ? "#739781" : "#7892AD";
                const topTxt = obs.candidates?.[0]?.pattern_text_with_unknowns || obs.partial_pattern || obs.status;
                return (
                  <g key={obs.plate_observation_id} onClick={() => setSelectedObsIdx(oi)} style={{ cursor: "pointer" }}>
                    <rect
                      x={box[0]}
                      y={box[1]}
                      width={box[2] - box[0]}
                      height={box[3] - box[1]}
                      fill="none"
                      stroke={col}
                      strokeWidth={Math.max(2, W / 420)}
                    />
                    <text
                      x={box[0]}
                      y={Math.max(16, box[1] - 5)}
                      fill={col}
                      fontSize={Math.max(13, W / 80)}
                      fontWeight={600}
                      fontFamily="var(--font-mono)"
                    >
                      {topTxt}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        )}
      </div>

      {/* Bottom Scrubber */}
      <div style={{ display: "flex", alignItems: "center", gap: 8, padding: "7px 10px", background: "var(--bg-sidebar)", borderTop: "1px solid var(--border-subtle)" }}>
        <Button size="sm" onClick={() => setCurrentFrame(Math.max(0, currentFrame - 10))}>-10</Button>
        <Button size="sm" onClick={() => setCurrentFrame(Math.max(0, currentFrame - 1))}><ChevronLeft size={14} /></Button>
        <input type="range" min={0} max={maxF} value={currentFrame} onChange={(e) => setCurrentFrame(Number(e.target.value))} style={{ flex: 1, accentColor: "var(--accent)" }} />
        <Button size="sm" onClick={() => setCurrentFrame(Math.min(maxF, currentFrame + 1))}><ChevronRight size={14} /></Button>
        <Button size="sm" onClick={() => setCurrentFrame(Math.min(maxF, currentFrame + 10))}>+10</Button>
      </div>
    </div>
  );
};
