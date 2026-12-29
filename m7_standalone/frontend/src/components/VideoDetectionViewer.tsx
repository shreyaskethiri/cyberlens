import React, { useEffect, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Eye,
  Film,
  Maximize2,
  Minimize2,
  PenTool,
  RotateCcw,
  Trash2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { m7Api } from "../api/client";
import { Badge, Button, SegmentedControl } from "../design-system/primitives";
import { useM7 } from "../state/M7WorkbenchContext";
import { DetectionRecord, FlowVectorRecord, MotionRegionRecord, TrackObservation } from "../types/m7";

export const VideoDetectionViewer: React.FC = () => {
  const {
    media,
    currentFrame,
    setCurrentFrame,
    previewDetections,
    previewMotion,
    jobResult,
    tracks,
    selectedTrackId,
    setSelectedTrackId,
    config,
    updateConfig,
    drawTool,
    setDrawTool,
    showOverlays,
    setShowOverlays,
  } = useM7();

  const [viewMode, setViewMode] = useState<"frame" | "video">("frame");
  const [zoom, setZoom] = useState<number>(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [dragOrigin, setDragOrigin] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [draftPoints, setDraftPoints] = useState<[number, number][]>([]);

  const containerRef = useRef<HTMLDivElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  useEffect(() => {
    const onFs = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", onFs);
    return () => document.removeEventListener("fullscreenchange", onFs);
  }, []);

  const toggleFullscreen = async () => {
    if (!containerRef.current) return;
    if (!document.fullscreenElement) {
      await containerRef.current.requestFullscreen();
    } else {
      await document.exitFullscreen();
    }
  };

  if (!media) {
    return (
      <div
        style={{
          flex: 1,
          minHeight: 420,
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
        <div style={{ fontSize: 14, color: "var(--text-primary)", fontWeight: 500 }}>No CCTV Evidence Loaded</div>
        <div style={{ fontSize: 12 }}>Upload an H.264/H.265 MP4 or pick a sample stream from the sidebar.</div>
      </div>
    );
  }

  const W = media.metadata.width;
  const H = media.metadata.height;
  const maxFrame = Math.max(0, media.metadata.frame_count - 1);

  // Resolve active overlays strictly for `currentFrame` (job result takes priority when frame is covered)
  const pfEntry = jobResult?.per_frame_summary?.[currentFrame] || jobResult?.per_frame_summary?.[String(currentFrame)];
  const activeDetections: DetectionRecord[] = pfEntry ? pfEntry.detections || [] : previewDetections;
  const activeMotion: MotionRegionRecord[] = pfEntry ? pfEntry.motion_regions || [] : previewMotion;
  const activeFlow = pfEntry ? pfEntry.flow_vectors || [] : [];
  const activeTrackObs: Array<TrackObservation & { track_id: number; class_name: string }> = [];

  for (const t of tracks) {
    for (const o of t.observations) {
      if (o.frame_index === currentFrame) {
        activeTrackObs.push({ ...o, track_id: t.track_id, class_name: t.class_name });
      }
    }
  }

  const clientToImageXY = (ev: React.MouseEvent<SVGSVGElement>): [number, number] | null => {
    const svg = svgRef.current;
    if (!svg) return null;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const x = Math.max(0, Math.min(W, Math.round(((ev.clientX - rect.left) / rect.width) * W)));
    const y = Math.max(0, Math.min(H, Math.round(((ev.clientY - rect.top) / rect.height) * H)));
    return [x, y];
  };

  const handleSvgClick = (ev: React.MouseEvent<SVGSVGElement>) => {
    if (drawTool === "none") return;
    const pt = clientToImageXY(ev);
    if (!pt) return;
    const next = [...draftPoints, pt];
    if (drawTool === "line" && next.length === 2) {
      const id = `line_${config.counting_lines.length + 1}`;
      updateConfig({
        counting_lines: [
          ...config.counting_lines,
          { line_id: id, name: `Line ${config.counting_lines.length + 1}`, p1: next[0], p2: next[1] },
        ],
      });
      setDraftPoints([]);
      setDrawTool("none");
      return;
    }
    setDraftPoints(next);
  };

  const finalizePolygonRoi = () => {
    if (draftPoints.length < 3) return;
    const id = `roi_${config.regions.length + 1}`;
    updateConfig({
      regions: [
        ...config.regions,
        {
          region_id: id,
          name: `Zone ${config.regions.length + 1}`,
          shape: "polygon",
          zone_type: "inclusion",
          points: draftPoints,
          enabled: true,
        },
      ],
    });
    setDraftPoints([]);
    setDrawTool("none");
  };

  return (
    <div
      ref={containerRef}
      style={{
        flex: 1,
        display: "flex",
        flexDirection: "column",
        background: "var(--bg-panel)",
        border: "1px solid var(--border-subtle)",
        borderRadius: "var(--radius-lg)",
        overflow: "hidden",
        minHeight: 460,
      }}
    >
      {/* Viewer Top Toolbar */}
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
          <Badge mono tone="neutral">
            Frame {currentFrame} / {maxFrame}
          </Badge>
          {pfEntry && pfEntry.examined === false && (
            <Badge tone="warning">SKIPPED (stride {config.sample_stride})</Badge>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <Button
            size="sm"
            variant={drawTool === "polygon" ? "secondary" : "default"}
            onClick={() => {
              setDraftPoints([]);
              setDrawTool(drawTool === "polygon" ? "none" : "polygon");
            }}
            title="Click vertices on frame to draw Polygon ROI"
          >
            <PenTool size={12} /> ROI Polygon
          </Button>
          {drawTool === "polygon" && draftPoints.length >= 3 && (
            <Button size="sm" variant="primary" onClick={finalizePolygonRoi}>
              Save ROI ({draftPoints.length} pts)
            </Button>
          )}
          <Button
            size="sm"
            variant={drawTool === "line" ? "secondary" : "default"}
            onClick={() => {
              setDraftPoints([]);
              setDrawTool(drawTool === "line" ? "none" : "line");
            }}
            title="Click two points A -> B for directional line counting"
          >
            <PenTool size={12} /> Counting Line
          </Button>
          {(config.regions.length > 0 || config.counting_lines.length > 0) && (
            <Button
              size="sm"
              variant="ghost"
              onClick={() => {
                setDraftPoints([]);
                updateConfig({ regions: [], counting_lines: [] });
              }}
              title="Clear all ROIs and lines"
            >
              <Trash2 size={12} /> Clear Zones
            </Button>
          )}

          <div style={{ width: 1, height: 18, background: "var(--border-subtle)" }} />

          <Button size="sm" onClick={() => setZoom((z) => Math.max(1, Number((z - 0.5).toFixed(1))))} title="Zoom Out">
            <ZoomOut size={13} />
          </Button>
          <span className="mono" style={{ fontSize: 11, color: "var(--text-secondary)", minWidth: 32, textAlign: "center" }}>
            {zoom.toFixed(1)}x
          </span>
          <Button size="sm" onClick={() => setZoom((z) => Math.min(8, Number((z + 0.5).toFixed(1))))} title="Zoom In">
            <ZoomIn size={13} />
          </Button>
          <Button
            size="sm"
            onClick={() => {
              setZoom(1);
              setPan({ x: 0, y: 0 });
            }}
            title="Reset Zoom & Pan"
          >
            <RotateCcw size={12} />
          </Button>
          <Button size="sm" onClick={toggleFullscreen} title="Toggle Fullscreen">
            {isFullscreen ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
          </Button>
        </div>
      </div>

      {/* Overlay Layer Toggles */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 10,
          padding: "5px 10px",
          background: "var(--bg-panel)",
          borderBottom: "1px solid var(--border-subtle)",
          fontSize: 11,
          color: "var(--text-secondary)",
          flexWrap: "wrap",
        }}
      >
        <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
          <Eye size={12} /> Overlays:
        </span>
        {(
          [
            ["boxes", "Observed Boxes"],
            ["predicted", "Predicted (Dashed)"],
            ["masks", "Seg Masks"],
            ["tracks", "Track Paths"],
            ["motion", "Motion Blobs"],
            ["flow", "Optical Flow"],
            ["regions", "ROIs & Lines"],
          ] as const
        ).map(([k, lbl]) => (
          <label key={k} style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={showOverlays[k]}
              onChange={(e) => setShowOverlays((s) => ({ ...s, [k]: e.target.checked }))}
            />
            <span>{lbl}</span>
          </label>
        ))}
      </div>

      {/* Canvas Viewport */}
      <div
        style={{
          flex: 1,
          background: "var(--bg-canvas)",
          position: "relative",
          overflow: "hidden",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          cursor: drawTool !== "none" ? "crosshair" : zoom > 1 ? (dragging ? "grabbing" : "grab") : "default",
        }}
        onMouseDown={(e) => {
          if (drawTool === "none" && zoom > 1) {
            setDragging(true);
            setDragOrigin({ x: e.clientX - pan.x, y: e.clientY - pan.y });
          }
        }}
        onMouseMove={(e) => {
          if (dragging) {
            setPan({ x: e.clientX - dragOrigin.x, y: e.clientY - dragOrigin.y });
          }
        }}
        onMouseUp={() => setDragging(false)}
        onMouseLeave={() => setDragging(false)}
      >
        {viewMode === "video" ? (
          <video
            src={
              jobResult?.artifacts?.find((a: any) => a.role === "ANNOTATED_H264_MP4")
                ? m7Api.artifactUrl(
                    jobResult.job_id,
                    jobResult.artifacts.find((a: any) => a.role === "ANNOTATED_H264_MP4").path
                  )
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
              transition: dragging ? "none" : "transform 0.08s ease",
              maxWidth: "100%",
              maxHeight: "100%",
              aspectRatio: `${W} / ${H}`,
            }}
          >
            <img
              src={m7Api.frameImageUrl(media.media_id, currentFrame)}
              alt={`Frame ${currentFrame}`}
              draggable={false}
              style={{
                width: "100%",
                height: "100%",
                display: "block",
                objectFit: "contain",
                userSelect: "none",
              }}
            />
            <svg
              ref={svgRef}
              viewBox={`0 0 ${W} ${H}`}
              onClick={handleSvgClick}
              style={{
                position: "absolute",
                inset: 0,
                width: "100%",
                height: "100%",
                pointerEvents: "all",
              }}
            >
              {/* ROIs & Counting Lines */}
              {showOverlays.regions &&
                config.regions.map((r) => (
                  <g key={r.region_id}>
                    <polygon
                      points={r.points.map((p) => `${p[0]},${p[1]}`).join(" ")}
                      fill={r.zone_type === "exclusion" ? "rgba(196,120,120,0.14)" : "rgba(120,146,173,0.12)"}
                      stroke={r.zone_type === "exclusion" ? "#C47878" : "#7892AD"}
                      strokeWidth={Math.max(2, W / 500)}
                    />
                    {r.points[0] && (
                      <text
                        x={r.points[0][0] + 6}
                        y={Math.max(18, r.points[0][1] - 6)}
                        fill="#E8EAED"
                        fontSize={Math.max(13, W / 85)}
                        fontFamily="var(--font-mono)"
                      >
                        {r.name} ({r.zone_type})
                      </text>
                    )}
                  </g>
                ))}
              {showOverlays.regions &&
                config.counting_lines.map((ln) => (
                  <g key={ln.line_id}>
                    <line
                      x1={ln.p1[0]}
                      y1={ln.p1[1]}
                      x2={ln.p2[0]}
                      y2={ln.p2[1]}
                      stroke="#C5A36A"
                      strokeWidth={Math.max(2.5, W / 450)}
                    />
                    <text
                      x={ln.p1[0] + 6}
                      y={ln.p1[1] - 6}
                      fill="#C5A36A"
                      fontSize={Math.max(13, W / 85)}
                      fontFamily="var(--font-mono)"
                    >
                      {ln.name} A→B
                    </text>
                  </g>
                ))}

              {/* Active drawing preview */}
              {draftPoints.length > 0 && (
                <polyline
                  points={draftPoints.map((p) => `${p[0]},${p[1]}`).join(" ")}
                  fill="none"
                  stroke="#E8EAED"
                  strokeDasharray="6,4"
                  strokeWidth={Math.max(2, W / 500)}
                />
              )}

              {/* Segmentation Polygons */}
              {showOverlays.masks &&
                activeDetections.map((d) =>
                  d.mask_polygon && d.mask_polygon.length >= 3 ? (
                    <polygon
                      key={`${d.detection_id}_m`}
                      points={d.mask_polygon.map((pt) => `${pt[0]},${pt[1]}`).join(" ")}
                      fill="rgba(115, 151, 129, 0.28)"
                      stroke="#739781"
                      strokeWidth={Math.max(1.5, W / 700)}
                    />
                  ) : null
                )}

              {/* Classical Motion Regions (UNCLASSIFIED) */}
              {showOverlays.motion &&
                activeMotion.map((m) => (
                  <g key={m.region_obs_id}>
                    <rect
                      x={m.bbox_xyxy[0]}
                      y={m.bbox_xyxy[1]}
                      width={m.bbox_xyxy[2] - m.bbox_xyxy[0]}
                      height={m.bbox_xyxy[3] - m.bbox_xyxy[1]}
                      fill="none"
                      stroke="#9CA3AF"
                      strokeDasharray="4,4"
                      strokeWidth={Math.max(1.5, W / 700)}
                    />
                    <text
                      x={m.bbox_xyxy[0]}
                      y={Math.max(14, m.bbox_xyxy[1] - 4)}
                      fill="#9CA3AF"
                      fontSize={Math.max(11, W / 100)}
                      fontFamily="var(--font-mono)"
                    >
                      UNCLASSIFIED_MOTION ({m.method})
                    </text>
                  </g>
                ))}

              {/* Optical Flow Vectors */}
              {showOverlays.flow &&
                activeFlow.slice(0, 120).map((v: FlowVectorRecord, idx: number) => (
                  <line
                    key={idx}
                    x1={v.p1[0]}
                    y1={v.p1[1]}
                    x2={v.p2[0]}
                    y2={v.p2[1]}
                    stroke="#7892AD"
                    strokeOpacity={0.7}
                    strokeWidth={Math.max(1.5, W / 800)}
                  />
                ))}

              {/* Track Trajectories */}
              {showOverlays.tracks &&
                tracks.map((tr) => {
                  const pts = tr.observations
                    .filter((o) => !o.is_predicted && o.frame_index <= currentFrame)
                    .slice(-30)
                    .map((o) => `${(o.bbox_xyxy[0] + o.bbox_xyxy[2]) / 2},${(o.bbox_xyxy[1] + o.bbox_xyxy[3]) / 2}`);
                  if (pts.length < 2) return null;
                  const isSel = selectedTrackId === tr.track_id;
                  return (
                    <polyline
                      key={`traj_${tr.track_id}`}
                      points={pts.join(" ")}
                      fill="none"
                      stroke={isSel ? "#E8EAED" : "#739781"}
                      strokeOpacity={isSel ? 0.95 : 0.65}
                      strokeWidth={isSel ? Math.max(3, W / 420) : Math.max(1.8, W / 650)}
                    />
                  );
                })}

              {/* Predicted-only Track Observations */}
              {showOverlays.predicted &&
                activeTrackObs
                  .filter((o) => o.is_predicted)
                  .map((o) => (
                    <g key={`pred_${o.track_id}`} onClick={() => setSelectedTrackId(o.track_id)} style={{ cursor: "pointer" }}>
                      <rect
                        x={o.bbox_xyxy[0]}
                        y={o.bbox_xyxy[1]}
                        width={o.bbox_xyxy[2] - o.bbox_xyxy[0]}
                        height={o.bbox_xyxy[3] - o.bbox_xyxy[1]}
                        fill="none"
                        stroke="#C5A36A"
                        strokeDasharray="6,4"
                        strokeWidth={Math.max(2, W / 550)}
                      />
                      <text
                        x={o.bbox_xyxy[0]}
                        y={Math.max(14, o.bbox_xyxy[1] - 4)}
                        fill="#C5A36A"
                        fontSize={Math.max(12, W / 95)}
                        fontFamily="var(--font-mono)"
                      >
                        [PREDICTED] #{o.track_id} {o.class_name}
                      </text>
                    </g>
                  ))}

              {/* Observed Detections + Track ID Tags */}
              {showOverlays.boxes &&
                activeDetections.map((d) => {
                  const matchedObs = activeTrackObs.find((o) => o.detection_id === d.detection_id);
                  const isEnh = d.enhancement_status === "enhancement_only";
                  const color = isEnh ? "#C47878" : matchedObs ? "#739781" : "#7892AD";
                  const prefix = isEnh ? "[ENHANCEMENT_ONLY] " : matchedObs ? `#${matchedObs.track_id} ` : "";
                  return (
                    <g
                      key={d.detection_id}
                      onClick={() => matchedObs && setSelectedTrackId(matchedObs.track_id)}
                      style={{ cursor: matchedObs ? "pointer" : "default" }}
                    >
                      <rect
                        x={d.bbox_xyxy[0]}
                        y={d.bbox_xyxy[1]}
                        width={d.bbox_xyxy[2] - d.bbox_xyxy[0]}
                        height={d.bbox_xyxy[3] - d.bbox_xyxy[1]}
                        fill="none"
                        stroke={color}
                        strokeWidth={Math.max(2, W / 520)}
                      />
                      <text
                        x={d.bbox_xyxy[0]}
                        y={Math.max(14, d.bbox_xyxy[1] - 4)}
                        fill={color}
                        fontSize={Math.max(12, W / 90)}
                        fontWeight={600}
                        fontFamily="var(--font-mono)"
                      >
                        {prefix}{d.class_name} {d.raw_score.toFixed(2)}
                      </text>
                    </g>
                  );
                })}
            </svg>
          </div>
        )}
      </div>

      {/* Bottom Scrubber & Frame Stepping */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 8,
          padding: "8px 10px",
          background: "var(--bg-sidebar)",
          borderTop: "1px solid var(--border-subtle)",
        }}
      >
        <Button size="sm" onClick={() => setCurrentFrame(Math.max(0, currentFrame - 10))} title="-10 frames">
          -10
        </Button>
        <Button size="sm" onClick={() => setCurrentFrame(Math.max(0, currentFrame - 1))} title="Previous frame">
          <ChevronLeft size={14} />
        </Button>
        <input
          type="range"
          min={0}
          max={maxFrame}
          value={currentFrame}
          onChange={(e) => setCurrentFrame(Number(e.target.value))}
          style={{ flex: 1, accentColor: "var(--accent)" }}
        />
        <Button size="sm" onClick={() => setCurrentFrame(Math.min(maxFrame, currentFrame + 1))} title="Next frame">
          <ChevronRight size={14} />
        </Button>
        <Button size="sm" onClick={() => setCurrentFrame(Math.min(maxFrame, currentFrame + 10))} title="+10 frames">
          +10
        </Button>
      </div>
    </div>
  );
};
