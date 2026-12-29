import React from "react";
import { Play, Sparkles, Square, Upload } from "lucide-react";
import { Badge, Button, CollapsibleSection, Panel } from "../design-system/primitives";
import { useM7 } from "../state/M7WorkbenchContext";
import { VideoDetectionViewer } from "../components/VideoDetectionViewer";
import { TrackBestFramesInspector } from "../components/TrackBestFramesInspector";

export const ProfessionalWorkspace: React.FC = () => {
  const {
    modelsInfo,
    samples,
    media,
    loadSamplePath,
    uploadVideoFile,
    config,
    updateConfig,
    previewBusy,
    previewDetections,
    previewTelemetry,
    runFramePreview,
    activeJob,
    jobResult,
    events,
    runVideoJob,
    cancelVideoJob,
    startFrame,
    setStartFrame,
    endFrame,
    setEndFrame,
    exportFormats,
    setExportFormats,
    setCurrentFrame,
  } = useM7();

  const running = activeJob && ["queued", "running", "cancelling"].includes(activeJob.status);
  const classCounts: Record<string, number> = jobResult?.events?.class_track_counts || {};
  const lineCounts: Record<string, any> = jobResult?.events?.line_counts || {};
  const stageTimings: Record<string, number> = jobResult?.stage_timings_ms || {};

  const toggleFmt = (fmt: string) => {
    setExportFormats(exportFormats.includes(fmt) ? exportFormats.filter((x) => x !== fmt) : [...exportFormats, fmt]);
  };

  return (
    <div style={{ display: "grid", gridTemplateColumns: "320px 1fr 330px", gap: 12, flex: 1, minHeight: 0 }}>
      {/* Left Configuration Accordion Column */}
      <div style={{ display: "flex", flexDirection: "column", gap: 10, overflowY: "auto", paddingRight: 2 }}>
        <Panel title="Source & Frame Range">
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div style={{ display: "flex", gap: 6 }}>
              <label className="ds-btn ds-btn--sm ds-btn--secondary" style={{ flex: 1 }}>
                <Upload size={12} /> Upload
                <input
                  type="file"
                  accept=".mp4,.mov,.mkv,.avi"
                  style={{ display: "none" }}
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) uploadVideoFile(f);
                  }}
                />
              </label>
              <select
                className="ds-select ds-select--sm"
                style={{ flex: 2 }}
                defaultValue=""
                onChange={(e) => e.target.value && loadSamplePath(e.target.value)}
              >
                <option value="" disabled>Sample Video…</option>
                {samples.map((s) => (
                  <option key={s.path} value={s.path}>{s.name}</option>
                ))}
              </select>
            </div>
            {media && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 6 }}>
                <div>
                  <label style={{ fontSize: 10, color: "var(--text-secondary)" }}>Start f</label>
                  <input type="number" className="ds-input ds-input--sm mono" value={startFrame} min={0} onChange={(e) => setStartFrame(Number(e.target.value))} />
                </div>
                <div>
                  <label style={{ fontSize: 10, color: "var(--text-secondary)" }}>End f</label>
                  <input type="number" className="ds-input ds-input--sm mono" value={endFrame} min={startFrame} onChange={(e) => setEndFrame(Number(e.target.value))} />
                </div>
                <div>
                  <label style={{ fontSize: 10, color: "var(--text-secondary)" }}>Stride</label>
                  <input
                    type="number"
                    className="ds-input ds-input--sm mono"
                    min={1}
                    max={30}
                    value={config.sample_stride}
                    onChange={(e) => updateConfig({ sample_stride: Math.max(1, Number(e.target.value)) })}
                  />
                </div>
              </div>
            )}
          </div>
        </Panel>

        <CollapsibleSection title="Detector, Runtime & Hardware" meta={config.model_id} defaultOpen>
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <label style={{ fontSize: 11, color: "var(--text-secondary)" }}>Pretrained Model</label>
            <select
              className="ds-select ds-select--sm"
              value={config.model_id}
              onChange={(e) => {
                const m = e.target.value;
                updateConfig({
                  model_id: m,
                  enable_segmentation: m === "rtmdet_ins_tiny" ? true : config.enable_segmentation,
                  runtime: m === "ssdlite320_mobilenet_v3" ? "pytorch" : config.runtime === "pytorch" ? "onnxruntime" : config.runtime,
                });
              }}
            >
              {modelsInfo.map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  {m.display_name} ({m.license})
                </option>
              ))}
            </select>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
              <div>
                <label style={{ fontSize: 11, color: "var(--text-secondary)" }}>Runtime</label>
                <select
                  className="ds-select ds-select--sm"
                  value={config.runtime}
                  onChange={(e) => updateConfig({ runtime: e.target.value as any })}
                >
                  <option value="onnxruntime">ONNX Runtime</option>
                  <option value="openvino">OpenVINO</option>
                  <option value="pytorch">PyTorch</option>
                </select>
              </div>
              <div>
                <label style={{ fontSize: 11, color: "var(--text-secondary)" }}>Device</label>
                <select
                  className="ds-select ds-select--sm"
                  value={config.device}
                  onChange={(e) => updateConfig({ device: e.target.value as any })}
                >
                  <option value="cpu">CPU</option>
                  <option value="gpu">Intel GPU (if avail)</option>
                </select>
              </div>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
              <div>
                <label style={{ fontSize: 11, color: "var(--text-secondary)" }}>Conf ({config.conf_threshold.toFixed(2)})</label>
                <input type="range" min={0.05} max={0.90} step={0.05} value={config.conf_threshold} onChange={(e) => updateConfig({ conf_threshold: Number(e.target.value) })} style={{ width: "100%", accentColor: "var(--accent)" }} />
              </div>
              <div>
                <label style={{ fontSize: 11, color: "var(--text-secondary)" }}>NMS IoU ({config.nms_iou_threshold.toFixed(2)})</label>
                <input type="range" min={0.20} max={0.85} step={0.05} value={config.nms_iou_threshold} onChange={(e) => updateConfig({ nms_iou_threshold: Number(e.target.value) })} style={{ width: "100%", accentColor: "var(--accent)" }} />
              </div>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
              <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <input type="checkbox" checked={config.enable_segmentation} onChange={(e) => updateConfig({ enable_segmentation: e.target.checked })} />
                <span>Instance Segmentation Masks (RTMDet-Ins-Tiny)</span>
              </label>
              <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <input type="checkbox" checked={config.enable_tiling} onChange={(e) => updateConfig({ enable_tiling: e.target.checked })} />
                <span>Overlapping 2x2 Tile Scan (Small Objects)</span>
              </label>
              <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <input type="checkbox" checked={config.multi_scale} onChange={(e) => updateConfig({ multi_scale: e.target.checked })} />
                <span>Multi-Scale Inference (1.0x + 1.35x)</span>
              </label>
            </div>
          </div>
        </CollapsibleSection>

        <CollapsibleSection title="Tracking, Motion & Flow" meta={config.tracker_type} defaultOpen>
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <label style={{ fontSize: 11, color: "var(--text-secondary)" }}>Tracker Algorithm</label>
            <select className="ds-select ds-select--sm" value={config.tracker_type} onChange={(e) => updateConfig({ tracker_type: e.target.value as any })}>
              <option value="bytetrack">ByteTrack (2-Stage Kalman + IoU)</option>
              <option value="botsort">BoT-SORT (Camera-Motion Compensated + Appearance)</option>
              <option value="none">None (Detection Only)</option>
            </select>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
              <div>
                <label style={{ fontSize: 11, color: "var(--text-secondary)" }}>Motion Detector</label>
                <select className="ds-select ds-select--sm" value={config.motion_method} onChange={(e) => updateConfig({ motion_method: e.target.value as any })}>
                  <option value="none">Off</option>
                  <option value="frame_diff">Frame Diff</option>
                  <option value="mog2">MOG2 Subtractor</option>
                  <option value="knn">KNN Subtractor</option>
                </select>
              </div>
              <div>
                <label style={{ fontSize: 11, color: "var(--text-secondary)" }}>Optical Flow</label>
                <select className="ds-select ds-select--sm" value={config.flow_method} onChange={(e) => updateConfig({ flow_method: e.target.value as any })}>
                  <option value="lucas_kanade">Lucas-Kanade Sparse</option>
                  <option value="farneback">Farneback Dense</option>
                  <option value="none">Off</option>
                </select>
              </div>
            </div>

            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
              <input type="checkbox" checked={config.relink_enabled} onChange={(e) => updateConfig({ relink_enabled: e.target.checked })} />
              <span>Bounded Re-Link After Brief Occlusion</span>
            </label>
          </div>
        </CollapsibleSection>

        <CollapsibleSection title="Exports & Best-Frame Criteria" meta={`Top-${config.top_k_best_frames}`}>
          <div style={{ display: "flex", flexDirection: "column", gap: 7, fontSize: 12 }}>
            <div>
              <label style={{ fontSize: 11, color: "var(--text-secondary)" }}>Top-K Sharpest Crops per Track</label>
              <input type="number" min={1} max={30} className="ds-input ds-input--sm mono" value={config.top_k_best_frames} onChange={(e) => updateConfig({ top_k_best_frames: Number(e.target.value) })} />
            </div>
            {(
              [
                ["h264_mp4", "Annotated H.264 MP4"],
                ["h265_mp4", "Annotated H.265 HEVC MP4"],
                ["ffv1_mkv", "Lossless FFV1 MKV"],
              ] as const
            ).map(([fmt, lbl]) => (
              <label key={fmt} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <input type="checkbox" checked={exportFormats.includes(fmt)} onChange={() => toggleFmt(fmt)} />
                <span>{lbl}</span>
              </label>
            ))}
          </div>
        </CollapsibleSection>

        <div style={{ display: "flex", gap: 8 }}>
          <Button variant="secondary" disabled={!media || previewBusy} onClick={() => runFramePreview()} style={{ flex: 1 }}>
            <Sparkles size={13} /> Frame
          </Button>
          {!running ? (
            <Button variant="primary" disabled={!media} onClick={runVideoJob} style={{ flex: 2 }}>
              <Play size={13} /> Run Range
            </Button>
          ) : (
            <Button variant="danger" onClick={cancelVideoJob} style={{ flex: 2 }}>
              <Square size={13} /> Cancel ({activeJob?.progress.progress_pct}%)
            </Button>
          )}
        </div>
      </div>

      {/* Center Interactive Frame & Video Canvas */}
      <div style={{ display: "flex", flexDirection: "column", gap: 10, minHeight: 0, overflowY: "auto" }}>
        <VideoDetectionViewer />
        <TrackBestFramesInspector />
      </div>

      {/* Right Analytics & Events Inspector */}
      <div style={{ display: "flex", flexDirection: "column", gap: 10, overflowY: "auto" }}>
        <Panel title="Frame & Summary Telemetry">
          <div style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 12 }}>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
              <Badge mono tone="accent">Frame Dets: {previewDetections.length}</Badge>
              {previewTelemetry && <Badge mono>{previewTelemetry.inference_ms} ms</Badge>}
              {jobResult && <Badge mono tone="success">FPS {(jobResult.summary?.total_elapsed_sec > 0 ? (jobResult.coverage?.total_frames_in_range / jobResult.summary.total_elapsed_sec).toFixed(1) : "—")}</Badge>}
            </div>
            {Object.keys(classCounts).length > 0 && (
              <table className="ds-table" style={{ marginTop: 4 }}>
                <thead>
                  <tr><th>Class</th><th style={{ textAlign: "right" }}>Unique Tracks</th></tr>
                </thead>
                <tbody>
                  {Object.entries(classCounts).map(([c, n]) => (
                    <tr key={c}><td>{c}</td><td className="mono" style={{ textAlign: "right" }}>{n}</td></tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </Panel>

        <Panel title="Regions, Lines & Events" actions={<Badge mono>{events.length} events</Badge>}>
          {Object.keys(lineCounts).length > 0 && (
            <div style={{ marginBottom: 8, display: "flex", flexDirection: "column", gap: 4 }}>
              {Object.entries(lineCounts).map(([lid, cnt]: any) => (
                <div key={lid} style={{ fontSize: 11 }} className="mono">
                  Line {lid}: A→B {cnt.AB} · B→A {cnt.BA}
                </div>
              ))}
            </div>
          )}
          <div style={{ maxHeight: 200, overflowY: "auto", display: "flex", flexDirection: "column", gap: 4 }}>
            {!events.length ? (
              <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                Draw an ROI Polygon or Counting Line above the video, then run tracking to record entry/exit & crossing timestamps.
              </div>
            ) : (
              events.slice(0, 60).map((ev) => (
                <div
                  key={ev.event_id}
                  onClick={() => setCurrentFrame(ev.frame_index)}
                  style={{
                    padding: "5px 8px",
                    background: "var(--bg-app)",
                    borderRadius: 4,
                    border: "1px solid var(--border-subtle)",
                    fontSize: 11,
                    cursor: "pointer",
                  }}
                  className="mono"
                >
                  f{ev.frame_index} · #{ev.track_id} {ev.class_name} · <strong>{ev.event_type}</strong> ({ev.target_name})
                </div>
              ))
            )}
          </div>
        </Panel>

        {Object.keys(stageTimings).length > 0 && (
          <Panel title="Stage Latency Summary (ms)">
            <table className="ds-table">
              <tbody>
                {Object.entries(stageTimings).map(([k, v]) => (
                  <tr key={k}>
                    <td className="mono">{k}</td>
                    <td className="mono" style={{ textAlign: "right" }}>{v} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Panel>
        )}
      </div>
    </div>
  );
};
