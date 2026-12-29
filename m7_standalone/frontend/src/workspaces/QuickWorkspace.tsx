import React from "react";
import { Play, Sparkles, Square, Upload, Video } from "lucide-react";
import { Badge, Button, Panel } from "../design-system/primitives";
import { useM7 } from "../state/M7WorkbenchContext";
import { VideoDetectionViewer } from "../components/VideoDetectionViewer";
import { TrackBestFramesInspector } from "../components/TrackBestFramesInspector";

export const QuickWorkspace: React.FC = () => {
  const {
    capabilities,
    samples,
    media,
    loadSamplePath,
    uploadVideoFile,
    config,
    updateConfig,
    applyPreset,
    previewBusy,
    previewDetections,
    runFramePreview,
    activeJob,
    jobResult,
    runVideoJob,
    cancelVideoJob,
    startFrame,
    setStartFrame,
    endFrame,
    setEndFrame,
    setExportOpen,
  } = useM7();

  const presets: any[] = capabilities?.presets || [];
  const running = activeJob && ["queued", "running", "cancelling"].includes(activeJob.status);

  return (
    <div style={{ display: "grid", gridTemplateColumns: "330px 1fr", gap: 14, flex: 1, minHeight: 0 }}>
      {/* Left Focused Workflow Rail */}
      <div style={{ display: "flex", flexDirection: "column", gap: 12, overflowY: "auto", paddingRight: 2 }}>
        <Panel title="1. Load CCTV Footage">
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <label className="ds-btn ds-btn--secondary" style={{ width: "100%" }}>
              <Upload size={14} /> Upload MP4 Video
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
              defaultValue=""
              onChange={(e) => {
                if (e.target.value) loadSamplePath(e.target.value);
              }}
            >
              <option value="" disabled>Select Repo Sample Video…</option>
              {samples.map((s) => (
                <option key={s.path} value={s.path}>
                  {s.name} ({(s.size_bytes / (1024 * 1024)).toFixed(1)} MB)
                </option>
              ))}
            </select>
            {media && (
              <div style={{ fontSize: 11, color: "var(--text-secondary)" }} className="mono">
                {media.metadata.codec.toUpperCase()} · {media.metadata.width}x{media.metadata.height} · {media.metadata.fps} fps · {media.metadata.frame_count}f
              </div>
            )}
          </div>
        </Panel>

        <Panel title="2. Quick Preset & Target Classes">
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
              <label style={{ fontSize: 11, color: "var(--text-secondary)" }}>Detection Workflow Preset</label>
              <select
                className="ds-select ds-select--sm"
                value={config.recipe_id}
                onChange={(e) => applyPreset(e.target.value)}
              >
                {presets.map((p) => (
                  <option key={p.preset_id} value={p.preset_id}>{p.name}</option>
                ))}
              </select>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
              <label style={{ fontSize: 11, color: "var(--text-secondary)" }}>Target Object Group</label>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                {(
                  [
                    ["vehicles_and_people", "Vehicles & People"],
                    ["vehicles", "Vehicles Only"],
                    ["people", "People Only"],
                    ["all", "All 80 Classes"],
                  ] as const
                ).map(([gid, label]) => (
                  <Button
                    key={gid}
                    size="sm"
                    variant={config.target_group === gid ? "primary" : "default"}
                    onClick={() => updateConfig({ target_group: gid })}
                  >
                    {label}
                  </Button>
                ))}
              </div>
            </div>

            <div>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, marginBottom: 3 }}>
                <span style={{ color: "var(--text-secondary)" }}>Confidence Threshold</span>
                <span className="mono">{config.conf_threshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.10}
                max={0.85}
                step={0.05}
                value={config.conf_threshold}
                onChange={(e) => updateConfig({ conf_threshold: Number(e.target.value) })}
                style={{ width: "100%", accentColor: "var(--accent)" }}
              />
            </div>
          </div>
        </Panel>

        <Panel title="3. Detect & Track">
          <div style={{ display: "flex", flexDirection: "column", gap: 9 }}>
            <Button
              variant="secondary"
              disabled={!media || previewBusy}
              onClick={() => runFramePreview()}
              style={{ width: "100%" }}
            >
              <Sparkles size={14} /> {previewBusy ? "Detecting Frame…" : "Preview Current Frame"}
            </Button>

            {media && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
                <div>
                  <label style={{ fontSize: 10, color: "var(--text-secondary)" }}>Start Frame</label>
                  <input
                    type="number"
                    className="ds-input ds-input--sm mono"
                    min={0}
                    max={Math.max(0, media.metadata.frame_count - 1)}
                    value={startFrame}
                    onChange={(e) => setStartFrame(Number(e.target.value))}
                  />
                </div>
                <div>
                  <label style={{ fontSize: 10, color: "var(--text-secondary)" }}>End Frame</label>
                  <input
                    type="number"
                    className="ds-input ds-input--sm mono"
                    min={startFrame}
                    max={Math.max(0, media.metadata.frame_count - 1)}
                    value={endFrame}
                    onChange={(e) => setEndFrame(Number(e.target.value))}
                  />
                </div>
              </div>
            )}

            {!running ? (
              <Button variant="primary" disabled={!media} onClick={runVideoJob} style={{ width: "100%" }}>
                <Video size={14} /> Process Video Range
              </Button>
            ) : (
              <Button variant="danger" onClick={cancelVideoJob} style={{ width: "100%" }}>
                <Square size={14} /> Cancel Job ({activeJob?.progress.progress_pct}%)
              </Button>
            )}

            {activeJob && (
              <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                <div className="ds-progress-track">
                  <div
                    className={`ds-progress-fill ${activeJob.status === "completed" ? "ds-progress-fill--success" : activeJob.status === "failed" ? "ds-progress-fill--error" : ""}`}
                    style={{ width: `${activeJob.progress.progress_pct}%` }}
                  />
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, color: "var(--text-secondary)" }} className="mono">
                  <span>{activeJob.status.toUpperCase()}</span>
                  <span>{activeJob.progress.frames_done}/{activeJob.progress.frames_total}f · {activeJob.progress.fps} fps</span>
                </div>
              </div>
            )}

            {(previewDetections.length > 0 || jobResult) && (
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 2 }}>
                <Badge tone="accent" mono>Frame Dets: {previewDetections.length}</Badge>
                {jobResult && (
                  <>
                    <Badge tone="success" mono>Tracks: {jobResult.summary?.total_tracks ?? 0}</Badge>
                    <Button size="sm" variant="success" onClick={() => setExportOpen(true)}>
                      <Play size={12} /> Open Exports
                    </Button>
                  </>
                )}
              </div>
            )}
          </div>
        </Panel>
      </div>

      {/* Center Canvas + Track Strip */}
      <div style={{ display: "flex", flexDirection: "column", gap: 12, minHeight: 0, overflowY: "auto" }}>
        <VideoDetectionViewer />
        <TrackBestFramesInspector />
      </div>
    </div>
  );
};
