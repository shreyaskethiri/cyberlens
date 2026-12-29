import React, { useState } from "react";
import { Download, Film, Play, Sliders, Square } from "lucide-react";
import { Badge, Button } from "../../design-system";
import { useM5Workbench } from "../../state/M5WorkbenchContext";

export const ExecutionBar: React.FC = () => {
  const {
    video,
    currentFrame,
    roi,
    rangeStart,
    setRangeStart,
    rangeEnd,
    setRangeEnd,
    runFramePreview,
    submitJob,
    cancelActiveJob,
    activeJob,
    busyMsg,
    setExportDialogOpen,
  } = useM5Workbench();

  const [previewScope, setPreviewScope] = useState<"frame" | "roi" | "temporal">("frame");
  const isJobRunning = activeJob?.status === "RUNNING" || activeJob?.status === "QUEUED";

  const handleRunSelectedPreview = () => {
    if (previewScope === "frame") runFramePreview(currentFrame, false);
    else if (previewScope === "roi") runFramePreview(currentFrame, true);
    else submitJob("temporal_preview");
  };

  return (
    <div
      className="ds-panel"
      style={{
        padding: "10px 14px",
        display: "flex",
        flexDirection: "column",
        gap: 10,
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
          flexWrap: "wrap",
        }}
      >
        {/* GROUP 1: PREVIEW ACTIONS */}
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span style={{ fontSize: 12, fontWeight: 600, color: "var(--text-secondary)" }}>
            Preview
          </span>
          <select
            aria-label="Preview Scope"
            className="ds-select ds-select--sm"
            value={previewScope}
            onChange={(e) => setPreviewScope(e.target.value as any)}
            style={{ width: 175 }}
          >
            <option value="frame">Current Frame (#{currentFrame})</option>
            <option value="roi" disabled={!roi}>
              Selected ROI {roi ? `(${roi[2]}×${roi[3]})` : "(Draw on video)"}
            </option>
            <option value="temporal">Short Temporal Sequence (25f)</option>
          </select>

          <Button
            variant="primary"
            disabled={!video || Boolean(busyMsg) || (previewScope === "temporal" && isJobRunning) || (previewScope === "roi" && !roi)}
            onClick={handleRunSelectedPreview}
          >
            <Play size={13} />
            <span>
              {previewScope === "frame"
                ? "Run Frame Preview"
                : previewScope === "roi"
                ? "Preview ROI"
                : "Preview Sequence"}
            </span>
          </Button>
        </div>

        {/* GROUP 2: PROCESS & EXPORT ACTIONS */}
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span style={{ fontSize: 12, fontWeight: 600, color: "var(--text-secondary)" }}>
            Process
          </span>

          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 5,
              background: "var(--bg-app)",
              border: "1px solid var(--border-subtle)",
              borderRadius: "var(--radius-md)",
              padding: "2px 6px",
            }}
          >
            <span style={{ fontSize: 11, color: "var(--text-muted)" }}>Range</span>
            <input
              type="number"
              aria-label="Range start frame"
              className="ds-input ds-input--sm mono"
              value={rangeStart}
              min={0}
              max={Math.max(0, (video?.metadata.frame_count || 1) - 1)}
              onChange={(e) => setRangeStart(Number(e.target.value))}
              style={{ width: 58, height: 24, padding: "0 4px" }}
            />
            <span style={{ color: "var(--text-muted)", fontSize: 11 }}>–</span>
            <input
              type="number"
              aria-label="Range end frame"
              className="ds-input ds-input--sm mono"
              value={rangeEnd}
              min={rangeStart}
              max={Math.max(0, (video?.metadata.frame_count || 1) - 1)}
              onChange={(e) => setRangeEnd(Number(e.target.value))}
              style={{ width: 58, height: 24, padding: "0 4px" }}
            />
            <Button
              size="sm"
              disabled={!video || isJobRunning}
              onClick={() => submitJob("range_process")}
              title="Process selected frame range with full provenance manifest"
            >
              <Sliders size={12} />
              <span>Run Range</span>
            </Button>
          </div>

          <Button
            variant="success"
            disabled={!video || isJobRunning}
            onClick={() => submitJob("full_video")}
            title="Process full video with selected export codecs and SHA-256 ledger"
          >
            <Film size={13} />
            <span>Process Full Video ({video?.metadata.frame_count || 0}f)</span>
          </Button>

          {isJobRunning && (
            <Button variant="danger" onClick={cancelActiveJob}>
              <Square size={12} />
              <span>Cancel Job</span>
            </Button>
          )}
        </div>
      </div>

      {/* Persistent Active Job Telemetry Bar */}
      {activeJob && (
        <div
          style={{
            background: "var(--bg-sidebar)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: "8px 10px",
            display: "flex",
            flexDirection: "column",
            gap: 6,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap", fontSize: 12 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span className="mono" style={{ color: "var(--text-primary)", fontWeight: 600 }}>
                {activeJob.job_id}
              </span>
              <Badge
                tone={
                  activeJob.status === "COMPLETED"
                    ? "success"
                    : activeJob.status === "FAILED" || activeJob.status === "CANCELLED"
                    ? "error"
                    : "accent"
                }
              >
                {activeJob.status}
              </Badge>
              <span style={{ color: "var(--text-secondary)", fontSize: 11 }}>{activeJob.mode}</span>
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <span className="mono" style={{ fontSize: 11, color: "var(--text-secondary)" }}>
                {activeJob.progress.frames_done}/{activeJob.progress.frames_total}f · {activeJob.progress.fps} fps · {activeJob.progress.elapsed_sec}s elapsed · ETA {activeJob.progress.eta_sec}s · Peak {activeJob.progress.peak_rss_mb} MB
              </span>
              {activeJob.status === "COMPLETED" && (
                <Button size="sm" variant="primary" onClick={() => setExportDialogOpen(true)}>
                  <Download size={12} />
                  <span>Download Output</span>
                </Button>
              )}
            </div>
          </div>

          <div className="ds-progress-track">
            <div
              className={`ds-progress-fill ${
                activeJob.status === "FAILED"
                  ? "ds-progress-fill--error"
                  : activeJob.status === "COMPLETED"
                  ? "ds-progress-fill--success"
                  : ""
              }`}
              style={{ width: `${activeJob.progress.progress_pct}%` }}
            />
          </div>

          {activeJob.error && (
            <div style={{ color: "#E5AEAE", fontSize: 11 }}>{activeJob.error}</div>
          )}
        </div>
      )}
    </div>
  );
};
