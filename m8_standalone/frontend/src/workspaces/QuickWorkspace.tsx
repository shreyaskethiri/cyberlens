import React from "react";
import { Play, Sparkles, Square, Upload, Video } from "lucide-react";
import { Badge, Button, Panel } from "../design-system/primitives";
import { useM8 } from "../state/M8WorkbenchContext";
import { AlprFrameViewer } from "../components/AlprFrameViewer";
import { PlateComparisonStrip } from "../components/PlateComparisonStrip";
import { RecognitionUncertaintyPanel } from "../components/RecognitionUncertaintyPanel";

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
    busy,
    runFrameAlpr,
    activeJob,
    jobResult,
    runVideoJob,
    cancelVideoJob,
    startFrame,
    setStartFrame,
    endFrame,
    setEndFrame,
    observations,
    selectedObsIdx,
    setSelectedObsIdx,
    setExportOpen,
  } = useM8();

  const presets: any[] = capabilities?.presets || [];
  const running = activeJob && ["queued", "running", "cancelling"].includes(activeJob.status);

  return (
    <div style={{ display: "grid", gridTemplateColumns: "310px 1fr 370px", gap: 12, flex: 1, minHeight: 0 }}>
      {/* Left Quick Setup Rail */}
      <div style={{ display: "flex", flexDirection: "column", gap: 10, overflowY: "auto" }}>
        <Panel title="1. Load Evidence Footage">
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <label className="ds-btn ds-btn--secondary" style={{ width: "100%" }}>
              <Upload size={14} /> Upload Video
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
            <select className="ds-select ds-select--sm" defaultValue="" onChange={(e) => e.target.value && loadSamplePath(e.target.value)}>
              <option value="" disabled>Select Repo Sample…</option>
              {samples.map((s) => (
                <option key={s.path} value={s.path}>{s.name}</option>
              ))}
            </select>
            {media && (
              <div className="mono" style={{ fontSize: 11, color: "var(--text-secondary)" }}>
                {media.metadata.codec.toUpperCase()} · {media.metadata.width}x{media.metadata.height} · {media.metadata.frame_count}f
              </div>
            )}
          </div>
        </Panel>

        <Panel title="2. Quick ALPR Pipeline">
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <select className="ds-select ds-select--sm" value={config.recipe_id} onChange={(e) => applyPreset(e.target.value)}>
              {presets.map((p) => (
                <option key={p.preset_id} value={p.preset_id}>{p.name}</option>
              ))}
            </select>

            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
              <input type="checkbox" checked={config.enable_multiframe_fusion} onChange={(e) => updateConfig({ enable_multiframe_fusion: e.target.checked })} />
              <span>Multi-Frame Burst Fusion</span>
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
              <input type="checkbox" checked={config.enable_grammar} onChange={(e) => updateConfig({ enable_grammar: e.target.checked })} />
              <span>Indian RTO / BH Grammar Assist</span>
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
              <input
                type="checkbox"
                checked={config.restoration_mode === "compare_all" || config.restoration_mode === "ai_lead"}
                onChange={(e) => updateConfig({ restoration_mode: e.target.checked ? "compare_all" : "conventional" })}
              />
              <span>Include AI-Assisted Compare (LEAD)</span>
            </label>
          </div>
        </Panel>

        <Panel title="3. Recognize Plate">
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <Button variant="secondary" disabled={!media || busy} onClick={runFrameAlpr} style={{ width: "100%" }}>
              <Sparkles size={14} /> {busy ? "Recognizing…" : "Recognize Current Frame"}
            </Button>
            {media && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
                <div>
                  <label style={{ fontSize: 10, color: "var(--text-secondary)" }}>Start f</label>
                  <input type="number" className="ds-input ds-input--sm mono" min={0} value={startFrame} onChange={(e) => setStartFrame(Number(e.target.value))} />
                </div>
                <div>
                  <label style={{ fontSize: 10, color: "var(--text-secondary)" }}>End f</label>
                  <input type="number" className="ds-input ds-input--sm mono" min={startFrame} value={endFrame} onChange={(e) => setEndFrame(Number(e.target.value))} />
                </div>
              </div>
            )}
            {!running ? (
              <Button variant="primary" disabled={!media} onClick={runVideoJob} style={{ width: "100%" }}>
                <Video size={14} /> Process Video Burst
              </Button>
            ) : (
              <Button variant="danger" onClick={cancelVideoJob} style={{ width: "100%" }}>
                <Square size={14} /> Cancel ({activeJob?.progress.progress_pct}%)
              </Button>
            )}

            {activeJob && (
              <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <div className="ds-progress-track">
                  <div className={`ds-progress-fill ${activeJob.status === "completed" ? "ds-progress-fill--success" : ""}`} style={{ width: `${activeJob.progress.progress_pct}%` }} />
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, color: "var(--text-secondary)" }} className="mono">
                  <span>{activeJob.status.toUpperCase()}</span>
                  <span>{activeJob.progress.frames_done}/{activeJob.progress.frames_total}f</span>
                </div>
              </div>
            )}

            {observations.length > 0 && (
              <div style={{ display: "flex", flexDirection: "column", gap: 5, marginTop: 4 }}>
                <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>Detected Plate Tracks ({observations.length})</div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
                  {observations.map((o, idx) => (
                    <Button key={o.plate_observation_id} size="sm" variant={idx === selectedObsIdx ? "primary" : "default"} onClick={() => setSelectedObsIdx(idx)}>
                      <span className="mono">{o.candidates?.[0]?.pattern_text_with_unknowns || o.status}</span>
                    </Button>
                  ))}
                </div>
              </div>
            )}

            {jobResult && (
              <Button size="sm" variant="success" onClick={() => setExportOpen(true)}>
                <Play size={12} /> Open Exports
              </Button>
            )}
          </div>
        </Panel>
      </div>

      {/* Center Video + 5-Way Comparison */}
      <div style={{ display: "flex", flexDirection: "column", gap: 10, minHeight: 0, overflowY: "auto" }}>
        <AlprFrameViewer />
        <PlateComparisonStrip />
      </div>

      {/* Right Recognition, Margins & Uncertainty */}
      <div style={{ overflowY: "auto" }}>
        <RecognitionUncertaintyPanel />
      </div>
    </div>
  );
};
