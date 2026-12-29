import React from "react";
import { Download, Layers, PlayCircle, ShieldCheck, Sparkles, Upload } from "lucide-react";
import { Badge, Button, Panel } from "../design-system/primitives";
import { useM9Workbench } from "../state/M9WorkbenchContext";
import { CandidateStripAndQuality } from "../components/CandidateStripAndQuality";
import { FaceComparisonViewer } from "../components/FaceComparisonViewer";
import { VideoFaceViewer } from "../components/VideoFaceViewer";

export const QuickWorkspace: React.FC = () => {
  const {
    video,
    samples,
    presets,
    config,
    applyPreset,
    loadSampleClip,
    uploadVideoFile,
    runFrameRestore,
    runMultiFrameBurst,
    runFullVideoJob,
    cancelActiveJob,
    activeJob,
    busy,
    selectedObservation,
    setExportOpen,
  } = useM9Workbench();

  const fileRef = React.useRef<HTMLInputElement | null>(null);
  const jobRunning = activeJob && (activeJob.status === "queued" || activeJob.status === "running");

  return (
    <div style={{ display: "grid", gridTemplateColumns: "310px 1fr", gap: 12, alignItems: "start" }}>
      <aside style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <Panel title="1. Load CCTV Video">
          <input
            ref={fileRef}
            type="file"
            accept="video/*,.mp4,.mkv,.avi,.mov,.hevc,.h264,.h265"
            style={{ display: "none" }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void uploadVideoFile(f);
            }}
          />
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <Button variant="primary" onClick={() => fileRef.current?.click()} disabled={busy}>
              <Upload size={14} /> Import Local Footage
            </Button>
            <div className="ds-label" style={{ marginTop: 4 }}>Evaluation Test Clips</div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
              {samples.map((s) => (
                <Button key={s.sample_id} size="sm" onClick={() => void loadSampleClip(s.sample_id)} disabled={busy} title={s.description}>
                  {s.sample_id.replace("cctv_", "").replace(/_/g, " ")}
                </Button>
              ))}
            </div>
            {video && (
              <div className="mono" style={{ fontSize: 11, color: "var(--text-secondary)", marginTop: 4 }}>
                {video.metadata.filename} · {video.metadata.frame_count}f @ {video.metadata.fps}fps
              </div>
            )}
          </div>
        </Panel>

        <Panel title="2. Restoration Mode (Presets)">
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {presets.map((p) => {
              const active = config.recipe_id === p.preset_id;
              const isLead = p.enable_gfpgan || p.enable_codeformer;
              return (
                <button
                  key={p.preset_id}
                  type="button"
                  onClick={() => applyPreset(p)}
                  disabled={busy}
                  style={{
                    textAlign: "left",
                    padding: "8px 10px",
                    borderRadius: "var(--radius-md)",
                    background: active ? "var(--bg-elevated)" : "var(--bg-sidebar)",
                    border: `1px solid ${active ? (isLead ? "var(--status-warning-border)" : "var(--border-focus)") : "var(--border-subtle)"}`,
                    color: "var(--text-primary)",
                    cursor: "pointer",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, marginBottom: 4 }}>
                    <span style={{ fontWeight: 600, fontSize: 12 }}>{p.name}</span>
                    <Badge tone={isLead ? "warning" : "success"} mono>
                      {isLead ? "LEAD" : "EVID"}
                    </Badge>
                  </div>
                  <div style={{ fontSize: 11, color: "var(--text-secondary)", lineHeight: 1.4 }}>{p.description}</div>
                </button>
              );
            })}
          </div>
        </Panel>

        <Panel title="3. Execute & Export">
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <Button variant="primary" onClick={() => void runFrameRestore()} disabled={!video || busy}>
              <Sparkles size={14} /> Enhance Current Frame
            </Button>
            <Button onClick={() => void runMultiFrameBurst()} disabled={!video || busy}>
              <Layers size={14} /> Run Multi-Frame Burst
            </Button>
            {!jobRunning ? (
              <Button variant="success" onClick={() => void runFullVideoJob(["h264_mp4"])} disabled={!video || busy}>
                <PlayCircle size={14} /> Process Full Video Clip
              </Button>
            ) : (
              <Button variant="danger" onClick={() => void cancelActiveJob()}>
                Cancel Job ({activeJob?.progress_pct.toFixed(0)}%)
              </Button>
            )}
            <Button onClick={() => setExportOpen(true)} disabled={!selectedObservation && !activeJob}>
              <Download size={14} /> Export Crops / Manifest
            </Button>

            {activeJob && (
              <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>
                Job status: <strong style={{ color: "var(--text-primary)" }}>{activeJob.status.toUpperCase()}</strong> ({activeJob.stage})
              </div>
            )}
          </div>
        </Panel>

        {selectedObservation && (
          <Panel
            title={
              <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <ShieldCheck size={14} color="var(--accent)" />
                <span>Integrity & Limitations</span>
              </span>
            }
          >
            <div style={{ fontSize: 11, color: "var(--text-secondary)", lineHeight: 1.5, display: "flex", flexDirection: "column", gap: 6 }}>
              <div>
                <strong>Biometric Recognition:</strong> Disabled (0 identity models).
              </div>
              {selectedObservation.uncertainty_analysis?.statements?.map((s, idx) => (
                <div key={idx} style={{ color: s.startsWith("INSUFFICIENT") ? "var(--status-error)" : "var(--status-warning)" }}>
                  • {s}
                </div>
              ))}
              <div style={{ color: "var(--text-muted)" }}>{selectedObservation.uncertainty_analysis?.forensic_disclosure}</div>
            </div>
          </Panel>
        )}
      </aside>

      <main style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
          <VideoFaceViewer />
          <FaceComparisonViewer />
        </div>
        <CandidateStripAndQuality />
      </main>
    </div>
  );
};
