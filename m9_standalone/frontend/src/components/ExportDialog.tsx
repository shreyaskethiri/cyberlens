import React from "react";
import { Download, ShieldAlert } from "lucide-react";
import { m9Api } from "../api/client";
import { Badge, Button, Dialog } from "../design-system/primitives";
import { useM9Workbench } from "../state/M9WorkbenchContext";

export const ExportDialog: React.FC = () => {
  const { exportOpen, setExportOpen, activeJob, selectedObservation, runFullVideoJob } = useM9Workbench();

  const artifacts = activeJob?.result?.artifacts || [];
  const alts = selectedObservation?.alternatives || {};

  const downloadDataUrl = (dataUrl: string, filename: string) => {
    const a = document.createElement("a");
    a.href = dataUrl;
    a.download = filename;
    a.click();
  };

  return (
    <Dialog
      open={exportOpen}
      onClose={() => setExportOpen(false)}
      title="Export Evidentiary & LEAD Derivatives"
      maxWidth={740}
      footer={
        <Button onClick={() => setExportOpen(false)}>Close</Button>
      }
    >
      <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        <div
          style={{
            padding: "8px 10px",
            background: "var(--status-warning-dim)",
            border: "1px solid var(--status-warning-border)",
            borderRadius: "var(--radius-md)",
            display: "flex",
            gap: 8,
            alignItems: "center",
            fontSize: 12,
            color: "var(--status-warning)",
          }}
        >
          <ShieldAlert size={16} />
          <span>
            Conservative crops/videos retain CONVENTIONAL_DERIVATIVE provenance. Neural/GFPGAN/CodeFormer exports are watermarked LEAD outputs and are NEVER identification evidence.
          </span>
        </div>

        <div>
          <div style={{ fontWeight: 600, marginBottom: 8 }}>Current Inspected Frame Crop Downloads (PNG)</div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 8 }}>
            {Object.values(alts)
              .filter((a) => a.image_b64)
              .map((a) => (
                <div
                  key={a.variant_id}
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    padding: "6px 10px",
                    background: "var(--bg-sidebar)",
                    border: "1px solid var(--border-subtle)",
                    borderRadius: "var(--radius-sm)",
                    gap: 8,
                  }}
                >
                  <div style={{ overflow: "hidden" }}>
                    <div style={{ fontSize: 12, fontWeight: 500, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                      {a.display_name}
                    </div>
                    <Badge tone={a.effective_tier === "lead" ? "warning" : "success"} mono>
                      {a.output_class}
                    </Badge>
                  </div>
                  <Button
                    size="sm"
                    onClick={() => downloadDataUrl(a.image_b64!, `m9_${a.variant_id}.png`)}
                  >
                    <Download size={12} /> PNG
                  </Button>
                </div>
              ))}
          </div>
        </div>

        <div style={{ borderTop: "1px solid var(--border-subtle)", paddingTop: 12 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <span style={{ fontWeight: 600 }}>Full Video Package & Provenance Manifest</span>
            {!activeJob && (
              <Button size="sm" variant="primary" onClick={() => void runFullVideoJob(["h264_mp4", "h265_mp4"])}>
                Generate H.264/H.265 Export Package
              </Button>
            )}
          </div>
          {activeJob && (
            <div style={{ fontSize: 12, color: "var(--text-secondary)", marginBottom: 8 }}>
              Job <span className="mono">{activeJob.job_id}</span>: <strong style={{ color: "var(--text-primary)" }}>{activeJob.status.toUpperCase()}</strong> ({activeJob.progress_pct.toFixed(0)}%)
            </div>
          )}
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {artifacts.map((art, idx) => (
              <div
                key={art.role + idx}
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  padding: "6px 10px",
                  background: "var(--bg-sidebar)",
                  border: "1px solid var(--border-subtle)",
                  borderRadius: "var(--radius-sm)",
                }}
              >
                <div>
                  <div className="mono" style={{ fontSize: 11 }}>{art.role}</div>
                  {art.sha256 && <div className="mono" style={{ fontSize: 10, color: "var(--text-muted)" }}>sha256: {art.sha256.slice(0, 18)}...</div>}
                </div>
                {activeJob && (
                  <a href={m9Api.artifactUrl(activeJob.job_id, idx)} download style={{ textDecoration: "none" }}>
                    <Button size="sm">
                      <Download size={12} /> Download
                    </Button>
                  </a>
                )}
              </div>
            ))}
          </div>
        </div>
      </div>
    </Dialog>
  );
};
