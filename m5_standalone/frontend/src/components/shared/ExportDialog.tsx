import React from "react";
import { Download, FileCode2, FileJson, Film } from "lucide-react";
import { Badge, Button, Dialog } from "../../design-system";
import { useM5Workbench } from "../../state/M5WorkbenchContext";
import { downloadJsonFile } from "../../utils/recipeLogic";

function formatBytes(b: number): string {
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / (1024 * 1024)).toFixed(2)} MB`;
}

export const ExportDialog: React.FC = () => {
  const {
    exportDialogOpen,
    setExportDialogOpen,
    exportFormats,
    toggleExportFormat,
    exportPngs,
    setExportPngs,
    video,
    recipe,
    preview,
    activeJob,
    submitJob,
    openJobManifestModal,
  } = useM5Workbench();

  const metricsData = activeJob?.metrics_comparison || preview?.comparison || null;

  return (
    <Dialog
      open={exportDialogOpen}
      onClose={() => setExportDialogOpen(false)}
      maxWidth={740}
      title="Export Video, Frame Sequence & Forensic Provenance"
      footer={
        <>
          <Button onClick={() => setExportDialogOpen(false)}>Close</Button>
          <Button
            variant="primary"
            disabled={!video || activeJob?.status === "RUNNING"}
            onClick={async () => {
              await submitJob("full_video");
              setExportDialogOpen(false);
            }}
          >
            <Film size={13} />
            <span>Process & Export Full Video</span>
          </Button>
        </>
      }
    >
      <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
        {/* Video Codec & Frame Options */}
        <div
          style={{
            background: "var(--bg-sidebar)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: 12,
          }}
        >
          <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 8 }}>
            Video & Image Export Targets
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
            {[
              { id: "h264_mp4", title: "H.264 MP4 (Universal Default)", note: "Standard 8-bit compatible playback" },
              { id: "h265_mp4", title: "H.265 / HEVC MP4", note: "Preserves 10-bit depth when source is >=10-bit" },
              { id: "ffv1_mkv", title: "Lossless FFV1 MKV", note: "Archival mathematically lossless container" },
            ].map((item) => (
              <label
                key={item.id}
                style={{
                  display: "flex",
                  alignItems: "flex-start",
                  gap: 8,
                  padding: 8,
                  borderRadius: "var(--radius-sm)",
                  background: "var(--bg-panel)",
                  border: `1px solid ${exportFormats.includes(item.id) ? "var(--accent-border)" : "var(--border-subtle)"}`,
                  cursor: "pointer",
                }}
              >
                <input
                  type="checkbox"
                  checked={exportFormats.includes(item.id)}
                  onChange={() => toggleExportFormat(item.id)}
                  style={{ marginTop: 2 }}
                />
                <div>
                  <div style={{ fontSize: 12, fontWeight: 600 }}>{item.title}</div>
                  <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>{item.note}</div>
                </div>
              </label>
            ))}

            <label
              style={{
                display: "flex",
                alignItems: "flex-start",
                gap: 8,
                padding: 8,
                borderRadius: "var(--radius-sm)",
                background: "var(--bg-panel)",
                border: `1px solid ${exportPngs ? "var(--accent-border)" : "var(--border-subtle)"}`,
                cursor: "pointer",
              }}
            >
              <input
                type="checkbox"
                checked={exportPngs}
                onChange={(e) => setExportPngs(e.target.checked)}
                style={{ marginTop: 2 }}
              />
              <div>
                <div style={{ fontSize: 12, fontWeight: 600 }}>PNG Frame Sequence (.zip)</div>
                <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>Exports uncompressed per-frame PNGs alongside video</div>
              </div>
            </label>
          </div>
        </div>

        {/* Immediate Client Reports & Recipe Exports */}
        <div
          style={{
            background: "var(--bg-sidebar)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: 12,
          }}
        >
          <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 8 }}>
            Configuration & Metric Reports
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <Button
              size="sm"
              onClick={() => downloadJsonFile(`${recipe.recipe_id || "m5_recipe"}.json`, recipe)}
            >
              <FileJson size={13} />
              <span>Export Pipeline Recipe (.json)</span>
            </Button>

            <Button
              size="sm"
              disabled={!metricsData}
              onClick={() =>
                metricsData &&
                downloadJsonFile(`m5_quality_metrics_${video?.video_id || "clip"}.json`, metricsData)
              }
            >
              <FileJson size={13} />
              <span>Export Quality Metrics (.json)</span>
            </Button>
          </div>
        </div>

        {/* Completed Job Artifacts */}
        <div
          style={{
            background: "var(--bg-sidebar)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            padding: 12,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 8 }}>
            <span style={{ fontSize: 13, fontWeight: 600 }}>
              Generated Job Package {activeJob ? `(${activeJob.job_id})` : ""}
            </span>
            {activeJob && <Badge tone={activeJob.status === "COMPLETED" ? "success" : "neutral"}>{activeJob.status}</Badge>}
          </div>

          {activeJob?.status === "COMPLETED" && activeJob.artifacts ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                <Button size="sm" variant="secondary" onClick={() => openJobManifestModal(activeJob.job_id)}>
                  <FileCode2 size={13} />
                  <span>Inspect Provenance Manifest</span>
                </Button>
                <a className="ds-btn ds-btn--sm" href={`/api/jobs/${activeJob.job_id}/download/manifest.json`} download>
                  <Download size={12} />
                  <span>Manifest (.json)</span>
                </a>
                <a className="ds-btn ds-btn--sm" href={`/api/jobs/${activeJob.job_id}/download/frame_ledger.jsonl`} download>
                  <Download size={12} />
                  <span>Frame Ledger (.jsonl)</span>
                </a>
                {(activeJob.artifacts.some((a) => a.role.toUpperCase().includes("PNG")) || exportPngs) && (
                  <a className="ds-btn ds-btn--sm" href={`/api/jobs/${activeJob.job_id}/download-png-zip`} download>
                    <Download size={12} />
                    <span>PNG Sequence (.zip)</span>
                  </a>
                )}
              </div>

              <div style={{ overflowX: "auto", border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-sm)" }}>
                <table className="ds-table mono">
                  <thead>
                    <tr>
                      <th>Role</th>
                      <th>Filename</th>
                      <th>Size</th>
                      <th>SHA-256</th>
                      <th>Download</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeJob.artifacts.map((a, idx) => {
                      const fname = a.path.split(/[\\/]/).pop() || a.path;
                      return (
                        <tr key={idx}>
                          <td>{a.role}</td>
                          <td>{fname}</td>
                          <td>{formatBytes(a.size_bytes)}</td>
                          <td style={{ color: "var(--text-muted)" }}>{a.sha256.slice(0, 16)}…</td>
                          <td>
                            <a className="ds-btn ds-btn--sm ds-btn--success" href={`/api/jobs/${activeJob.job_id}/download/${fname}`} download>
                              <Download size={11} />
                              <span>Save</span>
                            </a>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
              Run a Range or Full Video process to generate verified video files, manifests, and per-frame SHA-256 ledgers.
            </div>
          )}
        </div>
      </div>
    </Dialog>
  );
};
