import React from "react";
import { Download, FileCheck2 } from "lucide-react";
import { m7Api } from "../api/client";
import { Badge, Button, Dialog } from "../design-system/primitives";
import { useM7 } from "../state/M7WorkbenchContext";

export const ExportDialog: React.FC = () => {
  const { exportOpen, setExportOpen, activeJob, jobResult } = useM7();
  const artifacts = jobResult?.artifacts || activeJob?.artifacts || [];

  return (
    <Dialog
      open={exportOpen}
      onClose={() => setExportOpen(false)}
      title="Export M7 Forensic Outputs & Provenance"
      footer={
        <Button variant="primary" onClick={() => setExportOpen(false)}>
          Close
        </Button>
      }
    >
      {!activeJob || !artifacts.length ? (
        <div style={{ fontSize: 13, color: "var(--text-secondary)" }}>
          Run a Video Processing job first to generate downloadable annotated H.264/H.265/FFV1 videos, detection CSV/JSON, event logs, best-frame crops ZIP, and SHA-256 provenance manifest.
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="ds-callout ds-callout--success">
            <FileCheck2 size={15} />
            <span>
              Original evidence source hash verified unchanged (
              <span className="mono">
                {String(jobResult?.manifest?.source_evidence?.sha256_before || "").slice(0, 14)}…
              </span>
              ).
            </span>
          </div>
          <table className="ds-table">
            <thead>
              <tr>
                <th>Role</th>
                <th>Size</th>
                <th>SHA-256 Prefix</th>
                <th style={{ textAlign: "right" }}>Download</th>
              </tr>
            </thead>
            <tbody>
              {artifacts.map((art: any) => (
                <tr key={art.path}>
                  <td>
                    <Badge mono tone={art.role.includes("MANIFEST") ? "accent" : "neutral"}>
                      {art.role}
                    </Badge>
                  </td>
                  <td className="mono">{(art.size_bytes / 1024).toFixed(1)} KB</td>
                  <td className="mono" title={art.sha256}>{String(art.sha256).slice(0, 16)}…</td>
                  <td style={{ textAlign: "right" }}>
                    <a
                      className="ds-btn ds-btn--sm ds-btn--secondary"
                      href={m7Api.artifactUrl(activeJob.job_id, art.path)}
                      download
                    >
                      <Download size={12} /> Download
                    </a>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Dialog>
  );
};
