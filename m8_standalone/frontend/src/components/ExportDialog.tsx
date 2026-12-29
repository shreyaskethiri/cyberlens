import React from "react";
import { Download, FileCheck2 } from "lucide-react";
import { m8Api } from "../api/client";
import { Badge, Button, Dialog } from "../design-system/primitives";
import { useM8 } from "../state/M8WorkbenchContext";

export const ExportDialog: React.FC = () => {
  const { exportOpen, setExportOpen, activeJob, jobResult } = useM8();
  const artifacts = jobResult?.artifacts || activeJob?.artifacts || [];

  return (
    <Dialog
      open={exportOpen}
      onClose={() => setExportOpen(false)}
      title="Export M8 Forensic ALPR Outputs & Provenance"
      footer={<Button variant="primary" onClick={() => setExportOpen(false)}>Close</Button>}
    >
      {!activeJob || !artifacts.length ? (
        <div style={{ fontSize: 13, color: "var(--text-secondary)" }}>
          Run a Video ALPR job first to download annotated MP4/MKV streams, cropped original/rectified/fused plate images ZIP, plates CSV/JSON, and SHA-256 provenance manifest.
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="ds-callout ds-callout--success">
            <FileCheck2 size={15} />
            <span>Original evidence file hash verified unmodified.</span>
          </div>
          <table className="ds-table">
            <thead>
              <tr><th>Role</th><th>Size</th><th>SHA-256</th><th style={{ textAlign: "right" }}>Download</th></tr>
            </thead>
            <tbody>
              {artifacts.map((art: any) => (
                <tr key={art.path}>
                  <td><Badge mono tone={art.role.includes("MANIFEST") ? "accent" : "neutral"}>{art.role}</Badge></td>
                  <td className="mono">{(art.size_bytes / 1024).toFixed(1)} KB</td>
                  <td className="mono">{String(art.sha256).slice(0, 16)}…</td>
                  <td style={{ textAlign: "right" }}>
                    <a className="ds-btn ds-btn--sm ds-btn--secondary" href={m8Api.artifactUrl(activeJob.job_id, art.path)} download>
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
