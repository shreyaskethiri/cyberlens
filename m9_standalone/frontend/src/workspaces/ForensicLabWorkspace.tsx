import React from "react";
import { RefreshCw, ShieldAlert, Trash2 } from "lucide-react";
import { Badge, Button, Panel } from "../design-system/primitives";
import { useM9Workbench } from "../state/M9WorkbenchContext";
import { FaceComparisonViewer } from "../components/FaceComparisonViewer";
import { VideoFaceViewer } from "../components/VideoFaceViewer";

export const ForensicLabWorkspace: React.FC = () => {
  const { selectedObservation, modelsReport, refreshModels, unloadModels } = useM9Workbench();

  const models = (modelsReport?.models || {}) as Record<string, Record<string, unknown>>;
  const alts = Object.values(selectedObservation?.alternatives || {});
  const geom = selectedObservation?.geometry;
  const lm = selectedObservation?.detection.landmarks;
  const mfContributors = selectedObservation?.multiframe_provenance?.contributors || [];
  const temp = selectedObservation?.temporal_consistency || {};

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
        <VideoFaceViewer />
        <FaceComparisonViewer />
      </div>

      {selectedObservation && (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
          <Panel
            title="Landmark Plausibility & Similarity Matrix Diagnostics"
            actions={
              <Badge tone={geom?.applied_alignment ? "success" : "warning"} mono>
                {geom?.alignment_method}
              </Badge>
            }
          >
            <div className="ds-metric-grid" style={{ gridTemplateColumns: "repeat(4, minmax(0, 1fr))", marginBottom: 10 }}>
              <div className="ds-metric-tile">
                <div className="ds-metric-label">Landmarks OK</div>
                <div className="ds-metric-val">{lm ? (lm.accepted ? "YES" : "NO") : "NONE"}</div>
              </div>
              <div className="ds-metric-tile">
                <div className="ds-metric-label">Roll (deg)</div>
                <div className="ds-metric-val">{lm ? lm.roll_deg.toFixed(1) : "-"}</div>
              </div>
              <div className="ds-metric-tile">
                <div className="ds-metric-label">Yaw Sym</div>
                <div className="ds-metric-val">{lm ? lm.yaw_symmetry_ratio.toFixed(2) : "-"}</div>
              </div>
              <div className="ds-metric-tile">
                <div className="ds-metric-label">Valid Mask</div>
                <div className="ds-metric-val">{geom ? `${(geom.validity_coverage * 100).toFixed(0)}%` : "-"}</div>
              </div>
            </div>
            {lm?.rejection_reason && (
              <div style={{ color: "var(--status-error)", fontSize: 11, marginBottom: 6 }}>
                Landmark Rejection: <span className="mono">{lm.rejection_reason}</span>
              </div>
            )}
            <div className="mono" style={{ fontSize: 10, color: "var(--text-secondary)", lineHeight: 1.5 }}>
              <div>Forward Matrix 2x3: {JSON.stringify(geom?.transform_matrix_2x3 || [])}</div>
              <div>Inverse Matrix 2x3: {JSON.stringify(geom?.inverse_matrix_2x3 || [])}</div>
            </div>
          </Panel>

          <Panel
            title="Uncertainty, Forward Residual & Temporal Consistency"
            actions={
              <Badge tone="warning" mono>
                NON-IDENTIFICATION AUDIT
              </Badge>
            }
          >
            <div style={{ fontSize: 11, color: "var(--text-secondary)", display: "flex", flexDirection: "column", gap: 6 }}>
              <div>
                <strong>Temporal Consistency:</strong> Flicker{" "}
                <span className="mono">{String(temp.flicker_index ?? "0.0")}</span> · Adjacent SSIM{" "}
                <span className="mono">{String(temp.mean_adjacent_ssim ?? "1.0")}</span> · Luma Jump{" "}
                <span className="mono">{String(temp.mean_luma_jump ?? "0.0")}</span>
              </div>
              <div style={{ color: "var(--status-warning)", display: "flex", gap: 6, alignItems: "flex-start" }}>
                <ShieldAlert size={14} style={{ flexShrink: 0, marginTop: 1 }} />
                <span>{selectedObservation.uncertainty_analysis?.forensic_disclosure}</span>
              </div>
              {selectedObservation.uncertainty_analysis?.statements?.map((st, idx) => (
                <div key={idx} className="mono" style={{ fontSize: 10 }}>
                  - {st}
                </div>
              ))}
            </div>
          </Panel>
        </div>
      )}

      {selectedObservation && (
        <Panel title="Restoration Alternatives Audit Matrix (Forward-Degradation & Artifact Metrics)">
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
              <thead>
                <tr style={{ textAlign: "left", borderBottom: "1px solid var(--border-strong)", color: "var(--text-secondary)" }}>
                  <th style={{ padding: "6px 8px" }}>Variant</th>
                  <th style={{ padding: "6px 8px" }}>Class / Tier</th>
                  <th style={{ padding: "6px 8px" }}>Output Size</th>
                  <th style={{ padding: "6px 8px" }}>MAD vs Src</th>
                  <th style={{ padding: "6px 8px" }}>SSIM vs Src</th>
                  <th style={{ padding: "6px 8px" }}>Unsp. Edge</th>
                  <th style={{ padding: "6px 8px" }}>Fwd Residual RMS</th>
                  <th style={{ padding: "6px 8px" }}>Time (ms)</th>
                  <th style={{ padding: "6px 8px" }}>Warnings / Flags</th>
                </tr>
              </thead>
              <tbody>
                {alts.map((a) => (
                  <tr key={a.variant_id} style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                    <td style={{ padding: "6px 8px", fontWeight: 500 }}>{a.display_name}</td>
                    <td style={{ padding: "6px 8px" }}>
                      <Badge tone={a.effective_tier === "lead" ? "warning" : "success"} mono>
                        {a.output_class}
                      </Badge>
                    </td>
                    <td className="mono" style={{ padding: "6px 8px" }}>
                      {a.output_wh[0]}x{a.output_wh[1]}
                    </td>
                    <td className="mono" style={{ padding: "6px 8px" }}>
                      {String(a.comparison_vs_original?.pixel_mad_vs_orig ?? "-")}
                    </td>
                    <td className="mono" style={{ padding: "6px 8px" }}>
                      {String(a.comparison_vs_original?.ssim_vs_orig ?? "-")}
                    </td>
                    <td className="mono" style={{ padding: "6px 8px" }}>
                      {String(a.comparison_vs_original?.unsupported_detail_addition_fraction ?? "-")}
                    </td>
                    <td className="mono" style={{ padding: "6px 8px" }}>
                      {a.forward_degradation_residual?.residual_rms !== undefined
                        ? `${a.forward_degradation_residual.residual_rms} (${a.forward_degradation_residual.consistent_within_bound ? "OK" : "HIGH"})`
                        : "-"}
                    </td>
                    <td className="mono" style={{ padding: "6px 8px" }}>
                      {a.elapsed_ms.toFixed(1)}
                    </td>
                    <td style={{ padding: "6px 8px", color: "var(--status-warning)", maxWidth: 260 }}>
                      {a.error || (a.artifact_metrics?.artifact_flags as string[] | undefined)?.join(", ") || a.warnings[0] || "Clean"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}

      {mfContributors.length > 0 && (
        <Panel title="Multi-Frame Fusion Contributors & Outlier Rejection Provenance">
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
              <thead>
                <tr style={{ textAlign: "left", borderBottom: "1px solid var(--border-strong)", color: "var(--text-secondary)" }}>
                  <th style={{ padding: "5px 8px" }}>Frame</th>
                  <th style={{ padding: "5px 8px" }}>Accepted</th>
                  <th style={{ padding: "5px 8px" }}>Weight</th>
                  <th style={{ padding: "5px 8px" }}>Alignment MAD</th>
                  <th style={{ padding: "5px 8px" }}>Struct Corr</th>
                  <th style={{ padding: "5px 8px" }}>Yaw Diff</th>
                  <th style={{ padding: "5px 8px" }}>Reason</th>
                </tr>
              </thead>
              <tbody>
                {mfContributors.map((c, idx) => (
                  <tr key={idx} style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                    <td className="mono" style={{ padding: "5px 8px" }}>f{String(c.frame_index)}</td>
                    <td style={{ padding: "5px 8px" }}>
                      <Badge tone={c.accepted ? "success" : "error"} mono>
                        {c.accepted ? "ACCEPTED" : "REJECTED"}
                      </Badge>
                    </td>
                    <td className="mono" style={{ padding: "5px 8px" }}>{String(c.weight ?? 0)}</td>
                    <td className="mono" style={{ padding: "5px 8px" }}>{String(c.alignment_mad ?? "-")}</td>
                    <td className="mono" style={{ padding: "5px 8px" }}>{String(c.structural_corr ?? "-")}</td>
                    <td className="mono" style={{ padding: "5px 8px" }}>{String(c.yaw_diff ?? "-")}</td>
                    <td style={{ padding: "5px 8px", color: "var(--text-secondary)" }}>{String(c.rejection_reason ?? "Compatible")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}

      <Panel
        title="Verified Model Inventory & Biometric Policy Lock (Zero Identity Recognition)"
        actions={
          <div style={{ display: "flex", gap: 6 }}>
            <Button size="sm" onClick={() => void refreshModels(true)}>
              <RefreshCw size={12} /> Verify SHA-256
            </Button>
            <Button size="sm" onClick={() => void unloadModels()}>
              <Trash2 size={12} /> Unload Cached Models
            </Button>
          </div>
        }
      >
        <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 8 }}>
          {Object.values(models).map((m) => (
            <div
              key={String(m.model_id)}
              style={{
                padding: "8px 10px",
                background: "var(--bg-sidebar)",
                border: "1px solid var(--border-subtle)",
                borderRadius: "var(--radius-sm)",
                fontSize: 11,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                <strong>{String(m.display_name)}</strong>
                <Badge tone={m.verified ? "success" : "error"} mono>
                  {m.verified ? "VERIFIED" : "UNVERIFIED"}
                </Badge>
              </div>
              <div className="mono" style={{ fontSize: 10, color: "var(--text-secondary)" }}>
                License: {String(m.license_name)} · Tier: {String(m.tier)} · Biometric: FALSE
              </div>
              <div className="mono" style={{ fontSize: 10, color: "var(--text-muted)" }}>
                sha256: {String(m.sha256 || "").slice(0, 32)}...
              </div>
            </div>
          ))}
        </div>
      </Panel>
    </div>
  );
};
