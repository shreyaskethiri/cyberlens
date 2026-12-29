import React from "react";
import { Badge } from "../../design-system";
import { useM5Workbench } from "../../state/M5WorkbenchContext";
import { HistogramChart } from "../HistogramChart";

export const QualityMetricsPanel: React.FC<{ compact?: boolean }> = ({ compact = false }) => {
  const { activeJob, preview, analysis } = useM5Workbench();

  const activeComp = activeJob?.metrics_comparison || preview?.comparison || null;
  const activeHistBefore = activeComp?.histograms?.before || analysis?.representative_histograms || null;
  const activeHistAfter = activeComp?.histograms?.after || null;

  return (
    <div
      style={{
        display: "grid",
        gridTemplateColumns: compact ? "1fr" : "repeat(auto-fit, minmax(340px, 1fr))",
        gap: 14,
        alignItems: "start",
      }}
    >
      <div
        style={{
          background: "var(--bg-sidebar)",
          border: "1px solid var(--border-subtle)",
          borderRadius: "var(--radius-md)",
          padding: 12,
        }}
      >
        <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 8 }}>
          Before / After Quantitative Comparison
        </div>

        {activeComp ? (
          <>
            <table className="ds-table mono">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Before</th>
                  <th>After</th>
                  <th>Delta</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ["Luminance Mean", "luminance_mean", "luminance_mean_delta"],
                  ["RMS Contrast", "rms_contrast", "rms_contrast_delta"],
                  ["Dynamic Range", "dynamic_range", "dynamic_range_delta"],
                  ["Sharpness", "sharpness_laplacian", "sharpness_delta"],
                  ["Noise Sigma", "noise_sigma", "noise_sigma_delta"],
                  ["Underexposed (%)", "underexposed_pct", null],
                  ["Overexposed (%)", "overexposed_pct", null],
                ].map(([label, key, dKey]) => (
                  <tr key={String(label)}>
                    <td style={{ fontFamily: "var(--font-sans)", color: "var(--text-secondary)" }}>
                      {label}
                    </td>
                    <td>{activeComp.before[String(key)]}</td>
                    <td>{activeComp.after[String(key)]}</td>
                    <td style={{ color: "var(--accent)" }}>
                      {dKey ? `${activeComp.deltas[dKey] >= 0 ? "+" : ""}${activeComp.deltas[dKey]}` : "—"}
                    </td>
                  </tr>
                ))}
                <tr>
                  <td style={{ fontFamily: "var(--font-sans)", color: "var(--text-secondary)" }}>
                    Overshoot / Clip Delta
                  </td>
                  <td colSpan={2}>{activeComp.deltas.edge_overshoot_ratio}x Gradient</td>
                  <td>
                    +{activeComp.deltas.newly_clipped_low_pct}% / +{activeComp.deltas.newly_clipped_high_pct}%
                  </td>
                </tr>
              </tbody>
            </table>

            <div style={{ marginTop: 10, fontSize: 11, color: "var(--text-secondary)" }}>
              {activeComp.reference_note}
            </div>

            {activeComp.reference_metrics && (
              <div style={{ marginTop: 6 }}>
                <Badge tone="success" mono>
                  PSNR: {activeComp.reference_metrics.psnr_db} dB · SSIM: {activeComp.reference_metrics.ssim}
                </Badge>
              </div>
            )}
          </>
        ) : (
          <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
            Run a frame preview or video processing job to measure luminance, contrast, noise sigma, and highlight clipping changes.
          </div>
        )}
      </div>

      <div>
        {activeHistBefore ? (
          <HistogramChart before={activeHistBefore} after={activeHistAfter} />
        ) : (
          <div
            style={{
              background: "var(--bg-sidebar)",
              border: "1px solid var(--border-subtle)",
              borderRadius: "var(--radius-md)",
              padding: 16,
              fontSize: 12,
              color: "var(--text-secondary)",
            }}
          >
            Load and analyze footage or render a preview to inspect the 256-bin luminance and RGB distributions.
          </div>
        )}
      </div>
    </div>
  );
};
