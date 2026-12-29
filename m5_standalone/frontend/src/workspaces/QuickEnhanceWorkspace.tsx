import React, { useState } from "react";
import {
  Activity,
  Check,
  ChevronRight,
  Download,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sliders,
} from "lucide-react";
import { Badge, Button, CollapsibleSection, SegmentedControl } from "../design-system";
import { useM5Workbench } from "../state/M5WorkbenchContext";
import {
  DEGRADATION_OPTIONS,
  type QuickStrengthPreset,
} from "../utils/recipeLogic";
import { ExecutionBar } from "../components/shared/ExecutionBar";
import { ImportFootageBar } from "../components/shared/ImportFootageBar";
import { VideoComparisonViewer } from "../components/shared/VideoComparisonViewer";

export const QuickEnhanceWorkspace: React.FC = () => {
  const {
    sidebarCollapsed,
    sidebarWidth,
    video,
    analysis,
    runAnalyze,
    selectedDegradations,
    toggleDegradationCategory,
    quickMode,
    setQuickMode,
    quickStrengthPreset,
    quickStrengthScale,
    setQuickStrengthPreset,
    setQuickStrengthScale,
    quickReasons,
    recipe,
    opsByName,
    preview,
    runFramePreview,
    currentFrame,
    setWorkspace,
    setExportDialogOpen,
    busyMsg,
  } = useM5Workbench();

  const [showMetricSummary, setShowMetricSummary] = useState(false);

  return (
    <div className="wb-body">
      {/* Guided Workflow Left Rail */}
      {!sidebarCollapsed && (
        <aside className="wb-sidebar" style={{ width: sidebarWidth, padding: 14, gap: 14 }}>
          {/* Step 1: Import Footage */}
          <div>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 8 }}>
              <span style={{ fontSize: 13, fontWeight: 600 }}>1. Import Footage</span>
              {video && <Badge tone="success">Ready</Badge>}
            </div>
            <ImportFootageBar compact />
          </div>

          {/* Step 2: Automatic Footage Diagnosis */}
          <div style={{ borderTop: "1px solid var(--border-subtle)", paddingTop: 12 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 8 }}>
              <span style={{ fontSize: 13, fontWeight: 600 }}>2. Footage Analysis</span>
              <Button
                size="sm"
                variant="secondary"
                disabled={!video || Boolean(busyMsg)}
                onClick={() => runAnalyze(quickMode === "ai_assisted")}
              >
                <Activity size={12} />
                <span>{analysis ? "Re-analyze" : "Analyze"}</span>
              </Button>
            </div>

            {!analysis ? (
              <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                {video
                  ? "Click Analyze to automatically measure brightness, noise, haze, IR status, and flicker."
                  : "Footage is automatically analyzed once loaded."}
              </div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  <Badge mono>Luma {analysis.summary.luminance_mean}</Badge>
                  <Badge mono>Noise σ {analysis.summary.noise_sigma}</Badge>
                  <Badge mono>Haze {analysis.summary.haze_indicator}</Badge>
                  {analysis.summary.is_ir_monochrome && (
                    <Badge tone="accent">IR Monochrome</Badge>
                  )}
                  {analysis.summary.flicker_score >= 0.03 && (
                    <Badge tone="warning">Flicker Detected</Badge>
                  )}
                </div>
                {analysis.recommendations.warnings.map((w, idx) => (
                  <div key={idx} className="ds-callout ds-callout--warning">
                    <span>{w}</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Step 3: Select Degradation Category (Single or Multi-Select) */}
          <div style={{ borderTop: "1px solid var(--border-subtle)", paddingTop: 12 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 6 }}>
              <span style={{ fontSize: 13, fontWeight: 600 }}>3. Degradation Focus</span>
              <span style={{ fontSize: 11, color: "var(--text-muted)" }}>Multi-select</span>
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
              {DEGRADATION_OPTIONS.map((opt) => {
                const active = selectedDegradations.includes(opt.id);
                return (
                  <button
                    key={opt.id}
                    type="button"
                    title={opt.description}
                    onClick={() => toggleDegradationCategory(opt.id)}
                    style={{
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 5,
                      padding: "5px 9px",
                      borderRadius: "var(--radius-md)",
                      border: `1px solid ${active ? "var(--accent)" : "var(--border-subtle)"}`,
                      background: active ? "var(--accent-dim)" : "var(--bg-app)",
                      color: active ? "var(--text-primary)" : "var(--text-secondary)",
                      fontSize: 12,
                      fontWeight: active ? 600 : 400,
                      cursor: "pointer",
                      fontFamily: "var(--font-sans)",
                    }}
                  >
                    {active && <Check size={11} color="var(--accent)" />}
                    <span>{opt.label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Step 4: Restoration Mode (Conservative Evidentiary vs AI-Assisted LEAD) */}
          <div style={{ borderTop: "1px solid var(--border-subtle)", paddingTop: 12 }}>
            <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 8 }}>4. Restoration Tier</div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
              <button
                type="button"
                onClick={() => setQuickMode("conservative")}
                style={{
                  textAlign: "left",
                  padding: "9px 10px",
                  borderRadius: "var(--radius-md)",
                  border: `1px solid ${quickMode === "conservative" ? "var(--status-success)" : "var(--border-subtle)"}`,
                  background: quickMode === "conservative" ? "var(--status-success-dim)" : "var(--bg-app)",
                  color: "var(--text-primary)",
                  cursor: "pointer",
                  fontFamily: "var(--font-sans)",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 12, fontWeight: 600 }}>
                  <ShieldCheck size={13} color="var(--status-success)" />
                  <span>Conservative</span>
                </div>
                <div style={{ fontSize: 11, color: "var(--text-secondary)", marginTop: 3 }}>
                  Evidentiary safe · deterministic math only
                </div>
              </button>

              <button
                type="button"
                onClick={() => setQuickMode("ai_assisted")}
                style={{
                  textAlign: "left",
                  padding: "9px 10px",
                  borderRadius: "var(--radius-md)",
                  border: `1px solid ${quickMode === "ai_assisted" ? "var(--status-warning)" : "var(--border-subtle)"}`,
                  background: quickMode === "ai_assisted" ? "var(--status-warning-dim)" : "var(--bg-app)",
                  color: "var(--text-primary)",
                  cursor: "pointer",
                  fontFamily: "var(--font-sans)",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 12, fontWeight: 600 }}>
                  <ShieldAlert size={13} color="var(--status-warning)" />
                  <span>AI-Assisted</span>
                </div>
                <div style={{ fontSize: 11, color: "var(--text-secondary)", marginTop: 3 }}>
                  LEAD tier · auto-loads neural models
                </div>
              </button>
            </div>
          </div>

          {/* Step 5: Validated Enhancement Strength Control */}
          <div style={{ borderTop: "1px solid var(--border-subtle)", paddingTop: 12 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 8 }}>
              <span style={{ fontSize: 13, fontWeight: 600 }}>5. Enhancement Strength</span>
              <span className="mono" style={{ fontSize: 11, color: "var(--accent)" }}>
                {Math.round(quickStrengthScale * 100)}%
              </span>
            </div>

            <SegmentedControl<QuickStrengthPreset>
              ariaLabel="Strength Preset"
              value={quickStrengthPreset}
              onChange={setQuickStrengthPreset}
              options={[
                { value: "conservative", label: "Conservative" },
                { value: "balanced", label: "Balanced" },
                { value: "strong", label: "Strong" },
              ]}
            />

            <div style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 8 }}>
              <span style={{ fontSize: 11, color: "var(--text-muted)" }}>Gentle</span>
              <input
                type="range"
                aria-label="Fine enhancement strength factor"
                min={0.6}
                max={1.4}
                step={0.05}
                value={quickStrengthScale}
                onChange={(e) => setQuickStrengthScale(parseFloat(e.target.value))}
                style={{ flex: 1 }}
              />
              <span style={{ fontSize: 11, color: "var(--text-muted)" }}>Intense</span>
            </div>
          </div>

          {/* Step 6: Transparent Reasoning + Inspect Underlying Recipe */}
          <div style={{ borderTop: "1px solid var(--border-subtle)", paddingTop: 12, display: "flex", flexDirection: "column", gap: 8 }}>
            <CollapsibleSection
              title="Why this recommendation"
              meta={`${recipe.steps.length} steps`}
              defaultOpen={true}
            >
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {quickReasons.slice(0, 4).map((reason, idx) => (
                  <div key={idx} style={{ fontSize: 11, color: "var(--text-secondary)", lineHeight: 1.4 }}>
                    • {reason}
                  </div>
                ))}

                <div style={{ borderTop: "1px solid var(--border-subtle)", paddingTop: 6, marginTop: 2 }}>
                  <div style={{ fontSize: 11, fontWeight: 600, color: "var(--text-primary)", marginBottom: 4 }}>
                    Active Recipe Steps (Validated Parameters)
                  </div>
                  {recipe.steps.map((s, idx) => {
                    const meta = opsByName[s.operation];
                    const paramSummary = Object.entries(s.params)
                      .filter(([k]) => k !== "runtime" && k !== "device" && k !== "tile_overlap")
                      .map(([k, v]) => `${k}=${String(v)}`)
                      .join(", ");
                    return (
                      <div key={s.step_id} style={{ fontSize: 11, marginBottom: 4 }}>
                        <span style={{ fontWeight: 500, color: "var(--text-primary)" }}>
                          {idx + 1}. {meta?.display_name || s.operation}
                        </span>
                        <span className="mono" style={{ display: "block", fontSize: 10, color: "var(--text-muted)" }}>
                          {paramSummary}
                        </span>
                      </div>
                    );
                  })}
                </div>

                <Button size="sm" variant="ghost" onClick={() => setWorkspace("professional")}>
                  <Sliders size={12} />
                  <span>Fine-Tune in Professional Mode</span>
                  <ChevronRight size={12} />
                </Button>
              </div>
            </CollapsibleSection>
          </div>
        </aside>
      )}

      {/* Right Dominant Comparison Stage */}
      <main className="wb-main" style={{ padding: 12, gap: 10 }}>
        <VideoComparisonViewer />

        <ExecutionBar />

        {/* Subtle Quick Action Footer: Re-preview / Quick Delta Summary / Open Export */}
        {preview && (
          <div
            className="ds-panel"
            style={{
              padding: "9px 14px",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
              flexWrap: "wrap",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <span style={{ fontSize: 12, fontWeight: 600 }}>Frame #{preview.frame_index} Deltas:</span>
              <Badge mono>Luma {preview.comparison.deltas.luminance_mean_delta >= 0 ? "+" : ""}{preview.comparison.deltas.luminance_mean_delta}</Badge>
              <Badge mono>Contrast {preview.comparison.deltas.rms_contrast_delta >= 0 ? "+" : ""}{preview.comparison.deltas.rms_contrast_delta}</Badge>
              <Badge mono>Noise {preview.comparison.deltas.noise_sigma_delta >= 0 ? "+" : ""}{preview.comparison.deltas.noise_sigma_delta}</Badge>
              {preview.warnings.length > 0 && (
                <Badge tone="warning">{preview.warnings.length} Notice(s)</Badge>
              )}
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <Button size="sm" onClick={() => setShowMetricSummary((s) => !s)}>
                {showMetricSummary ? "Hide Notes" : "View Forensic Notes"}
              </Button>
              <Button size="sm" variant="secondary" disabled={Boolean(busyMsg)} onClick={() => runFramePreview(currentFrame, false)}>
                <RefreshCw size={12} />
                <span>Refresh Preview</span>
              </Button>
              <Button size="sm" variant="primary" onClick={() => setExportDialogOpen(true)}>
                <Download size={12} />
                <span>Export Result</span>
              </Button>
            </div>

            {showMetricSummary && (
              <div style={{ width: "100%", borderTop: "1px solid var(--border-subtle)", paddingTop: 8, fontSize: 12, color: "var(--text-secondary)" }}>
                <div>{preview.comparison.reference_note}</div>
                {preview.warnings.map((w, i) => (
                  <div key={i} style={{ color: "var(--status-warning)", marginTop: 3 }}>
                    • {w}
                  </div>
                ))}
                <div style={{ marginTop: 6 }}>
                  <Button size="sm" variant="ghost" onClick={() => setWorkspace("forensic")}>
                    Open Full Metrics, Histograms & Manifests in Forensic Lab
                  </Button>
                </div>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
};
