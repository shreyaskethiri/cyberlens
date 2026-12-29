import React, { useRef, useState } from "react";
import { Activity, CheckCircle2, Layers, ListOrdered, Settings2 } from "lucide-react";
import { Badge, Button, CollapsibleSection, SegmentedControl } from "../design-system";
import { ExecutionBar } from "../components/shared/ExecutionBar";
import { ImportFootageBar } from "../components/shared/ImportFootageBar";
import { OperationLibrary } from "../components/shared/OperationLibrary";
import { PipelineBuilder } from "../components/shared/PipelineBuilder";
import { QualityMetricsPanel } from "../components/shared/QualityMetricsPanel";
import { VideoComparisonViewer } from "../components/shared/VideoComparisonViewer";
import { useM5Workbench } from "../state/M5WorkbenchContext";

export const ProfessionalWorkspace: React.FC = () => {
  const {
    sidebarCollapsed,
    sidebarWidth,
    setSidebarWidth,
    video,
    analysis,
    allowAiRec,
    setAllowAiRec,
    runAnalyze,
    applyRecommendedFromAnalysis,
    recipe,
    setRecipe,
    ops,
    roi,
    setRoi,
    busyMsg,
  } = useM5Workbench();

  const [sideTab, setSideTab] = useState<"pipeline" | "catalog" | "settings">("pipeline");
  const [draggingResize, setDraggingResize] = useState(false);
  const startXRef = useRef<{ x: number; w: number } | null>(null);

  const onMouseDownResize = (e: React.MouseEvent) => {
    setDraggingResize(true);
    startXRef.current = { x: e.clientX, w: sidebarWidth };

    const onMove = (ev: MouseEvent) => {
      if (!startXRef.current) return;
      const nextW = Math.max(320, Math.min(540, startXRef.current.w + (ev.clientX - startXRef.current.x)));
      setSidebarWidth(nextW);
    };
    const onUp = () => {
      setDraggingResize(false);
      startXRef.current = null;
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  return (
    <div className="wb-body">
      {/* Resizable, Collapsible Professional Sidebar */}
      {!sidebarCollapsed && (
        <>
          <aside className="wb-sidebar" style={{ width: Math.max(sidebarWidth, 390), padding: 12, gap: 12 }}>
            <CollapsibleSection
              title="Source Footage & Advisor"
              meta={video ? video.display_name : "No clip"}
              defaultOpen={!video}
            >
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <ImportFootageBar compact />
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, paddingTop: 4, borderTop: "1px solid var(--border-subtle)" }}>
                  <label style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 12, cursor: "pointer" }}>
                    <input type="checkbox" checked={allowAiRec} onChange={(e) => setAllowAiRec(e.target.checked)} />
                    <span>Include AI Suggestions</span>
                  </label>
                  <Button size="sm" variant="secondary" disabled={!video || Boolean(busyMsg)} onClick={() => runAnalyze()}>
                    <Activity size={12} />
                    <span>Analyze Clip</span>
                  </Button>
                </div>
                {analysis && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                    <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                      <Badge mono>Y: {analysis.summary.luminance_mean}</Badge>
                      <Badge mono>σ: {analysis.summary.noise_sigma}</Badge>
                      <Badge mono>Contrast: {analysis.summary.rms_contrast}</Badge>
                      <Badge mono>Haze: {analysis.summary.haze_indicator}</Badge>
                    </div>
                    <Button size="sm" variant="success" onClick={applyRecommendedFromAnalysis}>
                      <CheckCircle2 size={12} />
                      <span>Apply Auto-Recommendation ({analysis.recommendations.recommended_steps.length} steps)</span>
                    </Button>
                  </div>
                )}
              </div>
            </CollapsibleSection>

            <SegmentedControl
              ariaLabel="Professional Sidebar Tab"
              value={sideTab}
              onChange={setSideTab}
              options={[
                { value: "pipeline", label: `Pipeline (${recipe.steps.length})`, icon: <ListOrdered size={12} /> },
                { value: "catalog", label: `Operations (${ops.length})`, icon: <Layers size={12} /> },
                { value: "settings", label: "Policy", icon: <Settings2 size={12} /> },
              ]}
            />

            {sideTab === "pipeline" && <PipelineBuilder />}

            {sideTab === "catalog" && <OperationLibrary />}

            {sideTab === "settings" && (
              <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <div
                  style={{
                    background: "var(--bg-panel)",
                    border: "1px solid var(--border-subtle)",
                    borderRadius: "var(--radius-md)",
                    padding: 12,
                    display: "flex",
                    flexDirection: "column",
                    gap: 10,
                  }}
                >
                  <div style={{ fontSize: 13, fontWeight: 600 }}>Execution & Forensic Guardrails</div>

                  <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 12, cursor: "pointer" }}>
                    <div>
                      <div style={{ fontWeight: 500 }}>Temporal Consistency Damping</div>
                      <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Suppress frame-to-frame strobe and cut artifacts</div>
                    </div>
                    <input
                      type="checkbox"
                      checked={recipe.temporal_consistency_enabled}
                      onChange={(e) => setRecipe((r) => ({ ...r, temporal_consistency_enabled: e.target.checked }))}
                    />
                  </label>

                  <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 12, cursor: "pointer" }}>
                    <div>
                      <div style={{ fontWeight: 500 }}>Preserve Native Bit Depth</div>
                      <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Keep 10/12/16-bit internal precision throughout pipeline</div>
                    </div>
                    <input
                      type="checkbox"
                      checked={recipe.preserve_bit_depth}
                      onChange={(e) => setRecipe((r) => ({ ...r, preserve_bit_depth: e.target.checked }))}
                    />
                  </label>

                  <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 12, cursor: "pointer" }}>
                    <div>
                      <div style={{ fontWeight: 500 }}>Allow LEAD Tier AI Operations</div>
                      <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Block neural inference when strictly Evidentiary only</div>
                    </div>
                    <input
                      type="checkbox"
                      checked={recipe.allow_lead_operations}
                      onChange={(e) => setRecipe((r) => ({ ...r, allow_lead_operations: e.target.checked }))}
                    />
                  </label>

                  <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 12, cursor: "pointer" }}>
                    <div>
                      <div style={{ fontWeight: 500 }}>Burn LEAD Watermark on Exports</div>
                      <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Overlays non-evidentiary label on LEAD-tier frames</div>
                    </div>
                    <input
                      type="checkbox"
                      checked={recipe.watermark_lead_outputs}
                      onChange={(e) => setRecipe((r) => ({ ...r, watermark_lead_outputs: e.target.checked }))}
                    />
                  </label>

                  <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                    <label style={{ fontSize: 12, fontWeight: 500 }}>IR Monochrome Color Guard Policy</label>
                    <select
                      className="ds-select ds-select--sm mono"
                      value={recipe.ir_policy}
                      onChange={(e) => setRecipe((r) => ({ ...r, ir_policy: e.target.value }))}
                    >
                      <option value="exclude_and_warn">exclude_and_warn (Default Safe)</option>
                      <option value="refuse">refuse (Strict Reject Color Ops)</option>
                      <option value="allow">allow (Operator Override)</option>
                    </select>
                  </div>
                </div>

                <div
                  style={{
                    background: "var(--bg-panel)",
                    border: "1px solid var(--border-subtle)",
                    borderRadius: "var(--radius-md)",
                    padding: 12,
                    display: "flex",
                    flexDirection: "column",
                    gap: 8,
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span style={{ fontSize: 13, fontWeight: 600 }}>Global Viewport ROI</span>
                    {roi && (
                      <Button size="sm" variant="ghost" onClick={() => setRoi(null)}>
                        Clear ROI
                      </Button>
                    )}
                  </div>
                  <div className="mono" style={{ fontSize: 11, color: "var(--text-secondary)" }}>
                    {roi ? `x=${roi[0]}, y=${roi[1]}, w=${roi[2]}, h=${roi[3]}` : "Use 'Select ROI' on the video canvas to bind region coordinates."}
                  </div>
                </div>
              </div>
            )}
          </aside>
          <div
            className={`wb-resize-handle ${draggingResize ? "is-dragging" : ""}`}
            onMouseDown={onMouseDownResize}
            title="Drag to resize inspector sidebar"
          />
        </>
      )}

      {/* Dominant Viewport & Compact Quality Drawer */}
      <main className="wb-main" style={{ padding: 12, gap: 10 }}>
        <VideoComparisonViewer />
        <ExecutionBar />
        <CollapsibleSection title="Before / After Quality Metrics & Histograms" defaultOpen={false}>
          <QualityMetricsPanel />
        </CollapsibleSection>
      </main>
    </div>
  );
};
