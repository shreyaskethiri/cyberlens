import React, { useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import { Badge, Button, Panel } from "../design-system/primitives";
import { useM8 } from "../state/M8WorkbenchContext";

export const PlateComparisonStrip: React.FC = () => {
  const { activeObservation, recomputeWithFrames, busy, setCurrentFrame } = useM8();
  const [checkedFrames, setCheckedFrames] = useState<number[]>([]);

  useEffect(() => {
    if (activeObservation?.candidate_frames) {
      setCheckedFrames(activeObservation.candidate_frames.map((f) => f.frame_index));
    }
  }, [activeObservation?.plate_observation_id]);

  if (!activeObservation) {
    return (
      <Panel title="5-Way Plate Processing & Multi-Frame Comparison">
        <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
          Run Frame ALPR or Process Video Burst to compare original, rectified, conventional enhanced, LEAD AI-assisted, and multi-frame fused crops side-by-side.
        </div>
      </Panel>
    );
  }

  const routes: Array<{ key: string; title: string; routeKey: string; tierTone: "neutral" | "success" | "warning" }> = [
    { key: "original_crop", title: "Original Crop", routeKey: "original_crop", tierTone: "neutral" },
    { key: "rectified_crop", title: `Rectified (${activeObservation.rectification.layout_type})`, routeKey: "rectified_crop", tierTone: "neutral" },
    { key: "conventional_crop", title: "Conventional", routeKey: "conventional_crop", tierTone: "success" },
    { key: "ai_lead_crop", title: "AI Assisted (LEAD)", routeKey: "ai_lead_crop", tierTone: "warning" },
    { key: "multiframe_fused_crop", title: "Multi-Frame Fused", routeKey: "multiframe_fused_crop", tierTone: "success" },
  ];

  const toggleFrame = (fi: number) => {
    setCheckedFrames((prev) => (prev.includes(fi) ? prev.filter((x) => x !== fi) : [...prev, fi]));
  };

  return (
    <Panel
      title="5-Way Plate Restoration & Frame Selection"
      actions={
        <div style={{ display: "flex", gap: 6 }}>
          <Badge mono>{activeObservation.rectification.layout_type}</Badge>
          <Badge mono>Skew {activeObservation.rectification.perspective_skew_deg}°</Badge>
        </div>
      }
    >
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: 8, marginBottom: 12 }}>
        {routes.map((rt) => {
          const img = activeObservation.crops_b64?.[rt.key];
          const rc = activeObservation.route_comparison?.[rt.routeKey];
          if (!img && !rc) return null;
          return (
            <div
              key={rt.key}
              style={{
                background: "var(--bg-app)",
                border: "1px solid var(--border-subtle)",
                borderRadius: "var(--radius-md)",
                padding: 8,
                display: "flex",
                flexDirection: "column",
                gap: 6,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4 }}>
                <span style={{ fontSize: 11, fontWeight: 600 }}>{rt.title}</span>
                {rt.key === "ai_lead_crop" && <Badge tone="warning" mono>LEAD</Badge>}
              </div>
              {img ? (
                <img src={img} alt={rt.title} style={{ width: "100%", height: 52, objectFit: "contain", background: "#08090A", borderRadius: 4 }} />
              ) : (
                <div style={{ height: 52, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 11, color: "var(--text-muted)" }}>—</div>
              )}
              {rc && (
                <div style={{ fontSize: 11 }} className="mono">
                  <div style={{ color: "var(--text-primary)", fontWeight: 600 }}>{rc.pattern_text || rc.unconstrained_text || "—"}</div>
                  <div style={{ color: "var(--text-secondary)" }}>conf {(rc.calibrated_confidence ?? 0).toFixed(2)}</div>
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Multi-frame Candidate Selection Strip */}
      {activeObservation.candidate_frames?.length > 0 && (
        <div style={{ borderTop: "1px solid var(--border-subtle)", paddingTop: 10 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <span style={{ fontSize: 12, fontWeight: 600 }}>
              Selected Candidate Frames ({checkedFrames.length}/{activeObservation.candidate_frames.length})
            </span>
            {activeObservation.candidate_frames.length > 1 && (
              <Button size="sm" variant="secondary" disabled={busy || checkedFrames.length === 0} onClick={() => recomputeWithFrames(checkedFrames)}>
                <RefreshCw size={12} /> Recompute Selected
              </Button>
            )}
          </div>
          <div style={{ display: "flex", gap: 8, overflowX: "auto", paddingBottom: 4 }}>
            {activeObservation.candidate_frames.map((cf) => {
              const checked = checkedFrames.includes(cf.frame_index);
              return (
                <div
                  key={cf.frame_index}
                  style={{
                    minWidth: 120,
                    background: "var(--bg-app)",
                    border: `1px solid ${checked ? "var(--accent-border)" : "var(--border-subtle)"}`,
                    borderRadius: 5,
                    padding: 6,
                    fontSize: 11,
                  }}
                >
                  <label style={{ display: "flex", alignItems: "center", gap: 5, marginBottom: 4, cursor: "pointer" }} className="mono">
                    <input type="checkbox" checked={checked} onChange={() => toggleFrame(cf.frame_index)} />
                    <span onClick={() => setCurrentFrame(cf.frame_index)}>f{cf.frame_index}</span>
                    <span style={{ marginLeft: "auto", color: "var(--status-success)" }}>Q {cf.quality.composite_rank_score.toFixed(2)}</span>
                  </label>
                  {cf.crop_b64 && (
                    <img src={cf.crop_b64} alt={`f${cf.frame_index}`} style={{ width: "100%", height: 34, objectFit: "contain", background: "#08090A", borderRadius: 3 }} />
                  )}
                </div>
              );
            })}
          </div>
          {activeObservation.rejected_frames?.length > 0 && (
            <div style={{ fontSize: 11, color: "var(--text-secondary)", marginTop: 6 }}>
              <strong>Rejected Frames ({activeObservation.rejected_frames.length}):</strong>{" "}
              {activeObservation.rejected_frames.map((rf) => (
                <span key={rf.frame_index} className="mono" style={{ marginRight: 8 }}>
                  f{rf.frame_index} [{rf.reasons.join(", ")}]
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </Panel>
  );
};
