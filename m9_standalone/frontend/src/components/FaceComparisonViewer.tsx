import React, { useState } from "react";
import { AlertTriangle, Columns, Eye, SlidersHorizontal, ZoomIn } from "lucide-react";
import { Badge, Button, Panel, SegmentedControl } from "../design-system/primitives";
import { RestorationAlternativeRecord } from "../types/m9";
import { useM9Workbench } from "../state/M9WorkbenchContext";

function badgeForClass(alt?: RestorationAlternativeRecord): { tone: "neutral" | "accent" | "success" | "warning"; text: string } {
  if (!alt) return { tone: "neutral", text: "NO OUTPUT" };
  switch (alt.output_class) {
    case "ORIGINAL_OBSERVATION":
      return { tone: "accent", text: "ORIGINAL OBSERVATION" };
    case "CONVENTIONAL_DERIVATIVE":
      return { tone: "success", text: "CONVENTIONAL DERIVATIVE" };
    case "MULTIFRAME_RECONSTRUCTION":
      return { tone: "accent", text: "MULTIFRAME RECONSTRUCTION" };
    case "AI_ASSISTED_LEAD_DERIVATIVE":
      return { tone: "warning", text: "AI-ASSISTED / LEAD ONLY" };
    default:
      return { tone: "neutral", text: String(alt.output_class) };
  }
}

export const FaceComparisonViewer: React.FC = () => {
  const {
    selectedObservation,
    compareMode,
    setCompareMode,
    leftVariantKey,
    setLeftVariantKey,
    rightVariantKey,
    setRightVariantKey,
    cropZoom,
    setCropZoom,
    displayInterpNearest,
    setDisplayInterpNearest,
  } = useM9Workbench();

  const [wipePct, setWipePct] = useState(50);
  const [toggleShowRight, setToggleShowRight] = useState(true);

  const alts = selectedObservation?.alternatives || {};
  const keys = Object.keys(alts).filter((k) => alts[k]?.image_b64);

  const leftAlt = alts[leftVariantKey] || alts[keys[0]] || undefined;
  const rightAlt = alts[rightVariantKey] || alts[keys[keys.length - 1]] || leftAlt;

  const isLeadInView =
    leftAlt?.effective_tier === "lead" ||
    rightAlt?.effective_tier === "lead" ||
    leftAlt?.output_class === "AI_ASSISTED_LEAD_DERIVATIVE" ||
    rightAlt?.output_class === "AI_ASSISTED_LEAD_DERIVATIVE";

  const imgStyle: React.CSSProperties = {
    width: `${cropZoom * 100}%`,
    height: `${cropZoom * 100}%`,
    maxWidth: "none",
    objectFit: "contain",
    imageRendering: displayInterpNearest ? "pixelated" : "auto",
    display: "block",
  };

  return (
    <Panel
      title={
        <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <Columns size={15} color="var(--accent)" />
          <span>Facial Region Comparison Stage</span>
          {selectedObservation && (
            <Badge mono tone={selectedObservation.geometry.applied_alignment ? "success" : "warning"}>
              {selectedObservation.geometry.applied_alignment ? "5-PT ALIGNED" : "RAW ASPECT PAD"}
            </Badge>
          )}
        </span>
      }
      actions={
        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <SegmentedControl
            value={compareMode}
            onChange={setCompareMode}
            options={[
              { value: "side_by_side", label: "Split View" },
              { value: "slider", label: "Wipe" },
              { value: "toggle", label: "Toggle A/B" },
            ]}
          />
          <Button
            size="sm"
            variant={displayInterpNearest ? "primary" : "default"}
            onClick={() => setDisplayInterpNearest(!displayInterpNearest)}
            title="Switch browser viewport scaling between smooth bicubic display and raw pixel nearest-neighbor"
          >
            {displayInterpNearest ? "Nearest Pixels" : "Smooth Display"}
          </Button>
          <span style={{ display: "flex", alignItems: "center", gap: 4 }}>
            <ZoomIn size={13} color="var(--text-secondary)" />
            <select
              className="ds-select mono"
              style={{ width: 66, padding: "3px 6px", fontSize: 11 }}
              value={cropZoom}
              onChange={(e) => setCropZoom(Number(e.target.value))}
            >
              {[1, 2, 3, 4, 6, 8].map((z) => (
                <option key={z} value={z}>
                  {z}x
                </option>
              ))}
            </select>
          </span>
        </div>
      }
      bodyStyle={{ padding: 10 }}
    >
      {!selectedObservation || keys.length === 0 ? (
        <div
          style={{
            minHeight: 260,
            background: "var(--bg-canvas)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-md)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            color: "var(--text-secondary)",
          }}
        >
          Load a video and run enhancement to inspect side-by-side facial variants.
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          {isLeadInView && (
            <div
              style={{
                background: "var(--status-warning-dim)",
                border: "1px solid var(--status-warning-border)",
                borderRadius: "var(--radius-md)",
                padding: "7px 10px",
                display: "flex",
                alignItems: "center",
                gap: 8,
                color: "var(--status-warning)",
                fontSize: 12,
                fontWeight: 600,
              }}
            >
              <AlertTriangle size={15} />
              <span>AI-ASSISTED / LEAD — FACIAL DETAILS MAY BE INFERRED (NOT FOR IDENTIFICATION)</span>
            </div>
          )}

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span className="ds-label" style={{ minWidth: 16 }}>A:</span>
              <select className="ds-select" value={leftAlt?.variant_id || ""} onChange={(e) => setLeftVariantKey(e.target.value)}>
                {keys.map((k) => (
                  <option key={k} value={k}>
                    {alts[k].display_name}
                  </option>
                ))}
              </select>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span className="ds-label" style={{ minWidth: 16 }}>B:</span>
              <select className="ds-select" value={rightAlt?.variant_id || ""} onChange={(e) => setRightVariantKey(e.target.value)}>
                {keys.map((k) => (
                  <option key={k} value={k}>
                    {alts[k].display_name}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {compareMode === "side_by_side" && (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
              {[
                { label: "Baseline A", alt: leftAlt },
                { label: "Result B", alt: rightAlt },
              ].map(({ label, alt }) => {
                const badge = badgeForClass(alt);
                return (
                  <div
                    key={label}
                    style={{
                      background: "var(--bg-canvas)",
                      border: "1px solid var(--border-subtle)",
                      borderRadius: "var(--radius-md)",
                      overflow: "hidden",
                      display: "flex",
                      flexDirection: "column",
                    }}
                  >
                    <div
                      style={{
                        padding: "6px 8px",
                        background: "var(--bg-sidebar)",
                        borderBottom: "1px solid var(--border-subtle)",
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: 6,
                      }}
                    >
                      <span style={{ fontSize: 11, fontWeight: 500, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                        {alt?.display_name}
                      </span>
                      <Badge tone={badge.tone} mono>
                        {badge.text}
                      </Badge>
                    </div>
                    <div
                      style={{
                        height: 255,
                        overflow: "auto",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "center",
                        padding: 4,
                      }}
                    >
                      {alt?.image_b64 && <img src={alt.image_b64} alt={alt.display_name} style={imgStyle} />}
                    </div>
                    <div
                      className="mono"
                      style={{
                        padding: "4px 8px",
                        fontSize: 10,
                        color: "var(--text-secondary)",
                        borderTop: "1px solid var(--border-subtle)",
                        display: "flex",
                        justifyContent: "space-between",
                      }}
                    >
                      <span>{alt ? `${alt.output_wh[0]}x${alt.output_wh[1]}px` : "-"}</span>
                      <span>
                        {alt?.forward_degradation_residual?.residual_rms !== undefined
                          ? `Fwd RMS: ${alt.forward_degradation_residual.residual_rms}`
                          : "Direct crop"}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {compareMode === "slider" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <div
                style={{
                  position: "relative",
                  height: 280,
                  background: "var(--bg-canvas)",
                  border: "1px solid var(--border-subtle)",
                  borderRadius: "var(--radius-md)",
                  overflow: "hidden",
                }}
              >
                {rightAlt?.image_b64 && (
                  <img
                    src={rightAlt.image_b64}
                    alt={rightAlt.display_name}
                    style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain", imageRendering: displayInterpNearest ? "pixelated" : "auto" }}
                  />
                )}
                {leftAlt?.image_b64 && (
                  <div
                    style={{
                      position: "absolute",
                      inset: 0,
                      clipPath: `inset(0 ${100 - wipePct}% 0 0)`,
                    }}
                  >
                    <img
                      src={leftAlt.image_b64}
                      alt={leftAlt.display_name}
                      style={{ width: "100%", height: "100%", objectFit: "contain", imageRendering: displayInterpNearest ? "pixelated" : "auto" }}
                    />
                  </div>
                )}
                <div
                  style={{
                    position: "absolute",
                    top: 0,
                    bottom: 0,
                    left: `${wipePct}%`,
                    width: 2,
                    background: "var(--accent)",
                  }}
                />
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <SlidersHorizontal size={13} color="var(--text-secondary)" />
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={wipePct}
                  onChange={(e) => setWipePct(Number(e.target.value))}
                  style={{ flex: 1, accentColor: "var(--accent)" }}
                />
                <span className="mono" style={{ fontSize: 11, color: "var(--text-secondary)" }}>
                  {wipePct}% A / {100 - wipePct}% B
                </span>
              </div>
            </div>
          )}

          {compareMode === "toggle" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <div
                onMouseDown={() => setToggleShowRight(false)}
                onMouseUp={() => setToggleShowRight(true)}
                onClick={() => setToggleShowRight((v) => !v)}
                style={{
                  position: "relative",
                  height: 280,
                  background: "var(--bg-canvas)",
                  border: "1px solid var(--border-subtle)",
                  borderRadius: "var(--radius-md)",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  cursor: "pointer",
                }}
              >
                <img
                  src={(toggleShowRight ? rightAlt : leftAlt)?.image_b64 || ""}
                  alt="Comparison view"
                  style={{ maxWidth: "100%", maxHeight: "100%", objectFit: "contain", imageRendering: displayInterpNearest ? "pixelated" : "auto" }}
                />
                <div style={{ position: "absolute", top: 8, left: 8 }}>
                  <Badge tone={badgeForClass(toggleShowRight ? rightAlt : leftAlt).tone}>
                    <Eye size={11} style={{ marginRight: 4 }} />
                    {toggleShowRight ? `B: ${rightAlt?.display_name}` : `A: ${leftAlt?.display_name}`} (Click to flip)
                  </Badge>
                </div>
              </div>
            </div>
          )}

          <div style={{ fontSize: 11, color: "var(--text-muted)", display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 6 }}>
            <span>
              Viewport scaling ({displayInterpNearest ? "Nearest-Neighbor pixels" : "Browser smooth display"}) is display-only and adds zero recorded detail.
            </span>
            {selectedObservation.quality && (
              <span className="mono">
                Source Face: {selectedObservation.quality.face_width_px}x{selectedObservation.quality.face_height_px}px · Eye Span:{" "}
                {selectedObservation.quality.inter_ocular_px}px
              </span>
            )}
          </div>
        </div>
      )}
    </Panel>
  );
};
