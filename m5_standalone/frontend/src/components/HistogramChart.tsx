import React, { useMemo, useState } from "react";
import type { HistogramsSet } from "../types";
import { SegmentedControl } from "../design-system";

interface HistogramChartProps {
  before: HistogramsSet;
  after?: HistogramsSet | null;
}

function buildPath(bins: number[], maxVal: number, width: number, height: number): string {
  if (!bins || bins.length === 0 || maxVal <= 0) return "";
  const pts: string[] = [];
  for (let i = 0; i < bins.length; i++) {
    const x = (i / (bins.length - 1)) * width;
    const y = height - (bins[i] / maxVal) * (height - 8) - 4;
    pts.push(`${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`);
  }
  return pts.join(" ");
}

export const HistogramChart: React.FC<HistogramChartProps> = ({ before, after }) => {
  const [channel, setChannel] = useState<"y" | "r" | "g" | "b">("y");

  const bBins = before?.[channel] || before?.y || [];
  const aBins = after?.[channel] || after?.y || [];

  const maxCount = useMemo(() => {
    const mB = bBins.length ? Math.max(...bBins.slice(2, 254)) : 1;
    const mA = aBins.length ? Math.max(...aBins.slice(2, 254)) : 1;
    return Math.max(10, mB, mA);
  }, [bBins, aBins]);

  const width = 460;
  const height = 148;
  const pathBefore = useMemo(() => buildPath(bBins, maxCount, width, height), [bBins, maxCount]);
  const pathAfter = useMemo(() => buildPath(aBins, maxCount, width, height), [aBins, maxCount]);

  return (
    <div
      style={{
        background: "var(--bg-sidebar)",
        border: "1px solid var(--border-subtle)",
        borderRadius: "var(--radius-md)",
        padding: 12,
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10, gap: 8, flexWrap: "wrap" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <span style={{ fontSize: 12, fontWeight: 600, color: "var(--text-primary)" }}>
            256-Bin Tone Distribution
          </span>
          <span className="mono" style={{ fontSize: 11, color: "var(--text-secondary)", display: "flex", gap: 10 }}>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              <span style={{ width: 8, height: 2, background: "#9CA3AF", display: "inline-block" }} />
              Before
            </span>
            {after && (
              <span style={{ display: "inline-flex", alignItems: "center", gap: 4, color: "#C7D7E8" }}>
                <span style={{ width: 8, height: 2, background: "#7892AD", display: "inline-block" }} />
                After
              </span>
            )}
          </span>
        </div>

        <SegmentedControl
          ariaLabel="Histogram Channel"
          value={channel}
          onChange={setChannel}
          options={[
            { value: "y", label: "Luma" },
            ...(before?.r ? [{ value: "r" as const, label: "R" }] : []),
            ...(before?.g ? [{ value: "g" as const, label: "G" }] : []),
            ...(before?.b ? [{ value: "b" as const, label: "B" }] : []),
          ]}
        />
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{
          width: "100%",
          height: 150,
          background: "var(--bg-canvas)",
          borderRadius: "var(--radius-sm)",
          border: "1px solid var(--border-subtle)",
          display: "block",
        }}
      >
        {/* Subtle calibration grid */}
        <line x1={width * 0.25} y1={0} x2={width * 0.25} y2={height} stroke="#202429" strokeWidth="1" />
        <line x1={width * 0.5} y1={0} x2={width * 0.5} y2={height} stroke="#272C32" strokeWidth="1" />
        <line x1={width * 0.75} y1={0} x2={width * 0.75} y2={height} stroke="#202429" strokeWidth="1" />
        <line x1={0} y1={height * 0.5} x2={width} y2={height * 0.5} stroke="#202429" strokeWidth="1" />

        {pathBefore && (
          <path d={pathBefore} fill="rgba(156, 163, 175, 0.16)" stroke="#9CA3AF" strokeWidth="1.4" />
        )}
        {pathAfter && (
          <path d={pathAfter} fill="rgba(120, 146, 173, 0.22)" stroke="#7892AD" strokeWidth="1.8" />
        )}
      </svg>

      <div className="mono" style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "var(--text-muted)", marginTop: 5 }}>
        <span>0 (Blacks)</span>
        <span>64 (Shadows)</span>
        <span>128 (Midtones)</span>
        <span>192 (Highlights)</span>
        <span>255 (Clip)</span>
      </div>
    </div>
  );
};
