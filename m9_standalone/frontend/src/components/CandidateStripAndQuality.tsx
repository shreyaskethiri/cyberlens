import React from "react";
import { AlertCircle, CheckCircle2, Info, Layers } from "lucide-react";
import { Badge, Button, Panel } from "../design-system/primitives";
import { useM9Workbench } from "../state/M9WorkbenchContext";

export const CandidateStripAndQuality: React.FC = () => {
  const {
    selectedObservation,
    setFrameIndex,
    runFrameRestore,
    excludedCandidateFrames,
    toggleExcludeCandidate,
    confirmGrouping,
  } = useM9Workbench();

  if (!selectedObservation) return null;

  const q = selectedObservation.quality;
  const cands = selectedObservation.candidate_frames || [];
  const rejected = selectedObservation.rejected_frames || [];
  const verdictTone = q.insufficient_source_detail ? "error" : q.usability_verdict === "SUFFICIENT" ? "success" : "warning";

  return (
    <div style={{ display: "grid", gridTemplateColumns: "1.3fr 1fr", gap: 12 }}>
      <Panel
        title={
          <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Layers size={15} color="var(--accent)" />
            <span>Ranked Candidate Frames & Operator Confirmation</span>
            <Badge mono tone="accent">
              {cands.length} Accepted · {rejected.length} Rejected
            </Badge>
          </span>
        }
        actions={
          <Button
            size="sm"
            variant={selectedObservation.operator_confirmation?.group_confirmed ? "success" : "primary"}
            onClick={() => void confirmGrouping(!selectedObservation.operator_confirmation?.group_confirmed, "Verified in M9 Workbench")}
          >
            <CheckCircle2 size={13} />
            {selectedObservation.operator_confirmation?.group_confirmed ? "Grouping Confirmed" : "Confirm Grouping"}
          </Button>
        }
        bodyStyle={{ padding: 10 }}
      >
        <div style={{ display: "flex", gap: 8, overflowX: "auto", paddingBottom: 4 }}>
          {cands.map((c) => {
            const excluded = excludedCandidateFrames.includes(c.frame_index);
            return (
              <div
                key={c.frame_index}
                style={{
                  minWidth: 96,
                  background: "var(--bg-sidebar)",
                  border: `1px solid ${excluded ? "var(--status-error-border)" : "var(--border-subtle)"}`,
                  borderRadius: "var(--radius-md)",
                  padding: 6,
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                  opacity: excluded ? 0.52 : 1,
                }}
              >
                {c.thumb_b64 && (
                  <img
                    src={c.thumb_b64}
                    alt={`Frame ${c.frame_index}`}
                    onClick={() => {
                      setFrameIndex(c.frame_index);
                      void runFrameRestore(c.frame_index);
                    }}
                    style={{ width: 84, height: 84, objectFit: "cover", borderRadius: 4, cursor: "pointer" }}
                  />
                )}
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 11 }}>
                  <span className="mono">f{c.frame_index}</span>
                  <span className="mono" style={{ color: "var(--status-success)" }}>
                    {Number(c.composite_rank_score).toFixed(2)}
                  </span>
                </div>
                <label style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 10, color: "var(--text-secondary)", cursor: "pointer" }}>
                  <input type="checkbox" checked={!excluded} onChange={() => toggleExcludeCandidate(c.frame_index)} />
                  Include burst
                </label>
              </div>
            );
          })}
          {cands.length === 0 && (
            <div style={{ color: "var(--text-secondary)", fontSize: 12 }}>
              Single-frame inspection active. Run Multi-Frame Burst or Full Clip Analysis to rank multiple frames.
            </div>
          )}
        </div>
        {selectedObservation.operator_confirmation?.continuity_notes &&
          selectedObservation.operator_confirmation.continuity_notes.length > 0 && (
            <div style={{ marginTop: 8, fontSize: 11, color: "var(--status-warning)", display: "flex", alignItems: "center", gap: 6 }}>
              <Info size={13} />
              <span>{selectedObservation.operator_confirmation.continuity_notes[0]}</span>
            </div>
          )}
      </Panel>

      <Panel
        title={
          <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <AlertCircle size={15} color={q.insufficient_source_detail ? "var(--status-error)" : "var(--status-success)"} />
            <span>Explainable Source Quality</span>
            <Badge tone={verdictTone} mono>
              {q.usability_verdict}
            </Badge>
          </span>
        }
        bodyStyle={{ padding: 10 }}
      >
        {q.insufficient_source_detail && (
          <div
            style={{
              marginBottom: 8,
              padding: "6px 8px",
              borderRadius: "var(--radius-sm)",
              background: "var(--status-error-dim)",
              border: "1px solid var(--status-error-border)",
              color: "var(--status-error)",
              fontSize: 11,
              fontWeight: 500,
            }}
          >
            Insufficient source facial detail ({q.face_width_px}x{q.face_height_px}px). Any sharp appearance in AI outputs is unverified synthesis.
          </div>
        )}
        <div className="ds-metric-grid" style={{ gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 6 }}>
          <div className="ds-metric-tile">
            <div className="ds-metric-label">Face Pixels</div>
            <div className="ds-metric-val">
              {q.face_width_px}x{q.face_height_px}
            </div>
          </div>
          <div className="ds-metric-tile">
            <div className="ds-metric-label">Eye Distance</div>
            <div className="ds-metric-val">{q.inter_ocular_px.toFixed(1)}px</div>
          </div>
          <div className="ds-metric-tile">
            <div className="ds-metric-label">Info Score</div>
            <div className="ds-metric-val">{(q.source_information_score * 100).toFixed(0)}%</div>
          </div>
          <div className="ds-metric-tile">
            <div className="ds-metric-label">Blur Severity</div>
            <div className="ds-metric-val">{(q.blur_severity * 100).toFixed(0)}%</div>
          </div>
          <div className="ds-metric-tile">
            <div className="ds-metric-label">Exposure</div>
            <div className="ds-metric-val">{(q.exposure_mean * 100).toFixed(0)}%</div>
          </div>
          <div className="ds-metric-tile">
            <div className="ds-metric-label">Noise Sigma</div>
            <div className="ds-metric-val">{q.noise_sigma.toFixed(3)}</div>
          </div>
        </div>
        {q.rejection_reasons.length > 0 && (
          <div style={{ marginTop: 6, fontSize: 11, color: "var(--status-warning)" }}>
            Cautions: {q.rejection_reasons.join(" · ")}
          </div>
        )}
      </Panel>
    </div>
  );
};
