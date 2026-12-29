import React, { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, HelpCircle } from "lucide-react";
import { Badge, Button, Panel } from "../design-system/primitives";
import { useM8 } from "../state/M8WorkbenchContext";

export const RecognitionUncertaintyPanel: React.FC = () => {
  const { activeObservation, saveOperatorReview } = useM8();
  const [editedText, setEditedText] = useState("");
  const [reviewNote, setReviewNote] = useState("");
  const [savedNotice, setSavedNotice] = useState(false);

  useEffect(() => {
    setEditedText(activeObservation?.operator_review?.edited_text || activeObservation?.candidates?.[0]?.text || "");
    setReviewNote(activeObservation?.operator_review?.review_note || "");
    setSavedNotice(false);
  }, [activeObservation?.plate_observation_id]);

  if (!activeObservation) {
    return (
      <Panel title="Plate Recognition, Uncertainty & Review">
        <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
          Select or recognize a plate crop to inspect unconstrained raw OCR text, character probability margins, Indian/BH grammar influence, and multi-engine comparison.
        </div>
      </Panel>
    );
  }

  const top = activeObservation.candidates?.[0];
  const st = activeObservation.status;
  const stTone: "success" | "warning" | "error" | "accent" =
    st === "READ_CONFIDENT_CANDIDATE" ? "success" : st === "UNREADABLE" ? "error" : "warning";

  const gi = activeObservation.grammar_influence;
  const engDisagree = activeObservation.engine_comparison?.engines_disagree;
  const isLead = activeObservation.classification?.effective_tier === "lead";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      {/* Top Status & Primary Readouts */}
      <Panel
        title="Plate Read & Honest Uncertainty"
        actions={<Badge tone={stTone} mono>{st}</Badge>}
      >
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          {isLead && (
            <div className="ds-callout ds-callout--warning">
              <AlertTriangle size={14} />
              <span><strong>LEAD CLASSIFICATION:</strong> Candidate utilized AI restoration/SR. Verify directly against unmodified original crop before evidentiary citation.</span>
            </div>
          )}

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
            <div style={{ background: "var(--bg-app)", border: "1px solid var(--border-subtle)", borderRadius: 6, padding: 8 }}>
              <div style={{ fontSize: 10, color: "var(--text-secondary)", marginBottom: 2 }}>Top Candidate (Pattern w/ ?)</div>
              <div className="mono" style={{ fontSize: 20, fontWeight: 600, letterSpacing: 1.5, color: "var(--text-primary)" }}>
                {top?.pattern_text_with_unknowns || activeObservation.partial_pattern || "UNREADABLE"}
              </div>
              <div style={{ fontSize: 11, color: "var(--text-secondary)" }} className="mono">
                {top ? `${top.format_type} · conf ${(top.calibrated_confidence * 100).toFixed(1)}%` : "No legible sequence"}
              </div>
            </div>

            <div style={{ background: "var(--bg-app)", border: "1px solid var(--border-subtle)", borderRadius: 6, padding: 8 }}>
              <div style={{ fontSize: 10, color: "var(--text-secondary)", marginBottom: 2 }}>Unconstrained Raw OCR</div>
              <div className="mono" style={{ fontSize: 20, fontWeight: 600, letterSpacing: 1.5, color: gi?.differs_from_unconstrained ? "var(--status-warning)" : "var(--text-primary)" }}>
                {activeObservation.unconstrained_read?.text || "—"}
              </div>
              <div style={{ fontSize: 11, color: "var(--text-secondary)" }} className="mono">
                {gi?.differs_from_unconstrained ? `Grammar modified pos ${gi.changed_positions.join(",")}` : "Matches unconstrained OCR"}
              </div>
            </div>
          </div>

          {(activeObservation.native_script_evidence?.length || 0) > 0 && (
            <div className="ds-callout ds-callout--warning">
              <AlertTriangle size={14} />
              <div>
                <strong>Native PP-OCR output — unverified, requires human review.</strong>
                {activeObservation.native_script_evidence?.map((read, index) => (
                  <div key={`${read.route}-${index}`} className="mono">
                    {read.route}: {read.raw_text} ({read.structural_hint}; {read.verification_status})
                  </div>
                ))}
              </div>
            </div>
          )}

          {gi?.differs_from_unconstrained && (
            <div className="ds-callout ds-callout--accent">
              <HelpCircle size={14} />
              <span>
                Grammar edits disclosed: {gi.edits.map((e) => `pos ${e.pos}: '${e.unconstrained}'→'${e.constrained}'`).join(" · ")}
              </span>
            </div>
          )}
        </div>
      </Panel>

      {/* Per-Character Probability & Top-2 Margins */}
      {top?.per_char?.length > 0 && (
        <Panel title="Per-Character Logit Probabilities & Alternatives">
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
            {top.per_char.map((ch) => (
              <div
                key={ch.pos}
                style={{
                  minWidth: 52,
                  padding: "6px 7px",
                  borderRadius: 5,
                  background: ch.is_uncertain ? "var(--status-warning-dim)" : "var(--bg-app)",
                  border: `1px solid ${ch.is_uncertain ? "var(--status-warning-border)" : "var(--border-subtle)"}`,
                  textAlign: "center",
                }}
              >
                <div className="mono" style={{ fontSize: 16, fontWeight: 600 }}>
                  {ch.display_char}
                  {ch.is_uncertain && <span style={{ fontSize: 11, color: "var(--status-warning)" }}> ({ch.char})</span>}
                </div>
                <div className="mono" style={{ fontSize: 10, color: "var(--text-secondary)" }}>
                  p {(ch.calibrated_prob * 100).toFixed(0)}%
                </div>
                <div className="mono" style={{ fontSize: 10, color: "var(--text-muted)" }}>
                  2nd {ch.top2_char}:{(ch.top2_prob * 100).toFixed(0)}%
                </div>
              </div>
            ))}
          </div>
        </Panel>
      )}

      {/* Multi-Engine Cross-Check */}
      <Panel
        title="Multi-Engine OCR Cross-Check"
        actions={<Badge tone={engDisagree ? "warning" : "success"} mono>{engDisagree ? "DISAGREEMENT" : "CONSENSUS"}</Badge>}
        bodyStyle={{ padding: "8px 10px" }}
      >
        <div style={{ overflowX: "auto" }}>
          <table className="ds-table" style={{ fontSize: 11 }}>
            <thead>
              <tr><th>Engine</th><th>Raw Read</th><th>Pattern</th><th style={{ textAlign: "right" }}>Conf</th></tr>
            </thead>
            <tbody>
              {Object.entries(activeObservation.engine_comparison?.engines || {}).map(([eid, rec]: any) => (
                <tr key={eid}>
                  <td className="mono">{eid}</td>
                  <td className="mono">{rec.available ? (rec.unconstrained_text || "—") : "N/A"}</td>
                  <td className="mono">{rec.available ? (rec.pattern_text || "—") : rec.error}</td>
                  <td className="mono" style={{ textAlign: "right", whiteSpace: "nowrap" }}>{rec.available ? `${(rec.calibrated_confidence * 100).toFixed(1)}%` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>

      {/* Top-N Candidates */}
      {activeObservation.candidates?.length > 1 && (
        <Panel title="Top-N Ranked Hypotheses" bodyStyle={{ padding: "8px 10px" }}>
          <div style={{ overflowX: "auto" }}>
            <table className="ds-table" style={{ fontSize: 11 }}>
              <thead>
                <tr><th>#</th><th>Candidate</th><th>Format</th><th style={{ textAlign: "right" }}>Conf</th></tr>
              </thead>
              <tbody>
                {activeObservation.candidates.map((cand) => (
                  <tr key={cand.rank}>
                    <td className="mono">{cand.rank}</td>
                    <td className="mono" style={{ fontWeight: cand.rank === 1 ? 600 : 400 }}>{cand.text}</td>
                    <td><Badge mono tone={cand.grammar_matched ? "accent" : "neutral"}>{cand.format_type === "non_standard_alphanumeric" ? "non_standard" : cand.format_type}</Badge></td>
                    <td className="mono" style={{ textAlign: "right", whiteSpace: "nowrap" }}>{(cand.calibrated_confidence * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}

      {/* Non-Destructive Operator Confirmation / Correction */}
      <Panel title="Operator Review & Manual Confirmation (Separate Log)">
        <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
          <input
            type="text"
            className="ds-input ds-input--sm mono"
            placeholder="Confirmed / Edited Plate Text (e.g. KA09Z4812)"
            value={editedText}
            onChange={(e) => setEditedText(e.target.value.toUpperCase())}
          />
          <input
            type="text"
            className="ds-input ds-input--sm"
            placeholder="Reviewer observation notes…"
            value={reviewNote}
            onChange={(e) => setReviewNote(e.target.value)}
          />
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
            <Button
              size="sm"
              variant="primary"
              onClick={async () => {
                await saveOperatorReview(activeObservation.plate_observation_id, editedText, reviewNote, true);
                setSavedNotice(true);
              }}
            >
              <CheckCircle2 size={12} /> Confirm Human Review
            </Button>
            {(savedNotice || activeObservation.operator_review?.human_confirmed) && (
              <Badge tone="success" mono>CONFIRMED: {activeObservation.operator_review?.edited_text || editedText}</Badge>
            )}
          </div>
        </div>
      </Panel>
    </div>
  );
};
