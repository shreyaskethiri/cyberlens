import React, { useState } from "react";
import { RefreshCw, ShieldCheck } from "lucide-react";
import { m8Api } from "../api/client";
import { Badge, Button, Panel } from "../design-system/primitives";
import { useM8 } from "../state/M8WorkbenchContext";

export const ForensicLabWorkspace: React.FC = () => {
  const { modelsInfo, refreshModels, activeObservation, jobResult } = useM8();
  const [verifying, setVerifying] = useState(false);
  const [gtJson, setGtJson] = useState(
    JSON.stringify([{ plate_text: "KA09Z4812" }], null, 2)
  );
  const [evalRes, setEvalRes] = useState<any>(null);
  const [evalErr, setEvalErr] = useState<string | null>(null);

  const handleVerify = async () => {
    setVerifying(true);
    try {
      await m8Api.verifyModels();
      await refreshModels();
    } finally {
      setVerifying(false);
    }
  };

  const handleEval = async () => {
    setEvalErr(null);
    try {
      const gt = JSON.parse(gtJson);
      const top = activeObservation?.candidates?.[0];
      const preds = activeObservation
        ? [
            {
              top_text: top?.text || "",
              candidates: activeObservation.candidates || [],
              calibrated_confidence: top?.calibrated_confidence || 0,
              bbox_xyxy: activeObservation.bounding_boxes?.[0],
            },
          ]
        : [];
      const res = await m8Api.evaluateMetrics({ predictions: preds, ground_truth: gt, det_iou_threshold: 0.45 });
      setEvalRes(res);
    } catch (e: any) {
      setEvalErr(e?.message || "Metric evaluation error");
    }
  };

  return (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, flex: 1, minHeight: 0, overflowY: "auto" }}>
      {/* Route Comparison Audit */}
      <Panel title="5-Way Restoration Route & Fusion Forensic Matrix" bodyStyle={{ padding: "8px 10px" }}>
        {!activeObservation ? (
          <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
            Run frame or video ALPR to compare Exact OCR Reads, Raw Scores, Calibrated Confidence, and LEAD Tier across all processing routes.
          </div>
        ) : (
          <div style={{ overflowX: "auto" }}>
            <table className="ds-table" style={{ fontSize: 11 }}>
              <thead>
                <tr><th>Route</th><th>Engine</th><th>Raw Text</th><th>Pattern</th><th>Tier</th><th style={{ textAlign: "right" }}>Conf</th></tr>
              </thead>
              <tbody>
                {Object.entries(activeObservation.route_comparison || {}).map(([rk, rv]: any) => (
                  <tr key={rk}>
                    <td className="mono">{rk.replace("multiframe_seq_logprob_fusion", "seq_fusion")}</td>
                    <td className="mono">{rv.engine_id.replace("multiframe_fused_", "mf_")}</td>
                    <td className="mono">{rv.unconstrained_text || "—"}</td>
                    <td className="mono">{rv.pattern_text || "—"}</td>
                    <td><Badge tone={rv.tier === "lead" ? "warning" : "success"} mono>{String(rv.tier).toUpperCase()}</Badge></td>
                    <td className="mono" style={{ textAlign: "right", whiteSpace: "nowrap" }}>{(rv.calibrated_confidence * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      {/* Model SHA-256 & License Inventory */}
      <Panel
        title="Model SHA-256 Checksum & License Verification"
        actions={
          <Button size="sm" onClick={handleVerify} disabled={verifying}>
            <RefreshCw size={12} /> {verifying ? "Verifying…" : "Verify All"}
          </Button>
        }
      >
        <table className="ds-table">
          <thead>
            <tr><th>Model ID</th><th>Task</th><th>License</th><th>SHA-256</th><th>State</th></tr>
          </thead>
          <tbody>
            {modelsInfo.map((m) => (
              <tr key={m.model_id}>
                <td className="mono">{m.model_id}</td>
                <td>{m.task}</td>
                <td><Badge tone="accent">{m.license}</Badge></td>
                <td className="mono" title={m.expected_sha256}>{String(m.expected_sha256).slice(0, 12)}…</td>
                <td>
                  {m.verification?.verified ? (
                    <Badge tone="success"><ShieldCheck size={11} /> VERIFIED</Badge>
                  ) : (
                    <Badge tone="error">FAILED</Badge>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>

      {/* Labelled GT Evaluator (CER / Exact Acc / ECE) */}
      <Panel
        title="Labelled Ground-Truth ALPR Evaluator (CER / Seq Acc / ECE)"
        actions={<Button size="sm" variant="secondary" onClick={handleEval}>Evaluate Active Observation</Button>}
      >
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <textarea className="ds-textarea mono" rows={4} value={gtJson} onChange={(e) => setGtJson(e.target.value)} />
          {evalErr && <div className="ds-callout ds-callout--error">{evalErr}</div>}
          {evalRes && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
              <Badge tone="accent" mono>Seq Acc: {evalRes.sequence_exact_accuracy}</Badge>
              <Badge mono>Top-N Recall: {evalRes.top_n_recall}</Badge>
              <Badge mono>CER: {evalRes.character_error_rate}</Badge>
              <Badge mono>ECE: {evalRes.expected_calibration_error}</Badge>
            </div>
          )}
        </div>
      </Panel>

      {/* Provenance & Alignment Contributor Audit */}
      <Panel title="Multi-Frame Alignment Contributors & Manifest Provenance">
        <pre
          className="mono"
          style={{
            background: "var(--bg-app)",
            border: "1px solid var(--border-subtle)",
            borderRadius: 6,
            padding: 10,
            fontSize: 11,
            maxHeight: 240,
            overflow: "auto",
            margin: 0,
          }}
        >
          {JSON.stringify(
            {
              source_sha256: jobResult?.manifest?.source_evidence?.sha256_before || activeObservation?.source_artifact_sha256,
              classification: activeObservation?.classification,
              quality_metrics: activeObservation?.quality,
              multiframe_alignment: activeObservation?.provenance?.multiframe_alignment,
            },
            null,
            2
          )}
        </pre>
      </Panel>
    </div>
  );
};
