import React, { useState } from "react";
import { AlertTriangle, CheckCircle2, RefreshCw, ShieldCheck } from "lucide-react";
import { m7Api } from "../api/client";
import { Badge, Button, Panel } from "../design-system/primitives";
import { useM7 } from "../state/M7WorkbenchContext";

export const ForensicLabWorkspace: React.FC = () => {
  const {
    modelsInfo,
    refreshModels,
    samples,
    media,
    comparisonMedia,
    loadComparisonSamplePath,
    previewComparison,
    runFramePreview,
    currentFrame,
    jobResult,
  } = useM7();

  const [verifying, setVerifying] = useState(false);
  const [evalJsonGt, setEvalJsonGt] = useState(
    JSON.stringify(
      [
        { frame_index: 120, class_name: "car", bbox_xyxy: [960, 420, 1080, 520] },
      ],
      null,
      2
    )
  );
  const [evalRes, setEvalRes] = useState<any>(null);
  const [evalErr, setEvalErr] = useState<string | null>(null);

  const handleVerifyModels = async () => {
    setVerifying(true);
    try {
      await m7Api.verifyModels();
      await refreshModels();
    } finally {
      setVerifying(false);
    }
  };

  const handleEvaluateGt = async () => {
    setEvalErr(null);
    try {
      const gts = JSON.parse(evalJsonGt);
      const pf = jobResult?.per_frame_summary?.[currentFrame] || jobResult?.per_frame_summary?.[String(currentFrame)];
      const preds = pf ? pf.detections || [] : [];
      const res = await m7Api.evaluateMetrics({
        mode: "detection",
        predictions: preds,
        ground_truth: gts,
        iou_threshold: 0.45,
      });
      setEvalRes(res);
    } catch (e: any) {
      setEvalErr(e?.message || "Metric evaluation failed");
    }
  };

  const manifest = jobResult?.manifest;

  return (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, flex: 1, minHeight: 0, overflowY: "auto" }}>
      {/* Panel 1: Original vs Enhanced Comparison Guard (ENHANCEMENT_ONLY) */}
      <Panel
        title="Original vs Enhanced Frame Comparison Guard"
        actions={
          <Button size="sm" variant="primary" disabled={!media || !comparisonMedia} onClick={() => runFramePreview()}>
            Compare Frame {currentFrame}
          </Button>
        }
      >
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="ds-callout ds-callout--warning">
            <AlertTriangle size={14} />
            <span>
              Detections appearing exclusively on restored/enhanced frames (from M5/M6) and absent from untouched original frames are quarantined as <strong>ENHANCEMENT_ONLY</strong>.
            </span>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
            <label style={{ fontSize: 11, color: "var(--text-secondary)" }}>Enhanced Comparison Video / Frame Source</label>
            <select
              className="ds-select ds-select--sm"
              defaultValue=""
              onChange={(e) => e.target.value && loadComparisonSamplePath(e.target.value)}
            >
              <option value="" disabled>Select Enhanced Video Stream…</option>
              {samples.map((s) => (
                <option key={s.path} value={s.path}>{s.name}</option>
              ))}
            </select>
            {comparisonMedia && (
              <Badge tone="warning" mono>
                Comparison Stream: {comparisonMedia.label}
              </Badge>
            )}
          </div>

          {previewComparison && (
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                <Badge mono>Original: {previewComparison.original_count}</Badge>
                <Badge mono>Enhanced: {previewComparison.enhanced_count}</Badge>
                <Badge tone="success" mono>Confirmed Both: {previewComparison.confirmed_count}</Badge>
                <Badge tone={previewComparison.enhancement_only_count > 0 ? "error" : "neutral"} mono>
                  ENHANCEMENT_ONLY: {previewComparison.enhancement_only_count}
                </Badge>
              </div>
              {previewComparison.enhancement_only_detections?.length > 0 && (
                <table className="ds-table">
                  <thead>
                    <tr><th>Class</th><th>Raw Score</th><th>Box</th><th>Classification</th></tr>
                  </thead>
                  <tbody>
                    {previewComparison.enhancement_only_detections.map((d: any) => (
                      <tr key={d.detection_id}>
                        <td>{d.class_name}</td>
                        <td className="mono">{d.raw_score.toFixed(3)}</td>
                        <td className="mono">{d.bbox_xyxy.map((x: number) => Math.round(x)).join(", ")}</td>
                        <td><Badge tone="error" mono>ENHANCEMENT_ONLY</Badge></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          )}
        </div>
      </Panel>

      {/* Panel 2: SHA-256 Model Integrity & License Inventory */}
      <Panel
        title="Model SHA-256 Verification & License Inventory"
        actions={
          <Button size="sm" onClick={handleVerifyModels} disabled={verifying}>
            <RefreshCw size={12} /> {verifying ? "Verifying…" : "Verify All"}
          </Button>
        }
      >
        <table className="ds-table">
          <thead>
            <tr>
              <th>Model ID</th>
              <th>License</th>
              <th>Size</th>
              <th>SHA-256</th>
              <th>State</th>
            </tr>
          </thead>
          <tbody>
            {modelsInfo.map((m) => (
              <tr key={m.model_id}>
                <td className="mono">{m.model_id}</td>
                <td><Badge tone="accent">{m.license}</Badge></td>
                <td className="mono">{(m.expected_size_bytes / (1024 * 1024)).toFixed(1)} MB</td>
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

      {/* Panel 3: Labelled Ground-Truth Metric Evaluator */}
      <Panel
        title="Labelled Ground-Truth Metric Evaluator (P/R/AP/mAP)"
        actions={
          <Button size="sm" variant="secondary" onClick={handleEvaluateGt}>
            Evaluate Frame {currentFrame}
          </Button>
        }
      >
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>
            Evaluates job predictions against externally supplied ground-truth annotations (never fabricated).
          </div>
          <textarea
            className="ds-textarea mono"
            value={evalJsonGt}
            onChange={(e) => setEvalJsonGt(e.target.value)}
            rows={5}
          />
          {evalErr && <div className="ds-callout ds-callout--error">{evalErr}</div>}
          {evalRes && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
              <Badge tone="accent" mono>mAP@0.45: {evalRes.map}</Badge>
              <Badge mono>Precision: {evalRes.precision}</Badge>
              <Badge mono>Recall: {evalRes.recall}</Badge>
              <Badge mono>TP {evalRes.tp} / FP {evalRes.fp} / FN {evalRes.fn}</Badge>
            </div>
          )}
        </div>
      </Panel>

      {/* Panel 4: Provenance Manifest & Frame Coverage Audit */}
      <Panel title="Provenance Manifest & Frame Coverage Ledger">
        {!manifest ? (
          <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
            Complete a Video Job to inspect `m7_standalone_provenance_v1` JSON, pre/post source immutability hashes, and examined vs skipped frame coverage.
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div className="ds-callout ds-callout--success">
              <CheckCircle2 size={14} />
              <span>
                Source Evidence Unmodified: <strong>{String(manifest.source_evidence?.source_unmodified)}</strong> · Mode:{" "}
                <span className="mono">{manifest.authority_mode}</span>
              </span>
            </div>
            <pre
              className="mono"
              style={{
                background: "var(--bg-app)",
                border: "1px solid var(--border-subtle)",
                borderRadius: 6,
                padding: 10,
                fontSize: 11,
                maxHeight: 220,
                overflow: "auto",
                margin: 0,
              }}
            >
              {JSON.stringify(
                {
                  job_id: manifest.job_id,
                  source_sha256: manifest.source_evidence?.sha256_before,
                  frame_coverage: manifest.frame_coverage,
                  analysis_summary: manifest.analysis_summary,
                  ledger: manifest.ledger,
                },
                null,
                2
              )}
            </pre>
          </div>
        )}
      </Panel>
    </div>
  );
};
