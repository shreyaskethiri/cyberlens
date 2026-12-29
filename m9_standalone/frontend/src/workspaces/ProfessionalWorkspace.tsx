import React from "react";
import { Download, Layers, PlayCircle, Sparkles } from "lucide-react";
import { Badge, Button, CollapsibleSection, Panel } from "../design-system/primitives";
import { useM9Workbench } from "../state/M9WorkbenchContext";
import { CandidateStripAndQuality } from "../components/CandidateStripAndQuality";
import { FaceComparisonViewer } from "../components/FaceComparisonViewer";
import { VideoFaceViewer } from "../components/VideoFaceViewer";

export const ProfessionalWorkspace: React.FC = () => {
  const {
    video,
    config,
    setConfig,
    generalModels,
    runFrameRestore,
    runMultiFrameBurst,
    runFullVideoJob,
    setExportOpen,
    selectedObservation,
    busy,
  } = useM9Workbench();

  const togglePhotometric = (op: string) => {
    setConfig((prev) => ({
      ...prev,
      photometric_ops: prev.photometric_ops.includes(op)
        ? prev.photometric_ops.filter((x) => x !== op)
        : [...prev.photometric_ops, op],
    }));
  };

  const toggleDetailOp = (op: string) => {
    setConfig((prev) => ({
      ...prev,
      detail_ops: prev.detail_ops.includes(op) ? prev.detail_ops.filter((x) => x !== op) : [...prev.detail_ops, op],
    }));
  };

  const toggleCodeformerW = (w: number) => {
    setConfig((prev) => {
      const has = prev.codeformer_fidelity_weights.some((x) => Math.abs(x - w) < 0.02);
      const next = has
        ? prev.codeformer_fidelity_weights.filter((x) => Math.abs(x - w) >= 0.02)
        : [...prev.codeformer_fidelity_weights, w].sort((a, b) => a - b);
      return { ...prev, codeformer_fidelity_weights: next.length ? next : [w] };
    });
  };

  return (
    <div style={{ display: "grid", gridTemplateColumns: "355px 1fr", gap: 12, alignItems: "start" }}>
      <aside style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <Panel
          title="Restorer Controls"
          actions={
            <Button size="sm" variant="primary" onClick={() => void runFrameRestore()} disabled={!video || busy}>
              <Sparkles size={13} /> Apply Frame
            </Button>
          }
          bodyStyle={{ padding: 10, display: "flex", flexDirection: "column", gap: 8 }}
        >
          <CollapsibleSection title="Detector & Region Localization" defaultOpen={true} meta={config.detector_id}>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <label className="ds-label">
                Face Detector
                <select
                  className="ds-select"
                  value={config.detector_id}
                  onChange={(e) => {
                    const id = e.target.value;
                    setConfig((p) => ({
                      ...p,
                      detector_id: id,
                      detector_runtime: id === "scrfd_500m_bn" ? "onnxruntime" : p.detector_runtime,
                    }));
                  }}
                >
                  <option value="yunet_2023mar">YuNet 2023mar (MIT · w/ 5-pt Landmarks)</option>
                  <option value="scrfd_500m_bn">SCRFD-500M-BN (Apache-2.0 Open Images)</option>
                  <option value="manual_only">Manual Box / ROI Only</option>
                </select>
              </label>

              <label className="ds-label">
                Inference Runtime
                <select
                  className="ds-select"
                  value={config.detector_runtime}
                  onChange={(e) => setConfig((p) => ({ ...p, detector_runtime: e.target.value }))}
                >
                  {config.detector_id === "yunet_2023mar" && <option value="opencv_yn">OpenCV FaceDetectorYN (CPU)</option>}
                  <option value="onnxruntime">ONNX Runtime (CPU)</option>
                  <option value="openvino">Intel OpenVINO (CPU)</option>
                </select>
              </label>

              <label className="ds-label">
                Confidence Threshold: <span className="mono">{config.detector_conf.toFixed(2)}</span>
                <input
                  type="range"
                  min={0.15}
                  max={0.85}
                  step={0.05}
                  value={config.detector_conf}
                  onChange={(e) => setConfig((p) => ({ ...p, detector_conf: Number(e.target.value) }))}
                  style={{ width: "100%", accentColor: "var(--accent)" }}
                />
              </label>

              <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={config.enable_m7_person_zoom}
                  onChange={(e) => setConfig((p) => ({ ...p, enable_m7_person_zoom: e.target.checked }))}
                />
                Enable M7 Person-Box Upper Zoom Fallback
              </label>
            </div>
          </CollapsibleSection>

          <CollapsibleSection title="5-Pt Landmarks & Similarity Alignment" defaultOpen={false} meta={config.enable_alignment ? "Enabled" : "Raw Crop"}>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={config.enable_alignment}
                  onChange={(e) => setConfig((p) => ({ ...p, enable_alignment: e.target.checked }))}
                />
                Apply 5-Pt Similarity Alignment (512px)
              </label>
              <label className="ds-label">
                Interpolation Kernel
                <select
                  className="ds-select"
                  value={config.alignment_interpolation}
                  onChange={(e) => setConfig((p) => ({ ...p, alignment_interpolation: e.target.value }))}
                >
                  <option value="bicubic">Bicubic</option>
                  <option value="bilinear">Bilinear</option>
                  <option value="lanczos4">Lanczos-4</option>
                </select>
              </label>
              <label className="ds-label">
                Context Margin Ratio: <span className="mono">{config.crop_margin_ratio.toFixed(2)}</span>
                <input
                  type="range"
                  min={0.1}
                  max={0.6}
                  step={0.05}
                  value={config.crop_margin_ratio}
                  onChange={(e) => setConfig((p) => ({ ...p, crop_margin_ratio: Number(e.target.value) }))}
                  style={{ width: "100%", accentColor: "var(--accent)" }}
                />
              </label>
            </div>
          </CollapsibleSection>

          <CollapsibleSection title="Conservative Classical (M5 + M6)" defaultOpen={true} meta="Evidentiary">
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>Photometric Conditioning (M5)</div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4, fontSize: 11 }}>
                {["auto_gamma", "gamma", "clahe", "nlm_denoise"].map((op) => (
                  <label key={op} style={{ display: "flex", alignItems: "center", gap: 5, cursor: "pointer" }}>
                    <input type="checkbox" checked={config.photometric_ops.includes(op)} onChange={() => togglePhotometric(op)} />
                    {op}
                  </label>
                ))}
              </div>
              <label className="ds-label">
                CLAHE Clip: <span className="mono">{config.clahe_clip_limit.toFixed(1)}</span> · Denoise: <span className="mono">{config.denoise_strength.toFixed(1)}</span>
                <input
                  type="range"
                  min={0}
                  max={14}
                  step={1}
                  value={config.denoise_strength}
                  onChange={(e) => setConfig((p) => ({ ...p, denoise_strength: Number(e.target.value) }))}
                  style={{ width: "100%", accentColor: "var(--accent)" }}
                />
              </label>

              <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>Classical Detail (M6)</div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4, fontSize: 11 }}>
                {["edge_aware_sharpen", "unsharp_mask", "wiener_deblur", "richardson_lucy_deblur", "upscale_lanczos"].map((op) => (
                  <label key={op} style={{ display: "flex", alignItems: "center", gap: 5, cursor: "pointer" }}>
                    <input type="checkbox" checked={config.detail_ops.includes(op)} onChange={() => toggleDetailOp(op)} />
                    {op}
                  </label>
                ))}
              </div>
              <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={config.preserve_monochrome_ir}
                  onChange={(e) => setConfig((p) => ({ ...p, preserve_monochrome_ir: e.target.checked }))}
                />
                Lock Monochrome/IR (Prevent False Colour)
              </label>
            </div>
          </CollapsibleSection>

          <CollapsibleSection
            title="AI General & Generative Priors"
            defaultOpen={true}
            meta={<Badge tone="warning" mono>LEAD ONLY</Badge>}
          >
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={config.enable_neural_general}
                  onChange={(e) => setConfig((p) => ({ ...p, enable_neural_general: e.target.checked }))}
                />
                Enable Task-Matched M6 Neural Model
              </label>
              {config.enable_neural_general && (
                <select
                  className="ds-select"
                  value={config.neural_general_op}
                  onChange={(e) => setConfig((p) => ({ ...p, neural_general_op: e.target.value }))}
                >
                  {generalModels.map((m) => (
                    <option key={m.op_id} value={m.op_id}>
                      {m.display_name} [{m.trained_degradation}]
                    </option>
                  ))}
                </select>
              )}

              <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={config.enable_gfpgan}
                  onChange={(e) => setConfig((p) => ({ ...p, enable_gfpgan: e.target.checked }))}
                />
                Enable GFPGAN v1.4 Prior (Apache-2.0)
              </label>
              {config.enable_gfpgan && (
                <label className="ds-label">
                  GFPGAN Blend Weight: <span className="mono">{config.gfpgan_blend.toFixed(2)}</span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={config.gfpgan_blend}
                    onChange={(e) => setConfig((p) => ({ ...p, gfpgan_blend: Number(e.target.value) }))}
                    style={{ width: "100%", accentColor: "var(--status-warning)" }}
                  />
                </label>
              )}

              <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={config.enable_codeformer}
                  onChange={(e) => setConfig((p) => ({ ...p, enable_codeformer: e.target.checked }))}
                />
                Enable CodeFormer Multi-Fidelity (NTU S-Lab 1.0)
              </label>
              {config.enable_codeformer && (
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap", fontSize: 11 }}>
                  {[0.25, 0.5, 0.75, 1.0].map((w) => (
                    <label key={w} className="mono" style={{ display: "flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
                      <input
                        type="checkbox"
                        checked={config.codeformer_fidelity_weights.some((x) => Math.abs(x - w) < 0.02)}
                        onChange={() => toggleCodeformerW(w)}
                      />
                      w={w.toFixed(2)}
                    </label>
                  ))}
                </div>
              )}

              <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={config.watermark_lead_exports}
                  onChange={(e) => setConfig((p) => ({ ...p, watermark_lead_exports: e.target.checked }))}
                />
                Watermark All LEAD Crops & Exports
              </label>
            </div>
          </CollapsibleSection>

          <CollapsibleSection title="Multi-Frame & Temporal Stabilization" defaultOpen={false}>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={config.enable_multiframe_fusion}
                  onChange={(e) => setConfig((p) => ({ ...p, enable_multiframe_fusion: e.target.checked }))}
                />
                Compatible Multi-Frame Fusion (Top-{config.top_k_frames})
              </label>
              <select
                className="ds-select"
                value={config.multiframe_method}
                onChange={(e) => setConfig((p) => ({ ...p, multiframe_method: e.target.value }))}
              >
                <option value="robust_weighted">Robust Quality-Weighted + MAD Outlier Mask</option>
                <option value="huber">Huber Iterated Reweighted Mean</option>
                <option value="median">Coordinate-Wise Pixel Median</option>
              </select>
              <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={config.enable_temporal_smoothing}
                  onChange={(e) => setConfig((p) => ({ ...p, enable_temporal_smoothing: e.target.checked }))}
                />
                Scene-Cut-Safe Temporal EMA Smoothing
              </label>
            </div>
          </CollapsibleSection>

          <div style={{ display: "flex", gap: 6 }}>
            <Button style={{ flex: 1 }} onClick={() => void runMultiFrameBurst()} disabled={!video || busy}>
              <Layers size={13} /> Burst Fuse
            </Button>
            <Button style={{ flex: 1 }} variant="success" onClick={() => void runFullVideoJob(["h264_mp4"])} disabled={!video || busy}>
              <PlayCircle size={13} /> Full Clip
            </Button>
            <Button onClick={() => setExportOpen(true)} disabled={!selectedObservation}>
              <Download size={13} />
            </Button>
          </div>
        </Panel>
      </aside>

      <main style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
          <VideoFaceViewer />
          <FaceComparisonViewer />
        </div>
        <CandidateStripAndQuality />
      </main>
    </div>
  );
};
