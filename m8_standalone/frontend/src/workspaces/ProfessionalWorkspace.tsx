import React from "react";
import { Play, Sparkles, Square, Upload } from "lucide-react";
import { Button, CollapsibleSection, Panel } from "../design-system/primitives";
import { useM8 } from "../state/M8WorkbenchContext";
import { AlprFrameViewer } from "../components/AlprFrameViewer";
import { PlateComparisonStrip } from "../components/PlateComparisonStrip";
import { RecognitionUncertaintyPanel } from "../components/RecognitionUncertaintyPanel";

export const ProfessionalWorkspace: React.FC = () => {
  const {
    modelsInfo,
    samples,
    media,
    loadSamplePath,
    uploadVideoFile,
    config,
    updateConfig,
    busy,
    runFrameAlpr,
    activeJob,
    runVideoJob,
    cancelVideoJob,
    startFrame,
    setStartFrame,
    endFrame,
    setEndFrame,
    exportFormats,
    setExportFormats,
  } = useM8();

  const running = activeJob && ["queued", "running", "cancelling"].includes(activeJob.status);
  const detModels = modelsInfo.filter((m) => m.task === "plate_detection");
  const ocrModels = modelsInfo.filter((m) => m.task === "plate_ocr");

  const toggleFmt = (f: string) => {
    setExportFormats(exportFormats.includes(f) ? exportFormats.filter((x) => x !== f) : [...exportFormats, f]);
  };

  return (
    <div style={{ display: "grid", gridTemplateColumns: "310px 1fr 370px", gap: 12, flex: 1, minHeight: 0 }}>
      {/* Left Granular Configuration Accordion */}
      <div style={{ display: "flex", flexDirection: "column", gap: 9, overflowY: "auto" }}>
        <Panel title="Media & Burst Range">
          <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
            <div style={{ display: "flex", gap: 6 }}>
              <label className="ds-btn ds-btn--sm ds-btn--secondary" style={{ flex: 1 }}>
                <Upload size={12} /> Upload
                <input type="file" accept=".mp4,.mov,.mkv,.avi" style={{ display: "none" }} onChange={(e) => e.target.files?.[0] && uploadVideoFile(e.target.files[0])} />
              </label>
              <select className="ds-select ds-select--sm" style={{ flex: 2 }} defaultValue="" onChange={(e) => e.target.value && loadSamplePath(e.target.value)}>
                <option value="" disabled>Sample…</option>
                {samples.map((s) => (
                  <option key={s.path} value={s.path}>{s.name}</option>
                ))}
              </select>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 6 }}>
              <div>
                <label style={{ fontSize: 10, color: "var(--text-secondary)" }}>Start f</label>
                <input type="number" className="ds-input ds-input--sm mono" value={startFrame} min={0} onChange={(e) => setStartFrame(Number(e.target.value))} />
              </div>
              <div>
                <label style={{ fontSize: 10, color: "var(--text-secondary)" }}>End f</label>
                <input type="number" className="ds-input ds-input--sm mono" value={endFrame} min={startFrame} onChange={(e) => setEndFrame(Number(e.target.value))} />
              </div>
              <div>
                <label style={{ fontSize: 10, color: "var(--text-secondary)" }}>Stride</label>
                <input type="number" className="ds-input ds-input--sm mono" value={config.sample_stride} min={1} max={30} onChange={(e) => updateConfig({ sample_stride: Math.max(1, Number(e.target.value)) })} />
              </div>
            </div>
          </div>
        </Panel>

        <CollapsibleSection title="Plate Detector & Proposals" meta={config.detector_id} defaultOpen>
          <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
            <select className="ds-select ds-select--sm" value={config.detector_id} onChange={(e) => updateConfig({ detector_id: e.target.value })}>
              {detModels.map((m) => (
                <option key={m.model_id} value={m.model_id}>{m.display_name}</option>
              ))}
              <option value="manual_only">Manual ROI Only</option>
            </select>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
              <select className="ds-select ds-select--sm" value={config.detector_runtime} onChange={(e) => updateConfig({ detector_runtime: e.target.value })}>
                <option value="onnxruntime">ONNX Runtime</option>
                <option value="openvino">OpenVINO</option>
              </select>
              <select className="ds-select ds-select--sm" value={config.device} onChange={(e) => updateConfig({ device: e.target.value })}>
                <option value="cpu">CPU</option>
                <option value="gpu">Intel GPU</option>
              </select>
            </div>
            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
              <input type="checkbox" checked={config.use_m7_vehicle_proposals} onChange={(e) => updateConfig({ use_m7_vehicle_proposals: e.target.checked })} />
              <span>M7 Vehicle-Region Zoom Proposals</span>
            </label>
          </div>
        </CollapsibleSection>

        <CollapsibleSection title="Geometry & Plate Restoration" meta={config.restoration_mode} defaultOpen>
          <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
              <input type="checkbox" checked={config.enable_rectification} onChange={(e) => updateConfig({ enable_rectification: e.target.checked })} />
              <span>Homography Perspective Rectification</span>
            </label>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
              <select className="ds-select ds-select--sm" value={config.rectification_interpolation} onChange={(e) => updateConfig({ rectification_interpolation: e.target.value })}>
                <option value="bilinear">Bilinear</option>
                <option value="bicubic">Bicubic</option>
                <option value="lanczos4">Lanczos4</option>
              </select>
              <select className="ds-select ds-select--sm" value={config.force_layout} onChange={(e) => updateConfig({ force_layout: e.target.value })}>
                <option value="auto">Layout: Auto</option>
                <option value="single_line">Single-Line</option>
                <option value="double_line">Double-Line Split</option>
              </select>
            </div>
            <select className="ds-select ds-select--sm" value={config.restoration_mode} onChange={(e) => updateConfig({ restoration_mode: e.target.value })}>
              <option value="compare_all">Compare All (Orig / Conv / LEAD)</option>
              <option value="conventional">Conventional Evidentiary Only</option>
              <option value="ai_lead">AI Assisted (LEAD Tier)</option>
              <option value="none">No Restoration</option>
            </select>
            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
              <input type="checkbox" checked={config.enable_multiframe_fusion} onChange={(e) => updateConfig({ enable_multiframe_fusion: e.target.checked })} />
              <span>Multi-Frame Huber Alignment & Fusion</span>
            </label>
          </div>
        </CollapsibleSection>

        <CollapsibleSection title="OCR Engines & Uncertainty" meta={config.ocr_engine} defaultOpen>
          <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
            <select className="ds-select ds-select--sm" value={config.ocr_engine} onChange={(e) => updateConfig({ ocr_engine: e.target.value })}>
              {ocrModels.map((m) => (
                <option key={m.model_id} value={m.model_id}>{m.display_name}</option>
              ))}
              <option value="tesseract_classic">Tesseract Classical Baseline</option>
            </select>
            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
              <input type="checkbox" checked={config.use_dual_ocr} onChange={(e) => updateConfig({ use_dual_ocr: e.target.checked })} />
              <span>Dual-Engine Cross-Check (PP-OCRv4 + PARSeq)</span>
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
              <input type="checkbox" checked={config.enable_grammar} onChange={(e) => updateConfig({ enable_grammar: e.target.checked })} />
              <span>Indian RTO + Bharat BH Grammar Assist</span>
            </label>
            <div>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                <span style={{ color: "var(--text-secondary)" }}>Unknown `?` Prob Threshold</span>
                <span className="mono">{config.unknown_char_threshold.toFixed(2)}</span>
              </div>
              <input type="range" min={0.15} max={0.85} step={0.05} value={config.unknown_char_threshold} onChange={(e) => updateConfig({ unknown_char_threshold: Number(e.target.value) })} style={{ width: "100%", accentColor: "var(--accent)" }} />
            </div>
            <div>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                <span style={{ color: "var(--text-secondary)" }}>Temp Calibration (T)</span>
                <span className="mono">{config.temperature_scaling.toFixed(2)}</span>
              </div>
              <input type="range" min={0.7} max={2.5} step={0.05} value={config.temperature_scaling} onChange={(e) => updateConfig({ temperature_scaling: Number(e.target.value) })} style={{ width: "100%", accentColor: "var(--accent)" }} />
            </div>
          </div>
        </CollapsibleSection>

        <CollapsibleSection title="Video Export Formats">
          <div style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
            {(
              [
                ["h264_mp4", "H.264 Annotated MP4"],
                ["h265_mp4", "H.265 HEVC MP4"],
                ["ffv1_mkv", "Lossless FFV1 MKV"],
              ] as const
            ).map(([k, lbl]) => (
              <label key={k} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <input type="checkbox" checked={exportFormats.includes(k)} onChange={() => toggleFmt(k)} />
                <span>{lbl}</span>
              </label>
            ))}
          </div>
        </CollapsibleSection>

        <div style={{ display: "flex", gap: 8 }}>
          <Button variant="secondary" disabled={!media || busy} onClick={runFrameAlpr} style={{ flex: 1 }}>
            <Sparkles size={13} /> Frame
          </Button>
          {!running ? (
            <Button variant="primary" disabled={!media} onClick={runVideoJob} style={{ flex: 2 }}>
              <Play size={13} /> Run Burst
            </Button>
          ) : (
            <Button variant="danger" onClick={cancelVideoJob} style={{ flex: 2 }}>
              <Square size={13} /> Cancel
            </Button>
          )}
        </div>
      </div>

      {/* Center Canvas & 5-Way Comparison */}
      <div style={{ display: "flex", flexDirection: "column", gap: 10, minHeight: 0, overflowY: "auto" }}>
        <AlprFrameViewer />
        <PlateComparisonStrip />
      </div>

      {/* Right Recognition, Margins & Uncertainty */}
      <div style={{ overflowY: "auto" }}>
        <RecognitionUncertaintyPanel />
      </div>
    </div>
  );
};
