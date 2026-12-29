import React, { useMemo, useState } from "react";
import {
  Activity,
  BookOpen,
  Cpu,
  Download,
  Eye,
  EyeOff,
  FileCode2,
  History,
  Lock,
  Search,
  ShieldCheck,
} from "lucide-react";
import { Badge, Button, Panel, SegmentedControl } from "../design-system";
import { ModelManagerPanel } from "../components/shared/ModelManagerPanel";
import { QualityMetricsPanel } from "../components/shared/QualityMetricsPanel";
import { VideoComparisonViewer } from "../components/shared/VideoComparisonViewer";
import { useM5Workbench } from "../state/M5WorkbenchContext";
import { CATEGORIES_LABEL } from "../utils/recipeLogic";

type LabTab = "quality" | "math" | "models" | "integrity" | "manifest" | "history";

export const ForensicLabWorkspace: React.FC = () => {
  const {
    video,
    ops,
    jobs,
    activeJob,
    setActiveJob,
    compareJob,
    setCompareJob,
    openSampleOrPath,
    setRecipe,
    setSelectedStepId,
    openJobManifestModal,
    manifestModal,
    preview,
    setExportDialogOpen,
  } = useM5Workbench();

  const [labTab, setLabTab] = useState<LabTab>("quality");
  const [showDockViewer, setShowDockViewer] = useState(false);
  const [mathFilter, setMathFilter] = useState("");

  const filteredOps = useMemo(() => {
    const q = mathFilter.trim().toLowerCase();
    if (!q) return ops;
    return ops.filter((o) =>
      `${o.display_name} ${o.name} ${o.math_card.algorithm} ${o.math_card.formula} ${o.category}`
        .toLowerCase()
        .includes(q)
    );
  }, [ops, mathFilter]);

  const completedJobs = jobs.filter((j) => j.status === "COMPLETED");
  const inspectJob = activeJob || completedJobs[0] || jobs[0] || null;

  return (
    <div style={{ flex: 1, display: "flex", flexDirection: "column", minHeight: 0, overflowY: "auto", padding: 14, gap: 14 }}>
      {/* Forensic Lab Header Bar */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
          flexWrap: "wrap",
          background: "var(--bg-sidebar)",
          border: "1px solid var(--border-subtle)",
          borderRadius: "var(--radius-lg)",
          padding: "8px 12px",
        }}
      >
        <SegmentedControl<LabTab>
          ariaLabel="Forensic Lab Workspace Sections"
          value={labTab}
          onChange={setLabTab}
          options={[
            { value: "quality", label: "Quality & Histograms", icon: <Activity size={12} /> },
            { value: "math", label: `Math & Model Cards (${ops.length})`, icon: <BookOpen size={12} /> },
            { value: "models", label: "AI Models & Engine", icon: <Cpu size={12} /> },
            { value: "integrity", label: "Source Integrity & Ledger", icon: <Lock size={12} /> },
            { value: "manifest", label: "Provenance Manifest", icon: <FileCode2 size={12} /> },
            { value: "history", label: `Job History (${jobs.length})`, icon: <History size={12} /> },
          ]}
        />

        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <Button size="sm" onClick={() => setShowDockViewer((v) => !v)}>
            {showDockViewer ? <EyeOff size={13} /> : <Eye size={13} />}
            <span>{showDockViewer ? "Hide Reference Viewer" : "Show Reference Viewer"}</span>
          </Button>
          <Button size="sm" variant="primary" onClick={() => setExportDialogOpen(true)}>
            <Download size={13} />
            <span>Export Bundle</span>
          </Button>
        </div>
      </div>

      {/* Optional Dockable Comparison Viewport inside Forensic Lab */}
      {showDockViewer && <VideoComparisonViewer />}

      {/* Tab 1: Quantitative Metrics & 256-Bin Histograms */}
      {labTab === "quality" && <QualityMetricsPanel />}

      {/* Tab 2: Mathematical Formulation & Model Cards for all 44 Operations */}
      {labTab === "math" && (
        <Panel
          title={`Registered Photometric Operation Cards (${filteredOps.length} / ${ops.length})`}
          actions={
            <div style={{ position: "relative", width: 260 }}>
              <Search size={13} color="var(--text-muted)" style={{ position: "absolute", left: 9, top: 8 }} />
              <input
                className="ds-input ds-input--sm"
                style={{ paddingLeft: 28 }}
                placeholder="Filter formula, algorithm, or name..."
                value={mathFilter}
                onChange={(e) => setMathFilter(e.target.value)}
              />
            </div>
          }
        >
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: 10 }}>
            {filteredOps.map((op) => (
              <div
                key={op.name}
                style={{
                  background: "var(--bg-sidebar)",
                  border: "1px solid var(--border-subtle)",
                  borderRadius: "var(--radius-md)",
                  padding: 12,
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                }}
              >
                <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: 8 }}>
                  <div>
                    <div style={{ fontSize: 13, fontWeight: 600 }}>{op.display_name}</div>
                    <div className="mono" style={{ fontSize: 10, color: "var(--text-muted)" }}>
                      {CATEGORIES_LABEL[op.category] || op.category} · {op.name} v{op.version}
                    </div>
                  </div>
                  <div style={{ display: "flex", gap: 4 }}>
                    <Badge tone={op.default_tier === "lead" ? "warning" : "success"}>
                      {op.default_tier.toUpperCase()}
                    </Badge>
                    <Badge mono>{op.determinism_class}</Badge>
                  </div>
                </div>

                <div style={{ fontSize: 12, color: "var(--text-primary)" }}>{op.math_card.algorithm}</div>
                <div
                  className="mono"
                  style={{
                    fontSize: 11,
                    color: "#C7D7E8",
                    background: "var(--bg-canvas)",
                    border: "1px solid var(--border-subtle)",
                    borderRadius: "var(--radius-sm)",
                    padding: "6px 8px",
                    overflowX: "auto",
                  }}
                >
                  {op.math_card.formula}
                </div>
                <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>
                  {op.math_card.assumptions}
                </div>
                <div className="mono" style={{ fontSize: 10, color: "var(--text-muted)" }}>
                  Provenance: {op.provenance_class} · Depths: {op.allowed_bit_depths.join("/")} bit
                </div>
              </div>
            ))}
          </div>
        </Panel>
      )}

      {/* Tab 3: AI Models, Weight SHA-256 Verification, Licences & Engine Config */}
      {labTab === "models" && <ModelManagerPanel />}

      {/* Tab 4: Source Immutability, Bit-Depth Integrity & Frame Ledger */}
      {labTab === "integrity" && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(360px, 1fr))", gap: 14 }}>
          <Panel title="Source Evidence Immutability Verification">
            {video ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 12 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <Badge tone="success">
                    <ShieldCheck size={12} />
                    <span>Original Container Read-Only</span>
                  </Badge>
                  {manifestModal?.source_evidence?.source_unmodified !== undefined && (
                    <Badge tone={manifestModal.source_evidence.source_unmodified ? "success" : "error"}>
                      {manifestModal.source_evidence.source_unmodified
                        ? "Pre/Post SHA-256 Parity Verified"
                        : "SHA-256 Mismatch"}
                    </Badge>
                  )}
                </div>
                <table className="ds-table mono">
                  <tbody>
                    <tr>
                      <td style={{ color: "var(--text-secondary)" }}>Source File</td>
                      <td>{video.display_name}</td>
                    </tr>
                    <tr>
                      <td style={{ color: "var(--text-secondary)" }}>SHA-256 Hash</td>
                      <td style={{ wordBreak: "break-all" }}>{video.metadata.sha256}</td>
                    </tr>
                    <tr>
                      <td style={{ color: "var(--text-secondary)" }}>Codec / Bit Depth</td>
                      <td>{video.metadata.codec} · {video.metadata.bit_depth}-bit ({video.metadata.pix_fmt})</td>
                    </tr>
                    <tr>
                      <td style={{ color: "var(--text-secondary)" }}>Dimensions / FPS</td>
                      <td>{video.metadata.width}×{video.metadata.height} @ {video.metadata.fps} fps</td>
                    </tr>
                    <tr>
                      <td style={{ color: "var(--text-secondary)" }}>Browser Proxy</td>
                      <td>{video.proxy_used ? "H.264 viewing proxy active (processing still uses native bits)" : "Native stream"}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            ) : (
              <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                Load video footage to inspect source immutability checksums and container metadata.
              </div>
            )}
          </Panel>

          <Panel title="Per-Frame Forensic Ledger (.jsonl)">
            {inspectJob?.status === "COMPLETED" ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 12 }}>
                <div style={{ color: "var(--text-secondary)" }}>
                  Every processed frame records raw input SHA-256, enhanced frame SHA-256, PTS timestamp, scene ID, cut detection flag, effective tier, and execution timing.
                </div>
                <div className="mono" style={{ background: "var(--bg-sidebar)", padding: 10, borderRadius: "var(--radius-md)", border: "1px solid var(--border-subtle)" }}>
                  <div>Job ID: {inspectJob.job_id}</div>
                  <div>Processed Frames: {inspectJob.progress.frames_done}</div>
                  <div>Source Path: {inspectJob.source_path}</div>
                </div>
                <div style={{ display: "flex", gap: 8 }}>
                  <a className="ds-btn ds-btn--sm ds-btn--secondary" href={`/api/jobs/${inspectJob.job_id}/download/frame_ledger.jsonl`} download>
                    <Download size={12} />
                    <span>Download frame_ledger.jsonl</span>
                  </a>
                  <Button size="sm" onClick={() => setLabTab("manifest")}>
                    <FileCode2 size={12} />
                    <span>Inspect Job Manifest</span>
                  </Button>
                </div>
              </div>
            ) : (
              <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                Complete a Range, Temporal Preview, or Full Video job to inspect and download its frame ledger.
              </div>
            )}
          </Panel>
        </div>
      )}

      {/* Tab 5: Provenance Manifest Viewer */}
      {labTab === "manifest" && (
        <Panel
          title="Provenance Manifest (manifest.json)"
          actions={
            inspectJob?.status === "COMPLETED" && (
              <div style={{ display: "flex", gap: 6 }}>
                <Button size="sm" variant="secondary" onClick={() => openJobManifestModal(inspectJob.job_id)}>
                  <FileCode2 size={12} />
                  <span>Load Manifest ({inspectJob.job_id})</span>
                </Button>
                <a className="ds-btn ds-btn--sm" href={`/api/jobs/${inspectJob.job_id}/download/manifest.json`} download>
                  <Download size={12} />
                  <span>Download JSON</span>
                </a>
              </div>
            )
          }
        >
          {manifestModal ? (
            <pre
              className="mono"
              style={{
                margin: 0,
                padding: 12,
                background: "var(--bg-canvas)",
                border: "1px solid var(--border-subtle)",
                borderRadius: "var(--radius-md)",
                color: "#CBD5E1",
                fontSize: 11,
                maxHeight: 520,
                overflow: "auto",
              }}
            >
              {JSON.stringify(manifestModal, null, 2)}
            </pre>
          ) : (
            <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
              {inspectJob?.status === "COMPLETED"
                ? `Click "Load Manifest (${inspectJob.job_id})" above or select a completed job in Job History.`
                : "No completed video processing job is selected yet."}
            </div>
          )}
        </Panel>
      )}

      {/* Tab 6: Job History & Cross-Run Comparison */}
      {labTab === "history" && (
        <Panel title={`Processing Job History (${jobs.length})`}>
          {jobs.length === 0 ? (
            <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
              No completed or running M5 video processing jobs yet.
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ overflowX: "auto" }}>
                <table className="ds-table">
                  <thead>
                    <tr>
                      <th>Job ID</th>
                      <th>Source Clip</th>
                      <th>Mode</th>
                      <th>Status</th>
                      <th>Tier</th>
                      <th>Performance</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {jobs.map((j) => (
                      <tr key={j.job_id}>
                        <td className="mono">{j.job_id}</td>
                        <td>{j.source_name}</td>
                        <td className="mono">{j.mode}</td>
                        <td>
                          <Badge tone={j.status === "COMPLETED" ? "success" : j.status === "FAILED" ? "error" : "warning"}>
                            {j.status}
                          </Badge>
                        </td>
                        <td>
                          <Badge tone={j.effective_tier === "lead" ? "warning" : "success"}>
                            {j.effective_tier || "—"}
                          </Badge>
                        </td>
                        <td className="mono" style={{ fontSize: 11 }}>
                          {j.progress.frames_done}f · {j.progress.elapsed_sec}s · Peak {j.progress.peak_rss_mb} MB
                        </td>
                        <td>
                          <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                            <Button
                              size="sm"
                              variant="secondary"
                              onClick={async () => {
                                if (!video || video.metadata.path !== j.source_path) {
                                  await openSampleOrPath(j.source_path, false);
                                }
                                setActiveJob(j);
                                setLabTab("quality");
                              }}
                            >
                              Inspect
                            </Button>
                            {j.recipe && (
                              <Button
                                size="sm"
                                onClick={() => {
                                  setRecipe(j.recipe!);
                                  if (j.recipe!.steps[0]) setSelectedStepId(j.recipe!.steps[0].step_id);
                                }}
                              >
                                Load Recipe
                              </Button>
                            )}
                            {j.status === "COMPLETED" && (
                              <Button
                                size="sm"
                                onClick={async () => {
                                  await openJobManifestModal(j.job_id);
                                  setLabTab("manifest");
                                }}
                              >
                                Manifest
                              </Button>
                            )}
                            {j.metrics_comparison && (
                              <Button size="sm" onClick={() => setCompareJob(j)}>
                                Compare
                              </Button>
                            )}
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {compareJob && activeJob && compareJob.metrics_comparison && activeJob.metrics_comparison && (
                <div
                  className="mono"
                  style={{
                    background: "var(--bg-sidebar)",
                    border: "1px solid var(--border-strong)",
                    borderRadius: "var(--radius-md)",
                    padding: 12,
                    fontSize: 12,
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
                    <strong>
                      Run Comparison: {activeJob.job_id} vs {compareJob.job_id}
                    </strong>
                    <Button size="sm" variant="ghost" onClick={() => setCompareJob(null)}>
                      Close Comparison
                    </Button>
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 6 }}>
                    <span style={{ color: "var(--text-secondary)" }}>Delta Metric</span>
                    <span>{activeJob.job_id}</span>
                    <span>{compareJob.job_id}</span>
                    <span style={{ color: "var(--text-secondary)" }}>Luminance Δ</span>
                    <span>{activeJob.metrics_comparison.deltas.luminance_mean_delta}</span>
                    <span>{compareJob.metrics_comparison.deltas.luminance_mean_delta}</span>
                    <span style={{ color: "var(--text-secondary)" }}>RMS Contrast Δ</span>
                    <span>{activeJob.metrics_comparison.deltas.rms_contrast_delta}</span>
                    <span>{compareJob.metrics_comparison.deltas.rms_contrast_delta}</span>
                    <span style={{ color: "var(--text-secondary)" }}>Noise Sigma Δ</span>
                    <span>{activeJob.metrics_comparison.deltas.noise_sigma_delta}</span>
                    <span>{compareJob.metrics_comparison.deltas.noise_sigma_delta}</span>
                  </div>
                </div>
              )}
            </div>
          )}
        </Panel>
      )}
    </div>
  );
};
