import React, { useState } from "react";
import { RefreshCw, ShieldCheck } from "lucide-react";
import { api } from "../../api";
import { Badge, Button, Panel } from "../../design-system";
import { useM5Workbench } from "../../state/M5WorkbenchContext";
import { getSupportedDevicesForRuntime } from "../../utils/recipeLogic";

function formatBytes(b: number): string {
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / (1024 * 1024)).toFixed(2)} MB`;
}

export const ModelManagerPanel: React.FC = () => {
  const {
    models,
    loadedModels,
    health,
    refreshSystem,
    loadModelWithStatus,
    unloadModelWithStatus,
    verifyModelWithStatus,
  } = useM5Workbench();

  const hardware = health?.hardware;
  const [selectedRt, setSelectedRt] = useState<Record<string, string>>({});
  const [selectedDev, setSelectedDev] = useState<Record<string, string>>({});

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Engine Hardware & LRU Configuration */}
      <Panel
        title="Inference Engine & Hardware Configuration"
        actions={
          <Button size="sm" onClick={refreshSystem}>
            <RefreshCw size={12} />
            <span>Refresh Telemetry</span>
          </Button>
        }
      >
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))", gap: 10 }}>
          <div style={{ background: "var(--bg-sidebar)", border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-md)", padding: 10 }}>
            <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Active LRU Residency</div>
            <div className="mono" style={{ fontSize: 15, fontWeight: 600, marginTop: 2 }}>
              {loadedModels.length} / {hardware?.max_loaded_models || 3} Models
            </div>
          </div>

          <div style={{ background: "var(--bg-sidebar)", border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-md)", padding: 10 }}>
            <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Host Process Memory</div>
            <div className="mono" style={{ fontSize: 15, fontWeight: 600, marginTop: 2 }}>
              {hardware?.process_rss_mb ?? "—"} MB RSS
            </div>
          </div>

          <div style={{ background: "var(--bg-sidebar)", border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-md)", padding: 10 }}>
            <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>CPU Worker Threads</div>
            <select
              aria-label="Configured CPU Threads"
              className="ds-select ds-select--sm mono"
              value={hardware?.configured_cpu_threads || 8}
              onChange={async (e) => {
                await api.configureEngine({ cpu_threads: Number(e.target.value) });
                await refreshSystem();
              }}
            >
              {[1, 2, 4, 6, 8, 12, 16].map((n) => (
                <option key={n} value={n}>
                  {n} Threads (Host CPUs: {hardware?.cpu_count || "—"})
                </option>
              ))}
            </select>
          </div>

          <div style={{ background: "var(--bg-sidebar)", border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-md)", padding: 10 }}>
            <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>Max Cached Models (LRU)</div>
            <select
              aria-label="Max Cached Models"
              className="ds-select ds-select--sm mono"
              value={hardware?.max_loaded_models || 3}
              onChange={async (e) => {
                await api.configureEngine({ max_loaded_models: Number(e.target.value) });
                await refreshSystem();
              }}
            >
              {[1, 2, 3, 4, 6].map((n) => (
                <option key={n} value={n}>
                  {n} Models
                </option>
              ))}
            </select>
          </div>
        </div>

        {hardware && (
          <div className="mono" style={{ fontSize: 11, color: "var(--text-secondary)", marginTop: 10, display: "flex", gap: 14, flexWrap: "wrap" }}>
            <span>PyTorch: {hardware.torch_version} ({hardware.cuda_available ? "CUDA Ready" : "CPU"})</span>
            <span>ORT Providers: {(hardware.onnxruntime_providers || []).join(", ")}</span>
            <span>OpenVINO Devices: {(hardware.openvino_devices || []).join(", ")}</span>
          </div>
        )}
      </Panel>

      {/* AI Model Checksums, Licences & Execution Controls */}
      <Panel title={`Registered Neural Restoration Models (${models.length})`}>
        <div style={{ overflowX: "auto" }}>
          <table className="ds-table">
            <thead>
              <tr>
                <th>Model & Limitations</th>
                <th>Licence</th>
                <th>Weight Integrity (SHA-256)</th>
                <th>Runtime & Device</th>
                <th>Cache State</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => {
                const loadedEntry = loadedModels.find((lm) => lm.model_id === m.model_id);
                const rt = selectedRt[m.model_id] || m.recommended_runtime || "onnxruntime";
                const validDevs = getSupportedDevicesForRuntime(rt, hardware);
                const dev = validDevs.includes(selectedDev[m.model_id] || "") ? selectedDev[m.model_id] : "cpu";

                return (
                  <tr key={m.model_id}>
                    <td style={{ maxWidth: 320 }}>
                      <div style={{ fontWeight: 600, fontSize: 13 }}>{m.display_name}</div>
                      <div style={{ fontSize: 11, color: "var(--text-secondary)", marginTop: 2 }}>{m.task_summary}</div>
                      <div style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 4 }}>{m.limitations}</div>
                    </td>

                    <td>
                      <Badge tone={m.commercial_use_allowed ? "success" : "warning"}>
                        {m.license}
                      </Badge>
                    </td>

                    <td className="mono" style={{ fontSize: 11 }}>
                      <div>{formatBytes(m.expected_size_bytes)}</div>
                      <div style={{ color: "var(--text-muted)" }} title={m.expected_sha256}>
                        {m.expected_sha256.slice(0, 16)}…
                      </div>
                      <div style={{ marginTop: 4 }}>
                        <Badge tone={m.verification?.verified ? "success" : "error"}>
                          <ShieldCheck size={10} />
                          <span>{m.verification?.status || "UNVERIFIED"}</span>
                        </Badge>
                      </div>
                    </td>

                    <td>
                      <div style={{ display: "flex", flexDirection: "column", gap: 4, minWidth: 120 }}>
                        <select
                          aria-label={`Runtime for ${m.model_id}`}
                          className="ds-select ds-select--sm mono"
                          value={rt}
                          onChange={(e) => setSelectedRt((prev) => ({ ...prev, [m.model_id]: e.target.value }))}
                        >
                          {m.supported_runtimes.map((r) => (
                            <option key={r} value={r}>
                              {r}
                            </option>
                          ))}
                        </select>
                        <select
                          aria-label={`Device for ${m.model_id}`}
                          className="ds-select ds-select--sm mono"
                          value={dev}
                          onChange={(e) => setSelectedDev((prev) => ({ ...prev, [m.model_id]: e.target.value }))}
                        >
                          {validDevs.filter((d) => d !== "auto").map((d) => (
                            <option key={d} value={d}>
                              {d.toUpperCase()}
                            </option>
                          ))}
                        </select>
                      </div>
                    </td>

                    <td>
                      {loadedEntry ? (
                        <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                          <Badge tone="accent" mono>
                            LOADED ({loadedEntry.runtime} / {loadedEntry.device})
                          </Badge>
                          <span className="mono" style={{ fontSize: 10, color: "var(--text-muted)" }}>
                            Calls: {loadedEntry.call_count}
                          </span>
                        </div>
                      ) : (
                        <Badge>Not Loaded</Badge>
                      )}
                    </td>

                    <td>
                      <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                        <Button size="sm" variant="secondary" onClick={() => loadModelWithStatus(m.model_id, rt, dev)}>
                          Load
                        </Button>
                        {loadedEntry && (
                          <Button size="sm" onClick={() => unloadModelWithStatus(m.model_id)}>
                            Unload
                          </Button>
                        )}
                        <Button size="sm" onClick={() => verifyModelWithStatus(m.model_id)}>
                          Verify Hash
                        </Button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
};
