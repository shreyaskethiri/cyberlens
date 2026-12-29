import React from "react";
import { RotateCcw } from "lucide-react";
import { Badge, Button } from "../../design-system";
import type { OperationCatalogEntry, PipelineStep } from "../../types";
import {
  getSupportedDevicesForRuntime,
  getSupportedRuntimesForOp,
} from "../../utils/recipeLogic";

interface ParameterControlsProps {
  step: PipelineStep;
  opMeta: OperationCatalogEntry;
  hardware: any;
  onUpdateParam: (key: string, val: any) => void;
  onResetDefaults: () => void;
}

export const ParameterControls: React.FC<ParameterControlsProps> = ({
  step,
  opMeta,
  hardware,
  onUpdateParam,
  onResetDefaults,
}) => {
  const schemaEntries = Object.entries(opMeta.param_schema || {});
  const isAiOp = Boolean(opMeta.param_schema?.runtime);
  const currentRuntime = String(step.params.runtime ?? opMeta.param_schema?.runtime?.default ?? "auto");
  const supportedRuntimes = getSupportedRuntimesForOp(opMeta, hardware);
  const supportedDevices = getSupportedDevicesForRuntime(currentRuntime, hardware);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
        <Badge tone={isAiOp ? "warning" : "neutral"}>
          {isAiOp ? "Neural AI Execution" : "Deterministic CPU Execution"}
        </Badge>
        <Button size="sm" variant="ghost" onClick={onResetDefaults}>
          <RotateCcw size={11} />
          <span>Reset Step Defaults</span>
        </Button>
      </div>

      {step.operator_reason && (
        <div
          style={{
            fontSize: 11,
            color: "var(--text-secondary)",
            background: "var(--bg-app)",
            border: "1px solid var(--border-subtle)",
            borderRadius: "var(--radius-sm)",
            padding: "6px 8px",
          }}
        >
          {step.operator_reason}
        </div>
      )}

      {schemaEntries.map(([key, sc]) => {
        const val = step.params[key] ?? sc.default;

        // Hardware-truthful Runtime & Device selects
        if (key === "runtime") {
          return (
            <div key={key} style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <label style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                {sc.label || "AI Runtime"}
              </label>
              <select
                className="ds-select ds-select--sm mono"
                value={supportedRuntimes.includes(String(val)) ? String(val) : "auto"}
                onChange={(e) => {
                  const nextRt = e.target.value;
                  onUpdateParam("runtime", nextRt);
                  const nextValidDevices = getSupportedDevicesForRuntime(nextRt, hardware);
                  const curDev = String(step.params.device ?? "auto");
                  if (!nextValidDevices.includes(curDev)) {
                    onUpdateParam("device", "auto");
                  }
                }}
              >
                {supportedRuntimes.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt === "auto" ? "Auto (Verified Best)" : opt}
                  </option>
                ))}
              </select>
            </div>
          );
        }

        if (key === "device") {
          return (
            <div key={key} style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
                <span style={{ color: "var(--text-secondary)" }}>{sc.label || "Target Device"}</span>
                <span className="mono" style={{ fontSize: 10, color: "var(--text-muted)" }}>
                  Hardware Filtered
                </span>
              </div>
              <select
                className="ds-select ds-select--sm mono"
                value={supportedDevices.includes(String(val)) ? String(val) : "auto"}
                onChange={(e) => onUpdateParam("device", e.target.value)}
              >
                {supportedDevices.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt.toUpperCase()}
                  </option>
                ))}
              </select>
            </div>
          );
        }

        if (sc.type === "float" || sc.type === "int") {
          return (
            <div key={key} style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
                <span style={{ color: "var(--text-secondary)" }}>{sc.label || key}</span>
                <span className="mono" style={{ fontSize: 11, color: "var(--text-primary)" }}>
                  {String(val)}
                </span>
              </div>
              <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                <input
                  type="range"
                  min={sc.min}
                  max={sc.max}
                  step={sc.step || (sc.type === "int" ? 1 : 0.05)}
                  value={Number(val)}
                  onChange={(e) =>
                    onUpdateParam(
                      key,
                      sc.type === "int" ? parseInt(e.target.value, 10) : parseFloat(e.target.value)
                    )
                  }
                  style={{ flex: 1 }}
                />
                <input
                  type="number"
                  className="ds-input ds-input--sm mono"
                  min={sc.min}
                  max={sc.max}
                  step={sc.step || (sc.type === "int" ? 1 : 0.05)}
                  value={Number(val)}
                  onChange={(e) =>
                    onUpdateParam(
                      key,
                      sc.type === "int"
                        ? parseInt(e.target.value || "0", 10)
                        : parseFloat(e.target.value || "0")
                    )
                  }
                  style={{ width: 68 }}
                />
              </div>
            </div>
          );
        }

        if (sc.type === "select") {
          return (
            <div key={key} style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <label style={{ fontSize: 12, color: "var(--text-secondary)" }}>{sc.label || key}</label>
              <select
                className="ds-select ds-select--sm mono"
                value={String(val)}
                onChange={(e) => onUpdateParam(key, e.target.value)}
              >
                {(sc.options || []).map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            </div>
          );
        }

        return (
          <label
            key={key}
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              fontSize: 12,
              color: "var(--text-secondary)",
              cursor: "pointer",
            }}
          >
            <span>{sc.label || key}</span>
            <input
              type="checkbox"
              checked={Boolean(val)}
              onChange={(e) => onUpdateParam(key, e.target.checked)}
            />
          </label>
        );
      })}
    </div>
  );
};
