import React, { useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  ChevronDown,
  ChevronRight,
  Crop,
  GripVertical,
  Info,
  Save,
  Trash2,
} from "lucide-react";
import { api } from "../../api";
import { Badge, Button } from "../../design-system";
import { useM5Workbench } from "../../state/M5WorkbenchContext";
import { ParameterControls } from "./ParameterControls";

export const PipelineBuilder: React.FC = () => {
  const {
    presets,
    loadPresetRecipe,
    recipe,
    setRecipe,
    opsByName,
    selectedStepId,
    setSelectedStepId,
    reorderStep,
    toggleStepEnabled,
    removeStep,
    updateStepParam,
    updateStepField,
    resetStepParams,
    setMathModalOp,
    hardware,
    roi,
    refreshSystem,
  } = useM5Workbench() as any;

  const [dragIdx, setDragIdx] = useState<number | null>(null);
  const [presetNameInput, setPresetNameInput] = useState("");
  const [expandedSteps, setExpandedSteps] = useState<Record<string, boolean>>({});

  const toggleExpand = (stepId: string) => {
    setExpandedSteps((prev) => ({ ...prev, [stepId]: !prev[stepId] }));
    setSelectedStepId(stepId);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      {/* Built-in & User Preset Selector */}
      <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
        <select
          className="ds-select ds-select--sm"
          aria-label="Load Forensic Preset"
          defaultValue=""
          onChange={(e) => {
            if (e.target.value) loadPresetRecipe(e.target.value);
          }}
        >
          <option value="">Load Forensic Preset ({presets.length})...</option>
          {presets.map((p: any) => (
            <option key={p.recipe_id} value={p.recipe_id}>
              {p.name} ({p.steps.length} steps)
            </option>
          ))}
        </select>
        <Button size="sm" variant="ghost" onClick={() => setRecipe((r: any) => ({ ...r, steps: [] }))}>
          Clear
        </Button>
      </div>

      {/* Reorderable Step Stack (Drag & Drop + Keyboard Accessible Arrows) */}
      <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
        {recipe.steps.length === 0 && (
          <div
            style={{
              padding: 16,
              textAlign: "center",
              fontSize: 12,
              color: "var(--text-muted)",
              background: "var(--bg-app)",
              border: "1px dashed var(--border-subtle)",
              borderRadius: "var(--radius-md)",
            }}
          >
            Pipeline is empty. Add operations from the Operation Catalog tab or load a preset.
          </div>
        )}

        {recipe.steps.map((step: any, idx: number) => {
          const opMeta = opsByName[step.operation];
          const isSelected = step.step_id === selectedStepId;
          const isOpen = expandedSteps[step.step_id] ?? isSelected;

          return (
            <div
              key={step.step_id}
              draggable
              onDragStart={() => setDragIdx(idx)}
              onDragOver={(e) => e.preventDefault()}
              onDrop={() => {
                if (dragIdx !== null && dragIdx !== idx) {
                  reorderStep(dragIdx, idx);
                }
                setDragIdx(null);
              }}
              onDragEnd={() => setDragIdx(null)}
              style={{
                border: `1px solid ${isSelected ? "var(--accent)" : "var(--border-subtle)"}`,
                borderRadius: "var(--radius-md)",
                background: "var(--bg-panel)",
                opacity: step.enabled ? 1 : 0.6,
                overflow: "hidden",
              }}
            >
              {/* Compact Step Row */}
              <div
                onClick={() => toggleExpand(step.step_id)}
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 6,
                  padding: "7px 8px",
                  cursor: "pointer",
                  background: isSelected ? "var(--bg-elevated)" : "var(--bg-sidebar)",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
                  <GripVertical size={13} color="var(--text-muted)" style={{ flexShrink: 0, cursor: "grab" }} />
                  <input
                    type="checkbox"
                    checked={step.enabled}
                    onClick={(e) => e.stopPropagation()}
                    onChange={(e) => toggleStepEnabled(step.step_id, e.target.checked)}
                    aria-label={`Enable step ${idx + 1}`}
                  />
                  {isOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                  <div style={{ minWidth: 0 }}>
                    <div
                      style={{
                        fontSize: 12,
                        fontWeight: 600,
                        color: "var(--text-primary)",
                        whiteSpace: "nowrap",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                      }}
                    >
                      {idx + 1}. {opMeta?.display_name || step.operation}
                    </div>
                    <div style={{ display: "flex", alignItems: "center", gap: 4, marginTop: 2 }}>
                      <Badge tone={opMeta?.default_tier === "lead" ? "warning" : "success"}>
                        {opMeta?.default_tier === "lead" ? "LEAD" : "EV"}
                      </Badge>
                      <span className="mono" style={{ fontSize: 10, color: "var(--text-muted)" }}>
                        {opMeta?.determinism_class || "D0"}
                      </span>
                      {step.roi && (
                        <Badge tone="accent" mono>
                          Step ROI
                        </Badge>
                      )}
                    </div>
                  </div>
                </div>

                {/* Actions */}
                <div style={{ display: "flex", alignItems: "center", gap: 2, flexShrink: 0 }} onClick={(e) => e.stopPropagation()}>
                  {opMeta && (
                    <Button size="sm" variant="ghost" title="Operation Math / Model Card" onClick={() => setMathModalOp(opMeta)}>
                      <Info size={12} />
                    </Button>
                  )}
                  <Button
                    size="sm"
                    variant="ghost"
                    title="Move Up"
                    disabled={idx === 0}
                    onClick={() => reorderStep(idx, idx - 1)}
                  >
                    <ArrowUp size={12} />
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    title="Move Down"
                    disabled={idx === recipe.steps.length - 1}
                    onClick={() => reorderStep(idx, idx + 1)}
                  >
                    <ArrowDown size={12} />
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    title="Remove Step"
                    onClick={() => removeStep(step.step_id)}
                  >
                    <Trash2 size={12} color="var(--status-error)" />
                  </Button>
                </div>
              </div>

              {/* Collapsible Step Parameters + Step-Level ROI Assignment */}
              {isOpen && opMeta && (
                <div style={{ padding: "10px 12px", borderTop: "1px solid var(--border-subtle)", display: "flex", flexDirection: "column", gap: 10 }}>
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, flexWrap: "wrap" }}>
                    <span style={{ fontSize: 11, color: "var(--text-muted)" }}>
                      Step Scope: {step.roi ? `ROI [${step.roi.join(", ")}]` : "Full Frame"}
                    </span>
                    <div style={{ display: "flex", gap: 4 }}>
                      {roi && (
                        <Button
                          size="sm"
                          variant="secondary"
                          onClick={() => updateStepField(step.step_id, { roi })}
                        >
                          <Crop size={11} />
                          <span>Use Current ROI</span>
                        </Button>
                      )}
                      {step.roi && (
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() => updateStepField(step.step_id, { roi: null })}
                        >
                          <span>Full Frame</span>
                        </Button>
                      )}
                    </div>
                  </div>

                  <ParameterControls
                    step={step}
                    opMeta={opMeta}
                    hardware={hardware}
                    onUpdateParam={(key, val) => updateStepParam(step.step_id, key, val)}
                    onResetDefaults={() => resetStepParams(step.step_id)}
                  />
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Save Custom Preset */}
      <div style={{ display: "flex", gap: 6, paddingTop: 4 }}>
        <input
          className="ds-input ds-input--sm"
          placeholder="Save pipeline as custom preset..."
          value={presetNameInput}
          onChange={(e) => setPresetNameInput(e.target.value)}
        />
        <Button
          size="sm"
          variant="secondary"
          disabled={!presetNameInput.trim() || recipe.steps.length === 0}
          onClick={async () => {
            await api.savePreset({
              ...recipe,
              recipe_id: `custom_${presetNameInput.trim().toLowerCase().replace(/[^a-z0-9]+/g, "_")}`,
              name: presetNameInput.trim(),
            });
            setPresetNameInput("");
            await refreshSystem();
          }}
        >
          <Save size={12} />
          <span>Save</span>
        </Button>
      </div>
    </div>
  );
};
