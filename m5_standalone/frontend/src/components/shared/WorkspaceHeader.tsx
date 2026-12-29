import React from "react";
import {
  AlertTriangle,
  Download,
  FlaskConical,
  Lock,
  PanelLeftClose,
  PanelLeftOpen,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Sparkles,
} from "lucide-react";
import { Badge, Button, SegmentedControl } from "../../design-system";
import { useM5Workbench } from "../../state/M5WorkbenchContext";
import type { WorkspaceId } from "../../utils/recipeLogic";

export const WorkspaceHeader: React.FC = () => {
  const {
    workspace,
    setWorkspace,
    sidebarCollapsed,
    setSidebarCollapsed,
    video,
    recipe,
    effectiveRecipeStatus,
    preview,
    health,
    setExportDialogOpen,
    resetWorkspace,
    busyMsg,
    modelAutoLoadNotice,
    errorBanner,
    setErrorBanner,
  } = useM5Workbench();

  const workspaceOptions: { value: WorkspaceId; label: string; icon: React.ReactNode; title: string }[] = [
    {
      value: "quick",
      label: "Quick Enhance",
      icon: <Sparkles size={13} />,
      title: "Guided restoration workflow with automatic footage analysis and safe strength controls",
    },
    {
      value: "professional",
      label: "Professional",
      icon: <Sliders size={13} />,
      title: "Full 44-operation catalog, drag-and-drop ordered pipeline, ROI & runtime controls",
    },
    {
      value: "forensic",
      label: "Forensic Lab",
      icon: <FlaskConical size={13} />,
      title: "Quality metrics, histograms, math cards, AI model checksums, frame ledgers & manifests",
    },
  ];

  const isLead = effectiveRecipeStatus.tier === "lead";

  return (
    <>
      <header
        style={{
          height: 50,
          padding: "0 14px",
          background: "var(--bg-sidebar)",
          borderBottom: "1px solid var(--border-subtle)",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
          flexShrink: 0,
        }}
      >
        {/* Left: Collapse Toggle + Identity + Workspace Navigation */}
        <div style={{ display: "flex", alignItems: "center", gap: 12, minWidth: 0 }}>
          {workspace !== "forensic" && (
            <Button
              size="sm"
              variant="ghost"
              onClick={() => setSidebarCollapsed((c) => !c)}
              title={sidebarCollapsed ? "Show control panel" : "Collapse panel for maximum viewport focus"}
              aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            >
              {sidebarCollapsed ? <PanelLeftOpen size={15} /> : <PanelLeftClose size={15} />}
            </Button>
          )}

          <div style={{ display: "flex", alignItems: "baseline", gap: 8, whiteSpace: "nowrap" }}>
            <span style={{ fontWeight: 600, fontSize: 15, color: "var(--text-primary)", letterSpacing: "-0.01em" }}>
              PS-09 · M5 Photometric Restoration
            </span>
          </div>

          <SegmentedControl
            ariaLabel="M5 Workspace Mode"
            value={workspace}
            onChange={setWorkspace}
            options={workspaceOptions}
          />
        </div>

        {/* Right: Persistent Forensic Safeguards + Footage Summary + Export */}
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
          {video && (
            <Badge tone="success" title={`Source SHA-256 unchanged: ${video.metadata.sha256}`}>
              <Lock size={11} />
              <span>Source Immutable</span>
              <span className="mono" style={{ color: "var(--text-secondary)", marginLeft: 2 }}>
                {video.metadata.bit_depth}-bit
              </span>
            </Badge>
          )}

          <Badge
            tone={isLead ? "warning" : "success"}
            title={
              isLead
                ? "LEAD / Investigative Mode: AI neural reconstruction steps active — verify against raw evidence."
                : "Evidentiary Mode: Deterministic photometric math operations only."
            }
          >
            {isLead ? <ShieldAlert size={12} /> : <ShieldCheck size={12} />}
            <span>{isLead ? "LEAD / AI-Assisted" : "Evidentiary"}</span>
            <span className="mono" style={{ opacity: 0.85 }}>
              {effectiveRecipeStatus.determinism}
            </span>
          </Badge>

          {recipe.watermark_lead_outputs && isLead && (
            <Badge tone="warning">Watermark Armed</Badge>
          )}

          {preview?.is_ir_input && <Badge tone="accent">IR Monochrome</Badge>}

          {health?.hardware && (
            <Badge
              mono
              title={`CPU Threads: ${health.hardware.configured_cpu_threads}/${health.hardware.cpu_count} · RAM Avail: ${health.hardware.available_ram_gb} GB`}
            >
              {health.hardware.configured_cpu_threads}T · {health.operation_count} Ops
            </Badge>
          )}

          <Button
            size="sm"
            variant="secondary"
            onClick={() => setExportDialogOpen(true)}
            title="Configure video formats, PNG sequences, reports and forensic manifest downloads"
          >
            <Download size={13} />
            <span>Export</span>
          </Button>

          <Button size="sm" variant="ghost" onClick={resetWorkspace} title="Clear active footage and reset pipeline">
            <RotateCcw size={13} />
          </Button>
        </div>
      </header>

      {/* Restrained Context / Notice Bar */}
      {isLead && (
        <div
          style={{
            padding: "5px 14px",
            background: "var(--status-warning-dim)",
            borderBottom: "1px solid var(--status-warning-border)",
            color: "#E2CA9E",
            fontSize: 12,
            display: "flex",
            alignItems: "center",
            gap: 8,
          }}
        >
          <AlertTriangle size={13} style={{ flexShrink: 0 }} />
          <span>
            <strong>LEAD Tier Notice:</strong> Active pipeline includes neural reconstruction. Output is investigative only — verify details side-by-side with untouched original footage.
          </span>
        </div>
      )}

      {errorBanner && (
        <div
          style={{
            padding: "6px 14px",
            background: "var(--status-error-dim)",
            borderBottom: "1px solid var(--status-error-border)",
            color: "#E5AEAE",
            fontSize: 12,
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 10,
          }}
        >
          <span>{errorBanner}</span>
          <Button size="sm" variant="ghost" onClick={() => setErrorBanner(null)}>
            Dismiss
          </Button>
        </div>
      )}

      {(busyMsg || modelAutoLoadNotice) && (
        <div
          style={{
            padding: "5px 14px",
            background: "var(--accent-dim)",
            borderBottom: "1px solid var(--accent-border)",
            color: "#C7D7E8",
            fontSize: 12,
          }}
        >
          {busyMsg || modelAutoLoadNotice}
        </div>
      )}
    </>
  );
};
