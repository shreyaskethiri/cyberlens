import React from "react";
import { AlertCircle, Cpu, Download, Layers, Shield, Sliders, Zap } from "lucide-react";
import { Badge, Button, SegmentedControl } from "./design-system/primitives";
import { M7WorkbenchProvider, useM7 } from "./state/M7WorkbenchContext";
import { QuickWorkspace } from "./workspaces/QuickWorkspace";
import { ProfessionalWorkspace } from "./workspaces/ProfessionalWorkspace";
import { ForensicLabWorkspace } from "./workspaces/ForensicLabWorkspace";
import { ExportDialog } from "./components/ExportDialog";

const M7Shell: React.FC = () => {
  const { mode, setMode, media, modelsInfo, hardware, errorMsg, setErrorMsg, setExportOpen } = useM7();
  const verifiedCount = modelsInfo.filter((m) => m.verification?.verified).length;

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        height: "100vh",
        width: "100vw",
        background: "var(--bg-app)",
        overflow: "hidden",
      }}
    >
      {/* Persistent Top Workbench Header */}
      <header
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
          padding: "8px 16px",
          background: "var(--bg-sidebar)",
          borderBottom: "1px solid var(--border-subtle)",
          flexShrink: 0,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <Badge tone="accent" mono>PS-09 · M7</Badge>
          <span style={{ fontSize: 14, fontWeight: 600, color: "var(--text-primary)" }}>
            Object Detection & Tracking
          </span>
          {media && (
            <Badge mono tone="neutral">
              {media.label} · {media.metadata.codec.toUpperCase()} {media.metadata.width}x{media.metadata.height}
            </Badge>
          )}
        </div>

        <SegmentedControl
          ariaLabel="Workspace Mode"
          value={mode}
          onChange={setMode}
          options={[
            { value: "quick", label: "Quick Detection", icon: <Zap size={13} /> },
            { value: "professional", label: "Professional", icon: <Sliders size={13} /> },
            { value: "forensic", label: "Forensic Lab", icon: <Shield size={13} /> },
          ]}
        />

        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <Badge tone={verifiedCount === modelsInfo.length && verifiedCount > 0 ? "success" : "warning"} mono>
            <Layers size={11} /> Models {verifiedCount}/{modelsInfo.length}
          </Badge>
          {hardware && (
            <Badge mono>
              <Cpu size={11} /> {hardware.openvino_devices?.join("/") || "CPU"}
            </Badge>
          )}
          <Button size="sm" variant="primary" onClick={() => setExportOpen(true)}>
            <Download size={13} /> Export
          </Button>
        </div>
      </header>

      {errorMsg && (
        <div
          className="ds-callout ds-callout--error"
          style={{ margin: "8px 16px 0", justifyContent: "space-between", alignItems: "center" }}
        >
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <AlertCircle size={14} /> {errorMsg}
          </span>
          <Button size="sm" variant="ghost" onClick={() => setErrorMsg(null)}>Dismiss</Button>
        </div>
      )}

      {/* Workspace Body */}
      <main style={{ flex: 1, minHeight: 0, padding: 14, display: "flex", flexDirection: "column" }}>
        {mode === "quick" && <QuickWorkspace />}
        {mode === "professional" && <ProfessionalWorkspace />}
        {mode === "forensic" && <ForensicLabWorkspace />}
      </main>

      <ExportDialog />
    </div>
  );
};

export const App: React.FC = () => (
  <M7WorkbenchProvider>
    <M7Shell />
  </M7WorkbenchProvider>
);

export default App;
