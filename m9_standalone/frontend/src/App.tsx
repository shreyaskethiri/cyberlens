import React from "react";
import { FlaskConical, Shield, Sliders, Sparkles, X } from "lucide-react";
import { Badge, Button, SegmentedControl } from "./design-system/primitives";
import { ExportDialog } from "./components/ExportDialog";
import { M9WorkbenchProvider, useM9Workbench } from "./state/M9WorkbenchContext";
import { ForensicLabWorkspace } from "./workspaces/ForensicLabWorkspace";
import { ProfessionalWorkspace } from "./workspaces/ProfessionalWorkspace";
import { QuickWorkspace } from "./workspaces/QuickWorkspace";

const M9Shell: React.FC = () => {
  const { workspace, setWorkspace, busy, busyLabel, errorMsg, clearError } = useM9Workbench();

  return (
    <div style={{ minHeight: "100vh", background: "var(--bg-app)", color: "var(--text-primary)", display: "flex", flexDirection: "column" }}>
      <header
        style={{
          padding: "10px 16px",
          background: "var(--bg-sidebar)",
          borderBottom: "1px solid var(--border-subtle)",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 12,
          flexWrap: "wrap",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div
            style={{
              width: 28,
              height: 28,
              borderRadius: "var(--radius-md)",
              background: "var(--bg-elevated)",
              border: "1px solid var(--border-strong)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              color: "var(--accent)",
            }}
          >
            <Shield size={16} />
          </div>
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span style={{ fontWeight: 600, fontSize: 14 }}>PS-09 · M9 Facial Region Restoration</span>
              <Badge tone="neutral" mono>STANDALONE :8779</Badge>
              <Badge tone="success" mono>NO BIOMETRIC RECOGNITION</Badge>
            </div>
            <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>
              Conservative evidentiary restoration by default · Generative AI priors clearly marked LEAD-only
            </div>
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          {busy && (
            <Badge tone="accent" mono>
              {busyLabel || "Processing..."}
            </Badge>
          )}
          <SegmentedControl
            ariaLabel="M9 Workspace Mode"
            value={workspace}
            onChange={setWorkspace}
            options={[
              { value: "quick", label: "Quick Enhance", icon: <Sparkles size={13} /> },
              { value: "professional", label: "Professional", icon: <Sliders size={13} /> },
              { value: "forensic", label: "Forensic Lab", icon: <FlaskConical size={13} /> },
            ]}
          />
        </div>
      </header>

      {errorMsg && (
        <div
          style={{
            margin: "10px 16px 0",
            padding: "8px 12px",
            background: "var(--status-error-dim)",
            border: "1px solid var(--status-error-border)",
            borderRadius: "var(--radius-md)",
            color: "var(--status-error)",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
          }}
        >
          <span>{errorMsg}</span>
          <Button size="sm" variant="ghost" onClick={clearError}>
            <X size={14} />
          </Button>
        </div>
      )}

      <div style={{ padding: 14, flex: 1 }}>
        {workspace === "quick" && <QuickWorkspace />}
        {workspace === "professional" && <ProfessionalWorkspace />}
        {workspace === "forensic" && <ForensicLabWorkspace />}
      </div>

      <ExportDialog />
    </div>
  );
};

export const App: React.FC = () => (
  <M9WorkbenchProvider>
    <M9Shell />
  </M9WorkbenchProvider>
);

export default App;
