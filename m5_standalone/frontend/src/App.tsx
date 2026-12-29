import React from "react";
import { Badge, Dialog, Button } from "./design-system";
import { ExportDialog } from "./components/shared/ExportDialog";
import { WorkspaceHeader } from "./components/shared/WorkspaceHeader";
import { M5WorkbenchProvider, useM5Workbench } from "./state/M5WorkbenchContext";
import { ForensicLabWorkspace } from "./workspaces/ForensicLabWorkspace";
import { ProfessionalWorkspace } from "./workspaces/ProfessionalWorkspace";
import { QuickEnhanceWorkspace } from "./workspaces/QuickEnhanceWorkspace";

const M5Shell: React.FC = () => {
  const { workspace, mathModalOp, setMathModalOp, manifestModal, setManifestModal } = useM5Workbench();

  return (
    <div className="wb-shell">
      <WorkspaceHeader />

      {workspace === "quick" && <QuickEnhanceWorkspace />}
      {workspace === "professional" && <ProfessionalWorkspace />}
      {workspace === "forensic" && <ForensicLabWorkspace />}

      <ExportDialog />

      {/* Operation Math & Model Card Modal */}
      <Dialog
        open={Boolean(mathModalOp)}
        onClose={() => setMathModalOp(null)}
        maxWidth={580}
        title={mathModalOp ? `Operation Card · ${mathModalOp.display_name}` : ""}
        footer={<Button onClick={() => setMathModalOp(null)}>Close</Button>}
      >
        {mathModalOp && (
          <div style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 13 }}>
            <div>
              <strong style={{ color: "var(--text-secondary)", display: "block", fontSize: 11 }}>ALGORITHM</strong>
              <span>{mathModalOp.math_card.algorithm}</span>
            </div>
            <div>
              <strong style={{ color: "var(--text-secondary)", display: "block", fontSize: 11, marginBottom: 4 }}>
                MATHEMATICAL DEFINITION / MODEL
              </strong>
              <div
                className="mono"
                style={{
                  background: "var(--bg-canvas)",
                  border: "1px solid var(--border-subtle)",
                  borderRadius: "var(--radius-sm)",
                  padding: "8px 10px",
                  fontSize: 12,
                  color: "#C7D7E8",
                }}
              >
                {mathModalOp.math_card.formula}
              </div>
            </div>
            <div>
              <strong style={{ color: "var(--text-secondary)", display: "block", fontSize: 11 }}>
                FORENSIC ASSUMPTIONS & LIMITATIONS
              </strong>
              <span style={{ color: "var(--text-secondary)" }}>{mathModalOp.math_card.assumptions}</span>
            </div>
            {mathModalOp.math_card.upstream_repo && (
              <div>
                <strong style={{ color: "var(--text-secondary)", display: "block", fontSize: 11 }}>
                  UPSTREAM REPOSITORY
                </strong>
                <span className="mono" style={{ fontSize: 11 }}>{mathModalOp.math_card.upstream_repo}</span>
              </div>
            )}
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", paddingTop: 4 }}>
              <Badge tone={mathModalOp.default_tier === "lead" ? "warning" : "success"}>
                {mathModalOp.default_tier.toUpperCase()}
              </Badge>
              <Badge mono>{mathModalOp.determinism_class}</Badge>
              <Badge>{mathModalOp.provenance_class}</Badge>
            </div>
          </div>
        )}
      </Dialog>

      {/* Provenance Manifest Modal (accessible quickly from Export dialog or History) */}
      <Dialog
        open={Boolean(manifestModal && workspace !== "forensic")}
        onClose={() => setManifestModal(null)}
        maxWidth={820}
        title={
          manifestModal
            ? `Provenance Manifest · ${manifestModal.job_id} (${manifestModal.authority_mode})`
            : ""
        }
        footer={<Button onClick={() => setManifestModal(null)}>Close</Button>}
      >
        {manifestModal && (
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
              overflow: "auto",
              maxHeight: "64vh",
            }}
          >
            {JSON.stringify(manifestModal, null, 2)}
          </pre>
        )}
      </Dialog>
    </div>
  );
};

export function App() {
  return (
    <M5WorkbenchProvider>
      <M5Shell />
    </M5WorkbenchProvider>
  );
}

export default App;
