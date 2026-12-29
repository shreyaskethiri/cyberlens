import React, { useMemo, useState } from "react";
import { ChevronDown, ChevronRight, Info, Plus, Search } from "lucide-react";
import { Badge, Button } from "../../design-system";
import { useM5Workbench } from "../../state/M5WorkbenchContext";
import { CATEGORIES_LABEL } from "../../utils/recipeLogic";

export const OperationLibrary: React.FC = () => {
  const { ops, addOperationStep, setMathModalOp } = useM5Workbench();
  const [query, setQuery] = useState("");
  const [tierFilter, setTierFilter] = useState<"all" | "evidentiary" | "lead">("all");
  const [openCategories, setOpenCategories] = useState<Record<string, boolean>>({
    brightness_exposure: true,
    contrast: true,
  });

  const filteredGrouped = useMemo(() => {
    const q = query.trim().toLowerCase();
    const grouped: Record<string, typeof ops> = {};
    for (const op of ops) {
      if (tierFilter !== "all" && op.default_tier !== tierFilter) continue;
      if (q) {
        const hay = `${op.display_name} ${op.name} ${op.category} ${op.math_card.algorithm}`.toLowerCase();
        if (!hay.includes(q)) continue;
      }
      if (!grouped[op.category]) grouped[op.category] = [];
      grouped[op.category].push(op);
    }
    return grouped;
  }, [ops, query, tierFilter]);

  const totalMatches = Object.values(filteredGrouped).reduce((sum, list) => sum + list.length, 0);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <div style={{ position: "relative" }}>
        <Search
          size={13}
          color="var(--text-muted)"
          style={{ position: "absolute", left: 9, top: 8, pointerEvents: "none" }}
        />
        <input
          className="ds-input ds-input--sm"
          style={{ paddingLeft: 28 }}
          placeholder={`Search all ${ops.length} operations...`}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </div>

      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
        <div style={{ display: "flex", gap: 4 }}>
          {(["all", "evidentiary", "lead"] as const).map((t) => (
            <Button
              key={t}
              size="sm"
              variant={tierFilter === t ? "secondary" : "ghost"}
              onClick={() => setTierFilter(t)}
            >
              {t === "all" ? "All Tiers" : t === "evidentiary" ? "Evidentiary" : "LEAD AI"}
            </Button>
          ))}
        </div>
        <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
          {totalMatches} shown
        </span>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 6, maxHeight: 420, overflowY: "auto" }}>
        {Object.entries(filteredGrouped).map(([cat, list]) => {
          const isOpen = query.trim().length > 0 || Boolean(openCategories[cat]);
          return (
            <div
              key={cat}
              style={{
                border: "1px solid var(--border-subtle)",
                borderRadius: "var(--radius-md)",
                overflow: "hidden",
              }}
            >
              <button
                type="button"
                onClick={() => setOpenCategories((prev) => ({ ...prev, [cat]: !prev[cat] }))}
                style={{
                  width: "100%",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  padding: "7px 10px",
                  background: "var(--bg-panel)",
                  border: "none",
                  color: "var(--text-primary)",
                  fontSize: 12,
                  fontWeight: 600,
                  cursor: "pointer",
                  fontFamily: "var(--font-sans)",
                }}
              >
                <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  {isOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                  <span>{CATEGORIES_LABEL[cat] || cat}</span>
                </span>
                <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                  {list.length}
                </span>
              </button>

              {isOpen && (
                <div style={{ background: "var(--bg-app)", borderTop: "1px solid var(--border-subtle)" }}>
                  {list.map((op) => (
                    <div
                      key={op.name}
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 8,
                        padding: "6px 10px",
                        borderBottom: "1px solid rgba(52, 58, 64, 0.45)",
                      }}
                    >
                      <div style={{ minWidth: 0 }}>
                        <div style={{ fontSize: 12, fontWeight: 500, color: "var(--text-primary)" }}>
                          {op.display_name}
                        </div>
                        <div style={{ display: "flex", alignItems: "center", gap: 5, marginTop: 2 }}>
                          <Badge tone={op.default_tier === "lead" ? "warning" : "success"}>
                            {op.default_tier === "lead" ? "LEAD" : "EV"}
                          </Badge>
                          <span className="mono" style={{ fontSize: 10, color: "var(--text-muted)" }}>
                            {op.determinism_class}
                          </span>
                          {op.is_temporal && (
                            <span style={{ fontSize: 10, color: "var(--accent)" }}>Temporal</span>
                          )}
                        </div>
                      </div>

                      <div style={{ display: "flex", alignItems: "center", gap: 4, flexShrink: 0 }}>
                        <Button
                          size="sm"
                          variant="ghost"
                          title="Inspect Mathematical Definition / Model Card"
                          onClick={() => setMathModalOp(op)}
                        >
                          <Info size={12} />
                        </Button>
                        <Button size="sm" variant="secondary" onClick={() => addOperationStep(op.name)}>
                          <Plus size={12} />
                          <span>Add</span>
                        </Button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
