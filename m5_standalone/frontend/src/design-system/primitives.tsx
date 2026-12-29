import React from "react";
import { ChevronDown, ChevronRight, X } from "lucide-react";

export type ButtonVariant = "default" | "primary" | "secondary" | "success" | "danger" | "ghost";

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: "md" | "sm";
}

export const Button: React.FC<ButtonProps> = ({
  variant = "default",
  size = "md",
  className = "",
  children,
  ...rest
}) => {
  const variantCls = variant === "default" ? "" : `ds-btn--${variant}`;
  const sizeCls = size === "sm" ? "ds-btn--sm" : "";
  return (
    <button className={`ds-btn ${variantCls} ${sizeCls} ${className}`.trim()} {...rest}>
      {children}
    </button>
  );
};

export type BadgeTone = "neutral" | "accent" | "success" | "warning" | "error";

export interface BadgeProps {
  tone?: BadgeTone;
  mono?: boolean;
  title?: string;
  children: React.ReactNode;
  className?: string;
  style?: React.CSSProperties;
}

export const Badge: React.FC<BadgeProps> = ({
  tone = "neutral",
  mono = false,
  title,
  children,
  className = "",
  style,
}) => {
  const toneCls = tone === "neutral" ? "" : `ds-badge--${tone}`;
  return (
    <span className={`ds-badge ${toneCls} ${mono ? "mono" : ""} ${className}`.trim()} title={title} style={style}>
      {children}
    </span>
  );
};

export interface PanelProps {
  title?: React.ReactNode;
  actions?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
  bodyStyle?: React.CSSProperties;
}

export const Panel: React.FC<PanelProps> = ({
  title,
  actions,
  children,
  className = "",
  bodyStyle,
}) => (
  <section className={`ds-panel ${className}`.trim()}>
    {(title || actions) && (
      <div className="ds-panel-header">
        <div className="ds-panel-title">{title}</div>
        {actions && <div style={{ display: "flex", alignItems: "center", gap: 6 }}>{actions}</div>}
      </div>
    )}
    <div className="ds-panel-body" style={bodyStyle}>
      {children}
    </div>
  </section>
);

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
  icon?: React.ReactNode;
  title?: string;
}

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  ariaLabel,
}: {
  options: SegmentedOption<T>[];
  value: T;
  onChange: (next: T) => void;
  ariaLabel?: string;
}) {
  return (
    <div className="ds-segmented" role="tablist" aria-label={ariaLabel}>
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            role="tab"
            aria-selected={active}
            title={opt.title}
            className={`ds-segmented-item ${active ? "is-active" : ""}`}
            onClick={() => onChange(opt.value)}
          >
            {opt.icon}
            <span>{opt.label}</span>
          </button>
        );
      })}
    </div>
  );
}

export const CollapsibleSection: React.FC<{
  title: React.ReactNode;
  meta?: React.ReactNode;
  defaultOpen?: boolean;
  children: React.ReactNode;
}> = ({ title, meta, defaultOpen = false, children }) => {
  const [open, setOpen] = React.useState(defaultOpen);
  return (
    <div style={{ border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-md)", overflow: "hidden" }}>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        style={{
          width: "100%",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 8,
          padding: "8px 10px",
          background: "var(--bg-sidebar)",
          border: "none",
          color: "var(--text-primary)",
          fontFamily: "var(--font-sans)",
          fontSize: 13,
          fontWeight: 500,
          cursor: "pointer",
          textAlign: "left",
        }}
      >
        <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
          {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
          <span>{title}</span>
        </span>
        {meta && <span style={{ fontSize: 11, color: "var(--text-secondary)" }}>{meta}</span>}
      </button>
      {open && <div style={{ padding: "10px 12px", background: "var(--bg-panel)", borderTop: "1px solid var(--border-subtle)" }}>{children}</div>}
    </div>
  );
};

export const Dialog: React.FC<{
  open: boolean;
  onClose: () => void;
  title: React.ReactNode;
  maxWidth?: number;
  children: React.ReactNode;
  footer?: React.ReactNode;
}> = ({ open, onClose, title, maxWidth = 680, children, footer }) => {
  React.useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;
  return (
    <div className="ds-dialog-backdrop" onClick={onClose} role="dialog" aria-modal="true">
      <div className="ds-dialog-surface" style={{ maxWidth }} onClick={(e) => e.stopPropagation()}>
        <div className="ds-panel-header">
          <div className="ds-panel-title">{title}</div>
          <Button size="sm" variant="ghost" onClick={onClose} aria-label="Close dialog">
            <X size={15} />
          </Button>
        </div>
        <div style={{ padding: 16, overflowY: "auto", flex: 1 }}>{children}</div>
        {footer && (
          <div
            style={{
              padding: "10px 16px",
              borderTop: "1px solid var(--border-subtle)",
              background: "var(--bg-sidebar)",
              display: "flex",
              justifyContent: "flex-end",
              gap: 8,
            }}
          >
            {footer}
          </div>
        )}
      </div>
    </div>
  );
};
