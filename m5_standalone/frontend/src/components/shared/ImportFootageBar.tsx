import React, { useRef, useState } from "react";
import { FolderOpen, Lock, Upload } from "lucide-react";
import { Badge, Button, CollapsibleSection } from "../../design-system";
import { useM5Workbench } from "../../state/M5WorkbenchContext";

function formatBytes(b: number): string {
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / (1024 * 1024)).toFixed(2)} MB`;
}

export const ImportFootageBar: React.FC<{ compact?: boolean }> = ({ compact = false }) => {
  const { samples, video, openSampleOrPath, uploadVideoFile } = useM5Workbench();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [localPath, setLocalPath] = useState("");
  const [dragOver, setDragOver] = useState(false);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          const f = e.dataTransfer.files?.[0];
          if (f) uploadVideoFile(f, true);
        }}
        onClick={() => fileInputRef.current?.click()}
        style={{
          border: `1px dashed ${dragOver ? "var(--accent)" : "var(--border-strong)"}`,
          borderRadius: "var(--radius-md)",
          padding: compact ? "10px 10px" : "14px 12px",
          textAlign: "center",
          cursor: "pointer",
          background: dragOver ? "var(--accent-dim)" : "var(--bg-app)",
          transition: "border-color 0.14s ease, background-color 0.14s ease",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: 8 }}>
          <Upload size={15} color="var(--accent)" />
          <span style={{ fontSize: 13, fontWeight: 500, color: "var(--text-primary)" }}>
            Drop footage or browse file
          </span>
        </div>
        <div style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 3 }}>
          MP4, H.264, H.265/HEVC (8/10-bit), MKV, AVI
        </div>
        <input
          ref={fileInputRef}
          type="file"
          accept="video/mp4,.mp4,.mkv,.avi,.mov"
          style={{ display: "none" }}
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) uploadVideoFile(f, true);
          }}
        />
      </div>

      {samples.length > 0 && (
        <select
          className="ds-select ds-select--sm"
          aria-label="Load Built-In Project Footage"
          defaultValue=""
          onChange={(e) => {
            if (e.target.value) openSampleOrPath(e.target.value, true);
          }}
        >
          <option value="">Select sample CCTV clip ({samples.length} available)...</option>
          {samples.map((s) => (
            <option key={s.path} value={s.path}>
              [{s.group}] {s.name} ({formatBytes(s.size_bytes)})
            </option>
          ))}
        </select>
      )}

      <div style={{ display: "flex", gap: 6 }}>
        <input
          className="ds-input ds-input--sm mono"
          placeholder="Or open local path (Z:\...\clip.mp4)"
          value={localPath}
          onChange={(e) => setLocalPath(e.target.value)}
        />
        <Button size="sm" onClick={() => openSampleOrPath(localPath, true)}>
          <FolderOpen size={13} />
          <span>Open</span>
        </Button>
      </div>

      {video && (
        <CollapsibleSection
          title={
            <span className="mono" style={{ fontSize: 12 }}>
              {video.display_name}
            </span>
          }
          meta={`${video.metadata.width}x${video.metadata.height} · ${video.metadata.frame_count}f`}
          defaultOpen={!compact}
        >
          <div style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 11 }}>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              <Badge tone="success">
                <Lock size={10} />
                Read-Only Evidence
              </Badge>
              {video.proxy_used && <Badge tone="accent">H.264 Proxy Viewing</Badge>}
              {video.metadata.is_vfr_candidate && <Badge tone="warning">VFR Candidate</Badge>}
            </div>
            <div className="mono" style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4, color: "var(--text-secondary)" }}>
              <span>Codec: {video.metadata.codec}</span>
              <span>Depth: {video.metadata.bit_depth}-bit ({video.metadata.pix_fmt})</span>
              <span>Rate: {video.metadata.fps} fps</span>
              <span>Duration: {video.metadata.duration_sec}s</span>
            </div>
            <div className="mono" style={{ color: "var(--text-muted)", wordBreak: "break-all", fontSize: 10 }}>
              SHA-256: {video.metadata.sha256}
            </div>
          </div>
        </CollapsibleSection>
      )}
    </div>
  );
};
