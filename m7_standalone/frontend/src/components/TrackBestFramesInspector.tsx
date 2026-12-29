import React from "react";
import { AlertTriangle, CheckCircle2, Clock } from "lucide-react";
import { Badge, Panel } from "../design-system/primitives";
import { useM7 } from "../state/M7WorkbenchContext";

export const TrackBestFramesInspector: React.FC = () => {
  const { tracks, selectedTrackId, setSelectedTrackId, setCurrentFrame } = useM7();
  const selected = tracks.find((t) => t.track_id === selectedTrackId) || tracks[0] || null;

  if (!tracks.length) {
    return (
      <Panel title="Tracks & Best-Frame Crops">
        <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
          Run Video Tracking to view recording-local tracks, observed vs Kalman-predicted counts, and Top-K sharpest crops.
        </div>
      </Panel>
    );
  }

  return (
    <Panel
      title="Local Tracks & Best-Frame Selection"
      actions={<Badge mono>{tracks.length} local tracks</Badge>}
    >
      <div className="ds-callout ds-callout--accent" style={{ marginBottom: 10 }}>
        <span>
          All Track IDs are strictly <strong>recording-local & job-local</strong>. No biometric or cross-camera identity claim is made.
        </span>
      </div>

      {/* Track selector strip */}
      <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 12, maxHeight: 92, overflowY: "auto" }}>
        {tracks.map((tr) => {
          const active = selected?.track_id === tr.track_id;
          return (
            <button
              key={tr.track_id}
              type="button"
              onClick={() => {
                setSelectedTrackId(tr.track_id);
                setCurrentFrame(tr.best_frames[0]?.frame_index ?? tr.start_frame);
              }}
              className={`ds-btn ds-btn--sm ${active ? "ds-btn--primary" : ""}`}
            >
              <span className="mono">#{tr.track_id}</span>
              <span>{tr.class_name}</span>
              <span className="mono" style={{ opacity: 0.78 }}>
                ({tr.observed_count} obs)
              </span>
            </button>
          );
        })}
      </div>

      {selected && (
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
            <Badge tone="success" mono>Observed: {selected.observed_count}</Badge>
            <Badge tone={selected.predicted_count > 0 ? "warning" : "neutral"} mono>
              Predicted-only: {selected.predicted_count}
            </Badge>
            <Badge mono>Frames: {selected.start_frame}–{selected.end_frame}</Badge>
            <Badge mono>Avg Speed: {selected.avg_speed_px_per_frame} px/f</Badge>
            <Badge mono>Mean Score: {selected.mean_raw_score.toFixed(3)}</Badge>
          </div>

          {selected.association_warnings.length > 0 && (
            <div className="ds-callout ds-callout--warning">
              <AlertTriangle size={14} />
              <span>{selected.association_warnings.join(" ")}</span>
            </div>
          )}

          {/* Accepted Top-K Best Frames */}
          <div>
            <div style={{ fontSize: 12, fontWeight: 600, color: "var(--text-primary)", marginBottom: 6 }}>
              Top-K Best Frames ({selected.best_frames.length})
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(126px, 1fr))", gap: 8 }}>
              {selected.best_frames.map((bf) => (
                <div
                  key={`${bf.track_id}_${bf.frame_index}`}
                  onClick={() => setCurrentFrame(bf.frame_index)}
                  style={{
                    background: "var(--bg-app)",
                    border: "1px solid var(--border-subtle)",
                    borderRadius: "var(--radius-md)",
                    padding: 6,
                    cursor: "pointer",
                  }}
                >
                  {bf.crop_b64 && (
                    <img
                      src={bf.crop_b64}
                      alt={`Track ${bf.track_id} f${bf.frame_index}`}
                      style={{ width: "100%", height: 74, objectFit: "contain", background: "#08090A", borderRadius: 4, marginBottom: 5 }}
                    />
                  )}
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }} className="mono">
                    <span>f{bf.frame_index}</span>
                    <span style={{ color: "var(--status-success)" }}>Q {bf.quality.composite_rank_score.toFixed(2)}</span>
                  </div>
                  <div style={{ fontSize: 10, color: "var(--text-muted)" }} className="mono">
                    blur {bf.quality.motion_blur_px.toFixed(1)} · scr {bf.raw_score.toFixed(2)}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Rejected Candidates Audit */}
          {selected.rejected_candidates.length > 0 && (
            <div style={{ fontSize: 11, color: "var(--text-secondary)" }}>
              <strong>Rejected Candidates ({selected.rejected_candidates.length}):</strong>{" "}
              {selected.rejected_candidates.slice(0, 6).map((rc) => (
                <span key={rc.frame_index} className="mono" style={{ marginRight: 8 }}>
                  f{rc.frame_index} [{rc.rejected_reasons.join(", ")}]
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </Panel>
  );
};
