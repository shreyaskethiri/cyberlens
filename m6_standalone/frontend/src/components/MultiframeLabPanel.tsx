import React, { useState } from 'react';
import { Layers, Play } from 'lucide-react';
import { api } from '../api';
import type { MultiFrameInspectResponse, ROIBox } from '../types';

interface Props {
  mediaId: string | null;
  frameIndex: number;
  roi: ROIBox | null;
}

export const MultiframeLabPanel: React.FC<Props> = ({ mediaId, frameIndex, roi }) => {
  const [mode, setMode] = useState<'multiframe_sr' | 'multiframe_fusion'>('multiframe_sr');
  const [windowRadius, setWindowRadius] = useState(4);
  const [alignmentMethod, setAlignmentMethod] = useState('phase_correlation');
  const [fusionMethod, setFusionMethod] = useState('robust_huber');
  const [scaleFactor, setScaleFactor] = useState(2);
  const [iterations, setIterations] = useState(12);
  const [tvReg, setTvReg] = useState(0.015);
  const [requireDiversity, setRequireDiversity] = useState(true);
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState<MultiFrameInspectResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const runInspect = async () => {
    if (!mediaId) return;
    setBusy(true);
    setErr(null);
    try {
      const r = await api.multiframeInspect({
        media_id: mediaId,
        frame_index: frameIndex,
        window_radius: windowRadius,
        mode,
        alignment_method: alignmentMethod,
        fusion_method: fusionMethod,
        scale_factor: scaleFactor,
        iterations,
        tv_reg: tvReg,
        require_diversity: requireDiversity,
        roi,
      });
      setRes(r);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="card">
      <h3>
        <span className="row"><Layers size={14} /> Section H — Multi-Frame Restoration & Subpixel MAP SR Lab (Evidentiary)</span>
        <button className="primary" disabled={!mediaId || busy} onClick={runInspect}>
          <Play size={13} /> {busy ? 'Inspecting Window...' : `Inspect Frame #${frameIndex} (±${windowRadius})`}
        </button>
      </h3>

      <div className="param-grid" style={{ marginBottom: 12 }}>
        <div className="param-field">
          <label>Mode</label>
          <select value={mode} onChange={(e) => setMode(e.target.value as any)}>
            <option value="multiframe_sr">Subpixel MAP Super-Resolution (y_k = D*B*M_k*x)</option>
            <option value="multiframe_fusion">Robust Multi-Frame Temporal Fusion (1x)</option>
          </select>
        </div>
        <div className="param-field">
          <label>Alignment Method</label>
          <select value={alignmentMethod} onChange={(e) => setAlignmentMethod(e.target.value)}>
            <option value="phase_correlation">Phase Correlation (Subpixel FFT)</option>
            <option value="ecc_affine">ECC Affine Subpixel</option>
            <option value="feature_homography">ORB + RANSAC Homography</option>
            <option value="farneback_flow">Farneback Dense Optical Flow</option>
            <option value="pre_aligned">Pre-Aligned / Identity</option>
          </select>
        </div>
        <div className="param-field">
          <label>Window Radius <span>±{windowRadius} frames</span></label>
          <input type="range" min={1} max={8} step={1} value={windowRadius} onChange={(e) => setWindowRadius(Number(e.target.value))} />
        </div>
        {mode === 'multiframe_sr' ? (
          <>
            <div className="param-field">
              <label>SR Scale Factor</label>
              <select value={scaleFactor} onChange={(e) => setScaleFactor(Number(e.target.value))}>
                <option value={2}>2x Evidentiary MAP SR</option>
                <option value={3}>3x Evidentiary MAP SR</option>
                <option value={4}>4x Evidentiary MAP SR</option>
              </select>
            </div>
            <div className="param-field">
              <label>IBP/MAP Iterations <span>{iterations}</span></label>
              <input type="range" min={4} max={24} step={2} value={iterations} onChange={(e) => setIterations(Number(e.target.value))} />
            </div>
            <div className="param-field">
              <label>TV Regularization <span>{tvReg}</span></label>
              <input type="range" min={0} max={0.05} step={0.005} value={tvReg} onChange={(e) => setTvReg(Number(e.target.value))} />
            </div>
          </>
        ) : (
          <div className="param-field">
            <label>Robust Fusion Rule</label>
            <select value={fusionMethod} onChange={(e) => setFusionMethod(e.target.value)}>
              <option value="robust_huber">Robust Huber IRLS (Anti-Ghosting)</option>
              <option value="occlusion_aware">Occlusion-Aware Exponential Gate</option>
              <option value="weighted_mean">Weighted Observation Mean</option>
              <option value="median">Pixelwise Temporal Median</option>
            </select>
          </div>
        )}
      </div>

      <div className="row" style={{ marginBottom: 10 }}>
        <label className="row">
          <input type="checkbox" checked={requireDiversity} onChange={(e) => setRequireDiversity(e.target.checked)} />
          Enforce Subpixel Diversity Gate (emits INSUFFICIENT_INFORMATION when zero static diversity / duplicates)
        </label>
      </div>

      {err && <div style={{ color: '#fca5a5', marginBottom: 8 }}>{err}</div>}

      {res && (
        <div>
          <div className="row" style={{ marginBottom: 10 }}>
            <span className={`pill ${res.verdict === 'CONSISTENT' ? 'pill-ok' : res.verdict === 'INSUFFICIENT_INFORMATION' ? 'pill-lead' : 'pill-danger'}`}>
              Verdict: {res.verdict}
            </span>
            {res.warnings.map((w, i) => (
              <span key={i} className="pill pill-lead">{w}</span>
            ))}
          </div>

          <div className="dual-stage" style={{ marginBottom: 10 }}>
            <div className="loupe-box">
              <div className="mono muted">Anchor Observation (Frame #{res.source_frame_index})</div>
              <img src={res.raw_png_b64} className="pixelated" style={{ maxHeight: 220, width: '100%', objectFit: 'contain' }} />
            </div>
            <div className="loupe-box">
              <div className="mono muted">Multi-Frame Output {res.scale_factor ? `(${res.scale_factor}x)` : '(1x)'}</div>
              <img src={res.restored_png_b64} className="pixelated" style={{ maxHeight: 220, width: '100%', objectFit: 'contain' }} />
            </div>
          </div>

          <div className="metrics-grid" style={{ marginBottom: 10 }}>
            <div className="loupe-box">
              <div className="mono muted">Support Count Map</div>
              <img src={res.support_map_png_b64} style={{ maxHeight: 160, width: '100%', objectFit: 'contain' }} />
            </div>
            {res.residual_map_png_b64 && (
              <div className="loupe-box">
                <div className="mono muted">Forward Residual Error Map</div>
                <img src={res.residual_map_png_b64} style={{ maxHeight: 160, width: '100%', objectFit: 'contain' }} />
              </div>
            )}
            {(res.bootstrap_map_png_b64 || res.uncertainty_map_png_b64) && (
              <div className="loupe-box">
                <div className="mono muted">{res.bootstrap_map_png_b64 ? 'Bootstrap Variance Map' : 'Temporal Std Uncertainty'}</div>
                <img src={res.bootstrap_map_png_b64 || res.uncertainty_map_png_b64!} style={{ maxHeight: 160, width: '100%', objectFit: 'contain' }} />
              </div>
            )}
          </div>

          <div style={{ maxHeight: 220, overflowY: 'auto', border: '1px solid var(--border)', borderRadius: 6 }}>
            <table className="data-tbl">
              <thead>
                <tr>
                  <th>Frame #</th>
                  <th>Status</th>
                  <th>Registration</th>
                  <th>Shift (dx, dy)</th>
                  <th>Residual</th>
                  <th>Sharpness</th>
                  <th>Weight</th>
                  <th>Reason / Note</th>
                </tr>
              </thead>
              <tbody>
                {res.contributors.map((c) => (
                  <tr key={c.frame_index}>
                    <td className="mono">#{c.frame_index}</td>
                    <td>
                      <span className={`pill ${c.accepted ? 'pill-ok' : 'pill-danger'}`} style={{ padding: '1px 6px', fontSize: 10 }}>
                        {c.accepted ? 'ACCEPTED' : 'REJECTED'}
                      </span>
                    </td>
                    <td className="mono">{c.registration_method}</td>
                    <td className="mono">({c.subpixel_shift_xy[0].toFixed(2)}, {c.subpixel_shift_xy[1].toFixed(2)})</td>
                    <td className="mono">{Number(c.registration_residual ?? c.alignment_residual ?? 0).toFixed(4)}</td>
                    <td className="mono">{Number(c.sharpness_score ?? 0).toFixed(1)}</td>
                    <td className="mono">{Number(c.fusion_weight ?? 0).toFixed(3)}</td>
                    <td className="muted" style={{ fontSize: 11 }}>{c.rejection_reason || '--'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
