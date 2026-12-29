import React, { useEffect, useState } from 'react';
import { Activity, Sparkles } from 'lucide-react';
import { api } from '../api';
import type { BlurEstimateResponse, PSFResponse, ROIBox } from '../types';

interface Props {
  mediaId: string | null;
  frameIndex: number;
  roi: ROIBox | null;
  onApplyKernelToDeconv: (spec: {
    blur_type: string;
    kernel_size: number;
    sigma: number;
    defocus_radius: number;
    motion_length: number;
    motion_angle_deg: number;
  }) => void;
}

export const BlurPsfPanel: React.FC<Props> = ({ mediaId, frameIndex, roi, onApplyKernelToDeconv }) => {
  const [blurType, setBlurType] = useState('gaussian');
  const [kernelSize, setKernelSize] = useState(7);
  const [sigma, setSigma] = useState(1.6);
  const [defocusRadius, setDefocusRadius] = useState(3.0);
  const [motionLength, setMotionLength] = useState(11.0);
  const [motionAngle, setMotionAngle] = useState(0.0);
  const [searchCons, setSearchCons] = useState(false);
  const [busy, setBusy] = useState(false);
  const [estRes, setEstRes] = useState<BlurEstimateResponse | null>(null);
  const [psfRes, setPsfRes] = useState<PSFResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const refreshPsf = async () => {
    try {
      const r = await api.psfVisualize({
        blur_type: blurType,
        kernel_size: kernelSize,
        sigma,
        defocus_radius: defocusRadius,
        motion_length: motionLength,
        motion_angle_deg: motionAngle,
      });
      setPsfRes(r);
    } catch (e: any) {
      setErr(e.message);
    }
  };

  useEffect(() => {
    refreshPsf();
  }, [blurType, kernelSize, sigma, defocusRadius, motionLength, motionAngle]);

  const handleEstimate = async () => {
    if (!mediaId) return;
    setBusy(true);
    setErr(null);
    try {
      const res = await api.blurEstimate(mediaId, frameIndex, roi, searchCons);
      setEstRes(res);
      const rk = res.blur_analysis.recommended_kernel;
      setBlurType(rk.blur_type || 'gaussian');
      setKernelSize(rk.kernel_size || 7);
      setSigma(rk.sigma || 1.5);
      setDefocusRadius(rk.defocus_radius || 3.0);
      setMotionLength(rk.motion_length || 9.0);
      setMotionAngle(rk.motion_angle_deg || 0.0);
      setPsfRes(res.psf_visualization);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="card">
      <h3>
        <span className="row"><Activity size={14} /> Section F — Blur Estimation & PSF / MTF Visualizer</span>
        <div className="row">
          <label className="row" style={{ fontSize: 11.5 }}>
            <input type="checkbox" checked={searchCons} onChange={(e) => setSearchCons(e.target.checked)} />
            Forward Consistency Kernel Search
          </label>
          <button className="primary" disabled={!mediaId || busy} onClick={handleEstimate}>
            <Sparkles size={13} /> {busy ? 'Estimating...' : `Estimate Frame #${frameIndex}`}
          </button>
        </div>
      </h3>

      {err && <div style={{ color: '#fca5a5', marginBottom: 8 }}>{err}</div>}

      {estRes && (
        <div className="metrics-grid" style={{ marginBottom: 12 }}>
          <div className="stat-tile">
            <div className="lbl">Indicator</div>
            <div className="val mono">{estRes.blur_analysis.dominant_blur_indicator}</div>
          </div>
          <div className="stat-tile">
            <div className="lbl">Blur Severity (0..1)</div>
            <div className="val">{estRes.blur_analysis.blur_severity}</div>
          </div>
          <div className="stat-tile">
            <div className="lbl">Edge-Spread σ (conf)</div>
            <div className="val">
              {estRes.blur_analysis.edge_spread.sigma_est}px ({estRes.blur_analysis.edge_spread.confidence})
            </div>
          </div>
          <div className="stat-tile">
            <div className="lbl">Motion Coherence / Angle</div>
            <div className="val">
              {estRes.blur_analysis.gradient_coherence} · {estRes.blur_analysis.candidate_motion_angle_deg}°
            </div>
          </div>
          <div className="stat-tile">
            <div className="lbl">Laplacian Sharpness</div>
            <div className="val">{estRes.blur_analysis.laplacian_sharpness}</div>
          </div>
        </div>
      )}

      <div className="param-grid" style={{ marginBottom: 12 }}>
        <div className="param-field">
          <label>PSF Model</label>
          <select value={blurType} onChange={(e) => setBlurType(e.target.value)}>
            <option value="gaussian">Gaussian Soft</option>
            <option value="defocus">Defocus Disk (Circular)</option>
            <option value="motion">Linear Motion</option>
          </select>
        </div>
        <div className="param-field">
          <label>Kernel Size <span>{kernelSize}x{kernelSize}</span></label>
          <input type="range" min={3} max={25} step={2} value={kernelSize} onChange={(e) => setKernelSize(Number(e.target.value))} />
        </div>
        {blurType === 'gaussian' || blurType === 'anisotropic' ? (
          <div className="param-field">
            <label>Gaussian Sigma (px) <span>{sigma}</span></label>
            <input type="range" min={0.4} max={5.0} step={0.1} value={sigma} onChange={(e) => setSigma(Number(e.target.value))} />
          </div>
        ) : blurType === 'defocus' ? (
          <div className="param-field">
            <label>Defocus Radius (px) <span>{defocusRadius}</span></label>
            <input type="range" min={1.0} max={10.0} step={0.5} value={defocusRadius} onChange={(e) => setDefocusRadius(Number(e.target.value))} />
          </div>
        ) : (
          <>
            <div className="param-field">
              <label>Motion Length (px) <span>{motionLength}</span></label>
              <input type="range" min={3} max={31} step={1} value={motionLength} onChange={(e) => setMotionLength(Number(e.target.value))} />
            </div>
            <div className="param-field">
              <label>Motion Angle (°) <span>{motionAngle}</span></label>
              <input type="range" min={0} max={179} step={5} value={motionAngle} onChange={(e) => setMotionAngle(Number(e.target.value))} />
            </div>
          </>
        )}
      </div>

      {psfRes && (
        <div className="dual-stage">
          <div className="loupe-box">
            <div className="mono muted" style={{ marginBottom: 4 }}>2D Spatial PSF Kernel ({psfRes.kernel_size[0]}x{psfRes.kernel_size[1]}, sum={psfRes.energy_sum})</div>
            <img src={psfRes.psf_png_b64} className="pixelated" style={{ height: 170, width: '100%', objectFit: 'contain' }} />
          </div>
          <div className="loupe-box">
            <div className="mono muted" style={{ marginBottom: 4 }}>FFT MTF Frequency Spectrum (-6dB cutoff: {psfRes.mtf_half_cutoff_ratio})</div>
            <img src={psfRes.mtf_png_b64} style={{ height: 170, width: '100%', objectFit: 'contain' }} />
          </div>
        </div>
      )}

      <div className="row" style={{ marginTop: 10 }}>
        <button
          className="primary"
          onClick={() =>
            onApplyKernelToDeconv({
              blur_type: blurType,
              kernel_size: kernelSize,
              sigma,
              defocus_radius: defocusRadius,
              motion_length: motionLength,
              motion_angle_deg: motionAngle,
            })
          }
        >
          Apply PSF Kernel to Active Deconvolution Step
        </button>
      </div>
    </div>
  );
};
