import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  CheckCircle2,
  Cpu,
  Download,
  FileCheck2,
  Film,
  FolderOpen,
  History,
  Layers,
  ListChecks,
  Play,
  Plus,
  RefreshCw,
  Shield,
  Sliders,
  Trash2,
  Upload,
  XCircle,
} from 'lucide-react';
import { api } from './api';
import { BlurPsfPanel } from './components/BlurPsfPanel';
import { DualViewerAndLoupe } from './components/DualViewerAndLoupe';
import { ModelManagerPanel } from './components/ModelManagerPanel';
import { MultiframeLabPanel } from './components/MultiframeLabPanel';
import type {
  JobItem,
  ModelSpec,
  OpenMediaResponse,
  OperationSpec,
  PipelineStep,
  PresetItem,
  PreviewResponse,
  ROIBox,
  SampleMediaItem,
} from './types';

type ActiveTab = 'analyzer' | 'blur_psf' | 'multiframe' | 'consistency' | 'models' | 'jobs';
type ExecutionMode =
  | 'frame_preview'
  | 'region_preview'
  | 'temporal_preview'
  | 'range_process'
  | 'full_video'
  | 'multiframe_fusion_selection';

export default function App() {
  const [health, setHealth] = useState<Record<string, unknown> | null>(null);
  const [samples, setSamples] = useState<SampleMediaItem[]>([]);
  const [operations, setOperations] = useState<OperationSpec[]>([]);
  const [categories, setCategories] = useState<Array<{ id: string; label: string }>>([]);
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [models, setModels] = useState<ModelSpec[]>([]);
  const [jobs, setJobs] = useState<JobItem[]>([]);

  // Section A: Footage state
  const [selectedSamplePath, setSelectedSamplePath] = useState('');
  const [customPath, setCustomPath] = useState('');
  const [media, setMedia] = useState<OpenMediaResponse | null>(null);
  const [proxyReady, setProxyReady] = useState(false);
  const [frameIndex, setFrameIndex] = useState(0);
  const [roi, setRoi] = useState<ROIBox | null>(null);

  // Section E & G: Pipeline & SR/Runtime controls
  const [steps, setSteps] = useState<PipelineStep[]>([
    {
      step_id: 'step_1',
      operation: 'qp_adaptive_compression_clean',
      params: { strength: 0.55, qp_hint: 0.0 },
      param_source: 'auto_estimated',
      enabled: true,
    },
    {
      step_id: 'step_2',
      operation: 'edge_aware_sharpen',
      params: { amount: 0.7, edge_threshold: 0.06, detail_sigma: 1.1 },
      param_source: 'operator_set',
      enabled: true,
    },
  ]);
  const [addOpCategory, setAddOpCategory] = useState('all');
  const [addOpName, setAddOpName] = useState('wiener_deblur');
  const [watermarkLead, setWatermarkLead] = useState(true);
  const [applyConsistencyGate, setApplyConsistencyGate] = useState(true);

  // Execution & Results
  const [execMode, setExecMode] = useState<ExecutionMode>('frame_preview');
  const [rangeStart, setRangeStart] = useState(0);
  const [rangeEnd, setRangeEnd] = useState(29);
  const [exportFormats, setExportFormats] = useState<string[]>(['h264_mp4']);
  const [activeTab, setActiveTab] = useState<ActiveTab>('analyzer');

  const [busyPreview, setBusyPreview] = useState(false);
  const [busyAnalyze, setBusyAnalyze] = useState(false);
  const [preview, setPreview] = useState<PreviewResponse | null>(null);
  const [analysis, setAnalysis] = useState<Record<string, any> | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [selectedJobDetail, setSelectedJobDetail] = useState<JobItem | null>(null);
  const [compareJobAId, setCompareJobAId] = useState('');
  const [compareJobBId, setCompareJobBId] = useState('');
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const opMap = useMemo(() => {
    const m: Record<string, OperationSpec> = {};
    operations.forEach((o) => { m[o.name] = o; });
    return m;
  }, [operations]);

  const recipeSummary = useMemo(() => {
    let tier: 'evidentiary' | 'lead' = 'evidentiary';
    let det: 'D0' | 'D1' | 'D2' = 'D0';
    let scale = 1.0;
    for (const s of steps) {
      if (!s.enabled) continue;
      const spec = opMap[s.operation];
      if (!spec) continue;
      if (spec.tier === 'lead') tier = 'lead';
      if (spec.determinism_class === 'D2') det = 'D2';
      else if (spec.determinism_class === 'D1' && det === 'D0') det = 'D1';
      if (spec.is_super_resolution) {
        const sc = Number(s.params.target_scale || s.params.scale_factor || 2);
        scale *= Number.isFinite(sc) ? sc : 2;
      }
    }
    return { tier, det, scale: Number(scale.toFixed(2)) };
  }, [steps, opMap]);

  const refreshCatalogs = async () => {
    try {
      const [h, s, o, m, j] = await Promise.all([
        api.health(),
        api.samples(),
        api.operations(),
        api.models(),
        api.listJobs(),
      ]);
      setHealth(h);
      setSamples(s.samples);
      if (s.samples.length && !selectedSamplePath) {
        setSelectedSamplePath(s.samples[0].path);
      }
      setOperations(o.operations);
      setCategories(o.categories);
      setPresets(o.presets);
      setModels(m.models);
      setJobs(j.jobs);
    } catch (e: any) {
      setErrorBanner(`Initialization error: ${e.message}`);
    }
  };

  useEffect(() => {
    refreshCatalogs();
  }, []);

  // Poll active background job cleanly
  useEffect(() => {
    if (!activeJobId) return;
    const t = setInterval(async () => {
      try {
        const j = await api.getJob(activeJobId);
        setSelectedJobDetail(j);
        const all = await api.listJobs();
        setJobs(all.jobs);
        if (j.status === 'COMPLETED' || j.status === 'CANCELLED' || j.status === 'FAILED') {
          setActiveJobId(null);
        }
      } catch {
        setActiveJobId(null);
      }
    }, 900);
    return () => clearInterval(t);
  }, [activeJobId]);

  const handleOpenPath = async (p: string) => {
    if (!p) return;
    setErrorBanner(null);
    setPreview(null);
    setAnalysis(null);
    setRoi(null);
    setProxyReady(false);
    setFrameIndex(0);
    try {
      const res = await api.openLocal(p);
      setMedia(res);
      setRangeStart(0);
      setRangeEnd(Math.min(Math.max(0, res.metadata.frame_count - 1), 29));
    } catch (e: any) {
      setErrorBanner(e.message);
    }
  };

  const handleUpload = async (ev: React.ChangeEvent<HTMLInputElement>) => {
    const f = ev.target.files?.[0];
    if (!f) return;
    setErrorBanner(null);
    setPreview(null);
    setAnalysis(null);
    setRoi(null);
    setProxyReady(false);
    setFrameIndex(0);
    try {
      const res = await api.uploadFile(f);
      setMedia(res);
    } catch (e: any) {
      setErrorBanner(e.message);
    }
  };

  const handleAnalyze = async (wholeVideo: boolean) => {
    if (!media) return;
    setBusyAnalyze(true);
    setErrorBanner(null);
    try {
      const r = await api.analyze(media.media_id, wholeVideo ? null : frameIndex, true);
      setAnalysis(r);
      setActiveTab('analyzer');
    } catch (e: any) {
      setErrorBanner(e.message);
    } finally {
      setBusyAnalyze(false);
    }
  };

  const handleRunFramePreview = async () => {
    if (!media) return;
    setBusyPreview(true);
    setErrorBanner(null);
    try {
      const res = await api.previewFrame({
        media_id: media.media_id,
        frame_index: frameIndex,
        roi: execMode === 'region_preview' ? roi : roi,
        steps,
        watermark_lead_outputs: watermarkLead,
        apply_consistency_gate: applyConsistencyGate,
      });
      setPreview(res);
    } catch (e: any) {
      setErrorBanner(e.message);
    } finally {
      setBusyPreview(false);
    }
  };

  const handleExecuteMode = async () => {
    if (!media) return;
    if (execMode === 'frame_preview' || execMode === 'region_preview') {
      await handleRunFramePreview();
      return;
    }
    if (execMode === 'multiframe_fusion_selection') {
      setActiveTab('multiframe');
      return;
    }
    setErrorBanner(null);
    try {
      const r = await api.submitJob({
        media_id: media.media_id,
        execution_mode: execMode,
        start_frame: execMode === 'temporal_preview' ? Math.max(0, frameIndex - 4) : rangeStart,
        end_frame: execMode === 'temporal_preview'
          ? Math.min(Math.max(0, media.metadata.frame_count - 1), frameIndex + 10)
          : execMode === 'range_process'
          ? rangeEnd
          : null,
        roi,
        steps,
        export_formats: exportFormats.length ? exportFormats : ['h264_mp4'],
        watermark_lead_outputs: watermarkLead,
      });
      setActiveJobId(r.job_id);
      setActiveTab('jobs');
    } catch (e: any) {
      setErrorBanner(e.message);
    }
  };

  const addOperationStep = (opName: string, customParams?: Record<string, unknown>, pSrc = 'operator_set') => {
    const spec = opMap[opName];
    const defaults: Record<string, unknown> = {};
    if (spec) {
      Object.entries(spec.param_schema).forEach(([k, sch]) => {
        defaults[k] = sch.default;
      });
    }
    setSteps((prev) => [
      ...prev,
      {
        step_id: `step_${Date.now()}_${prev.length + 1}`,
        operation: opName,
        params: { ...defaults, ...(customParams || {}) },
        param_source: pSrc,
        enabled: true,
      },
    ]);
  };

  const applyPreset = (p: PresetItem) => {
    setSteps(
      p.steps.map((s, idx) => ({
        step_id: `preset_${p.preset_id}_${idx + 1}`,
        operation: s.operation,
        params: { ...s.params },
        param_source: s.param_source || 'operator_set',
        enabled: true,
      })),
    );
  };

  const applyKernelToDeconv = (kSpec: {
    blur_type: string;
    kernel_size: number;
    sigma: number;
    defocus_radius: number;
    motion_length: number;
    motion_angle_deg: number;
  }) => {
    const deconvOps = ['wiener_deblur', 'richardson_lucy_deblur', 'defocus_deblur', 'motion_deblur'];
    const targetIdx = steps.findIndex((s) => deconvOps.includes(s.operation));
    if (targetIdx >= 0) {
      setSteps((prev) =>
        prev.map((s, idx) =>
          idx === targetIdx
            ? {
                ...s,
                param_source: 'auto_estimated',
                params: {
                  ...s.params,
                  blur_type: kSpec.blur_type,
                  sigma: kSpec.sigma,
                  defocus_radius: kSpec.defocus_radius,
                  motion_length: kSpec.motion_length,
                  motion_angle_deg: kSpec.motion_angle_deg,
                },
              }
            : s,
        ),
      );
    } else {
      addOperationStep(
        kSpec.blur_type === 'motion' ? 'richardson_lucy_deblur' : 'wiener_deblur',
        {
          blur_type: kSpec.blur_type,
          sigma: kSpec.sigma,
          defocus_radius: kSpec.defocus_radius,
          motion_length: kSpec.motion_length,
          motion_angle_deg: kSpec.motion_angle_deg,
        },
        'auto_estimated',
      );
    }
  };

  const filteredOps = useMemo(
    () => (addOpCategory === 'all' ? operations : operations.filter((o) => o.category === addOpCategory)),
    [operations, addOpCategory],
  );

  const toggleExportFormat = (fk: string) => {
    setExportFormats((prev) => (prev.includes(fk) ? prev.filter((x) => x !== fk) : [...prev, fk]));
  };

  const activeJob = selectedJobDetail || (activeJobId ? jobs.find((j) => j.job_id === activeJobId) || null : null);

  return (
    <div>
      {/* Sticky Top Header */}
      <header className="topbar">
        <div className="brand">
          <Shield size={20} color="#38bdf8" />
          <h1>PS-09 · M6 Detail Restoration Workbench</h1>
          <span className="pill pill-standalone">STANDALONE DEVELOPMENT · PORT 8776</span>
          <span className={`pill ${recipeSummary.tier === 'lead' ? 'pill-lead' : 'pill-evidentiary'}`}>
            {recipeSummary.tier === 'lead' ? 'TIER: LEAD (NON-EVIDENTIARY)' : 'TIER: EVIDENTIARY'} · {recipeSummary.det}
          </span>
          <span className="pill pill-standalone">Scale: {recipeSummary.scale}x</span>
        </div>

        <div className="row mono">
          <span className="muted">
            Ops: {operations.length} · AI Models: {models.length} ·{' '}
            {health ? `CPU Threads: ${(health.device_capabilities as any)?.cpu_count || '--'} · ORT/OV Ready` : 'Connecting...'}
          </span>
          <button onClick={refreshCatalogs}><RefreshCw size={12} /> Sync</button>
        </div>
      </header>

      {recipeSummary.tier === 'lead' && (
        <div className="lead-banner">
          <AlertTriangle size={15} />
          <strong>LEAD — INVESTIGATIVE NOTICE:</strong> Pipeline contains single-image neural restoration or generative SR.
          Outputs are non-evidentiary leads only and must be checked via Forward Observation Consistency before visual reliance.
        </div>
      )}

      {errorBanner && (
        <div style={{ margin: '10px 18px 0', padding: '8px 12px', background: '#450a0a', border: '1px solid #dc2626', borderRadius: 8, color: '#fecaca', display: 'flex', justifyContent: 'space-between' }}>
          <span><strong>Error:</strong> {errorBanner}</span>
          <button onClick={() => setErrorBanner(null)} style={{ padding: '1px 7px' }}>Dismiss</button>
        </div>
      )}

      <main className="workbench-grid">
        {/* LEFT COLUMN: Section A Input + Section E Ordered Pipeline + Section G & J Controls */}
        <div>
          {/* Section A: Footage Input */}
          <section className="card">
            <h2><span className="row"><FolderOpen size={14} /> Section A — Footage Input</span></h2>
            <div className="param-field" style={{ marginBottom: 8 }}>
              <label>Discovered H.264 / H.265 / AVI Samples</label>
              <div className="row">
                <select value={selectedSamplePath} onChange={(e) => setSelectedSamplePath(e.target.value)} style={{ flex: 1 }}>
                  {samples.map((s) => (
                    <option key={s.path} value={s.path}>
                      [{s.group}] {s.name} ({(s.size_bytes / 1024).toFixed(0)} KB)
                    </option>
                  ))}
                </select>
                <button className="primary" onClick={() => handleOpenPath(selectedSamplePath)} disabled={!selectedSamplePath}>Load</button>
              </div>
            </div>

            <div className="row" style={{ marginBottom: 8 }}>
              <input
                type="text"
                placeholder="Or enter local MP4/AVI path..."
                value={customPath}
                onChange={(e) => setCustomPath(e.target.value)}
                style={{ flex: 1 }}
              />
              <button onClick={() => handleOpenPath(customPath)} disabled={!customPath}>Open</button>
            </div>

            <div className="row" style={{ justifyContent: 'space-between' }}>
              <label style={{ cursor: 'pointer', display: 'inline-flex', alignItems: 'center', gap: 6, background: '#1e293b', border: '1px solid var(--border)', borderRadius: 6, padding: '5px 10px' }}>
                <Upload size={13} /> Upload MP4/AVI
                <input type="file" accept="video/*" style={{ display: 'none' }} onChange={handleUpload} />
              </label>
              {media && (
                <div className="row">
                  <button disabled={busyAnalyze} onClick={() => handleAnalyze(false)}>Analyze Frame #{frameIndex}</button>
                  <button className="primary" disabled={busyAnalyze} onClick={() => handleAnalyze(true)}>
                    {busyAnalyze ? 'Scanning...' : 'Analyze Clip'}
                  </button>
                </div>
              )}
            </div>

            {media && (
              <div className="mono muted" style={{ marginTop: 8, paddingTop: 8, borderTop: '1px solid var(--border)', fontSize: 11 }}>
                <div><strong>SHA-256:</strong> {media.metadata.sha256.slice(0, 24)}...</div>
                <div>
                  <strong>Format:</strong> {media.metadata.width}x{media.metadata.height} · {media.metadata.bit_depth}-bit ({media.metadata.pix_fmt}) · {media.metadata.frame_count} frames · {media.metadata.duration_sec}s
                </div>
                {media.high_bit_depth_notice && (
                  <div style={{ color: '#fcd34d', marginTop: 3 }}>{media.high_bit_depth_notice}</div>
                )}
              </div>
            )}
          </section>

          {/* Section E & G: Ordered Restoration Pipeline */}
          <section className="card">
            <h2>
              <span className="row"><Sliders size={14} /> Sections E & G — Restoration Pipeline ({steps.length})</span>
            </h2>

            <div className="param-field" style={{ marginBottom: 8 }}>
              <label>Quick Preset Recipe</label>
              <select
                value=""
                onChange={(e) => {
                  const found = presets.find((p) => p.preset_id === e.target.value);
                  if (found) applyPreset(found);
                }}
              >
                <option value="">-- Load Forensic / Investigative Preset --</option>
                {presets.map((p) => (
                  <option key={p.preset_id} value={p.preset_id}>
                    [{p.tier.toUpperCase()}] {p.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="row" style={{ marginBottom: 10 }}>
              <select value={addOpCategory} onChange={(e) => setAddOpCategory(e.target.value)} style={{ flex: 1 }}>
                <option value="all">All Categories ({operations.length})</option>
                {categories.map((c) => (
                  <option key={c.id} value={c.id}>{c.label}</option>
                ))}
              </select>
              <select value={addOpName} onChange={(e) => setAddOpName(e.target.value)} style={{ flex: 1 }}>
                {filteredOps.map((o) => (
                  <option key={o.name} value={o.name}>
                    [{o.tier === 'lead' ? 'LEAD' : 'EVID'}] {o.display_name}
                  </option>
                ))}
              </select>
              <button className="primary" onClick={() => addOperationStep(addOpName)}><Plus size={13} /> Add</button>
            </div>

            {steps.map((s, idx) => {
              const spec = opMap[s.operation];
              return (
                <div key={s.step_id} className="step-card" style={{ opacity: s.enabled ? 1 : 0.55 }}>
                  <div className="row" style={{ justifyContent: 'space-between' }}>
                    <div className="row">
                      <input
                        type="checkbox"
                        checked={s.enabled}
w6
                        if (sch.type === 'select') {
                          return (
                            <div key={pk} className="param-field">
                              <label>{sch.label}</label>
                              <select value={String(val)} onChange={(e) => upd(e.target.value)}>
                                {(sch.options || []).map((opt) => (
                                  <option key={opt} value={opt}>{opt}</option>
                                ))}
                              </select>
                            </div>
                          );
                        }
                        if (sch.type === 'bool') {
                          return (
                            <div key={pk} className="param-field" style={{ justifyContent: 'center' }}>
                              <label className="row" style={{ color: 'var(--text)' }}>
                                <input type="checkbox" checked={Boolean(val)} onChange={(e) => upd(e.target.checked)} />
                                {sch.label}
                              </label>
                            </div>
                          );
                        }
                        return (
                          <div key={pk} className="param-field">
                            <label>{sch.label} <span className="mono">{String(val)}</span></label>
                            <input
                              type="range"
                              min={sch.min ?? 0}
                              max={sch.max ?? 1}
                              step={sch.step ?? 0.05}
                              value={Number(val)}
                              onChange={(e) => upd(Number(e.target.value))}
                            />
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })}

            <div className="row" style={{ marginTop: 8, paddingTop: 8, borderTop: '1px solid var(--border)' }}>
              <label className="row" style={{ fontSize: 11.5 }}>
                <input type="checkbox" checked={watermarkLead} onChange={(e) => setWatermarkLead(e.target.checked)} />
                Stamp LEAD Badge Watermark
              </label>
              <label className="row" style={{ fontSize: 11.5 }}>
                <input type="checkbox" checked={applyConsistencyGate} onChange={(e) => setApplyConsistencyGate(e.target.checked)} />
                Forward Observation Check
              </label>
            </div>
          </section>

          {/* Section J: 6 Execution Modes & Export Options */}
          <section className="card">
            <h2><span className="row"><Play size={14} /> Section J — Execution Modes & Exports</span></h2>
            <div className="param-field" style={{ marginBottom: 8 }}>
              <label>Execution Mode</label>
              <select value={execMode} onChange={(e) => setExecMode(e.target.value as ExecutionMode)}>
                <option value="frame_preview">1. Single Frame Preview (Instant Synchronized Dual)</option>
                <option value="region_preview">2. ROI Crop Preview (Plates / Text / Faces)</option>
                <option value="temporal_preview">3. Temporal Clip Preview (15 Frames around Current)</option>
                <option value="range_process">4. Clip Range Export (Custom Frame Span)</option>
                <option value="full_video">5. Full Video Processing (Bounded Memory Streaming)</option>
                <option value="multiframe_fusion_selection">6. Multi-Frame Restoration Lab (Support + Residual + Bootstrap)</option>
              </select>
            </div>

            {execMode === 'range_process' && (
              <div className="param-grid" style={{ marginBottom: 8 }}>
                <div className="param-field">
                  <label>Start Frame</label>
                  <input type="number" min={0} value={rangeStart} onChange={(e) => setRangeStart(Number(e.target.value))} />
                </div>
                <div className="param-field">
                  <label>End Frame</label>
                  <input type="number" min={rangeStart} value={rangeEnd} onChange={(e) => setRangeEnd(Number(e.target.value))} />
                </div>
              </div>
            )}

            {(execMode === 'temporal_preview' || execMode === 'range_process' || execMode === 'full_video') && (
              <div style={{ marginBottom: 10 }}>
                <div className="muted" style={{ fontSize: 11.5, marginBottom: 4 }}>Section M Export Containers:</div>
                <div className="row">
                  {[
                    { id: 'h264_mp4', lbl: 'H.264 MP4' },
                    { id: 'h265_mp4', lbl: 'H.265 MP4 (8/10-bit)' },
                    { id: 'ffv1_mkv', lbl: 'Lossless FFV1 MKV' },
                    { id: 'png_sequence', lbl: 'PNG Sequence' },
                  ].map((f) => (
                    <label key={f.id} className="row" style={{ fontSize: 11.5 }}>
                      <input type="checkbox" checked={exportFormats.includes(f.id)} onChange={() => toggleExportFormat(f.id)} />
                      {f.lbl}
                    </label>
                  ))}
                </div>
              </div>
            )}

            <button className="primary" style={{ width: '100%', justifyContent: 'center', padding: '9px' }} disabled={!media} onClick={handleExecuteMode}>
              <Play size={14} /> Execute ({execMode.replace(/_/g, ' ').toUpperCase()})
            </button>
          </section>
        </div>

        {/* RIGHT COLUMN: Dual Viewer + Pixel Loupe + Multi-Tab Deep Forensic Inspectors */}
        <div>
          <DualViewerAndLoupe
            mediaId={media?.media_id || null}
            meta={media?.metadata || null}
            frameIndex={frameIndex}
            setFrameIndex={setFrameIndex}
            roi={roi}
            setRoi={setRoi}
            preview={preview}
            browserPlayableNative={media?.browser_playable_native ?? true}
            proxyReady={proxyReady}
            onCreateProxy={async () => {
              if (!media) return;
              await api.makeProxy(media.media_id);
              setProxyReady(true);
            }}
            busyPreview={busyPreview}
            onRunFramePreview={handleRunFramePreview}
          />

          {/* Analysis & Lab Tabs */}
          <div className="tabs">
            {[
              { id: 'analyzer', label: 'Section D · Degradation & Recommendations', icon: <ListChecks size={13} /> },
              { id: 'blur_psf', label: 'Section F · Blur & PSF Visualizer', icon: <Activity size={13} /> },
              { id: 'multiframe', label: 'Section H · Multi-Frame Lab', icon: <Layers size={13} /> },
              { id: 'consistency', label: 'Section K · Consistency & Quality', icon: <CheckCircle2 size={13} /> },
              { id: 'models', label: `Section I · AI Models (${models.length})`, icon: <Cpu size={13} /> },
              { id: 'jobs', label: `Sections L/M/N · Jobs & Exports (${jobs.length})`, icon: <History size={13} /> },
            ].map((t) => (
              <button key={t.id} className={`tab-btn ${activeTab === t.id ? 'active' : ''}`} onClick={() => setActiveTab(t.id as ActiveTab)}>
                {t.icon} {t.label}
              </button>
            ))}
          </div>

          {/* Section D: Automatic Degradation Analyzer */}
          {activeTab === 'analyzer' && (
            <div className="card">
              <h3>
                <span className="row"><ListChecks size={14} /> Section D — Detail Degradation Analyzer & Explainable Recommendations</span>
                {analysis?.recommendations?.recommended_steps?.length > 0 && (
                  <button
                    className="primary"
                    onClick={() => {
                      const list = analysis?.recommendations?.recommended_steps || [];
                      const recSteps: PipelineStep[] = list.map((rs: any, idx: number) => ({
                        step_id: rs.step_id || `rec_${idx + 1}`,
                        operation: rs.operation,
                        params: { ...rs.params },
                        param_source: rs.param_source || 'auto_estimated',
                        enabled: true,
                      }));
                      setSteps(recSteps);
                    }}
                  >
                    Load Recommended Pipeline
                  </button>
                )}
              </h3>
              {!analysis ? (
                <div className="muted">Click <strong>Analyze Clip</strong> or <strong>Analyze Frame</strong> in Section A to inspect sharpness, blur model, blocking, ringing, noise & multi-frame shift diversity.</div>
              ) : (
                <div>
                  <div className="metrics-grid" style={{ marginBottom: 12 }}>
                    <div className="stat-tile"><div className="lbl">Blur Severity</div><div className="val">{analysis.summary.blur_severity}</div></div>
                    <div className="stat-tile"><div className="lbl">Blur Indicator</div><div className="val mono">{analysis.summary.dominant_blur_indicator}</div></div>
                    <div className="stat-tile"><div className="lbl">Edge Sharpness</div><div className="val">{analysis.summary.edge_sharpness}</div></div>
                    <div className="stat-tile"><div className="lbl">H.26x Blocking</div><div className="val">{analysis.summary.blocking_index}</div></div>
                    <div className="stat-tile"><div className="lbl">Ringing Halo</div><div className="val">{analysis.summary.ringing_index}</div></div>
                    <div className="stat-tile"><div className="lbl">Mosquito Index</div><div className="val">{analysis.summary.mosquito_index}</div></div>
                    <div className="stat-tile"><div className="lbl">Noise Sigma</div><div className="val">{analysis.summary.noise_sigma}</div></div>
                    <div className="stat-tile"><div className="lbl">MF Shift Diversity</div><div className="val">{analysis.summary.multiframe_shift_diversity}</div></div>
                  </div>
                  <div style={{ marginBottom: 8 }}><strong>Why these operations were recommended:</strong></div>
                  <ul style={{ margin: '0 0 8px 18px', padding: 0 }}>
                    {(analysis.recommendations.reasons || []).map((r: string, i: number) => (
                      <li key={i} style={{ marginBottom: 4 }}>{r}</li>
                    ))}
                  </ul>
                  {(analysis.recommendations.warnings || []).map((w: string, i: number) => (
                    <div key={i} className="pill pill-lead" style={{ marginTop: 4 }}>{w}</div>
                  ))}
                </div>
              )}
            </div>
          )}

          {activeTab === 'blur_psf' && (
            <BlurPsfPanel
              mediaId={media?.media_id || null}
              frameIndex={frameIndex}
              roi={roi}
              onApplyKernelToDeconv={applyKernelToDeconv}
            />
          )}

          {activeTab === 'multiframe' && (
            <MultiframeLabPanel mediaId={media?.media_id || null} frameIndex={frameIndex} roi={roi} />
          )}

          {/* Section K: Consistency & Reference-Gated Quality Panel */}
          {activeTab === 'consistency' && (
            <div className="card">
              <h3><span className="row"><CheckCircle2 size={14} /> Section K — Forward Consistency Check & Quality Verification</span></h3>
              {!preview ? (
                <div className="muted">Restore a frame first to inspect observation residuals, autocorrelation, before/after deltas, and warnings.</div>
              ) : (
                <div>
                  <div className="row" style={{ marginBottom: 10 }}>
                    <span className={`pill ${preview.consistency.verdict === 'CONSISTENT' ? 'pill-ok' : preview.consistency.verdict === 'INSUFFICIENT_INFORMATION' ? 'pill-lead' : 'pill-danger'}`}>
                      Consistency Verdict: {preview.consistency.verdict}
                    </span>
                    <span className="mono muted">Scale: {preview.scale_factor}x · Elapsed: {preview.elapsed_ms} ms</span>
                  </div>

                  <div className="metrics-grid" style={{ marginBottom: 12 }}>
                    <div className="stat-tile"><div className="lbl">Forward Residual RMS</div><div className="val">{preview.consistency.observation_residual_rms}</div></div>
                    <div className="stat-tile"><div className="lbl">Residual Bound (Tol)</div><div className="val">{preview.consistency.residual_tolerance_rms}</div></div>
                    <div className="stat-tile"><div className="lbl">Residual Autocorr</div><div className="val">{preview.consistency.residual_autocorrelation}</div></div>
                    <div className="stat-tile"><div className="lbl">Color Drift</div><div className="val">{preview.consistency.color_drift}</div></div>
                    <div className="stat-tile"><div className="lbl">Sharpness Delta</div><div className="val">{preview.metrics_compare.deltas.edge_sharpness_delta}</div></div>
                    <div className="stat-tile"><div className="lbl">Blocking Delta</div><div className="val">{preview.metrics_compare.deltas.blocking_delta}</div></div>
                  </div>

                  <div className="muted" style={{ fontSize: 11.5, marginBottom: 8 }}>
                    <strong>Reference Gate Note:</strong> {preview.metrics_compare.reference_note}<br />
                    <strong>Ambiguity Notice:</strong> {preview.consistency.ambiguity_note}
                  </div>

                  {preview.warnings.length > 0 && (
                    <div>
                      <strong>Warnings ({preview.warnings.length}):</strong>
                      <div className="row" style={{ marginTop: 6 }}>
                        {preview.warnings.map((w, i) => (
                          <span key={i} className="pill pill-lead">{w}</span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {activeTab === 'models' && (
            <ModelManagerPanel models={models} onRefresh={refreshCatalogs} />
          )}

          {/* Sections L/M/N: Job Progress, Exports, Provenance & History */}
          {activeTab === 'jobs' && (
            <div className="card">
              <h3>
                <span className="row"><FileCheck2 size={14} /> Sections L / M / N — Async Jobs, Multi-Format Exports & Provenance History</span>
                <button onClick={refreshCatalogs}><RefreshCw size={12} /> Refresh</button>
              </h3>

              {activeJob && (
                <div style={{ padding: 10, background: '#0e1726', border: '1px solid var(--border)', borderRadius: 8, marginBottom: 12 }}>
                  <div className="row" style={{ justifyContent: 'space-between', marginBottom: 6 }}>
                    <span className="mono">
                      <strong>Job:</strong> {activeJob.job_id} · <strong>Status:</strong> {activeJob.status} ({activeJob.progress.percent ?? 0}%)
                    </span>
                    {activeJob.status === 'RUNNING' && (
                      <button className="danger-btn" onClick={() => api.cancelJob(activeJob.job_id)}>
                        <XCircle size={13} /> Cancel Job
                      </button>
                    )}
                  </div>
                  <div className="progress-track" style={{ marginBottom: 6 }}>
                    <div className="progress-fill" style={{ width: `${activeJob.progress.percent ?? 0}%` }} />
                  </div>
                  {activeJob.error && <div style={{ color: '#fca5a5' }}>{activeJob.error}</div>}
                  {activeJob.artifacts && activeJob.artifacts.length > 0 && (
                    <div className="row" style={{ marginTop: 8 }}>
                      {activeJob.artifacts.map((a) => {
                        const fn = (a.filename || a.path || '').split(/[\\/]/).pop() || a.path;
                        return (
                          <a
                            key={fn}
                            href={`/api/jobs/${activeJob.job_id}/artifacts/${fn}`}
                            target="_blank"
                            rel="noreferrer"
                            style={{ textDecoration: 'none' }}
                          >
                            <button><Download size={12} /> {fn} ({a.width}x{a.height})</button>
                          </a>
                        );
                      })}
                      <a href={`/api/jobs/${activeJob.job_id}/artifacts/manifest.json`} target="_blank" rel="noreferrer">
                        <button><FileCheck2 size={12} /> manifest.json</button>
                      </a>
                      <a href={`/api/jobs/${activeJob.job_id}/artifacts/frame_ledger.jsonl`} target="_blank" rel="noreferrer">
                        <button>frame_ledger.jsonl</button>
                      </a>
                    </div>
                  )}
                </div>
              )}

              <div style={{ maxHeight: 240, overflowY: 'auto' }}>
                <table className="data-tbl">
                  <thead>
                    <tr>
                      <th>Job ID</th>
                      <th>Mode</th>
                      <th>Tier / Det</th>
                      <th>Scale / Out Size</th>
                      <th>Status</th>
                      <th>Artifacts</th>
                    </tr>
                  </thead>
                  <tbody>
                    {jobs.map((j) => (
                      <tr key={j.job_id} onClick={async () => setSelectedJobDetail(await api.getJob(j.job_id))} style={{ cursor: 'pointer' }}>
                        <td className="mono">{j.job_id}</td>
                        <td className="mono">{j.execution_mode}</td>
                        <td>
                          <span className={`pill ${j.effective_tier === 'lead' ? 'pill-lead' : 'pill-evidentiary'}`} style={{ padding: '1px 6px', fontSize: 10 }}>
                            {j.effective_tier || '--'} · {j.effective_determinism || '--'}
                          </span>
                        </td>
                        <td className="mono">
                          {j.scale_factor ? `${j.scale_factor}x` : '--'}
                          {j.output_dimensions ? ` (${j.output_dimensions.width}x${j.output_dimensions.height})` : ''}
                        </td>
                        <td>{j.status}</td>
                        <td className="mono">{j.artifacts.length} files</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {jobs.length >= 2 && (
                <div style={{ marginTop: 12, paddingTop: 10, borderTop: '1px solid var(--border)' }}>
                  <div className="row" style={{ marginBottom: 8 }}>
                    <strong>Section N — Job History Side-by-Side Compare:</strong>
                    <select value={compareJobAId} onChange={(e) => setCompareJobAId(e.target.value)}>
                      <option value="">-- Select Job A --</option>
                      {jobs.map((j) => <option key={j.job_id} value={j.job_id}>{j.job_id} ({j.execution_mode})</option>)}
                    </select>
                    <select value={compareJobBId} onChange={(e) => setCompareJobBId(e.target.value)}>
                      <option value="">-- Select Job B --</option>
                      {jobs.map((j) => <option key={j.job_id} value={j.job_id}>{j.job_id} ({j.execution_mode})</option>)}
                    </select>
                  </div>
                  {compareJobAId && compareJobBId && (() => {
                    const ja = jobs.find((x) => x.job_id === compareJobAId);
                    const jb = jobs.find((x) => x.job_id === compareJobBId);
                    if (!ja || !jb) return null;
                    const da = (ja.metrics_summary?.deltas || {}) as Record<string, number>;
                    const db = (jb.metrics_summary?.deltas || {}) as Record<string, number>;
                    return (
                      <div className="dual-stage">
                        {[{ lbl: 'Job A', j: ja, d: da }, { lbl: 'Job B', j: jb, d: db }].map(({ lbl, j, d }) => (
                          <div key={lbl} className="stat-tile">
                            <div className="mono"><strong>{lbl}:</strong> {j.job_id}</div>
                            <div className="muted" style={{ fontSize: 11 }}>
                              Tier: {j.effective_tier} · Scale: {j.scale_factor || 1}x · Frames: {j.progress.processed_frames ?? '--'}<br />
                              Sharpness Δ: {d.edge_sharpness_delta ?? '--'} · Blocking Δ: {d.blocking_delta ?? '--'}
                            </div>
                          </div>
                        ))}
                      </div>
                    );
                  })()}
                </div>
              )}
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
