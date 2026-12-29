import React, { useEffect, useMemo, useState } from 'react';
import { Play, RefreshCw, RotateCcw, Search, Sliders, Trash2, ArrowUp, ArrowDown, Plus } from 'lucide-react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { DemoSession, EvidenceItem, InspectorContext } from '../types';
import {
  EmptyStatePanel,
  ErrorRecoveryCard,
  ModelReadinessRow,
  OperationStateCard,
  PageHeader,
} from './FeedbackPrimitives';
import { CollapsibleSection, JsonViewer, PaginationControls, StatTile, StatusBadge } from './ForensicBadges';
import { ForensicMediaViewer } from './ForensicMediaViewer';

interface StageProps {
  activeSession: DemoSession | null;
  activeEvidence: EvidenceItem | null;
  onInspect: (ctx: InspectorContext) => void;
  onNote: (msg: string) => void;
}

type DegradationCategory =
  | 'auto'
  | 'low_light'
  | 'noise'
  | 'fog_haze'
  | 'rain'
  | 'color_contrast'
  | 'exposure';

const CATEGORY_RECIPES: Record<
  DegradationCategory,
  {
    label: string;
    conservative: Array<{ operation: string; params: Record<string, any> }>;
    aiLead: Array<{ operation: string; params: Record<string, any> }>;
    rationale: string;
  }
> = {
  auto: {
    label: 'Automatic Assessment',
    conservative: [
      { operation: 'gamma', params: { gamma: 1.4 } },
      { operation: 'clahe', params: { clip_limit: 2.0, tile_size: 8 } },
    ],
    aiLead: [{ operation: 'ai_lowlight_retinexformer', params: { strength: 0.75 } }],
    rationale: 'Applies balanced brightness and local contrast improvement, or RetinexFormer when AI-assisted mode is chosen.',
  },
  low_light: {
    label: 'Low Light / Dark Footage',
    conservative: [
      { operation: 'exposure_gain', params: { gain: 1.35 } },
      { operation: 'gamma', params: { gamma: 1.5 } },
      { operation: 'clahe', params: { clip_limit: 2.2, tile_size: 8 } },
    ],
    aiLead: [
      { operation: 'nlm_denoise', params: { h: 6.0 } },
      { operation: 'ai_lowlight_retinexformer', params: { strength: 0.8 } },
    ],
    rationale: 'Lifts dark shadow regions while limiting amplification of compression noise.',
  },
  noise: {
    label: 'Reduce Noise / Grain',
    conservative: [
      { operation: 'nlm_denoise', params: { h: 7.5 } },
      { operation: 'clahe', params: { clip_limit: 1.8, tile_size: 8 } },
    ],
    aiLead: [{ operation: 'ai_denoise_scunet', params: { strength: 0.75 } }],
    rationale: 'Suppresses sensor noise before applying subtle contrast normalization.',
  },
  fog_haze: {
    label: 'Fog, Smoke & Haze',
    conservative: [{ operation: 'dehaze_dcp', params: { strength: 0.75 } }],
    aiLead: [{ operation: 'dehaze_dcp', params: { strength: 0.85 } }],
    rationale: 'Recovers scene contrast and distant edges attenuated by atmospheric haze.',
  },
  rain: {
    label: 'Rain Streaks',
    conservative: [{ operation: 'bilateral_filter', params: { d: 7, sigma_color: 45, sigma_space: 45 } }],
    aiLead: [{ operation: 'ai_denoise_scunet', params: { strength: 0.7 } }],
    rationale: 'Reduces rain-streak discontinuities while keeping stationary structure intact.',
  },
  color_contrast: {
    label: 'Color & Contrast Balance',
    conservative: [
      { operation: 'gray_world_wb', params: {} },
      { operation: 'clahe', params: { clip_limit: 2.0, tile_size: 8 } },
    ],
    aiLead: [{ operation: 'clahe', params: { clip_limit: 2.4, tile_size: 8 } }],
    rationale: 'Corrects color cast and stretches compressed midtone contrast.',
  },
  exposure: {
    label: 'Overexposure / Glare Control',
    conservative: [{ operation: 'gamma', params: { gamma: 0.78 } }],
    aiLead: [{ operation: 'ai_lowlight_zerodce_pp', params: { strength: 0.65 } }],
    rationale: 'Compresses blown highlights and balances bright light sources.',
  },
};

export const M5PhotometricView: React.FC<StageProps> = ({ activeSession, activeEvidence, onInspect, onNote }) => {
  const { startJob, finishJob } = useWorkbenchFeedback();
  const [frameIndex, setFrameIndex] = useState(0);
  const [category, setCategory] = useState<DegradationCategory>('auto');
  const [strength, setStrength] = useState<'conservative' | 'balanced' | 'strong'>('balanced');
  const [assistMode, setAssistMode] = useState<'conservative' | 'ai_lead'>('conservative');
  const [customSteps, setCustomSteps] = useState<Array<{ operation: string; params: Record<string, any> }>>(CATEGORY_RECIPES.auto.conservative);
  const [m5Ops, setM5Ops] = useState<any[]>([]);
  const [m5Models, setM5Models] = useState<any[]>([]);
  const [opSearch, setOpSearch] = useState('');
  const [opCatFilter, setOpCatFilter] = useState('all');
  const [selectedOpName, setSelectedOpName] = useState('clahe');
  const [busyMode, setBusyMode] = useState<'analyze' | 'preview' | 'video' | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<any>(null);
  const [preview, setPreview] = useState<any>(null);
  const [videoRes, setVideoRes] = useState<any>(null);

  useEffect(() => {
    workbenchApi.m5m9Capabilities().then((r) => setM5Ops(r.m5_operations || [])).catch(() => {});
    workbenchApi.modelsCatalog(false).then((r) => setM5Models((r.models || []).filter((m: any) => m.module === 'M5'))).catch(() => {});
  }, []);

  const syncRecipeFromSimple = (cat: DegradationCategory, mode: 'conservative' | 'ai_lead', str: 'conservative' | 'balanced' | 'strong') => {
    const base = mode === 'ai_lead' ? CATEGORY_RECIPES[cat].aiLead : CATEGORY_RECIPES[cat].conservative;
    const factor = str === 'conservative' ? 0.78 : str === 'strong' ? 1.25 : 1.0;
    const scaled = base.map((st) => {
      const nextParams: Record<string, any> = {};
      Object.entries(st.params).forEach(([k, v]) => {
        if (typeof v === 'number') {
          if (k === 'tile_size' || k === 'd') nextParams[k] = v;
          else nextParams[k] = Number((v * factor).toFixed(2));
        } else {
          nextParams[k] = v;
        }
      });
      return { operation: st.operation, params: nextParams };
    });
    setCustomSteps(scaled);
  };

  const handleCategoryChange = (cat: DegradationCategory) => {
    setCategory(cat);
    syncRecipeFromSimple(cat, assistMode, strength);
  };

  const handleAssistChange = (mode: 'conservative' | 'ai_lead') => {
    setAssistMode(mode);
    syncRecipeFromSimple(category, mode, strength);
  };

  const handleStrengthChange = (str: 'conservative' | 'balanced' | 'strong') => {
    setStrength(str);
    syncRecipeFromSimple(category, assistMode, str);
  };

  const usesLead = useMemo(() => {
    if (assistMode === 'ai_lead') return true;
    return customSteps.some((st) => {
      const meta = m5Ops.find((o) => o.operation === st.operation || o.name === st.operation);
      return String(meta?.tier || st.operation).toLowerCase().includes('lead') || st.operation.startsWith('ai_');
    });
  }, [assistMode, customSteps, m5Ops]);

  const categories = useMemo(() => {
    const set = new Set<string>();
    m5Ops.forEach((o) => { if (o.category) set.add(o.category); });
    return ['all', ...Array.from(set)];
  }, [m5Ops]);

  const filteredM5Ops = useMemo(() => {
    const q = opSearch.trim().toLowerCase();
    return m5Ops.filter((o) => {
      if (opCatFilter !== 'all' && o.category !== opCatFilter) return false;
      if (!q) return true;
      return (
        String(o.operation || o.name).toLowerCase().includes(q) ||
        String(o.display_name || '').toLowerCase().includes(q) ||
        String(o.description || '').toLowerCase().includes(q)
      );
    });
  }, [m5Ops, opSearch, opCatFilter]);

  const selectedOpMeta = m5Ops.find((o) => (o.operation || o.name) === selectedOpName);

  const handleAnalyze = async () => {
    if (!activeSession || !activeEvidence) return;
    setBusyMode('analyze');
    setError(null);
    const jid = startJob({ module: 'M5', operation: 'Analyze Visibility Issues', stage: 'Sampling luminance, noise & IR status' });
    try {
      const res = await workbenchApi.m5Analyze({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        allow_ai: true,
      });
      setAnalysis(res);
      if (res.recommendations?.steps?.length) {
        setCustomSteps(res.recommendations.steps.map((s: any) => ({ operation: s.operation, params: s.params || {} })));
      }
      finishJob(jid, 'completed');
      onInspect({ title: 'Visibility & Degradation Analysis', subtitle: res.summary?.is_ir_monochrome ? 'IR Monochrome Lock' : 'Color RGB', rawJson: res });
      onNote('Footage visibility analysis completed.');
    } catch (e: any) {
      setError(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusyMode(null);
    }
  };

  const handlePreview = async () => {
    if (!activeSession || !activeEvidence) return;
    setBusyMode('preview');
    setError(null);
    const jid = startJob({ module: 'M5', operation: `Preview Frame #${frameIndex}`, stage: usesLead ? 'Loading AI model & enhancing preview frame' : 'Applying deterministic filter' });
    try {
      const res = await workbenchApi.m5Preview({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        frame_index: frameIndex,
        steps: customSteps,
        allow_lead: usesLead,
        watermark_lead: true,
      });
      setPreview(res);
      finishJob(jid, res.warnings?.length ? 'completed_with_warnings' : 'completed');
      onInspect({
        title: `Visibility Preview Frame #${res.frame_index}`,
        subtitle: res.effective_tier.toUpperCase(),
        warnings: res.warnings,
        rawJson: res,
      });
      onNote(`Preview ready for Frame #${res.frame_index}.`);
    } catch (e: any) {
      setError(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusyMode(null);
    }
  };

  const handleProcessVideo = async () => {
    if (!activeSession || !activeEvidence) return;
    setBusyMode('video');
    setError(null);
    const jid = startJob({ module: 'M5', operation: 'Improve Visibility (Full Video)', stage: usesLead ? 'Loading model weights & processing all frames' : 'Applying photometric recipe to all frames', framesTotal: activeEvidence.nb_frames });
    try {
      const res = await workbenchApi.m5Video({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        start_frame: 0,
        end_frame: null,
        steps: customSteps,
        allow_lead: usesLead,
        watermark_lead: true,
      });
      setVideoRes(res);
      finishJob(jid, res.warnings?.length ? 'completed_with_warnings' : 'completed', {
        framesDone: res.frames_processed,
        framesTotal: res.frames_processed,
      });
      onInspect({
        title: `Improve Visibility (${res.frames_processed} frames)`,
        subtitle: res.effective_tier.toUpperCase(),
        warnings: res.warnings,
        rawJson: res,
      });
      onNote(`Visibility enhancement completed (${res.frames_processed} frames).`);
    } catch (e: any) {
      setError(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusyMode(null);
    }
  };

  if (!activeSession || !activeEvidence) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
        <PageHeader title="Improve Visibility (M5)" description="Adjust dark footage, noise, fog, glare, and IR monochrome frames cleanly." />
        <EmptyStatePanel
          kind="no_footage"
          title="No footage loaded"
          description="Import a video in Load & Review Footage before running visibility analysis or enhancement."
        />
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="Improve Visibility (M5)"
        description="Automatically assess footage lighting and noise, preview any frame, and export a visibility-enhanced MP4 across all frames."
        classification={usesLead ? 'LEAD AI Watermarked' : 'Evidentiary (Conservative)'}
        classificationTone={usesLead ? 'amber' : 'green'}
        actions={
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button type="button" className="btn" disabled={Boolean(busyMode)} onClick={handleAnalyze}>
              <RefreshCw size={14} aria-hidden="true" /> Analyze Footage
            </button>
            <button type="button" className="btn" disabled={Boolean(busyMode)} onClick={handlePreview}>
              <Play size={14} aria-hidden="true" /> Preview Frame #{frameIndex}
            </button>
            <button type="button" className="btn btn-primary" disabled={Boolean(busyMode)} onClick={handleProcessVideo}>
              <Play size={15} aria-hidden="true" /> Improve Full Video (MP4)
            </button>
          </div>
        }
      />

      {/* Level 1: Task-Oriented Essential Controls */}
      <div className="panel" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 14 }}>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 12 }}>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 13.5 }}>
            <span style={{ color: 'var(--text-secondary)' }}>1. Issue to Correct</span>
            <select className="input" value={category} onChange={(e) => handleCategoryChange(e.target.value as DegradationCategory)}>
              {Object.entries(CATEGORY_RECIPES).map(([id, cfg]) => (
                <option key={id} value={id}>{cfg.label}</option>
              ))}
            </select>
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 13.5 }}>
            <span style={{ color: 'var(--text-secondary)' }}>2. Method Mode</span>
            <select className="input" value={assistMode} onChange={(e) => handleAssistChange(e.target.value as any)}>
              <option value="conservative">Conservative DSP (Evidentiary)</option>
              <option value="ai_lead">AI-Assisted Neural (LEAD Watermarked)</option>
            </select>
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 13.5 }}>
            <span style={{ color: 'var(--text-secondary)' }}>3. Enhancement Strength</span>
            <select className="input" value={strength} onChange={(e) => handleStrengthChange(e.target.value as any)}>
              <option value="conservative">Subtle (Conservative)</option>
              <option value="balanced">Balanced (Recommended)</option>
              <option value="strong">Strong</option>
            </select>
          </label>
        </div>

        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, paddingTop: 6, borderTop: '1px solid var(--border-subtle)' }}>
          <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>{CATEGORY_RECIPES[category].rationale}</span>
          <span className="mono" style={{ color: 'var(--text-primary)' }}>
            Active Recipe: {customSteps.map((s) => s.operation).join(' → ')}
          </span>
        </div>

        {usesLead && m5Models.length > 0 && (
          <ModelReadinessRow
            modelId={m5Models[0].model_id}
            displayName="M5 Neural Model"
            tier={m5Models[0].tier}
            exists={m5Models[0].exists}
            loadedInCache={m5Models[0].loaded_in_cache}
            busyState={busyMode ? 'loading' : undefined}
          />
        )}
      </div>

      {busyMode && (
        <OperationStateCard
          state="processing"
          title={busyMode === 'analyze' ? 'Analyzing footage lighting & noise' : busyMode === 'preview' ? `Enhancing preview Frame #${frameIndex}` : 'Enhancing entire video'}
          detail={usesLead ? 'Verifying neural model weights and executing frames.' : 'Applying deterministic operations across footage.'}
        />
      )}

      {error && (
        <ErrorRecoveryCard
          error={error}
          contextLabel="Visibility enhancement"
          onRetry={busyMode === 'analyze' ? handleAnalyze : handleProcessVideo}
          onDismiss={() => setError(null)}
          extraAction={
            usesLead ? (
              <button type="button" className="btn" onClick={() => { handleAssistChange('conservative'); setError(null); }}>
                Switch to Conservative Mode
              </button>
            ) : undefined
          }
        />
      )}

      {analysis && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: 12 }}>
          <StatTile label="IR Monochrome Lock" value={analysis.summary?.is_ir_monochrome ? 'Active (IR Preserved)' : 'Color Video'} tone={analysis.summary?.is_ir_monochrome ? 'amber' : 'green'} />
          <StatTile label="Mean Luminance (0–1)" value={Number(analysis.summary?.luminance_mean || 0).toFixed(3)} />
          <StatTile label="Estimated Noise" value={Number(analysis.summary?.noise_sigma || 0).toFixed(4)} />
          <StatTile label="Recommended Steps" value={(analysis.recommendations?.steps || []).map((s: any) => s.operation).join(', ') || 'Balanced'} />
        </div>
      )}

      {/* Viewer First */}
      <ForensicMediaViewer
        sessionId={activeSession.session_id}
        evidence={activeEvidence}
        processedVideoUrl={videoRes?.video_url}
        originalImageUrl={preview?.raw_url}
        processedImageUrl={preview?.enhanced_url}
        processedForFrame={preview ? preview.frame_index : null}
        initialMode={videoRes?.video_url ? 'sync_playback' : preview ? 'slider' : 'original'}
        onFrameSelected={setFrameIndex}
        onArtifactNote={onNote}
      />

      {videoRes && (
        <div className="panel" style={{ padding: 14, display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: 12, alignItems: 'center' }}>
          <StatTile label="Frames Processed" value={videoRes.frames_processed ?? 0} tone="green" />
          <StatTile label="Effective Tier" value={videoRes.effective_tier} tone={videoRes.effective_tier === 'lead' ? 'amber' : 'green'} />
          <StatTile label="Determinism" value={videoRes.effective_determinism} />
          {videoRes.video_url && (
            <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
              <a className="btn btn-primary" href={videoRes.video_url} download>Download Enhanced MP4</a>
            </div>
          )}
        </div>
      )}

      {/* Level 2: All 44 Operations, Categorized Search, Custom Recipe & Parameter Editing */}
      <CollapsibleSection title="Advanced Controls: Full Operation Catalog (All 44 Operations) & Custom Recipe" badge={`${m5Ops.length} operations · ${customSteps.length} steps`}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(290px, 1fr))', gap: 14 }}>
            <div className="panel-elevated" style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                <Search size={14} color="var(--text-secondary)" aria-hidden="true" />
                <input className="input" style={{ flex: 1, minHeight: 34 }} placeholder="Search all 44 M5 operations..." value={opSearch} onChange={(e) => setOpSearch(e.target.value)} />
                <select className="input" style={{ minHeight: 34 }} value={opCatFilter} onChange={(e) => setOpCatFilter(e.target.value)}>
                  {categories.map((c) => <option key={c} value={c}>{c === 'all' ? 'All Categories' : c}</option>)}
                </select>
              </div>
              <div style={{ maxHeight: 220, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 4 }}>
                {filteredM5Ops.map((op) => {
                  const opKey = op.operation || op.name;
                  const active = opKey === selectedOpName;
                  return (
                    <button
                      type="button"
                      key={opKey}
                      className="btn btn-sm"
                      style={{
                        justifyContent: 'space-between',
                        background: active ? 'var(--bg-selected)' : 'var(--bg-surface)',
                      }}
                      onClick={() => setSelectedOpName(opKey)}
                    >
                      <span className="mono">{opKey}</span>
                      <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{op.tier || 'd0'}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="panel-elevated" style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <strong className="mono">{selectedOpName}</strong>
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  onClick={() => {
                    const defParams: Record<string, any> = {};
                    Object.entries(selectedOpMeta?.param_schema || {}).forEach(([k, cfg]: [string, any]) => {
                      if (cfg && typeof cfg === 'object' && 'default' in cfg) defParams[k] = cfg.default;
                    });
                    setCustomSteps([...customSteps, { operation: selectedOpName, params: defParams }]);
                  }}
                >
                  <Plus size={13} aria-hidden="true" /> Add to Recipe
                </button>
              </div>
              <p style={{ margin: 0, fontSize: 13, color: 'var(--text-secondary)' }}>
                {selectedOpMeta?.description || 'Registered photometric restoration operation.'}
              </p>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 4 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span style={{ fontWeight: 600, fontSize: 13 }}>Active Recipe Steps ({customSteps.length})</span>
                  <button type="button" className="btn btn-sm" onClick={() => syncRecipeFromSimple(category, assistMode, strength)}>
                    <RotateCcw size={12} aria-hidden="true" /> Reset Preset
                  </button>
                </div>
                {customSteps.map((st, idx) => (
                  <div key={`${st.operation}-${idx}`} className="panel" style={{ padding: '6px 10px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                    <span className="mono">{idx + 1}. {st.operation} {JSON.stringify(st.params)}</span>
                    <div style={{ display: 'flex', gap: 4 }}>
                      <button type="button" className="btn btn-sm" disabled={idx === 0} onClick={() => { const cp = [...customSteps]; [cp[idx - 1], cp[idx]] = [cp[idx], cp[idx - 1]]; setCustomSteps(cp); }} aria-label="Move up"><ArrowUp size={12} /></button>
                      <button type="button" className="btn btn-sm" disabled={idx === customSteps.length - 1} onClick={() => { const cp = [...customSteps]; [cp[idx + 1], cp[idx]] = [cp[idx], cp[idx + 1]]; setCustomSteps(cp); }} aria-label="Move down"><ArrowDown size={12} /></button>
                      {customSteps.length > 1 && (
                        <button type="button" className="btn btn-sm btn-danger" onClick={() => setCustomSteps(customSteps.filter((_, i) => i !== idx))} aria-label="Remove"><Trash2 size={12} /></button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          <div className="panel-elevated" style={{ padding: 12 }}>
            <div style={{ fontWeight: 600, fontSize: 13.5, marginBottom: 8, display: 'flex', alignItems: 'center', gap: 6 }}>
              <Sliders size={14} aria-hidden="true" /> M5 Neural Model Readiness ({m5Models.length} Registered Models)
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {m5Models.map((m) => (
                <ModelReadinessRow key={m.model_id} modelId={m.model_id} tier={m.tier} exists={m.exists} loadedInCache={m.loaded_in_cache} />
              ))}
            </div>
          </div>
        </div>
      </CollapsibleSection>

      {/* Level 3: Provenance & Manifest */}
      {(preview || videoRes) && (
        <CollapsibleSection title="Show Technical Details (Step Provenance, Warnings & Manifest JSON)">
          <JsonViewer data={{ preview_steps: preview?.step_records, warnings: videoRes?.warnings || preview?.warnings, manifest: videoRes?.manifest }} maxHeight={260} />
        </CollapsibleSection>
      )}
    </div>
  );
};

export const M6DetailView: React.FC<StageProps> = ({ activeSession, activeEvidence, onInspect, onNote }) => {
  const { startJob, finishJob } = useWorkbenchFeedback();
  const [frameIndex, setFrameIndex] = useState(0);
  const [mode, setMode] = useState<'sharpen' | 'richardson_lucy' | 'multiframe_fusion' | 'realesrgan_lead'>('sharpen');
  const [enableMulti, setEnableMulti] = useState(false);
  const [allowLead, setAllowLead] = useState(false);
  const [m6Ops, setM6Ops] = useState<any[]>([]);
  const [m6Models, setM6Models] = useState<any[]>([]);
  const [busyMode, setBusyMode] = useState<'preview' | 'video' | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [res, setRes] = useState<any>(null);
  const [videoRes, setVideoRes] = useState<any>(null);
  const [contribPage, setContribPage] = useState(0);

  useEffect(() => {
    workbenchApi.m5m9Capabilities().then((r) => setM6Ops(r.m6_operations || [])).catch(() => {});
    workbenchApi.modelsCatalog(false).then((r) => setM6Models((r.models || []).filter((m: any) => m.module === 'M6'))).catch(() => {});
  }, []);

  if (!activeSession || !activeEvidence) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
        <PageHeader title="Enhance Details (M6)" description="Reduce motion blur, sharpen edges, combine frames, or apply AI upscaling with consistency checks." />
        <EmptyStatePanel
          kind="no_footage"
          title="No footage loaded"
          description="Load a video in Load & Review Footage before sharpening, deconvolving, or upscaling details."
        />
      </div>
    );
  }

  const stepMap: Record<string, Array<{ operation: string; params: Record<string, any> }>> = {
    sharpen: [{ operation: 'edge_aware_sharpen', params: { amount: 0.55 } }],
    richardson_lucy: [{ operation: 'richardson_lucy_deconv', params: { iterations: 8 } }],
    multiframe_fusion: [{ operation: 'multiframe_fusion', params: { method: 'robust_weighted_mean' } }],
    realesrgan_lead: [{ operation: 'ai_sr_realesrgan_x4', params: {} }],
  };

  const useLead = allowLead || mode === 'realesrgan_lead';
  const useMulti = enableMulti || mode === 'multiframe_fusion';

  const handleRun = async () => {
    setBusyMode('preview');
    setError(null);
    const jid = startJob({ module: 'M6', operation: `Enhance Details Preview #${frameIndex}`, stage: useLead ? 'Loading SR model & enhancing frame' : 'Running detail restoration & consistency check' });
    try {
      const out = await workbenchApi.m6Preview({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        frame_index: frameIndex,
        steps: stepMap[mode],
        enable_multiframe: useMulti,
        allow_lead: useLead,
        watermark_lead: true,
      });
      setRes(out);
      setContribPage(0);
      finishJob(jid, out.warnings?.length ? 'completed_with_warnings' : 'completed');
      onInspect({ title: `Detail Restoration Frame #${out.frame_index}`, subtitle: out.effective_tier, warnings: out.warnings, rawJson: out });
      onNote(`Detail preview ready for Frame #${out.frame_index} (${out.scale_factor}x).`);
    } catch (e: any) {
      setError(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusyMode(null);
    }
  };

  const handleProcessVideo = async () => {
    setBusyMode('video');
    setError(null);
    const jid = startJob({ module: 'M6', operation: 'Enhance Details (Full Video)', stage: 'Restoring details across entire video', framesTotal: activeEvidence.nb_frames });
    try {
      const out = await workbenchApi.m6Video({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        start_frame: 0,
        end_frame: null,
        steps: stepMap[mode],
        allow_lead: useLead,
        watermark_lead: true,
      });
      setVideoRes(out);
      setContribPage(0);
      finishJob(jid, out.warnings?.length ? 'completed_with_warnings' : 'completed', {
        framesDone: out.frames_processed,
        framesTotal: out.frames_processed,
      });
      onInspect({ title: `Enhance Details (${out.frames_processed} frames)`, subtitle: out.effective_tier, warnings: out.warnings, rawJson: out });
      onNote(`Enhanced entire video (${out.frames_processed} frames, ${out.scale_factor}x).`);
    } catch (e: any) {
      setError(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusyMode(null);
    }
  };

  const contribs = videoRes?.contributors || res?.contributors || [];
  const pagedContribs = contribs.slice(contribPage * 7, (contribPage + 1) * 7);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="Enhance Details (M6)"
        description="Reduce edge or motion blur, combine neighbor frames, or perform AI upscaling while tracking reconstruction consistency."
        classification={useLead ? 'LEAD Upscale Watermarked' : 'Evidentiary Restoration'}
        classificationTone={useLead ? 'amber' : 'green'}
        actions={
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button type="button" className="btn" disabled={Boolean(busyMode)} onClick={handleRun}>
              <Play size={14} aria-hidden="true" /> Preview Frame #{frameIndex}
            </button>
            <button type="button" className="btn btn-primary" disabled={Boolean(busyMode)} onClick={handleProcessVideo}>
              <Play size={15} aria-hidden="true" /> Process Full Video (MP4)
            </button>
          </div>
        }
      />

      {/* Level 1: Essential Goal Selector */}
      <div className="panel" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12 }}>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 13.5 }}>
            <span style={{ color: 'var(--text-secondary)' }}>Detail Restoration Goal</span>
            <select className="input" value={mode} onChange={(e) => setMode(e.target.value as any)}>
              <option value="sharpen">Reduce Edge Blur (Evidentiary)</option>
              <option value="richardson_lucy">Reduce Motion Blur — Deconvolution (D0)</option>
              <option value="multiframe_fusion">Combine Multiple Frames (Aligned Fusion)</option>
              <option value="realesrgan_lead">AI Upscale x4 — Real-ESRGAN (LEAD Watermarked)</option>
            </select>
          </label>
          <div style={{ display: 'flex', alignItems: 'end', gap: 12 }}>
            <StatusBadge label={`Multi-Frame Window: ${useMulti ? 'ON' : 'OFF'}`} tone={useMulti ? 'green' : 'slate'} />
            <StatusBadge label={useLead ? 'LEAD Permitted' : 'Evidentiary Only'} tone={useLead ? 'amber' : 'slate'} />
          </div>
        </div>
        {useLead && m6Models.length > 0 && (
          <ModelReadinessRow
            modelId={m6Models[0].model_id}
            displayName="M6 Super-Resolution Model"
            tier={m6Models[0].tier}
            exists={m6Models[0].exists}
            loadedInCache={m6Models[0].loaded_in_cache}
            busyState={busyMode ? 'loading' : undefined}
          />
        )}
      </div>

      {busyMode && (
        <OperationStateCard
          state="processing"
          title={busyMode === 'preview' ? `Restoring details on Frame #${frameIndex}` : 'Enhancing details across full video'}
          detail="Running restoration steps and forward-degradation consistency verification."
        />
      )}

      {error && (
        <ErrorRecoveryCard
          error={error}
          contextLabel="Detail enhancement"
          onRetry={handleProcessVideo}
          onDismiss={() => setError(null)}
        />
      )}

      {/* Viewer First */}
      <ForensicMediaViewer
        sessionId={activeSession.session_id}
        evidence={activeEvidence}
        processedVideoUrl={videoRes?.video_url}
        originalImageUrl={res?.raw_url}
        processedImageUrl={res?.enhanced_url}
        processedForFrame={res ? res.frame_index : null}
        initialMode={videoRes?.video_url ? 'sync_playback' : res ? 'slider' : 'original'}
        onFrameSelected={setFrameIndex}
        onArtifactNote={onNote}
      />

      {(res || videoRes) && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: 12 }}>
          <StatTile label="Operational Tier" value={(videoRes || res).effective_tier} tone={(videoRes || res).effective_tier === 'lead' ? 'amber' : 'green'} />
          <StatTile label="Scale Factor" value={`${(videoRes || res).scale_factor}x`} />
          <StatTile label="Consistency Verdict" value={res?.consistency?.verdict || 'Evaluated per 15 frames'} tone={res?.consistency?.verdict === 'CONSISTENT' ? 'green' : 'amber'} />
          <StatTile label={videoRes ? 'Frames Processed' : 'Multi-Frame Contributors'} value={videoRes ? videoRes.frames_processed : (res?.contributors?.length ?? 0)} />
        </div>
      )}

      {/* Level 2: Advanced Controls & All M6 Operations */}
      <CollapsibleSection title="Advanced Controls: Frame Window, Multi-Frame & All M6 Operations" badge={`${m6Ops.length} ops`}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', alignItems: 'center' }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span>Target Frame Index</span>
              <input type="number" className="input mono" style={{ width: 90 }} min={0} value={frameIndex} onChange={(e) => setFrameIndex(Number(e.target.value))} />
            </label>
            <label className="checkbox-row"><input type="checkbox" checked={enableMulti} onChange={(e) => setEnableMulti(e.target.checked)} /> Attach Multi-Frame Neighbor Window</label>
            <label className="checkbox-row"><input type="checkbox" checked={allowLead} onChange={(e) => setAllowLead(e.target.checked)} /> Permit LEAD Neural Super-Resolution</label>
          </div>
          {m6Ops.length > 0 && (
            <div className="mono" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 6 }}>
              {m6Ops.map((op: any) => (
                <div key={op.operation || op.name} className="panel-elevated" style={{ padding: '8px 10px' }}>
                  <strong>{op.operation || op.name}</strong> · {op.tier || 'd0'}
                </div>
              ))}
            </div>
          )}
        </div>
      </CollapsibleSection>

      {/* Level 3: Consistency Gate & Contributor Table */}
      {(res || videoRes) && (
        <CollapsibleSection title="Show Technical Details (Consistency Assumptions, Contributors & Manifest)">
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            {contribs.length > 0 && (
              <div>
                <table className="dense-table mono">
                  <thead><tr><th>Neighbor Frame</th><th>Accepted</th><th>Score / Alignment</th><th>Reason</th></tr></thead>
                  <tbody>
                    {pagedContribs.map((c: any, idx: number) => (
                      <tr key={idx}>
                        <td>#{c.frame_index ?? idx}</td>
                        <td><StatusBadge label={c.accepted ? 'ACCEPTED' : 'EXCLUDED'} tone={c.accepted ? 'green' : 'amber'} /></td>
                        <td>{c.similarity ?? c.score ?? '-'}</td>
                        <td>{c.reason || '-'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <PaginationControls page={contribPage} pageSize={7} totalItems={contribs.length} onPageChange={setContribPage} />
              </div>
            )}
            <JsonViewer data={{ consistency: res?.consistency, warnings: (videoRes || res)?.warnings, manifest: videoRes?.manifest }} maxHeight={260} />
          </div>
        </CollapsibleSection>
      )}
    </div>
  );
};
