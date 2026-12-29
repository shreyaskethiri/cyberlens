import React, { useEffect, useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, GitMerge, Play, Plus, RotateCcw, Search, Trash2 } from 'lucide-react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { DemoSession, EvidenceItem, HistoryEntry, InspectorContext } from '../types';
import {
  EmptyStatePanel,
  ErrorRecoveryCard,
  OperationStateCard,
  PageHeader,
} from './FeedbackPrimitives';
import { CollapsibleSection, CopyValueButton, PaginationControls, StatTile, StatusBadge, JsonViewer } from './ForensicBadges';
import { ForensicMediaViewer } from './ForensicMediaViewer';

export const M3EnhancementView: React.FC<{
  activeSession: DemoSession | null;
  activeEvidence: EvidenceItem | null;
  history: HistoryEntry[];
  onInspect: (ctx: InspectorContext) => void;
  onNote: (msg: string) => void;
}> = ({ activeSession, activeEvidence, history, onInspect, onNote }) => {
  const { startJob, finishJob } = useWorkbenchFeedback();
  const [ops, setOps] = useState<any[]>([]);
  const [opSearch, setOpSearch] = useState('');
  const [opTierFilter, setOpTierFilter] = useState<'all' | 'evidentiary' | 'lead'>('all');
  const [selectedOp, setSelectedOp] = useState<string>('clahe_gamma');
  const [tier, setTier] = useState<'evidentiary' | 'lead'>('evidentiary');
  const [params, setParams] = useState<Record<string, any>>({ clip_limit: 2.5, gamma: 1.2, tile_size: 8 });
  const [singleResult, setSingleResult] = useState<any>(null);
  const [pipelineNodes, setPipelineNodes] = useState<Array<{ node_id: string; operation: string; params: Record<string, any>; inputs: string[] }>>([
    { node_id: 'n1', operation: 'clahe_gamma', params: { clip_limit: 2.5, gamma: 1.2, tile_size: 8 }, inputs: ['SOURCE_EVIDENCE'] },
    { node_id: 'n2', operation: 'temporal_median_denoise', params: { window_radius: 1 }, inputs: ['n1'] },
  ]);
  const [pipeResult, setPipeResult] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [histPage, setHistPage] = useState(0);

  useEffect(() => {
    workbenchApi.m3Operations().then((r) => setOps(r.operations || [])).catch(() => {});
  }, []);

  const currentOpMeta = ops.find((o) => o.name === selectedOp);

  const filteredOps = useMemo(() => {
    const q = opSearch.trim().toLowerCase();
    return ops.filter((o) => {
      if (opTierFilter !== 'all' && String(o.default_tier || '').toLowerCase() !== opTierFilter) return false;
      if (!q) return true;
      return (
        o.name.toLowerCase().includes(q) ||
        String(o.math_card?.algorithm || '').toLowerCase().includes(q)
      );
    });
  }, [ops, opSearch, opTierFilter]);

  const handleSelectOp = (name: string) => {
    setSelectedOp(name);
    const meta = ops.find((o) => o.name === name);
    const defaults: Record<string, any> = {};
    meta?.params_schema?.forEach((p: any) => {
      defaults[p.name] = p.default;
    });
    setParams(defaults);
  };

  const resetCurrentDefaults = () => {
    handleSelectOp(selectedOp);
    onNote(`Reset ${selectedOp} settings to defaults`);
  };

  const runSingle = async () => {
    if (!activeSession || !activeEvidence) return;
    setBusy(true);
    setErrorMsg(null);
    const jid = startJob({ module: 'M3', operation: `Enhance (${selectedOp})`, stage: 'Applying deterministic enhancement & replay verification' });
    try {
      const res = await workbenchApi.m3Execute({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        operation: selectedOp,
        params,
        tier,
        start_frame: 0,
      });
      setSingleResult(res);
      finishJob(jid, 'completed', { framesDone: res.frames_processed, framesTotal: res.frames_processed });
      onInspect({
        title: `Enhancement Recipe: ${selectedOp}`,
        subtitle: `${res.determinism_class} / ${res.effective_tier}`,
        parameters: params,
        metadata: res.math_card,
        confidence: res.in_process_replay_check,
        rawJson: res,
      });
      onNote(`Enhancement completed (${selectedOp}, ${res.frames_processed} frames)`);
    } catch (e: any) {
      setErrorMsg(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  const runPipeline = async () => {
    if (!activeSession || !activeEvidence) return;
    setBusy(true);
    setErrorMsg(null);
    const reindexed = pipelineNodes.map((n, idx) => ({
      ...n,
      node_id: `n${idx + 1}`,
      inputs: idx === 0 ? ['SOURCE_EVIDENCE'] : [`n${idx}`],
    }));
    const jid = startJob({ module: 'M3', operation: `Pipeline (${reindexed.length} steps)`, stage: 'Executing ordered recipe DAG' });
    try {
      const res = await workbenchApi.m3Pipeline({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        tier,
        nodes: reindexed,
        start_frame: 0,
      });
      setPipeResult(res);
      finishJob(jid, 'completed', { framesDone: res.frames_processed, framesTotal: res.frames_processed });
      onNote(`Recipe pipeline completed (${res.steps.length} steps, ${res.frames_processed} frames)`);
    } catch (e: any) {
      setErrorMsg(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  const moveNode = (idx: number, dir: -1 | 1) => {
    const next = idx + dir;
    if (next < 0 || next >= pipelineNodes.length) return;
    const copy = [...pipelineNodes];
    [copy[idx], copy[next]] = [copy[next], copy[idx]];
    setPipelineNodes(copy);
  };

  const m3Jobs = history.filter((h) => h.module === 'M3');
  const pagedJobs = m3Jobs.slice(histPage * 7, (histPage + 1) * 7);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="Enhance Footage & Ordered Recipes (M3)"
        description="Apply non-destructive enhancement operations across the full video clip and verify exact replay repeatability."
        classification={tier === 'lead' ? 'LEAD Tier Permitted' : 'Evidentiary (Deterministic)'}
        classificationTone={tier === 'lead' ? 'amber' : 'green'}
        actions={
          <button
            type="button"
            className="btn btn-primary"
            disabled={!activeSession || !activeEvidence || busy}
            onClick={runSingle}
          >
            <Play size={15} aria-hidden="true" /> {busy ? 'Applying...' : 'Apply to Full Video'}
          </button>
        }
      />

      {!activeEvidence && (
        <EmptyStatePanel
          kind="no_footage"
          title="No footage loaded"
          description="Load a video in Load & Review Footage before running enhancement operations or multi-step pipelines."
        />
      )}

      {/* Level 1: Essential Selection Bar */}
      {activeEvidence && (
        <div className="panel" style={{ padding: 16, display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12, alignItems: 'end' }}>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 13.5 }}>
            <span style={{ color: 'var(--text-secondary)' }}>Enhancement Operation</span>
            <select
              className="input"
              aria-label="Select M3 operation"
              value={selectedOp}
              onChange={(e) => handleSelectOp(e.target.value)}
            >
              {ops.map((op) => (
                <option key={op.name} value={op.name}>
                  {op.math_card?.algorithm ? `${op.name} — ${op.math_card.algorithm}` : op.name}
                </option>
              ))}
            </select>
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 13.5 }}>
            <span style={{ color: 'var(--text-secondary)' }}>Processing Tier</span>
            <select className="input" value={tier} onChange={(e) => setTier(e.target.value as 'evidentiary' | 'lead')}>
              <option value="evidentiary">Evidentiary (Deterministic Only)</option>
              <option value="lead">LEAD (Exploratory Allowed)</option>
            </select>
          </label>

          <div style={{ display: 'flex', alignItems: 'center', gap: 8, paddingBottom: 4 }}>
            {currentOpMeta && (
              <>
                <StatusBadge label={`Class ${currentOpMeta.determinism_class}`} tone={currentOpMeta.determinism_class === 'D0' ? 'green' : 'amber'} />
                <StatusBadge label={currentOpMeta.default_tier.toUpperCase()} tone={currentOpMeta.default_tier === 'evidentiary' ? 'slate' : 'amber'} />
              </>
            )}
          </div>
        </div>
      )}

      {busy && (
        <OperationStateCard
          state="processing"
          title={`Applying ${selectedOp}`}
          detail="Processing decoded video frames and verifying deterministic in-process replay."
        />
      )}

      {errorMsg && (
        <ErrorRecoveryCard
          error={errorMsg}
          contextLabel="Enhancement"
          onRetry={runSingle}
          onDismiss={() => setErrorMsg(null)}
          extraAction={
            tier === 'evidentiary' ? undefined : (
              <button type="button" className="btn" onClick={() => { setTier('evidentiary'); setErrorMsg(null); }}>
                Switch to Evidentiary Mode
              </button>
            )
          }
        />
      )}

      {/* Level 1 Result: Viewer First */}
      {activeEvidence && (
        <ForensicMediaViewer
          sessionId={activeSession?.session_id}
          evidence={activeEvidence}
          processedVideoUrl={singleResult?.processed_video?.url || pipeResult?.processed_video?.url}
          originalImageUrl={singleResult?.original_image?.url || pipeResult?.source_image?.url}
          processedImageUrl={singleResult?.processed_image?.url || pipeResult?.steps?.[pipeResult.steps.length - 1]?.artifact?.url}
          processedForFrame={singleResult || pipeResult ? 0 : null}
          initialMode={singleResult?.processed_video?.url || pipeResult?.processed_video?.url ? 'sync_playback' : 'original'}
          onArtifactNote={onNote}
        />
      )}

      {singleResult && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: 12 }}>
          <StatTile label="Frames Processed" value={singleResult.frames_processed} tone="green" />
          <StatTile label="Replay Repeatability" value={singleResult.in_process_replay_check?.verdict || 'N/A'} tone={singleResult.in_process_replay_check?.verdict === 'IDENTICAL' ? 'green' : 'amber'} />
          <StatTile label="Max Pixel Diff" value={singleResult.in_process_replay_check?.max_pixel_diff ?? '-'} />
          <StatTile label="Elapsed Time" value={`${singleResult.duration_ms} ms`} />
        </div>
      )}

      {/* Level 2: Searchable Catalog, Parameters & Ordered Recipe Builder */}
      <CollapsibleSection title="Advanced Controls: Operation Catalog, Parameters & Ordered Recipe Builder" badge={`${ops.length} operations · ${pipelineNodes.length} recipe steps`}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: 16 }}>
            {/* Searchable Operation Picker */}
            <div className="panel-elevated" style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                <Search size={15} color="var(--text-secondary)" aria-hidden="true" />
                <input
                  className="input"
                  style={{ flex: 1, minHeight: 34 }}
                  placeholder="Search operation name or algorithm..."
                  value={opSearch}
                  onChange={(e) => setOpSearch(e.target.value)}
                />
                <select className="input" style={{ minHeight: 34 }} value={opTierFilter} onChange={(e) => setOpTierFilter(e.target.value as any)}>
                  <option value="all">All tiers</option>
                  <option value="evidentiary">Evidentiary</option>
                  <option value="lead">LEAD</option>
                </select>
              </div>
              <div style={{ maxHeight: 220, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 4 }}>
                {filteredOps.map((op) => {
                  const active = selectedOp === op.name;
                  return (
                    <button
                      type="button"
                      key={op.name}
                      className="btn btn-sm"
                      onClick={() => handleSelectOp(op.name)}
                      style={{
                        justifyContent: 'space-between',
                        background: active ? 'var(--bg-selected)' : 'var(--bg-surface)',
                        borderColor: active ? 'var(--border-strong)' : 'var(--border-subtle)',
                      }}
                    >
                      <span className="mono">{op.name}</span>
                      <span className="mono" style={{ color: 'var(--text-secondary)' }}>
                        {op.determinism_class} · {op.default_tier}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Dynamic Parameters */}
            <div className="panel-elevated" style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <strong style={{ fontSize: 14 }}>Parameters for <span className="mono">{selectedOp}</span></strong>
                <button type="button" className="btn btn-sm" onClick={resetCurrentDefaults}>
                  <RotateCcw size={13} aria-hidden="true" /> Reset Defaults
                </button>
              </div>
              {currentOpMeta?.params_schema?.length > 0 ? (
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                  {currentOpMeta.params_schema.map((ps: any) => (
                    <label key={ps.name} style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
                      <span style={{ color: 'var(--text-secondary)' }} title={ps.help}>{ps.name}</span>
                      {ps.type === 'select' ? (
                        <select className="input" value={params[ps.name] ?? ps.default} onChange={(e) => setParams({ ...params, [ps.name]: e.target.value })}>
                          {ps.options.map((opt: string) => <option key={opt} value={opt}>{opt}</option>)}
                        </select>
                      ) : (
                        <input
                          type="number"
                          className="input mono"
                          step={ps.step}
                          min={ps.min}
                          max={ps.max}
                          value={params[ps.name] ?? ps.default}
                          onChange={(e) => setParams({ ...params, [ps.name]: ps.type === 'int' ? parseInt(e.target.value || '0', 10) : parseFloat(e.target.value || '0') })}
                        />
                      )}
                    </label>
                  ))}
                </div>
              ) : (
                <p style={{ margin: 0, fontSize: 13.5, color: 'var(--text-secondary)' }}>No extra parameters required for this operation.</p>
              )}
            </div>
          </div>

          {/* Ordered Recipe Builder */}
          <div className="panel-elevated" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
              <span style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 600 }}>
                <GitMerge size={15} aria-hidden="true" /> Ordered Multi-Step Pipeline ({pipelineNodes.length} steps)
              </span>
              <div style={{ display: 'flex', gap: 8 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    const idx = pipelineNodes.length + 1;
                    const prevId = pipelineNodes.length ? pipelineNodes[pipelineNodes.length - 1].node_id : 'SOURCE_EVIDENCE';
                    setPipelineNodes([...pipelineNodes, { node_id: `n${idx}`, operation: selectedOp, params: { ...params }, inputs: [prevId] }]);
                  }}
                >
                  <Plus size={13} aria-hidden="true" /> Append {selectedOp}
                </button>
                <button type="button" className="btn btn-primary" disabled={!activeSession || !activeEvidence || busy} onClick={runPipeline}>
                  <Play size={14} aria-hidden="true" /> Run Recipe Pipeline
                </button>
              </div>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              {pipelineNodes.map((n, i) => (
                <div key={`${n.node_id}-${i}`} className="panel" style={{ padding: '8px 12px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                  <div className="mono">
                    Step {i + 1}: <strong>{n.operation}</strong> ({JSON.stringify(n.params)})
                  </div>
                  <div style={{ display: 'flex', gap: 4 }}>
                    <button type="button" className="btn btn-sm" disabled={i === 0} onClick={() => moveNode(i, -1)} aria-label="Move step up">
                      <ArrowUp size={13} aria-hidden="true" />
                    </button>
                    <button type="button" className="btn btn-sm" disabled={i === pipelineNodes.length - 1} onClick={() => moveNode(i, 1)} aria-label="Move step down">
                      <ArrowDown size={13} aria-hidden="true" />
                    </button>
                    {pipelineNodes.length > 1 && (
                      <button type="button" className="btn btn-sm btn-danger" onClick={() => setPipelineNodes(pipelineNodes.filter((_, idx) => idx !== i))} aria-label="Remove step">
                        <Trash2 size={13} aria-hidden="true" />
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>

            {pipeResult && (
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: 10 }}>
                <div className="panel" style={{ padding: 8, textAlign: 'center' }}>
                  <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 4 }}>Source Frame</div>
                  <img src={pipeResult.source_image.url} alt="Source frame" style={{ width: '100%', maxHeight: 150, objectFit: 'contain' }} />
                </div>
                {pipeResult.steps.map((st: any) => (
                  <div key={st.node_id} className="panel" style={{ padding: 8, textAlign: 'center' }}>
                    <div className="mono" style={{ fontSize: 12, marginBottom: 4 }}>{st.node_id}: {st.operation}</div>
                    <img src={st.artifact.url} alt={st.operation} style={{ width: '100%', maxHeight: 150, objectFit: 'contain' }} />
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </CollapsibleSection>

      {/* Level 3: Math Cards, Hashes & M3 Run History */}
      <CollapsibleSection title="Show Technical Details (Math Card, Recipe Hash & Recent Runs)">
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          {currentOpMeta?.math_card && (
            <div className="panel-elevated" style={{ padding: 14 }}>
              <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 6 }}>Math Card — {currentOpMeta.math_card.algorithm || selectedOp}</div>
              <div className="mono" style={{ color: 'var(--text-primary)', marginBottom: 6 }}>
                {currentOpMeta.math_card.formula || currentOpMeta.math_card.interpolation || '-'}
              </div>
              <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                {currentOpMeta.math_card.assumptions || currentOpMeta.math_card.border_policy || ''}
              </div>
            </div>
          )}

          {singleResult?.recipe_hash && (
            <div className="panel-elevated" style={{ padding: 12, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
              <span className="mono" style={{ wordBreak: 'break-all' }}>Recipe SHA-256: {singleResult.recipe_hash}</span>
              <CopyValueButton value={singleResult.recipe_hash} label="Copy" />
            </div>
          )}

          {m3Jobs.length > 0 && (
            <div>
              <table className="dense-table mono">
                <thead><tr><th>Operation</th><th>Status</th><th>Duration</th><th>Details</th></tr></thead>
                <tbody>
                  {pagedJobs.map((j) => (
                    <tr key={j.run_id}>
                      <td>{j.operation}</td>
                      <td><StatusBadge label={j.status} /></td>
                      <td>{j.duration_ms} ms</td>
                      <td>{j.stderr || j.logs?.[0] || '-'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <PaginationControls page={histPage} pageSize={7} totalItems={m3Jobs.length} onPageChange={setHistPage} />
            </div>
          )}
        </div>
      </CollapsibleSection>
    </div>
  );
};

export const ModuleCompareView: React.FC<{
  activeEvidence: EvidenceItem | null;
  history: HistoryEntry[];
}> = ({ activeEvidence, history }) => {
  const latestOf = (prefix: string) => history.find((h) => h.module === prefix || h.module.startsWith(prefix));
  const cards = [
    { label: '0. Original Source', module: 'Explorer', run: latestOf('Explorer'), img: null, note: 'Unmodified read-only source video.' },
    { label: '1. Format Check (M1)', module: 'M1', run: latestOf('M1'), img: null, note: 'Container & timing continuity verification.' },
    { label: '2. Integrity & Custody (M2)', module: 'M2', run: latestOf('M2'), img: null, note: 'SHA-256 chain & signature verification.' },
    { label: '3. Enhancement (M3)', module: 'M3', run: latestOf('M3'), img: latestOf('M3')?.artifacts?.[1]?.url || latestOf('M3')?.artifacts?.[0]?.url, note: 'Deterministic photometric/spatial recipe.' },
    { label: '4. Geometry (M4)', module: 'M4', run: latestOf('M4'), img: latestOf('M4')?.artifacts?.[1]?.url || latestOf('M4')?.artifacts?.[0]?.url, note: 'Geometric registration & stabilization.' },
    { label: '5. Visibility (M5)', module: 'M5', run: latestOf('M5'), img: null, note: 'Low-light, denoise & exposure restoration.' },
    { label: '6. Details (M6)', module: 'M6', run: latestOf('M6'), img: null, note: 'Sharpening, deblur & multi-frame upscale.' },
    { label: '7. Detection & Tracks (M7)', module: 'M7', run: latestOf('M7'), img: null, note: 'Local object detection & trajectory tracking.' },
    { label: '8. Number Plate (M8)', module: 'M8', run: latestOf('M8'), img: null, note: 'Plate crop & dual-OCR uncertainty hypotheses.' },
    { label: '9. Facial Region (M9)', module: 'M9', run: latestOf('M9'), img: null, note: 'Non-biometric facial region enhancement.' },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="Compare Module Outputs"
        description={`Side-by-side summary of latest M1–M9 stage runs for ${activeEvidence?.filename || 'the active clip'}.`}
      />
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 12 }}>
        {cards.map((c) => (
          <div key={c.label} className="panel" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ fontWeight: 600, fontSize: 15 }}>{c.label}</div>
            <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>{c.note}</div>
            {c.run ? (
              <>
                <StatusBadge label={`${c.run.status} · ${c.run.duration_ms} ms`} />
                {c.img && (
                  <img
                    src={c.img}
                    alt={c.label}
                    style={{ width: '100%', maxHeight: 160, objectFit: 'contain', background: 'var(--bg-canvas)', borderRadius: 4, border: '1px solid var(--border-subtle)' }}
                  />
                )}
                <CollapsibleSection title="Show Details">
                  <JsonViewer data={c.run.outputs} maxHeight={150} />
                </CollapsibleSection>
              </>
            ) : (
              <div className="panel-elevated" style={{ padding: 12, color: 'var(--text-muted)', fontSize: 13 }}>
                Not run yet in this session.
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
};
