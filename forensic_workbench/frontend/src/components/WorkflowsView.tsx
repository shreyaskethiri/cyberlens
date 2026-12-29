import React, { useState } from 'react';
import { Play } from 'lucide-react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { DemoSession, EvidenceItem, InspectorContext } from '../types';
import {
  EmptyStatePanel,
  ErrorRecoveryCard,
  OperationStateCard,
  PageHeader,
} from './FeedbackPrimitives';
import { CollapsibleSection, JsonViewer, PaginationControls, StatTile, StatusBadge } from './ForensicBadges';

interface WorkflowProps {
  activeSession: DemoSession | null;
  activeEvidence: EvidenceItem | null;
  onInspect: (ctx: InspectorContext) => void;
  onNote: (msg: string) => void;
}

const WORKFLOW_OPTIONS = [
  { id: 'workflow_a_restoration', label: 'A — Full Video Restoration (M1–M3 → Stabilize → Visibility → Detail → Export)', summary: 'Cleans jitter, lighting, noise, and detail in sequence and seals derived outputs.' },
  { id: 'workflow_b_object_investigation', label: 'B — Object Investigation on Original Footage (M1–M3 → Detect & Track)', summary: 'Runs object detection and local tracking directly on unmodified decoded footage.' },
  { id: 'workflow_c_restored_objects', label: 'C — Restored Object Detection Check (M4/M5/M6 → Detect & Track)', summary: 'Restores geometry/visibility before detection and compares safely against originals.' },
  { id: 'workflow_d_plate_alpr', label: 'D — Number Plate Pipeline (M4/M5/M6 → Detect → Read Number Plate)', summary: 'Isolates vehicles/plates and reports uncertainty-masked OCR alternatives.' },
  { id: 'workflow_e_facial_restoration', label: 'E — Facial Region Pipeline (M4/M5/M6/M7 → Enhance Facial Region, No Biometrics)', summary: 'Enhances facial regions for investigative review with biometrics strictly locked off.' },
  { id: 'workflow_f_multiframe_reconstruction', label: 'F — Complete Multi-Frame Investigation (All Applicable Stages A–E)', summary: 'Executes aligned multi-frame visibility, detail, detection, ALPR, and facial review.' },
];

export const WorkflowsView: React.FC<WorkflowProps> = ({ activeSession, activeEvidence, onInspect, onNote }) => {
  const { startJob, finishJob } = useWorkbenchFeedback();
  const [workflow, setWorkflow] = useState('workflow_a_restoration');
  const [startFrame, setStartFrame] = useState(0);
  const [fullVideo, setFullVideo] = useState(true);
  const [endFrame, setEndFrame] = useState(30);
  const [enableM4, setEnableM4] = useState(true);
  const [enableM5, setEnableM5] = useState(true);
  const [enableM6, setEnableM6] = useState(true);
  const [enableM7, setEnableM7] = useState(false);
  const [enableM8, setEnableM8] = useState(false);
  const [enableM9, setEnableM9] = useState(false);
  const [m5Lead, setM5Lead] = useState(false);
  const [m6Lead, setM6Lead] = useState(false);
  const [m6Multi, setM6Multi] = useState(true);
  const [m8Lead, setM8Lead] = useState('conservative');
  const [m9Lead, setM9Lead] = useState('conservative');
  const [unloadAfter, setUnloadAfter] = useState(false);
  const [exportH265, setExportH265] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [res, setRes] = useState<any>(null);
  const [artPage, setArtPage] = useState(0);

  if (!activeSession || !activeEvidence) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
        <PageHeader title="Integrated M1–M9 Workflows (A–F)" description="Execute multi-stage forensic workflows automatically from one shared evidence reference." />
        <EmptyStatePanel
          kind="no_footage"
          title="No footage loaded"
          description="Load a video once in Load & Review Footage to execute any integrated M1–M9 workflow without manually copying files."
        />
      </div>
    );
  }

  const syncPresetDefaults = (wfId: string) => {
    setWorkflow(wfId);
    if (wfId === 'workflow_a_restoration') {
      setEnableM4(true); setEnableM5(true); setEnableM6(true); setEnableM7(false); setEnableM8(false); setEnableM9(false);
    } else if (wfId === 'workflow_b_object_investigation') {
      setEnableM4(false); setEnableM5(false); setEnableM6(false); setEnableM7(true); setEnableM8(false); setEnableM9(false);
    } else if (wfId === 'workflow_c_restored_objects') {
      setEnableM4(true); setEnableM5(true); setEnableM6(true); setEnableM7(true); setEnableM8(false); setEnableM9(false);
    } else if (wfId === 'workflow_d_plate_alpr') {
      setEnableM4(false); setEnableM5(true); setEnableM6(false); setEnableM7(true); setEnableM8(true); setEnableM9(false);
    } else if (wfId === 'workflow_e_facial_restoration') {
      setEnableM4(false); setEnableM5(true); setEnableM6(false); setEnableM7(true); setEnableM8(false); setEnableM9(true);
    } else {
      setEnableM4(true); setEnableM5(true); setEnableM6(true); setEnableM7(true); setEnableM8(true); setEnableM9(true); setM6Multi(true);
    }
  };

  const handleRun = async () => {
    setBusy(true);
    setError(null);
    const jid = startJob({
      module: 'Workflows',
      operation: workflow.replace(/_/g, ' '),
      stage: 'Chaining M1–M9 stages and registering provenance',
      framesTotal: activeEvidence.nb_frames,
    });
    try {
      const out = await workbenchApi.runWorkflow({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        workflow,
        start_frame: startFrame,
        end_frame: fullVideo ? null : endFrame,
        enable_m4: enableM4,
        enable_m5: enableM5,
        enable_m6: enableM6,
        enable_m7: enableM7,
        enable_m8: enableM8,
        enable_m9: enableM9,
        m5_allow_lead: m5Lead,
        m6_allow_lead: m6Lead,
        m6_enable_multiframe: m6Multi,
        m8_restoration_mode: m8Lead,
        m9_restoration_mode: m9Lead,
        m9_enable_multiframe: true,
        export_formats: exportH265 ? ['h264_mp4', 'h265_mp4'] : ['h264_mp4'],
        watermark_lead_outputs: true,
        unload_after_stage: unloadAfter,
      });
      setRes(out);
      setArtPage(0);
      finishJob(jid, out.warnings?.length ? 'completed_with_warnings' : 'completed', {
        framesDone: out.frames_processed,
        framesTotal: out.frames_processed,
      });
      onInspect({
        title: `Workflow Run ${out.run_id}`,
        subtitle: `${out.effective_tier.toUpperCase()} · ${out.stages_executed.join(' -> ')}`,
        warnings: out.warnings,
        rawJson: out,
      });
      onNote(`Workflow completed (${out.stages_executed.join(' -> ')}, ${out.timings_ms?.total_ms} ms).`);
    } catch (e: any) {
      setError(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  const selectedMeta = WORKFLOW_OPTIONS.find((w) => w.id === workflow);
  const mainVideo = res?.artifacts?.find((a: any) => String(a.url || '').endsWith('.mp4') && String(a.role || '').startsWith('workflow_video'));
  const artifacts = res?.artifacts || [];
  const pagedArtifacts = artifacts.slice(artPage * 7, (artPage + 1) * 7);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="Integrated Processing Workflows (A–F)"
        description={`Chains selected M1–M9 stages cleanly on ${activeEvidence.filename} without copying files manually, verifying source immutability at completion.`}
        classification={res ? `Tier: ${res.effective_tier.toUpperCase()}` : undefined}
        classificationTone={res?.effective_tier === 'lead' ? 'amber' : 'green'}
        actions={
          <button type="button" className="btn btn-primary" disabled={busy} onClick={handleRun}>
            <Play size={15} aria-hidden="true" /> {busy ? 'Running Workflow...' : 'Execute Workflow'}
          </button>
        }
      />

      {/* T1 Guided Launcher Panel */}
      <div className="panel" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 10 }}>
        <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 13.5 }}>
          <span style={{ color: 'var(--text-secondary)' }}>Investigation Workflow Goal</span>
          <select className="input" value={workflow} onChange={(e) => syncPresetDefaults(e.target.value)}>
            {WORKFLOW_OPTIONS.map((w) => <option key={w.id} value={w.id}>{w.label}</option>)}
          </select>
        </label>
        <p style={{ margin: 0, fontSize: 13.5, color: 'var(--text-secondary)' }}>{selectedMeta?.summary}</p>
        <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center', paddingTop: 6, borderTop: '1px solid var(--border-subtle)' }}>
          <label className="checkbox-row">
            <input type="checkbox" checked={fullVideo} onChange={(e) => setFullVideo(e.target.checked)} />
            <span>Process Entire Video (All Frames)</span>
          </label>
          {!fullVideo && (
            <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
              <label>Start <input type="number" className="input mono" style={{ width: 78 }} min={0} value={startFrame} onChange={(e) => setStartFrame(Number(e.target.value))} /></label>
              <label>End <input type="number" className="input mono" style={{ width: 78 }} min={0} max={5000} value={endFrame} onChange={(e) => setEndFrame(Number(e.target.value))} /></label>
            </div>
          )}
        </div>
      </div>

      {/* Level 2: Stage Overrides, LEAD Policies & Export Options */}
      <CollapsibleSection title="Advanced Settings: Stage Toggles, LEAD Policies & Memory Controls">
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap' }}>
            <label className="checkbox-row"><input type="checkbox" checked={enableM4} onChange={(e) => setEnableM4(e.target.checked)} /> M4 Geometry</label>
            <label className="checkbox-row"><input type="checkbox" checked={enableM5} onChange={(e) => setEnableM5(e.target.checked)} /> M5 Visibility</label>
            <label className="checkbox-row"><input type="checkbox" checked={enableM6} onChange={(e) => setEnableM6(e.target.checked)} /> M6 Details</label>
            <label className="checkbox-row"><input type="checkbox" checked={m6Multi} onChange={(e) => setM6Multi(e.target.checked)} /> M6 Multi-Frame</label>
            <label className="checkbox-row"><input type="checkbox" checked={enableM7} onChange={(e) => setEnableM7(e.target.checked)} /> M7 Object Tracking</label>
            <label className="checkbox-row"><input type="checkbox" checked={enableM8} onChange={(e) => setEnableM8(e.target.checked)} /> M8 Plate ALPR</label>
            <label className="checkbox-row"><input type="checkbox" checked={enableM9} onChange={(e) => setEnableM9(e.target.checked)} /> M9 Face (No Biometrics)</label>
            <label className="checkbox-row"><input type="checkbox" checked={exportH265} onChange={(e) => setExportH265(e.target.checked)} /> Also Export H.265 MP4</label>
            <label className="checkbox-row"><input type="checkbox" checked={unloadAfter} onChange={(e) => setUnloadAfter(e.target.checked)} /> Unload Caches After Stage</label>
          </div>
          <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', alignItems: 'center' }}>
            <label className="checkbox-row"><input type="checkbox" checked={m5Lead} onChange={(e) => setM5Lead(e.target.checked)} /> M5 LEAD</label>
            <label className="checkbox-row"><input type="checkbox" checked={m6Lead} onChange={(e) => setM6Lead(e.target.checked)} /> M6 LEAD</label>
            <label>M8 Strategy <select className="input" value={m8Lead} onChange={(e) => setM8Lead(e.target.value)}><option value="conservative">conservative</option><option value="ai_lead">ai_lead</option><option value="compare_all">compare_all</option></select></label>
            <label>M9 Strategy <select className="input" value={m9Lead} onChange={(e) => setM9Lead(e.target.value)}><option value="conservative">conservative</option><option value="ai_lead">ai_lead</option><option value="compare_all">compare_all</option></select></label>
          </div>
        </div>
      </CollapsibleSection>

      {busy && (
        <OperationStateCard
          state="processing"
          title={`Executing ${workflow.replace(/_/g, ' ')}`}
          detail="Running selected M1–M9 stages sequentially while monitoring RSS memory and preserving source SHA-256."
        />
      )}

      {error && (
        <ErrorRecoveryCard error={error} contextLabel="Integrated workflow" onRetry={handleRun} onDismiss={() => setError(null)} />
      )}

      {res && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(165px, 1fr))', gap: 12 }}>
            <StatTile label="Stages Executed" value={res.stages_executed.join(' → ')} />
            <StatTile label="Frames Processed" value={res.frames_processed ?? 'All'} tone="green" />
            <StatTile label="Effective Tier" value={res.effective_tier.toUpperCase()} tone={res.effective_tier === 'lead' ? 'amber' : 'green'} />
            <StatTile label="Original Safe" value={res.source_unmodified ? 'Yes (SHA Match)' : 'Check'} tone={res.source_unmodified ? 'green' : 'red'} />
            <StatTile label="Latency / Peak RSS" value={`${Math.round(res.timings_ms?.total_ms || 0)} ms · ${res.peak_rss_mb || 0} MB`} />
          </div>

          {mainVideo?.url && (
            <div className="panel" style={{ padding: 14 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                <span style={{ fontWeight: 600, fontSize: 14 }}>Workflow Output Video ({mainVideo.role})</span>
                <StatusBadge label={`Tier: ${mainVideo.tier}`} tone={mainVideo.tier === 'lead' ? 'amber' : 'green'} />
              </div>
              <video controls src={mainVideo.url} style={{ width: '100%', maxHeight: 400, borderRadius: 6, background: 'var(--bg-canvas)' }} />
            </div>
          )}

          <div className="panel" style={{ padding: 14 }}>
            <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 8 }}>Registered Derived Artifacts ({artifacts.length})</div>
            <table className="dense-table">
              <thead><tr><th>Module</th><th>Role</th><th>Tier</th><th>SHA-256</th><th>Action</th></tr></thead>
              <tbody>
                {pagedArtifacts.map((a: any) => (
                  <tr key={a.artifact_id}>
                    <td>{a.module}</td>
                    <td>{a.role}</td>
                    <td><StatusBadge label={a.tier} tone={a.tier === 'lead' ? 'amber' : 'green'} /></td>
                    <td className="mono">{String(a.sha256 || '').slice(0, 16)}...</td>
                    <td>{a.url ? <a href={a.url} target="_blank" rel="noreferrer">Open File</a> : 'Local Disk'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <PaginationControls page={artPage} pageSize={7} totalItems={artifacts.length} onPageChange={setArtPage} />
          </div>

          <CollapsibleSection title="Show Technical Details (Full Workflow Manifest JSON)">
            <JsonViewer data={res} maxHeight={300} />
          </CollapsibleSection>
        </div>
      )}
    </div>
  );
};
