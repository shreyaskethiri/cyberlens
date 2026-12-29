import React, { useState } from 'react';
import { CheckCircle2, Play, ShieldAlert, XCircle } from 'lucide-react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { DemoSession, EvidenceItem, InspectorContext } from '../types';
import {
  EmptyStatePanel,
  ErrorRecoveryCard,
  OperationStateCard,
  PageHeader,
} from './FeedbackPrimitives';
import { CollapsibleSection, CopyValueButton, JsonViewer, PaginationControls, SimpleLineChart, StatTile, StatusBadge } from './ForensicBadges';

export const M1IngestionView: React.FC<{
  activeSession: DemoSession | null;
  activeEvidence: EvidenceItem | null;
  onInspect: (ctx: InspectorContext) => void;
  onNote: (msg: string) => void;
}> = ({ activeSession, activeEvidence, onInspect, onNote }) => {
  const { startJob, finishJob } = useWorkbenchFeedback();
  const [runIntake, setRunIntake] = useState(false);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<any>(null);
  const [packetPage, setPacketPage] = useState(0);

  const handleAnalyze = async () => {
    if (!activeSession || !activeEvidence) return;
    setBusy(true);
    setErrorMsg(null);
    const jid = startJob({ module: 'M1', operation: 'Format & Continuity Check', stage: 'Inspecting container, streams & PTS timeline' });
    try {
      const res = await workbenchApi.m1Analyze(activeSession.session_id, activeEvidence.evidence_id, runIntake);
      setResult(res);
      setPacketPage(0);
      finishJob(jid, res.accepted ? 'completed' : 'completed_with_warnings');
      onInspect({
        title: `Format Inspection: ${activeEvidence.filename}`,
        subtitle: res.verdict,
        metadata: res.format_assessment,
        rejectionReason: res.rejection_reason,
        warnings: res.warnings,
        rawJson: res,
      });
      onNote(`Format inspection finished: ${res.verdict}`);
    } catch (e: any) {
      setErrorMsg(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  const packets = result?.packets_preview || [];
  const pagedPackets = packets.slice(packetPage * 7, (packetPage + 1) * 7);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="Format & Stream Check (M1)"
        description="Validates container safety, decodes video parameters, checks timestamp gaps or duplicate frames, and confirms original footage remains unchanged."
        classification={result ? result.verdict : undefined}
        classificationTone={result ? (result.accepted ? 'green' : 'red') : 'slate'}
        actions={
          <button
            type="button"
            className="btn btn-primary"
            disabled={!activeSession || !activeEvidence || busy}
            onClick={handleAnalyze}
          >
            <Play size={15} aria-hidden="true" /> {busy ? 'Inspecting Container...' : 'Check Format & Continuity'}
          </button>
        }
      />

      {!activeEvidence && (
        <EmptyStatePanel
          kind="no_footage"
          title="No footage loaded"
          description="Load a video in Load & Review Footage first to check its container format, codec stream, and timestamp continuity."
        />
      )}

      {activeEvidence && (
        <CollapsibleSection title="Advanced Intake Options" defaultOpen={false}>
          <label className="checkbox-row">
            <input type="checkbox" checked={runIntake} onChange={(e) => setRunIntake(e.target.checked)} />
            <span>Create lossless FFV1 MKV working copy inside isolated disposable session workspace</span>
          </label>
        </CollapsibleSection>
      )}

      {busy && (
        <OperationStateCard
          state="processing"
          title="Checking video container and timestamps"
          detail="Running content-based format probe, demux inspection, and SHA-256 verification."
        />
      )}

      {errorMsg && (
        <ErrorRecoveryCard error={errorMsg} contextLabel="Format check" onRetry={handleAnalyze} onDismiss={() => setErrorMsg(null)} />
      )}

      {result && (
        <>
          <div
            className="panel"
            style={{
              padding: 16,
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: 12,
              borderColor: result.accepted ? 'var(--status-success-border)' : 'var(--status-error-border)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              {result.accepted ? (
                <CheckCircle2 size={20} color="var(--status-success)" aria-hidden="true" />
              ) : (
                <XCircle size={20} color="var(--status-error)" aria-hidden="true" />
              )}
              <div>
                <div style={{ fontWeight: 600, fontSize: 15 }}>
                  {result.accepted ? 'Format Supported & Stream Verified' : 'Format Rejected (Fail-Closed)'}
                </div>
                <div style={{ fontSize: 13.5, color: result.accepted ? 'var(--text-secondary)' : 'var(--status-error)' }}>
                  {result.rejection_reason || `Recognized as ${result.format_assessment?.format_id} (${result.format_assessment?.recognition_method})`}
                </div>
              </div>
            </div>
            <StatusBadge label={result.verdict} tone={result.accepted ? 'green' : 'red'} />
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
            <StatTile label="Format" value={result.format_assessment?.format_id || 'Unknown'} />
            <StatTile label="Original Preserved" value={result.source_preserved ? 'Yes (SHA Match)' : 'Modified'} tone={result.source_preserved ? 'green' : 'red'} />
            <StatTile label="Timing Gaps" value={result.continuity?.gaps?.length ?? 0} tone={result.continuity?.gaps?.length ? 'amber' : 'green'} />
            <StatTile label="Duplicates / Corrupt" value={`${result.continuity?.duplicates?.length ?? 0} / ${result.continuity?.corrupt_packets?.length ?? 0}`} />
          </div>

          {result.timeline_points?.length > 0 && (
            <SimpleLineChart
              title={
                result.timeline_points[0].unit
                  ? `Timestamp Progression (${result.timeline_points[0].classification}: ${result.timeline_points[0].unit})`
                  : `Timestamp Progression (${result.timeline_points[0].classification || 'PTS'})`
              }
              xLabels={result.timeline_points.map((p: any) => p.frame_index)}
              series={[{ name: 'PTS', color: '#D9D9D9', values: result.timeline_points.map((p: any) => p.pts) }]}
            />
          )}

          <CollapsibleSection title="Show Technical Details (Packet Timeline & Format Manifest)">
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              {packets.length > 0 && (
                <div>
                  <table className="dense-table mono">
                    <thead><tr><th>Frame</th><th>PTS</th><th>Size (B)</th><th>Provenance</th></tr></thead>
                    <tbody>
                      {pagedPackets.map((pkt: any) => (
                        <tr key={pkt.frame_index}>
                          <td>{pkt.frame_index}</td>
                          <td>{pkt.pts}</td>
                          <td>{pkt.size}</td>
                          <td><StatusBadge label={pkt.classification} tone={pkt.classification === 'observed' ? 'green' : 'amber'} /></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <PaginationControls page={packetPage} pageSize={7} totalItems={packets.length} onPageChange={setPacketPage} />
                </div>
              )}
              <JsonViewer data={{ format_assessment: result.format_assessment, disposable_intake: result.disposable_intake }} maxHeight={240} />
            </div>
          </CollapsibleSection>
        </>
      )}
    </div>
  );
};

export const M2IntegrityView: React.FC<{
  activeSession: DemoSession | null;
  activeEvidence: EvidenceItem | null;
  onInspect: (ctx: InspectorContext) => void;
  onNote: (msg: string) => void;
}> = ({ activeSession, activeEvidence, onInspect, onNote }) => {
  const { startJob, finishJob } = useWorkbenchFeedback();
  const [bundlePath, setBundlePath] = useState('');
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<any>(null);

  const runDisposableVerify = async () => {
    if (!activeSession || !activeEvidence) return;
    setBusy(true);
    setErrorMsg(null);
    const jid = startJob({ module: 'M2', operation: 'Verify Custody & Integrity', stage: 'Hashing frame chain & running verifier' });
    try {
      const res = await workbenchApi.m2VerifyBundle({ session_id: activeSession.session_id, evidence_id: activeEvidence.evidence_id });
      setResult(res);
      const verdict = res.verifier_result?.verdict || 'UNKNOWN';
      finishJob(jid, verdict === 'FAIL' ? 'failed' : 'completed_with_warnings');
      onInspect({
        title: `Custody Verification: ${activeEvidence.filename}`,
        subtitle: verdict,
        metadata: res.file_hashes,
        warnings: [res.custody_disclaimer],
        rawJson: res.verifier_result,
      });
      onNote(`Integrity verdict: ${verdict}`);
    } catch (e: any) {
      setErrorMsg(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  const runExistingVerify = async () => {
    if (!bundlePath.trim()) {
      setErrorMsg('Provide the file path to a portable evidence bundle JSON file.');
      return;
    }
    setBusy(true);
    setErrorMsg(null);
    const jid = startJob({ module: 'M2', operation: 'Verify Existing Bundle JSON', stage: 'Checking signatures & hashes' });
    try {
      const res = await workbenchApi.m2VerifyBundle({ bundle_path: bundlePath, raw_video_path: activeEvidence?.source_path });
      setResult(res);
      finishJob(jid, res.verifier_result?.verdict === 'FAIL' ? 'failed' : 'completed_with_warnings');
      onNote(`Bundle verdict: ${res.verifier_result?.verdict}`);
    } catch (e: any) {
      setErrorMsg(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="Custody & Cryptographic Integrity (M2)"
        description="Computes file and frame-chain digests, checks independent recompute consistency, and distinguishes local simulated signing from external court-trusted timestamps."
        classification={result ? result.verifier_result?.verdict : 'Simulated Timestamp Mode'}
        classificationTone={result?.verifier_result?.verdict === 'FAIL' ? 'red' : 'amber'}
        actions={
          <button type="button" className="btn btn-primary" disabled={!activeSession || !activeEvidence || busy} onClick={runDisposableVerify}>
            <Play size={15} aria-hidden="true" /> {busy ? 'Verifying Chain...' : 'Verify Integrity & Recompute'}
          </button>
        }
      />

      {/* Permanent Honesty Notice (Section 21: Do not mark Verified unless independent timestamp & signer exist) */}
      <div
        className="panel"
        style={{
          padding: '10px 16px',
          borderColor: 'var(--status-warning-border)',
          display: 'flex',
          alignItems: 'center',
          gap: 10,
          fontSize: 13.5,
          color: 'var(--status-warning)',
        }}
      >
        <ShieldAlert size={18} aria-hidden="true" />
        <span>
          Local development mode uses ephemeral test Ed25519 keys and simulated timestamps (`TIMESTAMP_NOT_INDEPENDENT`). Hash verification checks consistency only, not independent court timestamp trust.
        </span>
      </div>

      {!activeEvidence && !result && (
        <EmptyStatePanel
          kind="no_footage"
          title="No footage loaded"
          description="Load a video in Load & Review Footage to verify its frame hash chain, or verify an existing exported custody bundle JSON below."
        />
      )}

      {busy && (
        <OperationStateCard
          state="processing"
          title="Verifying cryptographic chain and digests"
          detail="Running portable standalone verifier and independent hash recomputation."
        />
      )}

      {errorMsg && (
        <ErrorRecoveryCard error={errorMsg} contextLabel="Integrity verification" onRetry={runDisposableVerify} onDismiss={() => setErrorMsg(null)} />
      )}

      {result && (
        <>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(185px, 1fr))', gap: 12 }}>
            <StatTile label="Integrity Verdict" value={result.verifier_result.verdict} tone={result.verifier_result.verdict === 'FAIL' ? 'red' : 'amber'} />
            <StatTile label="Independent Recompute" value={result.independent_recompute_ok ? 'Exact Match' : 'Mismatch / N/A'} tone={result.independent_recompute_ok ? 'green' : 'amber'} />
            <StatTile label="Frames Checked" value={result.verifier_result.total_frames_verified ?? result.total_frames ?? '-'} />
            <StatTile label="Timestamp Trust" value={result.verifier_result.timestamp_trust_status || 'SIMULATED'} tone="amber" />
          </div>

          <CollapsibleSection title="Show Details (SHA-256 Digests, Merkle Root & Verifier JSON)">
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div className="panel-elevated mono" style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 8 }}>
                {result.file_hashes?.sha256 && (
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                    <span style={{ wordBreak: 'break-all' }}>SHA-256: {result.file_hashes.sha256}</span>
                    <CopyValueButton value={result.file_hashes.sha256} label="Copy" />
                  </div>
                )}
                {result.chain_root && <div style={{ wordBreak: 'break-all' }}>Chain Root: {result.chain_root}</div>}
                {result.merkle_root && <div style={{ wordBreak: 'break-all' }}>Merkle Root: {result.merkle_root}</div>}
              </div>
              <JsonViewer data={{ verifier_result: result.verifier_result, independent_recompute: result.independent_recompute }} maxHeight={260} />
            </div>
          </CollapsibleSection>
        </>
      )}

      <CollapsibleSection title="Advanced: Verify an Existing Custody Bundle File (.json)">
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <input
            aria-label="Portable evidence bundle JSON path"
            className="input mono"
            style={{ flex: 1, minWidth: 260 }}
            value={bundlePath}
            onChange={(e) => setBundlePath(e.target.value)}
            placeholder="Path to portable_evidence_bundle.json"
          />
          <button type="button" className="btn" onClick={runExistingVerify} disabled={busy}>
            Verify Bundle JSON
          </button>
        </div>
      </CollapsibleSection>
    </div>
  );
};
