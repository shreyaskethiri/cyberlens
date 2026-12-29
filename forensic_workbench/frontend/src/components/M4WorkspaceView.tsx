import React, { useEffect, useState } from 'react';
import { AlertTriangle, Play } from 'lucide-react';
import { workbenchApi } from '../api';
import { useWorkbenchFeedback } from '../state/FeedbackContext';
import { DemoSession, EvidenceItem, InspectorContext, M4PhaseId } from '../types';
import {
  EmptyStatePanel,
  ErrorRecoveryCard,
  OperationStateCard,
  PageHeader,
} from './FeedbackPrimitives';
import { CollapsibleSection, CopyValueButton, JsonViewer, PaginationControls, SimpleLineChart, StatTile, StatusBadge } from './ForensicBadges';
import { ForensicMediaViewer } from './ForensicMediaViewer';

const PRIMARY_TABS: Array<{ id: M4PhaseId; label: string }> = [
  { id: 'overview', label: 'Overview (P0–P13)' },
  { id: 'p6', label: 'Stabilize Video (P6)' },
  { id: 'p1', label: 'Manual Warp (P1)' },
  { id: 'p2', label: 'Image Match (P2)' },
  { id: 'p4', label: 'Reliability (P4)' },
  { id: 'p5', label: 'Timing & Masks (P5)' },
  { id: 'p7', label: 'Interlace Check (P7)' },
  { id: 'p3', label: 'Saved Audits & Archived' },
];

export const M4WorkspaceView: React.FC<{
  activeSession: DemoSession | null;
  activeEvidence: EvidenceItem | null;
  onInspect: (ctx: InspectorContext) => void;
  onNote: (msg: string) => void;
}> = ({ activeSession, activeEvidence, onInspect, onNote }) => {
  const { startJob, updateJob, finishJob } = useWorkbenchFeedback();
  const initialPhase = (() => {
    const p = new URLSearchParams(window.location.search).get('phase') as M4PhaseId | null;
    return p || 'overview';
  })();
  const [phaseTab, setPhaseTab] = useState<M4PhaseId>(initialPhase);
  const [archivedTab, setArchivedTab] = useState<M4PhaseId>(
    ['p0', 'p3', 'p8', 'p9', 'p10', 'p11', 'p12', 'p13'].includes(initialPhase) ? initialPhase : 'p3',
  );
  const [roadmap, setRoadmap] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [roadmapPage, setRoadmapPage] = useState(0);

  const [p1Params, setP1Params] = useState({ tx: 14, ty: -8, angle_deg: 3.5, scale_x: 1.0, scale_y: 1.0, use_synthetic: true, resize_factor: 1.0 });
  const [p1Res, setP1Res] = useState<any>(null);

  const [p2Params, setP2Params] = useState({ use_synthetic: true, synthetic_seed: 1001, synthetic_kind: 'affine', synthetic_noise: 2.0, partial_overlap: false, detector: 'sift', estimator: 'RANSAC' });
  const [p2Res, setP2Res] = useState<any>(null);

  const [p3Data, setP3Data] = useState<any>(null);
  const [p3Filter, setP3Filter] = useState<'all' | 'failed'>('all');
  const [p3Page, setP3Page] = useState(0);

  const [p4Params, setP4Params] = useState({ use_synthetic: true, synthetic_seed: 1001, detector: 'sift', force_wrong_estimate: false });
  const [p4Res, setP4Res] = useState<any>(null);

  const [p5Params, setP5Params] = useState({ max_frames: 24, osd_x0: 0, osd_y0: 0, osd_x1: 140, osd_y1: 28, use_osd: true });
  const [p5Res, setP5Res] = useState<any>(null);

  const [p6Res, setP6Res] = useState<any>(null);
  const [p6Detector, setP6Detector] = useState<'sift' | 'orb'>('sift');
  const [trajPage, setTrajPage] = useState(0);
  const [fullJob, setFullJob] = useState<any>(null);
  const [activeFeedbackId, setActiveFeedbackId] = useState<string | null>(null);
  const [fullHistory, setFullHistory] = useState<any[]>([]);
  const [fullHistPage, setFullHistPage] = useState(0);
  const [inspectIndex, setInspectIndex] = useState(0);
  const [inspectedFrame, setInspectedFrame] = useState<any>(null);
  const [fullCodec, setFullCodec] = useState<'h264' | 'h265'>('h264');
  const [fullInterlaceMode, setFullInterlaceMode] = useState<'auto' | 'reject'>('auto');
  const [fullInterpolatedView, setFullInterpolatedView] = useState<'none' | 'yadif' | 'bwdif'>('none');
  const [fullClahe, setFullClahe] = useState(true);
  const [fullUseOsd, setFullUseOsd] = useState(false);
  const [fullInferForeground, setFullInferForeground] = useState(false);
  const [fullDownconvert, setFullDownconvert] = useState(false);
  const [fullUseSubject, setFullUseSubject] = useState(false);
  const [fullSubjectRoi, setFullSubjectRoi] = useState('20,20,64,48');
  const [fullUseLens, setFullUseLens] = useState(false);
  const [fullLens, setFullLens] = useState<Record<string, string>>({
    fx: '', fy: '', cx: '', cy: '', k1: '', k2: '', k3: '', p1: '', p2: '', provenance: '',
  });
  const [fullUseRolling, setFullUseRolling] = useState(false);
  const [fullRolling, setFullRolling] = useState({
    readout_time_s: '', vx: '', vy: '', scan_direction: 'top_to_bottom', provenance: '',
  });

  const [p7Order, setP7Order] = useState<'tff' | 'bff' | 'progressive'>('tff');
  const [p7Res, setP7Res] = useState<any>(null);

  useEffect(() => {
    workbenchApi.m4Roadmap().then(setRoadmap).catch(() => {});
    workbenchApi.m4FullVideoHistory().then((result) => setFullHistory(result.jobs || [])).catch(() => {});
  }, []);

  useEffect(() => {
    if (!fullJob?.job_id || !['QUEUED', 'RUNNING', 'CANCEL_REQUESTED'].includes(fullJob.status)) return;
    const timer = window.setInterval(() => {
      workbenchApi.m4FullVideoStatus(fullJob.job_id).then((nextJob) => {
        setFullJob(nextJob);
        if (activeFeedbackId) {
          const done = Number(nextJob.processed_frames || 0);
          const total = Number(nextJob.total_frames || 0);
          const pct = total > 0 ? Math.min(99.5, (done / total) * 100) : null;
          if (nextJob.status === 'COMPLETE') {
            finishJob(activeFeedbackId, 'completed', { framesDone: nextJob.frame_count, framesTotal: nextJob.frame_count, progressPct: 100 });
            setActiveFeedbackId(null);
            onNote(`Full-video stabilization completed (${nextJob.frame_count} frames)`);
          } else if (nextJob.status === 'CANCELLED') {
            finishJob(activeFeedbackId, 'cancelled', { stage: 'Cancelled cleanly before completion' });
            setActiveFeedbackId(null);
          } else if (nextJob.status === 'FAILED') {
            finishJob(activeFeedbackId, 'failed', { errorMessage: nextJob.reason || 'Full-video job failed' });
            setActiveFeedbackId(null);
          } else {
            updateJob(activeFeedbackId, {
              status: nextJob.status === 'QUEUED' ? 'queued' : 'processing',
              stage: nextJob.stage || 'Stabilizing video frames',
              framesDone: done,
              framesTotal: total || null,
              progressPct: pct,
              cancelRequested: nextJob.status === 'CANCEL_REQUESTED',
            });
          }
        }
      }).catch((e) => {
        setFullJob({ ...fullJob, status: 'STATUS_ERROR', reason: e.message });
      });
    }, 1500);
    return () => window.clearInterval(timer);
  }, [fullJob?.job_id, fullJob?.status, activeFeedbackId]);

  useEffect(() => {
    if ((phaseTab === 'p3' || archivedTab === 'p3') && !p3Data) {
      workbenchApi.m4P3Songdo().then(setP3Data).catch(() => {});
    }
  }, [phaseTab, archivedTab, p3Data]);

  const phaseMeta = (id: string) => roadmap?.phases?.find((p: any) => p.phase.toLowerCase() === id.toLowerCase());
  const isArchivedView = ['p0', 'p3', 'p8', 'p9', 'p10', 'p11', 'p12', 'p13'].includes(phaseTab);

  const selectPhaseFromRoadmap = (id: M4PhaseId) => {
    if (['p0', 'p3', 'p8', 'p9', 'p10', 'p11', 'p12', 'p13'].includes(id)) {
      setArchivedTab(id);
      setPhaseTab(id);
    } else {
      setPhaseTab(id);
    }
  };

  const runP1 = async () => {
    setBusy(true);
    setErrorMsg(null);
    const jid = startJob({ module: 'M4-P1', operation: 'Manual Reference Warp', stage: 'Computing exact inverse homography warp' });
    try {
      const res = await workbenchApi.m4P1Transform({
        ...p1Params,
        resize_factor: p1Params.resize_factor === 1 ? null : p1Params.resize_factor,
        session_id: activeSession?.session_id,
        evidence_id: activeEvidence?.evidence_id,
      });
      setP1Res(res);
      finishJob(jid, 'completed');
      onInspect({ title: 'Reference Transform (P1)', matrix: res.forward_matrix, metadata: { round_trip_px: res.round_trip_max_error_px }, rawJson: res });
      onNote(`Reference warp completed (round-trip ${res.round_trip_max_error_px} px)`);
    } catch (e: any) {
      setErrorMsg(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  const runP2 = async () => {
    setBusy(true);
    setErrorMsg(null);
    const jid = startJob({ module: 'M4-P2', operation: `Image Match (${p2Params.detector.toUpperCase()})`, stage: 'Matching keypoints & estimating homography' });
    try {
      const res = await workbenchApi.m4P2Register({
        ...p2Params,
        session_id: activeSession?.session_id,
        evidence_id: activeEvidence?.evidence_id,
      });
      setP2Res(res);
      finishJob(jid, 'completed');
      onInspect({ title: `Feature Registration (${res.detector.toUpperCase()})`, subtitle: res.status, matrix: res.homography_matrix, rawJson: res });
      onNote(`Image matching completed: ${res.inlier_count}/${res.match_count} inliers`);
    } catch (e: any) {
      setErrorMsg(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  const runP4 = async () => {
    setBusy(true);
    setErrorMsg(null);
    const jid = startJob({ module: 'M4-P4', operation: 'Alignment Reliability Check', stage: 'Scoring correlation, ECC & overlap' });
    try {
      const res = await workbenchApi.m4P4Evaluate({ ...p4Params, session_id: activeSession?.session_id, evidence_id: activeEvidence?.evidence_id });
      setP4Res(res);
      finishJob(jid, 'completed');
      onInspect({ title: 'Alignment Reliability (P4)', subtitle: res.decision_status, rawJson: res });
      onNote(`Reliability evaluation: ${res.decision_status}`);
    } catch (e: any) {
      setErrorMsg(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  const runP5 = async () => {
    if (!activeSession || !activeEvidence) return;
    setBusy(true);
    setErrorMsg(null);
    const jid = startJob({ module: 'M4-P5', operation: 'Masks & Timing Events', stage: 'Evaluating OSD mask & temporal cuts' });
    try {
      const res = await workbenchApi.m4P5Temporal({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        max_frames: p5Params.max_frames,
        osd_roi: p5Params.use_osd ? [p5Params.osd_x0, p5Params.osd_y0, p5Params.osd_x1, p5Params.osd_y1] : null,
      });
      setP5Res(res);
      finishJob(jid, 'completed', { framesDone: res.frames_analyzed, framesTotal: res.frames_analyzed });
      onInspect({ title: 'OSD Masks & Timing Events (P5)', metadata: res.events_report, rawJson: res });
      onNote(`Analyzed ${res.frames_analyzed} frames for timing events and masks`);
    } catch (e: any) {
      setErrorMsg(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  const runP6 = async () => {
    if (!activeSession || !activeEvidence) return;
    setBusy(true);
    setErrorMsg(null);
    const jid = startJob({ module: 'M4-P6', operation: 'Quick Clip Stabilization', stage: 'Aligning 24 frames to static reference' });
    try {
      const res = await workbenchApi.m4P6Stabilize({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        max_frames: 24,
        detector: p6Detector,
      });
      setP6Res(res);
      setTrajPage(0);
      finishJob(jid, res.rejected_count > 0 ? 'completed_with_warnings' : 'completed', {
        framesDone: res.frames_total,
        framesTotal: res.frames_total,
      });
      onInspect({ title: 'Quick Stabilization (P6)', metadata: res.common_valid_crop, rawJson: res.common_valid_crop });
      onNote(`Quick stabilization complete (${res.accepted_count}/${res.frames_total} accepted)`);
    } catch (e: any) {
      setErrorMsg(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  const runFullVideo = async () => {
    if (!activeSession || !activeEvidence) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const subjectParts = fullUseSubject ? fullSubjectRoi.split(',').map((value) => Number(value.trim())) : null;
      if (subjectParts && (subjectParts.length !== 4 || subjectParts.some((value) => !Number.isInteger(value)))) {
        throw new Error('Subject ROI must be x,y,width,height as four integers');
      }
      const numberField = (value: string, name: string) => {
        if (!value.trim() || !Number.isFinite(Number(value))) throw new Error(`${name} must be a finite number`);
        return Number(value);
      };
      const lens = fullUseLens
        ? {
            fx: numberField(fullLens.fx, 'fx'),
            fy: numberField(fullLens.fy, 'fy'),
            cx: numberField(fullLens.cx, 'cx'),
            cy: numberField(fullLens.cy, 'cy'),
            k1: numberField(fullLens.k1, 'k1'),
            k2: numberField(fullLens.k2, 'k2'),
            k3: numberField(fullLens.k3, 'k3'),
            p1: numberField(fullLens.p1, 'p1'),
            p2: numberField(fullLens.p2, 'p2'),
            provenance: fullLens.provenance.trim(),
          }
        : null;
      const rolling = fullUseRolling
        ? {
            readout_time_s: numberField(fullRolling.readout_time_s, 'readout time'),
            velocity_xy: [numberField(fullRolling.vx, 'motion vx'), numberField(fullRolling.vy, 'motion vy')],
            scan_direction: fullRolling.scan_direction,
            provenance: fullRolling.provenance.trim(),
          }
        : null;
      if (lens && (!lens.provenance || lens.fx <= 0 || lens.fy <= 0)) throw new Error('Lens calibration needs positive focal lengths and a provenance label');
      if (rolling && (!rolling.provenance || rolling.readout_time_s <= 0)) throw new Error('Rolling-shutter correction needs positive readout time and a provenance label');
      const job = await workbenchApi.m4FullVideoStart({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        playback_codec: fullCodec,
        interlace_mode: fullInterlaceMode,
        interpolated_view_filter: fullInterpolatedView === 'none' ? null : fullInterpolatedView,
        clahe_gamma: fullClahe,
        infer_foreground: fullInferForeground,
        allow_high_bit_depth_downconversion: fullDownconvert,
        osd_roi: fullUseOsd ? [p5Params.osd_x0, p5Params.osd_y0, p5Params.osd_x1 - p5Params.osd_x0, p5Params.osd_y1 - p5Params.osd_y0] : null,
        subject_roi: subjectParts,
        lens_calibration: lens,
        rolling_shutter_calibration: rolling,
      });
      setFullJob(job);
      const fbId = startJob({
        module: 'M4',
        operation: 'Full-Video Stabilization',
        stage: job.stage || 'Queued for full-video stabilization',
        framesTotal: activeEvidence.nb_frames,
        cancellable: true,
        onCancel: () => workbenchApi.m4FullVideoCancel(job.job_id).then(setFullJob),
      });
      setActiveFeedbackId(fbId);
      onNote(`Full-video stabilization job ${job.job_id} queued`);
    } catch (e: any) {
      setErrorMsg(e.message);
      onNote(`Full-video job error: ${e.message}`);
    } finally {
      setBusy(false);
    }
  };

  const cancelFullVideo = async () => {
    if (!fullJob?.job_id) return;
    try {
      setFullJob(await workbenchApi.m4FullVideoCancel(fullJob.job_id));
      onNote(`Cancellation requested for job ${fullJob.job_id}`);
    } catch (e: any) {
      setErrorMsg(e.message);
    }
  };

  const inspectFullFrame = async () => {
    if (!fullJob?.job_id) return;
    try {
      const result = await workbenchApi.m4FullVideoFrame(fullJob.job_id, inspectIndex);
      setInspectedFrame(result);
      onInspect({
        title: `Frame #${inspectIndex} Transform & Reliability`,
        matrix: result.frame.estimated_reference_to_current,
        rawJson: result.frame,
      });
    } catch (e: any) {
      setErrorMsg(e.message);
    }
  };

  const refreshFullHistory = async () => {
    try {
      const result = await workbenchApi.m4FullVideoHistory();
      setFullHistory(result.jobs || []);
    } catch (e: any) {
      setErrorMsg(e.message);
    }
  };

  const runP7 = async () => {
    if (!activeSession || !activeEvidence) return;
    setBusy(true);
    setErrorMsg(null);
    const jid = startJob({ module: 'M4-P7', operation: 'Interlace Field Check', stage: 'Computing combing score & field split' });
    try {
      const res = await workbenchApi.m4P7Interlace({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        frame_index: 0,
        declared_order: p7Order,
      });
      setP7Res(res);
      finishJob(jid, 'completed_with_warnings');
      onInspect({ title: 'Interlace Field Separation (P7)', metadata: { comb_score: res.comb_score, order_status: res.order_status }, rawJson: res });
      onNote(`Field check completed (comb score = ${res.comb_score})`);
    } catch (e: any) {
      setErrorMsg(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  const phases = roadmap?.phases || [];
  const pagedPhases = phases.slice(roadmapPage * 7, (roadmapPage + 1) * 7);
  const fullTraj = p6Res?.trajectory || [];
  const pagedTraj = fullTraj.slice(trajPage * 7, (trajPage + 1) * 7);
  const pagedFullHistory = fullHistory.slice(fullHistPage * 7, (fullHistPage + 1) * 7);
  const filteredP3 = (p3Data?.pair_rows || []).filter((r: any) => p3Filter === 'all' || r.offset_0_failed);
  const pagedP3 = filteredP3.slice(p3Page * 7, (p3Page + 1) * 7);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Restrained Secondary Tool Switcher */}
      <div className="panel" style={{ padding: 10, display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center' }} role="tablist" aria-label="Geometry and stabilization tools">
        {PRIMARY_TABS.map((t) => {
          const active = t.id === 'p3' ? isArchivedView : phaseTab === t.id;
          return (
            <button
              type="button"
              key={t.id}
              role="tab"
              aria-selected={active}
              className={`btn btn-sm ${active ? 'btn-primary' : ''}`}
              onClick={() => {
                setErrorMsg(null);
                t.id === 'p3' ? selectPhaseFromRoadmap(archivedTab) : setPhaseTab(t.id);
              }}
            >
              {t.label}
            </button>
          );
        })}
      </div>

      {errorMsg && (
        <ErrorRecoveryCard error={errorMsg} contextLabel="Geometry tool" onDismiss={() => setErrorMsg(null)} />
      )}

      {/* OVERVIEW */}
      {phaseTab === 'overview' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <PageHeader
            title="Stabilize & Geometry Tools (M4)"
            description="Select Stabilize Video (P6) for full-clip jitter removal, or open individual registration, reliability, masking, and archived phase audits."
            actions={
              <button type="button" className="btn btn-primary" onClick={() => setPhaseTab('p6')}>
                <Play size={15} aria-hidden="true" /> Open Stabilize Video
              </button>
            }
          />
          <div className="panel" style={{ padding: 14, overflow: 'auto' }}>
            <table className="dense-table">
              <thead><tr><th>Phase</th><th>Capability</th><th>Gate Status</th><th>Access</th><th>Summary</th></tr></thead>
              <tbody>
                {pagedPhases.map((p: any) => (
                  <tr key={p.phase} onClick={() => selectPhaseFromRoadmap(p.phase.toLowerCase() as M4PhaseId)} style={{ cursor: 'pointer' }}>
                    <td className="mono" style={{ fontWeight: 600 }}>{p.phase}</td>
                    <td style={{ fontWeight: 500 }}>{p.title}</td>
                    <td><StatusBadge label={p.status} tone={p.badge_tone} /></td>
                    <td>{p.executable_in_workbench ? 'Interactive' : 'Read-Only'}</td>
                    <td style={{ color: 'var(--text-secondary)', fontSize: 13 }}>{p.summary}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <PaginationControls page={roadmapPage} pageSize={7} totalItems={phases.length} onPageChange={setRoadmapPage} />
          </div>
        </div>
      )}

      {/* P6 STABILIZATION */}
      {phaseTab === 'p6' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <PageHeader
            title="Stabilize Footage (P6)"
            description="Aligns frames cleanly to a stable reference while excluding unreliable frames and recording valid-region borders."
            classification="Local Simulated Custody · Frame Rejections Disclosed"
            classificationTone="amber"
            actions={
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <button type="button" className="btn" disabled={!activeSession || !activeEvidence || busy} onClick={runP6}>
                  Quick 24-Frame Preview
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={!activeSession || !activeEvidence || busy || ['QUEUED', 'RUNNING', 'CANCEL_REQUESTED'].includes(fullJob?.status)}
                  onClick={runFullVideo}
                >
                  <Play size={15} aria-hidden="true" /> Stabilize Full Video (MP4)
                </button>
              </div>
            }
          />

          {!activeEvidence && (
            <EmptyStatePanel
              kind="no_footage"
              title="No footage loaded"
              description="Load a video in Load & Review Footage to stabilize camera motion across the clip."
            />
          )}

          {/* Level 2: Calibration, Masks & Export Settings (Collapsed until needed!) */}
          {activeEvidence && (
            <CollapsibleSection title="Advanced Settings: Calibration, Masks, Interlacing & Output Codec">
              <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 12 }}>
                  <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Output Video Codec</span>
                    <select className="input" value={fullCodec} onChange={(e) => setFullCodec(e.target.value as 'h264' | 'h265')}>
                      <option value="h264">H.264 MP4 (Universal)</option>
                      <option value="h265">H.265 MP4 (Archival)</option>
                    </select>
                  </label>
                  <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Quick Preview Feature Detector</span>
                    <select className="input" value={p6Detector} onChange={(e) => setP6Detector(e.target.value as 'sift' | 'orb')}>
                      <option value="sift">SIFT (Recommended)</option>
                      <option value="orb">ORB (Diagnostic Only)</option>
                    </select>
                  </label>
                  <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Interlace Field Handling</span>
                    <select className="input" value={fullInterlaceMode} onChange={(e) => setFullInterlaceMode(e.target.value as 'auto' | 'reject')}>
                      <option value="auto">Separate declared fields cleanly</option>
                      <option value="reject">Reject interlaced footage</option>
                    </select>
                  </label>
                  <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Optional Viewing Deinterlace</span>
                    <select className="input" value={fullInterpolatedView} onChange={(e) => setFullInterpolatedView(e.target.value as 'none' | 'yadif' | 'bwdif')}>
                      <option value="none">None (Evidentiary fields only)</option>
                      <option value="yadif">YADIF viewing copy</option>
                      <option value="bwdif">BWDIF viewing copy</option>
                    </select>
                  </label>
                </div>

                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 8 }}>
                  <label className="checkbox-row"><input type="checkbox" checked={fullClahe} onChange={(e) => setFullClahe(e.target.checked)} /> Apply M3 CLAHE contrast aid</label>
                  <label className="checkbox-row"><input type="checkbox" checked={fullUseOsd} onChange={(e) => setFullUseOsd(e.target.checked)} /> Exclude timestamp OSD box</label>
                  <label className="checkbox-row"><input type="checkbox" checked={fullInferForeground} onChange={(e) => setFullInferForeground(e.target.checked)} /> Infer moving foreground mask</label>
                  <label className="checkbox-row"><input type="checkbox" checked={fullDownconvert} onChange={(e) => setFullDownconvert(e.target.checked)} /> Permit 10-bit to 8-bit MP4 export</label>
                  <label className="checkbox-row"><input type="checkbox" checked={fullUseSubject} onChange={(e) => setFullUseSubject(e.target.checked)} /> Subject-locked crop sequence</label>
                  <label className="checkbox-row"><input type="checkbox" checked={fullUseLens} onChange={(e) => setFullUseLens(e.target.checked)} /> Supply camera lens calibration</label>
                  <label className="checkbox-row"><input type="checkbox" checked={fullUseRolling} onChange={(e) => setFullUseRolling(e.target.checked)} /> Supply rolling-shutter model</label>
                </div>

                {fullUseSubject && (
                  <label style={{ display: 'flex', flexDirection: 'column', gap: 4, maxWidth: 260 }}>
                    <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>Subject ROI (x,y,width,height)</span>
                    <input className="input mono" value={fullSubjectRoi} onChange={(e) => setFullSubjectRoi(e.target.value)} />
                  </label>
                )}

                {fullUseLens && (
                  <div className="panel" style={{ padding: 12 }}>
                    <div style={{ fontSize: 13, color: 'var(--text-secondary)', marginBottom: 8 }}>Supplied Camera Calibration Parameters</div>
                    <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                      {Object.keys(fullLens).map((name) => (
                        <input
                          key={name}
                          className="input mono"
                          style={{ width: 110 }}
                          aria-label={`Lens ${name}`}
                          placeholder={name}
                          value={fullLens[name]}
                          onChange={(e) => setFullLens({ ...fullLens, [name]: e.target.value })}
                        />
                      ))}
                    </div>
                  </div>
                )}

                {fullUseRolling && (
                  <div className="panel" style={{ padding: 12, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                    {(['readout_time_s', 'vx', 'vy', 'provenance'] as const).map((name) => (
                      <input
                        key={name}
                        className="input mono"
                        style={{ width: 150 }}
                        aria-label={`Rolling shutter ${name}`}
                        placeholder={name}
                        value={fullRolling[name]}
                        onChange={(e) => setFullRolling({ ...fullRolling, [name]: e.target.value })}
                      />
                    ))}
                    <select className="input" aria-label="Scan direction" value={fullRolling.scan_direction} onChange={(e) => setFullRolling({ ...fullRolling, scan_direction: e.target.value })}>
                      <option value="top_to_bottom">Top to bottom</option>
                      <option value="bottom_to_top">Bottom to top</option>
                    </select>
                  </div>
                )}
              </div>
            </CollapsibleSection>
          )}

          {/* Full-Video Job Progress & Results */}
          {fullJob && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <OperationStateCard
                state={
                  fullJob.status === 'COMPLETE'
                    ? 'completed'
                    : fullJob.status === 'FAILED' || fullJob.status === 'STATUS_ERROR'
                      ? 'failed'
                      : fullJob.status === 'CANCELLED'
                        ? 'cancelled'
                        : fullJob.status === 'QUEUED'
                          ? 'queued'
                          : 'processing'
                }
                title={`Full-Video Stabilization Job (${fullJob.job_id})`}
                detail={fullJob.reason || fullJob.stage || 'Running stabilization pipeline'}
                progressPct={fullJob.total_frames ? (Number(fullJob.processed_frames || 0) / fullJob.total_frames) * 100 : null}
                framesDone={fullJob.processed_frames}
                framesTotal={fullJob.total_frames}
                cancelRequested={fullJob.status === 'CANCEL_REQUESTED'}
                onCancel={['QUEUED', 'RUNNING'].includes(fullJob.status) ? cancelFullVideo : undefined}
              />

              {fullJob.status === 'COMPLETE' && (
                <>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
                    <StatTile label="Frames Processed" value={fullJob.frame_count} tone="green" />
                    <StatTile label="Timestamp Verdict" value={fullJob.timestamp_verdict} />
                    <StatTile label="Bundle Integrity" value={fullJob.verification?.status || 'Recorded'} tone="amber" />
                    <StatTile
                      label="Retained Coverage"
                      value={fullJob.common_valid_crop ? `${(100 * fullJob.common_valid_crop.retained_fraction).toFixed(1)}%` : '-'}
                    />
                  </div>

                  <ForensicMediaViewer
                    sessionId={activeSession?.session_id}
                    evidence={activeEvidence?.sha256 === fullJob.source_sha256 ? activeEvidence : null}
                    processedVideoUrl={fullJob.playback_url}
                    initialMode="sync_playback"
                    onArtifactNote={onNote}
                  />

                  <div className="panel" style={{ padding: 14, display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center' }}>
                    <strong style={{ fontSize: 13.5 }}>Verified Outputs:</strong>
                    <a href={fullJob.playback_url} download>Playback MP4</a>
                    <a href={fullJob.lossless_url} download>Lossless Archive</a>
                    <a href={fullJob.provenance_url} target="_blank" rel="noreferrer">Signed Provenance</a>
                    <a href={fullJob.frame_ledger_url} download>Frame Ledger</a>
                    <a href={fullJob.source_bundle_url} download>Source Bundle</a>
                  </div>

                  <CollapsibleSection title="Show Frame Transform Matrices & Reliability Diagnostics">
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                      <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
                        <label style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                          <span>Frame Index</span>
                          <input
                            className="input mono"
                            type="number"
                            min={0}
                            max={Math.max(0, fullJob.frame_count - 1)}
                            value={inspectIndex}
                            onChange={(e) => setInspectIndex(Number(e.target.value))}
                            style={{ width: 90 }}
                          />
                        </label>
                        <button type="button" className="btn" onClick={inspectFullFrame}>Inspect Transform & Mask</button>
                      </div>
                      {inspectedFrame && (
                        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
                          <JsonViewer
                            data={{
                              action: inspectedFrame.frame.action,
                              decision: inspectedFrame.frame.decision,
                              events: inspectedFrame.frame.events,
                              reference_to_current: inspectedFrame.frame.estimated_reference_to_current,
                            }}
                            maxHeight={260}
                          />
                          <div className="panel-elevated" style={{ padding: 10, textAlign: 'center' }}>
                            <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginBottom: 6 }}>
                              Valid Source Pixels (White) vs Masked Borders (Black)
                            </div>
                            <img src={inspectedFrame.mask_url} alt="Valid-pixel mask" style={{ maxWidth: '100%', maxHeight: 240, objectFit: 'contain' }} />
                          </div>
                        </div>
                      )}
                    </div>
                  </CollapsibleSection>
                </>
              )}
            </div>
          )}

          {/* Quick 24-frame Stabilization Results */}
          {p6Res && (
            <>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: 12 }}>
                <StatTile label="Accepted Frames" value={`${p6Res.accepted_count} / ${p6Res.frames_total}`} tone="green" />
                <StatTile label="Excluded (Unreliable)" value={p6Res.rejected_count} tone={p6Res.rejected_count ? 'amber' : 'default'} />
                <StatTile label="Lost Border Fraction" value={p6Res.common_valid_crop?.lost_fraction ?? '-'} />
                <StatTile label="Runtime" value={`${p6Res.duration_ms} ms`} />
              </div>

              <ForensicMediaViewer
                sessionId={activeSession?.session_id}
                evidence={activeEvidence}
                processedVideoUrl={p6Res.stabilized_video?.url}
                originalImageUrl={p6Res.sample_original.url}
                processedImageUrl={p6Res.sample_stabilized.url}
                maskImageUrl={p6Res.sample_mask.url}
                initialMode="sync_playback"
                onArtifactNote={onNote}
              />

              <CollapsibleSection title="Show Motion Trajectory Chart & Per-Frame Decisions">
                <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                  <p style={{ margin: 0, fontSize: 13, color: 'var(--status-warning)' }}>{p6Res.scope_disclosure}</p>
                  <SimpleLineChart
                    title="Measured Camera Motion (px & deg)"
                    xLabels={p6Res.trajectory.map((t: any) => t.frame_index)}
                    series={[
                      { name: 'dx (px)', color: '#D9D9D9', values: p6Res.trajectory.map((t: any) => t.tx_px) },
                      { name: 'dy (px)', color: '#D0B078', values: p6Res.trajectory.map((t: any) => t.ty_px) },
                      { name: 'rot (deg)', color: '#82B398', values: p6Res.trajectory.map((t: any) => t.rotation_deg) },
                    ]}
                  />
                  <table className="dense-table mono">
                    <thead><tr><th>Frame</th><th>Decision</th><th>dx / dy</th><th>Rot</th><th>Reason</th></tr></thead>
                    <tbody>
                      {pagedTraj.map((t: any) => (
                        <tr key={t.frame_index}>
                          <td>{t.frame_index}</td><td>{t.stabilize_action}</td>
                          <td>{t.tx_px}, {t.ty_px}</td><td>{t.rotation_deg}°</td><td>{t.reasons?.join('; ') || '-'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <PaginationControls page={trajPage} pageSize={7} totalItems={fullTraj.length} onPageChange={setTrajPage} />
                </div>
              </CollapsibleSection>
            </>
          )}

          {fullHistory.length > 0 && (
            <CollapsibleSection title="Saved Stabilization Job History" badge={`${fullHistory.length} jobs`}>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                  <button type="button" className="btn btn-sm" onClick={refreshFullHistory}>Refresh History</button>
                </div>
                <table className="dense-table mono">
                  <thead><tr><th>Job ID</th><th>Status</th><th>Frames</th><th>Started</th><th>Action</th></tr></thead>
                  <tbody>
                    {pagedFullHistory.map((item) => (
                      <tr key={item.job_id}>
                        <td>{item.job_id}</td>
                        <td><StatusBadge label={item.status} /></td>
                        <td>{item.frame_count ?? '?'}</td>
                        <td>{item.started_utc || 'Unknown'}</td>
                        <td>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => workbenchApi.m4FullVideoStatus(item.job_id).then((job) => { setFullJob(job); setInspectedFrame(null); setInspectIndex(0); })}
                          >
                            Open
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <PaginationControls page={fullHistPage} pageSize={7} totalItems={fullHistory.length} onPageChange={setFullHistPage} />
              </div>
            </CollapsibleSection>
          )}
        </div>
      )}

      {/* P1 MANUAL WARP */}
      {phaseTab === 'p1' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <PageHeader
            title="Manual Transform & Reference Warp (P1)"
            description="Test deterministic translation, rotation, and scale transforms using the pixel-exact P1 reference renderer."
            actions={<button type="button" className="btn btn-primary" onClick={runP1} disabled={busy}><Play size={15} aria-hidden="true" /> Run Warp</button>}
          />
          <div className="panel" style={{ padding: 14, display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: 12 }}>
            <label style={{ fontSize: 13 }}>Input Source
              <select className="input" style={{ width: '100%', marginTop: 4 }} value={p1Params.use_synthetic ? 'syn' : 'vid'} onChange={(e) => setP1Params({ ...p1Params, use_synthetic: e.target.value === 'syn' })}>
                <option value="syn">Synthetic Scene</option>
                <option value="vid" disabled={!activeEvidence}>Active Video Frame 0</option>
              </select>
            </label>
            <label style={{ fontSize: 13 }}>Shift X (px) <input type="number" className="input mono" style={{ width: '100%', marginTop: 4 }} value={p1Params.tx} onChange={(e) => setP1Params({ ...p1Params, tx: Number(e.target.value) })} /></label>
            <label style={{ fontSize: 13 }}>Shift Y (px) <input type="number" className="input mono" style={{ width: '100%', marginTop: 4 }} value={p1Params.ty} onChange={(e) => setP1Params({ ...p1Params, ty: Number(e.target.value) })} /></label>
            <label style={{ fontSize: 13 }}>Rotate (deg) <input type="number" className="input mono" style={{ width: '100%', marginTop: 4 }} step={0.5} value={p1Params.angle_deg} onChange={(e) => setP1Params({ ...p1Params, angle_deg: Number(e.target.value) })} /></label>
            <label style={{ fontSize: 13 }}>Scale X <input type="number" className="input mono" style={{ width: '100%', marginTop: 4 }} step={0.05} value={p1Params.scale_x} onChange={(e) => setP1Params({ ...p1Params, scale_x: Number(e.target.value) })} /></label>
          </div>
          {p1Res && (
            <>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
                <StatTile label="Round-Trip Accuracy" value={`${p1Res.round_trip_max_error_px.toExponential(2)} px`} tone="green" />
                <StatTile label="Valid Region" value={`${(p1Res.valid_fraction * 100).toFixed(1)}%`} />
                <div className="panel-elevated" style={{ padding: '12px 14px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <div><div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>Replay Hash</div><div className="mono">{p1Res.replay_result_sha256.slice(0, 14)}...</div></div>
                  <CopyValueButton value={p1Res.replay_result_sha256} label="Copy" />
                </div>
              </div>
              <ForensicMediaViewer
                sessionId={activeSession?.session_id}
                evidence={activeEvidence}
                originalImageUrl={p1Res.source_image.url}
                processedImageUrl={p1Res.rendered_combined.url}
                maskImageUrl={p1Res.validity_mask_image.url}
                initialMode="slider"
                onArtifactNote={onNote}
              />
              <CollapsibleSection title="Show Technical Details (3x3 Matrix & Step Renders)">
                <JsonViewer data={{ forward_matrix: p1Res.forward_matrix }} maxHeight={160} />
              </CollapsibleSection>
            </>
          )}
        </div>
      )}

      {/* P2 IMAGE MATCHING */}
      {phaseTab === 'p2' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <PageHeader
            title="Feature Matching & Alignment (P2)"
            description={p2Params.detector === 'sift' ? 'Matches SIFT features and estimates a 2D homography between frame pairs.' : 'Warning: ORB failed P2.5 accuracy gates and is exposed strictly for diagnostic comparison.'}
            classification={p2Params.detector === 'orb' ? 'ORB Diagnostic Only (Rejected)' : undefined}
            classificationTone={p2Params.detector === 'orb' ? 'red' : 'slate'}
            actions={<button type="button" className="btn btn-primary" onClick={runP2} disabled={busy}><Play size={15} aria-hidden="true" /> Run Matching</button>}
          />
          <div className="panel" style={{ padding: 14, display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: 12 }}>
            <label style={{ fontSize: 13 }}>Frame Pair
              <select className="input" style={{ width: '100%', marginTop: 4 }} value={p2Params.use_synthetic ? 'syn' : 'vid'} onChange={(e) => setP2Params({ ...p2Params, use_synthetic: e.target.value === 'syn' })}>
                <option value="syn">Synthetic Pair</option>
                <option value="vid" disabled={!activeEvidence}>Active Video F0 vs F1</option>
              </select>
            </label>
            <label style={{ fontSize: 13 }}>Detector
              <select className="input" style={{ width: '100%', marginTop: 4 }} value={p2Params.detector} onChange={(e) => setP2Params({ ...p2Params, detector: e.target.value })}>
                <option value="sift">SIFT (Primary)</option>
                <option value="orb">ORB (Diagnostic Only)</option>
              </select>
            </label>
            <label style={{ fontSize: 13 }}>Estimator
              <select className="input" style={{ width: '100%', marginTop: 4 }} value={p2Params.estimator} onChange={(e) => setP2Params({ ...p2Params, estimator: e.target.value })}>
                <option value="RANSAC">RANSAC</option>
                <option value="USAC">USAC</option>
              </select>
            </label>
            <label style={{ fontSize: 13 }}>Motion Model
              <select className="input" style={{ width: '100%', marginTop: 4 }} value={p2Params.synthetic_kind} onChange={(e) => setP2Params({ ...p2Params, synthetic_kind: e.target.value })}>
                <option value="translation">translation</option>
                <option value="rotation">rotation</option>
                <option value="scale">scale</option>
                <option value="affine">affine</option>
                <option value="projective">projective</option>
              </select>
            </label>
          </div>
          {p2Res && (
            <>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
                <StatTile label="Status" value={p2Res.status} tone={p2Res.status === 'ESTIMATED' ? 'green' : 'red'} />
                <StatTile label="Inlier Matches" value={`${p2Res.inlier_count} / ${p2Res.match_count}`} />
                <StatTile label="Inlier Error (RMSE)" value={p2Res.rmse_inlier_residual_px ? `${p2Res.rmse_inlier_residual_px.toFixed(3)} px` : '-'} />
                <StatTile label="Ground-Truth Error" value={p2Res.ground_truth_available ? `${p2Res.geometric_four_corner_rms_px} px` : 'N/A on video'} />
              </div>
              <div className="panel" style={{ padding: 14 }}>
                <div style={{ fontWeight: 600, marginBottom: 8 }}>Keypoint Matches</div>
                <img src={p2Res.matches_visualization.url} alt="Keypoint match visualization" style={{ width: '100%', maxHeight: 320, objectFit: 'contain', background: 'var(--bg-canvas)' }} />
              </div>
              <CollapsibleSection title="Show Aligned Frame & Difference Heatmap">
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
                  {p2Res.aligned_image && <img src={p2Res.aligned_image.url} alt="Aligned frame" style={{ width: '100%', maxHeight: 240, objectFit: 'contain', background: 'var(--bg-canvas)' }} />}
                  {p2Res.difference_image && <img src={p2Res.difference_image.url} alt="Difference frame" style={{ width: '100%', maxHeight: 240, objectFit: 'contain', background: 'var(--bg-canvas)' }} />}
                </div>
              </CollapsibleSection>
            </>
          )}
        </div>
      )}

      {/* P4 RELIABILITY */}
      {phaseTab === 'p4' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <PageHeader
            title="Alignment Reliability Scorer (P4)"
            description="Measures correlation, ECC convergence, overlap, and ambiguity to reject unreliable geometric transforms."
            actions={
              <div style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
                <label className="checkbox-row">
                  <input type="checkbox" checked={p4Params.force_wrong_estimate} onChange={(e) => setP4Params({ ...p4Params, force_wrong_estimate: e.target.checked })} />
                  <span>Simulate Wrong Estimate</span>
                </label>
                <button type="button" className="btn btn-primary" onClick={runP4} disabled={busy}><Play size={15} aria-hidden="true" /> Evaluate Reliability</button>
              </div>
            }
          />
          {p4Res && (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
              <StatTile label="Decision" value={p4Res.decision_status} tone={p4Res.reliable ? 'green' : 'red'} />
              <StatTile label="Correlation" value={p4Res.raw_diagnostics?.correlation?.toFixed(3) ?? '-'} />
              <StatTile label="Overlap" value={p4Res.raw_diagnostics?.overlap !== undefined ? `${(p4Res.raw_diagnostics.overlap * 100).toFixed(1)}%` : '-'} />
              <StatTile label="Rejection Codes" value={p4Res.reasons?.length || 0} tone={p4Res.reasons?.length ? 'amber' : 'green'} />
            </div>
          )}
          <CollapsibleSection title="Show 2,400-Case Confusion Baseline & Raw Diagnostics">
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
              <table className="dense-table mono">
                <tbody>
                  <tr><td>True Reliable (TR)</td><td>{roadmap?.p4_summary?.confusion?.TR ?? 677}</td></tr>
                  <tr><td>False Reliable (FR, &lt;1%)</td><td>{roadmap?.p4_summary?.confusion?.FR ?? 0}</td></tr>
                  <tr><td>False Unreliable (FU)</td><td>{roadmap?.p4_summary?.confusion?.FU ?? 24}</td></tr>
                  <tr><td>True Unreliable (TU)</td><td>{roadmap?.p4_summary?.confusion?.TU ?? 1699}</td></tr>
                </tbody>
              </table>
              <JsonViewer data={p4Res?.raw_diagnostics || { hint: 'Evaluate reliability above to populate metrics' }} maxHeight={200} />
            </div>
          </CollapsibleSection>
        </div>
      )}

      {/* P5 TEMPORAL & MASKS */}
      {phaseTab === 'p5' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <PageHeader
            title="OSD Masks & Timing Events (P5)"
            description="Excludes timestamp burn-in corners, infers moving regions, and flags duplicate frames, gaps, and scene cuts."
            actions={
              <button type="button" className="btn btn-primary" disabled={!activeSession || !activeEvidence || busy} onClick={runP5}>
                <Play size={15} aria-hidden="true" /> Run Mask & Event Check
              </button>
            }
          />
          {!activeEvidence ? (
            <EmptyStatePanel kind="no_footage" title="No footage loaded" description="Load footage first to compute OSD masks and timing events." />
          ) : (
            <CollapsibleSection title="Mask Box & Frame Limit Settings">
              <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
                <label className="checkbox-row">
                  <input type="checkbox" checked={p5Params.use_osd} onChange={(e) => setP5Params({ ...p5Params, use_osd: e.target.checked })} />
                  <span>Exclude OSD Box</span>
                </label>
                <label>x0 <input type="number" className="input mono" style={{ width: 68 }} value={p5Params.osd_x0} onChange={(e) => setP5Params({ ...p5Params, osd_x0: Number(e.target.value) })} /></label>
                <label>y0 <input type="number" className="input mono" style={{ width: 68 }} value={p5Params.osd_y0} onChange={(e) => setP5Params({ ...p5Params, osd_y0: Number(e.target.value) })} /></label>
                <label>x1 <input type="number" className="input mono" style={{ width: 68 }} value={p5Params.osd_x1} onChange={(e) => setP5Params({ ...p5Params, osd_x1: Number(e.target.value) })} /></label>
                <label>y1 <input type="number" className="input mono" style={{ width: 68 }} value={p5Params.osd_y1} onChange={(e) => setP5Params({ ...p5Params, osd_y1: Number(e.target.value) })} /></label>
              </div>
            </CollapsibleSection>
          )}
          {p5Res && (
            <>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: 12 }}>
                <StatTile label="Frames Analyzed" value={p5Res.frames_analyzed} />
                <StatTile label="Detected Events" value={p5Res.events_report?.event_count ?? 0} tone={p5Res.events_report?.event_count ? 'amber' : 'green'} />
                <StatTile label="Background Included" value={`${(p5Res.included_region_fraction * 100).toFixed(1)}%`} />
              </div>
              <ForensicMediaViewer
                sessionId={activeSession?.session_id}
                evidence={activeEvidence}
                originalImageUrl={p5Res.sample_original.url}
                maskImageUrl={p5Res.sample_mask_overlay.url}
                initialMode="mask"
                onArtifactNote={onNote}
              />
              <CollapsibleSection title="Show Frame Interval Chart & Raw Events">
                <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                  <SimpleLineChart
                    title="Frame Intervals (sec)"
                    xLabels={p5Res.frame_strip.map((r: any) => r.frame_index)}
                    series={[{ name: 'Interval (s)', color: '#D9D9D9', values: p5Res.frame_strip.map((r: any) => r.interval_sec) }]}
                  />
                  <JsonViewer data={p5Res.events_report} maxHeight={200} />
                </div>
              </CollapsibleSection>
            </>
          )}
        </div>
      )}

      {/* P7 INTERLACING */}
      {phaseTab === 'p7' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <PageHeader
            title="Interlace & Field Check (P7)"
            description="Measures combing score and separates top and bottom fields via exact row copying without interpolation."
            classification="DECLARED_NOT_INDEPENDENTLY_VERIFIED"
            classificationTone="amber"
            actions={
              <div style={{ display: 'flex', gap: 8 }}>
                <select className="input" aria-label="Declared field order" value={p7Order} onChange={(e) => setP7Order(e.target.value as any)}>
                  <option value="tff">Top-Field First (TFF)</option>
                  <option value="bff">Bottom-Field First (BFF)</option>
                  <option value="progressive">Progressive</option>
                </select>
                <button type="button" className="btn btn-primary" disabled={!activeSession || !activeEvidence || busy} onClick={runP7}>
                  <Play size={15} aria-hidden="true" /> Separate Fields
                </button>
              </div>
            }
          />
          {!activeEvidence && <EmptyStatePanel kind="no_footage" title="No footage loaded" description="Load footage first to inspect interlacing." />}
          {p7Res && (
            <>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
                <StatTile label="Comb Score" value={p7Res.comb_score} />
                <StatTile label="Order Status" value={p7Res.order_status} tone="amber" />
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12 }}>
                <div className="panel" style={{ padding: 10, textAlign: 'center' }}>
                  <div style={{ fontSize: 13, marginBottom: 6 }}>Original Frame</div>
                  <img src={p7Res.original_image.url} alt="Original frame" style={{ width: '100%', maxHeight: 240, objectFit: 'contain' }} />
                </div>
                {p7Res.top_field_image && (
                  <div className="panel" style={{ padding: 10, textAlign: 'center' }}>
                    <div style={{ fontSize: 13, marginBottom: 6 }}>Field 1 ({p7Res.declared_order})</div>
                    <img src={p7Res.top_field_image.url} alt="Field 1" style={{ width: '100%', maxHeight: 240, objectFit: 'contain' }} />
                  </div>
                )}
                {p7Res.bottom_field_image && (
                  <div className="panel" style={{ padding: 10, textAlign: 'center' }}>
                    <div style={{ fontSize: 13, marginBottom: 6 }}>Field 2</div>
                    <img src={p7Res.bottom_field_image.url} alt="Field 2" style={{ width: '100%', maxHeight: 240, objectFit: 'contain' }} />
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      )}

      {/* ARCHIVED / READ-ONLY PHASES */}
      {isArchivedView && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="panel" style={{ padding: 14, display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
            <h2 className="ui-section-title">Archived Audits & Read-Only Gates</h2>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {[
                { id: 'p3' as M4PhaseId, label: 'P3 Songdo Audit (NO-GO)' },
                { id: 'p9' as M4PhaseId, label: 'P9 Real Proxy (Blocked)' },
                { id: 'p0' as M4PhaseId, label: 'P0 Conventions' },
                { id: 'p8' as M4PhaseId, label: 'P8 Subject Lock' },
                { id: 'p10' as M4PhaseId, label: 'P10–P13 (Unstarted)' },
              ].map((s) => (
                <button
                  type="button"
                  key={s.id}
                  className={`btn btn-sm ${phaseTab === s.id || (s.id === 'p10' && ['p10', 'p11', 'p12', 'p13'].includes(phaseTab)) ? 'btn-primary' : ''}`}
                  onClick={() => { setArchivedTab(s.id); setPhaseTab(s.id); }}
                >
                  {s.label}
                </button>
              ))}
            </div>
          </div>

          {phaseTab === 'p3' && (
            <div className="panel" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
                <div>
                  <h3 style={{ margin: 0, fontSize: 16 }}>P3 — Real-Data Songdo Evaluation (Read-Only)</h3>
                  <div style={{ fontSize: 13.5, color: 'var(--status-error)', marginTop: 4 }}>
                    4 of 72 pairs regressed slightly vs sub-pixel identity (5.56% failure rate &gt; 2.00% gate threshold).
                  </div>
                </div>
                <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                  <StatusBadge label={`Verdict: ${p3Data?.formal_verdict || 'NO-GO'}`} tone="red" />
                  <select className="input" value={p3Filter} onChange={(e) => { setP3Filter(e.target.value as 'all' | 'failed'); setP3Page(0); }}>
                    <option value="all">All 72 Pairs</option>
                    <option value="failed">Only Failed (4 Pairs)</option>
                  </select>
                </div>
              </div>
              {p3Data && (
                <>
                  <table className="dense-table mono">
                    <thead><tr><th>#</th><th>Case</th><th>Pair</th><th>Offset 0.0</th><th>Identity RMSE</th><th>Result</th></tr></thead>
                    <tbody>
                      {pagedP3.map((r: any) => (
                        <tr key={r.index} style={{ background: r.offset_0_failed ? 'var(--status-error-bg)' : undefined }}>
                          <td>{r.index}</td><td>{r.case_id}</td><td>{r.pair_id}</td>
                          <td>{r.offset_0_rmse_px?.toFixed(5)}</td><td>{r.identity_rmse_px?.toFixed(5)}</td>
                          <td><StatusBadge label={r.offset_0_failed ? 'FAILED' : 'BEAT_ID'} tone={r.offset_0_failed ? 'red' : 'green'} /></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <PaginationControls page={p3Page} pageSize={7} totalItems={filteredP3.length} onPageChange={setP3Page} />
                </>
              )}
            </div>
          )}

          {phaseTab === 'p9' && (
            <div className="panel" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <h3 style={{ margin: 0, fontSize: 16 }}>P9 — Real-Footage Proxy Segments</h3>
                <StatusBadge label="BLOCKED (CALIBRATION)" tone="red" />
              </div>
              <div style={{ fontSize: 13.5, color: 'var(--status-error)', display: 'flex', alignItems: 'center', gap: 8 }}>
                <AlertTriangle size={15} aria-hidden="true" /> Calibration gate (&lt;0.5 px round trip) blocked: camera intrinsics and rolling-shutter readout truth are missing.
              </div>
              <table className="dense-table mono">
                <thead><tr><th>Specimen</th><th>Seek (s)</th><th>Codec</th><th>Frames</th><th>Comb Score</th></tr></thead>
                <tbody>
                  {roadmap?.p9_windows_segments_v2?.segments?.slice(0, 7).map((s: any, idx: number) => (
                    <tr key={idx}>
                      <td>{s.source?.split('/').pop()}</td><td>{s.seek_seconds}</td>
                      <td>{s.codec?.codec_name} {s.codec?.width}x{s.codec?.height}</td><td>{s.decoded_proxy_frames}</td>
                      <td>{s.mean_comb_score?.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {(phaseTab === 'p0' || phaseTab === 'p8' || ['p10', 'p11', 'p12', 'p13'].includes(phaseTab)) && (
            <div className="panel" style={{ padding: 16 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                <h3 style={{ margin: 0, fontSize: 16 }}>{phaseMeta(phaseTab)?.phase} — {phaseMeta(phaseTab)?.title}</h3>
                <StatusBadge label={phaseMeta(phaseTab)?.status || 'Read-Only'} tone={phaseMeta(phaseTab)?.badge_tone} />
              </div>
              <p style={{ color: 'var(--text-secondary)', margin: 0 }}>{phaseMeta(phaseTab)?.summary}</p>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
