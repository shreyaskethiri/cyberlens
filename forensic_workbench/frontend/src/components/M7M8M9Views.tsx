import React, { useEffect, useState } from 'react';
import { AlertTriangle, Play, ShieldAlert } from 'lucide-react';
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

export const M7DetectionView: React.FC<StageProps> = ({ activeSession, activeEvidence, onInspect, onNote }) => {
  const { startJob, finishJob } = useWorkbenchFeedback();
  const [modelId, setModelId] = useState('yolox_nano');
  const [tracker, setTracker] = useState('bytetrack');
  const [motion, setMotion] = useState('frame_diff');
  const [fullVideo, setFullVideo] = useState(true);
  const [endFrame, setEndFrame] = useState(30);
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [m7Models, setM7Models] = useState<any[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [res, setRes] = useState<any>(null);
  const [trackPage, setTrackPage] = useState(0);

  useEffect(() => {
    workbenchApi.modelsCatalog(false).then((r) => setM7Models((r.models || []).filter((m: any) => m.module === 'M7'))).catch(() => {});
  }, []);

  if (!activeSession || !activeEvidence) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
        <PageHeader title="Detect & Track Objects (M7)" description="Locate people and vehicles cleanly within the current recording and track trajectories." />
        <EmptyStatePanel kind="no_footage" title="No footage loaded" description="Import a video in Load & Review Footage before running object detection and local tracking." />
      </div>
    );
  }

  const handleRun = async () => {
    setBusy(true);
    setError(null);
    const jid = startJob({ module: 'M7', operation: 'Detect & Track Objects', stage: 'Loading detector & tracking objects across video', framesTotal: activeEvidence.nb_frames });
    try {
      const out = await workbenchApi.m7Analyze({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        model_id: modelId,
        tracker_type: tracker,
        motion_method: motion,
        conf_threshold: confThreshold,
        start_frame: 0,
        end_frame: fullVideo ? null : endFrame,
      });
      setRes(out);
      setTrackPage(0);
      finishJob(jid, out.detection_count === 0 ? 'completed_with_warnings' : 'completed');
      onInspect({ title: 'Object Detection & Tracking', subtitle: `${out.detection_count} detections`, rawJson: out });
      onNote(`Detection finished: ${out.detection_count} detections, ${out.track_count} local tracks.`);
    } catch (e: any) {
      setError(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  const mp4 = res?.artifacts?.find((a: any) => String(a.url || '').endsWith('.mp4'));
  const activeModelMeta = m7Models.find((m) => m.model_id === modelId);
  const tracks = res?.tracks || [];
  const pagedTracks = tracks.slice(trackPage * 7, (trackPage + 1) * 7);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="Detect & Track Objects (M7)"
        description="Detects people/vehicles and assigns recording-local trajectories with optical flow and raw model score reporting."
        classification="Cross-Camera Identity Off (Local Only)"
        classificationTone="slate"
        actions={
          <button type="button" className="btn btn-primary" disabled={busy} onClick={handleRun}>
            <Play size={15} aria-hidden="true" /> {busy ? 'Analyzing Video...' : 'Detect & Track Video'}
          </button>
        }
      />

      {activeModelMeta && (
        <ModelReadinessRow
          modelId={activeModelMeta.model_id}
          displayName="Object Detector"
          tier={activeModelMeta.tier}
          exists={activeModelMeta.exists}
          loadedInCache={activeModelMeta.loaded_in_cache}
          busyState={busy ? 'running' : undefined}
        />
      )}

      {busy && (
        <OperationStateCard
          state="processing"
          title="Running object detection and tracking"
          detail={fullVideo ? 'Scanning all frames of the recording.' : `Scanning frames 0 to ${endFrame}.`}
        />
      )}

      {error && (
        <ErrorRecoveryCard error={error} contextLabel="Object detection" onRetry={handleRun} onDismiss={() => setError(null)} />
      )}

      {/* Level 1 Results */}
      {res ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: 12 }}>
            <StatTile label="Detections" value={res.detection_count} tone={res.detection_count > 0 ? 'green' : 'amber'} />
            <StatTile label="Local Tracks" value={res.track_count} />
            <StatTile label="Zone Events" value={res.events?.length ?? 0} />
            <StatTile label="Scope Lock" value="Local Recording Only" />
          </div>

          <ForensicMediaViewer
            sessionId={activeSession.session_id}
            evidence={activeEvidence}
            processedVideoUrl={mp4?.url}
            initialMode={mp4?.url ? 'processed' : 'original'}
            onArtifactNote={onNote}
          />

          {tracks.length > 0 ? (
            <div className="panel" style={{ padding: 14 }}>
              <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 10 }}>Detected Local Tracks ({tracks.length})</div>
              <table className="dense-table">
                <thead><tr><th>Local Track</th><th>Class</th><th>Frame Span</th><th>Observed</th><th>Raw Score (Uncalibrated)</th></tr></thead>
                <tbody>
                  {pagedTracks.map((t: any) => (
                    <tr key={t.track_id}>
                      <td className="mono">#{t.track_id}</td>
                      <td>{t.class_name}</td>
                      <td className="mono">{t.start_frame}–{t.end_frame}</td>
                      <td className="mono">{t.observed_count}</td>
                      <td className="mono">{Number(t.mean_raw_score || 0).toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <PaginationControls page={trackPage} pageSize={7} totalItems={tracks.length} onPageChange={setTrackPage} />
            </div>
          ) : (
            <EmptyStatePanel
              kind="empty"
              title="No tracked objects met threshold"
              description={`No objects were detected at confidence >= ${confThreshold}. Lower the detection threshold or test another detector in Advanced Settings.`}
            />
          )}
        </div>
      ) : (
        <ForensicMediaViewer sessionId={activeSession.session_id} evidence={activeEvidence} initialMode="original" onArtifactNote={onNote} />
      )}

      {/* Level 2: Advanced Detector, Tracker & Range Settings */}
      <CollapsibleSection title="Advanced Settings: Detector Model, Tracker, Threshold & Frame Range">
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: 12 }}>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
            <span style={{ color: 'var(--text-secondary)' }}>Detector Model</span>
            <select className="input" value={modelId} onChange={(e) => setModelId(e.target.value)}>
              <option value="yolox_nano">YOLOX Nano (Fast CPU)</option>
              <option value="yolox_s">YOLOX Small</option>
              <option value="yolov8s_coco">YOLOv8s COCO</option>
            </select>
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
            <span style={{ color: 'var(--text-secondary)' }}>Tracker Algorithm</span>
            <select className="input" value={tracker} onChange={(e) => setTracker(e.target.value)}>
              <option value="bytetrack">ByteTrack (Kalman)</option>
              <option value="botsort">BoT-SORT</option>
              <option value="none">Detection Only</option>
            </select>
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
            <span style={{ color: 'var(--text-secondary)' }}>Motion Estimation</span>
            <select className="input" value={motion} onChange={(e) => setMotion(e.target.value)}>
              <option value="frame_diff">Motion-Compensated Diff</option>
              <option value="mog2">MOG2 Background</option>
              <option value="none">None</option>
            </select>
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
            <span style={{ color: 'var(--text-secondary)' }}>Confidence Threshold</span>
            <input type="number" className="input mono" min={0.05} max={0.95} step={0.05} value={confThreshold} onChange={(e) => setConfThreshold(Number(e.target.value))} />
          </label>
          <label className="checkbox-row">
            <input type="checkbox" checked={fullVideo} onChange={(e) => setFullVideo(e.target.checked)} />
            <span>Process Full Video (All Frames)</span>
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
            <span style={{ color: 'var(--text-secondary)' }}>Custom End Frame</span>
            <input type="number" className="input mono" min={1} max={5000} disabled={fullVideo} value={endFrame} onChange={(e) => setEndFrame(Number(e.target.value))} />
          </label>
        </div>
      </CollapsibleSection>

      {/* Level 3: Technical Details */}
      {res && (
        <CollapsibleSection title="Show Technical Details (Raw Detection Records & Telemetry JSON)">
          <JsonViewer data={res} maxHeight={280} />
        </CollapsibleSection>
      )}
    </div>
  );
};

export const M8AlprView: React.FC<StageProps> = ({ activeSession, activeEvidence, onInspect, onNote }) => {
  const { startJob, finishJob } = useWorkbenchFeedback();
  const [restMode, setRestMode] = useState('compare_all');
  const [ocrEngine, setOcrEngine] = useState('ppocr_v4_rec');
  const [fullVideo, setFullVideo] = useState(true);
  const [endFrame, setEndFrame] = useState(30);
  const [manualRoi, setManualRoi] = useState('');
  const [m8Models, setM8Models] = useState<any[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [res, setRes] = useState<any>(null);
  const [candPage, setCandPage] = useState(0);

  useEffect(() => {
    workbenchApi.modelsCatalog(false).then((r) => setM8Models((r.models || []).filter((m: any) => m.module === 'M8'))).catch(() => {});
  }, []);

  if (!activeSession || !activeEvidence) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
        <PageHeader title="Read Number Plate (M8)" description="Locate license plate regions, inspect restoration strategies, and review masked OCR hypotheses." />
        <EmptyStatePanel kind="no_footage" title="No footage loaded" description="Load a video in Load & Review Footage to scan for license plates or select a manual plate region." />
      </div>
    );
  }

  const handleRun = async () => {
    setBusy(true);
    setError(null);
    const jid = startJob({ module: 'M8', operation: 'Read Number Plate (ALPR)', stage: 'Locating plate regions & evaluating dual OCR' });
    try {
      const box = manualRoi.trim() ? manualRoi.split(',').map((s) => Number(s.trim())) : null;
      const out = await workbenchApi.m8Alpr({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        start_frame: 0,
        end_frame: fullVideo ? null : endFrame,
        restoration_mode: restMode,
        ocr_engine: ocrEngine,
        manual_bbox_xyxy: box && box.length === 4 ? box : null,
      });
      setRes(out);
      setCandPage(0);
      finishJob(jid, out.observations?.length ? 'completed' : 'completed_with_warnings');
      onInspect({ title: 'Number Plate Observations (M8)', subtitle: `${out.observations?.length ?? 0} candidates`, rawJson: out });
      onNote(`Plate inspection completed: ${out.observations?.length ?? 0} observation(s).`);
    } catch (e: any) {
      setError(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  const mp4 = res?.artifacts?.find((a: any) => String(a.url || '').endsWith('.mp4'));
  const observations = res?.observations || [];
  const pagedObs = observations.slice(candPage * 7, (candPage + 1) * 7);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="Read Number Plate (M8)"
        description="Compares conservative and AI restoration on plate regions while preserving ambiguous '?' characters and alternative readings (no automated owner lookup)."
        classification="Uncalibrated OCR Scores · Unresolved Characters Shown as ?"
        classificationTone="amber"
        actions={
          <button type="button" className="btn btn-primary" disabled={busy} onClick={handleRun}>
            <Play size={15} aria-hidden="true" /> {busy ? 'Reading Plate Regions...' : 'Read Number Plates'}
          </button>
        }
      />

      {/* Interactive Viewer supporting direct region box draw! */}
      <ForensicMediaViewer
        sessionId={activeSession.session_id}
        evidence={activeEvidence}
        processedVideoUrl={mp4?.url}
        initialMode={mp4?.url ? 'processed' : 'original'}
        onRoiSelected={(bbox) => setManualRoi(bbox.join(','))}
        onArtifactNote={onNote}
      />

      {busy && (
        <OperationStateCard
          state="processing"
          title="Analyzing license plate regions"
          detail={manualRoi ? `Processing manual region [${manualRoi}] across frames.` : 'Scanning entire video for vehicle plates.'}
        />
      )}

      {error && (
        <ErrorRecoveryCard error={error} contextLabel="Plate reading" onRetry={handleRun} onDismiss={() => setError(null)} />
      )}

      {res && (
        <div className="panel" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
            <h2 className="ui-section-title">Plate Readings & Alternative Hypotheses ({observations.length})</h2>
            <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              Note: '?' indicates unreadable characters; raw model scores are not calibrated statistical probabilities.
            </span>
          </div>

          {observations.length > 0 ? (
            <>
              <table className="dense-table">
                <thead><tr><th>Proposed Reading (? = uncertain)</th><th>Format</th><th>Raw OCR Score</th><th>Hypotheses</th><th>Status</th></tr></thead>
                <tbody>
                  {pagedObs.map((o: any, idx: number) => {
                    const rec = o.candidates?.[0] || {};
                    return (
                      <tr key={idx}>
                        <td className="mono" style={{ fontWeight: 600, fontSize: 14 }}>
                          {o.partial_pattern || rec.pattern_text_with_unknowns || rec.text || '?'}
                        </td>
                        <td>{rec.format_type || 'generic'}</td>
                        <td className="mono">{Number(rec.calibrated_confidence || 0).toFixed(3)}</td>
                        <td className="mono">{(o.candidates || []).length} alternatives</td>
                        <td><StatusBadge label={o.status || 'observed'} /></td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <PaginationControls page={candPage} pageSize={7} totalItems={observations.length} onPageChange={setCandPage} />
            </>
          ) : (
            <EmptyStatePanel
              kind="insufficient"
              title="No readable number plate found"
              description={`No license plate candidate met detection threshold ${fullVideo ? 'across the video' : `in frames 0..${endFrame}`}. Use Select Region in the viewer above to draw a box tightly around the plate, then click Read Number Plates again.`}
            />
          )}
        </div>
      )}

      {/* Level 2: Advanced OCR & ROI Settings */}
      <CollapsibleSection title="Advanced Settings: Restoration Mode, OCR Engine, Manual Region & Models" badge={manualRoi ? `ROI: ${manualRoi}` : undefined}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: 12 }}>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
              <span style={{ color: 'var(--text-secondary)' }}>Restoration Strategy</span>
              <select className="input" value={restMode} onChange={(e) => setRestMode(e.target.value)}>
                <option value="compare_all">Compare All (Raw / Conservative / MF / LEAD)</option>
                <option value="conservative">Conservative Only (Evidentiary)</option>
                <option value="ai_lead">AI LEAD Upscale</option>
              </select>
            </label>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
              <span style={{ color: 'var(--text-secondary)' }}>Primary OCR Engine</span>
              <select className="input" value={ocrEngine} onChange={(e) => setOcrEngine(e.target.value)}>
                <option value="ppocr_v4_rec">PP-OCRv4 Rec</option>
                <option value="parseq_tiny">PARSeq Tiny</option>
                <option value="parseq_base">PARSeq Base</option>
              </select>
            </label>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
              <span style={{ color: 'var(--text-secondary)' }}>Manual Region (x1,y1,x2,y2)</span>
              <input className="input mono" placeholder="Or click Select Region on frame" value={manualRoi} onChange={(e) => setManualRoi(e.target.value)} />
            </label>
            <label className="checkbox-row">
              <input type="checkbox" checked={fullVideo} onChange={(e) => setFullVideo(e.target.checked)} />
              <span>Process Full Video (All Frames)</span>
            </label>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
              <span style={{ color: 'var(--text-secondary)' }}>Custom End Frame</span>
              <input type="number" className="input mono" min={1} max={5000} disabled={fullVideo} value={endFrame} onChange={(e) => setEndFrame(Number(e.target.value))} />
            </label>
          </div>
          {m8Models.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              {m8Models.slice(0, 4).map((m) => (
                <ModelReadinessRow key={m.model_id} modelId={m.model_id} tier={m.tier} exists={m.exists} loadedInCache={m.loaded_in_cache} />
              ))}
            </div>
          )}
        </div>
      </CollapsibleSection>

      {res && (
        <CollapsibleSection title="Show Technical Details (Uncalibrated Observations & Uncertainty JSON)">
          <JsonViewer data={res} maxHeight={280} />
        </CollapsibleSection>
      )}
    </div>
  );
};

export const M9FaceView: React.FC<StageProps> = ({ activeSession, activeEvidence, onInspect, onNote }) => {
  const { startJob, finishJob } = useWorkbenchFeedback();
  const [mode, setMode] = useState('conservative');
  const [detector, setDetector] = useState('yunet_2023mar');
  const [frameIndex, setFrameIndex] = useState(0);
  const [fullVideo, setFullVideo] = useState(true);
  const [endFrame, setEndFrame] = useState(30);
  const [enableGfpgan, setEnableGfpgan] = useState(false);
  const [enableCodeformer, setEnableCodeformer] = useState(false);
  const [enableMulti, setEnableMulti] = useState(true);
  const [manualRoi, setManualRoi] = useState('');
  const [m9Models, setM9Models] = useState<any[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [res, setRes] = useState<any>(null);

  useEffect(() => {
    workbenchApi.modelsCatalog(false).then((r) => setM9Models((r.models || []).filter((m: any) => m.module === 'M9'))).catch(() => {});
  }, []);

  if (!activeSession || !activeEvidence) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
        <PageHeader title="Enhance Facial Region (M9)" description="Conservative region enhancement and clearly labeled non-biometric neural leads." />
        <EmptyStatePanel kind="no_footage" title="No footage loaded" description="Load footage first in Load & Review Footage before running non-biometric facial region enhancement." />
      </div>
    );
  }

  const handleRun = async () => {
    setBusy(true);
    setError(null);
    const jid = startJob({ module: 'M9', operation: 'Enhance Facial Region (No Biometrics)', stage: 'Locating face regions & checking source resolution' });
    try {
      const box = manualRoi.trim() ? manualRoi.split(',').map((s) => Number(s.trim())) : null;
      const out = await workbenchApi.m9Restore({
        session_id: activeSession.session_id,
        evidence_id: activeEvidence.evidence_id,
        frame_index: frameIndex,
        start_frame: 0,
        end_frame: fullVideo ? null : endFrame,
        restoration_mode: mode,
        detector_id: detector,
        enable_gfpgan: enableGfpgan,
        enable_codeformer: enableCodeformer,
        enable_multiframe: fullVideo || enableMulti,
        manual_bbox_xyxy: box && box.length === 4 ? box : null,
      });
      setRes(out);
      finishJob(jid, out.observations?.length ? 'completed' : 'completed_with_warnings');
      onInspect({ title: 'Facial Region Enhancement (Non-Biometric)', subtitle: `${out.observations?.length ?? 0} regions`, rawJson: out });
      onNote(`Facial region processing completed (${out.observations?.length ?? 0} regions, biometrics disabled).`);
    } catch (e: any) {
      setError(e.message);
      finishJob(jid, 'failed', { errorMessage: e.message });
    } finally {
      setBusy(false);
    }
  };

  const mp4 = res?.artifacts?.find((a: any) => String(a.url || '').endsWith('.mp4'));
  const observations = res?.observations || [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <PageHeader
        title="Enhance Facial Region (M9)"
        description="Compares conservative enhancement against clearly marked generative investigative leads while explicitly locking out biometric recognition."
        classification="Biometric Identity Disabled"
        classificationTone="amber"
        actions={
          <button type="button" className="btn btn-primary" disabled={busy} onClick={handleRun}>
            <Play size={15} aria-hidden="true" /> {busy ? 'Processing Regions...' : 'Enhance Facial Regions'}
          </button>
        }
      />

      {/* Explicit Non-Biometric Access & Source Quality Notice (Section 20) */}
      <div
        className="panel"
        style={{
          padding: '10px 16px',
          borderColor: 'var(--status-warning-border)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: 10,
          color: 'var(--status-warning)',
          fontSize: 13.5,
        }}
      >
        <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <ShieldAlert size={18} aria-hidden="true" />
          Governance Lock: Face recognition, biometric embeddings, identity matching, and demographic prediction are absent and prohibited.
        </span>
        <StatusBadge label="Biometrics OFF" tone="amber" />
      </div>

      {/* Viewer with Interactive Region Selector */}
      <ForensicMediaViewer
        sessionId={activeSession.session_id}
        evidence={activeEvidence}
        processedVideoUrl={mp4?.url}
        initialMode={mp4?.url ? 'processed' : 'original'}
        onFrameSelected={setFrameIndex}
        onRoiSelected={(bbox) => {
          setManualRoi(bbox.join(','));
          setFullVideo(false);
          setEnableMulti(false);
          setDetector('manual_only');
        }}
        onArtifactNote={onNote}
      />

      {busy && (
        <OperationStateCard
          state="processing"
          title="Processing facial region enhancement"
          detail="Evaluating source detail thresholds and generating requested conservative / lead comparisons."
        />
      )}

      {error && (
        <ErrorRecoveryCard error={error} contextLabel="Facial region restoration" onRetry={handleRun} onDismiss={() => setError(null)} />
      )}

      {res && (
        <div className="panel" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
            <StatusBadge label={`Observed Regions: ${observations.length}`} tone="slate" />
            <StatusBadge label={`Biometrics: ${res.biometric_identity_enabled ? 'ENABLED ERROR' : 'DISABLED'}`} tone={res.biometric_identity_enabled ? 'red' : 'green'} />
          </div>

          {observations.length === 0 ? (
            <EmptyStatePanel
              kind="insufficient"
              title="No facial regions detected or restored"
              description="No face region met detector thresholds in the selected frames. If a region is present, use Select Region in the viewer above to specify manual coordinates, or uncheck Full Video to run single-frame manual enhancement."
            />
          ) : (
            observations.slice(0, 7).map((obs: any, idx: number) => (
              <div key={idx} className="panel-elevated" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
                  <strong>Region #{idx + 1} · Frame {obs.frame_indices_used?.[0] ?? obs.detection?.frame_index ?? 0}</strong>
                  <StatusBadge
                    label={obs.quality?.insufficient_source_detail ? 'Insufficient Source Detail' : 'Restored Hypothesis'}
                    tone={obs.quality?.insufficient_source_detail ? 'amber' : 'green'}
                  />
                </div>
                {obs.quality?.insufficient_source_detail && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13, color: 'var(--status-warning)' }}>
                    <AlertTriangle size={14} aria-hidden="true" />
                    Source face resolution is low; synthesized neural detail is an investigative lead only, not verified identity truth.
                  </div>
                )}
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: 10 }}>
                  {Object.entries(obs.alternatives || {}).map(([k, v]: [string, any]) => (
                    <div key={k} style={{ background: 'var(--bg-surface)', padding: 10, borderRadius: 6, border: '1px solid var(--border-subtle)' }}>
                      <div style={{ fontSize: 12.5, fontWeight: 600, marginBottom: 6 }}>{v.display_name || k}</div>
                      {v.image_b64 && <img src={`data:image/png;base64,${v.image_b64}`} alt={k} style={{ width: '100%', borderRadius: 4, background: 'var(--bg-canvas)' }} />}
                      <div className="mono" style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 6 }}>
                        {v.effective_tier} · {v.output_class}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            ))
          )}
        </div>
      )}

      {/* Level 2: Detector, Neural Leads & Frame Settings */}
      <CollapsibleSection title="Advanced Settings: Restoration Mode, LEAD Hypotheses & Manual Region">
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: 12 }}>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
              <span style={{ color: 'var(--text-secondary)' }}>Enhancement Mode</span>
              <select className="input" value={mode} onChange={(e) => setMode(e.target.value)}>
                <option value="conservative">Conservative Only (Evidentiary)</option>
                <option value="general_neural">General Neural Deblur / Denoise</option>
                <option value="ai_lead">AI LEAD (GFPGAN / CodeFormer)</option>
                <option value="compare_all">Compare All Side-by-Side</option>
              </select>
            </label>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
              <span style={{ color: 'var(--text-secondary)' }}>Face Detector</span>
              <select className="input" value={detector} onChange={(e) => setDetector(e.target.value)}>
                <option value="yunet_2023mar">YuNet 2023mar</option>
                <option value="scrfd_500m_bn">SCRFD 500M</option>
                <option value="manual_only">Manual Region Only</option>
              </select>
            </label>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
              <span style={{ color: 'var(--text-secondary)' }}>Manual Region (x1,y1,x2,y2)</span>
              <input className="input mono" placeholder="Or click Select Region on frame" value={manualRoi} onChange={(e) => setManualRoi(e.target.value)} />
            </label>
            <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
              <span style={{ color: 'var(--text-secondary)' }}>Custom End Frame</span>
              <input type="number" className="input mono" min={1} max={5000} disabled={fullVideo} value={endFrame} onChange={(e) => setEndFrame(Number(e.target.value))} />
            </label>
          </div>
          <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap' }}>
            <label className="checkbox-row"><input type="checkbox" checked={fullVideo} onChange={(e) => setFullVideo(e.target.checked)} /> Full Video (All Frames)</label>
            <label className="checkbox-row"><input type="checkbox" checked={fullVideo || enableMulti} disabled={fullVideo} onChange={(e) => setEnableMulti(e.target.checked)} /> Multi-Frame Fusion</label>
            <label className="checkbox-row"><input type="checkbox" checked={enableGfpgan} onChange={(e) => setEnableGfpgan(e.target.checked)} /> Enable GFPGAN v1.4 (LEAD)</label>
            <label className="checkbox-row"><input type="checkbox" checked={enableCodeformer} onChange={(e) => setEnableCodeformer(e.target.checked)} /> Enable CodeFormer (LEAD)</label>
          </div>
          {m9Models.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              {m9Models.slice(0, 4).map((m) => (
                <ModelReadinessRow key={m.model_id} modelId={m.model_id} tier={m.tier} exists={m.exists} loadedInCache={m.loaded_in_cache} />
              ))}
            </div>
          )}
        </div>
      </CollapsibleSection>

      {res && (
        <CollapsibleSection title="Show Technical Details (Raw Facial Restoration JSON)">
          <JsonViewer data={res} maxHeight={280} />
        </CollapsibleSection>
      )}
    </div>
  );
};
