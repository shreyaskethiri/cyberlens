import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  Eye,
  Play,
  Redo2,
  RotateCcw,
  Undo2,
} from 'lucide-react';
import { NormalizedOperationSpec, NormalizedParamSchema } from '../types';
import { useWorkbenchStore } from '../state/WorkbenchStoreContext';

interface ParameterInspectorProps {
  spec: NormalizedOperationSpec | null;
  params: Record<string, any>;
  bypassed: boolean;
  onToggleBypass: () => void;
  onChangeParams: (next: Record<string, any>, pushUndo?: boolean) => void;
  onUndo: () => void;
  onRedo: () => void;
  canUndo: boolean;
  canRedo: boolean;
  onResetDefaults: () => void;
  scopeMode: 'single_frame' | 'frame_range' | 'full_video';
  onScopeModeChange: (mode: 'single_frame' | 'frame_range' | 'full_video') => void;
  startFrame: number;
  endFrame: string;
  onRangeChange: (start: number, end: string) => void;
  inputArtifactId: string | null;
  onInputArtifactChange: (id: string | null) => void;
  onPreviewFrame: () => void;
  onApplyToChain: () => void;
  previewBusy: boolean;
  applyBusy: boolean;
}

export const ParameterInspector: React.FC<ParameterInspectorProps> = ({
  spec,
  params,
  bypassed,
  onToggleBypass,
  onChangeParams,
  onUndo,
  onRedo,
  canUndo,
  canRedo,
  onResetDefaults,
  scopeMode,
  onScopeModeChange,
  startFrame,
  endFrame,
  onRangeChange,
  inputArtifactId,
  onInputArtifactChange,
  onPreviewFrame,
  onApplyToChain,
  previewBusy,
  applyBusy,
}) => {
  const { activeEvidence, statusSummary, lineage, context } = useWorkbenchStore();
  const [expertOpen, setExpertOpen] = useState(false);

  const basicParams = useMemo(() => (spec?.params || []).filter((p) => !p.expert_only), [spec]);
  const expertParams = useMemo(() => (spec?.params || []).filter((p) => p.expert_only), [spec]);

  const chainableInputs = useMemo(
    () => (statusSummary?.derived_inputs || []).filter((d) => !d.outdated),
    [statusSummary],
  );
  const outdatedInputs = useMemo(
    () => (statusSummary?.derived_inputs || []).filter((d) => d.outdated),
    [statusSummary],
  );

  const selectedInputObj = useMemo(
    () => (statusSummary?.derived_inputs || []).find((d) => d.result_id === inputArtifactId) || null,
    [statusSummary, inputArtifactId],
  );

  useEffect(() => {
    setExpertOpen(false);
  }, [spec?.name]);

  if (!spec) {
    return (
      <div className="panel" style={{ width: 320, minWidth: 280, padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-primary)' }}>Parameter Inspector</div>
        <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
          Select any Geometry, Visibility, Detail, Object, Plate, or Face tool from the left rack to configure and run it.
        </div>
      </div>
    );
  }

  const updateField = (p: NormalizedParamSchema, val: any) => {
    onChangeParams({ ...params, [p.name]: val }, true);
  };

  const renderField = (p: NormalizedParamSchema) => {
    const val = params[p.name] !== undefined ? params[p.name] : p.default_value;
    const isChanged = val !== p.default_value && JSON.stringify(val) !== JSON.stringify(p.default_value);

    if (p.data_type === 'bool') {
      return (
        <div key={p.name} style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 8, padding: '6px 0', borderBottom: '1px solid var(--border-subtle)' }}>
          <label style={{ display: 'flex', alignItems: 'flex-start', gap: 8, cursor: 'pointer', flex: 1 }}>
            <input
              type="checkbox"
              checked={Boolean(val)}
              onChange={(e) => updateField(p, e.target.checked)}
              style={{ marginTop: 2 }}
            />
            <div>
              <div style={{ fontSize: 12, fontWeight: 500, color: 'var(--text-primary)' }}>{p.display_name}</div>
              {p.description && <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>{p.description}</div>}
            </div>
          </label>
          {isChanged && (
            <button type="button" className="btn btn-xs" title="Reset parameter" onClick={() => updateField(p, p.default_value)}>
              <RotateCcw size={10} />
            </button>
          )}
        </div>
      );
    }

    if (p.data_type === 'enum' && p.allowed_values && p.allowed_values.length > 0) {
      return (
        <div key={p.name} style={{ display: 'flex', flexDirection: 'column', gap: 4, padding: '6px 0', borderBottom: '1px solid var(--border-subtle)' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span style={{ fontSize: 12, fontWeight: 500, color: 'var(--text-primary)' }}>{p.display_name}</span>
            {isChanged && (
              <button type="button" className="btn btn-xs" title="Reset parameter" onClick={() => updateField(p, p.default_value)}>
                <RotateCcw size={10} />
              </button>
            )}
          </div>
          <select
            aria-label={p.display_name}
            value={String(val ?? p.default_value ?? '')}
            onChange={(e) => updateField(p, e.target.value)}
            style={{ width: '100%' }}
          >
            {p.allowed_values.map((opt) => (
              <option key={String(opt.value)} value={String(opt.value)}>
                {opt.label}
              </option>
            ))}
          </select>
          {p.description && <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>{p.description}</div>}
        </div>
      );
    }

    if (p.data_type === 'float' || p.data_type === 'int') {
      const min = p.minimum ?? 0;
      const max = p.maximum ?? 10;
      const step = p.step ?? (p.data_type === 'int' ? 1 : 0.05);
      const numVal = Number.isFinite(Number(val)) ? Number(val) : Number(p.default_value ?? min);
      return (
        <div key={p.name} style={{ display: 'flex', flexDirection: 'column', gap: 4, padding: '6px 0', borderBottom: '1px solid var(--border-subtle)' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
            <span style={{ fontSize: 12, fontWeight: 500, color: 'var(--text-primary)' }}>{p.display_name}</span>
            <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
              <input
                type="number"
                aria-label={`${p.display_name} value`}
                min={min}
                max={max}
                step={step}
                value={numVal}
                onChange={(e) => {
                  const parsed = p.data_type === 'int' ? parseInt(e.target.value, 10) : parseFloat(e.target.value);
                  if (Number.isFinite(parsed)) {
                    updateField(p, Math.min(max, Math.max(min, parsed)));
                  }
                }}
                style={{ width: 68, padding: '2px 5px', fontSize: 11.5, textAlign: 'right' }}
              />
              {p.unit && <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>{p.unit}</span>}
              {isChanged && (
                <button type="button" className="btn btn-xs" title="Reset parameter" onClick={() => updateField(p, p.default_value)}>
                  <RotateCcw size={10} />
                </button>
              )}
            </div>
          </div>
          <input
            type="range"
            aria-label={p.display_name}
            min={min}
            max={max}
            step={step}
            value={numVal}
            onChange={(e) => updateField(p, p.data_type === 'int' ? parseInt(e.target.value, 10) : parseFloat(e.target.value))}
            style={{ width: '100%', accentColor: 'var(--accent)' }}
          />
          {p.description && <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>{p.description}</div>}
        </div>
      );
    }

    return null;
  };

  const isLeadOp = spec.default_tier === 'lead' || Boolean(params.enable_gfpgan || params.enable_codeformer);
  const canPreviewFrame = spec.module === 'M5' || spec.module === 'M6';

  return (
    <aside
      aria-label="Manual Parameter Inspector"
      className="panel"
      style={{
        width: 332,
        minWidth: 300,
        display: 'flex',
        flexDirection: 'column',
        overflow: 'hidden',
      }}
    >
      {/* Header + History Controls */}
      <div style={{ padding: '10px 12px', borderBottom: '1px solid var(--border-subtle)', display: 'flex', flexDirection: 'column', gap: 6 }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
          <div style={{ minWidth: 0 }}>
            <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--accent)', letterSpacing: '0.04em' }}>
              {spec.module} · {spec.category.toUpperCase()}
            </div>
            <div style={{ fontSize: 13.5, fontWeight: 600, color: 'var(--text-primary)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
              {spec.display_name}
            </div>
          </div>
          <button
            type="button"
            className={`btn btn-xs ${bypassed ? 'btn-primary' : ''}`}
            onClick={onToggleBypass}
            title="Bypass operation without deleting settings"
          >
            {bypassed ? 'Bypassed' : 'Active'}
          </button>
        </div>
        {spec.description && <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', lineHeight: 1.35 }}>{spec.description}</div>}
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <button type="button" className="btn btn-xs" disabled={!canUndo} onClick={onUndo} title="Undo parameter edit">
            <Undo2 size={11} /> Undo
          </button>
          <button type="button" className="btn btn-xs" disabled={!canRedo} onClick={onRedo} title="Redo parameter edit">
            <Redo2 size={11} /> Redo
          </button>
          <button type="button" className="btn btn-xs" onClick={onResetDefaults} title="Reset all parameters to defaults">
            <RotateCcw size={11} /> Reset all
          </button>
        </div>
      </div>

      {/* Scrollable Inspector Body */}
      <div style={{ flex: 1, overflowY: 'auto', padding: '10px 12px', display: 'flex', flexDirection: 'column', gap: 10 }}>
        {isLeadOp && (
          <div
            style={{
              padding: '7px 9px',
              borderRadius: 6,
              background: 'rgba(217, 155, 38, 0.14)',
              border: '1px solid var(--status-warning)',
              fontSize: 11.5,
              color: 'var(--text-primary)',
              display: 'flex',
              alignItems: 'flex-start',
              gap: 6,
            }}
          >
            <AlertTriangle size={13} style={{ color: 'var(--status-warning)', flexShrink: 0, marginTop: 1 }} />
            <span>AI-assisted Lead tier: output carries watermark & investigative lead provenance, never confirmed pixel fact.</span>
          </div>
        )}

        {/* Active Processing Input Selector */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
          <label style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-secondary)' }}>
            Input Asset (Non-Destructive Chain)
          </label>
          <select
            aria-label="Manual input asset"
            value={inputArtifactId || ''}
            onChange={(e) => onInputArtifactChange(e.target.value || null)}
            style={{ width: '100%', fontSize: 12 }}
          >
            <option value="">Original Source V0 ({activeEvidence?.filename || 'none'})</option>
            {chainableInputs.map((d) => (
              <option key={d.result_id} value={d.result_id}>
                {d.module} {d.version_label} · {d.display_name}
                {lineage?.active_input_artifact_id === d.result_id ? ' (Active Tip)' : ''}
              </option>
            ))}
            {outdatedInputs.length > 0 && (
              <optgroup label="Previous Branch Versions (Outdated)">
                {outdatedInputs.map((d) => (
                  <option key={d.result_id} value={d.result_id}>
                    [OUTDATED] {d.module} {d.version_label} · {d.display_name}
                  </option>
                ))}
              </optgroup>
            )}
          </select>
          {selectedInputObj?.outdated && (
            <div style={{ fontSize: 11, color: 'var(--status-warning)' }}>
              ⚠ {selectedInputObj.outdated_reason || 'Upstream version superseded; consider switching to active chain tip.'}
            </div>
          )}
        </div>

        {/* Scope & Frame Range */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <label style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-secondary)' }}>Processing Scope</label>
          <div className="wb-seg-group">
            {spec.requires_scope !== 'full_video' && (
              <button
                type="button"
                className={`wb-seg-btn ${scopeMode === 'frame_range' ? 'active' : ''}`}
                onClick={() => onScopeModeChange('frame_range')}
              >
                Range
              </button>
            )}
            <button
              type="button"
              className={`wb-seg-btn ${scopeMode === 'full_video' ? 'active' : ''}`}
              onClick={() => onScopeModeChange('full_video')}
            >
              Full Video
            </button>
          </div>
          {scopeMode === 'frame_range' && (
            <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
              <input
                type="number"
                aria-label="Start frame"
                min={0}
                value={startFrame}
                onChange={(e) => onRangeChange(Math.max(0, Number(e.target.value) || 0), endFrame)}
                style={{ width: 84, fontSize: 12 }}
                placeholder="Start"
              />
              <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>to</span>
              <input
                type="number"
                aria-label="End frame"
                min={startFrame}
                value={endFrame}
                onChange={(e) => onRangeChange(startFrame, e.target.value)}
                style={{ width: 84, fontSize: 12 }}
                placeholder="End"
              />
            </div>
          )}
          <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
            Current preview frame: #{context.current_frame || 0}
          </div>
        </div>

        {/* Primary Schema Controls */}
        <div style={{ opacity: bypassed ? 0.5 : 1, pointerEvents: bypassed ? 'none' : 'auto' }}>
          <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 4 }}>
            Parameters ({basicParams.length})
          </div>
          {basicParams.length === 0 ? (
            <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>Uses fixed deterministic calibration.</div>
          ) : (
            basicParams.map(renderField)
          )}

          {expertParams.length > 0 && (
            <div style={{ marginTop: 8 }}>
              <button
                type="button"
                onClick={() => setExpertOpen((v) => !v)}
                style={{
                  background: 'transparent',
                  border: 'none',
                  padding: '4px 0',
                  color: 'var(--text-secondary)',
                  fontSize: 11.5,
                  fontWeight: 600,
                  display: 'flex',
                  alignItems: 'center',
                  gap: 4,
                  cursor: 'pointer',
                }}
              >
                {expertOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                Expert Parameters ({expertParams.length})
              </button>
              {expertOpen && <div style={{ paddingTop: 4 }}>{expertParams.map(renderField)}</div>}
            </div>
          )}
        </div>
      </div>

      {/* Footer Actions */}
      <div style={{ padding: '10px 12px', borderTop: '1px solid var(--border-subtle)', display: 'flex', flexDirection: 'column', gap: 6 }}>
        {canPreviewFrame && (
          <button
            type="button"
            className="btn btn-sm"
            disabled={!activeEvidence || previewBusy || bypassed}
            onClick={onPreviewFrame}
            style={{ width: '100%', justifyContent: 'center' }}
          >
            <Eye size={13} /> {previewBusy ? 'Rendering Preview...' : `Preview Frame #${context.current_frame || 0}`}
          </button>
        )}
        <button
          type="button"
          className="btn btn-primary btn-sm"
          disabled={!activeEvidence || applyBusy || bypassed}
          onClick={onApplyToChain}
          style={{ width: '100%', justifyContent: 'center' }}
        >
          <Play size={13} /> {applyBusy ? 'Queueing Step...' : `Apply ${spec.module} Step to Chain`}
        </button>
      </div>
    </aside>
  );
};
