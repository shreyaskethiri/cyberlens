import React, { useState } from 'react';
import { Cpu, Download, Flame, RefreshCw, ShieldCheck, Trash2 } from 'lucide-react';
import { api } from '../api';
import type { ModelSpec } from '../types';

interface Props {
  models: ModelSpec[];
  onRefresh: () => void;
}

export const ModelManagerPanel: React.FC<Props> = ({ models, onRefresh }) => {
  const [busyId, setBusyId] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  const runAction = async (modelId: string, action: string, runtime = 'auto', device = 'cpu') => {
    setBusyId(`${modelId}:${action}`);
    setMsg(null);
    try {
      const r = await api.modelAction(modelId, action, runtime, device);
      setMsg(`${modelId} [${action}]: ${JSON.stringify(r.result)}`);
      onRefresh();
    } catch (e: any) {
      setMsg(`ERROR ${modelId} [${action}]: ${e.message}`);
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="card">
      <h3>
        <span className="row"><Cpu size={14} /> Section I — AI Model Manager ({models.length} Registered Pretrained Models)</span>
        <button onClick={onRefresh}><RefreshCw size={13} /> Refresh Status</button>
      </h3>

      {msg && (
        <div className="mono" style={{ padding: 8, background: '#0e1726', border: '1px solid var(--border)', borderRadius: 6, marginBottom: 10 }}>
          {msg}
        </div>
      )}

      <div style={{ overflowX: 'auto' }}>
        <table className="data-tbl">
          <thead>
            <tr>
              <th>Model</th>
              <th>Scale / Category</th>
              <th>SHA-256 Verification</th>
              <th>Runtimes / ONNX</th>
              <th>License & Warnings</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => {
              const ver = m.verification;
              const ok = ver?.verified;
              return (
                <tr key={m.model_id}>
                  <td>
                    <div style={{ fontWeight: 700 }}>{m.display_name}</div>
                    <div className="mono muted">{m.model_id} · {m.operation_name}</div>
                  </td>
                  <td>
                    <span className="pill pill-standalone">{m.native_scale}x</span>
                    <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>{m.category}</div>
                  </td>
                  <td>
                    <span className={`pill ${ok ? 'pill-ok' : 'pill-danger'}`}>
                      {ver?.status || (m.weights_exists ? 'UNVERIFIED' : 'MISSING')}
                    </span>
                    <div className="mono muted" style={{ fontSize: 10.5, marginTop: 2 }}>
                      {(m.expected_size_bytes / (1024 * 1024)).toFixed(1)} MB
                    </div>
                  </td>
                  <td className="mono" style={{ fontSize: 11 }}>
                    <div>Rec: {m.recommended_runtime}</div>
                    <div>ONNX: {m.onnx_exists ? 'READY' : 'NOT EXPORTED'}</div>
                    <div className="muted">All: {m.supported_runtimes.join(', ')}</div>
                  </td>
                  <td style={{ maxWidth: 280, fontSize: 11 }}>
                    <div>
                      <strong>{m.license}</strong>
                      {m.is_generative && <span className="pill pill-lead" style={{ marginLeft: 6, padding: '1px 6px', fontSize: 10 }}>GENERATIVE GAN</span>}
                    </div>
                    <div className="muted" style={{ marginTop: 3 }}>{m.limitations}</div>
                  </td>
                  <td>
                    <div className="row">
                      <button disabled={!!busyId} onClick={() => runAction(m.model_id, 'verify')}>
                        <ShieldCheck size={12} /> Verify
                      </button>
                      {!ok && (
                        <button disabled={!!busyId} onClick={() => runAction(m.model_id, 'download')}>
                          <Download size={12} /> Fetch
                        </button>
                      )}
                      {!m.is_onnx_native && m.supported_runtimes.includes('onnxruntime') && (
                        <button disabled={!!busyId} onClick={() => runAction(m.model_id, 'export_onnx')}>
                          ONNX
                        </button>
                      )}
                      <button disabled={!!busyId} onClick={() => runAction(m.model_id, 'warmup', m.recommended_runtime, 'cpu')}>
                        <Flame size={12} /> Warmup
                      </button>
                      <button disabled={!!busyId} onClick={() => runAction(m.model_id, 'unload')}>
                        <Trash2 size={12} />
                      </button>
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
