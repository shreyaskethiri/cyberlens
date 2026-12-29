import React, { useEffect, useState } from 'react';
import { X } from 'lucide-react';
import { useWorkbenchStore } from '../state/WorkbenchStoreContext';

export const ViewerFindingOverlay: React.FC<{
  viewportRef: React.RefObject<HTMLDivElement | null>;
  frameIndex: number;
}> = ({ viewportRef, frameIndex }) => {
  const { activeEvidence, highlightedBox, setHighlightedBox } = useWorkbenchStore();
  const [boxCss, setBoxCss] = useState<{ left: number; top: number; width: number; height: number } | null>(null);

  useEffect(() => {
    if (!highlightedBox || !viewportRef.current || !activeEvidence?.width || !activeEvidence?.height) {
      setBoxCss(null);
      return;
    }

    const compute = () => {
      if (!viewportRef.current || !activeEvidence?.width || !activeEvidence?.height) return;
      const vw = viewportRef.current.clientWidth;
      const vh = viewportRef.current.clientHeight;
      const iw = activeEvidence.width;
      const ih = activeEvidence.height;
      const scale = Math.min(vw / Math.max(1, iw), vh / Math.max(1, ih));
      const drawW = iw * scale;
      const drawH = ih * scale;
      const offX = (vw - drawW) / 2;
      const offY = (vh - drawH) / 2;

      const [x1, y1, x2, y2] = highlightedBox.bbox_xyxy;
      setBoxCss({
        left: offX + Math.max(0, x1) * scale,
        top: offY + Math.max(0, y1) * scale,
        width: Math.max(12, (x2 - x1) * scale),
        height: Math.max(12, (y2 - y1) * scale),
      });
    };

    compute();
    window.addEventListener('resize', compute);
    return () => window.removeEventListener('resize', compute);
  }, [highlightedBox, activeEvidence?.width, activeEvidence?.height, viewportRef]);

  if (!highlightedBox || !boxCss) return null;

  const toneColor =
    highlightedBox.tone === 'green'
      ? 'var(--status-success)'
      : highlightedBox.tone === 'amber'
        ? 'var(--status-warning)'
        : 'var(--accent)';

  const frameMismatch =
    typeof highlightedBox.frame_index === 'number' && highlightedBox.frame_index !== frameIndex;

  return (
    <div
      style={{
        position: 'absolute',
        left: boxCss.left,
        top: boxCss.top,
        width: boxCss.width,
        height: boxCss.height,
        border: `2px solid ${toneColor}`,
        background: 'rgba(109, 168, 232, 0.10)',
        boxShadow: '0 0 0 1px rgba(0, 0, 0, 0.7)',
        pointerEvents: 'none',
        zIndex: 18,
        opacity: frameMismatch ? 0.45 : 1,
      }}
    >
      <div
        style={{
          position: 'absolute',
          left: -1,
          bottom: '100%',
          marginBottom: 4,
          background: 'rgba(18, 18, 18, 0.92)',
          border: `1px solid ${toneColor}`,
          color: 'var(--text-primary)',
          padding: '2px 7px',
          borderRadius: 4,
          fontSize: 11,
          whiteSpace: 'nowrap',
          display: 'inline-flex',
          alignItems: 'center',
          gap: 6,
          pointerEvents: 'auto',
        }}
      >
        <span>
          {highlightedBox.label || 'Finding'}
          {typeof highlightedBox.frame_index === 'number' ? ` · f${highlightedBox.frame_index}` : ''}
          {frameMismatch ? ' (scrubbed away)' : ''}
        </span>
        <button
          type="button"
          aria-label="Clear highlighted region"
          onClick={() => setHighlightedBox(null)}
          style={{
            background: 'transparent',
            border: 'none',
            color: 'var(--text-secondary)',
            cursor: 'pointer',
            padding: 0,
            display: 'inline-flex',
          }}
        >
          <X size={11} />
        </button>
      </div>
    </div>
  );
};
