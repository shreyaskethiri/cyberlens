import React, { useEffect, useRef } from 'react';
import { ContextMenuItem } from '../types';

export interface ContextMenuState {
  x: number;
  y: number;
  title?: string;
  items: ContextMenuItem[];
}

export const ContextMenu: React.FC<{
  menu: ContextMenuState | null;
  onClose: () => void;
}> = ({ menu, onClose }) => {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!menu) return;
    const onDown = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        onClose();
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [menu, onClose]);

  if (!menu) return null;

  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const estH = menu.items.length * 32 + 24;
  const left = Math.min(menu.x, vw - 245);
  const top = Math.min(menu.y, vh - Math.min(estH, vh - 24));

  return (
    <div
      ref={ref}
      role="menu"
      aria-label={menu.title || 'Contextual actions'}
      className="wb-ctx-menu"
      style={{ left: Math.max(8, left), top: Math.max(8, top) }}
    >
      {menu.title && (
        <div style={{ padding: '4px 10px 6px', fontSize: 11.5, color: 'var(--text-muted)', borderBottom: '1px solid var(--border-subtle)', marginBottom: 4 }}>
          {menu.title}
        </div>
      )}
      {menu.items.map((item) => {
        if (item.separator) {
          return <div key={item.id} className="wb-menu-sep" />;
        }
        return (
          <button
            key={item.id}
            type="button"
            role="menuitem"
            className="wb-menu-item"
            disabled={item.disabled}
            title={item.disabledReason || item.label}
            style={{ color: item.danger ? 'var(--status-error)' : undefined }}
            onClick={() => {
              if (!item.disabled) {
                item.onSelect();
                onClose();
              }
            }}
          >
            <span>{item.label}</span>
          </button>
        );
      })}
    </div>
  );
};
