import React, { createContext, useCallback, useContext, useMemo, useRef, useState } from 'react';
import { formatForensicError } from '../utils/errorMessages';

export type JobVisualStatus =
  | 'queued'
  | 'preparing'
  | 'processing'
  | 'completed'
  | 'completed_with_warnings'
  | 'failed'
  | 'cancelled';

export interface ActiveJobRecord {
  id: string;
  module: string;
  operation: string;
  stage: string;
  status: JobVisualStatus;
  framesDone?: number | null;
  framesTotal?: number | null;
  progressPct?: number | null;
  fps?: number | null;
  etaSeconds?: number | null;
  runtimeLabel?: string;
  startedAtMs: number;
  endedAtMs?: number;
  warnings?: string[];
  errorMessage?: string;
  cancellable?: boolean;
  cancelRequested?: boolean;
  onCancel?: () => Promise<void> | void;
}

export interface ToastNotice {
  id: string;
  message: string;
  tone: 'neutral' | 'success' | 'warning' | 'error';
  createdAtMs: number;
}

interface FeedbackContextValue {
  jobs: ActiveJobRecord[];
  toasts: ToastNotice[];
  notify: (message: string, tone?: ToastNotice['tone']) => void;
  dismissToast: (id: string) => void;
  startJob: (input: {
    module: string;
    operation: string;
    stage: string;
    framesTotal?: number | null;
    runtimeLabel?: string;
    cancellable?: boolean;
    onCancel?: () => Promise<void> | void;
  }) => string;
  updateJob: (id: string, patch: Partial<ActiveJobRecord>) => void;
  finishJob: (id: string, status: 'completed' | 'completed_with_warnings' | 'failed' | 'cancelled', patch?: Partial<ActiveJobRecord>) => void;
  requestCancelJob: (id: string) => Promise<void>;
  clearCompletedJobs: () => void;
}

const FeedbackContext = createContext<FeedbackContextValue | null>(null);

export const WorkbenchFeedbackProvider: React.FC<{
  onActivityChange?: () => void;
  children: React.ReactNode;
}> = ({ onActivityChange, children }) => {
  const [jobs, setJobs] = useState<ActiveJobRecord[]>([]);
  const [toasts, setToasts] = useState<ToastNotice[]>([]);
  const seq = useRef(0);

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const notify = useCallback(
    (message: string, tone: ToastNotice['tone'] = 'neutral') => {
      const id = `toast-${Date.now()}-${++seq.current}`;
      setToasts((prev) => [{ id, message, tone, createdAtMs: Date.now() }, ...prev].slice(0, 4));
      onActivityChange?.();
      if (tone === 'neutral' || tone === 'success') {
        window.setTimeout(() => {
          setToasts((prev) => prev.filter((t) => t.id !== id));
        }, 4500);
      }
    },
    [onActivityChange],
  );

  const startJob = useCallback(
    (input: {
      module: string;
      operation: string;
      stage: string;
      framesTotal?: number | null;
      runtimeLabel?: string;
      cancellable?: boolean;
      onCancel?: () => Promise<void> | void;
    }) => {
      const id = `job-${Date.now()}-${++seq.current}`;
      const record: ActiveJobRecord = {
        id,
        module: input.module,
        operation: input.operation,
        stage: input.stage,
        status: 'preparing',
        framesDone: 0,
        framesTotal: input.framesTotal ?? null,
        progressPct: null,
        runtimeLabel: input.runtimeLabel,
        startedAtMs: Date.now(),
        cancellable: Boolean(input.cancellable && input.onCancel),
        onCancel: input.onCancel,
      };
      setJobs((prev) => [record, ...prev].slice(0, 12));
      return id;
    },
    [],
  );

  const updateJob = useCallback((id: string, patch: Partial<ActiveJobRecord>) => {
    setJobs((prev) => prev.map((j) => (j.id === id ? { ...j, ...patch } : j)));
  }, []);

  const finishJob = useCallback(
    (
      id: string,
      status: 'completed' | 'completed_with_warnings' | 'failed' | 'cancelled',
      patch?: Partial<ActiveJobRecord>,
    ) => {
      setJobs((prev) =>
        prev.map((j) => {
          if (j.id !== id) return j;
          const nextStage =
            status === 'completed'
              ? 'Finalized outputs'
              : status === 'completed_with_warnings'
                ? 'Completed with warnings'
                : status === 'cancelled'
                  ? 'Cancelled'
                  : 'Failed';
          const pct = status === 'completed' || status === 'completed_with_warnings' ? 100 : j.progressPct;
          const msg = patch?.errorMessage ? formatForensicError(patch.errorMessage, j.operation).summary : undefined;
          return {
            ...j,
            ...patch,
            status,
            stage: patch?.stage || nextStage,
            progressPct: patch?.progressPct !== undefined ? patch.progressPct : pct,
            endedAtMs: Date.now(),
            errorMessage: msg || patch?.errorMessage,
          };
        }),
      );
      onActivityChange?.();
    },
    [onActivityChange],
  );

  const requestCancelJob = useCallback(async (id: string) => {
    let cancelHandler: (() => Promise<void> | void) | undefined;
    setJobs((prev) =>
      prev.map((j) => {
        if (j.id !== id) return j;
        cancelHandler = j.onCancel;
        return { ...j, cancelRequested: true, stage: 'Cancellation requested — awaiting safe stop' };
      }),
    );
    if (cancelHandler) {
      await cancelHandler();
    }
  }, []);

  const clearCompletedJobs = useCallback(() => {
    setJobs((prev) => prev.filter((j) => ['queued', 'preparing', 'processing'].includes(j.status)));
  }, []);

  const value = useMemo(
    () => ({
      jobs,
      toasts,
      notify,
      dismissToast,
      startJob,
      updateJob,
      finishJob,
      requestCancelJob,
      clearCompletedJobs,
    }),
    [jobs, toasts, notify, dismissToast, startJob, updateJob, finishJob, requestCancelJob, clearCompletedJobs],
  );

  return <FeedbackContext.Provider value={value}>{children}</FeedbackContext.Provider>;
};

export function useWorkbenchFeedback(): FeedbackContextValue {
  const ctx = useContext(FeedbackContext);
  if (!ctx) {
    throw new Error('useWorkbenchFeedback must be used within WorkbenchFeedbackProvider');
  }
  return ctx;
}
