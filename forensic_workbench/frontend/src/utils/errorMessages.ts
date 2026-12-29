export interface FormattedError {
  summary: string;
  unchangedNote: string;
  recoveryHint: string;
  technicalDetails: string;
}

export function formatForensicError(rawMessage: string, contextLabel = 'This operation'): FormattedError {
  const raw = String(rawMessage || 'Unknown error');
  const lower = raw.toLowerCase();

  if (lower.includes('not found') || lower.includes('no such file') || lower.includes('404')) {
    return {
      summary: `${contextLabel} could not finish because the requested video file or artifact could not be located on disk.`,
      unchangedNote: 'Your original evidence record remains unmodified in session history.',
      recoveryHint: 'Select or re-import a valid video file in Load Footage and try again.',
      technicalDetails: raw,
    };
  }

  if (lower.includes('lead') || lower.includes('evidentiary') || lower.includes('policy') || lower.includes('blocked')) {
    return {
      summary: `${contextLabel} was blocked by forensic tier policy because a selected model or step requires LEAD (exploratory) permission.`,
      unchangedNote: 'No frames were altered and your original footage remains unchanged.',
      recoveryHint: 'Switch to an Evidentiary deterministic operation, or explicitly enable LEAD mode in Advanced Controls.',
      technicalDetails: raw,
    };
  }

  if (lower.includes('cuda') || lower.includes('onnx') || lower.includes('openvino') || lower.includes('runtime') || lower.includes('model')) {
    return {
      summary: `${contextLabel} could not finish because the selected AI model or runtime failed to initialize on this hardware.`,
      unchangedNote: 'Your original footage remains unchanged (read-only).',
      recoveryHint: 'Verify model availability in System Health & Models, choose a compatible runtime, or switch to Conservative mode.',
      technicalDetails: raw,
    };
  }

  if (lower.includes('validation') || lower.includes('greater than') || lower.includes('less than') || lower.includes('invalid') || lower.includes('roi')) {
    return {
      summary: `${contextLabel} could not start because one or more input parameters are outside valid bounds.`,
      unchangedNote: 'No processing ran and your original footage remains unchanged.',
      recoveryHint: 'Review highlighted parameter ranges in Advanced Controls (for example frame indices or ROI box coordinates).',
      technicalDetails: raw,
    };
  }

  if (lower.includes('timeout') || lower.includes('network') || lower.includes('failed to fetch')) {
    return {
      summary: `${contextLabel} lost contact with the local workbench backend or timed out before completing.`,
      unchangedNote: 'Your original source file remains untouched (read-only).',
      recoveryHint: 'Confirm the local workbench backend is running, reduce the frame range for heavy AI steps, and retry.',
      technicalDetails: raw,
    };
  }

  return {
    summary: `${contextLabel} could not finish due to a processing error.`,
    unchangedNote: 'Your original footage remains unchanged (read-only).',
    recoveryHint: 'Inspect technical details below, adjust parameters or processing range, and retry.',
    technicalDetails: raw,
  };
}
