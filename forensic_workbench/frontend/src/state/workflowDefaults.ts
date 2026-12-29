import { AutoPreprocessSettings, PreprocessStepDraft } from '../types';

export interface ParamFieldMeta {
  key: string;
  label: string;
  type: 'number' | 'boolean' | 'select';
  min?: number;
  max?: number;
  step?: number;
  options?: Array<{ value: string; label: string }>;
}

export interface ManualOperationSpec {
  module: 'M4' | 'M5' | 'M6';
  operation: string;
  label: string;
  description: string;
  category: string;
  tier: 'evidentiary' | 'lead';
  defaultParams: Record<string, any>;
  fields: ParamFieldMeta[];
}

export const DEFAULT_AUTO_PREPROCESS_SETTINGS: AutoPreprocessSettings = {
  allow_lead: false,
  apply_detail_cleanup: false,
  enable_stabilization: false,
};

export const MANUAL_PREPROCESS_CATALOG: ManualOperationSpec[] = [
  {
    module: 'M4',
    operation: 'm4_stabilize',
    label: 'Stabilization & Alignment',
    description: 'Compensates camera shake across frames (full recording only).',
    category: 'Stabilization',
    tier: 'evidentiary',
    defaultParams: { playback_codec: 'h264' },
    fields: [
      {
        key: 'playback_codec',
        label: 'Output Codec',
        type: 'select',
        options: [
          { value: 'h264', label: 'H.264 MP4' },
          { value: 'h265', label: 'H.265 MP4' },
        ],
      },
    ],
  },
  {
    module: 'M5',
    operation: 'bilateral_denoise',
    label: 'Edge-Preserving Denoise',
    description: 'Reduces sensor grain while keeping sharp edges intact.',
    category: 'Denoising',
    tier: 'evidentiary',
    defaultParams: { d: 7, sigma_color: 0.12, sigma_space: 3.5 },
    fields: [
      { key: 'd', label: 'Diameter (px)', type: 'number', min: 3, max: 15, step: 2 },
      { key: 'sigma_color', label: 'Color Sigma', type: 'number', min: 0.01, max: 0.5, step: 0.02 },
      { key: 'sigma_space', label: 'Spatial Sigma', type: 'number', min: 1.0, max: 15.0, step: 0.5 },
    ],
  },
  {
    module: 'M5',
    operation: 'nlm_denoise',
    label: 'Non-Local Means Denoise',
    description: 'Stronger patch-based noise cleanup for grainy night footage.',
    category: 'Denoising',
    tier: 'evidentiary',
    defaultParams: { h: 6.0, template_window: 7, search_window: 21 },
    fields: [
      { key: 'h', label: 'Filter Strength', type: 'number', min: 1.0, max: 20.0, step: 0.5 },
      { key: 'template_window', label: 'Template Window', type: 'number', min: 3, max: 11, step: 2 },
      { key: 'search_window', label: 'Search Window', type: 'number', min: 7, max: 35, step: 2 },
    ],
  },
  {
    module: 'M5',
    operation: 'gamma',
    label: 'Low-Light Gamma Lift',
    description: 'Brightens dark regions non-linearly without clipping highlights.',
    category: 'Low-Light & Exposure',
    tier: 'evidentiary',
    defaultParams: { gamma: 1.35, luminance_only: true },
    fields: [
      { key: 'gamma', label: 'Gamma (>1 lifts shadows)', type: 'number', min: 0.25, max: 4.0, step: 0.05 },
      { key: 'luminance_only', label: 'Preserve color ratios', type: 'boolean' },
    ],
  },
  {
    module: 'M5',
    operation: 'shadow_enhancement',
    label: 'Shadow Recovery',
    description: 'Reveals dark shadow regions while limiting highlight bloom.',
    category: 'Low-Light & Exposure',
    tier: 'evidentiary',
    defaultParams: { gain: 0.45, shadow_threshold: 0.35, noise_aware_cap: true },
    fields: [
      { key: 'gain', label: 'Shadow Gain', type: 'number', min: 0.0, max: 2.0, step: 0.05 },
      { key: 'shadow_threshold', label: 'Shadow Threshold', type: 'number', min: 0.05, max: 0.8, step: 0.05 },
      { key: 'noise_aware_cap', label: 'Noise-aware cap', type: 'boolean' },
    ],
  },
  {
    module: 'M5',
    operation: 'highlight_preservation',
    label: 'Glare & Highlight Protection',
    description: 'Compresses blown headlights or sunlit plates before contrast boost.',
    category: 'Low-Light & Exposure',
    tier: 'evidentiary',
    defaultParams: { threshold: 0.78, compression: 0.5, detail_restore: 0.35 },
    fields: [
      { key: 'threshold', label: 'Knee Threshold', type: 'number', min: 0.5, max: 0.98, step: 0.02 },
      { key: 'compression', label: 'Compression', type: 'number', min: 0.05, max: 1.0, step: 0.05 },
      { key: 'detail_restore', label: 'Detail Restore', type: 'number', min: 0.0, max: 1.0, step: 0.05 },
    ],
  },
  {
    module: 'M5',
    operation: 'exposure',
    label: 'Exposure Compensation (EV)',
    description: 'Adjusts overall scene brightness in photographic stops.',
    category: 'Low-Light & Exposure',
    tier: 'evidentiary',
    defaultParams: { ev: 0.35, highlight_shoulder: 0.75, preserve_chroma: true },
    fields: [
      { key: 'ev', label: 'EV Stop Offset', type: 'number', min: -3.0, max: 3.0, step: 0.1 },
      { key: 'highlight_shoulder', label: 'Highlight Shoulder', type: 'number', min: 0.0, max: 1.0, step: 0.05 },
      { key: 'preserve_chroma', label: 'Preserve chroma', type: 'boolean' },
    ],
  },
  {
    module: 'M5',
    operation: 'clahe',
    label: 'Local Contrast (CLAHE)',
    description: 'Enhances local plate character and edge separation across tiles.',
    category: 'Contrast & Haze',
    tier: 'evidentiary',
    defaultParams: { clip_limit: 2.0, tile_size: 8, strength: 1.0 },
    fields: [
      { key: 'clip_limit', label: 'Clip Limit', type: 'number', min: 0.5, max: 8.0, step: 0.2 },
      { key: 'tile_size', label: 'Tile Grid Size', type: 'number', min: 2, max: 32, step: 2 },
      { key: 'strength', label: 'Blend Strength', type: 'number', min: 0.05, max: 1.0, step: 0.05 },
    ],
  },
  {
    module: 'M5',
    operation: 'gray_world',
    label: 'Color Cast Neutralization',
    description: 'Balances sodium-vapor or tinted CCTV color casts (disabled on IR).',
    category: 'Contrast & Haze',
    tier: 'evidentiary',
    defaultParams: { strength: 0.75, preserve_luminance: true, allow_on_ir: false },
    fields: [
      { key: 'strength', label: 'Strength', type: 'number', min: 0.05, max: 1.0, step: 0.05 },
      { key: 'preserve_luminance', label: 'Preserve luminance', type: 'boolean' },
    ],
  },
  {
    module: 'M5',
    operation: 'dark_channel_prior',
    label: 'Haze & Fog Removal',
    description: 'Reduces atmospheric haze and veiling glare across daylight scenes.',
    category: 'Contrast & Haze',
    tier: 'evidentiary',
    defaultParams: { omega: 0.75, patch_size: 15, t0: 0.18, guided_radius: 24 },
    fields: [
      { key: 'omega', label: 'Haze Factor', type: 'number', min: 0.1, max: 0.95, step: 0.05 },
      { key: 't0', label: 'Min Transmission', type: 'number', min: 0.05, max: 0.5, step: 0.02 },
      { key: 'guided_radius', label: 'Guided Radius', type: 'number', min: 4, max: 60, step: 2 },
    ],
  },
  {
    module: 'M6',
    operation: 'h26x_deblock',
    label: 'H.264 / H.265 Deblocking',
    description: 'Softens macroblock boundaries caused by heavy CCTV compression.',
    category: 'Sharpen & Deblur',
    tier: 'evidentiary',
    defaultParams: { strength: 0.65, block_size: '8', qp_hint: 0.0 },
    fields: [
      { key: 'strength', label: 'Deblock Strength', type: 'number', min: 0.1, max: 1.0, step: 0.05 },
      { key: 'qp_hint', label: 'QP Hint (0 = auto)', type: 'number', min: 0, max: 51, step: 1 },
    ],
  },
  {
    module: 'M6',
    operation: 'edge_aware_sharpen',
    label: 'Edge-Aware Sharpening',
    description: 'Crisps high-contrast edges and characters while protecting flat noise.',
    category: 'Sharpen & Deblur',
    tier: 'evidentiary',
    defaultParams: { strength: 0.9, radius: 1.4, edge_protection: 0.35, noise_protection: 0.45 },
    fields: [
      { key: 'strength', label: 'Sharpen Strength', type: 'number', min: 0.05, max: 3.0, step: 0.05 },
      { key: 'radius', label: 'Blur Radius', type: 'number', min: 0.5, max: 6.0, step: 0.1 },
      { key: 'noise_protection', label: 'Noise Protection', type: 'number', min: 0.0, max: 1.0, step: 0.05 },
    ],
  },
  {
    module: 'M6',
    operation: 'wiener_deblur',
    label: 'Classical Wiener Deblur',
    description: 'Measured inverse filtering for mild defocus or linear motion blur.',
    category: 'Sharpen & Deblur',
    tier: 'evidentiary',
    defaultParams: { blur_type: 'gaussian', kernel_size: 15, sigma: 1.5, k_nsr: 0.015 },
    fields: [
      {
        key: 'blur_type',
        label: 'Blur Model',
        type: 'select',
        options: [
          { value: 'gaussian', label: 'Gaussian' },
          { value: 'defocus', label: 'Defocus' },
          { value: 'motion', label: 'Linear Motion' },
        ],
      },
      { key: 'sigma', label: 'Sigma', type: 'number', min: 0.4, max: 6.0, step: 0.1 },
      { key: 'k_nsr', label: 'Noise-to-Signal K', type: 'number', min: 0.0005, max: 0.25, step: 0.005 },
    ],
  },
];

export function createInitialManualSteps(): PreprocessStepDraft[] {
  const defaultEnabled = new Set(['gamma', 'clahe']);
  return MANUAL_PREPROCESS_CATALOG.map((spec) => ({
    id: `step_${spec.operation}`,
    module: spec.module,
    operation: spec.operation,
    label: spec.label,
    description: spec.description,
    enabled: defaultEnabled.has(spec.operation),
    params: { ...spec.defaultParams },
    tier: spec.tier,
  }));
}
