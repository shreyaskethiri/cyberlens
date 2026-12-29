import type {
  AnalysisResponse,
  ModelSpecInfo,
  OperationCatalogEntry,
  ParamFieldSchema,
  PipelineRecipe,
  PipelineStep,
} from "../types";

export type WorkspaceId = "quick" | "professional" | "forensic";

export type DegradationCategory =
  | "auto"
  | "low_light"
  | "noise"
  | "fog_haze"
  | "rain"
  | "colour_contrast"
  | "exposure"
  | "ir_monochrome";

export type QuickRestorationMode = "conservative" | "ai_assisted";
export type QuickStrengthPreset = "conservative" | "balanced" | "strong";

export const STRENGTH_PRESET_SCALE: Record<QuickStrengthPreset, number> = {
  conservative: 0.72,
  balanced: 1.0,
  strong: 1.28,
};

export const CATEGORIES_LABEL: Record<string, string> = {
  brightness_exposure: "Brightness & Exposure",
  contrast: "Contrast & Tone",
  color: "Color Restoration",
  spatial_denoise: "Spatial Noise Reduction",
  temporal_denoise: "Temporal Multi-Frame",
  dehaze: "Fog & Haze Removal",
  ai_lowlight: "AI Low-Light (LEAD)",
  ai_denoise: "AI Denoising (LEAD)",
  ai_weather: "AI Weather / Rain (LEAD)",
  ai_dehaze: "AI Dehazing (LEAD)",
};

export const DEGRADATION_OPTIONS: {
  id: DegradationCategory;
  label: string;
  description: string;
}[] = [
  { id: "auto", label: "Auto-Detect", description: "Build pipeline from measured footage metrics" },
  { id: "low_light", label: "Low Light", description: "Underexposed shadows & dark scenes" },
  { id: "noise", label: "Sensor Noise / Grain", description: "Poisson-Gaussian grain & dark-frame noise" },
  { id: "fog_haze", label: "Fog & Haze", description: "Atmospheric veiling glare & contrast washout" },
  { id: "rain", label: "Rain Streaks", description: "Precipitation & temporal streak artifacts" },
  { id: "colour_contrast", label: "Colour & Contrast", description: "Sodium/amber color cast & flat tonal range" },
  { id: "exposure", label: "Overexposure / Glare", description: "Headlight clipping & highlight compression" },
  { id: "ir_monochrome", label: "IR Monochrome", description: "Infrared grayscale & illuminator bloom guard" },
];

export const OP_MODEL_ID_MAP: Record<string, string> = {
  ai_lowlight_zerodce: "zerodce_pp",
  ai_lowlight_retinexformer: "retinexformer",
  ai_denoise_fastdvdnet: "fastdvdnet",
  ai_denoise_restormer: "restormer_denoise",
  ai_derain_restormer: "restormer_derain",
  ai_dehaze_aodnet: "aodnet_dehaze",
};

export function clampParamToSchema(val: any, schema?: ParamFieldSchema): any {
  if (!schema) return val;
  if (schema.type === "bool") return Boolean(val);
  if (schema.type === "select") {
    const s = String(val);
    if (schema.options && schema.options.length > 0 && !schema.options.includes(s)) {
      return schema.default;
    }
    return s;
  }
  const num = Number(val);
  if (!Number.isFinite(num)) return schema.default;
  const min = schema.min ?? num;
  const max = schema.max ?? num;
  let clamped = Math.max(min, Math.min(max, num));
  if (schema.type === "int") {
    clamped = Math.round(clamped);
    if (schema.step && schema.step > 1 && schema.label?.toLowerCase().includes("odd")) {
      if (clamped % 2 === 0) clamped = clamped + 1 <= max ? clamped + 1 : clamped - 1;
    }
    return Math.max(min, Math.min(max, clamped));
  }
  const decimals = schema.step && schema.step < 0.01 ? 4 : schema.step && schema.step < 0.1 ? 3 : 2;
  return Number(clamped.toFixed(decimals));
}

export function getSchemaDefaults(entry?: OperationCatalogEntry | null): Record<string, any> {
  if (!entry) return {};
  const out: Record<string, any> = {};
  for (const [k, sc] of Object.entries(entry.param_schema || {})) {
    out[k] = sc.default;
  }
  return out;
}

export function sanitizeParamsForOp(
  entry: OperationCatalogEntry | undefined,
  rawParams: Record<string, any>
): Record<string, any> {
  if (!entry) return { ...rawParams };
  const cleaned: Record<string, any> = {};
  for (const [k, sc] of Object.entries(entry.param_schema || {})) {
    const candidate = rawParams[k] !== undefined ? rawParams[k] : sc.default;
    cleaned[k] = clampParamToSchema(candidate, sc);
  }
  return cleaned;
}

export function getSupportedRuntimesForOp(
  entry: OperationCatalogEntry | undefined,
  hardware: any
): string[] {
  if (!entry || !entry.param_schema?.runtime) return [];
  const rawOptions = entry.param_schema.runtime.options || ["auto"];
  const ortProviders: string[] = hardware?.onnxruntime_providers || [];
  const ovDevices: string[] = hardware?.openvino_devices || [];
  const hasOrt = ortProviders.length > 0 && !String(ortProviders[0]).startsWith("error:");
  const hasOv = ovDevices.length > 0 && !String(ovDevices[0]).startsWith("error:");

  return rawOptions.filter((rt) => {
    if (rt === "auto" || rt === "pytorch") return true;
    if (rt === "onnxruntime") return hasOrt;
    if (rt === "openvino") return hasOv;
    return false;
  });
}

export function getSupportedDevicesForRuntime(
  runtime: string,
  hardware: any
): string[] {
  const cudaOk = Boolean(hardware?.cuda_available);
  const ovDevices: string[] = Array.isArray(hardware?.openvino_devices) ? hardware.openvino_devices : [];
  const ortProviders: string[] = Array.isArray(hardware?.onnxruntime_providers) ? hardware.onnxruntime_providers : [];

  const rt = (runtime || "auto").toLowerCase();
  const out = ["auto", "cpu"];

  if (rt === "openvino" || rt === "auto") {
    if (ovDevices.some((d) => String(d).toUpperCase() === "GPU")) {
      out.push("gpu");
    }
  }
  if ((rt === "pytorch" || rt === "auto") && cudaOk) {
    out.push("cuda");
  }
  if (rt === "onnxruntime" && ortProviders.includes("CUDAExecutionProvider") && !out.includes("cuda")) {
    out.push("cuda");
  }
  return out;
}

const NEUTRAL_ONE_ANCHOR_PARAMS = new Set(["gamma", "contrast", "scale"]);
const SIGNED_DELTA_PARAMS = new Set(["delta", "ev", "temperature_shift", "r_bias", "g_bias", "b_bias"]);
const FIXED_THRESHOLD_PARAMS = new Set([
  "pivot",
  "shadow_threshold",
  "scene_threshold",
  "threshold",
  "low_percentile",
  "high_percentile",
  "low_pct",
  "high_pct",
  "target_luminance",
  "min_gamma",
  "max_gamma",
  "black_point",
  "white_point",
  "t0",
  "tile_size",
  "tile_overlap",
  "window_radius",
  "noise_sigma",
  "template_window",
  "search_window",
  "kernel_size",
  "patch_size",
  "guided_radius",
  "guided_eps",
]);

/**
 * Scale only real numeric parameters present in the operation's validated schema.
 * Never invents phantom controls.
 */
export function scaleStepParamsWithFactor(
  baseStep: PipelineStep,
  entry: OperationCatalogEntry | undefined,
  multiplier: number
): PipelineStep {
  if (!entry) return { ...baseStep };
  const schema = entry.param_schema || {};
  const nextParams = { ...baseStep.params };

  for (const [key, sc] of Object.entries(schema)) {
    if (sc.type !== "float" && sc.type !== "int") continue;
    if (FIXED_THRESHOLD_PARAMS.has(key)) continue;

    const baseVal = Number(baseStep.params[key] ?? sc.default);
    if (!Number.isFinite(baseVal)) continue;

    let scaled = baseVal;
    if (NEUTRAL_ONE_ANCHOR_PARAMS.has(key)) {
      scaled = 1.0 + (baseVal - 1.0) * multiplier;
    } else if (SIGNED_DELTA_PARAMS.has(key)) {
      scaled = baseVal * multiplier;
    } else if (key === "gamma" || key === "clip_limit") {
      scaled = 1.0 + (baseVal - 1.0) * multiplier;
    } else if (
      key === "strength" ||
      key === "gain" ||
      key === "omega" ||
      key === "h" ||
      key === "sigma" ||
      key === "sigma_psd" ||
      key === "amount" ||
      key === "compression" ||
      key === "chroma_boost" ||
      key === "neutralize_strength" ||
      key === "motion_h"
    ) {
      scaled = baseVal * multiplier;
    }

    nextParams[key] = clampParamToSchema(scaled, sc);
  }

  return {
    ...baseStep,
    params: sanitizeParamsForOp(entry, nextParams),
  };
}

export function buildQuickEnhanceResult(args: {
  selectedDegradations: DegradationCategory[];
  quickMode: QuickRestorationMode;
  strengthScale: number;
  analysis: AnalysisResponse | null;
  opsByName: Record<string, OperationCatalogEntry>;
  isVideo: boolean;
  baseFlags: Pick<
    PipelineRecipe,
    "temporal_consistency_enabled" | "preserve_bit_depth" | "allow_lead_operations" | "watermark_lead_outputs" | "ir_policy"
  >;
}): {
  recipe: PipelineRecipe;
  summaryPoints: string[];
  requiredModelIds: string[];
} {
  const { selectedDegradations, quickMode, strengthScale, analysis, opsByName, isVideo, baseFlags } = args;
  const allowAi = quickMode === "ai_assisted";
  const cats = new Set<DegradationCategory>(selectedDegradations.length ? selectedDegradations : ["auto"]);
  const rawSteps: {
    operation: string;
    params: Record<string, any>;
    reason: string;
    param_source: string;
  }[] = [];
  const summaryPoints: string[] = [];

  const isIrDetected = Boolean(analysis?.summary?.is_ir_monochrome);
  const irActive = cats.has("ir_monochrome") || isIrDetected;

  const pushOp = (operation: string, overrideParams: Record<string, any>, reason: string, source = "auto_estimated") => {
    const entry = opsByName[operation];
    if (!entry) return;
    if (rawSteps.some((s) => s.operation === operation)) return;
    rawSteps.push({
      operation,
      params: sanitizeParamsForOp(entry, { ...getSchemaDefaults(entry), ...overrideParams }),
      reason,
      param_source: source,
    });
  };

  if (cats.has("auto")) {
    if (analysis && analysis.recommendations.recommended_steps.length > 0) {
      for (const rs of analysis.recommendations.recommended_steps) {
        const entry = opsByName[rs.operation];
        if (!entry) continue;
        if (!allowAi && entry.default_tier === "lead") {
          // Substitute evidentiary equivalent cleanly when operator selected Conservative mode
          if (rs.operation === "ai_lowlight_zerodce" || rs.operation === "ai_lowlight_retinexformer") {
            pushOp("gamma", { gamma: 1.55, luminance_only: true }, "Conservative equivalent of low-light lift (luminance-preserving gamma).");
          } else if (rs.operation === "ai_denoise_fastdvdnet" || rs.operation === "ai_denoise_restormer") {
            pushOp(isVideo ? "temporal_scene_aware" : "nlm_denoise", {}, "Conservative evidentiary denoising alternative.");
          } else if (rs.operation === "ai_derain_restormer") {
            pushOp("derain_temporal", {}, "Deterministic temporal streak rejection (evidentiary safe).");
          } else if (rs.operation === "ai_dehaze_aodnet") {
            pushOp("dark_channel_prior", { omega: 0.78, t0: 0.16 }, "Deterministic Dark Channel Prior dehaze (evidentiary safe).");
          }
          continue;
        }
        pushOp(rs.operation, rs.params || {}, rs.reason || "Recommended from measured footage telemetry.", rs.param_source || "auto_estimated");
      }
      summaryPoints.push(...analysis.recommendations.reasons);
    } else {
      // Fallback when footage has not been analyzed yet or fell inside nominal bounds
      if (allowAi) {
        if (isVideo) {
          pushOp("ai_denoise_fastdvdnet", { strength: 0.75, noise_sigma: 0 }, "Multi-frame neural noise suppression before tonal recovery.");
        }
        pushOp("ai_lowlight_zerodce", { strength: 0.75 }, "Zero-DCE++ curve recovery for dark CCTV regions.");
      } else {
        if (isVideo) {
          pushOp("temporal_scene_aware", { window_radius: 2, motion_h: 0.055 }, "Scene-aware temporal denoising before tonal expansion.");
        }
        pushOp("gamma", { gamma: 1.4, luminance_only: true }, "Calibrated monotonic gamma lift preserving chromaticity ratios.");
        pushOp("clahe", { clip_limit: 1.8, tile_size: 8, strength: 0.85 }, "Bounded local contrast improvement without over-amplifying highlights.");
      }
      summaryPoints.push("Balanced baseline restoration ready for preview on the active clip.");
    }

    // Ensure switching explicitly to AI-Assisted includes verified LEAD neural steps in safe forensic order (denoise BEFORE tonal lift)
    if (allowAi) {
      const noise = Number(analysis?.summary?.noise_sigma ?? 0);
      const lum = Number(analysis?.summary?.luminance_mean ?? 0.35);
      const haze = Number(analysis?.summary?.haze_indicator ?? 0);
      if ((noise >= 0.014 || (isVideo && lum < 0.16)) && !rawSteps.some((s) => s.operation.startsWith("ai_denoise_"))) {
        const opName = isVideo ? "ai_denoise_fastdvdnet" : "ai_denoise_restormer";
        const entry = opsByName[opName];
        if (entry) {
          rawSteps.unshift({
            operation: opName,
            params: sanitizeParamsForOp(entry, { ...getSchemaDefaults(entry), strength: 0.85 }),
            reason: `Pre-lift neural denoising paired with low-light enhancement (σ=${noise.toFixed(4)}) prevents dark sensor grain blowup.`,
            param_source: "auto_estimated",
          });
        }
      }
      if (lum < 0.35 && !rawSteps.some((s) => s.operation.startsWith("ai_lowlight_"))) {
        pushOp("ai_lowlight_zerodce", { strength: 0.8 }, `Luminance (${lum.toFixed(3)}) paired with Zero-DCE++ curve estimation (LEAD tier).`);
      }
      if (haze >= 0.35 && !irActive && !rawSteps.some((s) => s.operation.includes("dehaze"))) {
        pushOp("ai_dehaze_aodnet", { strength: 0.8 }, `Atmospheric haze indicator (${haze.toFixed(3)}) treated with AOD-Net (LEAD tier).`);
      }
      if (!rawSteps.some((s) => s.operation.startsWith("ai_"))) {
        pushOp("ai_lowlight_zerodce", { strength: 0.55 }, "Gentle Zero-DCE++ neural tone curve selected in AI-Assisted mode (LEAD tier).");
      }
    }
  } else {
    // Explicit single or multi-select degradations ordered forensically:
    // 1) Denoise first so tonal lift never boosts grain
    if (cats.has("noise")) {
      if (allowAi) {
        pushOp(
          isVideo ? "ai_denoise_fastdvdnet" : "ai_denoise_restormer",
          { strength: 0.85 },
          isVideo ? "FastDVDnet 5-frame neural video denoising (LEAD tier)." : "Restormer Transformer spatial denoising (LEAD tier).",
          "operator_set"
        );
        summaryPoints.push("Noise suppressed first via verified neural denoising before contrast expansion.");
      } else {
        if (isVideo) {
          pushOp("temporal_scene_aware", { window_radius: 2, motion_h: 0.055, scene_threshold: 0.22 }, "Scene-aware multi-frame noise reduction (Evidentiary).", "operator_set");
        }
        pushOp("anscombe_vst_denoise", { strength: 1.0, denoiser: "nlm" }, "Anscombe variance-stabilized Poisson-Gaussian denoising.", "operator_set");
        summaryPoints.push("Temporal + Anscombe VST noise reduction applied prior to tonal adjustment.");
      }
    }

    // 2) Rain streak separation
    if (cats.has("rain")) {
      if (allowAi) {
        pushOp("ai_derain_restormer", { strength: 0.9 }, "Restormer rain-streak removal Transformer (LEAD tier).", "operator_set");
        summaryPoints.push("Rain streaks targeted via Restormer (inspect static fine textures against raw frame).");
      } else {
        pushOp("derain_temporal", { window_radius: 2, bright_streak_reject: 0.14 }, "Temporal bright-streak outlier rejection (Evidentiary).", "operator_set");
        summaryPoints.push("Moving bright rain streaks attenuated using multi-frame median/rejection.");
      }
    }

    // 3) Highlight / IR bloom guard
    if (cats.has("exposure") || irActive) {
      if (irActive) {
        pushOp("exposure_select_fuse", { mode: "anti_bloom", window_radius: 1 }, "IR monochrome anti-bloom exposure fusion (zero color synthesis).", "operator_set");
        summaryPoints.push("IR monochrome detected/selected: color synthesis excluded; anti-bloom protection armed.");
      } else {
        const lum = Number(analysis?.summary?.luminance_mean ?? 0.5);
        pushOp("highlight_preservation", { threshold: 0.76, compression: 0.55, detail_restore: 0.35 }, "Roll off clipped highlights while retaining midtone structure.", "operator_set");
        if (lum > 0.65) {
          pushOp("exposure", { ev: -0.45, highlight_shoulder: 0.5, preserve_chroma: true }, "Negative EV exposure trim to recover bright highlights.", "operator_set");
        }
        summaryPoints.push("Highlight shoulder compression configured to curb headlight/lamp bloom.");
      }
    }

    // 4) Low-light illumination lift
    if (cats.has("low_light")) {
      if (!cats.has("noise") && isVideo) {
        pushOp("temporal_scene_aware", { window_radius: 2, motion_h: 0.05, scene_threshold: 0.22 }, "Light temporal denoising prevents amplifying dark-frame sensor noise.", "operator_set");
      }
      if (allowAi) {
        pushOp("ai_lowlight_zerodce", { strength: 0.85 }, "Zero-DCE++ non-reference illumination curve estimation (LEAD tier).", "operator_set");
        summaryPoints.push("Low-light shadows lifted via Zero-DCE++ (LEAD tier); pair checked against raw evidence.");
      } else {
        pushOp("gamma", { gamma: 1.55, luminance_only: true }, "Calibrated luminance gamma curve lifting dark detail.", "operator_set");
        pushOp("shadow_enhancement", { gain: 0.55, shadow_threshold: 0.36, noise_aware_cap: true }, "Noise-capped shadow boost limiting grain blowup.", "operator_set");
        summaryPoints.push("Evidentiary luminance gamma + noise-capped shadow recovery enabled.");
      }
    }

    // 5) Atmospheric fog / haze
    if (cats.has("fog_haze")) {
      if (allowAi && !irActive) {
        pushOp("ai_dehaze_aodnet", { strength: 0.85 }, "AOD-Net atmospheric scattering dehaze (LEAD tier).", "operator_set");
        summaryPoints.push("Haze and veiling glare reduced using AOD-Net.");
      } else {
        pushOp("dark_channel_prior", { omega: 0.78, patch_size: 15, t0: 0.16, guided_radius: 25, guided_eps: 0.005 }, "Guided Dark Channel Prior atmospheric transmission recovery.", "operator_set");
        summaryPoints.push("Classical Dark Channel Prior dehazing restores mid/distant scene contrast.");
      }
    }

    // 6) Colour cast & contrast (refuses chromatic recovery on IR monochrome)
    if (cats.has("colour_contrast")) {
      if (!irActive) {
        pushOp("gray_world", { strength: 0.65, preserve_luminance: true, allow_on_ir: false }, "Luminance-preserving partial Gray World neutral balance.", "operator_set");
      }
      pushOp("clahe", { clip_limit: 2.0, tile_size: 8, strength: 0.9 }, "Bounded local contrast equalization without halo artifacts.", "operator_set");
      summaryPoints.push(
        irActive
          ? "Bounded CLAHE contrast applied cleanly (chromatic balance skipped under IR monochrome policy)."
          : "Color cast neutralized proportionally with bounded local CLAHE contrast."
      );
    }
  }

  const tsPrefix = Date.now();
  const scaledSteps: PipelineStep[] = rawSteps.map((rs, idx) => {
    const baseStep: PipelineStep = {
      step_id: `q_${tsPrefix}_${idx}`,
      operation: rs.operation,
      enabled: true,
      params: rs.params,
      param_source: rs.param_source,
      operator_reason: rs.reason,
    };
    return scaleStepParamsWithFactor(baseStep, opsByName[rs.operation], strengthScale);
  });

  const hasLead = scaledSteps.some((s) => opsByName[s.operation]?.default_tier === "lead");
  const requiredModelIds = Array.from(
    new Set(
      scaledSteps
        .map((s) => OP_MODEL_ID_MAP[s.operation])
        .filter((id): id is string => Boolean(id))
    )
  );

  const labelMode = allowAi && hasLead ? "AI-Assisted (LEAD)" : "Conservative (Evidentiary)";
  const recipe: PipelineRecipe = {
    recipe_id: `quick_${allowAi ? "ai" : "ev"}_${Array.from(cats).join("_")}`,
    name: `Quick Enhance · ${labelMode}`,
    steps: scaledSteps,
    temporal_consistency_enabled: isVideo ? baseFlags.temporal_consistency_enabled : false,
    preserve_bit_depth: baseFlags.preserve_bit_depth,
    allow_lead_operations: allowAi ? true : baseFlags.allow_lead_operations,
    watermark_lead_outputs: baseFlags.watermark_lead_outputs,
    ir_policy: baseFlags.ir_policy,
  };

  return { recipe, summaryPoints, requiredModelIds };
}

export function getRecipeSignature(recipe: PipelineRecipe): string {
  return JSON.stringify({
    steps: recipe.steps.map((s) => ({
      op: s.operation,
      en: s.enabled,
      p: s.params,
      roi: s.roi || null,
      rt: s.runtime || null,
      dv: s.device || null,
    })),
    tc: recipe.temporal_consistency_enabled,
    bd: recipe.preserve_bit_depth,
    al: recipe.allow_lead_operations,
    wm: recipe.watermark_lead_outputs,
    ir: recipe.ir_policy,
  });
}

export function downloadJsonFile(filename: string, payload: unknown): void {
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
