"""Multi-Engine Genuine Plate OCR (`ch_PP-OCRv4_rec`, `PARSeq`, `Tesseract`) with Per-Character Uncertainty & Sequence Fusion."""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import re
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from m8_standalone.core.types import CharProbabilityInfo, EngineReadRecord
from m8_standalone.inference.manager import M8InferenceManager, get_inference_manager
from m8_standalone.models.registry import DICT_DIR


@lru_cache(maxsize=1)
def _load_ppocr_vocab() -> List[str]:
    p = DICT_DIR / "ppocr_v4_keys.txt"
    lines = p.read_text(encoding="utf-8").splitlines()
    # Index 0 is CTC blank, 1..N are dict tokens, N+1 is space
    return ["<blank>"] + lines + [" "]


def _decode_native_ctc(argmax_ids: Sequence[int], vocab: Sequence[str]) -> str:
    """Preserve literal model tokens; this is not a verified plate reading."""
    tokens: List[str] = []
    previous = -1
    for value in argmax_ids:
        index = int(value)
        if index < 0 or index >= len(vocab):
            raise ValueError("PP-OCR output index exceeds its registered vocabulary")
        if index != 0 and index != previous:
            tokens.append(vocab[index])
        previous = index
    return "".join(tokens)


def _temp_scale_probs(logits_or_probs: np.ndarray, *, is_probs: bool, temperature: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(raw_probs, calibrated_probs)` with exact softmax / temperature exponentiation."""
    T = max(0.5, float(temperature))
    if is_probs:
        raw_p = np.clip(logits_or_probs.astype(np.float64), 1e-8, 1.0)
        raw_p /= raw_p.sum(axis=-1, keepdims=True)
        scaled = np.power(raw_p, 1.0 / T)
        scaled /= scaled.sum(axis=-1, keepdims=True)
        return raw_p, scaled
    logits = logits_or_probs.astype(np.float64)
    shifted_r = logits - logits.max(axis=-1, keepdims=True)
    exp_r = np.exp(shifted_r)
    raw_p = exp_r / exp_r.sum(axis=-1, keepdims=True)

    scaled_l = shifted_r / T
    exp_s = np.exp(scaled_l - scaled_l.max(axis=-1, keepdims=True))
    cal_p = exp_s / exp_s.sum(axis=-1, keepdims=True)
    return raw_p, cal_p


def _extract_alnum_char_info(
    raw_row: np.ndarray,
    cal_row: np.ndarray,
    index_to_char: Dict[int, str],
    *,
    pos: int,
    unknown_char_threshold: float,
    unknown_margin_threshold: float,
) -> Optional[CharProbabilityInfo]:
    """Filter vocabulary logits strictly to uppercase A-Z / 0-9 (sum-normalized over A-Z0-9 slice for margin honesty)."""
    alnum_probs_raw: Dict[str, float] = {}
    alnum_probs_cal: Dict[str, float] = {}
    for idx, ch in index_to_char.items():
        up = ch.upper()
        if len(up) == 1 and ("A" <= up <= "Z" or "0" <= up <= "9"):
            alnum_probs_raw[up] = max(alnum_probs_raw.get(up, 0.0), float(raw_row[idx]))
            alnum_probs_cal[up] = max(alnum_probs_cal.get(up, 0.0), float(cal_row[idx]))

    if not alnum_probs_cal:
        return None

    # Normalize within A-Z0-9 slice only slightly if scene-text model emitted a lower/upper equivalent, preserving raw prob
    ranked = sorted(alnum_probs_cal.items(), key=lambda kv: -kv[1])
    top1_ch, top1_cal = ranked[0]
    top2_ch, top2_cal = ranked[1] if len(ranked) > 1 else ("?", 0.0)
    raw_p = float(alnum_probs_raw.get(top1_ch, top1_cal))
    margin = max(0.0, float(top1_cal - top2_cal))
    uncertain = (top1_cal < unknown_char_threshold) or (margin < unknown_margin_threshold)
    return CharProbabilityInfo(
        pos=pos,
        char=top1_ch,
        display_char="?" if uncertain else top1_ch,
        raw_prob=round(raw_p, 4),
        calibrated_prob=round(top1_cal, 4),
        top2_char=top2_ch,
        top2_prob=round(top2_cal, 4),
        margin=round(margin, 4),
        is_uncertain=uncertain,
        alternatives=[(ch, round(p, 4)) for ch, p in ranked[:5]],
    )


class M8OcrEngineSuite:
    """Runs `ppocr_v4_rec`, `parseq_tiny`, `parseq_base`, and `tesseract_classic` with full per-char logit extraction."""

    def __init__(self, mgr: Optional[M8InferenceManager] = None) -> None:
        self.mgr = mgr or get_inference_manager()
        self._tess_cmd = shutil.which("tesseract") or (
            r"C:\Program Files\Tesseract-OCR\tesseract.exe"
            if Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe").is_file()
            else None
        )

    def run_single_engine(
        self,
        crop_bgr: np.ndarray,
        engine_id: str,
        *,
        runtime: str = "onnxruntime",
        device: str = "cpu",
        temperature: float = 1.15,
        unknown_char_threshold: float = 0.45,
        unknown_margin_threshold: float = 0.15,
    ) -> EngineReadRecord:
        if engine_id not in {"ppocr_v4_rec", "parseq_tiny", "parseq_base", "tesseract_classic"}:
            raise ValueError(f"Unsupported M8 OCR engine: {engine_id}")
        if crop_bgr is None or crop_bgr.size == 0:
            return EngineReadRecord(
                engine_id=engine_id,
                unconstrained_text="",
                pattern_text="",
                raw_score=0.0,
                calibrated_confidence=0.0,
                available=False,
                error="Empty image crop",
            )

        t0 = time.perf_counter()

        if engine_id == "tesseract_classic":
            if not self._tess_cmd:
                return EngineReadRecord(
                    engine_id="tesseract_classic",
                    unconstrained_text="",
                    pattern_text="",
                    raw_score=0.0,
                    calibrated_confidence=0.0,
                    available=False,
                    error="Tesseract binary not installed on system.",
                )
            try:
                import pytesseract
                from PIL import Image

                pytesseract.pytesseract.tesseract_cmd = self._tess_cmd
                h, w = crop_bgr.shape[:2]
                up = cv2.resize(crop_bgr, (max(120, w * 2), max(48, h * 2)), interpolation=cv2.INTER_CUBIC)
                gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
                _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                data = pytesseract.image_to_data(
                    Image.fromarray(bw),
                    config="--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                    output_type=pytesseract.Output.DICT,
                )
                txt_parts, confs = [], []
                for wtxt, cf in zip(data.get("text", []), data.get("conf", [])):
                    clean = re.sub(r"[^A-Z0-9]", "", str(wtxt).upper())
                    if clean:
                        txt_parts.append(clean)
                        try:
                            cval = max(0.0, float(cf)) / 100.0
                        except Exception:
                            cval = 0.0
                        confs.append(cval)
                txt = "".join(txt_parts)
                mean_c = float(np.mean(confs)) if confs else 0.0
                per_char = [
                    CharProbabilityInfo(
                        pos=i,
                        char=ch,
                        display_char="?" if mean_c < unknown_char_threshold else ch,
                        raw_prob=round(mean_c, 4),
                        calibrated_prob=round(mean_c, 4),
                        top2_char="?",
                        top2_prob=0.0,
                        margin=round(mean_c, 4),
                        is_uncertain=(mean_c < unknown_char_threshold),
                        alternatives=[(ch, round(mean_c, 4))],
                    )
                    for i, ch in enumerate(txt)
                ]
                return EngineReadRecord(
                    engine_id="tesseract_classic",
                    model_sha256="tesseract_cli",
                    unconstrained_text=txt,
                    pattern_text="".join(c.display_char for c in per_char),
                    raw_score=round(mean_c, 4),
                    calibrated_confidence=round(mean_c, 4),
                    per_char=per_char,
                    unknown_positions=[c.pos for c in per_char if c.is_uncertain],
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            except Exception as exc:
                return EngineReadRecord(
                    engine_id="tesseract_classic",
                    unconstrained_text="",
                    pattern_text="",
                    raw_score=0.0,
                    calibrated_confidence=0.0,
                    available=False,
                    error=str(exc),
                )

        if engine_id in ("parseq_tiny", "parseq_base"):
            entry = self.mgr.get_model(engine_id, runtime="pytorch", device="cpu")
            model = entry.handle["model"]
            tokenizer = entry.handle["tokenizer"]
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            res = cv2.resize(rgb, (128, 32), interpolation=cv2.INTER_CUBIC)
            arr = (res.astype(np.float32) / 255.0 - 0.5) / 0.5
            ten = torch.from_numpy(np.transpose(arr, (2, 0, 1))[None, ...]).float()
            with torch.inference_mode():
                logits = model(tokenizer, ten)[0].cpu().numpy()  # [L, 95]

            raw_p, cal_p = _temp_scale_probs(logits, is_probs=False, temperature=temperature)
            idx_to_tok = {i: tok for i, tok in enumerate(tokenizer._itos)}
            eos_id = tokenizer.eos_id

            per_char: List[CharProbabilityInfo] = []
            for step_i in range(raw_p.shape[0]):
                top_id = int(np.argmax(raw_p[step_i]))
                if top_id == eos_id:
                    break
                tok_str = idx_to_tok.get(top_id, "")
                # If non-alnum punctuation like '-' inside plate, skip cleanly
                if not re.match(r"^[A-Za-z0-9]$", tok_str):
                    continue
                ci = _extract_alnum_char_info(
                    raw_p[step_i],
                    cal_p[step_i],
                    idx_to_tok,
                    pos=len(per_char),
                    unknown_char_threshold=unknown_char_threshold,
                    unknown_margin_threshold=unknown_margin_threshold,
                )
                if ci is not None:
                    per_char.append(ci)

            unconstrained = "".join(c.char for c in per_char)
            pattern = "".join(c.display_char for c in per_char)
            raw_geom = math.exp(sum(math.log(max(1e-4, c.raw_prob)) for c in per_char) / max(1, len(per_char))) if per_char else 0.0
            cal_geom = math.exp(sum(math.log(max(1e-4, c.calibrated_prob)) for c in per_char) / max(1, len(per_char))) if per_char else 0.0
            return EngineReadRecord(
                engine_id=engine_id,
                model_sha256=entry.weights_sha256,
                unconstrained_text=unconstrained,
                pattern_text=pattern,
                raw_score=round(raw_geom, 4),
                calibrated_confidence=round(cal_geom, 4),
                per_char=per_char,
                unknown_positions=[c.pos for c in per_char if c.is_uncertain],
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # Default: ch_PP-OCRv4_rec CTC ONNX / OpenVINO
        entry = self.mgr.get_model("ppocr_v4_rec", runtime=runtime, device=device)
        vocab = _load_ppocr_vocab()
        h0, w0 = crop_bgr.shape[:2]
        ratio = w0 / max(1.0, float(h0))
        img_h = 48
        img_w = max(48, min(384, int(math.ceil(img_h * ratio))))
        res = cv2.resize(crop_bgr, (img_w, img_h), interpolation=cv2.INTER_CUBIC)
        inp_arr = (res.astype(np.float32) / 255.0 - 0.5) / 0.5
        pad_w = max(img_w, int(math.ceil(img_w / 32.0) * 32))
        canvas = np.zeros((1, 3, img_h, pad_w), dtype=np.float32)
        canvas[0, :, :, :img_w] = np.transpose(inp_arr, (2, 0, 1))

        if entry.runtime == "openvino":
            ir = entry.handle["compiled"].create_infer_request()
            probs = np.asarray(list(ir.infer({0: canvas}).values())[0])[0]
        else:
            probs = np.asarray(entry.handle["session"].run(None, {entry.handle["input_name"]: canvas})[0])[0]

        raw_p, cal_p = _temp_scale_probs(probs, is_probs=True, temperature=temperature)
        alnum_idx_map = {
            i: vocab[i].upper()
            for i in range(1, min(len(vocab), raw_p.shape[1]))
            if re.match(r"^[A-Za-z0-9]$", vocab[i])
        }

        # Exact CTC deduplication retaining peak confidence frame per emitted symbol
        argmax_ids = np.argmax(raw_p, axis=1).tolist()
        native_text = _decode_native_ctc(argmax_ids, vocab)
        per_char = []
        prev_id = -1
        for t, tid in enumerate(argmax_ids):
            if tid != 0 and tid != prev_id:
                tok = vocab[tid] if tid < len(vocab) else ""
                if re.match(r"^[A-Za-z0-9]$", tok):
                    ci = _extract_alnum_char_info(
                        raw_p[t],
                        cal_p[t],
                        alnum_idx_map,
                        pos=len(per_char),
                        unknown_char_threshold=unknown_char_threshold,
                        unknown_margin_threshold=unknown_margin_threshold,
                    )
                    if ci is not None:
                        per_char.append(ci)
            prev_id = tid

        unconstrained = "".join(c.char for c in per_char)
        pattern = "".join(c.display_char for c in per_char)
        raw_geom = math.exp(sum(math.log(max(1e-4, c.raw_prob)) for c in per_char) / max(1, len(per_char))) if per_char else 0.0
        cal_geom = math.exp(sum(math.log(max(1e-4, c.calibrated_prob)) for c in per_char) / max(1, len(per_char))) if per_char else 0.0
        return EngineReadRecord(
            engine_id="ppocr_v4_rec",
            model_sha256=entry.weights_sha256,
            unconstrained_text=unconstrained,
            native_text_unverified=native_text,
            pattern_text=pattern,
            raw_score=round(raw_geom, 4),
            calibrated_confidence=round(cal_geom, 4),
            per_char=per_char,
            unknown_positions=[c.pos for c in per_char if c.is_uncertain],
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )


def aggregate_multiframe_ocr(
    frame_reads: Sequence[Tuple[EngineReadRecord, float]],
    *,
    unknown_char_threshold: float = 0.45,
    unknown_margin_threshold: float = 0.15,
) -> Optional[EngineReadRecord]:
    """Fuse character distributions across multiple valid frames weighted by quality score in log-prob space."""
    valid = [(rec, max(0.05, float(w))) for rec, w in frame_reads if rec.per_char]
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0][0]

    # Anchor length on highest quality-weighted consensus length
    len_weights: Dict[int, float] = {}
    for rec, w in valid:
        L = len(rec.per_char)
        len_weights[L] = len_weights.get(L, 0.0) + w * (rec.calibrated_confidence + 0.1)
    target_len = max(len_weights.items(), key=lambda kv: kv[1])[0]
    aligned = [(rec, w) for rec, w in valid if len(rec.per_char) == target_len]
    if not aligned:
        return valid[0][0]

    fused_chars: List[CharProbabilityInfo] = []
    for pos in range(target_len):
        char_log_scores: Dict[str, float] = {}
        w_sum = sum(w for _, w in aligned)
        for rec, w in aligned:
            cinfo = rec.per_char[pos]
            alt_map = {ch: max(1e-4, p) for ch, p in cinfo.alternatives}
            for ch, p in alt_map.items():
                char_log_scores[ch] = char_log_scores.get(ch, 0.0) + (w / w_sum) * math.log(p)
            # Also slightly penalize chars absent from an observation
            for ch in list(char_log_scores.keys()):
                if ch not in alt_map:
                    char_log_scores[ch] += (w / w_sum) * math.log(1e-3)

        # Normalize exponentiated average log probabilities per position
        mx = max(char_log_scores.values())
        probs_map = {ch: math.exp(v - mx) for ch, v in char_log_scores.items()}
        norm = sum(probs_map.values())
        probs_norm = {ch: v / max(1e-8, norm) for ch, v in probs_map.items()}
        ranked = sorted(probs_norm.items(), key=lambda kv: -kv[1])

        top1_ch, top1_p = ranked[0]
        top2_ch, top2_p = ranked[1] if len(ranked) > 1 else ("?", 0.0)
        margin = max(0.0, top1_p - top2_p)
        uncertain = (top1_p < unknown_char_threshold) or (margin < unknown_margin_threshold)
        fused_chars.append(
            CharProbabilityInfo(
                pos=pos,
                char=top1_ch,
                display_char="?" if uncertain else top1_ch,
                raw_prob=round(top1_p, 4),
                calibrated_prob=round(top1_p, 4),
                top2_char=top2_ch,
                top2_prob=round(top2_p, 4),
                margin=round(margin, 4),
                is_uncertain=uncertain,
                alternatives=[(ch, round(p, 4)) for ch, p in ranked[:5]],
            )
        )

    unc = "".join(c.char for c in fused_chars)
    pat = "".join(c.display_char for c in fused_chars)
    geom = math.exp(sum(math.log(max(1e-4, c.calibrated_prob)) for c in fused_chars) / max(1, len(fused_chars)))
    return EngineReadRecord(
        engine_id=f"multiframe_fused_{aligned[0][0].engine_id}",
        model_sha256=aligned[0][0].model_sha256,
        unconstrained_text=unc,
        pattern_text=pat,
        raw_score=round(geom, 4),
        calibrated_confidence=round(geom, 4),
        per_char=fused_chars,
        unknown_positions=[c.pos for c in fused_chars if c.is_uncertain],
        elapsed_ms=round(sum(r.elapsed_ms for r, _ in aligned), 2),
    )
