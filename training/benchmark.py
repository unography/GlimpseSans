from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import uharfbuzz as uhb
from fontTools.ttLib import TTFont

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from glimpsesans.spec import load_model, visual_spec_from_model
from glimpsesans.xor_filter import XorBloomierFilter

DEFAULT_FONT_PATH = REPO_ROOT / "dist" / "GlimpseSans.ttf"
DEFAULT_BENCH_DIR = REPO_ROOT / "training" / "data"
DEFAULT_MODEL_PATH = REPO_ROOT / "model" / "ner_model.json.gz"

LEADING_TITLES_ARTICLES: Set[str] = {
    "the", "a", "an",
    "mr", "mr.", "mrs", "mrs.", "ms", "ms.", "dr", "dr.",
    "prof", "prof.", "sen", "sen.", "rep", "rep.", "gov", "gov.",
    "pres", "pres.", "president", "ceo", "cfo", "cto", "st", "st.",
    "gen", "gen.", "col", "col.", "lt", "lt.", "capt", "capt.",
    "sgt", "sgt.", "rev", "rev.", "judge", "justice", "sir", "lord",
    "lady", "king", "queen", "prince", "princess", "pope", "saint",
}
PUNCT_STRIP_CHARS = ".,;:!?\"'()[]{}–—-"
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str
    text: str

    def key(self) -> Tuple[int, int, str]:
        return (self.start, self.end, self.label)


@dataclass
class FontExtractionResult:
    ner_spans: List[Span]
    glyphs: List[str]
    orphan_ner_glyphs: int = 0
    exact_verified: int = 0
    realigned_verified: int = 0
    unverified: int = 0


def parse_features(features_str: Optional[str]) -> Optional[Dict[str, int]]:
    if not features_str:
        return None
    out: Dict[str, int] = {}
    for raw in features_str.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.strip()] = int(v.strip())
        elif tok.startswith("-"):
            out[tok[1:].strip()] = 0
        elif tok.startswith("+"):
            out[tok[1:].strip()] = 1
        else:
            out[tok] = 1
    return out or None


def _strip_combining_marks(s: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", s)
        if unicodedata.category(ch) != "Mn"
    )


def _align_span_offsets(
    text: str,
    raw_start: int,
    raw_end: int,
    painted_text: str,
    saw_combining: bool = False,
) -> Tuple[int, int, str]:
    n = len(text)
    s = max(0, min(raw_start, n))
    e = max(s, min(raw_end, n))
    slice_raw = text[s:e]
    if painted_text and slice_raw == painted_text:
        return s, e, "exact"
    if saw_combining and painted_text and _strip_combining_marks(slice_raw) == painted_text:
        return s, e, "exact"

    s_tr, e_tr = s, e
    while s_tr < e_tr and text[s_tr].isspace():
        s_tr += 1
    while e_tr > s_tr and text[e_tr - 1].isspace():
        e_tr -= 1

    if painted_text:
        if text[s_tr:e_tr] == painted_text:
            return s_tr, e_tr, "realigned"
        if saw_combining and _strip_combining_marks(text[s_tr:e_tr]) == painted_text:
            return s_tr, e_tr, "realigned"
        pos = slice_raw.find(painted_text)
        if pos != -1:
            return s + pos, s + pos + len(painted_text), "realigned"
        if painted_text.startswith(text[s_tr:e_tr]) and s_tr + len(painted_text) <= n:
            if text[s_tr : s_tr + len(painted_text)] == painted_text:
                return s_tr, s_tr + len(painted_text), "realigned"
        if text[s_tr:e_tr].lower() == painted_text.lower():
            return s_tr, e_tr, "realigned"
        if saw_combining and _strip_combining_marks(text[s_tr:e_tr]).lower() == painted_text.lower():
            return s_tr, e_tr, "realigned"
        return s_tr, e_tr, "unverified"

    return s_tr, e_tr, "exact" if (s_tr == s and e_tr == e) else "realigned"


def _decode_base_glyph(gname: str, rev_cmap: Dict[str, str]) -> str:
    base = gname.rsplit(".", 1)[0]
    if base in rev_cmap:
        return rev_cmap[base]
    if base == "space":
        return " "
    return ""


def _ner_schema_from_model(
    model_data: Dict[str, Any],
) -> Tuple[Tuple[str, ...], Dict[str, str], Dict[str, str], Dict[str, str]]:
    vspec = visual_spec_from_model(model_data)
    classes = tuple(b.label for b in vspec.badges)
    suf_to_lbl = {f".{f.key}": b.label for f, b in zip(vspec.families, vspec.badges)}
    badge_to_lbl = {b.glyph_name: b.label for b in vspec.badges}
    lbl_to_suf = {b.label: f".{f.key}" for f, b in zip(vspec.families, vspec.badges)}
    return classes, suf_to_lbl, badge_to_lbl, lbl_to_suf


def _lowercase_with_offsets(text: str, spans: Sequence[Span]) -> Tuple[str, List[Span]]:
    low_direct = text.lower()
    if len(low_direct) == len(text):
        return low_direct, [Span(s.start, s.end, s.label, low_direct[s.start : s.end]) for s in spans]
    out_chars: List[str] = []
    pos_map: List[int] = [0]
    for ch in text:
        lc = ch.lower()
        out_chars.append(lc)
        pos_map.append(pos_map[-1] + len(lc))
    low_text = "".join(out_chars)
    mapped: List[Span] = []
    n = len(text)
    for s in spans:
        ns = pos_map[max(0, min(s.start, n))]
        ne = pos_map[max(0, min(s.end, n))]
        mapped.append(Span(ns, ne, s.label, low_text[ns:ne]))
    return low_text, mapped


def _parse_spans_from_shaped(
    text: str,
    glyphs: Sequence[str],
    clusters: Sequence[int],
    rev_cmap: Dict[str, str],
    unicode_combining_marks: Optional[Set[str]] = None,
    suffix_to_label: Optional[Dict[str, str]] = None,
    badge_to_label: Optional[Dict[str, str]] = None,
    label_to_suffix: Optional[Dict[str, str]] = None,
) -> FontExtractionResult:
    if suffix_to_label is None or badge_to_label is None or label_to_suffix is None:
        _, suffix_to_label, badge_to_label, label_to_suffix = _ner_schema_from_model(load_model(DEFAULT_MODEL_PATH))
    comb_marks = unicode_combining_marks or set()
    n_g = len(glyphs)
    text_len = len(text)
    ner_spans: List[Span] = []
    orphan_ner = 0
    exact_v = 0
    realigned_v = 0
    unverified_v = 0

    i = 0
    while i < n_g:
        g = glyphs[i]
        ner_lbl: Optional[str] = None
        for suf, lbl in suffix_to_label.items():
            if g.endswith(suf):
                ner_lbl = lbl
                break
        if ner_lbl is None:
            i += 1
            continue

        j = i
        painted_chars: List[str] = []
        min_cl = clusters[i]
        saw_combining = False
        suf = label_to_suffix[ner_lbl]
        while j < n_g and (glyphs[j].endswith(suf) or glyphs[j] in comb_marks):
            cl = clusters[j]
            if cl < min_cl:
                min_cl = cl
            if glyphs[j] in comb_marks:
                saw_combining = True
            else:
                painted_chars.append(_decode_base_glyph(glyphs[j], rev_cmap))
            j += 1

        if j < n_g and badge_to_label.get(glyphs[j]) == ner_lbl:
            raw_end = clusters[j + 1] if (j + 1) < n_g else text_len
            if raw_end < min_cl:
                raw_end = text_len
            s, e, status = _align_span_offsets(
                text, min_cl, raw_end, "".join(painted_chars), saw_combining=saw_combining
            )
            if status == "exact":
                exact_v += 1
            elif status == "realigned":
                realigned_v += 1
            else:
                unverified_v += 1
            if e > s:
                ner_spans.append(Span(s, e, ner_lbl, text[s:e]))
            i = j + 1
        else:
            orphan_ner += 1
            i = j

    return FontExtractionResult(
        ner_spans=ner_spans,
        glyphs=list(glyphs),
        orphan_ner_glyphs=orphan_ner,
        exact_verified=exact_v,
        realigned_verified=realigned_v,
        unverified=unverified_v,
    )


def _load_uhb_font(font_path: Path) -> Tuple[uhb.Font, List[str], Dict[str, str], Set[str]]:
    uhb_font = uhb.Font(uhb.Face(font_path.read_bytes()))
    tt = TTFont(str(font_path))
    glyph_order = tt.getGlyphOrder()
    cmap = tt.getBestCmap() or {}
    rev_cmap: Dict[str, str] = {}
    unicode_combining_marks: Set[str] = set()
    for cp, gname in cmap.items():
        if gname not in rev_cmap:
            rev_cmap[gname] = chr(cp)
        if (0x0300 <= cp <= 0x036F) or unicodedata.category(chr(cp)) == "Mn":
            unicode_combining_marks.add(gname)
    tt.close()
    return uhb_font, glyph_order, rev_cmap, unicode_combining_marks


def extract_font_spans_uhb(
    font_path: Path | str,
    texts: Sequence[str],
    features: Optional[str] = None,
    suffix_to_label: Optional[Dict[str, str]] = None,
    badge_to_label: Optional[Dict[str, str]] = None,
    label_to_suffix: Optional[Dict[str, str]] = None,
) -> Tuple[List[FontExtractionResult], float]:
    fp = Path(font_path)
    uhb_font, glyph_order, rev_cmap, unicode_combining_marks = _load_uhb_font(fp)
    feat_dict = parse_features(features)

    results: List[FontExtractionResult] = []
    t0 = time.perf_counter()
    for text in texts:
        buf = uhb.Buffer()
        buf.cluster_level = uhb.BufferClusterLevel.CHARACTERS
        buf.add_str(text)
        buf.guess_segment_properties()
        if feat_dict is not None:
            uhb.shape(uhb_font, buf, feat_dict)
        else:
            uhb.shape(uhb_font, buf)
        infos = buf.glyph_infos
        glyphs = [glyph_order[info.codepoint] for info in infos]
        clusters = [info.cluster for info in infos]
        results.append(
            _parse_spans_from_shaped(
                text,
                glyphs,
                clusters,
                rev_cmap,
                unicode_combining_marks=unicode_combining_marks,
                suffix_to_label=suffix_to_label,
                badge_to_label=badge_to_label,
                label_to_suffix=label_to_suffix,
            )
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return results, (elapsed_ms / len(texts) if texts else 0.0)


def run_coretext_spot_parity(
    font_path: Path,
    samples: Sequence[Tuple[str, str, List[str]]],
    features: Optional[str] = None,
) -> Dict[str, Any]:
    if sys.platform != "darwin" or not shutil.which("hb-shape"):
        return {
            "n_samples": 0,
            "matches": 0,
            "parity_pct": None,
            "skipped": True,
            "coretext_ms_per_sent": 0.0,
            "mismatches": [],
        }
    if not samples:
        return {
            "n_samples": 0,
            "matches": 0,
            "parity_pct": 100.0,
            "skipped": False,
            "coretext_ms_per_sent": 0.0,
            "mismatches": [],
        }

    matches = 0
    mismatches: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for rec_id, text, ot_glyphs in samples:
        cmd = ["hb-shape", "--shapers=coretext", "--no-positions", "--no-clusters"]
        if features:
            cmd.append(f"--features={features}")
        cmd.extend([str(font_path), "--", text])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            mismatches.append({
                "id": rec_id,
                "text": text[:120],
                "error": proc.stderr.strip() or f"exit {proc.returncode}",
            })
            continue
        raw = proc.stdout.strip()
        if raw.startswith("[") and raw.endswith("]"):
            raw = raw[1:-1]
        ct_glyphs = [tok for tok in raw.split("|") if tok]
        if ct_glyphs == ot_glyphs:
            matches += 1
        elif len(mismatches) < 5:
            div_idx = 0
            while div_idx < min(len(ot_glyphs), len(ct_glyphs)) and ot_glyphs[div_idx] == ct_glyphs[div_idx]:
                div_idx += 1
            mismatches.append({
                "id": rec_id,
                "text": text[:120],
                "diverge_at": div_idx,
                "ot_slice": ot_glyphs[max(0, div_idx - 2) : div_idx + 6],
                "ct_slice": ct_glyphs[max(0, div_idx - 2) : div_idx + 6],
            })
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "n_samples": len(samples),
        "matches": matches,
        "parity_pct": round(100.0 * matches / len(samples), 2),
        "coretext_ms_per_sent": round(elapsed_ms / len(samples), 3),
        "mismatches": mismatches,
    }


def _prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
        "p": round(p, 4),
        "r": round(r, 4),
        "f1": round(f1, 4),
    }


def compute_strict_f1(
    ref_lists: Sequence[Sequence[Span]],
    pred_lists: Sequence[Sequence[Span]],
    eval_classes: Sequence[str],
) -> Dict[str, Any]:
    allowed = set(eval_classes)
    per_cls_tp: Counter[str] = Counter()
    per_cls_fp: Counter[str] = Counter()
    per_cls_fn: Counter[str] = Counter()

    for refs, preds in zip(ref_lists, pred_lists):
        ref_set = {s.key() for s in refs if s.label in allowed}
        pred_set = {s.key() for s in preds if s.label in allowed}
        for k in ref_set & pred_set:
            per_cls_tp[k[2]] += 1
        for k in pred_set - ref_set:
            per_cls_fp[k[2]] += 1
        for k in ref_set - pred_set:
            per_cls_fn[k[2]] += 1

    per_class = {cls: _prf(per_cls_tp[cls], per_cls_fp[cls], per_cls_fn[cls]) for cls in eval_classes}
    micro = _prf(
        sum(per_cls_tp[c] for c in eval_classes),
        sum(per_cls_fp[c] for c in eval_classes),
        sum(per_cls_fn[c] for c in eval_classes),
    )
    denom = len(eval_classes)
    macro_f1 = sum(per_class[c]["f1"] for c in eval_classes) / denom if denom else 0.0
    macro_p = sum(per_class[c]["p"] for c in eval_classes) / denom if denom else 0.0
    macro_r = sum(per_class[c]["r"] for c in eval_classes) / denom if denom else 0.0
    return {
        "micro": micro,
        "macro": {
            "p": round(macro_p, 4),
            "r": round(macro_r, 4),
            "f1": round(macro_f1, 4),
        },
        "per_class": per_class,
    }


def classify_xor_bucket(span_text: str, xor_filter: XorBloomierFilter) -> str:
    words = _ALPHA_WORD_RE.findall(span_text)
    if not words:
        return "strict_oov"
    hits = sum(1 for w in words if xor_filter.query(w) != 0)
    if hits == len(words):
        return "seen"
    if hits > 0:
        return "partial_oov"
    return "strict_oov"


def compute_xor_oov_f1(
    ref_lists: Sequence[Sequence[Span]],
    pred_lists: Sequence[Sequence[Span]],
    eval_classes: Sequence[str],
    xor_filter: XorBloomierFilter,
) -> Dict[str, Dict[str, Any]]:
    allowed = set(eval_classes)
    buckets = ("seen", "partial_oov", "strict_oov")
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()

    for refs, preds in zip(ref_lists, pred_lists):
        ref_map = {s.key(): s for s in refs if s.label in allowed}
        pred_map = {s.key(): s for s in preds if s.label in allowed}
        for k, sp in ref_map.items():
            b = classify_xor_bucket(sp.text, xor_filter)
            if k in pred_map:
                tp[b] += 1
            else:
                fn[b] += 1
        for k, sp in pred_map.items():
            if k not in ref_map:
                fp[classify_xor_bucket(sp.text, xor_filter)] += 1

    return {b: _prf(tp[b], fp[b], fn[b]) for b in buckets}


def _classify_casing(span_text: str) -> str:
    alpha = [c for c in span_text if c.isalpha()]
    if not alpha:
        return "other"
    if all(c.isupper() for c in alpha):
        return "ALLCAPS"
    if all(c.islower() for c in alpha):
        return "lowercase"
    words = [w for w in re.split(r"\s+", span_text.strip()) if any(c.isalpha() for c in w)]
    if words and all(w[0].isupper() for w in words):
        return "TitleCase"
    return "Mixed"


def _is_bos(text: str, start: int) -> bool:
    if start <= 0:
        return True
    prefix = text[:start].rstrip()
    if not prefix:
        return True
    while prefix and prefix[-1] in "\"'([{":
        prefix = prefix[:-1].rstrip()
        if not prefix:
            return True
    return prefix[-1] in ".!?"


def _classify_boundary_diff(g: Span, p: Span, text: str) -> str:
    g_strip = g.text.strip(PUNCT_STRIP_CHARS).rstrip("'s").rstrip("'S").strip()
    p_strip = p.text.strip(PUNCT_STRIP_CHARS).rstrip("'s").rstrip("'S").strip()
    if g_strip and g_strip == p_strip:
        return "punctuation"

    if p.end == g.end:
        if p.start < g.start:
            extra_lead = text[p.start : g.start].strip().lower()
            if extra_lead in LEADING_TITLES_ARTICLES or all(
                w in LEADING_TITLES_ARTICLES for w in extra_lead.split()
            ):
                return "leading_the_title"
        elif g.start < p.start:
            missing_lead = text[g.start : p.start].strip().lower()
            if missing_lead in LEADING_TITLES_ARTICLES or all(
                w in LEADING_TITLES_ARTICLES for w in missing_lead.split()
            ):
                return "leading_the_title"

    if p.start <= g.start and p.end >= g.end:
        return "over_merge"
    if g.start <= p.start and g.end >= p.end:
        return "under_merge"
    return "shifted_other"


def _span_iou(a: Span, b: Span) -> float:
    inter = min(a.end, b.end) - max(a.start, b.start)
    if inter <= 0:
        return 0.0
    union = max(a.end, b.end) - min(a.start, b.start)
    return inter / union if union > 0 else 0.0


def compute_error_attribution(
    texts: Sequence[str],
    ref_lists: Sequence[Sequence[Span]],
    pred_lists: Sequence[Sequence[Span]],
    eval_classes: Sequence[str],
    xor_filter: Optional[XorBloomierFilter] = None,
    all_classes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    allowed = set(eval_classes)
    cm_classes = tuple(all_classes) if all_classes is not None else tuple(eval_classes)
    exact_matches = 0
    boundary_only: Counter[str] = Counter()
    type_confusion_total = 0
    confusion_matrix: Dict[str, Dict[str, int]] = {
        r: {c: 0 for c in cm_classes} for r in cm_classes
    }
    boundary_plus_type = 0
    pure_fn_total = 0
    pure_fn_by_xor: Counter[str] = Counter()
    pure_fn_by_case: Counter[str] = Counter()
    pure_fp_total = 0
    pure_fp_by_pos: Counter[str] = Counter()

    for text, refs, preds in zip(texts, ref_lists, pred_lists):
        ref_by_key: Dict[Tuple[int, int, str], Span] = {}
        for s in refs:
            if s.label in allowed:
                ref_by_key.setdefault(s.key(), s)
        pred_by_key: Dict[Tuple[int, int, str], Span] = {}
        for s in preds:
            if s.label in allowed:
                pred_by_key.setdefault(s.key(), s)

        matched_keys = set(ref_by_key) & set(pred_by_key)
        exact_matches += len(matched_keys)
        un_ref = [ref_by_key[k] for k in sorted(set(ref_by_key) - matched_keys)]
        un_pred = [pred_by_key[k] for k in sorted(set(pred_by_key) - matched_keys)]

        candidates: List[Tuple[float, int, int]] = []
        for ri, r in enumerate(un_ref):
            for pi, p in enumerate(un_pred):
                iou = _span_iou(r, p)
                if iou > 0.0:
                    candidates.append((iou, ri, pi))
        candidates.sort(key=lambda x: (-x[0], x[1], x[2]))

        used_r: Set[int] = set()
        used_p: Set[int] = set()
        for _, ri, pi in candidates:
            if ri in used_r or pi in used_p:
                continue
            used_r.add(ri)
            used_p.add(pi)
            r = un_ref[ri]
            p = un_pred[pi]
            if r.label == p.label:
                boundary_only[_classify_boundary_diff(r, p, text)] += 1
            elif r.start == p.start and r.end == p.end:
                type_confusion_total += 1
                if r.label in confusion_matrix and p.label in confusion_matrix[r.label]:
                    confusion_matrix[r.label][p.label] += 1
            else:
                boundary_plus_type += 1

        for ri, r in enumerate(un_ref):
            if ri in used_r:
                continue
            pure_fn_total += 1
            pure_fn_by_case[_classify_casing(r.text)] += 1
            if xor_filter is not None:
                pure_fn_by_xor[classify_xor_bucket(r.text, xor_filter)] += 1

        for pi, p in enumerate(un_pred):
            if pi in used_p:
                continue
            pure_fp_total += 1
            pure_fp_by_pos["BOS" if _is_bos(text, p.start) else "Mid-Sentence"] += 1

    boundary_total = sum(boundary_only.values())
    return {
        "exact_matches": exact_matches,
        "buckets": {
            "1_boundary_only": {
                "total": boundary_total,
                "over_merge": boundary_only["over_merge"],
                "under_merge": boundary_only["under_merge"],
                "leading_the_title": boundary_only["leading_the_title"],
                "punctuation": boundary_only["punctuation"],
                "shifted_other": boundary_only["shifted_other"],
            },
            "2_type_confusion": {
                "total": type_confusion_total,
                "confusion_matrix": confusion_matrix,
            },
            "3_boundary_plus_type": {
                "total": boundary_plus_type,
            },
            "4_pure_fn_missed": {
                "total": pure_fn_total,
                "by_xor": dict(sorted(pure_fn_by_xor.items())),
                "by_casing": dict(sorted(pure_fn_by_case.items())),
            },
            "5_pure_fp_hallucinated": {
                "total": pure_fp_total,
                "by_position": dict(sorted(pure_fp_by_pos.items())),
            },
        },
        "total_gold_errors": (
            boundary_total + type_confusion_total + boundary_plus_type + pure_fn_total
        ),
        "total_pred_errors": (
            boundary_total + type_confusion_total + boundary_plus_type + pure_fp_total
        ),
    }


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _parse_span_list(raw_spans: Any) -> List[Span]:
    out: List[Span] = []
    if not raw_spans:
        return out
    for s in raw_spans:
        if isinstance(s, dict):
            out.append(Span(int(s["start"]), int(s["end"]), str(s["label"]).upper(), str(s.get("text", ""))))
    return out


def cross_class_nms_spans(spans: Sequence[Span]) -> List[Span]:
    ordered = sorted(spans, key=lambda s: (-(s.end - s.start), s.start, s.label))
    kept: List[Span] = []
    for sp in ordered:
        if any(not (sp.end <= k.start or sp.start >= k.end) for k in kept):
            continue
        kept.append(sp)
    kept.sort(key=lambda s: (s.start, s.end, s.label))
    return kept


def load_teacher_cache(
    path: Path,
    apply_nms: bool = False,
) -> Tuple[Dict[str, List[Span]], Dict[str, List[Span]]]:
    by_id: Dict[str, List[Span]] = {}
    by_sha: Dict[str, List[Span]] = {}

    if path.is_dir():
        eval_files = sorted(path.glob("teacher_eval_*.jsonl"))
        target_files = eval_files if eval_files else sorted(path.glob("teacher_*.jsonl"))
    elif path.suffix == ".jsonl":
        target_files = [path]
    else:
        raise ValueError(f"Teacher cache must be a directory or .jsonl file: {path}")

    for jp in target_files:
        for row in _load_jsonl(jp):
            spans = _parse_span_list(row["spans"])
            if apply_nms:
                spans = cross_class_nms_spans(spans)
            rid = row.get("id")
            sha = row.get("sha256")
            if rid:
                by_id[str(rid)] = spans
            if sha:
                by_sha[str(sha)] = spans
    return by_id, by_sha


def collect_font_metrics(
    font_path: Path,
    badge_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    ttf_bytes = os.path.getsize(font_path)
    woff2_path = font_path.with_suffix(".woff2")
    woff2_bytes = os.path.getsize(woff2_path) if woff2_path.exists() else None
    tt = TTFont(str(font_path))
    glyph_order = tt.getGlyphOrder()
    glyph_set = set(glyph_order)
    n_glyphs = len(glyph_order)
    n_lookups = 0
    n_ext_subtables = 0
    if "GSUB" in tt:
        gsub = tt["GSUB"].table
        if gsub.LookupList:
            n_lookups = len(gsub.LookupList.Lookup)
            for lk in gsub.LookupList.Lookup:
                if lk.LookupType == 7:
                    n_ext_subtables += len(lk.SubTable)
    expected_badges = list(badge_names) if badge_names is not None else []
    badges_present = {name: (name in glyph_set) for name in expected_badges}
    tt.close()
    return {
        "font_path": str(font_path),
        "ttf_bytes": ttf_bytes,
        "ttf_mb": round(ttf_bytes / (1024 * 1024), 3),
        "woff2_bytes": woff2_bytes,
        "woff2_mb": round(woff2_bytes / (1024 * 1024), 3) if woff2_bytes is not None else None,
        "glyph_count": n_glyphs,
        "gsub_lookups": n_lookups,
        "extension_subst_subtables": n_ext_subtables,
        "badges_present": badges_present,
    }


def _print_f1_table(split_name: str, res: Dict[str, Any]) -> None:
    print(f"\n  [{split_name}] Strict Exact-Span F1 (classes={res['eval_classes']})")
    hdr = f"    {'Comparison':26s} {'Micro P':>8s} {'Micro R':>8s} {'Micro F1':>9s} {'Macro F1':>9s}"
    print(hdr)
    print("    " + "-" * (len(hdr) - 4))
    if res.get("teacher_vs_gold"):
        tg = res["teacher_vs_gold"]
        print(
            f"    {'Teacher -> Gold':26s} {tg['micro']['p']:8.4f} {tg['micro']['r']:8.4f} "
            f"{tg['micro']['f1']:9.4f} {tg['macro']['f1']:9.4f}"
        )
    fg = res["font_vs_gold"]
    print(
        f"    {'Font -> Gold':26s} {fg['micro']['p']:8.4f} {fg['micro']['r']:8.4f} "
        f"{fg['micro']['f1']:9.4f} {fg['macro']['f1']:9.4f}"
    )
    if res.get("pct_teacher_gold_f1_retained") is not None:
        print(f"    {'  % Teacher F1 Retained':26s} {'':8s} {'':8s} {res['pct_teacher_gold_f1_retained']:8.2f}%")
    if res.get("font_vs_teacher"):
        ft = res["font_vs_teacher"]
        print(
            f"    {'Font -> Teacher (Agree)':26s} {ft['micro']['p']:8.4f} {ft['micro']['r']:8.4f} "
            f"{ft['micro']['f1']:9.4f} {ft['macro']['f1']:9.4f}"
        )
    print("    Per-class (Font -> Gold):")
    for cls, m in fg["per_class"].items():
        print(
            f"      {cls:4s}: P={m['p']:.4f}  R={m['r']:.4f}  F1={m['f1']:.4f}  "
            f"(TP={m['tp']}, FP={m['fp']}, FN={m['fn']}, sup={m['support']})"
        )


def _print_xor_table(split_name: str, xor_res: Dict[str, Dict[str, Any]]) -> None:
    print(f"  [{split_name}] Seen-in-XOR vs Partial-OOV vs Strict-OOV (Font -> Gold)")
    for b in ("seen", "partial_oov", "strict_oov"):
        m = xor_res[b]
        print(
            f"      {b:12s}: P={m['p']:.4f}  R={m['r']:.4f}  F1={m['f1']:.4f}  "
            f"(TP={m['tp']}, FP={m['fp']}, FN={m['fn']}, sup={m['support']})"
        )


def _print_error_table(
    split_name: str,
    label: str,
    err: Dict[str, Any],
    all_classes: Optional[Sequence[str]] = None,
) -> None:
    b = err["buckets"]
    b1 = b["1_boundary_only"]
    b2 = b["2_type_confusion"]
    b3 = b["3_boundary_plus_type"]
    b4 = b["4_pure_fn_missed"]
    b5 = b["5_pure_fp_hallucinated"]
    print(f"  [{split_name}] 5-Bucket Error Attribution ({label}) [exact_TP={err['exact_matches']}]")
    print(
        f"      (1) Boundary-Only      : {b1['total']:5d}  "
        f"(over={b1['over_merge']}, under={b1['under_merge']}, "
        f"lead={b1['leading_the_title']}, punct={b1['punctuation']}, shift={b1['shifted_other']})"
    )
    print(f"      (2) Type-Confusion     : {b2['total']:5d}")
    print(f"      (3) Boundary+Type      : {b3['total']:5d}")
    print(
        f"      (4) Pure FN (Missed)   : {b4['total']:5d}  "
        f"case={b4['by_casing']}" + (f" xor={b4['by_xor']}" if b4["by_xor"] else "")
    )
    print(f"      (5) Pure FP (Halluc.)  : {b5['total']:5d}  pos={b5['by_position']}")
    if b2["total"] > 0:
        cm = b2["confusion_matrix"]
        cm_classes = tuple(all_classes) if all_classes is not None else tuple(cm.keys())
        print("      Type-Confusion Matrix (row=Ref, col=Pred):")
        print("               " + " ".join(f"{c:>6s}" for c in cm_classes))
        for r in cm_classes:
            print(f"        {r:6s} " + " ".join(f"{cm[r][c]:6d}" for c in cm_classes))


def _eval_prose_neg(
    font_path: Path,
    neg_rows: Sequence[Dict[str, Any]],
    *,
    features: Optional[str],
    all_classes: Sequence[str],
    suffix_to_label: Dict[str, str],
    badge_to_label: Dict[str, str],
    label_to_suffix: Dict[str, str],
    lowercase: bool = False,
) -> Tuple[Dict[str, Any], int, float]:
    neg_only = [r for r in neg_rows if r.get("is_negative", len(r.get("gold_spans", [])) == 0)]
    showcase_rows = [r for r in neg_rows if r.get("source") == "showcase_ner"]
    neg_texts = [r["text"].lower() if lowercase else r["text"] for r in neg_only]
    neg_exts, neg_ms = extract_font_spans_uhb(
        font_path,
        neg_texts,
        features=features,
        suffix_to_label=suffix_to_label,
        badge_to_label=badge_to_label,
        label_to_suffix=label_to_suffix,
    )
    ot_texts = len(neg_only)
    ot_ms_sum = neg_ms * len(neg_only)

    sents_with_fp = 0
    total_fps = 0
    trap_sents = 0
    trap_with_fp = 0
    trap_fps = 0
    news_sents = 0
    news_with_fp = 0
    news_fps = 0
    sample_fps: List[Dict[str, Any]] = []
    for r, txt, ex in zip(neg_only, neg_texts, neg_exts):
        n_fp = len(ex.ner_spans)
        total_fps += n_fp
        if n_fp > 0:
            sents_with_fp += 1
            if len(sample_fps) < 8:
                sample_fps.append({
                    "id": r["id"],
                    "source": r["source"],
                    "text": txt,
                    "fps": [(s.text, s.label) for s in ex.ner_spans],
                })
        if r["source"] == "prose_neg_trap":
            trap_sents += 1
            trap_fps += n_fp
            if n_fp > 0:
                trap_with_fp += 1
        else:
            news_sents += 1
            news_fps += n_fp
            if n_fp > 0:
                news_with_fp += 1

    showcase_f1 = None
    if showcase_rows:
        if lowercase:
            sc_texts = []
            sc_golds = []
            for r in showcase_rows:
                lt, ls = _lowercase_with_offsets(r["text"], _parse_span_list(r["gold_spans"]))
                sc_texts.append(lt)
                sc_golds.append(ls)
        else:
            sc_texts = [r["text"] for r in showcase_rows]
            sc_golds = [_parse_span_list(r["gold_spans"]) for r in showcase_rows]
        sc_exts, _ = extract_font_spans_uhb(
            font_path,
            sc_texts,
            features=features,
            suffix_to_label=suffix_to_label,
            badge_to_label=badge_to_label,
            label_to_suffix=label_to_suffix,
        )
        showcase_f1 = compute_strict_f1(
            sc_golds,
            [ex.ner_spans for ex in sc_exts],
            all_classes,
        )["micro"]

    summary = {
        "total_negative_sents": len(neg_only),
        "sents_with_fp": sents_with_fp,
        "sent_fp_rate_pct": round(100.0 * sents_with_fp / len(neg_only), 2) if neg_only else 0.0,
        "total_ner_fps": total_fps,
        "fps_per_100_sents": round(100.0 * total_fps / len(neg_only), 2) if neg_only else 0.0,
        "prose_neg_traps": {
            "n": trap_sents,
            "sents_with_fp": trap_with_fp,
            "fp_rate_pct": round(100.0 * trap_with_fp / trap_sents, 2) if trap_sents else 0.0,
            "total_fps": trap_fps,
        },
        "news_entity_free": {
            "n": news_sents,
            "sents_with_fp": news_with_fp,
            "fp_rate_pct": round(100.0 * news_with_fp / news_sents, 2) if news_sents else 0.0,
            "total_fps": news_fps,
        },
        "showcase_micro": showcase_f1,
        "sample_fps": sample_fps,
    }
    return summary, ot_texts, ot_ms_sum


def evaluate_font(
    font_path: Path,
    bench_dir: Path = DEFAULT_BENCH_DIR,
    splits: Sequence[str] = ("conll", "fewnerd", "wikineural", "wnut17"),
    model_path: Optional[Path] = DEFAULT_MODEL_PATH,
    teacher_cache_path: Optional[Path] = None,
    features: Optional[str] = None,
    coretext_samples: int = 100,
    out_json: Optional[Path] = None,
    teacher_nms: bool = False,
    eval_lowercase: bool = False,
) -> Dict[str, Any]:
    resolved_model_path = model_path if model_path is not None else DEFAULT_MODEL_PATH
    model_data = load_model(resolved_model_path)
    xor_filter: Optional[XorBloomierFilter] = None
    xf_dict = model_data.get("unigram_xor")
    if xf_dict is not None:
        xor_filter = XorBloomierFilter.from_dict(xf_dict)
    all_classes, suffix_to_label, badge_to_label, label_to_suffix = _ner_schema_from_model(model_data)

    teacher_by_id: Dict[str, List[Span]] = {}
    teacher_by_sha: Dict[str, List[Span]] = {}
    has_teacher = False
    if teacher_cache_path is None and any(bench_dir.glob("teacher_eval_*.jsonl")):
        teacher_cache_path = bench_dir
    if teacher_cache_path and teacher_cache_path.exists():
        teacher_by_id, teacher_by_sha = load_teacher_cache(teacher_cache_path, apply_nms=teacher_nms)
        has_teacher = True

    font_metrics = collect_font_metrics(font_path, badge_names=list(badge_to_label.keys()))
    split_results: Dict[str, Any] = {}
    parity_pool: List[Tuple[str, str, List[str]]] = []
    all_ot_texts = 0
    all_ot_ms = 0.0
    total_exact_v = 0
    total_realigned_v = 0
    total_unverified_v = 0
    total_orphan_ner = 0

    print(f"Compiled-Font Evaluation: {font_path.name} (features={features or 'default/calt'})")
    if xor_filter is not None:
        print(f"Loaded XOR filter from {model_path} (payload_bits={xor_filter.payload_bits})")
    if has_teacher:
        print(f"Loaded teacher cache from {teacher_cache_path} ({len(teacher_by_id)} id keys)")

    for sp in splits:
        jsonl_path = bench_dir / f"eval_{sp}.jsonl"
        if not jsonl_path.exists():
            print(f"WARNING: Missing split file {jsonl_path}, skipping.")
            continue
        rows = _load_jsonl(jsonl_path)
        texts = [r["text"] for r in rows]
        gold_lists = [_parse_span_list(r["gold_spans"]) for r in rows]
        eval_classes = rows[0]["eval_classes"] if rows else list(all_classes[:3])

        extractions, ot_ms_per_sent = extract_font_spans_uhb(
            font_path,
            texts,
            features=features,
            suffix_to_label=suffix_to_label,
            badge_to_label=badge_to_label,
            label_to_suffix=label_to_suffix,
        )
        all_ot_texts += len(texts)
        all_ot_ms += ot_ms_per_sent * len(texts)

        pred_lists = [ex.ner_spans for ex in extractions]
        total_exact_v += sum(ex.exact_verified for ex in extractions)
        total_realigned_v += sum(ex.realigned_verified for ex in extractions)
        total_unverified_v += sum(ex.unverified for ex in extractions)
        total_orphan_ner += sum(ex.orphan_ner_glyphs for ex in extractions)

        per_split_quota = max(1, coretext_samples // max(1, len(splits)))
        step = max(1, len(rows) // per_split_quota)
        picked = 0
        for idx in range(0, len(rows), step):
            if picked >= per_split_quota:
                break
            parity_pool.append((rows[idx]["id"], texts[idx], extractions[idx].glyphs))
            picked += 1

        font_vs_gold = compute_strict_f1(gold_lists, pred_lists, eval_classes)
        err_vs_gold = compute_error_attribution(
            texts, gold_lists, pred_lists, eval_classes, xor_filter=xor_filter, all_classes=all_classes
        )
        xor_vs_gold = (
            compute_xor_oov_f1(gold_lists, pred_lists, eval_classes, xor_filter)
            if xor_filter is not None
            else None
        )

        teacher_vs_gold = None
        font_vs_teacher = None
        err_vs_teacher = None
        pct_retained = None
        if has_teacher:
            t_lists: List[List[Span]] = []
            matched_t = 0
            for r in rows:
                if r["id"] in teacher_by_id:
                    t_lists.append(teacher_by_id[r["id"]])
                    matched_t += 1
                elif r["sha256"] in teacher_by_sha:
                    t_lists.append(teacher_by_sha[r["sha256"]])
                    matched_t += 1
                else:
                    t_lists.append([])
            if matched_t == len(rows):
                teacher_vs_gold = compute_strict_f1(gold_lists, t_lists, eval_classes)
                font_vs_teacher = compute_strict_f1(t_lists, pred_lists, eval_classes)
                err_vs_teacher = compute_error_attribution(
                    texts, t_lists, pred_lists, eval_classes, xor_filter=xor_filter, all_classes=all_classes
                )
                tg_f1 = teacher_vs_gold["micro"]["f1"]
                if tg_f1 > 0:
                    pct_retained = round(100.0 * font_vs_gold["micro"]["f1"] / tg_f1, 2)

        sp_res: Dict[str, Any] = {
            "n_rows": len(rows),
            "eval_classes": eval_classes,
            "ot_ms_per_sent": round(ot_ms_per_sent, 4),
            "font_vs_gold": font_vs_gold,
            "teacher_vs_gold": teacher_vs_gold,
            "font_vs_teacher": font_vs_teacher,
            "pct_teacher_gold_f1_retained": pct_retained,
            "xor_oov_vs_gold": xor_vs_gold,
            "error_attribution_vs_gold": err_vs_gold,
            "error_attribution_vs_teacher": err_vs_teacher,
        }
        split_results[sp] = sp_res

        _print_f1_table(sp, sp_res)
        if xor_vs_gold is not None:
            _print_xor_table(sp, xor_vs_gold)
        _print_error_table(sp, "vs Gold", err_vs_gold, all_classes=all_classes)
        if err_vs_teacher is not None:
            _print_error_table(sp, "vs Teacher", err_vs_teacher, all_classes=all_classes)

        if eval_lowercase:
            low_texts: List[str] = []
            low_golds: List[List[Span]] = []
            for r, g_list in zip(rows, gold_lists):
                lt, lg = _lowercase_with_offsets(r["text"], g_list)
                low_texts.append(lt)
                low_golds.append(lg)
            low_exts, low_ms = extract_font_spans_uhb(
                font_path,
                low_texts,
                features=features,
                suffix_to_label=suffix_to_label,
                badge_to_label=badge_to_label,
                label_to_suffix=label_to_suffix,
            )
            all_ot_texts += len(low_texts)
            all_ot_ms += low_ms * len(low_texts)
            low_preds = [ex.ner_spans for ex in low_exts]
            low_f1 = compute_strict_f1(low_golds, low_preds, eval_classes)
            low_err = compute_error_attribution(
                low_texts, low_golds, low_preds, eval_classes, xor_filter=xor_filter, all_classes=all_classes
            )
            low_xor = (
                compute_xor_oov_f1(low_golds, low_preds, eval_classes, xor_filter)
                if xor_filter is not None
                else None
            )
            low_name = f"{sp}_lower"
            low_res: Dict[str, Any] = {
                "n_rows": len(rows),
                "eval_classes": eval_classes,
                "ot_ms_per_sent": round(low_ms, 4),
                "font_vs_gold": low_f1,
                "teacher_vs_gold": None,
                "font_vs_teacher": None,
                "pct_teacher_gold_f1_retained": None,
                "xor_oov_vs_gold": low_xor,
                "error_attribution_vs_gold": low_err,
                "error_attribution_vs_teacher": None,
            }
            split_results[low_name] = low_res
            _print_f1_table(low_name, low_res)
            if low_xor is not None:
                _print_xor_table(low_name, low_xor)
            _print_error_table(low_name, "vs Gold", low_err, all_classes=all_classes)

    prose_neg_path = bench_dir / "eval_prose_neg.jsonl"
    prose_neg_summary: Dict[str, Any] = {}
    prose_neg_lower_summary: Dict[str, Any] = {}
    if prose_neg_path.exists():
        neg_rows = _load_jsonl(prose_neg_path)
        prose_neg_summary, n_ot, ms_ot = _eval_prose_neg(
            font_path,
            neg_rows,
            features=features,
            all_classes=all_classes,
            suffix_to_label=suffix_to_label,
            badge_to_label=badge_to_label,
            label_to_suffix=label_to_suffix,
            lowercase=False,
        )
        all_ot_texts += n_ot
        all_ot_ms += ms_ot
        if eval_lowercase:
            prose_neg_lower_summary, n_otl, ms_otl = _eval_prose_neg(
                font_path,
                neg_rows,
                features=features,
                all_classes=all_classes,
                suffix_to_label=suffix_to_label,
                badge_to_label=badge_to_label,
                label_to_suffix=label_to_suffix,
                lowercase=True,
            )
            all_ot_texts += n_otl
            all_ot_ms += ms_otl

    parity_pool = parity_pool[:coretext_samples]
    ct_parity = run_coretext_spot_parity(font_path, parity_pool, features=features)

    avg_ot_ms = (all_ot_ms / all_ot_texts) if all_ot_texts else 0.0
    total_spans_v = total_exact_v + total_realigned_v + total_unverified_v
    systems_summary = {
        **font_metrics,
        "features": features or "default(calt)",
        "ot_ms_per_sent": round(avg_ot_ms, 4),
        "coretext_ms_per_sent_cli": ct_parity["coretext_ms_per_sent"],
        "coretext_parity_pct": ct_parity["parity_pct"],
        "coretext_matches": ct_parity["matches"],
        "coretext_samples": ct_parity["n_samples"],
        "coretext_mismatches": ct_parity["mismatches"],
        "span_verification": {
            "exact": total_exact_v,
            "realigned": total_realigned_v,
            "unverified": total_unverified_v,
            "verified_pct": round(
                100.0 * (total_exact_v + total_realigned_v) / total_spans_v, 2
            ) if total_spans_v else 100.0,
            "orphan_ner_glyph_runs": total_orphan_ner,
        },
        "prose_negative_traps": prose_neg_summary,
    }
    if eval_lowercase and prose_neg_lower_summary:
        systems_summary["prose_neg_lower"] = prose_neg_lower_summary

    print("\nSystems & Latency Summary:")
    print(f"  TTF size                 : {systems_summary['ttf_mb']:.3f} MB ({systems_summary['ttf_bytes']:,} bytes)")
    if systems_summary["woff2_bytes"] is not None:
        print(f"  WOFF2 size               : {systems_summary['woff2_mb']:.3f} MB ({systems_summary['woff2_bytes']:,} bytes)")
    print(f"  Glyph count              : {systems_summary['glyph_count']:,}")
    print(f"  GSUB lookups             : {systems_summary['gsub_lookups']:,}  (ExtensionSubst subtables: {systems_summary['extension_subst_subtables']:,})")
    print(f"  ot speed (uharfbuzz)     : {systems_summary['ot_ms_per_sent']:.3f} ms/sent ({1000.0/max(systems_summary['ot_ms_per_sent'], 1e-6):.0f} sents/sec)")
    if systems_summary["coretext_parity_pct"] is None:
        print("  coretext (hb-shape CLI)  : skipped (requires macOS + hb-shape)")
        print("  ot == coretext parity    : skipped")
    else:
        print(f"  coretext (hb-shape CLI)  : {systems_summary['coretext_ms_per_sent_cli']:.3f} ms/sent")
        print(f"  ot == coretext parity    : {systems_summary['coretext_parity_pct']:.2f}% ({systems_summary['coretext_matches']}/{systems_summary['coretext_samples']})")
    sv = systems_summary["span_verification"]
    print(f"  Span offset verification : {sv['verified_pct']:.2f}% (exact={sv['exact']}, realigned={sv['realigned']}, unverified={sv['unverified']}, orphan_ner={sv['orphan_ner_glyph_runs']})")
    if prose_neg_summary:
        print(
            f"  Prose neg-trap FP rate   : {prose_neg_summary['sent_fp_rate_pct']:.2f}% sents "
            f"({prose_neg_summary['sents_with_fp']}/{prose_neg_summary['total_negative_sents']}, "
            f"{prose_neg_summary['total_ner_fps']} FPs)"
        )
        print(
            f"    - Negative prose traps : {prose_neg_summary['prose_neg_traps']['fp_rate_pct']:.2f}% "
            f"({prose_neg_summary['prose_neg_traps']['sents_with_fp']}/{prose_neg_summary['prose_neg_traps']['n']})"
        )
        print(
            f"    - Entity-free news     : {prose_neg_summary['news_entity_free']['fp_rate_pct']:.2f}% "
            f"({prose_neg_summary['news_entity_free']['sents_with_fp']}/{prose_neg_summary['news_entity_free']['n']})"
        )
        if prose_neg_summary["showcase_micro"]:
            sm = prose_neg_summary["showcase_micro"]
            print(f"    - Showcase probes      : P={sm['p']:.4f} R={sm['r']:.4f} F1={sm['f1']:.4f}")
    if eval_lowercase and prose_neg_lower_summary:
        print(
            f"  Prose neg-lower FP rate  : {prose_neg_lower_summary['sent_fp_rate_pct']:.2f}% sents "
            f"({prose_neg_lower_summary['sents_with_fp']}/{prose_neg_lower_summary['total_negative_sents']}, "
            f"{prose_neg_lower_summary['total_ner_fps']} FPs)"
        )
        print(
            f"    - Neg traps (lower)    : {prose_neg_lower_summary['prose_neg_traps']['fp_rate_pct']:.2f}% "
            f"({prose_neg_lower_summary['prose_neg_traps']['sents_with_fp']}/{prose_neg_lower_summary['prose_neg_traps']['n']})"
        )
        print(
            f"    - Entity-free (lower)  : {prose_neg_lower_summary['news_entity_free']['fp_rate_pct']:.2f}% "
            f"({prose_neg_lower_summary['news_entity_free']['sents_with_fp']}/{prose_neg_lower_summary['news_entity_free']['n']})"
        )
        if prose_neg_lower_summary["showcase_micro"]:
            sml = prose_neg_lower_summary["showcase_micro"]
            print(f"    - Showcase (lower)     : P={sml['p']:.4f} R={sml['r']:.4f} F1={sml['f1']:.4f}")
    if ct_parity["mismatches"]:
        print("  Sample CoreText mismatches:")
        for mm in ct_parity["mismatches"][:3]:
            print(f"    - {mm}")

    report = {"systems": systems_summary, "splits": split_results}
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nWrote evaluation report to {out_json}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate compiled GlimpseSans NER font.")
    parser.add_argument("--font", type=Path, default=DEFAULT_FONT_PATH)
    parser.add_argument("--bench-dir", type=Path, default=DEFAULT_BENCH_DIR)
    parser.add_argument("--splits", type=str, default="conll,fewnerd,wikineural,wnut17")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--teacher-cache", type=Path, default=None)
    parser.add_argument("--features", type=str, default=None)
    parser.add_argument("--coretext-samples", type=int, default=100)
    parser.add_argument("--teacher-nms", action="store_true")
    parser.add_argument("--eval-lowercase", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    split_list = [s.strip() for s in args.splits.split(",") if s.strip()]
    evaluate_font(
        font_path=args.font,
        bench_dir=args.bench_dir,
        splits=split_list,
        model_path=args.model,
        teacher_cache_path=args.teacher_cache,
        features=args.features,
        coretext_samples=args.coretext_samples,
        out_json=args.out_json,
        teacher_nms=args.teacher_nms,
        eval_lowercase=args.eval_lowercase,
    )


if __name__ == "__main__":
    main()
