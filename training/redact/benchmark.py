from __future__ import annotations

import argparse
import gzip
import json
import os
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

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from glimpsesans.spec import load_model, visual_spec_from_model
from training.redact.distill import predict_texts
from training.redact.prepare_datasets import load_redact_negative_traps

DEFAULT_FONT_PATH = REPO_ROOT / "dist" / "GlimpseSansRedact.ttf"
DEFAULT_BENCH_DIR = REPO_ROOT / "training" / "data" / "redact"
DEFAULT_MODEL_PATH = REPO_ROOT / "model" / "redact_model.json.gz"

PARITY_FEATURE_SETS: Tuple[Tuple[str, Optional[str]], ...] = (
    ("default", None),
    ("+RDCT", "+RDCT"),
    ("+RDCT,+NBDG", "+RDCT,+NBDG"),
    ("+HREC", "+HREC"),
    ("+NPII", "+NPII"),
)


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
    spans: List[Span]
    glyphs: List[str]
    orphan_runs: int
    leaked_gdef_class3: int
    exact_verified: int
    realigned_verified: int
    unverified: int


def _open_text_read(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with _open_text_read(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _parse_span_list(raw_spans: Any) -> List[Span]:
    out: List[Span] = []
    if not raw_spans:
        return out
    for sp in raw_spans:
        if isinstance(sp, dict):
            out.append(Span(int(sp["start"]), int(sp["end"]), str(sp["label"]).upper(), str(sp.get("text", ""))))
    return out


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
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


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


def _schema_from_model(
    model_data: Dict[str, Any],
) -> Tuple[Tuple[str, ...], Dict[str, str], Dict[str, str], Dict[str, str]]:
    vspec = visual_spec_from_model(model_data)
    classes = tuple(b.label for b in vspec.badges)
    suf_to_lbl = {f".{f.key}": b.label for f, b in zip(vspec.families, vspec.badges)}
    badge_to_lbl = {b.glyph_name: b.label for b in vspec.badges}
    lbl_to_suf = {b.label: f".{f.key}" for f, b in zip(vspec.families, vspec.badges)}
    return classes, suf_to_lbl, badge_to_lbl, lbl_to_suf


def _load_font_resources(
    font_path: Path,
) -> Tuple[uhb.Font, List[str], Dict[str, str], Set[str], Set[str]]:
    uhb_font = uhb.Font(uhb.Face(font_path.read_bytes()))
    tt = TTFont(str(font_path))
    glyph_order = tt.getGlyphOrder()
    cmap = tt.getBestCmap() or {}
    rev_cmap: Dict[str, str] = {}
    comb_marks: Set[str] = set()
    for cp, gname in cmap.items():
        if gname not in rev_cmap:
            rev_cmap[gname] = chr(cp)
        if (0x0300 <= cp <= 0x036F) or unicodedata.category(chr(cp)) == "Mn":
            comb_marks.add(gname)
    gdef_class3: Set[str] = set()
    if "GDEF" in tt and getattr(tt["GDEF"].table, "GlyphClassDef", None) is not None:
        class_defs = tt["GDEF"].table.GlyphClassDef.classDefs or {}
        gdef_class3 = {gn for gn, cls_val in class_defs.items() if cls_val == 3}
    tt.close()
    return uhb_font, glyph_order, rev_cmap, comb_marks, gdef_class3


def _parse_spans_from_shaped(
    text: str,
    glyphs: Sequence[str],
    clusters: Sequence[int],
    rev_cmap: Dict[str, str],
    comb_marks: Set[str],
    gdef_class3: Set[str],
    suffix_to_label: Dict[str, str],
    badge_to_label: Dict[str, str],
    label_to_suffix: Dict[str, str],
) -> FontExtractionResult:
    n_g = len(glyphs)
    text_len = len(text)
    spans: List[Span] = []
    orphan_runs = 0
    leaked_c3 = sum(1 for g in glyphs if g in gdef_class3)
    exact_v = 0
    realigned_v = 0
    unverified_v = 0

    i = 0
    while i < n_g:
        g = glyphs[i]
        lbl: Optional[str] = None
        for suf, cand_lbl in suffix_to_label.items():
            if g.endswith(suf):
                lbl = cand_lbl
                break
        if lbl is None:
            i += 1
            continue

        j = i
        painted_chars: List[str] = []
        min_cl = clusters[i]
        saw_combining = False
        suf = label_to_suffix[lbl]
        while j < n_g and (glyphs[j].endswith(suf) or glyphs[j] in comb_marks):
            cl = clusters[j]
            if cl < min_cl:
                min_cl = cl
            if glyphs[j] in comb_marks:
                saw_combining = True
            else:
                painted_chars.append(_decode_base_glyph(glyphs[j], rev_cmap))
            j += 1

        if j < n_g and badge_to_label.get(glyphs[j]) == lbl:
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
                spans.append(Span(s, e, lbl, text[s:e]))
            i = j + 1
        else:
            orphan_runs += 1
            i = j

    return FontExtractionResult(
        spans=spans,
        glyphs=list(glyphs),
        orphan_runs=orphan_runs,
        leaked_gdef_class3=leaked_c3,
        exact_verified=exact_v,
        realigned_verified=realigned_v,
        unverified=unverified_v,
    )


def shape_and_extract(
    uhb_font: uhb.Font,
    glyph_order: Sequence[str],
    rev_cmap: Dict[str, str],
    comb_marks: Set[str],
    gdef_class3: Set[str],
    texts: Sequence[str],
    suffix_to_label: Dict[str, str],
    badge_to_label: Dict[str, str],
    label_to_suffix: Dict[str, str],
    features: Optional[str] = None,
) -> Tuple[List[FontExtractionResult], float]:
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
                text, glyphs, clusters, rev_cmap, comb_marks, gdef_class3,
                suffix_to_label, badge_to_label, label_to_suffix,
            )
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return results, (elapsed_ms / len(texts) if texts else 0.0)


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
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    for refs, preds in zip(ref_lists, pred_lists):
        ref_set = {s.key() for s in refs if s.label in allowed}
        pred_set = {s.key() for s in preds if s.label in allowed}
        for k in ref_set & pred_set:
            tp[k[2]] += 1
        for k in pred_set - ref_set:
            fp[k[2]] += 1
        for k in ref_set - pred_set:
            fn[k[2]] += 1

    per_class = {c: _prf(tp[c], fp[c], fn[c]) for c in eval_classes}
    micro = _prf(
        sum(tp[c] for c in eval_classes),
        sum(fp[c] for c in eval_classes),
        sum(fn[c] for c in eval_classes),
    )
    denom = len(eval_classes)
    return {
        "micro": micro,
        "macro": {
            "p": round(sum(per_class[c]["p"] for c in eval_classes) / denom, 4) if denom else 0.0,
            "r": round(sum(per_class[c]["r"] for c in eval_classes) / denom, 4) if denom else 0.0,
            "f1": round(sum(per_class[c]["f1"] for c in eval_classes) / denom, 4) if denom else 0.0,
        },
        "per_class": per_class,
    }


def _span_overlap_ratio(a: Span, b: Span) -> float:
    inter = min(a.end, b.end) - max(a.start, b.start)
    if inter <= 0:
        return 0.0
    denom = max(a.end - a.start, b.end - b.start)
    return inter / denom if denom > 0 else 0.0


def compute_relaxed_overlap_f1(
    ref_lists: Sequence[Sequence[Span]],
    pred_lists: Sequence[Sequence[Span]],
    eval_classes: Sequence[str],
    min_overlap: float = 0.50,
) -> Dict[str, Any]:
    allowed = set(eval_classes)
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()

    for refs, preds in zip(ref_lists, pred_lists):
        r_list = [s for s in refs if s.label in allowed]
        p_list = [s for s in preds if s.label in allowed]
        cands: List[Tuple[float, int, int]] = []
        for ri, r in enumerate(r_list):
            for pi, p in enumerate(p_list):
                if r.label != p.label:
                    continue
                ov = _span_overlap_ratio(r, p)
                if ov >= min_overlap:
                    cands.append((ov, ri, pi))
        cands.sort(key=lambda x: (-x[0], x[1], x[2]))
        used_r: Set[int] = set()
        used_p: Set[int] = set()
        for _, ri, pi in cands:
            if ri in used_r or pi in used_p:
                continue
            used_r.add(ri)
            used_p.add(pi)
            tp[r_list[ri].label] += 1
        for ri, r in enumerate(r_list):
            if ri not in used_r:
                fn[r.label] += 1
        for pi, p in enumerate(p_list):
            if pi not in used_p:
                fp[p.label] += 1

    per_class = {c: _prf(tp[c], fp[c], fn[c]) for c in eval_classes}
    micro = _prf(
        sum(tp[c] for c in eval_classes),
        sum(fp[c] for c in eval_classes),
        sum(fn[c] for c in eval_classes),
    )
    denom = len(eval_classes)
    return {
        "min_overlap": min_overlap,
        "micro": micro,
        "macro": {
            "p": round(sum(per_class[c]["p"] for c in eval_classes) / denom, 4) if denom else 0.0,
            "r": round(sum(per_class[c]["r"] for c in eval_classes) / denom, 4) if denom else 0.0,
            "f1": round(sum(per_class[c]["f1"] for c in eval_classes) / denom, 4) if denom else 0.0,
        },
        "per_class": per_class,
    }


def load_teacher_lookup(path: Path) -> Tuple[Dict[str, List[Span]], Dict[str, List[Span]]]:
    by_id: Dict[str, List[Span]] = {}
    by_sha: Dict[str, List[Span]] = {}
    if not path.exists():
        return by_id, by_sha
    for row in _load_jsonl(path):
        spans = _parse_span_list(row.get("spans", []))
        rid = row.get("id")
        sha = row.get("sha256")
        if rid is not None:
            by_id[str(rid)] = spans
        if sha is not None:
            by_sha[str(sha)] = spans
    return by_id, by_sha


def _hb_shape_glyphs(font_path: Path, text: str, shaper: str, features: Optional[str]) -> List[str]:
    cmd = ["hb-shape", f"--shapers={shaper}", "--no-positions", "--no-clusters"]
    if features:
        cmd.append(f"--features={features}")
    cmd.extend([str(font_path), "--", text])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"hb-shape failed ({shaper}, {features}): {proc.stderr.strip()}")
    raw = proc.stdout.strip()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    return [tok for tok in raw.split("|") if tok]


def check_ot_coretext_parity(
    font_path: Path,
    texts: Sequence[str],
    features: Optional[str],
) -> Dict[str, Any]:
    if sys.platform != "darwin" or not shutil.which("hb-shape"):
        return {
            "features": features or "default",
            "n_samples": 0,
            "matches": 0,
            "parity_pct": None,
            "skipped": True,
            "mismatches": [],
        }
    matches = 0
    mismatches: List[Dict[str, Any]] = []
    for idx, text in enumerate(texts):
        ot_g = _hb_shape_glyphs(font_path, text, "ot", features)
        ct_g = _hb_shape_glyphs(font_path, text, "coretext", features)
        if ot_g == ct_g:
            matches += 1
        elif len(mismatches) < 5:
            div = 0
            while div < min(len(ot_g), len(ct_g)) and ot_g[div] == ct_g[div]:
                div += 1
            mismatches.append({
                "index": idx,
                "text": text[:120],
                "diverge_at": div,
                "ot_slice": ot_g[max(0, div - 2) : div + 6],
                "ct_slice": ct_g[max(0, div - 2) : div + 6],
            })
    return {
        "features": features or "default",
        "n_samples": len(texts),
        "matches": matches,
        "parity_pct": round(100.0 * matches / len(texts), 2) if texts else 100.0,
        "skipped": False,
        "mismatches": mismatches,
    }


def check_advance_width_delta(
    uhb_font: uhb.Font,
    texts: Sequence[str],
    feats_a: str = "+kern,+RDCT,+NBDG",
    feats_b: str = "+kern,+NPII",
) -> Dict[str, Any]:
    fa = parse_features(feats_a)
    fb = parse_features(feats_b)
    max_delta = 0
    zero_delta_count = 0
    mismatches: List[Dict[str, Any]] = []
    for idx, text in enumerate(texts):
        ba = uhb.Buffer()
        ba.add_str(text)
        ba.guess_segment_properties()
        uhb.shape(uhb_font, ba, fa)
        wa = sum(pos.x_advance for pos in ba.glyph_positions)

        bb = uhb.Buffer()
        bb.add_str(text)
        bb.guess_segment_properties()
        uhb.shape(uhb_font, bb, fb)
        wb = sum(pos.x_advance for pos in bb.glyph_positions)

        delta = abs(wa - wb)
        if delta > max_delta:
            max_delta = delta
        if delta == 0:
            zero_delta_count += 1
        elif len(mismatches) < 5:
            mismatches.append({"index": idx, "text": text[:120], "width_a": wa, "width_b": wb, "delta": wa - wb})
    return {
        "features_a": feats_a,
        "features_b": feats_b,
        "n_samples": len(texts),
        "max_abs_delta": max_delta,
        "zero_delta_count": zero_delta_count,
        "passed": max_delta == 0,
        "mismatches": mismatches,
    }


def check_python_font_parity(
    model_data: Dict[str, Any],
    texts: Sequence[str],
    font_extractions: Sequence[FontExtractionResult],
) -> Dict[str, Any]:
    py_preds = predict_texts(model_data, texts)
    matches = 0
    mismatches: List[Dict[str, Any]] = []
    for idx, (text, py_sp, fx) in enumerate(zip(texts, py_preds, font_extractions)):
        py_set = {(s, e, lbl) for s, e, lbl, _ in py_sp}
        ft_set = {sp.key() for sp in fx.spans}
        if py_set == ft_set:
            matches += 1
        elif len(mismatches) < 8:
            mismatches.append({
                "index": idx,
                "text": text[:120],
                "python_only": sorted(py_set - ft_set),
                "font_only": sorted(ft_set - py_set),
            })
    return {
        "n_samples": len(texts),
        "matches": matches,
        "parity_pct": round(100.0 * matches / len(texts), 2) if texts else 100.0,
        "mismatches": mismatches,
    }


def collect_font_metrics(font_path: Path, badge_names: Sequence[str]) -> Dict[str, Any]:
    ttf_bytes = os.path.getsize(font_path)
    woff2_path = font_path.with_suffix(".woff2")
    woff2_bytes = os.path.getsize(woff2_path) if woff2_path.exists() else None
    tt = TTFont(str(font_path))
    glyph_order = tt.getGlyphOrder()
    glyph_set = set(glyph_order)
    n_lookups = 0
    n_ext = 0
    if "GSUB" in tt and tt["GSUB"].table.LookupList:
        n_lookups = len(tt["GSUB"].table.LookupList.Lookup)
        for lk in tt["GSUB"].table.LookupList.Lookup:
            if lk.LookupType == 7:
                n_ext += len(lk.SubTable)
    gdef_c3_count = 0
    if "GDEF" in tt and getattr(tt["GDEF"].table, "GlyphClassDef", None) is not None:
        gdef_c3_count = sum(1 for v in (tt["GDEF"].table.GlyphClassDef.classDefs or {}).values() if v == 3)
    tt.close()
    return {
        "font_path": str(font_path),
        "ttf_bytes": ttf_bytes,
        "ttf_mb": round(ttf_bytes / (1024 * 1024), 3),
        "woff2_bytes": woff2_bytes,
        "woff2_mb": round(woff2_bytes / (1024 * 1024), 3) if woff2_bytes is not None else None,
        "glyph_count": len(glyph_order),
        "gsub_lookups": n_lookups,
        "extension_subst_subtables": n_ext,
        "gdef_class3_defined": gdef_c3_count,
        "badges_present": {name: (name in glyph_set) for name in badge_names},
    }


def _print_split_report(name: str, res: Dict[str, Any]) -> None:
    print(f"\n[{name}] n={res['n_rows']} ot_ms/sent={res['ot_ms_per_sent']:.3f}")
    fg = res["font_vs_gold"]
    print(
        f"  Font -> Gold (strict)   : P={fg['micro']['p']:.4f} R={fg['micro']['r']:.4f} "
        f"MicroF1={fg['micro']['f1']:.4f} MacroF1={fg['macro']['f1']:.4f}"
    )
    rl = res["font_vs_gold_relaxed_50"]
    print(
        f"  Font -> Gold (ov>=0.50) : P={rl['micro']['p']:.4f} R={rl['micro']['r']:.4f} "
        f"MicroF1={rl['micro']['f1']:.4f} MacroF1={rl['macro']['f1']:.4f}"
    )
    if res.get("teacher_vs_gold"):
        n_m = res["teacher_matched_rows"]
        tg = res["teacher_vs_gold"]
        tg_rl = res["teacher_vs_gold_ov50"]
        fm = res["font_vs_gold_matched"]
        fm_rl = res["font_vs_gold_matched_ov50"]
        ft = res["font_vs_teacher"]
        print(
            f"  Teacher -> Gold (n={n_m:4d}): strict MicroF1={tg['micro']['f1']:.4f} MacroF1={tg['macro']['f1']:.4f} "
            f"| ov50 MicroF1={tg_rl['micro']['f1']:.4f} MacroF1={tg_rl['macro']['f1']:.4f}"
        )
        print(
            f"  Font -> Gold    (n={n_m:4d}): strict MicroF1={fm['micro']['f1']:.4f} MacroF1={fm['macro']['f1']:.4f} "
            f"| ov50 MicroF1={fm_rl['micro']['f1']:.4f} MacroF1={fm_rl['macro']['f1']:.4f}"
        )
        print(
            f"  Font -> Teacher (n={n_m:4d}): strict MicroF1={ft['micro']['f1']:.4f} MacroF1={ft['macro']['f1']:.4f}"
        )
    for cls, m in fg["per_class"].items():
        rm = rl["per_class"][cls]
        print(
            f"    {cls:8s}: strict F1={m['f1']:.4f} (P={m['p']:.4f} R={m['r']:.4f} sup={m['support']}) "
            f"| ov50 F1={rm['f1']:.4f}"
        )


def evaluate_redact_font(
    font_path: Path,
    bench_dir: Path = DEFAULT_BENCH_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    py_parity_samples: int = 200,
    coretext_samples: int = 100,
    width_samples: int = 50,
    out_json: Optional[Path] = None,
) -> Dict[str, Any]:
    model_data = load_model(model_path)
    all_classes, suf_to_lbl, badge_to_lbl, lbl_to_suf = _schema_from_model(model_data)
    uhb_font, glyph_order, rev_cmap, comb_marks, gdef_class3 = _load_font_resources(font_path)
    font_metrics = collect_font_metrics(font_path, list(badge_to_lbl.keys()))

    split_specs = (
        ("nemotron", bench_dir / "eval_nemotron.jsonl.gz", bench_dir / "teacher_eval_nemotron.jsonl.gz"),
        ("gretel", bench_dir / "eval_gretel.jsonl.gz", bench_dir / "teacher_eval_gretel.jsonl.gz"),
    )

    split_results: Dict[str, Any] = {}
    parity_pool_texts: List[str] = []
    parity_pool_exts: List[FontExtractionResult] = []
    total_ot_sents = 0
    total_ot_ms = 0.0
    total_leaked_c3 = 0
    total_orphans = 0
    total_exact_v = 0
    total_realigned_v = 0
    total_unverified_v = 0

    for split_name, eval_path, teacher_path in split_specs:
        if not eval_path.exists():
            print(f"MISSING split: {eval_path}")
            continue
        rows = _load_jsonl(eval_path)
        texts = [r["text"] for r in rows]
        gold_lists = [_parse_span_list(r["spans"]) for r in rows]
        eval_classes = list(all_classes)

        exts, ot_ms = shape_and_extract(
            uhb_font, glyph_order, rev_cmap, comb_marks, gdef_class3, texts,
            suf_to_lbl, badge_to_lbl, lbl_to_suf, features=None,
        )
        total_ot_sents += len(texts)
        total_ot_ms += ot_ms * len(texts)
        total_leaked_c3 += sum(ex.leaked_gdef_class3 for ex in exts)
        total_orphans += sum(ex.orphan_runs for ex in exts)
        total_exact_v += sum(ex.exact_verified for ex in exts)
        total_realigned_v += sum(ex.realigned_verified for ex in exts)
        total_unverified_v += sum(ex.unverified for ex in exts)

        step = max(1, len(rows) // max(1, py_parity_samples // 2))
        for idx in range(0, len(rows), step):
            if len(parity_pool_texts) >= py_parity_samples:
                break
            parity_pool_texts.append(texts[idx])
            parity_pool_exts.append(exts[idx])

        pred_lists = [ex.spans for ex in exts]
        font_vs_gold = compute_strict_f1(gold_lists, pred_lists, eval_classes)
        font_vs_gold_rl = compute_relaxed_overlap_f1(gold_lists, pred_lists, eval_classes, min_overlap=0.50)

        teacher_matched_rows = 0
        teacher_vs_gold = None
        teacher_vs_gold_ov50 = None
        font_vs_gold_matched = None
        font_vs_gold_matched_ov50 = None
        font_vs_teacher = None
        if teacher_path.exists():
            t_by_id, t_by_sha = load_teacher_lookup(teacher_path)
            matched_idx: List[int] = []
            t_lists: List[List[Span]] = []
            for idx, r in enumerate(rows):
                rid = str(r.get("id", ""))
                sha = str(r.get("sha256", ""))
                if rid in t_by_id:
                    matched_idx.append(idx)
                    t_lists.append(t_by_id[rid])
                elif sha in t_by_sha:
                    matched_idx.append(idx)
                    t_lists.append(t_by_sha[sha])
            if matched_idx:
                teacher_matched_rows = len(matched_idx)
                m_gold = [gold_lists[idx] for idx in matched_idx]
                m_pred = [pred_lists[idx] for idx in matched_idx]
                teacher_vs_gold = compute_strict_f1(m_gold, t_lists, eval_classes)
                teacher_vs_gold_ov50 = compute_relaxed_overlap_f1(m_gold, t_lists, eval_classes, min_overlap=0.50)
                font_vs_gold_matched = compute_strict_f1(m_gold, m_pred, eval_classes)
                font_vs_gold_matched_ov50 = compute_relaxed_overlap_f1(m_gold, m_pred, eval_classes, min_overlap=0.50)
                font_vs_teacher = compute_strict_f1(t_lists, m_pred, eval_classes)

        sp_res = {
            "n_rows": len(rows),
            "eval_classes": eval_classes,
            "ot_ms_per_sent": round(ot_ms, 4),
            "font_vs_gold": font_vs_gold,
            "font_vs_gold_relaxed_50": font_vs_gold_rl,
            "teacher_matched_rows": teacher_matched_rows,
            "teacher_vs_gold": teacher_vs_gold,
            "teacher_vs_gold_ov50": teacher_vs_gold_ov50,
            "font_vs_gold_matched": font_vs_gold_matched,
            "font_vs_gold_matched_ov50": font_vs_gold_matched_ov50,
            "font_vs_teacher": font_vs_teacher,
        }
        split_results[split_name] = sp_res
        _print_split_report(split_name, sp_res)

    traps = list(load_redact_negative_traps())
    trap_exts, trap_ms = shape_and_extract(
        uhb_font, glyph_order, rev_cmap, comb_marks, gdef_class3, traps,
        suf_to_lbl, badge_to_lbl, lbl_to_suf, features=None,
    )
    total_ot_sents += len(traps)
    total_ot_ms += trap_ms * len(traps)
    total_leaked_c3 += sum(ex.leaked_gdef_class3 for ex in trap_exts)
    trap_fp_rows = [
        {"index": i, "text": txt, "fps": [(sp.text, sp.label) for sp in ex.spans]}
        for i, (txt, ex) in enumerate(zip(traps, trap_exts))
        if ex.spans
    ]
    trap_summary = {
        "n_traps": len(traps),
        "sents_with_fp": len(trap_fp_rows),
        "total_fps": sum(len(ex.spans) for ex in trap_exts),
        "sample_fps": trap_fp_rows[:10],
    }

    py_parity = check_python_font_parity(
        model_data, parity_pool_texts[:py_parity_samples], parity_pool_exts[:py_parity_samples]
    )

    ct_pool = parity_pool_texts[:coretext_samples]
    coretext_results: List[Dict[str, Any]] = []
    for feat_label, feat_str in PARITY_FEATURE_SETS:
        res_ct = check_ot_coretext_parity(font_path, ct_pool, feat_str)
        res_ct["label"] = feat_label
        coretext_results.append(res_ct)
        if feat_str is not None:
            fx_list, _ = shape_and_extract(
                uhb_font, glyph_order, rev_cmap, comb_marks, gdef_class3, ct_pool,
                suf_to_lbl, badge_to_lbl, lbl_to_suf, features=feat_str,
            )
            total_leaked_c3 += sum(ex.leaked_gdef_class3 for ex in fx_list)

    width_pool = parity_pool_texts[:width_samples]
    width_check = check_advance_width_delta(uhb_font, width_pool, "+kern,+RDCT,+NBDG", "+kern,+NPII")

    avg_ot_ms = (total_ot_ms / total_ot_sents) if total_ot_sents else 0.0
    total_sp = total_exact_v + total_realigned_v + total_unverified_v
    systems = {
        **font_metrics,
        "ot_ms_per_sent": round(avg_ot_ms, 4),
        "leaked_gdef_class3_total": total_leaked_c3,
        "orphan_redact_runs": total_orphans,
        "span_verification": {
            "exact": total_exact_v,
            "realigned": total_realigned_v,
            "unverified": total_unverified_v,
            "verified_pct": round(100.0 * (total_exact_v + total_realigned_v) / total_sp, 2) if total_sp else 100.0,
        },
        "python_font_parity": py_parity,
        "coretext_parity": coretext_results,
        "advance_width_delta": width_check,
        "negative_traps": trap_summary,
    }

    print("\nSystems & Parity Summary:")
    print(f"  TTF size                 : {systems['ttf_mb']:.3f} MB ({systems['ttf_bytes']:,} bytes)")
    print(f"  Glyph count              : {systems['glyph_count']:,} | GSUB lookups={systems['gsub_lookups']:,} | Ext={systems['extension_subst_subtables']:,}")
    print(f"  Latency (uharfbuzz)      : {systems['ot_ms_per_sent']:.3f} ms/sent")
    print(f"  Negative traps           : {trap_summary['sents_with_fp']}/{trap_summary['n_traps']} FP sentences ({trap_summary['total_fps']} FPs)")
    print(f"  Python <-> Font parity   : {py_parity['parity_pct']:.2f}% ({py_parity['matches']}/{py_parity['n_samples']})")
    print(f"  Advance-width delta      : max={width_check['max_abs_delta']} passed={width_check['passed']} (n={width_check['n_samples']})")
    print(f"  Leaked GDEF Class 3      : {total_leaked_c3}")
    for ct in coretext_results:
        if ct["skipped"]:
            print(f"  OT == CoreText [{ct['label']:11s}]: skipped")
        else:
            print(f"  OT == CoreText [{ct['label']:11s}]: {ct['parity_pct']:.2f}% ({ct['matches']}/{ct['n_samples']})")

    report = {"systems": systems, "splits": split_results}
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--font", type=Path, default=DEFAULT_FONT_PATH)
    parser.add_argument("--bench-dir", type=Path, default=DEFAULT_BENCH_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--py-parity-samples", type=int, default=200)
    parser.add_argument("--coretext-samples", type=int, default=100)
    parser.add_argument("--width-samples", type=int, default=50)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    evaluate_redact_font(
        font_path=args.font,
        bench_dir=args.bench_dir,
        model_path=args.model,
        py_parity_samples=args.py_parity_samples,
        coretext_samples=args.coretext_samples,
        width_samples=args.width_samples,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
