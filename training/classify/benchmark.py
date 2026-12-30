from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from glimpsesans.spec import load_model, visual_spec_from_model
from glimpsesans.tasks.classify import collect_mark_glyph_names
from glimpsesans.xor_filter import XorBloomierFilter
from training.classify.distill import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MODEL_OUT,
    GO_EMOTIONS_TO_LABEL,
    NEUTRAL_PROSE_PROBES,
    compute_multiclass_metrics,
    ensure_terminal_punctuation,
    load_go_emotions,
    predict_sentence_python,
)
from training.prepare_datasets import norm_sha256

DEFAULT_FONT_PATH = REPO_ROOT / "dist" / "GlimpseSansEmotions.ttf"
DEFAULT_WOFF2_PATH = REPO_ROOT / "dist" / "GlimpseSansEmotions.woff2"
DEFAULT_TEACHER_TEST_CACHE = DEFAULT_CACHE_DIR / "teacher_goemotions_test.jsonl"


def build_badge_glyph_map(model: Mapping[str, Any]) -> Dict[str, str]:
    vspec = visual_spec_from_model(model)
    return {badge.glyph_name: badge.label for badge in vspec.badges}


def extract_label_from_glyphs(
    glyph_names: Sequence[str],
    badge_map: Dict[str, str],
) -> Optional[str]:
    for name in reversed(glyph_names):
        hit = badge_map.get(name)
        if hit is not None:
            return hit
    return None


def shape_text_uhb(font: Any, glyph_order: Sequence[str], text: str) -> List[str]:
    import uharfbuzz as uhb

    buf = uhb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    uhb.shape(font, buf, {"calt": True})
    return [glyph_order[info.codepoint] for info in buf.glyph_infos]


def run_hb_shape_cli(font_path: Path, text: str, shaper: str) -> List[str]:
    proc = subprocess.run(
        ["hb-shape", f"--shapers={shaper}", "--no-positions", "--no-clusters", str(font_path), text],
        check=True,
        capture_output=True,
        text=True,
    )
    out = proc.stdout.strip()
    if out.startswith("[") and out.endswith("]"):
        out = out[1:-1]
    if not out:
        return []
    return [part.strip() for part in out.split("|") if part.strip()]


def load_teacher_cache_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    by_sha: Dict[str, Dict[str, Any]] = {}
    if not path.is_file():
        return by_sha
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            key = str(obj.get("sha256", obj.get("idx", "")))
            by_sha[key] = obj
    return by_sha


def load_custom_eval_jsonl(
    path: Path,
    text_field: str,
    label_field: str,
    classes: Sequence[str],
    neutral_label: str,
) -> List[Dict[str, Any]]:
    valid = {c.lower(): c for c in classes}
    valid[neutral_label.lower()] = neutral_label
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = str(obj.get(text_field, obj.get("sentence", "")))
            raw_lbl = str(obj[label_field]).strip().lower()
            if raw_lbl not in valid:
                continue
            rows.append({
                "idx": int(obj.get("idx", idx)),
                "text": text,
                "label": valid[raw_lbl],
                "sha256": str(obj.get("sha256") or norm_sha256(text)),
            })
    return rows


def _to_class_ids(preds: Sequence[Optional[str]], name_to_id: Dict[str, int], neutral_id: int) -> List[int]:
    return [neutral_id if p is None else name_to_id.get(p, neutral_id) for p in preds]


def benchmark_classify(
    font_path: Path = DEFAULT_FONT_PATH,
    woff2_path: Optional[Path] = DEFAULT_WOFF2_PATH,
    model_path: Path = DEFAULT_MODEL_OUT,
    eval_jsonl: Optional[Path] = None,
    teacher_cache: Optional[Path] = DEFAULT_TEACHER_TEST_CACHE,
    text_field: str = "text",
    label_field: str = "label",
    neutral_label: str = "NEUTRAL",
    python_only: bool = False,
) -> Dict[str, Any]:
    model = load_model(model_path)
    classes = [str(c) for c in model["classes"]]
    neutral_name = neutral_label.upper() if neutral_label and neutral_label.strip() else "ABSTAIN"
    label_names = classes + [neutral_name]
    name_to_id = {n: i for i, n in enumerate(label_names)}
    neutral_id = len(classes)
    xor_filter = XorBloomierFilter.from_dict(model["unigram_xor"])
    badge_map = build_badge_glyph_map(model)

    if eval_jsonl is not None:
        eval_rows = load_custom_eval_jsonl(eval_jsonl, text_field, label_field, classes, neutral_name)
        teacher_map = {c.lower(): c for c in classes}
        teacher_map[neutral_name.lower()] = neutral_name
    else:
        _tr, _va, eval_rows, _stats, _c, _tl, _tmap, _n = load_go_emotions()
        teacher_map = dict(GO_EMOTIONS_TO_LABEL)

    teacher_by_sha = load_teacher_cache_jsonl(teacher_cache) if teacher_cache is not None else {}
    gold_ids = [name_to_id[str(r["label"])] for r in eval_rows]
    shaped_texts = [ensure_terminal_punctuation(str(r["text"])) for r in eval_rows]

    py_preds = [predict_sentence_python(t, model, xor_filter=xor_filter) for t in shaped_texts]
    py_ids = _to_class_ids(py_preds, name_to_id, neutral_id)
    py_metrics = compute_multiclass_metrics(gold_ids, py_ids, label_names)

    teacher_metrics: Optional[Dict[str, Any]] = None
    teacher_ids: Optional[List[int]] = None
    if teacher_by_sha and all(str(r.get("sha256", "")) in teacher_by_sha for r in eval_rows):
        t_labels = [
            teacher_map.get(str(teacher_by_sha[str(r["sha256"])]["teacher_label"]).lower(), neutral_name)
            for r in eval_rows
        ]
        teacher_ids = [name_to_id[lbl] for lbl in t_labels]
        teacher_metrics = compute_multiclass_metrics(gold_ids, teacher_ids, label_names)

    py_probe_fp = sum(
        1 for s in NEUTRAL_PROSE_PROBES
        if predict_sentence_python(ensure_terminal_punctuation(s), model, xor_filter=xor_filter) is not None
    )

    result: Dict[str, Any] = {
        "model_path": str(model_path),
        "classes": classes,
        "neutral_label": neutral_name,
        "eval_count": len(eval_rows),
        "class_thresholds": [int(x) for x in model["class_thresholds"]],
        "teacher_vs_gold": teacher_metrics,
        "python_sim_vs_gold": py_metrics,
        "python_neutral_probe_fp": py_probe_fp,
        "neutral_probe_total": len(NEUTRAL_PROSE_PROBES),
    }

    if python_only or not font_path.is_file():
        result["font_evaluated"] = False
        result["font_path"] = str(font_path)
        return result

    import uharfbuzz as uhb
    from fontTools.ttLib import TTFont

    tt = TTFont(str(font_path))
    glyph_order = tt.getGlyphOrder()
    num_glyphs = len(glyph_order)
    num_lookups = len(tt["GSUB"].table.LookupList.Lookup) if "GSUB" in tt else 0
    tt.close()

    blob = uhb.Blob.from_file_path(str(font_path))
    face = uhb.Face(blob)
    uhb_font = uhb.Font(face)

    font_glyphs: List[List[str]] = []
    font_preds: List[Optional[str]] = []
    t0 = time.perf_counter()
    for text in shaped_texts:
        gnames = shape_text_uhb(uhb_font, glyph_order, text)
        font_glyphs.append(gnames)
        font_preds.append(extract_label_from_glyphs(gnames, badge_map))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_sent = elapsed_ms / max(len(shaped_texts), 1)

    font_ids = _to_class_ids(font_preds, name_to_id, neutral_id)
    font_metrics = compute_multiclass_metrics(gold_ids, font_ids, label_names)
    py_parity = sum(1 for a, b in zip(font_ids, py_ids) if a == b) / max(len(eval_rows), 1)

    internal_marks = set(collect_mark_glyph_names(model))
    ot_leaked_marks = sum(1 for gnames in font_glyphs if any(g in internal_marks for g in gnames))

    font_probe_fp = sum(
        1 for s in NEUTRAL_PROSE_PROBES
        if extract_label_from_glyphs(
            shape_text_uhb(uhb_font, glyph_order, ensure_terminal_punctuation(s)),
            badge_map,
        ) is not None
    )

    resolved_woff2 = woff2_path if woff2_path is not None else font_path.with_suffix(".woff2")
    coretext_label_parity: Optional[float] = None
    coretext_glyph_parity: Optional[float] = None
    coretext_leaked_marks: Optional[int] = None
    if sys.platform == "darwin" and shutil.which("hb-shape") is not None:
        sample_n = min(100, len(shaped_texts))
        label_matches = 0
        glyph_matches = 0
        ct_leaks = 0
        for text, ot_g in zip(shaped_texts[:sample_n], font_glyphs[:sample_n]):
            ct_g = run_hb_shape_cli(font_path, text, "coretext")
            if extract_label_from_glyphs(ot_g, badge_map) == extract_label_from_glyphs(ct_g, badge_map):
                label_matches += 1
            if ot_g == ct_g:
                glyph_matches += 1
            if any(g in internal_marks for g in ct_g):
                ct_leaks += 1
        denom = max(sample_n, 1)
        coretext_label_parity = label_matches / denom
        coretext_glyph_parity = glyph_matches / denom
        coretext_leaked_marks = ct_leaks

    teacher_agree = None
    if teacher_ids is not None:
        teacher_agree = round(sum(1 for a, b in zip(font_ids, teacher_ids) if a == b) / max(len(eval_rows), 1), 5)

    result.update({
        "font_evaluated": True,
        "font_path": str(font_path),
        "ttf_bytes": font_path.stat().st_size,
        "woff2_bytes": resolved_woff2.stat().st_size if resolved_woff2.is_file() else None,
        "glyph_count": num_glyphs,
        "gsub_lookup_count": num_lookups,
        "ms_per_sentence_uhb": round(ms_per_sent, 4),
        "font_vs_gold": font_metrics,
        "python_vs_font_parity": round(py_parity, 5),
        "font_vs_teacher_agreement": teacher_agree,
        "font_neutral_probe_fp": font_probe_fp,
        "ot_leaked_marks": ot_leaked_marks,
        "coretext_vs_ot_label_parity_sample100": (
            round(coretext_label_parity, 5) if coretext_label_parity is not None else None
        ),
        "coretext_vs_ot_glyph_parity_sample100": (
            round(coretext_glyph_parity, 5) if coretext_glyph_parity is not None else None
        ),
        "coretext_leaked_marks_sample100": coretext_leaked_marks,
    })
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark a compiled GlimpseSans classify font vs teacher.")
    parser.add_argument("--font", "--font-path", dest="font_path", type=Path, default=DEFAULT_FONT_PATH)
    parser.add_argument("--woff2", "--woff2-path", dest="woff2_path", type=Path, default=DEFAULT_WOFF2_PATH)
    parser.add_argument("--model", "--model-path", dest="model_path", type=Path, default=DEFAULT_MODEL_OUT)
    parser.add_argument("--eval-jsonl", type=Path, default=None)
    parser.add_argument("--teacher-cache", type=Path, default=DEFAULT_TEACHER_TEST_CACHE)
    parser.add_argument("--text-field", type=str, default="text")
    parser.add_argument("--label-field", type=str, default="label")
    parser.add_argument("--neutral-label", type=str, default="NEUTRAL")
    parser.add_argument("--python-only", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    report = benchmark_classify(
        font_path=args.font_path,
        woff2_path=args.woff2_path,
        model_path=args.model_path,
        eval_jsonl=args.eval_jsonl,
        teacher_cache=args.teacher_cache,
        text_field=args.text_field,
        label_field=args.label_field,
        neutral_label=args.neutral_label,
        python_only=args.python_only,
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
