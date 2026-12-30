from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from glimpsesans.xor_filter import (
    LATIN_ALL_FOLD_MAP,
    XorBloomierFilter,
    fold_latin_alpha,
    select_xor_primes,
)
from training.prepare_datasets import norm_sha256

MODEL_FORMAT = "glimpsesans-classify-1"
MODEL_TASK = "classify"

DEFAULT_NEGATORS: Tuple[str, ...] = (
    "not",
    "never",
    "no",
    "neither",
    "nor",
    "hardly",
    "barely",
    "without",
)
DEFAULT_NEG_SUFFIX_NT = True
DEFAULT_NEG_WINDOW = 2
DEFAULT_CLAMP_MAX = 8
DEFAULT_POOL_PASSES = 6
MAX_HASH_PASSES = 15
MAX_WORD_LEN = 1 + MAX_HASH_PASSES
MAX_CLASSES = 8

CLASSIFY_HI_BITS = 6
CLASSIFY_LO_BITS = 5
CLASSIFY_NUM_CODES = 16
DEFAULT_MAX_LEXICON = 7500

DEFAULT_TEACHER_CHECKPOINT = "fastino/gliner2.5-base-v1"
DEFAULT_CACHE_DIR = REPO_ROOT / "training" / "data" / "emotions"
DEFAULT_MODEL_OUT = REPO_ROOT / "model" / "emotions_model.json.gz"
DEFAULT_MAX_TRAIN_TEACHER = 8000
DEFAULT_SEED = 20261229

EKMAN_GROUPS: Dict[str, Tuple[str, ...]] = {
    "joy": (
        "admiration",
        "amusement",
        "approval",
        "caring",
        "desire",
        "excitement",
        "gratitude",
        "joy",
        "love",
        "optimism",
        "pride",
        "relief",
    ),
    "anger": ("anger", "annoyance", "disapproval"),
    "sadness": ("disappointment", "embarrassment", "grief", "remorse", "sadness"),
    "surprise": ("confusion", "curiosity", "realization", "surprise"),
    "fear": ("fear", "nervousness"),
    "disgust": ("disgust",),
    "neutral": ("neutral",),
}

GO_EMOTIONS_CLASSES: Tuple[str, ...] = ("JOY", "ANGER", "SAD", "SURPRISE", "FEAR", "DISGUST")
GO_EMOTIONS_TEACHER_LABELS: Tuple[str, ...] = (
    "joy",
    "anger",
    "sadness",
    "surprise",
    "fear",
    "disgust",
    "neutral",
)
GO_EMOTIONS_TO_LABEL: Dict[str, str] = {
    "joy": "JOY",
    "anger": "ANGER",
    "sadness": "SAD",
    "surprise": "SURPRISE",
    "fear": "FEAR",
    "disgust": "DISGUST",
    "neutral": "NEUTRAL",
}
GO_EMOTIONS_PALETTES: Dict[str, Dict[str, Any]] = {
    "joy": {
        "light": [[12, 108, 72, 255], [22, 134, 88, 255], [224, 248, 238, 255], [255, 255, 255, 255]],
        "dark": [[110, 224, 174, 255], [52, 176, 126, 255], [18, 56, 40, 255], [16, 28, 22, 255]],
    },
    "anger": {
        "light": [[164, 28, 42, 255], [202, 46, 62, 255], [254, 232, 235, 255], [255, 255, 255, 255]],
        "dark": [[255, 146, 158, 255], [218, 74, 90, 255], [66, 20, 26, 255], [30, 12, 14, 255]],
    },
    "sad": {
        "light": [[28, 66, 160, 255], [52, 96, 204, 255], [232, 240, 254, 255], [255, 255, 255, 255]],
        "dark": [[148, 180, 255, 255], [88, 126, 224, 255], [24, 38, 76, 255], [16, 24, 42, 255]],
    },
    "surprise": {
        "light": [[166, 78, 8, 255], [200, 106, 16, 255], [255, 242, 222, 255], [255, 255, 255, 255]],
        "dark": [[255, 184, 108, 255], [224, 134, 46, 255], [64, 36, 12, 255], [30, 18, 8, 255]],
    },
    "fear": {
        "light": [[108, 40, 156, 255], [130, 62, 184, 255], [243, 232, 252, 255], [255, 255, 255, 255]],
        "dark": [[208, 156, 252, 255], [162, 98, 212, 255], [46, 22, 68, 255], [22, 12, 32, 255]],
    },
    "disgust": {
        "light": [[84, 100, 18, 255], [96, 122, 28, 255], [240, 246, 220, 255], [255, 255, 255, 255]],
        "dark": [[192, 214, 108, 255], [142, 166, 56, 255], [40, 48, 16, 255], [20, 24, 10, 255]],
    },
}

FALLBACK_PALETTES: Tuple[Dict[str, Any], ...] = (
    GO_EMOTIONS_PALETTES["joy"],
    GO_EMOTIONS_PALETTES["anger"],
    GO_EMOTIONS_PALETTES["sad"],
    GO_EMOTIONS_PALETTES["surprise"],
    GO_EMOTIONS_PALETTES["fear"],
    GO_EMOTIONS_PALETTES["disgust"],
    {
        "light": [[132, 36, 78, 255], [196, 82, 130, 255], [252, 234, 242, 255], [115, 28, 66, 255]],
        "dark": [[246, 154, 194, 255], [198, 86, 134, 255], [64, 22, 40, 255], [253, 202, 224, 255]],
    },
    {
        "light": [[14, 102, 118, 255], [44, 156, 176, 255], [224, 246, 250, 255], [10, 80, 94, 255]],
        "dark": [[112, 218, 236, 255], [52, 162, 182, 255], [16, 54, 62, 255], [182, 238, 248, 255]],
    },
)

_VALID_LATIN_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") | {
    chr(cp) for cp in LATIN_ALL_FOLD_MAP
}
_TOKEN_BARRIER_RE = re.compile(
    r"([.!?]+)|([,;:\u2014\u2013()\[\]\"\u201c\u201d])|([A-Za-z\u00c0-\u017f]+(?:['\u2019][A-Za-z\u00c0-\u017f]+)?)"
)
_NT_SUFFIX_RE = re.compile(r"^[A-Za-z\u00c0-\u017f]+n['\u2019]t$", re.IGNORECASE)
_APOSTROPHE_SPLIT_RE = re.compile(r"['\u2019]")
_WS_RE = re.compile(r"\s+")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_BADGE_LABEL_RE = re.compile(r"[A-Z0-9 _-]+")

FUNCTION_STOP_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "if", "as", "of", "at", "by", "for", "with",
    "into", "from", "to", "in", "on", "is", "am", "are", "was", "were", "be",
    "been", "being", "it", "its", "this", "that", "these", "those", "he", "him",
    "his", "she", "her", "hers", "they", "them", "their", "theirs", "we", "our",
    "ours", "you", "your", "yours", "me", "my", "myself", "there", "here",
    "also", "just", "then", "than", "so", "very", "too", "will", "would",
    "could", "should", "shall", "can", "may", "might", "must", "do", "does",
    "did", "have", "has", "had", "s", "t", "ll", "ve", "re", "d", "m",
    "don", "doesn", "didn", "isn", "aren", "wasn", "weren", "won", "wouldn",
    "couldn", "shouldn", "haven", "hasn", "hadn", "mustn", "needn", "ain",
    "shan",
})

NEUTRAL_PROSE_PROBES: Tuple[str, ...] = (
    "The meeting is scheduled for Tuesday at ten in the morning.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "Please send the quarterly summary to the accounting office before Friday.",
    "The train departs from platform four every thirty minutes.",
    "Her desk is located near the window on the third floor.",
    "We archived the database backup on an external drive.",
    "The document contains twelve pages and four appendices.",
    "The committee reviewed the proposal during the afternoon session.",
    "He walked two blocks north to reach the post office.",
    "The package arrived at the warehouse at six o'clock.",
    "Store the equipment inside the labeled cabinet after use.",
    "The server listens for incoming requests on port eight thousand.",
)


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _slugify(text: str) -> str:
    return _SLUG_RE.sub("-", text.strip().lower()).strip("-") or "custom"


def _camel_ps_name(text: str) -> str:
    parts = [p for p in _SLUG_RE.split(text.strip().lower()) if p]
    return "".join(p[:1].upper() + p[1:] for p in parts) or "CustomFont"


def _fold_safe_word(raw: str) -> str:
    filtered = "".join(ch for ch in raw if ch in _VALID_LATIN_CHARS)
    if not filtered:
        return ""
    folded = fold_latin_alpha(filtered)
    if not folded or not folded.isascii() or not folded.isalpha():
        return ""
    return folded


def tokenize_events(
    text: str,
    negators: Sequence[str] = DEFAULT_NEGATORS,
    neg_suffix_nt: bool = DEFAULT_NEG_SUFFIX_NT,
) -> List[Tuple[str, str]]:
    neg_set = {fold_latin_alpha(w) for w in negators}
    events: List[Tuple[str, str]] = []
    for match in _TOKEN_BARRIER_RE.finditer(text):
        sent_end = match.group(1)
        if sent_end is not None:
            events.append(("SENT_END", sent_end))
            continue
        barrier = match.group(2)
        if barrier is not None:
            events.append(("BARRIER", barrier))
            continue
        raw_tok = match.group(3)
        if raw_tok is None:
            continue
        if neg_suffix_nt and _NT_SUFFIX_RE.match(raw_tok):
            parts = _APOSTROPHE_SPLIT_RE.split(raw_tok)
            if parts:
                base = _fold_safe_word(parts[0])
                if base:
                    events.append(("WORD", base))
            events.append(("NEG", raw_tok.lower()))
            continue
        for part in _APOSTROPHE_SPLIT_RE.split(raw_tok):
            folded = _fold_safe_word(part)
            if not folded:
                continue
            if len(folded) >= 2 and folded in neg_set:
                events.append(("NEG", folded))
            else:
                events.append(("WORD", folded))
    return events


def _fold_pool_passes(values: List[int], clamp_max: int, pool_passes: int) -> int:
    if not values:
        return 0
    cur = [min(clamp_max, max(0, v)) for v in values]
    for _ in range(max(1, pool_passes)):
        if len(cur) <= 1:
            break
        nxt: List[int] = []
        i = 0
        while i < len(cur):
            if i + 1 < len(cur):
                nxt.append(min(clamp_max, cur[i] + cur[i + 1]))
                i += 2
            else:
                nxt.append(cur[i])
                i += 1
        cur = nxt
    return cur[-1]


def _parse_code_to_vote(model: Mapping[str, Any]) -> Dict[int, Tuple[int, int]]:
    out: Dict[int, Tuple[int, int]] = {}
    for k, v in model["code_to_vote"].items():
        out[int(k)] = (int(v[0]), int(v[1]))
    return out


def ensure_terminal_punctuation(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return "."
    if stripped[-1] in ".!?":
        return stripped
    return stripped + "."


def _parse_negation_map(model: Mapping[str, Any], num_classes: int) -> Dict[int, Optional[int]]:
    raw = model.get("negation_map") or {}
    out: Dict[int, Optional[int]] = {}
    for k, v in raw.items():
        cid = int(k)
        if 0 <= cid < num_classes:
            out[cid] = None if v is None else int(v)
    return out


def _parse_tie_rank(tie_priority: Optional[Sequence[int]], num_classes: int) -> List[int]:
    if tie_priority is None:
        return list(range(num_classes))
    order = [int(x) for x in tie_priority]
    if sorted(order) != list(range(num_classes)):
        raise ValueError(f"tie_priority must be a permutation of 0..{num_classes - 1}")
    tie_rank = [0] * num_classes
    for rank, cid in enumerate(order):
        tie_rank[cid] = rank
    return tie_rank


def _pick_class_from_scores(
    scores: Sequence[int],
    thresholds: Sequence[int],
    tie_priority: Optional[Sequence[int]] = None,
) -> Optional[int]:
    tie_rank = _parse_tie_rank(tie_priority, len(thresholds))
    best_key: Optional[Tuple[int, int]] = None
    best_cls: Optional[int] = None
    for cid, (sc, thr) in enumerate(zip(scores, thresholds)):
        if sc >= thr:
            key = (sc - thr, -tie_rank[cid])
            if best_key is None or key > best_key:
                best_key = key
                best_cls = cid
    return best_cls


def score_sentence_python(
    text: str,
    model: Mapping[str, Any],
    xor_filter: Optional[XorBloomierFilter] = None,
) -> List[int]:
    xf = xor_filter if xor_filter is not None else XorBloomierFilter.from_dict(model["unigram_xor"])
    classes = [str(c) for c in model["classes"]]
    num_classes = len(classes)
    thresholds = [int(t) for t in model["class_thresholds"]]
    tie_priority = model.get("tie_priority")
    c2v = _parse_code_to_vote(model)
    neg_map = _parse_negation_map(model, num_classes)
    negators = tuple(str(w) for w in model["negators"])
    neg_suffix_nt = bool(model.get("neg_suffix_nt", True))
    neg_window = int(model.get("neg_window", DEFAULT_NEG_WINDOW))
    clamp_max = int(model.get("clamp_max", DEFAULT_CLAMP_MAX))
    pool_passes = int(model.get("pool_passes", DEFAULT_POOL_PASSES))
    max_word_len = 1 + int(model.get("max_hash_passes", MAX_HASH_PASSES))

    events = tokenize_events(
        ensure_terminal_punctuation(text),
        negators=negators,
        neg_suffix_nt=neg_suffix_nt,
    )
    buckets: List[List[int]] = [[] for _ in range(num_classes)]
    last_scores = [0] * num_classes
    last_emitted_scores: Optional[List[int]] = None
    saw_sent_end = False
    wsep_after_neg: Optional[int] = None

    for kind, value in events:
        if kind == "BARRIER":
            wsep_after_neg = None
            continue
        if kind == "SENT_END":
            wsep_after_neg = None
            saw_sent_end = True
            sent_scores = [_fold_pool_passes(b, clamp_max, pool_passes) for b in buckets]
            last_scores = sent_scores
            if _pick_class_from_scores(sent_scores, thresholds, tie_priority=tie_priority) is not None:
                last_emitted_scores = sent_scores
            buckets = [[] for _ in range(num_classes)]
            continue
        if kind == "NEG":
            wsep_after_neg = 0
            continue
        if len(value) < 2 or len(value) > max_word_len:
            continue
        code = xf.query(value)
        vote = c2v.get(code)
        if vote is not None:
            cls_idx, strength = vote
            if wsep_after_neg is not None and wsep_after_neg <= neg_window:
                wsep_after_neg = None
                if cls_idx in neg_map:
                    mapped = neg_map[cls_idx]
                    if mapped is None:
                        continue
                    cls_idx = mapped
            else:
                wsep_after_neg = None
            if 0 <= cls_idx < num_classes and strength > 0:
                buckets[cls_idx].append(strength)
        else:
            if wsep_after_neg is not None:
                wsep_after_neg += 1
                if wsep_after_neg > neg_window:
                    wsep_after_neg = None

    if last_emitted_scores is not None:
        return last_emitted_scores
    if saw_sent_end:
        return last_scores
    return [_fold_pool_passes(b, clamp_max, pool_passes) for b in buckets]


def predict_sentence_python(
    text: str,
    model: Mapping[str, Any],
    xor_filter: Optional[XorBloomierFilter] = None,
) -> Optional[str]:
    classes = [str(c) for c in model["classes"]]
    thresholds = [int(t) for t in model["class_thresholds"]]
    tie_priority = model.get("tie_priority")
    scores = score_sentence_python(text, model, xor_filter=xor_filter)
    cls_idx = _pick_class_from_scores(scores, thresholds, tie_priority=tie_priority)
    return None if cls_idx is None else classes[cls_idx]


def save_model_gz(path: Path, model: Mapping[str, Any]) -> None:
    import gzip

    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(model, fh, separators=(",", ":"), ensure_ascii=False)


def resolve_device(requested: str = "auto") -> str:
    import torch

    req = requested.strip().lower()
    if req == "auto":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if req == "mps":
        return "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"
    if req == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return req


def _dedup_and_quarantine(
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
    test_rows: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    test_shas = {r["sha256"] for r in test_rows}
    test_norms = {r["norm"] for r in test_rows}

    clean_val: List[Dict[str, Any]] = []
    val_seen: Set[str] = set()
    val_dropped_dup = 0
    val_dropped_test = 0
    for r in val_rows:
        if r["sha256"] in val_seen:
            val_dropped_dup += 1
            continue
        val_seen.add(r["sha256"])
        if r["sha256"] in test_shas or r["norm"] in test_norms:
            val_dropped_test += 1
            continue
        clean_val.append(r)

    clean_train: List[Dict[str, Any]] = []
    train_seen: Set[str] = set()
    train_dropped_dup = 0
    train_dropped_test = 0
    for r in train_rows:
        if r["sha256"] in train_seen:
            train_dropped_dup += 1
            continue
        train_seen.add(r["sha256"])
        if r["sha256"] in test_shas or r["norm"] in test_norms:
            train_dropped_test += 1
            continue
        clean_train.append(r)

    for r in clean_train:
        if r["sha256"] in test_shas or r["norm"] in test_norms:
            raise AssertionError("Train-test quarantine violation")
    for r in clean_val:
        if r["sha256"] in test_shas or r["norm"] in test_norms:
            raise AssertionError("Val-test quarantine violation")

    stats = {
        "raw_train": len(train_rows),
        "raw_val": len(val_rows),
        "raw_test": len(test_rows),
        "train_dropped_dup": train_dropped_dup,
        "train_dropped_test_overlap": train_dropped_test,
        "val_dropped_dup": val_dropped_dup,
        "val_dropped_test_overlap": val_dropped_test,
        "quarantined_train": len(clean_train),
        "quarantined_val": len(clean_val),
        "quarantined_test": len(test_rows),
        "exact_overlap_after": 0,
    }
    return clean_train, clean_val, list(test_rows), stats


def load_go_emotions() -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, int],
    List[str],
    List[str],
    Dict[str, str],
    Optional[str],
]:
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    names = list(ds["train"].features["labels"].feature.names)
    idx_to_ekman: Dict[int, str] = {}
    for ekman_label, members in EKMAN_GROUPS.items():
        for m in members:
            idx_to_ekman[names.index(m)] = ekman_label

    classes = list(GO_EMOTIONS_CLASSES)
    label_to_id = {c: i for i, c in enumerate(classes)}
    neutral_id = len(classes)

    def convert_split(split_name: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for idx, row in enumerate(ds[split_name]):
            ekmans = {idx_to_ekman[int(li)] for li in row["labels"]}
            if len(ekmans) != 1:
                continue
            ek = next(iter(ekmans))
            mapped = GO_EMOTIONS_TO_LABEL[ek]
            text = str(row["text"])
            norm = _normalize_text(text)
            cid = neutral_id if mapped == "NEUTRAL" else label_to_id[mapped]
            out.append({
                "idx": idx,
                "row_id": str(row.get("id", idx)),
                "text": text,
                "label": mapped,
                "label_id": cid,
                "teacher_name": ek,
                "sha256": norm_sha256(text),
                "norm": norm,
            })
        return out

    raw_train = convert_split("train")
    raw_val = convert_split("validation")
    raw_test = convert_split("test")
    tr, va, te, stats = _dedup_and_quarantine(raw_train, raw_val, raw_test)
    return tr, va, te, stats, classes, list(GO_EMOTIONS_TEACHER_LABELS), dict(GO_EMOTIONS_TO_LABEL), "NEUTRAL"


def _load_jsonl_split(
    path: Path,
    text_field: str,
    label_field: str,
    label_lookup: Mapping[str, Tuple[str, int]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if text_field in obj:
                text = str(obj[text_field])
            elif "sentence" in obj:
                text = str(obj["sentence"])
            else:
                raise KeyError(f"Missing text field {text_field!r} in {path} line {idx + 1}")
            raw_label = str(obj[label_field]).strip()
            key = raw_label.lower()
            if key not in label_lookup:
                continue
            mapped, cid = label_lookup[key]
            rows.append({
                "idx": int(obj.get("idx", idx)),
                "row_id": str(obj.get("id", idx)),
                "text": text,
                "label": mapped,
                "label_id": cid,
                "teacher_name": key,
                "sha256": norm_sha256(text),
                "norm": _normalize_text(text),
            })
    return rows


def load_custom_jsonl(
    train_path: Path,
    val_path: Path,
    test_path: Optional[Path],
    classes_arg: str,
    neutral_label: Optional[str],
    text_field: str,
    label_field: str,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, int],
    List[str],
    List[str],
    Dict[str, str],
    Optional[str],
]:
    classes = [c.strip().upper() for c in classes_arg.split(",") if c.strip()]
    if not classes:
        raise ValueError("--classes must contain at least one label")
    if len(classes) > MAX_CLASSES:
        raise ValueError(f"At most {MAX_CLASSES} active classes supported, got {len(classes)}")
    seen_labels: Set[str] = set()
    seen_glyphs: Set[str] = set()
    for label in classes:
        if not _BADGE_LABEL_RE.fullmatch(label):
            raise ValueError(f"Invalid class label {label!r}; badge labels must match [A-Z0-9 _-]+")
        low = label.lower()
        if low in seen_labels:
            raise ValueError(f"Duplicate class label {label!r}")
        seen_labels.add(low)
        sanitized = re.sub(r"[^A-Z0-9_]+", "_", label).strip("_")
        if not sanitized:
            raise ValueError(f"Class label {label!r} produces an empty glyph name")
        if sanitized in seen_glyphs:
            raise ValueError(f"Duplicate sanitized glyph name {sanitized!r} from class label {label!r}")
        seen_glyphs.add(sanitized)
    teacher_labels = [c.lower() for c in classes]
    teacher_to_label = {c.lower(): c for c in classes}
    label_lookup: Dict[str, Tuple[str, int]] = {c.lower(): (c, i) for i, c in enumerate(classes)}
    neutral_upper: Optional[str] = None
    if neutral_label and neutral_label.strip():
        n_low = neutral_label.strip().lower()
        neutral_upper = neutral_label.strip().upper()
        if n_low not in teacher_to_label:
            teacher_labels.append(n_low)
            teacher_to_label[n_low] = neutral_upper
            label_lookup[n_low] = (neutral_upper, len(classes))

    raw_train = _load_jsonl_split(train_path, text_field, label_field, label_lookup)
    raw_val = _load_jsonl_split(val_path, text_field, label_field, label_lookup)
    raw_test = (
        _load_jsonl_split(test_path, text_field, label_field, label_lookup)
        if test_path is not None and test_path.is_file()
        else []
    )
    tr, va, te, stats = _dedup_and_quarantine(raw_train, raw_val, raw_test)
    return tr, va, te, stats, classes, teacher_labels, teacher_to_label, neutral_upper


def select_stratified_subset(
    rows: Sequence[Dict[str, Any]],
    max_rows: int,
    seed: int = DEFAULT_SEED,
) -> List[Dict[str, Any]]:
    if max_rows <= 0 or len(rows) <= max_rows:
        return list(rows)
    rng = random.Random(seed)
    by_cls: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cls[int(r["label_id"])].append(r)
    for items in by_cls.values():
        rng.shuffle(items)

    chosen: List[Dict[str, Any]] = []
    remaining = max_rows
    left_classes = sorted(by_cls.keys())
    while left_classes and remaining > 0:
        quota = max(1, remaining // len(left_classes))
        small = [c for c in left_classes if len(by_cls[c]) <= quota]
        if small:
            for c in small:
                take = by_cls[c]
                chosen.extend(take)
                remaining -= len(take)
                left_classes.remove(c)
        else:
            for idx_c, c in enumerate(left_classes):
                extra = 1 if idx_c < (remaining % len(left_classes)) else 0
                take_n = (remaining // len(left_classes)) + extra
                chosen.extend(by_cls[c][:take_n])
            remaining = 0
            break
    rng.shuffle(chosen)
    return chosen[:max_rows]


def _load_teacher_cache(path: Path, expected_shas: Sequence[str]) -> Optional[List[Dict[str, Any]]]:
    if not path.is_file():
        return None
    by_sha: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            by_sha[str(obj["sha256"])] = obj
    if all(sha in by_sha for sha in expected_shas):
        return [by_sha[sha] for sha in expected_shas]
    return None


def _save_teacher_cache(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(path)


def run_teacher_batch(
    rows: Sequence[Dict[str, Any]],
    cache_path: Path,
    task_key: str,
    teacher_labels: Sequence[str],
    checkpoint: str = DEFAULT_TEACHER_CHECKPOINT,
    device_name: str = "auto",
    batch_size: int = 32,
    force: bool = False,
    model: Any = None,
) -> Tuple[List[Dict[str, Any]], Any]:
    if not rows:
        return [], model
    expected_shas = [str(r["sha256"]) for r in rows]
    if not force:
        cached = _load_teacher_cache(cache_path, expected_shas)
        if cached is not None:
            print(f"[teacher] Loaded {len(cached)} cached predictions from {cache_path}", flush=True)
            return cached, model

    if model is None:
        from gliner2 import AutoExtractor

        dev = resolve_device(device_name)
        print(f"[teacher] Loading {checkpoint} on device={dev}", flush=True)
        t0 = time.perf_counter()
        model = AutoExtractor.from_pretrained(checkpoint, map_location=dev)
        if hasattr(model, "eval"):
            model.eval()
        print(f"[teacher] Loaded in {time.perf_counter() - t0:.2f}s", flush=True)

    texts = [str(r["text"]) for r in rows]
    schema = {task_key: list(teacher_labels)}
    valid_set = {lbl.lower() for lbl in teacher_labels}
    records: List[Dict[str, Any]] = []
    t_start = time.perf_counter()
    chunk_size = max(batch_size * 8, 256)
    for start in range(0, len(texts), chunk_size):
        end = min(len(texts), start + chunk_size)
        preds = model.batch_classify_text(
            texts[start:end],
            schema,
            batch_size=batch_size,
            include_confidence=True,
        )
        for row, pred in zip(rows[start:end], preds):
            entry = pred.get(task_key, pred)
            t_label = str(entry.get("label", "")).strip().lower()
            if t_label not in valid_set:
                t_label = str(teacher_labels[-1]).lower()
            t_conf = max(0.0, min(1.0, float(entry.get("confidence", 0.5))))
            records.append({
                "idx": int(row["idx"]),
                "sha256": str(row["sha256"]),
                "text": str(row["text"]),
                "gold_label": str(row["label"]),
                "gold_id": int(row["label_id"]),
                "teacher_label": t_label,
                "teacher_confidence": round(t_conf, 6),
            })
        elapsed = time.perf_counter() - t_start
        rate = end / max(elapsed, 1e-6)
        print(f"[teacher] {end}/{len(texts)} ({rate:.1f} sent/s)", flush=True)

    _save_teacher_cache(cache_path, records)
    print(f"[teacher] Saved {len(records)} predictions to {cache_path}", flush=True)
    return records, model


def _build_unigram_matrix(
    rows: Sequence[Dict[str, Any]],
    negators: Sequence[str],
    neg_suffix_nt: bool,
    neg_window: int,
    min_df: int,
    skip_negated: bool = True,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    neg_set = {fold_latin_alpha(w) for w in negators}
    excluded = FUNCTION_STOP_WORDS | neg_set
    tokenized: List[Dict[str, float]] = []
    df_counts: Counter[str] = Counter()

    for row in rows:
        events = tokenize_events(str(row["text"]), negators=negators, neg_suffix_nt=neg_suffix_nt)
        counts: Dict[str, float] = {}
        wsep_after_neg: Optional[int] = None
        for kind, value in events:
            if kind in ("BARRIER", "SENT_END"):
                wsep_after_neg = None
                continue
            if kind == "NEG":
                wsep_after_neg = 0
                continue
            if len(value) < 2 or len(value) > MAX_WORD_LEN:
                continue
            is_neg = wsep_after_neg is not None and wsep_after_neg <= neg_window
            if value in excluded:
                if wsep_after_neg is not None:
                    wsep_after_neg += 1
                    if wsep_after_neg > neg_window:
                        wsep_after_neg = None
                continue
            if is_neg and skip_negated:
                wsep_after_neg = None
                continue
            if wsep_after_neg is not None:
                wsep_after_neg += 1
                if wsep_after_neg > neg_window:
                    wsep_after_neg = None
            counts[value] = counts.get(value, 0.0) + 1.0
        tokenized.append(counts)
        for w in counts:
            df_counts[w] += 1

    vocab = sorted(w for w, c in df_counts.items() if c >= min_df)
    w2i = {w: i for i, w in enumerate(vocab)}

    row_list: List[int] = []
    col_list: List[int] = []
    val_list: List[float] = []
    for r_i, counts in enumerate(tokenized):
        for w, v in counts.items():
            c_i = w2i.get(w)
            if c_i is not None and v > 0.0:
                row_list.append(r_i)
                col_list.append(c_i)
                val_list.append(v)

    return (
        vocab,
        np.asarray(row_list, dtype=np.int32),
        np.asarray(col_list, dtype=np.int32),
        np.asarray(val_list, dtype=np.float64),
    )


def _lbfgs_softmax_regression(
    n_rows: int,
    n_cols: int,
    n_classes: int,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    vals: np.ndarray,
    y_targets: np.ndarray,
    sample_weights: np.ndarray,
    l2_reg: float,
    max_iter: int = 80,
    history_size: int = 10,
    tol: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray]:
    n_w = n_cols * n_classes
    params = np.zeros(n_w + n_classes, dtype=np.float64)
    w_sum = float(np.sum(sample_weights))
    inv_w = 1.0 / max(w_sum, 1.0)
    reg_scaled = l2_reg * inv_w
    sw_col = sample_weights[:, None] * inv_w
    scaled_vals = vals[:, None]

    def loss_and_grad(vec: np.ndarray) -> Tuple[float, np.ndarray]:
        w_mat = vec[:n_w].reshape(n_cols, n_classes)
        bias = vec[n_w:]
        logits = np.broadcast_to(bias, (n_rows, n_classes)).copy()
        np.add.at(logits, row_idx, w_mat[col_idx] * scaled_vals)
        max_l = np.max(logits, axis=1, keepdims=True)
        shifted = logits - max_l
        exp_l = np.exp(shifted)
        sum_exp = np.sum(exp_l, axis=1, keepdims=True)
        log_probs = shifted - np.log(sum_exp)
        probs = exp_l / sum_exp
        ce = -np.sum(y_targets * log_probs, axis=1)
        loss = float(np.dot(sample_weights, ce)) * inv_w + 0.5 * reg_scaled * float(np.sum(w_mat * w_mat))
        residual = (probs - y_targets) * sw_col
        grad_w = np.zeros_like(w_mat)
        np.add.at(grad_w, col_idx, residual[row_idx] * scaled_vals)
        grad_w += reg_scaled * w_mat
        grad_b = np.sum(residual, axis=0)
        grad = np.empty_like(vec)
        grad[:n_w] = grad_w.reshape(-1)
        grad[n_w:] = grad_b
        return loss, grad

    f_val, grad = loss_and_grad(params)
    s_hist: List[np.ndarray] = []
    y_hist: List[np.ndarray] = []
    rho_hist: List[float] = []

    for _ in range(max_iter):
        gnorm = float(np.linalg.norm(grad))
        if gnorm < tol:
            break
        q = grad.copy()
        m = len(s_hist)
        alphas = [0.0] * m
        for i in range(m - 1, -1, -1):
            a = rho_hist[i] * float(np.dot(s_hist[i], q))
            alphas[i] = a
            q -= a * y_hist[i]
        if m > 0:
            yy = float(np.dot(y_hist[-1], y_hist[-1]))
            gamma = float(np.dot(s_hist[-1], y_hist[-1])) / max(yy, 1e-18)
        else:
            gamma = 1.0 / max(gnorm, 1.0)
        r = gamma * q
        for i in range(m):
            b = rho_hist[i] * float(np.dot(y_hist[i], r))
            r += s_hist[i] * (alphas[i] - b)
        direction = -r
        dg = float(np.dot(grad, direction))
        if dg >= 0.0:
            direction = -grad
            dg = float(np.dot(grad, direction))
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()

        step = 1.0
        accepted = False
        f_new = f_val
        g_new = grad
        p_new = params
        for _ in range(16):
            cand = params + step * direction
            f_cand, g_cand = loss_and_grad(cand)
            if math.isfinite(f_cand) and f_cand <= f_val + 1e-4 * step * dg:
                p_new, f_new, g_new = cand, f_cand, g_cand
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        s = p_new - params
        y = g_new - grad
        sy = float(np.dot(s, y))
        if sy > 1e-12:
            if len(s_hist) >= history_size:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s)
            y_hist.append(y)
            rho_hist.append(1.0 / sy)
        params, f_val, grad = p_new, f_new, g_new

    return params[:n_w].reshape(n_cols, n_classes), params[n_w:]


def _build_code_scheme(
    num_classes: int,
    class_counts: Sequence[int],
    mode: str,
) -> Tuple[Dict[int, Tuple[int, int]], Dict[Tuple[int, int], int], List[str]]:
    code_to_vote: Dict[int, Tuple[int, int]] = {}
    vote_to_code: Dict[Tuple[int, int], int] = {}
    names = ["NEU"] + [""] * (CLASSIFY_NUM_CODES - 1)
    cid = 1
    for k in range(num_classes):
        for strength in (1, 2):
            if cid >= CLASSIFY_NUM_CODES:
                break
            code_to_vote[cid] = (k, strength)
            vote_to_code[(k, strength)] = cid
            names[cid] = f"C{k}_S{strength}"
            cid += 1
    if mode == "boost_3":
        ranked = sorted(range(num_classes), key=lambda k: (-class_counts[k], k))
        for k in ranked:
            if cid >= CLASSIFY_NUM_CODES:
                break
            code_to_vote[cid] = (k, 3)
            vote_to_code[(k, 3)] = cid
            names[cid] = f"C{k}_S3"
            cid += 1
    for i in range(cid, CLASSIFY_NUM_CODES):
        names[i] = f"UNUSED_{i}"
    return code_to_vote, vote_to_code, names


def _build_lexicon_from_delta(
    vocab: Sequence[str],
    delta: np.ndarray,
    df_counts: Mapping[str, int],
    vote_to_code: Mapping[Tuple[int, int], int],
    deadzone: float,
    margin_min: float,
    scale_s2: float,
    scale_s3: float,
    max_lexicon: int,
) -> Tuple[Dict[str, int], Dict[str, Tuple[int, int]]]:
    num_classes = delta.shape[1]
    has_s2 = [((k, 2) in vote_to_code) for k in range(num_classes)]
    has_s3 = [((k, 3) in vote_to_code) for k in range(num_classes)]
    candidates: List[Tuple[float, str, int, int]] = []

    for i, word in enumerate(vocab):
        row = delta[i]
        best_k = int(np.argmax(row))
        best_v = float(row[best_k])
        if best_v <= deadzone:
            continue
        if num_classes > 1:
            second_v = max(float(row[j]) for j in range(num_classes) if j != best_k)
        else:
            second_v = 0.0
        sep = best_v - max(0.0, second_v)
        if sep < margin_min:
            continue
        if has_s3[best_k] and best_v >= scale_s3:
            strength = 3
        elif has_s2[best_k] and best_v >= scale_s2:
            strength = 2
        else:
            strength = 1
        salience = (best_v - deadzone) * math.log1p(float(df_counts.get(word, 1)))
        candidates.append((salience, word, best_k, strength))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen = candidates[:max_lexicon]
    lexicon: Dict[str, int] = {}
    vote_map: Dict[str, Tuple[int, int]] = {}
    for _, word, k, strength in chosen:
        code = vote_to_code[(k, strength)]
        lexicon[word] = code
        vote_map[word] = (k, strength)
    return lexicon, vote_map


def _precompute_row_events(
    rows: Sequence[Dict[str, Any]],
    negators: Sequence[str],
    neg_suffix_nt: bool,
) -> List[List[Tuple[int, str]]]:
    out: List[List[Tuple[int, str]]] = []
    for row in rows:
        events = tokenize_events(
            ensure_terminal_punctuation(str(row["text"])),
            negators=negators,
            neg_suffix_nt=neg_suffix_nt,
        )
        compact: List[Tuple[int, str]] = []
        for kind, value in events:
            if kind == "BARRIER":
                compact.append((1, ""))
            elif kind == "SENT_END":
                compact.append((2, ""))
            elif kind == "NEG":
                compact.append((3, ""))
            elif 2 <= len(value) <= MAX_WORD_LEN:
                compact.append((0, value))
        out.append(compact)
    return out


def _score_precomputed_sentences(
    row_events: Sequence[Sequence[Tuple[int, str]]],
    vote_map: Mapping[str, Tuple[int, int]],
    num_classes: int,
    clamp_max: int,
    neg_window: int,
    negation_map: Mapping[int, Optional[int]],
) -> Tuple[np.ndarray, np.ndarray]:
    all_scores: List[List[int]] = []
    row_offsets = np.zeros(len(row_events) + 1, dtype=np.int32)
    for i, evs in enumerate(row_events):
        cur = [0] * num_classes
        saw_end = False
        wsep: Optional[int] = None
        for tag, word in evs:
            if tag == 1:
                wsep = None
            elif tag == 2:
                wsep = None
                saw_end = True
                all_scores.append(cur)
                cur = [0] * num_classes
            elif tag == 3:
                wsep = 0
            else:
                vote = vote_map.get(word)
                if vote is not None:
                    k, s = vote
                    if wsep is not None and wsep <= neg_window:
                        wsep = None
                        if k in negation_map:
                            mapped = negation_map[k]
                            if mapped is None:
                                continue
                            k = mapped
                    else:
                        wsep = None
                    nv = cur[k] + s
                    cur[k] = clamp_max if nv > clamp_max else nv
                elif wsep is not None:
                    wsep += 1
                    if wsep > neg_window:
                        wsep = None
        if not saw_end:
            all_scores.append(cur)
        row_offsets[i + 1] = len(all_scores)
    if not all_scores:
        return np.zeros((0, num_classes), dtype=np.int16), row_offsets
    return np.asarray(all_scores, dtype=np.int16), row_offsets


def _predict_from_score_matrix(scores: np.ndarray, thresholds: Sequence[int]) -> np.ndarray:
    _, n_classes = scores.shape
    neutral_id = n_classes
    thr_arr = np.asarray(thresholds, dtype=np.int16)
    valid = scores >= thr_arr[None, :]
    margins = np.where(valid, scores - thr_arr[None, :], -32768)
    best_k = np.argmax(margins, axis=1)
    has_any = np.any(valid, axis=1)
    return np.where(has_any, best_k, neutral_id).astype(np.int32)


def _predict_from_sentence_scores(
    sent_scores: np.ndarray,
    row_offsets: np.ndarray,
    thresholds: Sequence[int],
) -> np.ndarray:
    n_rows = len(row_offsets) - 1
    if n_rows == 0:
        return np.empty(0, dtype=np.int32)
    neutral_id = len(thresholds)
    sent_preds = _predict_from_score_matrix(sent_scores, thresholds)
    counts = np.diff(row_offsets)
    preds = sent_preds[row_offsets[:-1]].copy()
    multi_rows = np.nonzero(counts > 1)[0]
    for ri in multi_rows:
        start = int(row_offsets[ri])
        end = int(row_offsets[ri + 1])
        chosen = neutral_id
        for si in range(end - 1, start - 1, -1):
            sp = int(sent_preds[si])
            if sp != neutral_id:
                chosen = sp
                break
        preds[ri] = chosen
    return preds


def compute_multiclass_metrics(
    gold_ids: Sequence[int],
    pred_ids: Sequence[int],
    label_names: Sequence[str],
) -> Dict[str, Any]:
    n = len(gold_ids)
    n_cls = len(label_names)
    if n == 0:
        return {"count": 0, "accuracy": 0.0, "macro_f1": 0.0, "per_class_f1": {}}
    tp = [0] * n_cls
    fp = [0] * n_cls
    fn = [0] * n_cls
    support = [0] * n_cls
    correct = 0
    for g, p in zip(gold_ids, pred_ids):
        support[g] += 1
        if g == p:
            correct += 1
            tp[g] += 1
        else:
            fp[p] += 1
            fn[g] += 1
    per_class: Dict[str, float] = {}
    f1s: List[float] = []
    for i, name in enumerate(label_names):
        denom = 2 * tp[i] + fp[i] + fn[i]
        f1 = (2.0 * tp[i] / denom) if denom > 0 else 0.0
        per_class[name] = round(f1, 5)
        if support[i] > 0:
            f1s.append(f1)
    return {
        "count": n,
        "accuracy": round(correct / n, 5),
        "macro_f1": round(sum(f1s) / max(len(f1s), 1), 5),
        "per_class_f1": per_class,
        "support": {label_names[i]: support[i] for i in range(n_cls)},
    }


def _tune_thresholds_coord(
    sent_scores: np.ndarray,
    row_offsets: np.ndarray,
    gold_ids: np.ndarray,
    num_classes: int,
    max_thr: int = 6,
    acc_weight: float = 0.5,
) -> Tuple[List[int], float, float, float]:
    n_total = num_classes + 1
    thresholds = [2] * num_classes
    gold_list = gold_ids.tolist()

    def eval_obj(thrs: Sequence[int]) -> Tuple[float, float, float]:
        preds = _predict_from_sentence_scores(sent_scores, row_offsets, thrs)
        acc = float(np.mean(preds == gold_ids))
        pred_list = preds.tolist()
        f1_sum = 0.0
        active = 0
        for c in range(n_total):
            tp = fp = fn = sup = 0
            for g, p in zip(gold_list, pred_list):
                if g == c:
                    sup += 1
                    if p == c:
                        tp += 1
                    else:
                        fn += 1
                elif p == c:
                    fp += 1
            if sup > 0:
                active += 1
                denom = 2 * tp + fp + fn
                if denom > 0:
                    f1_sum += 2.0 * tp / denom
        mf1 = f1_sum / max(active, 1)
        obj = acc_weight * acc + (1.0 - acc_weight) * mf1
        return obj, acc, mf1

    best_obj, best_acc, best_mf1 = eval_obj(thresholds)
    for _ in range(3):
        changed = False
        for k in range(num_classes):
            best_t = thresholds[k]
            for t in range(1, max_thr + 1):
                if t == thresholds[k]:
                    continue
                cand = list(thresholds)
                cand[k] = t
                obj, acc, mf1 = eval_obj(cand)
                if obj > best_obj + 1e-6:
                    best_obj, best_acc, best_mf1 = obj, acc, mf1
                    best_t = t
                    changed = True
            thresholds[k] = best_t
        if not changed:
            break
    return thresholds, best_obj, best_acc, best_mf1


def build_font_metadata(
    classes: Sequence[str],
    font_name: str,
    ps_name: Optional[str] = None,
    palette_prefix: Optional[str] = None,
    embed_css: Optional[str] = None,
    palettes_override: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    slug = _slugify(font_name)
    resolved_ps = ps_name or _camel_ps_name(font_name)
    if slug == "glimpse-sans-emotions":
        short_slug = "emotions"
    else:
        short_slug = slug.removeprefix("glimpse-sans-").removeprefix("glimpse-") or slug
    resolved_prefix = palette_prefix or f"--glimpse-{short_slug}"
    resolved_css = embed_css or f"embed-{short_slug}.css"

    class_entries: List[Dict[str, Any]] = []
    for idx, label in enumerate(classes):
        key = _slugify(label).replace("-", "_")
        if palettes_override and key in palettes_override:
            pal = palettes_override[key]
        elif key in GO_EMOTIONS_PALETTES:
            pal = GO_EMOTIONS_PALETTES[key]
        else:
            pal = FALLBACK_PALETTES[idx % len(FALLBACK_PALETTES)]
        class_entries.append({
            "key": key,
            "label": str(label),
            "solid": True,
            "light": pal["light"],
            "dark": pal["dark"],
        })

    return {
        "family_name": font_name,
        "ps_name": resolved_ps,
        "palette_prefix": resolved_prefix,
        "embed_css": resolved_css,
        "style_underline_chars": False,
        "disable_feature": "NCLS",
        "extra_features": [],
        "classes": class_entries,
    }


def _build_soft_targets(
    rows: Sequence[Dict[str, Any]],
    teacher_by_sha: Mapping[str, Mapping[str, Any]],
    teacher_to_id: Mapping[str, int],
    num_total: int,
    alpha_kd: float,
) -> Tuple[np.ndarray, int]:
    y = np.zeros((len(rows), num_total), dtype=np.float64)
    kd_count = 0
    for i, r in enumerate(rows):
        gid = int(r["label_id"])
        t_rec = teacher_by_sha.get(str(r["sha256"]))
        if t_rec is not None and alpha_kd > 0.0:
            t_lbl = str(t_rec["teacher_label"]).lower()
            tid = teacher_to_id.get(t_lbl, gid)
            conf = max(0.0, min(1.0, float(t_rec["teacher_confidence"])))
            rem = (1.0 - conf) / max(num_total - 1, 1)
            q = np.full(num_total, rem, dtype=np.float64)
            q[tid] = conf
            y[i] = alpha_kd * q
            y[i, gid] += 1.0 - alpha_kd
            kd_count += 1
        else:
            y[i, gid] = 1.0
    return y, kd_count


def _build_class_sample_weights(
    rows: Sequence[Dict[str, Any]],
    num_total: int,
    gamma: float,
) -> np.ndarray:
    if gamma <= 0.0:
        return np.ones(len(rows), dtype=np.float64)
    counts = np.zeros(num_total, dtype=np.float64)
    for r in rows:
        counts[int(r["label_id"])] += 1.0
    total = float(len(rows))
    cw = np.where(counts > 0, (total / (num_total * np.maximum(counts, 1.0))) ** gamma, 1.0)
    sw = np.array([cw[int(r["label_id"])] for r in rows], dtype=np.float64)
    sw *= total / max(float(np.sum(sw)), 1.0)
    return sw


def _compute_teacher_metrics(
    rows: Sequence[Dict[str, Any]],
    teacher_records: Sequence[Mapping[str, Any]],
    teacher_to_label: Mapping[str, str],
    label_names: Sequence[str],
) -> Dict[str, Any]:
    name_to_id = {n: i for i, n in enumerate(label_names)}
    by_sha = {str(r["sha256"]): r for r in teacher_records}
    gold_ids: List[int] = []
    pred_ids: List[int] = []
    for r in rows:
        t_rec = by_sha.get(str(r["sha256"]))
        if t_rec is None:
            continue
        t_lbl = teacher_to_label.get(str(t_rec["teacher_label"]).lower(), label_names[-1])
        gold_ids.append(name_to_id[str(r["label"])])
        pred_ids.append(name_to_id[t_lbl])
    return compute_multiclass_metrics(gold_ids, pred_ids, label_names)


def distill_classify(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    negators = tuple(w.strip().lower() for w in args.negators.split(",") if w.strip())
    palettes_override = None
    if args.class_palettes is not None:
        palettes_override = json.loads(args.class_palettes.read_text(encoding="utf-8"))

    if args.train_jsonl is not None:
        if args.val_jsonl is None or not args.classes:
            raise ValueError("--train-jsonl requires --val-jsonl and --classes")
        dataset_name = _slugify(args.font_name)
        train_rows, val_rows, test_rows, q_stats, classes, teacher_labels, teacher_to_label, neutral_name = (
            load_custom_jsonl(
                train_path=args.train_jsonl,
                val_path=args.val_jsonl,
                test_path=args.test_jsonl,
                classes_arg=args.classes,
                neutral_label=args.neutral_label,
                text_field=args.text_field,
                label_field=args.label_field,
            )
        )
        font_name = args.font_name
        task_key = args.teacher_task_key or "category"
    else:
        if args.dataset.lower() != "go_emotions":
            raise ValueError(f"Unsupported built-in --dataset {args.dataset!r}; pass --train-jsonl for custom data")
        dataset_name = "goemotions"
        train_rows, val_rows, test_rows, q_stats, classes, teacher_labels, teacher_to_label, neutral_name = (
            load_go_emotions()
        )
        font_name = args.font_name
        task_key = args.teacher_task_key or "emotion"

    num_classes = len(classes)
    has_neutral = neutral_name is not None
    num_total = num_classes + (1 if has_neutral else 0)
    label_names = list(classes) + ([neutral_name] if has_neutral else [])
    metric_label_names = list(label_names) if has_neutral else list(classes) + ["ABSTAIN"]
    label_to_id = {n: i for i, n in enumerate(label_names)}
    teacher_to_id = {k.lower(): label_to_id[v] for k, v in teacher_to_label.items()}

    if args.negation_map:
        raw_nm = json.loads(args.negation_map)
        neg_map_json: Dict[str, Optional[int]] = {
            str(k): (None if v is None else int(v)) for k, v in raw_nm.items()
        }
    else:
        neg_map_json = {str(k): None for k in range(num_classes)}
    neg_map_int: Dict[int, Optional[int]] = {int(k): v for k, v in neg_map_json.items()}

    print(f"[data] dataset={dataset_name} classes={classes} neutral={neutral_name}")
    print(f"[data] quarantine={json.dumps(q_stats)}")

    teacher_train_subset = select_stratified_subset(
        train_rows,
        max_rows=args.max_train_teacher,
        seed=args.seed,
    )
    train_cache = args.cache_dir / f"teacher_{dataset_name}_train.jsonl"
    test_cache = args.cache_dir / f"teacher_{dataset_name}_test.jsonl"

    teacher_model = None
    teacher_train_recs: List[Dict[str, Any]] = []
    teacher_test_recs: List[Dict[str, Any]] = []
    if not args.no_teacher:
        teacher_train_recs, teacher_model = run_teacher_batch(
            teacher_train_subset,
            cache_path=train_cache,
            task_key=task_key,
            teacher_labels=teacher_labels,
            checkpoint=args.teacher_checkpoint,
            device_name=args.device,
            batch_size=args.batch_size,
            force=args.force_teacher,
            model=teacher_model,
        )
        if test_rows:
            teacher_test_recs, teacher_model = run_teacher_batch(
                test_rows,
                cache_path=test_cache,
                task_key=task_key,
                teacher_labels=teacher_labels,
                checkpoint=args.teacher_checkpoint,
                device_name=args.device,
                batch_size=args.batch_size,
                force=args.force_teacher,
                model=teacher_model,
            )

    teacher_by_sha = {str(r["sha256"]): r for r in teacher_train_recs}
    y_targets, kd_count = _build_soft_targets(
        train_rows,
        teacher_by_sha=teacher_by_sha,
        teacher_to_id=teacher_to_id,
        num_total=num_total,
        alpha_kd=(0.0 if args.no_teacher else args.alpha_kd),
    )
    print(f"[kd] Blended soft targets on {kd_count}/{len(train_rows)} train rows (alpha_kd={args.alpha_kd})")

    vocab, row_idx, col_idx, vals = _build_unigram_matrix(
        train_rows,
        negators=negators,
        neg_suffix_nt=True,
        neg_window=args.neg_window,
        min_df=args.min_df,
        skip_negated=True,
    )
    df_arr = np.bincount(col_idx, minlength=len(vocab))
    df_counts: Dict[str, int] = {vocab[i]: int(df_arr[i]) for i in range(len(vocab))}
    print(f"[vocab] n_rows={len(train_rows)} n_vocab={len(vocab)} nnz={len(vals)}")

    class_counts = [sum(1 for r in train_rows if int(r["label_id"]) == k) for k in range(num_classes)]
    val_events = _precompute_row_events(val_rows, negators=negators, neg_suffix_nt=True)
    val_gold_ids = np.asarray([int(r["label_id"]) for r in val_rows], dtype=np.int32)

    gammas = (0.0, 0.25)
    l2_regs = (1.5, 4.0, 10.0)
    code_modes = ("uniform_2", "boost_3")
    deadzones = (0.55, 0.70, 0.95, 1.25)
    step_sizes = (0.35, 0.65)
    margin_min = 0.08

    candidates: List[Dict[str, Any]] = []

    for gamma in gammas:
        sw = _build_class_sample_weights(train_rows, num_total=num_total, gamma=gamma)
        for l2_reg in l2_regs:
            w_mat, _bias = _lbfgs_softmax_regression(
                n_rows=len(train_rows),
                n_cols=len(vocab),
                n_classes=num_total,
                row_idx=row_idx,
                col_idx=col_idx,
                vals=vals,
                y_targets=y_targets,
                sample_weights=sw,
                l2_reg=l2_reg,
                max_iter=80,
            )
            if has_neutral:
                delta = w_mat[:, :num_classes] - w_mat[:, num_classes:num_classes + 1]
            else:
                delta = w_mat - np.mean(w_mat, axis=1, keepdims=True)

            for code_mode in code_modes:
                code_to_vote, vote_to_code, code_names = _build_code_scheme(num_classes, class_counts, code_mode)
                for dz in deadzones:
                    for step_s in step_sizes:
                        s2 = dz + step_s
                        s3 = s2 + step_s
                        lexicon, vote_map = _build_lexicon_from_delta(
                            vocab=vocab,
                            delta=delta,
                            df_counts=df_counts,
                            vote_to_code=vote_to_code,
                            deadzone=dz,
                            margin_min=margin_min,
                            scale_s2=s2,
                            scale_s3=s3,
                            max_lexicon=args.max_lexicon,
                        )
                        if not lexicon:
                            continue
                        val_sent_scores, val_row_offsets = _score_precomputed_sentences(
                            val_events,
                            vote_map=vote_map,
                            num_classes=num_classes,
                            clamp_max=args.clamp_max,
                            neg_window=args.neg_window,
                            negation_map=neg_map_int,
                        )
                        thrs, obj, acc, mf1 = _tune_thresholds_coord(
                            val_sent_scores,
                            val_row_offsets,
                            val_gold_ids,
                            num_classes=num_classes,
                            max_thr=5,
                            acc_weight=args.acc_weight,
                        )
                        candidates.append({
                            "gamma": gamma,
                            "l2_reg": l2_reg,
                            "code_mode": code_mode,
                            "deadzone": dz,
                            "margin_min": margin_min,
                            "scale_s2": round(s2, 4),
                            "scale_s3": round(s3, 4),
                            "ideal_obj": obj,
                            "thresholds": thrs,
                            "val_obj": round(obj, 5),
                            "val_acc": round(acc, 5),
                            "val_macro_f1": round(mf1, 5),
                            "lexicon": lexicon,
                            "code_to_vote": code_to_vote,
                            "code_names": code_names,
                        })

    if not candidates:
        raise RuntimeError("Failed to find any non-empty lexicon during validation tuning")

    candidates.sort(key=lambda c: -c["ideal_obj"])
    best_cfg: Optional[Dict[str, Any]] = None
    best_xf: Optional[XorBloomierFilter] = None
    best_real_obj = -1.0
    val_vocab = {word for evs in val_events for tag, word in evs if tag == 0}

    for cand in candidates[:6]:
        primes, mults = select_xor_primes(len(cand["lexicon"]))
        xf = XorBloomierFilter.build(
            cand["lexicon"],
            class_names=cand["code_names"],
            primes=primes,
            mults=mults,
            hi_bits=CLASSIFY_HI_BITS,
            lo_bits=CLASSIFY_LO_BITS,
            base_rng_seed=args.seed,
        )
        c2v = cand["code_to_vote"]
        xf_vote_map = {w: v for w in val_vocab if (v := c2v.get(xf.query(w))) is not None}
        xf_sent_scores, xf_row_offsets = _score_precomputed_sentences(
            val_events,
            vote_map=xf_vote_map,
            num_classes=num_classes,
            clamp_max=args.clamp_max,
            neg_window=args.neg_window,
            negation_map=neg_map_int,
        )
        thrs, obj, acc, mf1 = _tune_thresholds_coord(
            xf_sent_scores,
            xf_row_offsets,
            val_gold_ids,
            num_classes=num_classes,
            max_thr=5,
            acc_weight=args.acc_weight,
        )
        if obj > best_real_obj:
            best_real_obj = obj
            cand["thresholds"] = thrs
            cand["val_obj"] = round(obj, 5)
            cand["val_acc"] = round(acc, 5)
            cand["val_macro_f1"] = round(mf1, 5)
            best_cfg = cand
            best_xf = xf

    assert best_cfg is not None and best_xf is not None
    print(
        "[tune] Best val config (real XOR): "
        f"gamma={best_cfg['gamma']} l2={best_cfg['l2_reg']} mode={best_cfg['code_mode']} "
        f"dz={best_cfg['deadzone']} s2={best_cfg['scale_s2']} keys={len(best_cfg['lexicon'])} "
        f"primes={best_xf.primes} thrs={best_cfg['thresholds']} "
        f"val_acc={best_cfg['val_acc']:.4f} val_macro_f1={best_cfg['val_macro_f1']:.4f}"
    )

    lexicon: Dict[str, int] = best_cfg["lexicon"]
    xor_filter = best_xf
    xor_filter.verify_exact(lexicon)
    oov_fp = xor_filter.measure_oov_fp_rate(lexicon, num_samples=10000, rng_seed=args.seed)
    max_hash_passes = max(1, min(MAX_HASH_PASSES, max((len(w) for w in lexicon), default=1) - 1))
    print(
        f"[xor] Verified {len(lexicon)} keys (primes={xor_filter.primes}, "
        f"attempt={xor_filter.attempt_used}, oov_fp={oov_fp * 100:.3f}%, max_hash_passes={max_hash_passes})"
    )

    font_meta = build_font_metadata(
        classes=classes,
        font_name=font_name,
        ps_name=args.ps_name,
        palette_prefix=args.palette_prefix,
        embed_css=args.embed_css,
        palettes_override=palettes_override,
    )

    model: Dict[str, Any] = {
        "format": MODEL_FORMAT,
        "task": MODEL_TASK,
        "font": font_meta,
        "classes": classes,
        "unigram_xor": xor_filter.to_dict(),
        "code_to_vote": {str(k): [v[0], v[1]] for k, v in sorted(best_cfg["code_to_vote"].items())},
        "class_thresholds": [int(t) for t in best_cfg["thresholds"]],
        "negators": list(negators),
        "neg_suffix_nt": True,
        "neg_window": int(args.neg_window),
        "negation_map": neg_map_json,
        "clamp_max": int(args.clamp_max),
        "pool_passes": int(args.pool_passes),
        "max_hash_passes": int(max_hash_passes),
    }
    save_model_gz(args.out, model)
    print(f"[save] Wrote {args.out} ({args.out.stat().st_size:,} bytes)")

    val_py_preds = [
        label_to_id[p] if (p := predict_sentence_python(str(r["text"]), model, xor_filter=xor_filter)) is not None else num_classes
        for r in val_rows
    ]
    val_metrics = compute_multiclass_metrics([int(r["label_id"]) for r in val_rows], val_py_preds, metric_label_names)
    print(f"[val]  Python-sim: acc={val_metrics['accuracy']:.4f} macro_f1={val_metrics['macro_f1']:.4f} per_class={val_metrics['per_class_f1']}")

    teacher_test_metrics: Optional[Dict[str, Any]] = None
    test_metrics: Optional[Dict[str, Any]] = None
    if test_rows:
        if teacher_test_recs:
            teacher_test_metrics = _compute_teacher_metrics(
                test_rows,
                teacher_test_recs,
                teacher_to_label=teacher_to_label,
                label_names=label_names,
            )
            print(
                f"[test] Teacher:    acc={teacher_test_metrics['accuracy']:.4f} "
                f"macro_f1={teacher_test_metrics['macro_f1']:.4f} "
                f"per_class={teacher_test_metrics['per_class_f1']}"
            )
        test_py_preds = [
            label_to_id[p] if (p := predict_sentence_python(str(r["text"]), model, xor_filter=xor_filter)) is not None else num_classes
            for r in test_rows
        ]
        test_metrics = compute_multiclass_metrics([int(r["label_id"]) for r in test_rows], test_py_preds, metric_label_names)
        print(
            f"[test] Python-sim: acc={test_metrics['accuracy']:.4f} "
            f"macro_f1={test_metrics['macro_f1']:.4f} "
            f"per_class={test_metrics['per_class_f1']}"
        )

    probe_fps = [
        (s, p)
        for s in NEUTRAL_PROSE_PROBES
        if (p := predict_sentence_python(s, model, xor_filter=xor_filter)) is not None
    ]
    print(f"[probes] Neutral prose FP: {len(probe_fps)}/{len(NEUTRAL_PROSE_PROBES)}")
    for sent, pred in probe_fps:
        print(f"  FP: {pred} <- {sent}")

    elapsed = round(time.perf_counter() - t0, 2)
    report: Dict[str, Any] = {
        "model_path": str(args.out),
        "model_bytes": args.out.stat().st_size,
        "dataset": dataset_name,
        "quarantine": q_stats,
        "xor_keys": len(lexicon),
        "xor_attempt": xor_filter.attempt_used,
        "xor_oov_fp_rate": round(oov_fp, 6),
        "best_config": {k: v for k, v in best_cfg.items() if k not in ("lexicon", "vote_map", "code_to_vote", "code_names")},
        "val_python_sim": val_metrics,
        "test_teacher": teacher_test_metrics,
        "test_python_sim": test_metrics,
        "neutral_probe_fp": len(probe_fps),
        "neutral_probe_total": len(NEUTRAL_PROSE_PROBES),
        "wall_seconds": elapsed,
    }
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Total wall time: {elapsed:.2f}s")
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distill a generic K-class GLiNER2.5 classifier into a GlimpseSans XOR model.")
    parser.add_argument("--dataset", type=str, default="go_emotions")
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--val-jsonl", type=Path, default=None)
    parser.add_argument("--test-jsonl", type=Path, default=None)
    parser.add_argument("--classes", type=str, default=None)
    parser.add_argument("--neutral-label", type=str, default="neutral")
    parser.add_argument("--text-field", type=str, default="text")
    parser.add_argument("--label-field", type=str, default="label")
    parser.add_argument("--font-name", type=str, default="Glimpse Sans Emotions")
    parser.add_argument("--ps-name", type=str, default=None)
    parser.add_argument("--palette-prefix", type=str, default=None)
    parser.add_argument("--embed-css", type=str, default=None)
    parser.add_argument("--class-palettes", type=Path, default=None)
    parser.add_argument("--teacher-checkpoint", type=str, default=DEFAULT_TEACHER_CHECKPOINT)
    parser.add_argument("--teacher-task-key", type=str, default=None)
    parser.add_argument("--max-train-teacher", type=int, default=DEFAULT_MAX_TRAIN_TEACHER)
    parser.add_argument("--alpha-kd", type=float, default=0.25)
    parser.add_argument("--no-teacher", action="store_true")
    parser.add_argument("--force-teacher", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL_OUT)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--negators", type=str, default=",".join(DEFAULT_NEGATORS))
    parser.add_argument("--neg-window", type=int, default=DEFAULT_NEG_WINDOW)
    parser.add_argument("--negation-map", type=str, default=None)
    parser.add_argument("--clamp-max", type=int, default=DEFAULT_CLAMP_MAX)
    parser.add_argument("--pool-passes", type=int, default=DEFAULT_POOL_PASSES)
    parser.add_argument("--min-df", type=int, default=3)
    parser.add_argument("--max-lexicon", type=int, default=DEFAULT_MAX_LEXICON)
    parser.add_argument("--acc-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    distill_classify(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
