from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

logger = logging.getLogger("extract_teacher")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.prepare_datasets import norm_sha256

DEFAULT_CHECKPOINT = "fastino/gliner2.5-base-v1"
DEFAULT_DATA_DIR = REPO_ROOT / "training" / "data"

POSITIVE_ENTITIES: Dict[str, str] = {
    "person": "Proper name of a specific individual person (exclude pronouns and generic nouns)",
    "organization": "Proper name of a specific organization, company, institution, political party, or sports club",
    "location": "Proper name of a specific city, country, state, province, or geographic place",
    "product": "Proper brand or model name of a commercial product, software, vehicle, or device",
}
NEGATIVE_ENTITIES: Dict[str, str] = {
    "building": "Named physical building, hospital, airport, stadium, bridge, museum, hotel, or theater",
    "event": "Named historical event, war, battle, sports tournament, championship, festival, or award ceremony",
    "artwork": "Named creative work, movie, film, song, album, book, novel, painting, or TV show title",
    "language": "Named human language, nationality, or demonym adjective such as English, French, German, or Syrian",
}
CONTRASTIVE_SCHEMA: Dict[str, str] = {
    **POSITIVE_ENTITIES,
    **NEGATIVE_ENTITIES,
}
ENTITY_MAP: Dict[str, str] = {
    "person": "PER",
    "organization": "ORG",
    "location": "LOC",
    "product": "PROD",
}
CLASSES: Tuple[str, ...] = ("PER", "ORG", "LOC", "PROD")
CLASS_TO_IDX: Dict[str, int] = {label: idx for idx, label in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
NEGATIVE_KEYS: Tuple[str, ...] = ("building", "event", "artwork", "language")
AFFIX_CLASSES: Tuple[str, ...] = (*CLASSES, "NEG_DISTRACTOR")

SPLIT_INPUT_FILES: Dict[str, str] = {
    "eval_conll": "eval_conll.jsonl",
    "eval_fewnerd": "eval_fewnerd.jsonl",
    "eval_wikineural": "eval_wikineural.jsonl",
    "eval_wnut17": "eval_wnut17.jsonl",
    "dev": "dev.jsonl",
    "train": "train.jsonl",
}
SPLIT_GROUPS: Dict[str, List[str]] = {
    "eval": ["eval_conll", "eval_fewnerd", "eval_wikineural", "eval_wnut17"],
    "dev": ["dev"],
    "train": ["train"],
    "all": list(SPLIT_INPUT_FILES.keys()),
}

AFFIX_LENGTHS: Tuple[int, ...] = (2, 3, 4, 5)
MIN_AFFIX_COUNT = 15
SPLIT_DELTA_EPS = 1e-4
SPLIT_DELTA_CLIP = 12.0
EDGE_PUNCT = "\"'`()[]{}<>.,;:!?-–—/\\|*~"
DEFAULT_DECODE_THRESHOLD = 0.50
DEFAULT_CAND_THRESHOLD = 0.10
DEFAULT_BATCH_SIZE = 32
DEFAULT_CHECKPOINT_EVERY = 1000


def resolve_device(requested: str = "auto") -> torch.device:
    req = requested.lower().strip()
    if req == "auto":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if req == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            logger.warning("MPS unavailable; falling back to CPU.")
            return torch.device("cpu")
        return torch.device("mps")
    if req == "cuda":
        if not torch.cuda.is_available():
            logger.warning("CUDA unavailable; falling back to CPU.")
            return torch.device("cpu")
        return torch.device("cuda")
    return torch.device(req)


def parse_splits(splits_arg: str) -> List[str]:
    selected: List[str] = []
    seen: Set[str] = set()
    for raw in splits_arg.split(","):
        token = raw.strip()
        if not token:
            continue
        if token in SPLIT_GROUPS:
            names = SPLIT_GROUPS[token]
        elif token in SPLIT_INPUT_FILES:
            names = [token]
        else:
            valid = sorted(set(SPLIT_GROUPS) | set(SPLIT_INPUT_FILES))
            raise ValueError(f"Unknown split {token!r}. Valid options: {valid}")
        for name in names:
            if name not in seen:
                seen.add(name)
                selected.append(name)
    if not selected:
        raise ValueError("No splits selected.")
    return selected


def load_teacher(checkpoint: str, device: torch.device):
    from gliner2 import AutoExtractor
    from gliner2.models.boundary.engine import BoundaryExtractor

    logger.info("Loading teacher %r on device=%s", checkpoint, device)
    t0 = time.perf_counter()
    model = AutoExtractor.from_pretrained(checkpoint, map_location=str(device))
    model = model.float().to(device).eval()
    model.processor.change_mode(is_training=False)
    if not isinstance(model, BoundaryExtractor):
        raise TypeError(f"Expected BoundaryExtractor, got {type(model).__name__}")
    logger.info(
        "Loaded %s in %.2fs (pair_temp=%.4f, adaptive_thr=%s, abstention_thr=%.4f, pool=%s)",
        type(model).__name__,
        time.perf_counter() - t0,
        float(model.boundary_settings.pair_temperature),
        bool(model.boundary_settings.adaptive_threshold),
        float(model.boundary_settings.abstention_threshold),
        str(model.boundary_settings.candidate_pool),
    )
    return model


def _build_schema_dict_and_overlap(model) -> Tuple[Dict[str, Any], str]:
    schema_dicts, metadata_list = model._build_schema_dicts_and_metadata(
        [model.create_schema().entities(CONTRASTIVE_SCHEMA)]
    )
    overlap_policy = model._resolved_overlap_policy(
        metadata_list[0].get("_overlap_policy")
    )
    return schema_dicts[0], overlap_policy


class AffixStatsAccumulator:
    def __init__(
        self,
        hidden_size: int = 768,
        lengths: Tuple[int, ...] = AFFIX_LENGTHS,
        min_count: int = MIN_AFFIX_COUNT,
        classes: Sequence[str] = AFFIX_CLASSES,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.lengths = tuple(lengths)
        self.min_count = int(min_count)
        self.classes = tuple(classes)
        self.num_classes = len(self.classes)
        self.counts: Dict[str, int] = {}
        self.emb_sums: Dict[str, np.ndarray] = {}
        self.prob_sums: Dict[str, np.ndarray] = {}

    def update_sentence(
        self,
        text: str,
        words: Sequence[Sequence[int]],
        p_span_with_neg: np.ndarray,
        word_states: np.ndarray,
    ) -> None:
        if word_states.shape[0] == 0:
            return
        if word_states.shape[1] != self.hidden_size:
            raise ValueError(f"Expected hidden_size={self.hidden_size}, got {word_states.shape[1]}")
        emb_sums = self.emb_sums
        prob_sums = self.prob_sums
        counts = self.counts
        lengths = self.lengths

        for w, (cs, ce) in enumerate(words):
            clean = text[cs:ce].strip(EDGE_PUNCT)
            if len(clean) < 2 or not clean[0].isupper():
                continue
            if not any(ch.isalpha() for ch in clean):
                continue
            low = clean.lower()
            vec = word_states[w].astype(np.float64, copy=False)
            probs = p_span_with_neg[w].astype(np.float64, copy=False)
            n = len(low)
            for k in lengths:
                if n < k:
                    continue
                for key in (f"suf:{low[-k:]}", f"pre:{low[:k]}"):
                    prev = counts.get(key)
                    if prev is None:
                        counts[key] = 1
                        emb_sums[key] = vec.copy()
                        prob_sums[key] = probs.copy()
                    else:
                        counts[key] = prev + 1
                        emb_sums[key] += vec
                        prob_sums[key] += probs

    def save_partial(self, path: Path) -> None:
        keys = sorted(self.counts.keys())
        if not keys:
            return
        tmp = path.with_suffix(path.suffix + ".tmp.npz")
        np.savez(
            tmp,
            keys=np.asarray(keys, dtype=str),
            counts=np.asarray([self.counts[k] for k in keys], dtype=np.int64),
            emb_sums=np.stack([self.emb_sums[k] for k in keys], axis=0),
            prob_sums=np.stack([self.prob_sums[k] for k in keys], axis=0),
            hidden_size=np.asarray([self.hidden_size], dtype=np.int64),
        )
        os.replace(tmp, path)

    def load_partial(self, path: Path) -> int:
        if not path.exists():
            return 0
        data = np.load(path, allow_pickle=False)
        keys = data["keys"]
        counts = data["counts"]
        emb_sums = data["emb_sums"]
        prob_sums = data["prob_sums"]
        for idx in range(len(keys)):
            key = str(keys[idx])
            self.counts[key] = int(counts[idx])
            self.emb_sums[key] = emb_sums[idx].astype(np.float64, copy=True)
            self.prob_sums[key] = prob_sums[idx].astype(np.float64, copy=True)
        return len(keys)

    def save_final(self, path: Path) -> Dict[str, int]:
        kept_keys = sorted(k for k, c in self.counts.items() if c >= self.min_count)
        path.parent.mkdir(parents=True, exist_ok=True)
        if kept_keys:
            kinds = np.asarray(
                ["suffix" if k.startswith("suf:") else "prefix" for k in kept_keys],
                dtype=str,
            )
            affixes = np.asarray([k.split(":", 1)[1] for k in kept_keys], dtype=str)
            lengths = np.asarray([len(a) for a in affixes], dtype=np.int32)
            counts = np.asarray([self.counts[k] for k in kept_keys], dtype=np.int64)
            emb_mean = np.stack(
                [self.emb_sums[k] / self.counts[k] for k in kept_keys], axis=0
            ).astype(np.float32)
            prob_mean = np.stack(
                [self.prob_sums[k] / self.counts[k] for k in kept_keys], axis=0
            ).astype(np.float32)
        else:
            kinds = np.asarray([], dtype=str)
            affixes = np.asarray([], dtype=str)
            lengths = np.asarray([], dtype=np.int32)
            counts = np.asarray([], dtype=np.int64)
            emb_mean = np.zeros((0, self.hidden_size), dtype=np.float32)
            prob_mean = np.zeros((0, self.num_classes), dtype=np.float32)

        tmp = path.with_suffix(path.suffix + ".tmp.npz")
        np.savez_compressed(
            tmp,
            keys=np.asarray(kept_keys, dtype=str),
            kinds=kinds,
            affixes=affixes,
            lengths=lengths,
            counts=counts,
            emb_mean=emb_mean,
            prob_mean=prob_mean,
            classes=np.asarray(self.classes, dtype=str),
            min_count=np.asarray([self.min_count], dtype=np.int64),
            hidden_size=np.asarray([self.hidden_size], dtype=np.int64),
        )
        os.replace(tmp, path)
        return {
            "total_unique_affixes": len(self.counts),
            "kept_affixes": len(kept_keys),
            "suffixes_kept": int(sum(1 for k in kept_keys if k.startswith("suf:"))),
            "prefixes_kept": int(sum(1 for k in kept_keys if k.startswith("pre:"))),
        }


def _assert_finite(name: str, tensor: torch.Tensor) -> None:
    if not bool(torch.isfinite(tensor).all().item()):
        n_nan = int(torch.isnan(tensor).sum().item())
        n_inf = int(torch.isinf(tensor).sum().item())
        raise FloatingPointError(
            f"Non-finite values in {name}: shape={tuple(tensor.shape)}, nan={n_nan}, inf={n_inf}"
        )


def _query_map_for_sample(specs: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    for qid, spec in enumerate(specs):
        if spec.get("task_type") != "entities":
            continue
        field_name = spec.get("field_name", "")
        if field_name in ENTITY_MAP:
            mapping[ENTITY_MAP[field_name]] = qid
    return mapping


def _negative_query_map_for_sample(specs: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    for qid, spec in enumerate(specs):
        if spec.get("task_type") != "entities":
            continue
        field_name = spec.get("field_name", "")
        if field_name in NEGATIVE_KEYS:
            mapping[field_name] = qid
    return mapping


def extract_batch_whitebox(
    model,
    texts: Sequence[str],
    schema_dict: Dict[str, Any],
    overlap_policy: str,
    *,
    threshold: float = DEFAULT_DECODE_THRESHOLD,
    cand_threshold: float = DEFAULT_CAND_THRESHOLD,
    max_len: Optional[int] = None,
    collect_text_states: bool = False,
    check_finite: bool = True,
) -> Tuple[List[Dict[str, Any]], Optional[List[np.ndarray]]]:
    from gliner2.inference.candidate_decoder import token_boundaries_to_character_offsets
    from gliner2.models.boundary.engine import _resolve_spans
    from gliner2.models.boundary.model import BoundaryHead, _group_scored_candidates

    if not texts:
        return [], ([] if collect_text_states else None)

    device = next(model.parameters()).device
    dataset = [(t, schema_dict) for t in texts]
    batch = model.processor.collate_fn_inference(
        dataset, max_len=max_len, architecture=model.architecture
    )
    batch = batch.to(device)

    with torch.inference_mode():
        core = model._encode_core(batch)
        text_states = core["text_states"]
        text_mask = core["text_mask"]
        query_states = core["query_states"]
        query_mask = core["query_mask"]

        if query_states.shape[1] == 0:
            raise RuntimeError("Schema produced zero queries in _encode_core.")

        intermediates: Dict[str, Any] = {}
        if isinstance(model.boundary_head, BoundaryHead):
            out = model.boundary_head(
                text_states,
                text_mask,
                query_states,
                query_mask,
                return_candidates=True,
                need_candidate_states=False,
                intermediates_out=intermediates,
            )
            marginals = intermediates["marginals"]
        else:
            out = model.boundary_head(
                text_states,
                text_mask,
                query_states,
                query_mask,
                return_candidates=True,
            )
            marginals = out

        candidates = out.candidates
        start_logits = marginals.start_logits
        inside_logits = marginals.inside_logits
        pair_logits = candidates.pair_logits

        if check_finite:
            _assert_finite("text_states", text_states)
            _assert_finite("start_logits", start_logits)
            _assert_finite("inside_logits", inside_logits)
            _assert_finite("pair_logits", pair_logits)

        pair_temp = float(model.boundary_settings.pair_temperature)
        probs = torch.sigmoid(pair_logits / pair_temp)

        grouped_candidates = _group_scored_candidates(
            candidates,
            threshold=float(threshold),
            probabilities=probs,
            count_log_rates=out.count_log_rates,
            adaptive_threshold=bool(model.boundary_settings.adaptive_threshold),
        )
        null_probs_cpu = (
            torch.sigmoid(out.null_logits).float().cpu()
            if out.null_logits is not None
            else None
        )
        abstention_thr = float(model.boundary_settings.abstention_threshold)

        start_logits_cpu = start_logits.float().cpu().numpy()
        inside_logits_cpu = inside_logits.float().cpu().numpy()
        cand_indices_cpu = candidates.indices.long().cpu().numpy()
        cand_probs_cpu = probs.float().cpu().numpy()
        cand_valid_cpu = (
            candidates.valid_mask & candidates.query_mask.unsqueeze(-1)
        ).bool().cpu().numpy()
        text_states_cpu = (
            text_states.float().cpu().numpy() if collect_text_states else None
        )

    results: List[Dict[str, Any]] = []
    states_out: Optional[List[np.ndarray]] = [] if collect_text_states else None

    for i in range(len(texts)):
        text = batch.original_texts[i]
        start_map = batch.start_mappings[i]
        end_map = batch.end_mappings[i]
        offset = int(core["word_offsets"][i])
        text_len = len(start_map)
        specs = core["ext_specs"][i]
        qmap = _query_map_for_sample(specs)
        neg_qmap = _negative_query_map_for_sample(specs)

        keep_word_idx = [w for w in range(text_len) if int(start_map[w]) < int(end_map[w])]
        words: List[List[int]] = [[int(start_map[w]), int(end_map[w])] for w in keep_word_idx]

        if not keep_word_idx:
            results.append({
                "words": [],
                "spans": [],
                "cand_spans": [],
                "p_span": [],
                "p_neg": [],
                "neg_spans": [],
                "split_delta": [],
            })
            if states_out is not None:
                states_out.append(np.zeros((0, text_states_cpu.shape[-1]), dtype=np.float32))
            continue

        decoded_spans: List[Dict[str, Any]] = []
        for label in CLASSES:
            qid = qmap.get(label)
            if qid is None:
                continue
            abstained = null_probs_cpu is not None and float(null_probs_cpu[i, qid]) > abstention_thr
            scored = [] if abstained or qid >= len(grouped_candidates[i]) else grouped_candidates[i][qid]
            seen_keys: Set[Tuple[str, int, int]] = set()
            for prob, tok_s, tok_e in _resolve_spans(scored, overlap_policy):
                ws, we = tok_s - offset, tok_e - offset
                if not (0 <= ws < we <= text_len):
                    continue
                cs, ce = token_boundaries_to_character_offsets(ws, we, start_map, end_map)
                surface = text[cs:ce].strip()
                if not surface:
                    continue
                dedup_key = (surface.lower(), cs, ce)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                decoded_spans.append({
                    "start": int(cs),
                    "end": int(ce),
                    "label": label,
                    "confidence": round(float(prob), 4),
                    "text": surface,
                })
        decoded_spans.sort(key=lambda sp: (sp["start"], sp["end"], CLASS_TO_IDX[sp["label"]]))

        p_span = np.zeros((text_len, NUM_CLASSES), dtype=np.float32)
        p_start = np.zeros((text_len, NUM_CLASSES), dtype=np.float32)
        p_cont = np.zeros((text_len, NUM_CLASSES), dtype=np.float32)
        raw_diff = np.zeros((text_len, NUM_CLASSES), dtype=np.float32)
        cand_spans: List[List[Any]] = []

        for cls_idx, label in enumerate(CLASSES):
            qid = qmap.get(label)
            if qid is None:
                continue
            s_log = start_logits_cpu[i, qid, offset : offset + text_len]
            in_log = inside_logits_cpu[i, qid, offset : offset + text_len]
            raw_diff[:, cls_idx] = s_log - in_log

            for k in np.flatnonzero(cand_valid_cpu[i, qid]):
                tok_s = int(cand_indices_cpu[i, qid, k, 0])
                tok_e = int(cand_indices_cpu[i, qid, k, 1])
                prob = float(cand_probs_cpu[i, qid, k])
                ws, we = tok_s - offset, tok_e - offset
                ws_c, we_c = max(ws, 0), min(we, text_len)
                if we_c <= ws_c:
                    continue
                np.maximum(p_span[ws_c:we_c, cls_idx], prob, out=p_span[ws_c:we_c, cls_idx])
                if 0 <= ws < text_len and prob > p_start[ws, cls_idx]:
                    p_start[ws, cls_idx] = prob
                ws_cont = max(ws + 1, 0)
                if ws_cont < we_c:
                    np.maximum(p_cont[ws_cont:we_c, cls_idx], prob, out=p_cont[ws_cont:we_c, cls_idx])
                if prob >= cand_threshold and 0 <= ws < we <= text_len:
                    cs, ce = token_boundaries_to_character_offsets(ws, we, start_map, end_map)
                    cand_spans.append([int(cs), int(ce), cls_idx, round(prob, 3)])

        cand_spans.sort(key=lambda item: (-item[3], item[0], item[1], item[2]))
        pair_log_odds = np.log((p_start + SPLIT_DELTA_EPS) / (p_cont + SPLIT_DELTA_EPS))
        split_delta = np.clip(raw_diff + pair_log_odds, -SPLIT_DELTA_CLIP, SPLIT_DELTA_CLIP).astype(np.float32)

        p_neg = np.zeros((text_len,), dtype=np.float32)
        neg_spans: List[Dict[str, Any]] = []
        for neg_label in NEGATIVE_KEYS:
            qid = neg_qmap.get(neg_label)
            if qid is None:
                continue
            for k in np.flatnonzero(cand_valid_cpu[i, qid]):
                tok_s = int(cand_indices_cpu[i, qid, k, 0])
                tok_e = int(cand_indices_cpu[i, qid, k, 1])
                prob = float(cand_probs_cpu[i, qid, k])
                ws_c, we_c = max(tok_s - offset, 0), min(tok_e - offset, text_len)
                if we_c > ws_c:
                    np.maximum(p_neg[ws_c:we_c], prob, out=p_neg[ws_c:we_c])
            abstained = null_probs_cpu is not None and float(null_probs_cpu[i, qid]) > abstention_thr
            scored = [] if abstained or qid >= len(grouped_candidates[i]) else grouped_candidates[i][qid]
            seen_neg: Set[Tuple[str, int, int]] = set()
            for prob, tok_s, tok_e in _resolve_spans(scored, overlap_policy):
                ws, we = tok_s - offset, tok_e - offset
                if not (0 <= ws < we <= text_len):
                    continue
                cs, ce = token_boundaries_to_character_offsets(ws, we, start_map, end_map)
                surface = text[cs:ce].strip()
                if not surface:
                    continue
                dedup_key = (surface.lower(), cs, ce)
                if dedup_key in seen_neg:
                    continue
                seen_neg.add(dedup_key)
                neg_spans.append({
                    "start": int(cs),
                    "end": int(ce),
                    "label": neg_label,
                    "confidence": round(float(prob), 4),
                    "text": surface,
                })
        neg_spans.sort(key=lambda sp: (sp["start"], sp["end"], sp["label"]))

        idx_arr = np.asarray(keep_word_idx, dtype=np.int64)
        p_span_damped = p_span * (1.0 - p_neg[:, None])
        results.append({
            "words": words,
            "spans": decoded_spans,
            "cand_spans": cand_spans,
            "p_span": np.round(p_span_damped[idx_arr].astype(np.float64), 3).tolist(),
            "p_neg": np.round(p_neg[idx_arr].astype(np.float64), 3).tolist(),
            "neg_spans": neg_spans,
            "split_delta": np.round(split_delta[idx_arr].astype(np.float64), 2).tolist(),
        })
        if states_out is not None:
            states_out.append(text_states_cpu[i, offset + idx_arr])

    return results, states_out


def load_input_records(
    path: Path,
    max_samples: Optional[int] = None,
    *,
    kd_subset_only: bool = False,
) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Input split not found: {path}")
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if kd_subset_only and obj.get("kd_subset", False) is not True:
                continue
            text = obj["text"]
            rec_id = str(obj.get("id", f"{path.stem}_{line_no}"))
            sha = str(obj.get("sha256") or norm_sha256(text))
            records.append({"id": rec_id, "sha256": sha, "text": text})
            if max_samples is not None and len(records) >= max_samples:
                break
    return records


def load_completed_ids(output_path: Path) -> Tuple[Set[str], int]:
    if not output_path.exists():
        return set(), 0
    done: Set[str] = set()
    valid_end = 0
    bad_tail = False
    with output_path.open("rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            stripped = line.strip()
            if not stripped:
                valid_end = f.tell()
                continue
            try:
                obj = json.loads(stripped.decode("utf-8"))
                rec_id = obj.get("id")
                if rec_id is None:
                    bad_tail = True
                    f.seek(pos)
                    break
                done.add(str(rec_id))
                valid_end = f.tell()
            except Exception:
                bad_tail = True
                logger.warning("Truncated trailing line in %s at byte %d; truncating.", output_path, pos)
                break
    if bad_tail:
        with output_path.open("r+b") as f:
            f.truncate(valid_end)
    return done, len(done)


def extract_split(
    model,
    schema_dict: Dict[str, Any],
    overlap_policy: str,
    split_name: str,
    input_path: Path,
    output_path: Path,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    threshold: float = DEFAULT_DECODE_THRESHOLD,
    cand_threshold: float = DEFAULT_CAND_THRESHOLD,
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY,
    max_samples: Optional[int] = None,
    max_len: Optional[int] = None,
    rescore: bool = False,
    affix_path: Optional[Path] = None,
    min_affix_count: int = MIN_AFFIX_COUNT,
    kd_subset_only: bool = False,
) -> Dict[str, Any]:
    records = load_input_records(
        input_path, max_samples=max_samples, kd_subset_only=kd_subset_only
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    is_train = affix_path is not None and split_name == "train"
    partial_affix_path = affix_path.with_suffix(".partial.npz") if affix_path is not None else None

    if rescore and output_path.exists():
        output_path.unlink()
    if rescore and partial_affix_path is not None and partial_affix_path.exists():
        partial_affix_path.unlink()

    completed_ids, skipped = (set(), 0) if rescore else load_completed_ids(output_path)
    pending = [r for r in records if r["id"] not in completed_ids]

    logger.info(
        "[%s] total=%d, already_done=%d, pending=%d, batch_size=%d, kd_subset_only=%s",
        split_name, len(records), skipped, len(pending), batch_size, kd_subset_only,
    )

    affix_acc: Optional[AffixStatsAccumulator] = None
    if is_train:
        hidden_size = int(getattr(model, "hidden_size", 768))
        affix_acc = AffixStatsAccumulator(
            hidden_size=hidden_size,
            min_count=min_affix_count,
            classes=AFFIX_CLASSES,
        )
        if not rescore and partial_affix_path is not None and partial_affix_path.exists():
            restored = affix_acc.load_partial(partial_affix_path)
            logger.info("[%s] Restored %d partial affix keys", split_name, restored)

    t_start = time.perf_counter()
    processed = 0
    total_spans = 0
    mode = "w" if rescore or not output_path.exists() else "a"

    if pending:
        with output_path.open(mode, encoding="utf-8") as fout:
            for chunk_start in range(0, len(pending), checkpoint_every):
                chunk = pending[chunk_start : chunk_start + checkpoint_every]
                indexed = sorted(enumerate(chunk), key=lambda pair: (len(pair[1]["text"]), pair[0]))
                chunk_out: List[Optional[Dict[str, Any]]] = [None] * len(chunk)

                for b_start in range(0, len(indexed), batch_size):
                    sub = indexed[b_start : b_start + batch_size]
                    sub_texts = [item["text"] for _, item in sub]
                    extracted, states_list = extract_batch_whitebox(
                        model,
                        sub_texts,
                        schema_dict,
                        overlap_policy,
                        threshold=threshold,
                        cand_threshold=cand_threshold,
                        max_len=max_len,
                        collect_text_states=is_train,
                        check_finite=True,
                    )
                    for local_idx, (orig_idx, rec) in enumerate(sub):
                        ex = extracted[local_idx]
                        total_spans += len(ex["spans"])
                        if affix_acc is not None and states_list is not None:
                            if ex["p_span"]:
                                p_arr = np.asarray(ex["p_span"], dtype=np.float32)
                                p_neg_arr = np.asarray(ex["p_neg"], dtype=np.float32)[:, None]
                                p_5d = np.concatenate([p_arr, p_neg_arr], axis=1)
                            else:
                                p_5d = np.zeros((0, affix_acc.num_classes), dtype=np.float32)
                            affix_acc.update_sentence(rec["text"], ex["words"], p_5d, states_list[local_idx])
                        chunk_out[orig_idx] = {
                            "id": rec["id"],
                            "sha256": rec["sha256"],
                            "spans": ex["spans"],
                            "cand_spans": ex["cand_spans"],
                            "words": ex["words"],
                            "p_span": ex["p_span"],
                            "p_neg": ex["p_neg"],
                            "neg_spans": ex["neg_spans"],
                            "split_delta": ex["split_delta"],
                        }

                for row in chunk_out:
                    fout.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                fout.flush()
                os.fsync(fout.fileno())
                if affix_acc is not None and partial_affix_path is not None:
                    affix_acc.save_partial(partial_affix_path)

                processed += len(chunk)
                elapsed = max(time.perf_counter() - t_start, 1e-6)
                logger.info(
                    "[%s] checkpoint %d/%d (%.1f texts/sec, total_spans=%d)",
                    split_name, processed, len(pending), processed / elapsed, total_spans,
                )

    affix_summary: Optional[Dict[str, int]] = None
    if affix_acc is not None and affix_path is not None:
        affix_summary = affix_acc.save_final(affix_path)
        if partial_affix_path is not None and partial_affix_path.exists():
            partial_affix_path.unlink()
        logger.info("[%s] Saved affix prototypes to %s: %s", split_name, affix_path, affix_summary)

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    return {
        "split": split_name,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "total_records": len(records),
        "skipped": skipped,
        "processed": processed,
        "elapsed_sec": round(elapsed, 3),
        "texts_per_sec": round(processed / elapsed, 2) if processed else 0.0,
        "decoded_spans": total_spans,
        "affix_summary": affix_summary,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Contrastive white-box GLiNER2.5 teacher extractor.")
    parser.add_argument("--splits", type=str, default="all")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--rescore", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--threshold", type=float, default=DEFAULT_DECODE_THRESHOLD)
    parser.add_argument("--cand-threshold", type=float, default=DEFAULT_CAND_THRESHOLD)
    parser.add_argument("--checkpoint-every", type=int, default=DEFAULT_CHECKPOINT_EVERY)
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument("--min-affix-count", type=int, default=MIN_AFFIX_COUNT)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_arg_parser().parse_args(argv)
    device = resolve_device(args.device)
    data_dir: Path = args.data_dir
    splits = parse_splits(args.splits)

    model = load_teacher(args.checkpoint, device)
    schema_dict, overlap_policy = _build_schema_dict_and_overlap(model)

    summaries: List[Dict[str, Any]] = []
    for split_name in splits:
        input_path = data_dir / SPLIT_INPUT_FILES[split_name]
        output_path = data_dir / f"teacher_{split_name}.jsonl"
        affix_path = (data_dir / "affix_teacher_stats.npz") if split_name == "train" else None
        summary = extract_split(
            model,
            schema_dict,
            overlap_policy,
            split_name,
            input_path,
            output_path,
            batch_size=args.batch_size,
            threshold=args.threshold,
            cand_threshold=args.cand_threshold,
            checkpoint_every=args.checkpoint_every,
            max_samples=args.max_samples,
            max_len=args.max_len,
            rescore=args.rescore,
            affix_path=affix_path,
            min_affix_count=args.min_affix_count,
            kd_subset_only=(split_name == "train"),
        )
        summaries.append(summary)

    print(json.dumps({"device": str(device), "checkpoint": args.checkpoint, "splits": summaries}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
