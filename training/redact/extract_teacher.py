from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger("redact_extract_teacher")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.prepare_datasets import norm_sha256
from training.redact.prepare_datasets import (
    DEFAULT_DATA_DIR,
    merge_adjacent_person_spans,
)

TEACHER_MODEL = "fastino/gliner2-privacy-filter-PII-multi"

TEACHER_LABEL_TO_CLASS: Dict[str, str] = {
    "person": "PERSON",
    "first name": "PERSON",
    "last name": "PERSON",
    "email": "CONTACT",
    "phone number": "CONTACT",
    "fax number": "CONTACT",
    "street address": "CONTACT",
    "ip address": "CONTACT",
    "mac address": "CONTACT",
    "ssn": "GOV-ID",
    "tax id": "GOV-ID",
    "national id": "GOV-ID",
    "passport number": "GOV-ID",
    "driver license": "GOV-ID",
    "license plate": "GOV-ID",
    "vin": "GOV-ID",
    "credit card number": "FIN-PAY",
    "bank account number": "FIN-PAY",
    "bank routing number": "FIN-PAY",
    "iban": "FIN-PAY",
    "swift bic": "FIN-PAY",
    "cvv": "FIN-PAY",
    "pin": "FIN-PAY",
    "date of birth": "MEDICAL",
    "medical record number": "MEDICAL",
    "health plan beneficiary number": "MEDICAL",
    "biometric identifier": "MEDICAL",
    "password": "SECRET",
    "api key": "SECRET",
    "access token": "SECRET",
    "http cookie": "SECRET",
    "device identifier": "SECRET",
}
TEACHER_LABELS: Tuple[str, ...] = tuple(TEACHER_LABEL_TO_CLASS.keys())

SPLIT_CONFIG: Dict[str, Tuple[str, str, bool]] = {
    "nemotron": ("eval_nemotron.jsonl.gz", "teacher_eval_nemotron.jsonl.gz", True),
    "gretel": ("eval_gretel.jsonl.gz", "teacher_eval_gretel.jsonl.gz", True),
    "train": ("train.jsonl.gz", "teacher_train.jsonl.gz", False),
}


def parse_splits(splits_arg: str) -> List[str]:
    selected: List[str] = []
    seen: Set[str] = set()
    for raw in splits_arg.split(","):
        name = raw.strip()
        if not name:
            continue
        if name not in SPLIT_CONFIG:
            raise ValueError(f"Unknown split {name!r}; expected one of {sorted(SPLIT_CONFIG)}")
        if name not in seen:
            seen.add(name)
            selected.append(name)
    if not selected:
        raise ValueError("No splits selected.")
    return selected


def load_teacher(checkpoint: str = TEACHER_MODEL):
    from gliner2 import GLiNER2

    logger.info("Loading teacher %r on cpu", checkpoint)
    t0 = time.perf_counter()
    model = GLiNER2.from_pretrained(checkpoint)
    model = model.to("cpu").eval()
    logger.info("Loaded teacher in %.2fs", time.perf_counter() - t0)
    return model


def _nms_highest_confidence(spans: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ordered = sorted(
        spans,
        key=lambda sp: (
            -float(sp["score"]),
            -(sp["end"] - sp["start"]),
            sp["start"],
            sp["end"],
            sp["label"],
        ),
    )
    kept: List[Dict[str, Any]] = []
    for sp in ordered:
        s, e = sp["start"], sp["end"]
        if any(s < k["end"] and k["start"] < e for k in kept):
            continue
        kept.append(sp)
    kept.sort(key=lambda sp: (sp["start"], sp["end"], sp["label"]))
    return kept


def map_teacher_entities(
    text: str,
    raw_result: Dict[str, Any],
) -> List[Dict[str, Any]]:
    entities_map = raw_result.get("entities", {})
    raw_spans: List[Dict[str, Any]] = []
    text_len = len(text)

    for raw_label, items in entities_map.items():
        mapped = TEACHER_LABEL_TO_CLASS.get(raw_label)
        if mapped is None:
            continue
        for item in items:
            st = int(item["start"])
            en = int(item["end"])
            if not (0 <= st < en <= text_len):
                continue
            while st < en and text[st].isspace():
                st += 1
            while en > st and text[en - 1].isspace():
                en -= 1
            if en <= st:
                continue
            raw_spans.append({
                "start": st,
                "end": en,
                "label": mapped,
                "text": text[st:en],
                "score": round(float(item["confidence"]), 4),
            })

    if not raw_spans:
        return []
    resolved = _nms_highest_confidence(raw_spans)
    merged = merge_adjacent_person_spans(text, resolved)
    return _nms_highest_confidence(merged)


def load_input_rows(path: Path, limit: int) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Input dataset not found: {path}")
    rows: List[Dict[str, str]] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            text = obj["text"]
            rows.append({
                "id": str(obj.get("id", f"{path.stem}_{line_no}")),
                "sha256": str(obj.get("sha256") or norm_sha256(text)),
                "text": text,
            })
            if len(rows) >= limit:
                break
    return rows


def load_completed_ids(output_path: Path) -> Set[str]:
    if not output_path.exists():
        return set()
    valid_rows: List[str] = []
    done_ids: Set[str] = set()
    corrupted = False
    try:
        with gzip.open(output_path, "rt", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                rec_id = obj.get("id")
                if rec_id is None:
                    corrupted = True
                    break
                done_ids.add(str(rec_id))
                valid_rows.append(stripped)
    except (EOFError, OSError, json.JSONDecodeError):
        corrupted = True
        logger.warning("Recovering partial gzip cache %s (%d valid rows)", output_path, len(valid_rows))

    if corrupted:
        tmp_path = output_path.with_suffix(".tmp.gz")
        with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
            for raw in valid_rows:
                f.write(raw + "\n")
        os.replace(tmp_path, output_path)
    return done_ids


def extract_split(
    model,
    split_name: str,
    input_path: Path,
    output_path: Path,
    *,
    limit: int,
    batch_size: int = 16,
    threshold: float = 0.45,
    force: bool = False,
) -> Dict[str, Any]:
    rows = load_input_rows(input_path, limit)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if force and output_path.exists():
        output_path.unlink()

    completed = set() if force else load_completed_ids(output_path)
    pending = [r for r in rows if r["id"] not in completed]
    logger.info(
        "[%s] total=%d, already_done=%d, pending=%d, batch_size=%d, threshold=%.2f",
        split_name,
        len(rows),
        len(completed),
        len(pending),
        batch_size,
        threshold,
    )

    t0 = time.perf_counter()
    processed = 0
    total_spans = 0
    labels = list(TEACHER_LABELS)

    for b_start in range(0, len(pending), batch_size):
        batch = pending[b_start : b_start + batch_size]
        texts = [r["text"] for r in batch]
        raw_results = model.batch_extract_entities(
            texts,
            labels,
            batch_size=len(texts),
            threshold=threshold,
            include_confidence=True,
            include_spans=True,
        )
        out_lines: List[str] = []
        for rec, raw in zip(batch, raw_results):
            spans = map_teacher_entities(rec["text"], raw)
            total_spans += len(spans)
            payload = {
                "id": rec["id"],
                "sha256": rec["sha256"],
                "spans": spans,
            }
            out_lines.append(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))

        with gzip.open(output_path, "at", encoding="utf-8") as fout:
            for line in out_lines:
                fout.write(line + "\n")

        processed += len(batch)
        if processed % (batch_size * 10) == 0 or processed == len(pending):
            elapsed = max(time.perf_counter() - t0, 1e-6)
            logger.info(
                "[%s] %d/%d (%.1f texts/sec, spans=%d)",
                split_name,
                processed,
                len(pending),
                processed / elapsed,
                total_spans,
            )

    elapsed = max(time.perf_counter() - t0, 1e-6)
    return {
        "split": split_name,
        "output_path": str(output_path),
        "total_rows": len(rows),
        "skipped": len(completed),
        "processed": processed,
        "spans": total_spans,
        "elapsed_sec": round(elapsed, 3),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract GLiNER2 privacy teacher spans into .jsonl.gz caches."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--splits", type=str, default="nemotron,gretel,train")
    parser.add_argument("--max-eval", type=int, default=2000)
    parser.add_argument("--max-train", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_arg_parser().parse_args(argv)
    splits = parse_splits(args.splits)
    model = load_teacher(TEACHER_MODEL)

    summaries: List[Dict[str, Any]] = []
    for name in splits:
        in_file, out_file, is_eval = SPLIT_CONFIG[name]
        limit = args.max_eval if is_eval else args.max_train
        summary = extract_split(
            model,
            name,
            args.data_dir / in_file,
            args.data_dir / out_file,
            limit=limit,
            batch_size=args.batch_size,
            threshold=args.threshold,
            force=args.force,
        )
        summaries.append(summary)
    logger.info("Finished teacher extraction: %s", json.dumps(summaries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
