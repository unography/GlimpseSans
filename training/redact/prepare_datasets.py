from __future__ import annotations

import argparse
import ast
import contextlib
import gzip
import json
import logging
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger("redact_prepare_datasets")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.prepare_datasets import norm_sha256

CLASSES: Tuple[str, ...] = (
    "PERSON",
    "CONTACT",
    "GOV-ID",
    "FIN-PAY",
    "MEDICAL",
    "SECRET",
)
DEFAULT_DATA_DIR = REPO_ROOT / "training" / "data" / "redact"

RAW_LABEL_TO_CLASS: Dict[str, Optional[str]] = {
    "first_name": "PERSON",
    "last_name": "PERSON",
    "name": "PERSON",
    "full_name": "PERSON",
    "person": "PERSON",
    "email": "CONTACT",
    "phone_number": "CONTACT",
    "fax_number": "CONTACT",
    "street_address": "CONTACT",
    "address": "CONTACT",
    "ipv4": "CONTACT",
    "ipv6": "CONTACT",
    "mac_address": "CONTACT",
    "ssn": "GOV-ID",
    "national_id": "GOV-ID",
    "tax_id": "GOV-ID",
    "passport_number": "GOV-ID",
    "drivers_license_number": "GOV-ID",
    "certificate_license_number": "GOV-ID",
    "license_plate": "GOV-ID",
    "vehicle_identifier": "GOV-ID",
    "credit_debit_card": "FIN-PAY",
    "credit_card_number": "FIN-PAY",
    "account_number": "FIN-PAY",
    "bank_routing_number": "FIN-PAY",
    "iban": "FIN-PAY",
    "swift_bic": "FIN-PAY",
    "cvv": "FIN-PAY",
    "pin": "FIN-PAY",
    "medical_record_number": "MEDICAL",
    "health_plan_beneficiary_number": "MEDICAL",
    "biometric_identifier": "MEDICAL",
    "date_of_birth": "MEDICAL",
    "password": "SECRET",
    "api_key": "SECRET",
    "access_token": "SECRET",
    "secret": "SECRET",
    "http_cookie": "SECRET",
    "recovery_code": "SECRET",
    "device_identifier": "SECRET",
    "company_name": None,
    "date": None,
    "url": None,
    "occupation": None,
    "time": None,
    "state": None,
    "country": None,
    "city": None,
    "county": None,
    "customer_id": None,
    "employee_id": None,
    "postcode": None,
    "coordinate": None,
    "age": None,
    "gender": None,
    "blood_type": None,
    "user_name": None,
    "unique_identifier": None,
    "organization": None,
    "organization_name": None,
    "job_title": None,
    "zip_code": None,
    "postal_code": None,
    "currency": None,
    "money": None,
    "username": None,
    "user_id": None,
    "education_level": None,
    "language": None,
    "race_ethnicity": None,
    "political_view": None,
    "religious_belief": None,
    "sexuality": None,
    "employment_status": None,
    "marital_status": None,
    "salary": None,
    "time_zone": None,
    "domain_name": None,
    "user_agent": None,
}

MIN_LINE_LEN = 15
MAX_LINE_LEN = 420
NEMOTRON_DATASET = "nvidia/Nemotron-PII"
GRETEL_DATASET = "gretelai/gretel-pii-masking-en-v1"

REDACT_NEGATIVE_TRAPS: Tuple[str, ...] = (
    "The release shipped on 2025-08-15 and expires 2026-12-31.",
    "Invoice dated 04/12/2026 for Q2 review.",
    "The conference starts on 2024-11-03 in Berlin.",
    "Our maintenance window runs from 2026-09-01 through 2026-09-04.",
    "Archived logs from 2023-07-19 were moved to cold storage.",
    "The quarterly audit closes on 12/15/2026 at noon UTC.",
    "Transferred 87352916 bytes over port 33578 in 775 ms for $5133.45.",
    "Order #482910 shipped 1200 units from warehouse 513345.",
    "See page 775 and section 2026 for error code 404.",
    "Cluster node processed 4928173 events with 0.02% packet loss.",
    "Measured latency was 14.8 ms across 64 concurrent workers at 1280 Mbps.",
    "Budget forecast allocates $184,920.50 for compute capacity in FY2027.",
    "Build 20260815 produced artifact version 4.12.0 with checksum size 93842.",
    "Deployed PostgreSQL and FastAPI on MacBookPro and iPhone15.",
    "Visit https://dhl.com/tracking?trackingId=12345 for delivery status.",
    "Run Python3 with OpenSSL and WebAssembly inside Chrome.",
    "Read documentation at https://docs.example.org/v2/getting-started.",
    "Upgraded Kubernetes, TypeScript, and Redis without changing schemas.",
    "The GitHub workflow checks PyTorch wheels on Ubuntu24 and macOS15.",
    "Configure GraphQL caching rules inside CloudFront and Terraform.",
    "SwiftFlow Logistics and Chase Bank met with Guernsey Adoption Agency.",
    "Acme Systems Corp opened a regional branch in Madison.",
    "May I march through the park on Tuesday morning?",
    "She ate an apple while reading notes in the harbor.",
    "Northstar Engineering Group sponsored the annual robotics fair.",
    "BlueRiver Partners and Meridian Labs reviewed the public proposal.",
    "Grant the team permission to mark every finished draft before Friday.",
    "Chase down the remaining warnings before tagging the beta milestone.",
    "Every morning the harbor stayed quiet while clouds drifted across the valley.",
    "We carried three wooden crates down the narrow staircase before noon.",
    "The bakery closes early on Sundays whenever rain fills the courtyard.",
    "Bright lanterns lined the stone bridge during the autumn harvest market.",
    "Freshly roasted coffee filled the corner room with a warm aroma.",
    "Three engineers sketched the new caching layout on the glass whiteboard.",
    "Please archive obsolete slide decks after presenting the summary metrics.",
    "Clear skies returned late in the evening after a brisk coastal breeze.",
)

_NON_ALNUM_BOUNDARY_RE = re.compile(r"[^A-Za-z0-9]")


def load_redact_negative_traps() -> List[str]:
    return list(REDACT_NEGATIVE_TRAPS)


def _nms_longest_first(spans: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ordered = sorted(
        spans,
        key=lambda sp: (-(sp["end"] - sp["start"]), sp["start"], sp["end"], sp["label"]),
    )
    kept: List[Dict[str, Any]] = []
    for sp in ordered:
        s, e = sp["start"], sp["end"]
        if any(s < k["end"] and k["start"] < e for k in kept):
            continue
        kept.append(sp)
    kept.sort(key=lambda sp: (sp["start"], sp["end"], sp["label"]))
    return kept


def merge_adjacent_person_spans(
    text: str,
    spans: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if len(spans) < 2:
        return list(spans)
    ordered = sorted(spans, key=lambda sp: (sp["start"], sp["end"]))
    merged: List[Dict[str, Any]] = [dict(ordered[0])]
    for cur in ordered[1:]:
        prev = merged[-1]
        if (
            prev["label"] == "PERSON"
            and cur["label"] == "PERSON"
            and cur["start"] >= prev["end"]
        ):
            gap = text[prev["end"] : cur["start"]]
            if gap.strip() == "" and len(gap) <= 2:
                start = prev["start"]
                end = cur["end"]
                prev["end"] = end
                prev["text"] = text[start:end]
                if "score" in prev and "score" in cur:
                    prev["score"] = round(max(float(prev["score"]), float(cur["score"])), 4)
                continue
        merged.append(dict(cur))
    return merged


def split_doc_into_lines(
    uid: str,
    domain: str,
    text: str,
    spans: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if not text:
        return []

    records: List[Dict[str, Any]] = []
    cursor = 0
    line_idx = 0
    for raw_line in text.split("\n"):
        raw_start = cursor
        raw_end = raw_start + len(raw_line)
        cursor = raw_end + 1

        lead = len(raw_line) - len(raw_line.lstrip())
        trail = len(raw_line) - len(raw_line.rstrip())
        line_start = raw_start + lead
        line_end = raw_end - trail
        if line_end <= line_start:
            line_idx += 1
            continue

        line_text = text[line_start:line_end]
        line_len = len(line_text)
        if not (MIN_LINE_LEN <= line_len <= MAX_LINE_LEN):
            line_idx += 1
            continue

        pos_spans: List[Dict[str, Any]] = []
        has_hard_neg_label = False
        for sp in spans:
            st = int(sp["start"])
            en = int(sp["end"])
            if st < line_start or en > line_end or en <= st:
                continue
            raw_label = str(sp["label"])
            mapped = RAW_LABEL_TO_CLASS.get(raw_label)
            if mapped is None:
                has_hard_neg_label = True
                continue
            rel_s = st - line_start
            rel_e = en - line_start
            while rel_s < rel_e and line_text[rel_s].isspace():
                rel_s += 1
            while rel_e > rel_s and line_text[rel_e - 1].isspace():
                rel_e -= 1
            if rel_e <= rel_s:
                continue
            pos_spans.append({
                "start": rel_s,
                "end": rel_e,
                "label": mapped,
                "text": line_text[rel_s:rel_e],
            })

        cleaned = _nms_longest_first(pos_spans)
        cleaned = merge_adjacent_person_spans(line_text, cleaned)
        cleaned = _nms_longest_first(cleaned)

        records.append({
            "id": f"{uid}_L{line_idx}",
            "uid": uid,
            "domain": domain,
            "sha256": norm_sha256(line_text),
            "text": line_text,
            "spans": cleaned,
            "has_hard_neg_label": has_hard_neg_label,
        })
        line_idx += 1

    return records


def _parse_literal_list(value: Any) -> List[Dict[str, Any]]:
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value.strip():
        return []
    parsed = ast.literal_eval(value)
    return parsed if isinstance(parsed, list) else []


def align_gretel_entities(
    text: str,
    entities: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if not text or not entities:
        return []

    candidates: List[Tuple[str, str, bool]] = []
    for item in entities:
        ent = item.get("entity")
        types = item.get("types")
        if not isinstance(ent, str) or not ent or not types:
            continue
        chosen: Optional[str] = None
        is_positive = False
        for t in types:
            t_str = str(t)
            if RAW_LABEL_TO_CLASS.get(t_str) is not None:
                chosen = t_str
                is_positive = True
                break
        if chosen is None:
            chosen = str(types[0])
        candidates.append((ent, chosen, is_positive))

    candidates.sort(key=lambda c: (-len(c[0]), 0 if c[2] else 1))
    used = [False] * len(text)
    aligned: List[Dict[str, Any]] = []

    for ent, raw_label, _ in candidates:
        ent_len = len(ent)
        require_boundary = ent.isalpha() and ent_len <= 4
        search_pos = 0
        while search_pos <= len(text) - ent_len:
            idx = text.find(ent, search_pos)
            if idx == -1:
                break
            end = idx + ent_len
            search_pos = idx + 1
            if require_boundary:
                if idx > 0 and _NON_ALNUM_BOUNDARY_RE.match(text[idx - 1]) is None:
                    continue
                if end < len(text) and _NON_ALNUM_BOUNDARY_RE.match(text[end]) is None:
                    continue
            if any(used[idx:end]):
                continue
            for pos in range(idx, end):
                used[pos] = True
            aligned.append({
                "start": idx,
                "end": end,
                "text": text[idx:end],
                "label": raw_label,
            })
            break

    aligned.sort(key=lambda sp: (sp["start"], sp["end"]))
    return aligned


def _stratified_domain_cap(
    records: Sequence[Dict[str, Any]],
    limit: int,
    seed: int,
) -> List[Dict[str, Any]]:
    if len(records) <= limit:
        out = list(records)
        random.Random(seed).shuffle(out)
        return out
    rng = random.Random(seed)
    by_domain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_domain[rec["domain"]].append(rec)
    domains = sorted(by_domain.keys())
    for dom in domains:
        rng.shuffle(by_domain[dom])

    selected: List[Dict[str, Any]] = []
    pos: Dict[str, int] = {dom: 0 for dom in domains}
    while len(selected) < limit:
        added_round = 0
        for dom in domains:
            if len(selected) >= limit:
                break
            idx = pos[dom]
            bucket = by_domain[dom]
            if idx < len(bucket):
                selected.append(bucket[idx])
                pos[dom] = idx + 1
                added_round += 1
        if added_round == 0:
            break
    rng.shuffle(selected)
    return selected


def _cap_train_lines(
    records: Sequence[Dict[str, Any]],
    limit: int,
    seed: int,
    pos_ratio: float = 0.8,
) -> List[Dict[str, Any]]:
    if len(records) <= limit:
        out = list(records)
        random.Random(seed).shuffle(out)
        return out

    rng = random.Random(seed)
    pos_recs = [r for r in records if r["spans"]]
    hard_neg_recs = [r for r in records if not r["spans"] and r["has_hard_neg_label"]]
    other_neg_recs = [r for r in records if not r["spans"] and not r["has_hard_neg_label"]]
    rng.shuffle(pos_recs)
    rng.shuffle(hard_neg_recs)
    rng.shuffle(other_neg_recs)

    target_pos = int(round(limit * pos_ratio))
    target_neg = limit - target_pos

    chosen_pos = pos_recs[:target_pos]
    neg_pool = hard_neg_recs + other_neg_recs
    chosen_neg = neg_pool[:target_neg]

    selected = chosen_pos + chosen_neg
    if len(selected) < limit:
        rem = pos_recs[len(chosen_pos) :] + neg_pool[len(chosen_neg) :]
        selected.extend(rem[: limit - len(selected)])

    rng.shuffle(selected)
    return selected


def _write_jsonl_gz(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")


def _summarize_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    span_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    pii_lines = 0
    hard_neg_lines = 0
    for rec in records:
        domain_counts[rec["domain"]] += 1
        spans = rec["spans"]
        if spans:
            pii_lines += 1
            for sp in spans:
                span_counts[sp["label"]] += 1
        elif rec["has_hard_neg_label"]:
            hard_neg_lines += 1
    return {
        "rows": len(records),
        "unique_sha256": len({r["sha256"] for r in records}),
        "unique_docs": len({r["uid"] for r in records}),
        "pii_lines": pii_lines,
        "clean_lines": len(records) - pii_lines,
        "hard_neg_clean_lines": hard_neg_lines,
        "domains": dict(sorted(domain_counts.items())),
        "spans_by_class": {c: int(span_counts.get(c, 0)) for c in CLASSES},
        "total_spans": int(sum(span_counts.values())),
    }


def _verify_offsets(records: Sequence[Dict[str, Any]], split_name: str) -> None:
    for rec in records:
        text = rec["text"]
        prev_end = -1
        for sp in rec["spans"]:
            st, en = sp["start"], sp["end"]
            assert 0 <= st < en <= len(text), f"{split_name}/{rec['id']}: bad bounds {st}:{en}"
            assert text[st:en] == sp["text"], f"{split_name}/{rec['id']}: text mismatch"
            assert sp["label"] in CLASSES, f"{split_name}/{rec['id']}: invalid label {sp['label']}"
            assert st >= prev_end, f"{split_name}/{rec['id']}: overlapping spans"
            prev_end = en


def prepare_all(
    out_dir: Path = DEFAULT_DATA_DIR,
    max_train_docs: int = 45000,
    max_val_docs: int = 3000,
    max_test_docs: int = 3000,
    max_gretel_test: int = 3000,
    max_train_lines: int = 55000,
    max_val_lines: int = 4000,
    max_test_lines: int = 4000,
    seed: int = 20261230,
) -> Dict[str, Any]:
    from datasets import load_dataset

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_doc_shas: Set[str] = set()
    eval_line_shas: Set[str] = set()

    logger.info("Streaming %s test (max_docs=%d)", NEMOTRON_DATASET, max_test_docs)
    nemo_test_ds = load_dataset(NEMOTRON_DATASET, split="test", streaming=True)
    nemo_test_lines: List[Dict[str, Any]] = []
    nemo_test_seen: Set[str] = set()
    nemo_test_docs = 0
    with contextlib.closing(iter(nemo_test_ds)) as it:
        for row in it:
            if nemo_test_docs >= max_test_docs:
                break
            text = str(row.get("text") or "")
            if not text:
                continue
            nemo_test_docs += 1
            uid = str(row.get("uid") or f"nemotest_{nemo_test_docs}")
            domain = str(row.get("domain") or "unknown")
            spans = _parse_literal_list(row.get("spans"))
            eval_doc_shas.add(norm_sha256(text))
            for rec in split_doc_into_lines(uid, domain, text, spans):
                sha = rec["sha256"]
                eval_line_shas.add(sha)
                if sha not in nemo_test_seen:
                    nemo_test_seen.add(sha)
                    nemo_test_lines.append(rec)
    del nemo_test_ds

    logger.info("Streaming %s test (max_rows=%d)", GRETEL_DATASET, max_gretel_test)
    gretel_test_ds = load_dataset(GRETEL_DATASET, split="test", streaming=True)
    gretel_test_lines: List[Dict[str, Any]] = []
    gretel_test_seen: Set[str] = set()
    gretel_docs = 0
    with contextlib.closing(iter(gretel_test_ds)) as it:
        for row in it:
            if gretel_docs >= max_gretel_test:
                break
            text = str(row.get("text") or "")
            if not text:
                continue
            gretel_docs += 1
            uid = str(row.get("uid") or f"greteltest_{gretel_docs}")
            domain = str(row.get("domain") or "unknown")
            entities = _parse_literal_list(row.get("entities"))
            aligned = align_gretel_entities(text, entities)
            eval_doc_shas.add(norm_sha256(text))
            for rec in split_doc_into_lines(uid, domain, text, aligned):
                sha = rec["sha256"]
                eval_line_shas.add(sha)
                if sha not in gretel_test_seen:
                    gretel_test_seen.add(sha)
                    gretel_test_lines.append(rec)
    del gretel_test_ds

    total_train_val_docs = max_train_docs + max_val_docs
    logger.info(
        "Streaming %s train (max_docs=%d, val_docs=%d)",
        NEMOTRON_DATASET,
        total_train_val_docs,
        max_val_docs,
    )
    nemo_train_ds = load_dataset(NEMOTRON_DATASET, split="train", streaming=True)
    val_lines_all: List[Dict[str, Any]] = []
    train_lines_all: List[Dict[str, Any]] = []
    val_doc_shas: Set[str] = set()
    train_doc_shas: Set[str] = set()
    val_line_shas: Set[str] = set()
    train_line_shas: Set[str] = set()
    skipped_eval_docs = 0
    skipped_eval_lines = 0
    scanned_train_docs = 0

    with contextlib.closing(iter(nemo_train_ds)) as it:
        for row in it:
            if scanned_train_docs >= total_train_val_docs:
                break
            text = str(row.get("text") or "")
            if not text:
                continue
            scanned_train_docs += 1
            doc_sha = norm_sha256(text)
            if doc_sha in eval_doc_shas:
                skipped_eval_docs += 1
                continue
            uid = str(row.get("uid") or f"nemotrain_{scanned_train_docs}")
            domain = str(row.get("domain") or "unknown")
            spans = _parse_literal_list(row.get("spans"))
            is_val = (int(doc_sha[:8], 16) % total_train_val_docs) < max_val_docs
            if is_val:
                val_doc_shas.add(doc_sha)
            else:
                train_doc_shas.add(doc_sha)
            for rec in split_doc_into_lines(uid, domain, text, spans):
                sha = rec["sha256"]
                if sha in eval_line_shas:
                    skipped_eval_lines += 1
                    continue
                if is_val:
                    if sha not in val_line_shas and sha not in train_line_shas:
                        val_line_shas.add(sha)
                        val_lines_all.append(rec)
                else:
                    if sha not in train_line_shas and sha not in val_line_shas:
                        train_line_shas.add(sha)
                        train_lines_all.append(rec)
    del nemo_train_ds

    eval_nemotron = _stratified_domain_cap(nemo_test_lines, max_test_lines, seed)
    eval_gretel = _stratified_domain_cap(gretel_test_lines, max_test_lines, seed + 1)
    val_records = _stratified_domain_cap(val_lines_all, max_val_lines, seed + 2)
    train_records = _cap_train_lines(train_lines_all, max_train_lines, seed + 3)

    final_train_shas = {r["sha256"] for r in train_records}
    final_val_shas = {r["sha256"] for r in val_records}
    final_nemo_shas = {r["sha256"] for r in eval_nemotron}
    final_gretel_shas = {r["sha256"] for r in eval_gretel}

    overlaps = {
        "train_vs_val_lines": len(final_train_shas & final_val_shas),
        "train_vs_val_docs": len(train_doc_shas & val_doc_shas),
        "train_vs_nemotron_lines": len(final_train_shas & final_nemo_shas),
        "train_vs_gretel_lines": len(final_train_shas & final_gretel_shas),
        "val_vs_nemotron_lines": len(final_val_shas & final_nemo_shas),
        "val_vs_gretel_lines": len(final_val_shas & final_gretel_shas),
    }
    for key, val in overlaps.items():
        assert val == 0, f"Leakage detected: {key}={val}"

    splits = {
        "train": train_records,
        "val": val_records,
        "eval_nemotron": eval_nemotron,
        "eval_gretel": eval_gretel,
    }
    for name, recs in splits.items():
        _verify_offsets(recs, name)
        _write_jsonl_gz(out_dir / f"{name}.jsonl.gz", recs)

    stats: Dict[str, Any] = {
        "seed": seed,
        "classes": list(CLASSES),
        "line_len_range": [MIN_LINE_LEN, MAX_LINE_LEN],
        "zero_leakage_verified": True,
        "overlaps": overlaps,
        "skipped_eval_docs": skipped_eval_docs,
        "skipped_eval_lines": skipped_eval_lines,
        "scanned_docs": {
            "nemotron_test": nemo_test_docs,
            "gretel_test": gretel_docs,
            "nemotron_train_val": scanned_train_docs,
        },
        "splits": {name: _summarize_records(recs) for name, recs in splits.items()},
    }
    stats_path = out_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Wrote dataset splits and %s", stats_path)
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build quarantined redact datasets as compact .jsonl.gz caches."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--max-train-docs", type=int, default=45000)
    parser.add_argument("--max-val-docs", type=int, default=3000)
    parser.add_argument("--max-test-docs", type=int, default=3000)
    parser.add_argument("--max-gretel-test", type=int, default=3000)
    parser.add_argument("--max-train-lines", type=int, default=55000)
    parser.add_argument("--max-val-lines", type=int, default=4000)
    parser.add_argument("--max-test-lines", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261230)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_arg_parser().parse_args(argv)
    prepare_all(
        out_dir=args.out_dir,
        max_train_docs=args.max_train_docs,
        max_val_docs=args.max_val_docs,
        max_test_docs=args.max_test_docs,
        max_gretel_test=args.max_gretel_test,
        max_train_lines=args.max_train_lines,
        max_val_lines=args.max_val_lines,
        max_test_lines=args.max_test_lines,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    code = main()
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
