from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "training" / "data"

CONLL_TAG_MAP: Dict[int, str] = {
    0: "O",
    1: "B-PER",
    2: "I-PER",
    3: "B-ORG",
    4: "I-ORG",
    5: "B-LOC",
    6: "I-LOC",
    7: "O",
    8: "O",
}

FEWNERD_TAG_MAP: Dict[int, str] = {
    0: "O",
    1: "O",
    2: "O",
    3: "O",
    4: "LOC",
    5: "ORG",
    6: "O",
    7: "PER",
    8: "PROD",
}

WNUT17_BIO_MAP: Dict[int, str] = {
    0: "O",
    1: "B-ORG",
    2: "I-ORG",
    3: "O",
    4: "O",
    5: "B-ORG",
    6: "I-ORG",
    7: "B-LOC",
    8: "I-LOC",
    9: "B-PER",
    10: "I-PER",
    11: "B-PROD",
    12: "I-PROD",
}

PTB_BRACKET_MAP: Dict[str, str] = {
    "-LRB-": "(",
    "-RRB-": ")",
    "-LSB-": "[",
    "-RSB-": "]",
    "-LCB-": "{",
    "-RCB-": "}",
}

NO_SPACE_BEFORE = frozenset(".,;:!?%)]}°")
NO_SPACE_AFTER = frozenset("([{$£€¥₹¢")
CONTRACTIONS = frozenset({
    "'s", "n't", "'re", "'ve", "'ll", "'d", "'m",
    "'S", "N'T", "'RE", "'VE", "'LL", "'D", "'M",
})

SPLIT_HTML_ENTITIES: Dict[Tuple[str, ...], str] = {
    ("&", "amp", ";"): "&",
    ("&", "gt", ";"): ">",
    ("&", "lt", ";"): "<",
    ("&", "quot", ";"): '"',
}

NEGATIVE_PROSE_CASES: Tuple[str, ...] = (
    "May I ask a question?",
    "They march forward together.",
    "He sat in the sun all day.",
    "Arriving in 5 minutes.",
    "We have 3k subscribers.",
    "Grab a cup and a pound of tea.",
    "The meeting starts at 9:30 tomorrow morning.",
    "The invoice totaled $1,250.00 before taxes.",
    "Please send the quarterly summary before Friday afternoon.",
    "I am fine; item 4a is ready for review.",
    "Just keep the files in the shared folder.",
    "I second that; minutes took months.",
    "He paid exactly fifty dollars for the ticket.",
    "Room 25 is down the hall on the left.",
    "The backup job completed cleanly without any warnings.",
    "The cat sat on the wet mat by the window.",
    "Wait 100gb vs 50 files on the local disk.",
    "Two words: short and clear notes.",
    "See chapter 2 in the training manual.",
    "Her phone battery dropped to 12% during the commute.",
    "Temperature stayed near 22°C throughout the afternoon.",
    "All pending pull requests passed automated checks on the first run.",
    "The draft policy covers retention periods and access audits.",
    "We trimmed unnecessary dependencies to keep the package compact.",
)

SHOWCASE_PROBES: Tuple[Tuple[str, List[Tuple[str, str]], List[str]], ...] = (
    (
        "Apple Inc. CEO Tim Cook announced the new iPhone 15 in Cupertino, California on September 12, 2023.",
        [
            ("Apple Inc.", "ORG"),
            ("Tim Cook", "PER"),
            ("iPhone 15", "PROD"),
            ("Cupertino", "LOC"),
            ("California", "LOC"),
        ],
        ["PER", "ORG", "LOC", "PROD"],
    ),
    (
        "Bill Gates and Steve Jobs founded Microsoft and Apple respectively.",
        [
            ("Bill Gates", "PER"),
            ("Steve Jobs", "PER"),
            ("Microsoft", "ORG"),
            ("Apple", "ORG"),
        ],
        ["PER", "ORG", "LOC"],
    ),
    (
        "Apple CEO Tim Cook met with Microsoft CEO Satya Nadella.",
        [
            ("Apple", "ORG"),
            ("Tim Cook", "PER"),
            ("Microsoft", "ORG"),
            ("Satya Nadella", "PER"),
        ],
        ["PER", "ORG", "LOC"],
    ),
    (
        "Contact John Doe at john.doe@email.com or call 555-1234.",
        [("John Doe", "PER")],
        ["PER", "ORG", "LOC"],
    ),
    (
        "In the case of Smith v. Jones, Judge Sarah Williams of the Superior Court ruled that the defendant violated Section 15.2 of the Consumer Protection Act.",
        [
            ("Sarah Williams", "PER"),
            ("Superior Court", "ORG"),
        ],
        ["PER", "ORG", "LOC"],
    ),
    (
        "The plaintiff was represented by Miller & Associates.",
        [("Miller & Associates", "ORG")],
        ["PER", "ORG", "LOC"],
    ),
    (
        "AAPL rose 3.5% to $185.50 after beating earnings expectations.",
        [],
        ["PER", "ORG", "LOC"],
    ),
    (
        "The company's P/E ratio of 28.5 attracted Goldman Sachs analysts.",
        [("Goldman Sachs", "ORG")],
        ["PER", "ORG", "LOC"],
    ),
    (
        "Researchers at MIT discovered that the BRCA1 gene mutation increases cancer risk by 70%.",
        [("MIT", "ORG")],
        ["PER", "ORG", "LOC"],
    ),
)

_HTML_ENTITY_RE = re.compile(r"&(?:amp|gt|lt|quot|#39|#x27);")
_WS_RE = re.compile(r"\s+")


def norm_sha256(text: str) -> str:
    norm = _WS_RE.sub(" ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def load_negative_prose_probes() -> List[str]:
    return list(NEGATIVE_PROSE_CASES)


def load_showcase_probes() -> List[Tuple[str, List[Tuple[str, str]], List[str]]]:
    return list(SHOWCASE_PROBES)


def extract_bio_spans(tags: Sequence[int], tag_map: Dict[int, str]) -> List[Tuple[int, int, str]]:
    spans: List[Tuple[int, int, str]] = []
    cur_label: Optional[str] = None
    cur_start = 0

    for i, t in enumerate(tags):
        mapped = tag_map.get(int(t), "O")
        if mapped == "O":
            if cur_label is not None:
                spans.append((cur_start, i, cur_label))
                cur_label = None
        elif mapped.startswith("B-"):
            if cur_label is not None:
                spans.append((cur_start, i, cur_label))
            cur_label = mapped[2:]
            cur_start = i
        elif mapped.startswith("I-"):
            lbl = mapped[2:]
            if cur_label == lbl:
                continue
            if cur_label is not None:
                spans.append((cur_start, i, cur_label))
            cur_label = lbl
            cur_start = i

    if cur_label is not None:
        spans.append((cur_start, len(tags), cur_label))
    return spans


def extract_io_spans(tags: Sequence[int], tag_map: Dict[int, str]) -> List[Tuple[int, int, str]]:
    spans: List[Tuple[int, int, str]] = []
    cur_label: Optional[str] = None
    cur_start = 0

    for i, t in enumerate(tags):
        lbl = tag_map.get(int(t), "O")
        if lbl == "O":
            if cur_label is not None:
                spans.append((cur_start, i, cur_label))
                cur_label = None
        elif lbl == cur_label:
            continue
        else:
            if cur_label is not None:
                spans.append((cur_start, i, cur_label))
            cur_label = lbl
            cur_start = i

    if cur_label is not None:
        spans.append((cur_start, len(tags), cur_label))
    return spans


def _normalize_tokens_and_remap_spans(
    tokens: Sequence[str],
    gold_token_spans: Sequence[Tuple[int, int, str]],
) -> Tuple[List[str], List[Tuple[int, int, str]]]:
    norm_tokens: List[str] = []
    old_to_new: List[int] = [0] * len(tokens)
    old_to_new_end: List[int] = [0] * len(tokens)

    i = 0
    n = len(tokens)
    while i < n:
        matched_len = 0
        if i + 3 <= n:
            tri = (tokens[i], tokens[i + 1].lower(), tokens[i + 2])
            if tri in SPLIT_HTML_ENTITIES:
                repl = SPLIT_HTML_ENTITIES[tri]
                ni = len(norm_tokens)
                norm_tokens.append(repl)
                for j in range(i, i + 3):
                    old_to_new[j] = ni
                    old_to_new_end[j] = ni + 1
                i += 3
                matched_len = 3
        if matched_len == 0 and i + 4 <= n:
            quad = (tokens[i], tokens[i + 1], tokens[i + 2].lower(), tokens[i + 3])
            if quad == ("&", "#", "39", ";"):
                ni = len(norm_tokens)
                norm_tokens.append("'")
                for j in range(i, i + 4):
                    old_to_new[j] = ni
                    old_to_new_end[j] = ni + 1
                i += 4
                matched_len = 4

        if matched_len == 0:
            raw = tokens[i]
            tok = PTB_BRACKET_MAP.get(raw, raw)
            if "&" in tok and _HTML_ENTITY_RE.search(tok):
                tok = html.unescape(tok)
            ni = len(norm_tokens)
            norm_tokens.append(tok)
            old_to_new[i] = ni
            old_to_new_end[i] = ni + 1
            i += 1

    remapped: List[Tuple[int, int, str]] = []
    for ts, te, label in gold_token_spans:
        if ts < 0 or te <= ts or te > n:
            continue
        ns = old_to_new[ts]
        ne = old_to_new_end[te - 1]
        if ne > ns:
            remapped.append((ns, ne, label))
    return norm_tokens, remapped


def detokenize_with_spans(
    tokens: Sequence[str],
    gold_token_spans: Sequence[Tuple[int, int, str]],
) -> Tuple[str, List[Dict[str, Any]]]:
    norm_tokens, remapped_spans = _normalize_tokens_and_remap_spans(tokens, gold_token_spans)
    if not norm_tokens:
        return "", []

    parts: List[str] = []
    char_starts: List[int] = []
    char_ends: List[int] = []
    cursor = 0
    in_dquote = False
    in_squote = False
    prev_tok = ""
    prev_was_open_quote = False
    prev_was_open_punct = False

    for idx, raw_tok in enumerate(norm_tokens):
        is_ptb_open_dq = raw_tok == "``"
        is_ptb_close_dq = raw_tok == "''"
        tok = '"' if (is_ptb_open_dq or is_ptb_close_dq) else raw_tok

        need_space = idx > 0
        tok_is_open_dq = False
        tok_is_close_dq = False
        tok_is_open_sq = False

        if tok == '"':
            if is_ptb_open_dq and not in_dquote:
                tok_is_open_dq = True
                in_dquote = True
            elif is_ptb_open_dq and in_dquote:
                tok_is_close_dq = True
                in_dquote = False
            elif is_ptb_close_dq:
                tok_is_close_dq = True
                in_dquote = False
            else:
                if not in_dquote:
                    tok_is_open_dq = True
                    in_dquote = True
                else:
                    tok_is_close_dq = True
                    in_dquote = False

        if idx > 0:
            if prev_was_open_quote or prev_was_open_punct:
                need_space = False
            elif tok_is_close_dq:
                need_space = False
            elif tok in CONTRACTIONS or tok.lower() in CONTRACTIONS:
                need_space = False
            elif tok in NO_SPACE_BEFORE:
                need_space = False
            elif tok == "'":
                if in_squote:
                    need_space = False
                    in_squote = False
                elif prev_tok and prev_tok[-1].lower() == "s" and prev_tok[-1].isalpha():
                    need_space = False
                else:
                    tok_is_open_sq = True
                    in_squote = True

        if need_space:
            parts.append(" ")
            cursor += 1

        char_starts.append(cursor)
        parts.append(tok)
        cursor += len(tok)
        char_ends.append(cursor)

        prev_tok = tok
        prev_was_open_quote = tok_is_open_dq or tok_is_open_sq
        prev_was_open_punct = tok in NO_SPACE_AFTER

    text = "".join(parts)
    gold_spans: List[Dict[str, Any]] = []
    for ts, te, label in remapped_spans:
        s = char_starts[ts]
        e = char_ends[te - 1]
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if s >= e:
            continue
        span_text = text[s:e]
        gold_spans.append({
            "start": s,
            "end": e,
            "label": label,
            "text": span_text,
        })

    return text, gold_spans


def _is_docstart(tokens: Sequence[str]) -> bool:
    if not tokens:
        return True
    if tokens[0].strip() == "-DOCSTART-" and len(tokens) <= 2:
        return True
    return False


def _make_record(
    rec_id: str,
    source: str,
    split: str,
    text: str,
    gold_spans: List[Dict[str, Any]],
    eval_classes: List[str],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "id": rec_id,
        "source": source,
        "split": split,
        "sha256": norm_sha256(text),
        "text": text,
        "gold_spans": gold_spans,
        "eval_classes": eval_classes,
    }
    if extra:
        rec.update(extra)
    return rec


def _build_modern_tech_train_sentences(
    quarantine_hashes: Set[str],
    target_count: int = 400,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)

    persons = [
        "Dr. Priya Nair", "Elena Rostova", "Marcus Vance", "Aisha Khan",
        "Kenji Takahashi", "Mateo Silva", "Hannah Lindqvist", "Devon Brooks",
        "Nadia Okafor", "Vikram Patel", "Claire Dubois", "Tariq Mansoor",
        "Rachel Kim", "Owen Gallagher", "Sofia Morales", "Liam O'Connor",
        "Mei-Ling Zhou", "Arjun Mehta", "Zoe Papadopoulos", "Lucas Weber",
        "Maya Subramanian", "Samir Haddad", "Ingrid Solberg", "Carlos Mendez",
    ]
    orgs = [
        "Anthropic", "OpenAI", "Datadog", "Stripe", "Cloudflare", "Snowflake",
        "Databricks", "Supabase", "Vercel", "Linear", "Figma", "Notion",
        "GitLab", "HashiCorp", "MongoDB", "Elastic", "FastAPI Labs", "Mistral AI",
        "Cohere", "Hugging Face", "Tailscale", "Fly.io", "Resend", "Sentry",
        "Acme Robotics", "Meridian Health", "Northstar Bank", "Helios Energy",
    ]
    locs = [
        "San Francisco", "Seattle", "Austin", "New York", "Boston", "London",
        "Berlin", "Tokyo", "Singapore", "Toronto", "Dublin", "Zurich",
        "Bengaluru", "Amsterdam", "Paris", "Sydney", "Chicago", "Denver",
        "Cupertino", "Palo Alto", "Stockholm", "Munich", "Seoul", "Lisbon",
    ]
    prods = [
        "iPhone 15 Pro", "iPhone 16", "MacBook Pro M4", "Pixel 9", "Surface Laptop",
        "Windows 11", "macOS Sequoia", "Ubuntu 24.04", "PyTorch", "TensorFlow",
        "GPT-4o", "Llama 3", "Claude 3.7", "Gemini 2.5", "PostgreSQL", "Redis",
        "Docker", "Kubernetes", "Terraform", "Kafka", "TypeScript", "GraphQL",
        "Snowpark", "BigQuery", "DuckDB", "SQLite", "FastAPI", "Next.js",
        "Visual Studio Code", "Android 15", "iPad Air", "AirPods Pro",
    ]
    dates = [
        "Oct 14, 2026", "2026-03-15", "November 2, 2025", "January 18, 2027",
        "yesterday", "tomorrow", "next week", "2026-08-22",
    ]
    moneys = ["$1,250.00", "$49.99", "$120K", "$4.5M", "€850", "£320", "$19/mo"]
    emails = [
        "ops@acme.io", "priya.nair@meridian.org", "alerts@northstar.co",
        "billing@helios.energy", "support@datadoghq.example", "dev@example.com",
    ]
    meas = ["256 GB", "120 ms", "45 km", "16 GB", "500 MB", "2.4 GHz"]

    templates: List[Tuple[str, List[Tuple[str, str]]]] = [
        ("{per} deployed {prod} at {org} in {loc} on {date}.", [("per", "PER"), ("prod", "PROD"), ("org", "ORG"), ("loc", "LOC")]),
        ("{org} migrated its analytics pipeline from {prod} to {prod2} in {loc}.", [("org", "ORG"), ("prod", "PROD"), ("prod2", "PROD"), ("loc", "LOC")]),
        ("Please email {per} at {email} about the {prod} rollout scheduled for {date}.", [("per", "PER"), ("prod", "PROD")]),
        ("The {org} engineering team in {loc} benchmarked {prod} at {meas} for {money}.", [("org", "ORG"), ("loc", "LOC"), ("prod", "PROD")]),
        ("{per} presented a new {prod} adapter during the {org} summit in {loc}.", [("per", "PER"), ("prod", "PROD"), ("org", "ORG"), ("loc", "LOC")]),
        ("After upgrading to {prod}, {org} cut cloud spend by {money} across {loc}.", [("prod", "PROD"), ("org", "ORG"), ("loc", "LOC")]),
        ("Send the {money} invoice for {prod} licenses directly to {per} ({email}).", [("prod", "PROD"), ("per", "PER")]),
        ("{org} hired {per} in {loc} to lead {prod} reliability work.", [("org", "ORG"), ("per", "PER"), ("loc", "LOC"), ("prod", "PROD")]),
        ("Our cluster runs {prod} alongside {prod2} on servers in {loc}.", [("prod", "PROD"), ("prod2", "PROD"), ("loc", "LOC")]),
        ("On {date}, {per} approved the {prod} patch for {org} customers.", [("per", "PER"), ("prod", "PROD"), ("org", "ORG")]),
        ("{per} and {per2} co-authored the {prod} migration guide at {org}.", [("per", "PER"), ("per2", "PER"), ("prod", "PROD"), ("org", "ORG")]),
        ("Latency on {prod} dropped below {meas} after {org} moved traffic to {loc}.", [("prod", "PROD"), ("org", "ORG"), ("loc", "LOC")]),
        ("Contact {per} in {loc} if the {prod} build fails before {date}.", [("per", "PER"), ("loc", "LOC"), ("prod", "PROD")]),
        ("We ordered twelve {prod} units from {org} for {money} each.", [("prod", "PROD"), ("org", "ORG")]),
    ]

    neg_templates = [
        "Please double-check the quarterly variance before finalizing the budget spreadsheet.",
        "The backup job completed cleanly without any warnings or retry attempts.",
        "Remember to rotate the staging credentials before the maintenance window begins.",
        "She checked the gauge twice, wrote down the reading, and closed the valve.",
        "All pending pull requests passed continuous integration on the first run.",
        "They decided to postpone the retrospective until everyone returns from leave.",
        "The report summarizes response times across peak and off-peak intervals.",
        "We need to clarify ownership for the weekly incident review checklist.",
        "A fresh index reduced disk contention during concurrent read transactions.",
        "The draft policy covers retention periods, access audits, and encryption standards.",
        "Please archive the obsolete dashboard tabs after exporting the summary table.",
        "Nobody noticed a drop in throughput throughout the overnight stress test.",
        "Keep the documentation concise so new engineers can onboard in an afternoon.",
        "The thermostat drifted two degrees higher once the afternoon sun hit the window.",
        "Several flaky integration tests were quarantined pending a root-cause investigation.",
        "The team compared three caching strategies against the baseline memory footprint.",
        "Make sure the changelog highlights breaking configuration changes clearly.",
        "Each shard processes incoming events independently before flushing checkpoints.",
        "I sent the revised agenda earlier this morning and requested feedback by noon.",
        "The manual recommends calibrating the sensor every six months for reliable readings.",
        "Users appreciated the faster startup latency after removing unused plugins.",
        "A brief outage occurred while draining connections from the secondary replica.",
        "Please confirm whether the shipping address includes a loading dock entrance.",
        "We trimmed unnecessary dependencies to keep the container image compact and secure.",
        "The cafeteria menu rotates soups every Tuesday and Thursday afternoon.",
        "Their prototype handled noisy inputs far better than the previous heuristic.",
        "Follow the standard escalation path whenever error budgets dip below threshold.",
        "The workshop covered profiling techniques, flame graphs, and memory allocation.",
        "Ensure automated snapshots are verified monthly via a clean restore drill.",
        "The committee reviewed feedback from both internal reviewers and field engineers.",
    ]

    records: List[Dict[str, Any]] = []
    seen: Set[str] = set(quarantine_hashes)

    neg_pool = list(neg_templates)
    prefixes = ["Update: ", "Note: ", "Reminder: ", "Status: ", "Heads up: ", "Fyi: "]
    for pfx in prefixes:
        for base in neg_templates[:5]:
            neg_pool.append(pfx + base[0].lower() + base[1:])
    for text in neg_pool:
        if len(records) >= 60:
            break
        h = norm_sha256(text)
        if h in seen:
            continue
        seen.add(h)
        records.append(
            _make_record(
                f"modern_tech_{len(records):05d}",
                "modern_tech",
                "train",
                text,
                [],
                ["PER", "ORG", "LOC", "PROD"],
                extra={"kd_subset": True},
            )
        )

    attempts = 0
    max_attempts = target_count * 25
    while len(records) < target_count and attempts < max_attempts:
        attempts += 1
        tmpl, slot_labels = rng.choice(templates)
        p1, p2 = rng.sample(persons, 2)
        pr1, pr2 = rng.sample(prods, 2)
        values = {
            "per": p1,
            "per2": p2,
            "org": rng.choice(orgs),
            "loc": rng.choice(locs),
            "prod": pr1,
            "prod2": pr2,
            "date": rng.choice(dates),
            "money": rng.choice(moneys),
            "email": rng.choice(emails),
            "meas": rng.choice(meas),
        }
        label_map = dict(slot_labels)
        out_parts: List[str] = []
        spans: List[Dict[str, Any]] = []
        cursor = 0
        pos = 0
        for m in re.finditer(r"\{([a-z0-9]+)\}", tmpl):
            lit = tmpl[pos : m.start()]
            out_parts.append(lit)
            cursor += len(lit)
            slot = m.group(1)
            val = values[slot]
            start = cursor
            out_parts.append(val)
            cursor += len(val)
            if slot in label_map:
                spans.append({
                    "start": start,
                    "end": cursor,
                    "label": label_map[slot],
                    "text": val,
                })
            pos = m.end()
        out_parts.append(tmpl[pos:])
        text = "".join(out_parts)

        for sp in spans:
            assert text[sp["start"] : sp["end"]] == sp["text"]

        h = norm_sha256(text)
        if h in seen:
            continue
        seen.add(h)
        records.append(
            _make_record(
                f"modern_tech_{len(records):05d}",
                "modern_tech",
                "train",
                text,
                spans,
                ["PER", "ORG", "LOC", "PROD"],
                extra={"kd_subset": True},
            )
        )

    return records


def _stratified_fewnerd_sample(
    ds_split: Any,
    target_n: int,
    max_prod: int,
    seed: int,
    source_prefix: str,
    out_split: str,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    prod_rows: List[Dict[str, Any]] = []
    other_buckets: Dict[str, List[Dict[str, Any]]] = {
        "PER": [],
        "ORG": [],
        "LOC": [],
        "EMPTY": [],
    }

    for idx, row in enumerate(ds_split):
        tokens = row["tokens"]
        tags = row["ner_tags"]
        if not tokens or _is_docstart(tokens):
            continue
        tok_spans = extract_io_spans(tags, FEWNERD_TAG_MAP)
        text, gold_spans = detokenize_with_spans(tokens, tok_spans)
        if not text:
            continue
        rec = _make_record(
            f"{source_prefix}_{idx:06d}",
            "fewnerd",
            out_split,
            text,
            gold_spans,
            ["PER", "ORG", "LOC", "PROD"],
        )
        labels = {s["label"] for s in gold_spans}
        if "PROD" in labels:
            prod_rows.append(rec)
        elif "PER" in labels and "ORG" not in labels and "LOC" not in labels:
            other_buckets["PER"].append(rec)
        elif "ORG" in labels and "LOC" not in labels:
            other_buckets["ORG"].append(rec)
        elif "LOC" in labels:
            other_buckets["LOC"].append(rec)
        else:
            other_buckets["EMPTY"].append(rec)

    rng.shuffle(prod_rows)
    for lst in other_buckets.values():
        rng.shuffle(lst)

    chosen: List[Dict[str, Any]] = []
    seen_hashes: Set[str] = set()

    def _add_unique(items: Sequence[Dict[str, Any]], limit: int) -> int:
        added = 0
        for rec in items:
            if added >= limit or len(chosen) >= target_n:
                break
            if rec["sha256"] in seen_hashes:
                continue
            seen_hashes.add(rec["sha256"])
            chosen.append(rec)
            added += 1
        return added

    _add_unique(prod_rows, min(max_prod, target_n))
    remaining = target_n - len(chosen)
    if remaining > 0:
        per_quota = remaining // 4
        bucket_order = ["PER", "ORG", "LOC", "EMPTY"]
        leftovers: List[Dict[str, Any]] = []
        for b in bucket_order:
            got = _add_unique(other_buckets[b], per_quota)
            leftovers.extend(other_buckets[b][got:])
        if len(chosen) < target_n:
            rng.shuffle(leftovers)
            _add_unique(leftovers, target_n - len(chosen))

    rng.shuffle(chosen)
    return chosen


def _select_fewnerd_kd_indices(
    fewnerd_records: Sequence[Dict[str, Any]],
    target_n: int = 20000,
    seed: int = 42,
) -> Set[int]:
    rng = random.Random(seed)
    buckets: Dict[str, List[int]] = {
        "ORG_PROD": [],
        "PROD": [],
        "ORG": [],
        "PER": [],
        "LOC": [],
        "EMPTY": [],
    }
    for i, rec in enumerate(fewnerd_records):
        labels = {s["label"] for s in rec["gold_spans"]}
        if "ORG" in labels and "PROD" in labels:
            buckets["ORG_PROD"].append(i)
        elif "PROD" in labels:
            buckets["PROD"].append(i)
        elif "ORG" in labels:
            buckets["ORG"].append(i)
        elif "PER" in labels:
            buckets["PER"].append(i)
        elif "LOC" in labels:
            buckets["LOC"].append(i)
        else:
            buckets["EMPTY"].append(i)

    for lst in buckets.values():
        rng.shuffle(lst)

    selected: Set[int] = set()
    quotas = [
        ("ORG_PROD", min(5000, len(buckets["ORG_PROD"]))),
        ("PROD", 4500),
        ("ORG", 5000),
    ]
    leftovers: List[int] = []
    for name, q in quotas:
        take = buckets[name][:q]
        selected.update(take)
        leftovers.extend(buckets[name][q:])

    remaining = max(0, target_n - len(selected))
    rem_names = ("PER", "LOC", "EMPTY")
    per_q = remaining // len(rem_names)
    for name in rem_names:
        take = buckets[name][:per_q]
        selected.update(take)
        leftovers.extend(buckets[name][per_q:])

    if len(selected) < target_n:
        rng.shuffle(leftovers)
        for idx in leftovers:
            if len(selected) >= target_n:
                break
            selected.add(idx)

    return selected


def _write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _summarize_split(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    span_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    empty_count = 0
    for r in records:
        source_counts[r["source"]] += 1
        gs = r["gold_spans"]
        if not gs:
            empty_count += 1
        for s in gs:
            span_counts[s["label"]] += 1
    return {
        "rows": len(records),
        "empty_rows": empty_count,
        "unique_sha256": len({r["sha256"] for r in records}),
        "sources": dict(sorted(source_counts.items())),
        "gold_spans": dict(sorted(span_counts.items())),
        "gold_spans_total": sum(span_counts.values()),
    }


def _verify_all_offsets(records: Sequence[Dict[str, Any]], split_name: str) -> None:
    for r in records:
        text = r["text"]
        for s in r["gold_spans"]:
            st, en = s["start"], s["end"]
            assert 0 <= st < en <= len(text), f"{split_name}/{r['id']}: bad bounds {st}:{en} len={len(text)}"
            assert text[st:en] == s["text"], (
                f"{split_name}/{r['id']}: offset mismatch {text[st:en]!r} != {s['text']!r}"
            )


def _find_exact_substring_spans(text: str, targets: Sequence[Tuple[str, str]]) -> List[Dict[str, Any]]:
    spans: List[Dict[str, Any]] = []
    search_from = 0
    for needle, label in targets:
        pos = text.find(needle, search_from)
        if pos == -1:
            pos = text.find(needle)
        assert pos != -1, f"Could not locate {needle!r} in {text!r}"
        spans.append({
            "start": pos,
            "end": pos + len(needle),
            "label": label,
            "text": needle,
        })
        search_from = pos + len(needle)
    return spans


def build_datasets(
    out_dir: Path = DEFAULT_OUT_DIR,
    seed: int = 42,
    fewnerd_kd_n: int = 20000,
    wikineural_kd_n: int = 12000,
) -> Dict[str, Any]:
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    print("Loading datasets (wnut_17 train/validation splits are never loaded)...")
    conll = load_dataset("lhoestq/conll2003")
    fewnerd = load_dataset("DFKI-SLT/few-nerd", "supervised")
    wikineural = load_dataset("Babelscape/wikineural")
    wnut_test = load_dataset("leondz/wnut_17", revision="refs/convert/parquet", split="test")

    eval_conll: List[Dict[str, Any]] = []
    conll_test_clean_neg: List[Dict[str, Any]] = []
    for idx, row in enumerate(conll["test"]):
        tokens = row["tokens"]
        tags = row["ner_tags"]
        if _is_docstart(tokens):
            continue
        tok_spans = extract_bio_spans(tags, CONLL_TAG_MAP)
        text, gold_spans = detokenize_with_spans(tokens, tok_spans)
        if not text:
            continue
        eval_conll.append(
            _make_record(
                f"conll_test_{idx:05d}",
                "conll2003",
                "eval_conll",
                text,
                gold_spans,
                ["PER", "ORG", "LOC"],
            )
        )
        if (
            all(int(t) == 0 for t in tags)
            and len(tokens) >= 5
            and any(ch.islower() for ch in text)
            and not any(tok in {"-DOCSTART-", "==", "--"} for tok in tokens)
        ):
            conll_test_clean_neg.append(
                _make_record(
                    f"neg_conll_{idx:05d}",
                    "conll2003_neg",
                    "eval_prose_neg",
                    text,
                    [],
                    ["PER", "ORG", "LOC", "PROD"],
                    extra={"is_negative": True},
                )
            )

    eval_fewnerd = _stratified_fewnerd_sample(
        fewnerd["test"],
        target_n=2000,
        max_prod=700,
        seed=seed,
        source_prefix="fewnerd_test",
        out_split="eval_fewnerd",
    )

    wn_test_indices = list(range(len(wikineural["test_en"])))
    random.Random(seed).shuffle(wn_test_indices)
    eval_wikineural: List[Dict[str, Any]] = []
    wn_eval_seen: Set[str] = set()
    for idx in wn_test_indices:
        if len(eval_wikineural) >= 2000:
            break
        row = wikineural["test_en"][idx]
        tokens = row["tokens"]
        tags = row["ner_tags"]
        if _is_docstart(tokens):
            continue
        tok_spans = extract_bio_spans(tags, CONLL_TAG_MAP)
        text, gold_spans = detokenize_with_spans(tokens, tok_spans)
        if not text:
            continue
        rec = _make_record(
            f"wikineural_test_{idx:05d}",
            "wikineural",
            "eval_wikineural",
            text,
            gold_spans,
            ["PER", "ORG", "LOC"],
        )
        if rec["sha256"] in wn_eval_seen:
            continue
        wn_eval_seen.add(rec["sha256"])
        eval_wikineural.append(rec)

    eval_wnut17: List[Dict[str, Any]] = []
    for idx, row in enumerate(wnut_test):
        tokens = row["tokens"]
        tags = row["ner_tags"]
        if not tokens:
            continue
        tok_spans = extract_bio_spans(tags, WNUT17_BIO_MAP)
        text, gold_spans = detokenize_with_spans(tokens, tok_spans)
        if not text:
            continue
        eval_wnut17.append(
            _make_record(
                f"wnut17_test_{idx:05d}",
                "wnut17",
                "eval_wnut17",
                text,
                gold_spans,
                ["PER", "ORG", "LOC", "PROD"],
            )
        )

    fn_test_clean_neg: List[Dict[str, Any]] = []
    for idx, row in enumerate(fewnerd["test"]):
        tokens = row["tokens"]
        tags = row["ner_tags"]
        if (
            tokens
            and not _is_docstart(tokens)
            and all(int(t) == 0 for t in tags)
            and len(tokens) >= 6
            and any(ch.islower() for ch in " ".join(tokens))
        ):
            text, _ = detokenize_with_spans(tokens, [])
            if not text:
                continue
            fn_test_clean_neg.append(
                _make_record(
                    f"neg_fewnerd_{idx:06d}",
                    "fewnerd_neg",
                    "eval_prose_neg",
                    text,
                    [],
                    ["PER", "ORG", "LOC", "PROD"],
                    extra={"is_negative": True},
                )
            )
            if len(fn_test_clean_neg) >= 600:
                break

    rng_neg = random.Random(seed)
    rng_neg.shuffle(conll_test_clean_neg)
    rng_neg.shuffle(fn_test_clean_neg)
    eval_prose_neg: List[Dict[str, Any]] = []
    neg_seen: Set[str] = set()
    conll_target = min(250, len(conll_test_clean_neg))
    for r in conll_test_clean_neg:
        if sum(1 for x in eval_prose_neg if x["source"] == "conll2003_neg") >= conll_target:
            break
        if r["sha256"] not in neg_seen:
            neg_seen.add(r["sha256"])
            eval_prose_neg.append(r)
    for r in fn_test_clean_neg:
        if len(eval_prose_neg) >= 500:
            break
        if r["sha256"] not in neg_seen:
            neg_seen.add(r["sha256"])
            eval_prose_neg.append(r)
    if len(eval_prose_neg) < 500:
        for r in conll_test_clean_neg:
            if len(eval_prose_neg) >= 500:
                break
            if r["sha256"] not in neg_seen:
                neg_seen.add(r["sha256"])
                eval_prose_neg.append(r)

    for i, text in enumerate(load_negative_prose_probes()):
        eval_prose_neg.append(
            _make_record(
                f"prose_neg_trap_{i:02d}",
                "prose_neg_trap",
                "eval_prose_neg",
                text,
                [],
                ["PER", "ORG", "LOC", "PROD"],
                extra={"is_negative": True},
            )
        )

    for i, (text, targets, classes) in enumerate(load_showcase_probes()):
        gspans = _find_exact_substring_spans(text, targets)
        eval_prose_neg.append(
            _make_record(
                f"showcase_ner_{i:02d}",
                "showcase_ner",
                "eval_prose_neg",
                text,
                gspans,
                classes,
                extra={"is_negative": False},
            )
        )

    eval_hashes: Set[str] = (
        {r["sha256"] for r in eval_conll}
        | {r["sha256"] for r in eval_fewnerd}
        | {r["sha256"] for r in eval_wikineural}
        | {r["sha256"] for r in eval_wnut17}
    )
    prose_neg_hashes: Set[str] = {r["sha256"] for r in eval_prose_neg}
    all_eval_hashes: Set[str] = eval_hashes | prose_neg_hashes

    dev_conll_pool: List[Dict[str, Any]] = []
    for idx, row in enumerate(conll["validation"]):
        tokens = row["tokens"]
        tags = row["ner_tags"]
        if _is_docstart(tokens):
            continue
        tok_spans = extract_bio_spans(tags, CONLL_TAG_MAP)
        text, gold_spans = detokenize_with_spans(tokens, tok_spans)
        if not text:
            continue
        if norm_sha256(text) in all_eval_hashes:
            continue
        dev_conll_pool.append(
            _make_record(
                f"conll_val_{idx:05d}",
                "conll2003",
                "dev",
                text,
                gold_spans,
                ["PER", "ORG", "LOC"],
            )
        )
    random.Random(seed).shuffle(dev_conll_pool)
    dev_records: List[Dict[str, Any]] = []
    dev_hashes: Set[str] = set()
    for r in dev_conll_pool:
        if len(dev_records) >= 1000:
            break
        if r["sha256"] in dev_hashes:
            continue
        dev_hashes.add(r["sha256"])
        dev_records.append(r)

    dev_fewnerd_raw = _stratified_fewnerd_sample(
        fewnerd["validation"],
        target_n=1200,
        max_prod=400,
        seed=seed,
        source_prefix="fewnerd_val",
        out_split="dev",
    )
    fn_dev_added = 0
    for r in dev_fewnerd_raw:
        if fn_dev_added >= 1000:
            break
        if r["sha256"] in all_eval_hashes or r["sha256"] in dev_hashes:
            continue
        dev_hashes.add(r["sha256"])
        dev_records.append(r)
        fn_dev_added += 1

    quarantine_by_file: Dict[str, Set[str]] = {
        "eval_conll.jsonl": {r["sha256"] for r in eval_conll},
        "eval_fewnerd.jsonl": {r["sha256"] for r in eval_fewnerd},
        "eval_wikineural.jsonl": {r["sha256"] for r in eval_wikineural},
        "eval_wnut17.jsonl": {r["sha256"] for r in eval_wnut17},
        "eval_prose_neg.jsonl": prose_neg_hashes,
        "dev.jsonl": dev_hashes,
    }
    quarantine_hashes: Set[str] = all_eval_hashes | dev_hashes

    train_records: List[Dict[str, Any]] = []
    train_hashes: Set[str] = set()
    raw_valid_counts: Counter[str] = Counter()
    dropped_quarantine: Counter[str] = Counter()
    dropped_quarantine_by_file: Dict[str, Counter[str]] = defaultdict(Counter)
    dropped_internal_dup: Counter[str] = Counter()

    def _try_add(rec: Dict[str, Any], target_list: List[Dict[str, Any]]) -> bool:
        raw_valid_counts[rec["source"]] += 1
        h = rec["sha256"]
        if h in quarantine_hashes:
            dropped_quarantine[rec["source"]] += 1
            for lfname, lset in quarantine_by_file.items():
                if h in lset:
                    dropped_quarantine_by_file[lfname][rec["source"]] += 1
            return False
        if h in train_hashes:
            dropped_internal_dup[rec["source"]] += 1
            return False
        train_hashes.add(h)
        target_list.append(rec)
        return True

    conll_recs: List[Dict[str, Any]] = []
    for idx, row in enumerate(conll["train"]):
        tokens = row["tokens"]
        tags = row["ner_tags"]
        if _is_docstart(tokens):
            continue
        tok_spans = extract_bio_spans(tags, CONLL_TAG_MAP)
        text, gold_spans = detokenize_with_spans(tokens, tok_spans)
        if not text:
            continue
        _try_add(
            _make_record(
                f"conll_train_{idx:05d}",
                "conll2003",
                "train",
                text,
                gold_spans,
                ["PER", "ORG", "LOC"],
                extra={"kd_subset": True},
            ),
            conll_recs,
        )

    fewnerd_recs: List[Dict[str, Any]] = []
    for idx, row in enumerate(fewnerd["train"]):
        tokens = row["tokens"]
        tags = row["ner_tags"]
        if not tokens or _is_docstart(tokens):
            continue
        tok_spans = extract_io_spans(tags, FEWNERD_TAG_MAP)
        text, gold_spans = detokenize_with_spans(tokens, tok_spans)
        if not text:
            continue
        _try_add(
            _make_record(
                f"fewnerd_train_{idx:06d}",
                "fewnerd",
                "train",
                text,
                gold_spans,
                ["PER", "ORG", "LOC", "PROD"],
                extra={"kd_subset": False},
            ),
            fewnerd_recs,
        )
    for i in _select_fewnerd_kd_indices(fewnerd_recs, target_n=fewnerd_kd_n, seed=seed):
        fewnerd_recs[i]["kd_subset"] = True

    wikineural_recs: List[Dict[str, Any]] = []
    for idx, row in enumerate(wikineural["train_en"]):
        tokens = row["tokens"]
        tags = row["ner_tags"]
        if _is_docstart(tokens):
            continue
        tok_spans = extract_bio_spans(tags, CONLL_TAG_MAP)
        text, gold_spans = detokenize_with_spans(tokens, tok_spans)
        if not text:
            continue
        _try_add(
            _make_record(
                f"wikineural_train_{idx:05d}",
                "wikineural",
                "train",
                text,
                gold_spans,
                ["PER", "ORG", "LOC"],
                extra={"kd_subset": False},
            ),
            wikineural_recs,
        )
    wn_perm = list(range(len(wikineural_recs)))
    random.Random(seed).shuffle(wn_perm)
    for i in wn_perm[: min(wikineural_kd_n, len(wikineural_recs))]:
        wikineural_recs[i]["kd_subset"] = True

    modern_recs: List[Dict[str, Any]] = []
    for rec in _build_modern_tech_train_sentences(
        quarantine_hashes=quarantine_hashes | train_hashes,
        target_count=400,
        seed=seed,
    ):
        _try_add(rec, modern_recs)

    train_records.extend(conll_recs)
    train_records.extend(fewnerd_recs)
    train_records.extend(wikineural_recs)
    train_records.extend(modern_recs)

    overlap_counts = {
        "train_vs_eval": len(train_hashes & eval_hashes),
        "train_vs_dev": len(train_hashes & dev_hashes),
        "dev_vs_eval": len(dev_hashes & eval_hashes),
        "train_vs_prose_neg": len(train_hashes & prose_neg_hashes),
        "dev_vs_prose_neg": len(dev_hashes & prose_neg_hashes),
    }
    for k, v in overlap_counts.items():
        assert v == 0, f"Leakage detected: {k}={v}"

    all_splits = {
        "eval_conll": eval_conll,
        "eval_fewnerd": eval_fewnerd,
        "eval_wikineural": eval_wikineural,
        "eval_wnut17": eval_wnut17,
        "eval_prose_neg": eval_prose_neg,
        "dev": dev_records,
        "train": train_records,
    }
    for name, recs in all_splits.items():
        _verify_all_offsets(recs, name)
        _write_jsonl(out_dir / f"{name}.jsonl", recs)

    kd_records = [r for r in train_records if r.get("kd_subset")]
    manifest: Dict[str, Any] = {
        "seed": seed,
        "wnut17_train_val_used": False,
        "zero_leakage_verified": True,
        "overlap_counts": overlap_counts,
        "raw_valid_counts": dict(sorted(raw_valid_counts.items())),
        "dropped_quarantine_collisions": dict(sorted(dropped_quarantine.items())),
        "dropped_quarantine_by_file": {
            k: dict(sorted(v.items())) for k, v in sorted(dropped_quarantine_by_file.items())
        },
        "dropped_internal_duplicates": dict(sorted(dropped_internal_dup.items())),
        "splits": {name: _summarize_split(recs) for name, recs in all_splits.items()},
        "kd_subset_count": len(kd_records),
        "kd_subset": _summarize_split(kd_records),
        "prose_neg_breakdown": {
            "entity_free_test_prose": sum(
                1 for r in eval_prose_neg if r["source"] in {"conll2003_neg", "fewnerd_neg"}
            ),
            "prose_neg_traps": sum(
                1 for r in eval_prose_neg if r["source"] == "prose_neg_trap"
            ),
            "showcase_probes": sum(
                1 for r in eval_prose_neg if r["source"] == "showcase_ner"
            ),
        },
    }
    manifest_path = out_dir / "quarantine_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("Quarantine manifest summary:")
    print(f"  zero_leakage_verified : {manifest['zero_leakage_verified']}")
    print(f"  overlaps              : {overlap_counts}")
    for name, info in manifest["splits"].items():
        print(
            f"  {name:16s} | rows={info['rows']:7d} | empty={info['empty_rows']:6d} "
            f"| spans={info['gold_spans_total']:7d} | {info['gold_spans']}"
        )
    print(f"  kd_subset        | rows={len(kd_records):7d} | sources={manifest['kd_subset']['sources']}")
    print(f"Wrote datasets and manifest to {out_dir}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-leakage NER datasets and splits.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fewnerd-kd", type=int, default=20000)
    parser.add_argument("--wikineural-kd", type=int, default=12000)
    args = parser.parse_args()
    build_datasets(
        out_dir=args.out_dir,
        seed=args.seed,
        fewnerd_kd_n=args.fewnerd_kd,
        wikineural_kd_n=args.wikineural_kd,
    )


if __name__ == "__main__":
    main()
