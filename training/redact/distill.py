from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import re
import sys
import time
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from glimpsesans.struct_fst import (
    NUM_STRUCT_STATES,
    ST_ALNUM_LOW_ENT,
    ST_ALPHA_CAMEL,
    ST_ALPHA_HYPHEN_TI,
    ST_ALPHA_LOWER,
    ST_ALPHA_SYM,
    ST_ALPHA_TI_BOS,
    ST_ALPHA_TI_MID,
    ST_ALPHA_UPPER,
    ST_CARD_DASH,
    ST_CARD_RAW,
    ST_DECIMAL_NUM,
    ST_DIGITS_1_2,
    ST_DIGITS_3,
    ST_DIGITS_4,
    ST_DIGITS_5,
    ST_DIGITS_6_7,
    ST_DIGITS_8_12,
    ST_DIGITS_13_14,
    ST_DIGITS_15,
    ST_DIGITS_DASH,
    ST_EMAIL,
    ST_ENT_HEX_LONG,
    ST_ENT_HIGH_MIXED,
    ST_ENT_HIGH_SYM,
    ST_ENT_VOWELLESS_ALNUM,
    ST_IBAN_LIKE,
    ST_IPV4,
    ST_IPV6,
    ST_ISO_DATE,
    ST_KEYVAL_TOK,
    ST_MAC,
    ST_NON_CAND,
    ST_PHONE_3_3_4,
    ST_PHONE_3_4,
    ST_PHONE_E164,
    ST_SECRET_PFX,
    ST_SLASH_DATE,
    ST_SSN_DASH,
    ST_TYPED_ID_DASH,
    ST_UP_ALNUM_LONG,
    ST_UP_ALNUM_MED,
    ST_URL_LIKE,
    ST_YEAR_4,
    Token,
    is_pure_alpha_token,
    tokenize,
)
from glimpsesans.tasks.redact import (
    _merge_p1_groups,
    _pair_p1_tier,
    pack_capitalized_word_id,
    pack_lowercase_word_id,
)
from glimpsesans.xor_filter import (
    BIGRAM_HI_BITS,
    BIGRAM_LO_BITS,
    BIGRAM_MAX_HUB_DEGREE,
    BIGRAM_XLC_BITS,
    BigramXorBloomierFilter,
    UNIGRAM_HI_BITS,
    UNIGRAM_LO_BITS,
    UNIGRAM_XLC_BITS,
    XorBloomierFilter,
    fold_latin_alpha,
    fold_latin_keep_case,
    select_xor_primes,
)
from training.redact.prepare_datasets import load_redact_negative_traps

MODEL_FORMAT = "glimpsesans-redact-1"
TASK_NAME = "redact"

DATA_DIR = REPO_ROOT / "training" / "data" / "redact"
TRAIN_PATH = DATA_DIR / "train.jsonl.gz"
TEACHER_TRAIN_PATH = DATA_DIR / "teacher_train.jsonl.gz"
VAL_PATH = DATA_DIR / "val.jsonl.gz"
TEACHER_VAL_PATH = DATA_DIR / "teacher_val.jsonl.gz"
OUT_MODEL_PATH = REPO_ROOT / "model" / "redact_model.json.gz"

CLASSES: Tuple[str, ...] = ("PERSON", "CONTACT", "GOV-ID", "FIN-PAY", "MEDICAL", "SECRET")
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
CLASS_SAMPLE_WEIGHTS: Tuple[float, ...] = (1.5, 1.5, 2.3, 2.2, 2.1, 2.8)
NUM_CLASSES = 6

MAX_XOR_WORD_LEN = 16

CAP_NUM_GZ = 16
CAP_NUM_SH = 4
CAP_NUM_AF = 16
CAP_TOTAL = CAP_NUM_GZ * CAP_NUM_SH * CAP_NUM_AF

LC_CAND_OFFSET = CAP_TOTAL
LC_NUM_LCP = 4
LC_CAND_TOTAL = CAP_NUM_GZ * LC_NUM_LCP * CAP_NUM_AF

CTX_OFFSET = LC_CAND_OFFSET + LC_CAND_TOTAL
CT_FIXED_KEYS: Tuple[str, ...] = (
    "OTHER",
    "BOS",
    "COMMA",
    "COLON",
    "PAREN_OPEN",
    "PAREN_CLOSE",
    "HYPHEN",
    "AMP",
    "SEP",
    "HASH",
    "DOLLAR",
    "STRUCT_CAND",
    "LC_CAMEL",
)
CT_FIXED: Dict[str, int] = {k: CTX_OFFSET + i for i, k in enumerate(CT_FIXED_KEYS)}
CT_OTHER_ID = CT_FIXED["OTHER"]
BOS_ID = CT_FIXED["BOS"]
CT_STRUCT_CAND_ID = CT_FIXED["STRUCT_CAND"]
CT_LC_CAMEL_ID = CT_FIXED["LC_CAMEL"]
CT_WORDS_OFFSET = CTX_OFFSET + len(CT_FIXED_KEYS)

SHAPE_FROM_STF: Dict[int, int] = {
    ST_ALPHA_TI_BOS: 0,
    ST_ALPHA_TI_MID: 1,
    ST_ALPHA_UPPER: 2,
    ST_ALPHA_CAMEL: 3,
}

P1_ACTIVE_STATES = 1 + NUM_CLASSES * 4
P1_NON_CAND_MAP: Dict[str, int] = {
    "OTHER": P1_ACTIVE_STATES + 0,
    "COMMA": P1_ACTIVE_STATES + 1,
    "COLON": P1_ACTIVE_STATES + 2,
    "PAREN_OPEN": P1_ACTIVE_STATES + 3,
    "PAREN_CLOSE": P1_ACTIVE_STATES + 4,
    "HYPHEN": P1_ACTIVE_STATES + 5,
    "AMP": P1_ACTIVE_STATES + 6,
    "SEP": P1_ACTIVE_STATES + 7,
    "HASH": P1_ACTIVE_STATES + 8,
    "DOLLAR": P1_ACTIVE_STATES + 9,
    "BOS": P1_ACTIVE_STATES + 10,
}
P1_BOS_ID = P1_NON_CAND_MAP["BOS"]
P1_TOTAL_STATES = P1_ACTIVE_STATES + 11

ACC_MIN = 0
ACC_MAX = 127
ACC_CENTER = 64
LEAF_MIN = -8
LEAF_MAX = 8
TREE_DEPTH = 7

BIO_ACC_MIN = 0
BIO_ACC_MAX = 63
BIO_ACC_CENTER = 32
BIO_LEAF_MIN = -4
BIO_LEAF_MAX = 4
BIO_DEPTH = 6

W_OFFSETS: Tuple[int, ...] = (-3, -2, -1, 0, 1, 2)
STF_OFFSETS: Tuple[int, ...] = (-2, -1, 0, 1, 2)
BG_OFFSETS: Tuple[int, ...] = (-1, 0, 1)
P2_P1_OFFSETS: Tuple[int, ...] = (-3, -2, -1, 1, 2, 3)

P1_FEAT_NAMES: List[str] = [
    "w-3", "w-2", "w-1", "w0", "w+1", "w+2",
    "stf-2", "stf-1", "stf0", "stf+1", "stf+2",
    "bg-1", "bg0", "bg+1",
]
P2_FEAT_NAMES: List[str] = P1_FEAT_NAMES + [
    "p1-3", "p1-2", "p1-1", "p1+1", "p1+2", "p1+3",
]
BIO_SPLIT_FEAT_NAMES: List[str] = [
    "w-2", "w-1", "w0", "w+1",
    "stf-1", "stf0",
    "bg0",
    "p2-1", "p20", "p2+1",
]

UNIGRAM_CLASS_NAMES: List[str] = [
    "NONE",
    "STOP_NON_PII",
    "ORG_HEAD",
    "CTX_PII_CAP",
    "PER_STRONG",
    "PER_MED",
    "CNT_ADDR_WORD",
    "CNT_ADDR_SUFFIX",
    "GOV_LEX",
    "FIN_LEX",
    "MED_LEX",
    "SEC_LEX",
    "AMB_PER_CNT",
    "AMB_PER_ORG",
    "AMB_FIN_GOV",
    "AMB_CNT_OTHER",
]

BIGRAM_CLASS_NAMES: List[str] = [
    "BG_NONE",
    "BG_STOP_NON_PII",
    "BG_ORG_NEG",
    "BG_CTX_PII_PAIR",
    "BG_PER_PURE",
    "BG_CNT_ADDR_PURE",
    "BG_CNT_STREET_SFX",
    "BG_GOV_PURE",
    "BG_FIN_PURE",
    "BG_MED_PURE",
    "BG_SEC_PURE",
    "BG_PER_CTX",
    "BG_CNT_CTX",
    "BG_MED_CTX",
    "BG_FIN_GOV_CTX",
    "BG_MULTI_PURE",
]

CURATED_PII_TRIGGERS: Tuple[str, ...] = (
    "dob", "birth", "born", "birthdate", "ssn", "social", "security",
    "mrn", "patient", "medical", "health", "beneficiary", "biometric",
    "account", "acct", "routing", "aba", "iban", "swift", "bic",
    "card", "credit", "debit", "visa", "mastercard", "amex", "cvv", "cvc",
    "pin", "password", "passwd", "pwd", "passcode", "secret", "token",
    "apikey", "key", "cookie", "auth", "device", "imei",
    "email", "phone", "tel", "mobile", "cell", "fax",
    "address", "street", "avenue", "ave", "avenida", "blvd", "road", "rd",
    "lane", "ln", "drive", "dr", "suite", "apt", "calle",
    "passport", "license", "plate", "vin", "vehicle", "tax", "ein", "tin",
    "ip", "mac", "name", "contact", "call", "live", "resides", "dear",
    "signed", "donor", "applicant", "driver", "holder", "owner",
    "record", "number", "identifier", "db",
)

CURATED_SUPPRESSORS: Tuple[str, ...] = (
    "invoice", "shipped", "shipping", "dated", "effective", "expires",
    "updated", "posted", "deadline", "meeting", "bytes", "kb", "mb", "gb",
    "ms", "port", "room", "pages", "units", "price", "total", "cost",
    "order", "qty", "version", "publication", "visit", "issuance",
    "inc", "llc", "ltd", "corp", "logistics",
    "agency", "bank", "university", "systems", "solutions", "group",
    "technologies", "company", "dept", "department", "services", "insurance",
    "hospital", "clinic", "tracking", "status", "error", "code", "section",
    "page", "warehouse", "branch", "regional",
)

CURATED_FUNCTION_WORDS: Tuple[str, ...] = (
    "of", "the", "and", "for", "in", "at", "on", "is", "are", "was",
    "my", "your", "our", "his", "her", "to", "by", "from", "with", "as",
    "or", "be", "mr", "mrs", "ms", "prof", "a", "i",
    "down", "up", "out", "off", "over", "through", "into",
    "every", "all", "an", "this", "that", "these", "those",
)

CURATED_CI_CONTEXT_WORDS: Tuple[str, ...] = (
    "dob", "birth", "born", "birthdate", "ssn", "social", "security",
    "mrn", "patient", "medical", "health", "beneficiary", "biometric",
    "account", "acct", "routing", "aba", "iban", "swift", "bic",
    "card", "credit", "debit", "visa", "mastercard", "amex", "cvv", "cvc",
    "pin", "password", "passwd", "pwd", "passcode", "secret", "token",
    "apikey", "key", "cookie", "auth", "device", "imei",
    "email", "phone", "tel", "mobile", "cell", "fax", "address",
    "passport", "license", "plate", "vin", "vehicle", "tax", "ein", "tin",
    "ip", "mac", "record", "number", "identifier", "driver", "applicant",
    "donor", "holder", "owner", "db",
    "invoice", "shipped", "dated", "effective", "expires", "updated",
    "posted", "deadline", "meeting", "bytes", "port", "room", "pages",
    "units", "price", "total", "order", "version", "publication", "visit",
    "issuance", "tracking", "status", "error", "section", "warehouse",
)

CURATED_PER_HOMOGRAPHS: Set[str] = {
    "chase", "mark", "grant", "bill", "will", "rob", "bob", "pat", "sue",
    "drew", "wade", "reed", "miles", "rose", "grace", "dawn", "hope", "joy",
    "faith", "frank", "jack", "dean", "page", "ward", "art", "ray", "cash",
    "rich", "brown", "white", "green", "black", "young", "king", "hill",
    "wood", "stone", "clear", "bright", "swift", "brook", "clay", "cliff",
    "cole", "dale", "don", "earl", "ford", "gale", "gene", "glen", "guy",
    "hart", "holly", "iris", "ivy", "jade", "jay", "june", "lane", "lee",
    "lily", "mason", "max", "may", "moss", "olive", "opal", "park", "pearl",
    "penny", "pierce", "piper", "quinn", "rain", "raven", "robin", "ruby",
    "sage", "sandy", "sky", "sterling", "summer", "taylor", "terry",
    "victor", "violet", "wren",
}

CURATED_ORG_HEADS: Set[str] = {
    "logistics", "agency", "bank", "systems", "solutions", "university",
    "technologies", "technology", "company", "corp", "corporation", "inc",
    "incorporated", "llc", "ltd", "limited", "plc", "gmbh", "group",
    "holdings", "partners", "ventures", "capital", "services", "service",
    "insurance", "hospital", "clinic", "department", "dept", "bureau",
    "office", "commission", "committee", "council", "board", "institute",
    "academy", "college", "school", "foundation", "association", "warehouse",
    "branch", "regional", "global", "international", "enterprises", "industries",
    "analytics", "software", "networks", "telecom", "consulting", "advisors",
    "associates", "airlines", "motors", "pharma", "studios", "media",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
}

CURATED_PII_CAP_TRIGGERS: Set[str] = {
    "dob", "ssn", "mrn", "cvv", "cvc", "pin", "iban", "swift", "bic", "aba",
    "ein", "tin", "vin", "imei", "acct", "account", "routing", "pwd", "passwd",
    "password", "passcode", "apikey", "secret", "token", "email", "phone",
    "tel", "fax", "mobile", "cell", "passport", "license", "plate", "birth",
    "born", "patient", "beneficiary", "biometric", "card", "visa", "amex",
    "mastercard", "address", "name", "contact", "cookie", "auth", "device",
}

CURATED_STREET_SUFFIXES: Set[str] = {
    "street", "st", "avenue", "ave", "avenida", "boulevard", "blvd", "road",
    "rd", "lane", "ln", "drive", "dr", "suite", "ste", "apt", "apartment",
    "calle", "plaza", "court", "ct", "courts", "ports", "springs", "unions",
    "divide", "edge", "island", "centre", "way", "place", "pl", "highway",
    "hwy", "route", "rte", "circle", "cir", "trail", "trl", "parkway", "pkwy",
    "heights", "manor", "terrace", "ter", "square", "sq", "meadows", "gardens",
    "grove", "ridge", "view", "crossing", "alley", "loop", "path", "walk",
    "row", "close", "mews", "crescent", "estates",
}

CURATED_NON_PII_PLACES: Set[str] = {
    "berlin", "paris", "london", "tokyo", "rome", "madrid", "vienna", "dublin",
    "sydney", "toronto", "chicago", "boston", "seattle", "denver", "dallas",
    "houston", "miami", "atlanta", "phoenix", "portland", "detroit", "munich",
    "zurich", "amsterdam", "prague", "brussels", "lisbon", "athens", "cairo",
    "mumbai", "delhi", "seoul", "singapore", "beijing", "shanghai", "osaka",
    "montreal", "vancouver", "melbourne", "auckland", "europe", "asia", "africa",
    "america", "california", "texas", "florida", "illinois", "ohio", "virginia",
    "michigan", "oregon", "nevada", "arizona", "colorado", "alabama", "alaska",
    "hawaii", "indiana", "iowa", "kansas", "kentucky", "maine", "maryland",
    "minnesota", "missouri", "montana", "nebraska", "oklahoma", "utah",
    "vermont", "wisconsin", "wyoming",
}

NON_ENT_SUFFIXES: List[str] = [
    "ings", "tion", "sion", "ment", "ness", "able", "ible", "ship", "hood",
    "ward", "wise", "ing", "ful", "less", "ous", "ive", "ize", "ise", "ers", "ed",
]

TRIGGER_DOB: Set[str] = {"dob", "birth", "born", "birthdate"}
TRIGGER_SSN_GOV: Set[str] = {
    "ssn", "social", "security", "passport", "license", "plate", "vin",
    "vehicle", "tax", "ein", "tin", "driver", "number", "identifier",
}
TRIGGER_MED: Set[str] = {
    "mrn", "patient", "medical", "health", "beneficiary", "biometric",
    "donor", "record", "applicant",
}
TRIGGER_FIN: Set[str] = {
    "account", "acct", "routing", "aba", "iban", "swift", "bic", "card",
    "credit", "debit", "visa", "mastercard", "amex", "cvv", "cvc", "pin",
    "holder", "number",
}
TRIGGER_SEC: Set[str] = {
    "password", "passwd", "pwd", "passcode", "secret", "token", "apikey",
    "key", "cookie", "auth", "device", "imei", "ip", "mac", "db", "identifier",
}
TRIGGER_CNT: Set[str] = {
    "email", "phone", "tel", "mobile", "cell", "fax", "contact", "call",
    "live", "resides", "address", "ip", "mac",
}
TRIGGER_ADDR: Set[str] = {"street", "avenue", "ave", "avenida", "blvd", "road", "rd", "lane", "ln", "drive", "dr", "suite", "apt", "calle"}
TRIGGER_PER: Set[str] = {"name", "dear", "signed", "patient", "donor", "applicant", "driver", "holder", "owner", "mr", "mrs", "ms", "prof"}
SUPPRESS_DATE: Set[str] = {
    "invoice", "shipped", "shipping", "dated", "effective", "expires",
    "updated", "posted", "deadline", "meeting", "publication", "visit",
    "issuance",
}
BOS_VERB_FOLLOWERS: Set[str] = {
    "down", "up", "out", "off", "over", "through", "into",
    "every", "all", "an", "this", "that", "these", "those",
    "the", "a", "my", "your", "our", "his", "her",
}

FONT_CLASS_SPECS: List[Dict[str, Any]] = [
    {
        "key": "per",
        "label": "PERSON",
        "disable_feature": "NPER",
        "solid": False,
        "light": [[132, 36, 78, 255], [196, 82, 130, 255], [252, 234, 242, 255], [115, 28, 66, 255]],
        "dark": [[246, 154, 194, 255], [198, 86, 134, 255], [64, 22, 40, 255], [253, 202, 224, 255]],
    },
    {
        "key": "cnt",
        "label": "CONTACT",
        "disable_feature": "NCNT",
        "solid": False,
        "light": [[28, 62, 156, 255], [74, 112, 214, 255], [232, 238, 254, 255], [22, 51, 134, 255]],
        "dark": [[144, 174, 255, 255], [84, 120, 218, 255], [24, 38, 78, 255], [198, 214, 255, 255]],
    },
    {
        "key": "gov",
        "label": "GOV-ID",
        "disable_feature": "NGOV",
        "solid": False,
        "light": [[14, 102, 74, 255], [46, 160, 124, 255], [224, 247, 239, 255], [10, 84, 60, 255]],
        "dark": [[110, 224, 186, 255], [52, 164, 128, 255], [18, 56, 44, 255], [178, 240, 218, 255]],
    },
    {
        "key": "fin",
        "label": "FIN-PAY",
        "disable_feature": "NFIN",
        "solid": False,
        "light": [[156, 50, 18, 255], [208, 92, 46, 255], [254, 237, 229, 255], [142, 42, 12, 255]],
        "dark": [[255, 166, 128, 255], [230, 112, 68, 255], [68, 28, 16, 255], [255, 208, 186, 255]],
    },
    {
        "key": "med",
        "label": "MEDICAL",
        "disable_feature": "NMED",
        "solid": False,
        "light": [[138, 84, 8, 255], [192, 126, 28, 255], [254, 245, 222, 255], [120, 70, 4, 255]],
        "dark": [[252, 202, 102, 255], [224, 168, 60, 255], [64, 44, 12, 255], [255, 228, 168, 255]],
    },
    {
        "key": "sec",
        "label": "SECRET",
        "disable_feature": "NSEC",
        "solid": False,
        "light": [[96, 42, 142, 255], [144, 80, 198, 255], [242, 232, 254, 255], [82, 32, 124, 255]],
        "dark": [[204, 162, 248, 255], [176, 120, 232, 255], [48, 22, 74, 255], [228, 202, 255, 255]],
    },
]

CLASSIFIED_PALETTE_QUAD: List[List[int]] = [
    [28, 27, 24, 255],
    [20, 20, 19, 255],
    [235, 235, 232, 255],
    [28, 27, 24, 255],
]


@dataclass
class AffixMatcher:
    default_cluster: int
    non_ent_cluster: int
    short_cluster: int
    short_len_max: int
    suffix_table: List[Tuple[str, int]]
    prefix_table: List[Tuple[str, int]]


@dataclass
class EncodedCorpus:
    rows: List[Dict[str, Any]]
    tokens_list: List[List[Token]]
    w_list: List[List[int]]
    stf_list: List[List[int]]
    bg_list: List[List[int]]
    cand_sent_idx: np.ndarray
    cand_tok_idx: np.ndarray
    X_w: np.ndarray
    X_w_noxor: np.ndarray
    X_stf: np.ndarray
    X_bg: np.ndarray
    y_gold: np.ndarray
    y_kd: np.ndarray
    gold_span_id: np.ndarray
    sample_w: np.ndarray
    is_seen_uni: np.ndarray
    fold_ids: np.ndarray


def _open_text_read(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _write_json_auto(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
    else:
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)


def _load_jsonl(path: Path, max_rows: Optional[int] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with _open_text_read(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_rows is not None and len(rows) >= max_rows:
                break
    return rows


def load_rows_and_teacher(
    data_path: Path,
    teacher_path: Optional[Path],
    max_rows: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    rows = _load_jsonl(data_path, max_rows=max_rows)
    teacher_by_sha: Dict[str, Dict[str, Any]] = {}
    if teacher_path is not None and teacher_path.exists():
        wanted = {str(r["sha256"]) for r in rows if "sha256" in r}
        with _open_text_read(teacher_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rt = json.loads(line)
                sha = str(rt.get("sha256", ""))
                if sha in wanted:
                    teacher_by_sha[sha] = rt
    return rows, teacher_by_sha


def _fold_token(tok: Token) -> Tuple[str, str]:
    fc = fold_latin_keep_case(tok.text)
    fl = fold_latin_alpha(tok.text)
    return fc, fl


def _is_pure_ascii_alpha(word: str) -> bool:
    return bool(word) and word.isascii() and word.isalpha()


def _prepare_affix_matcher(raw: Mapping[str, Any]) -> AffixMatcher:
    non_ent_c = int(raw["non_ent_cluster"])
    non_ent_sfx = [(str(s).lower(), non_ent_c) for s in raw["non_ent_suffixes"]]
    sfx = [(str(s).lower(), int(c)) for s, c in raw["suffixes"]]
    combined = sorted(non_ent_sfx + sfx, key=lambda x: (-len(x[0]), x[0]))
    seen_s: Set[str] = set()
    sfx_table: List[Tuple[str, int]] = []
    for sw, cid in combined:
        if sw in seen_s or not _is_pure_ascii_alpha(sw):
            continue
        seen_s.add(sw)
        sfx_table.append((sw, cid))

    pfx_raw = sorted([(str(p).lower(), int(c)) for p, c in raw["prefixes"]], key=lambda x: (-len(x[0]), x[0]))
    seen_p: Set[str] = set()
    pfx_table: List[Tuple[str, int]] = []
    for pw, cid in pfx_raw:
        if pw in seen_p or not _is_pure_ascii_alpha(pw):
            continue
        seen_p.add(pw)
        pfx_table.append((pw, cid))

    return AffixMatcher(
        default_cluster=int(raw["default_cluster"]),
        non_ent_cluster=non_ent_c,
        short_cluster=int(raw["short_cluster"]),
        short_len_max=int(raw["short_len_max"]),
        suffix_table=sfx_table,
        prefix_table=pfx_table,
    )


def compute_affix(folded_lower: str, matcher: AffixMatcher) -> int:
    n = len(folded_lower)
    if 2 <= n <= matcher.short_len_max:
        return matcher.short_cluster
    for sw, cid in matcher.suffix_table:
        if n > len(sw) and folded_lower.endswith(sw):
            return cid
    for pw, cid in matcher.prefix_table:
        if n > len(pw) and folded_lower.startswith(pw):
            return cid
    return matcher.default_cluster


def build_affix_rules(
    rows: Sequence[Mapping[str, Any]],
    tokens_list: Sequence[Sequence[Token]],
    *,
    min_count: int = 12,
    max_suffixes: int = 72,
    max_prefixes: int = 40,
) -> Dict[str, Any]:
    sfx_counts: Dict[str, np.ndarray] = {}
    pfx_counts: Dict[str, np.ndarray] = {}
    sfx_tot: Counter[str] = Counter()
    pfx_tot: Counter[str] = Counter()

    for row, toks in zip(rows, tokens_list):
        spans = row["spans"]
        for tok in toks:
            if tok.is_punct or tok.struct_state == ST_SECRET_PFX or not is_pure_alpha_token(tok.text):
                continue
            fl = fold_latin_alpha(tok.text)
            if len(fl) < 4 or not _is_pure_ascii_alpha(fl):
                continue
            cls_slot = NUM_CLASSES
            for sp in spans:
                if tok.start < int(sp["end"]) and tok.end > int(sp["start"]):
                    ci = CLASS_TO_IDX.get(str(sp["label"]))
                    if ci is not None:
                        cls_slot = ci
                        break
            for ln in (4, 3, 2):
                if len(fl) > ln:
                    sw = fl[-ln:]
                    sfx_tot[sw] += 1
                    arr = sfx_counts.get(sw)
                    if arr is None:
                        arr = np.zeros(NUM_CLASSES + 1, dtype=np.float64)
                        sfx_counts[sw] = arr
                    arr[cls_slot] += 1.0
                    pw = fl[:ln]
                    pfx_tot[pw] += 1
                    parr = pfx_counts.get(pw)
                    if parr is None:
                        parr = np.zeros(NUM_CLASSES + 1, dtype=np.float64)
                        pfx_counts[pw] = parr
                    parr[cls_slot] += 1.0

    non_ent_set = set(NON_ENT_SUFFIXES)

    def _assign_cluster(vec: np.ndarray) -> int:
        tot = float(vec.sum())
        if tot < 1.0:
            return 0
        ent_tot = float(vec[:NUM_CLASSES].sum())
        ent_rate = ent_tot / tot
        if ent_rate < 0.08:
            return 1
        top_c = int(np.argmax(vec[:NUM_CLASSES]))
        top_p = float(vec[top_c]) / max(ent_tot, 1e-9)
        if ent_rate >= 0.40 and top_p >= 0.60:
            return 3 + top_c
        if ent_rate >= 0.18 and top_p >= 0.45:
            return 9 + top_c
        if ent_rate >= 0.25:
            return 15
        return 1

    sfx_ranked: List[Tuple[float, str, int]] = []
    for sw, tot in sfx_tot.items():
        if tot < min_count or sw in non_ent_set:
            continue
        vec = sfx_counts[sw]
        cid = _assign_cluster(vec)
        if cid == 0:
            continue
        ent_rate = float(vec[:NUM_CLASSES].sum()) / float(tot)
        score = math.log1p(tot) * (0.4 + abs(ent_rate - 0.15) * 3.0 + (0.15 if len(sw) >= 3 else 0.0))
        sfx_ranked.append((score, sw, cid))
    sfx_ranked.sort(key=lambda x: (-x[0], -len(x[1]), x[1]))
    suffixes = [[sw, cid] for _, sw, cid in sfx_ranked[:max_suffixes]]

    pfx_ranked: List[Tuple[float, str, int]] = []
    for pw, tot in pfx_tot.items():
        if tot < min_count:
            continue
        vec = pfx_counts[pw]
        cid = _assign_cluster(vec)
        if cid == 0:
            continue
        ent_rate = float(vec[:NUM_CLASSES].sum()) / float(tot)
        score = math.log1p(tot) * (0.4 + abs(ent_rate - 0.15) * 3.0 + (0.15 if len(pw) >= 3 else 0.0))
        pfx_ranked.append((score, pw, cid))
    pfx_ranked.sort(key=lambda x: (-x[0], -len(x[1]), x[1]))
    prefixes = [[pw, cid] for _, pw, cid in pfx_ranked[:max_prefixes]]

    return {
        "default_cluster": 0,
        "non_ent_cluster": 1,
        "short_cluster": 2,
        "short_len_max": 3,
        "non_ent_suffixes": list(NON_ENT_SUFFIXES),
        "suffixes": suffixes,
        "prefixes": prefixes,
    }


def build_context_triggers(
    rows: Sequence[Mapping[str, Any]],
    tokens_list: Sequence[Sequence[Token]],
    max_words: int = 240,
) -> Dict[str, Any]:
    ordered: List[str] = []
    seen: Set[str] = set()

    for group in (CURATED_FUNCTION_WORDS, CURATED_PII_TRIGGERS, CURATED_SUPPRESSORS):
        for w in group:
            lw = w.lower()
            if lw not in seen and _is_pure_ascii_alpha(lw):
                seen.add(lw)
                ordered.append(lw)

    if len(ordered) > max_words:
        ordered = ordered[:max_words]
        seen = set(ordered)

    adj_counts: Counter[str] = Counter()
    bg_counts: Counter[str] = Counter()
    for row, toks in zip(rows, tokens_list):
        spans = row["spans"]
        T = len(toks)
        in_pii = [False] * T
        for ti, tok in enumerate(toks):
            if tok.is_punct:
                continue
            for sp in spans:
                if tok.start < int(sp["end"]) and tok.end > int(sp["start"]):
                    in_pii[ti] = True
                    break
        for ti, tok in enumerate(toks):
            if tok.is_punct or tok.struct_state != ST_ALPHA_LOWER:
                continue
            fl = fold_latin_alpha(tok.text)
            if not _is_pure_ascii_alpha(fl) or fl in seen or len(fl) < 2 or len(fl) > 12:
                continue
            bg_counts[fl] += 1
            near = False
            for o in (-2, -1, 1, 2):
                ni = ti + o
                if 0 <= ni < T and in_pii[ni]:
                    near = True
                    break
            if near and not in_pii[ti]:
                adj_counts[fl] += 1

    budget = max(0, max_words - len(ordered))
    if budget > 0:
        mined: List[Tuple[float, str]] = []
        for w, ac in adj_counts.items():
            if ac < 4:
                continue
            tot = bg_counts[w]
            pmi = math.log((ac + 0.5) / (tot + 5.0))
            mined.append((ac * max(0.05, 1.5 + pmi), w))
        mined.sort(key=lambda x: (-x[0], x[1]))
        for _, w in mined[:budget]:
            if w not in seen:
                seen.add(w)
                ordered.append(w)

    ordered.sort()
    word_to_id = {w: CT_WORDS_OFFSET + idx for idx, w in enumerate(ordered)}
    ci_word_to_id = {w: word_to_id[w] for w in sorted(set(CURATED_CI_CONTEXT_WORDS)) if w in word_to_id}
    return {
        "fixed": dict(CT_FIXED),
        "other_id": CT_OTHER_ID,
        "word_to_id": word_to_id,
        "ci_word_to_id": ci_word_to_id,
    }


def _collect_word_and_bigram_stats(
    rows: Sequence[Mapping[str, Any]],
    tokens_list: Sequence[Sequence[Token]],
    *,
    max_uni_keys: int = 48000,
    max_bi_pairs: int = 40000,
    min_uni_freq: int = 2,
    min_bi_freq: int = 2,
) -> Tuple[Dict[str, Tuple[int, int]], Dict[Tuple[str, str], int], Dict[Tuple[str, str], float]]:
    uni_cls = defaultdict(lambda: np.zeros(NUM_CLASSES, dtype=np.float64))
    uni_neg: Counter[str] = Counter()
    uni_tot: Counter[str] = Counter()
    uni_lc_ent: Counter[str] = Counter()
    uni_lc_tot: Counter[str] = Counter()
    uni_cap_tot: Counter[str] = Counter()
    uni_multi_per: Counter[str] = Counter()

    bi_cls = defaultdict(lambda: np.zeros(NUM_CLASSES, dtype=np.float64))
    bi_neg: Counter[Tuple[str, str]] = Counter()
    bi_tot: Counter[Tuple[str, str]] = Counter()
    bi_ctx_cls = defaultdict(lambda: np.zeros(NUM_CLASSES, dtype=np.float64))

    for row, toks in zip(rows, tokens_list):
        spans = row["spans"]
        T = len(toks)
        tok_cls = [-1] * T
        tok_fl = [""] * T
        tok_alpha_ok = [False] * T
        tok_is_lc = [False] * T
        tok_multi_per = [False] * T
        for ti, tok in enumerate(toks):
            if tok.is_punct:
                continue
            for sp in spans:
                if tok.start < int(sp["end"]) and tok.end > int(sp["start"]):
                    lbl_u = str(sp["label"])
                    ci = CLASS_TO_IDX.get(lbl_u)
                    if ci is not None:
                        tok_cls[ti] = ci
                        if ci == 0 and " " in str(sp.get("text", "")).strip():
                            tok_multi_per[ti] = True
                        break
            if tok.struct_state == ST_SECRET_PFX or not is_pure_alpha_token(tok.text):
                continue
            fl = fold_latin_alpha(tok.text)
            if 2 <= len(fl) <= MAX_XOR_WORD_LEN and _is_pure_ascii_alpha(fl):
                tok_fl[ti] = fl
                tok_alpha_ok[ti] = True
                tok_is_lc[ti] = tok.struct_state == ST_ALPHA_LOWER
                uni_tot[fl] += 1
                if tok_is_lc[ti]:
                    uni_lc_tot[fl] += 1
                else:
                    uni_cap_tot[fl] += 1
                ci = tok_cls[ti]
                if ci >= 0:
                    uni_cls[fl][ci] += 1.0
                    if tok_is_lc[ti]:
                        uni_lc_ent[fl] += 1
                    elif tok_multi_per[ti]:
                        uni_multi_per[fl] += 1
                else:
                    uni_neg[fl] += 1

        for ti in range(1, T):
            if not (tok_alpha_ok[ti - 1] and tok_alpha_ok[ti]):
                continue
            pair = (tok_fl[ti - 1], tok_fl[ti])
            bi_tot[pair] += 1
            cl = tok_cls[ti - 1]
            cr = tok_cls[ti]
            if cl >= 0 and cr >= 0 and cl == cr:
                bi_cls[pair][cl] += 1.0
            elif cl >= 0 and cr < 0:
                bi_ctx_cls[pair][cl] += 1.0
            elif cr >= 0 and cl < 0:
                bi_ctx_cls[pair][cr] += 1.0
            else:
                bi_neg[pair] += 1

    uni_lex: Dict[str, Tuple[int, int]] = {}
    uni_candidates: List[Tuple[float, str, int, int]] = []

    def _compute_lcp(word: str, gz: int) -> int:
        if gz in (0, 1, 2, 3):
            return 0
        lt = uni_lc_tot[word]
        if lt < 2:
            return 0
        le = uni_lc_ent[word]
        lp = le / float(lt)
        if lp >= 0.75 and le >= 3:
            return 3
        if lp >= 0.45 and le >= 2:
            return 2
        if lp >= 0.18 and le >= 2:
            return 1
        return 0

    for w in sorted(CURATED_STREET_SUFFIXES):
        if 2 <= len(w) <= MAX_XOR_WORD_LEN and _is_pure_ascii_alpha(w):
            uni_candidates.append((1e6, w, 7, 0))
    for w in sorted(CURATED_ORG_HEADS):
        if 2 <= len(w) <= MAX_XOR_WORD_LEN and _is_pure_ascii_alpha(w):
            uni_candidates.append((9e5, w, 2, 0))
    for w in sorted(CURATED_PII_CAP_TRIGGERS):
        if 2 <= len(w) <= MAX_XOR_WORD_LEN and _is_pure_ascii_alpha(w):
            if w not in CURATED_STREET_SUFFIXES and w not in CURATED_ORG_HEADS:
                uni_candidates.append((8e5, w, 3, 0))

    curated_fixed = CURATED_STREET_SUFFIXES | CURATED_ORG_HEADS | CURATED_PII_CAP_TRIGGERS
    for w in sorted(CURATED_NON_PII_PLACES):
        if 2 <= len(w) <= MAX_XOR_WORD_LEN and _is_pure_ascii_alpha(w) and w not in curated_fixed:
            uni_candidates.append((7.5e5, w, 1, 0))
    curated_fixed = curated_fixed | CURATED_NON_PII_PLACES
    for w in sorted(CURATED_PER_HOMOGRAPHS):
        if 2 <= len(w) <= MAX_XOR_WORD_LEN and _is_pure_ascii_alpha(w) and w not in curated_fixed:
            uni_candidates.append((7e5, w, 13, 0))
    curated_fixed = curated_fixed | CURATED_PER_HOMOGRAPHS

    for w, tot in uni_tot.items():
        if w in curated_fixed:
            continue
        vec = uni_cls[w]
        ent_tot = float(vec.sum())
        neg = float(uni_neg[w])
        is_unamb_multi_per = (
            uni_multi_per[w] >= 1
            and neg == 0.0
            and float(vec[0]) == ent_tot
            and ent_tot >= 1.0
        )
        if tot < min_uni_freq and not is_unamb_multi_per:
            continue
        if ent_tot == 0.0:
            if neg >= max(4.0, float(min_uni_freq) * 2.0):
                uni_candidates.append((neg * 0.5, w, 1, 0))
            continue
        ent_rate = ent_tot / float(tot)
        top_c = int(np.argmax(vec))
        top_share = float(vec[top_c]) / ent_tot

        if ent_rate < 0.08 and neg >= 4.0:
            gz = 1
        elif top_c == 0 and ent_rate >= 0.55 and top_share >= 0.72 and vec[0] >= 3.0:
            gz = 4
        elif top_c == 0 and ent_rate >= 0.25 and top_share >= 0.55:
            gz = 5
        elif top_c == 1 and ent_rate >= 0.28 and top_share >= 0.55:
            gz = 6
        elif top_c == 2 and ent_rate >= 0.25 and top_share >= 0.55:
            gz = 8
        elif top_c == 3 and ent_rate >= 0.25 and top_share >= 0.55:
            gz = 9
        elif top_c == 4 and ent_rate >= 0.25 and top_share >= 0.55:
            gz = 10
        elif top_c == 5 and ent_rate >= 0.25 and top_share >= 0.55:
            gz = 11
        elif vec[0] > 0 and vec[1] > 0 and (vec[0] + vec[1]) / ent_tot >= 0.75:
            gz = 12
        elif vec[0] > 0 and neg > 0 and ent_rate >= 0.10:
            gz = 13
        elif vec[2] > 0 and vec[3] > 0 and (vec[2] + vec[3]) / ent_tot >= 0.70:
            gz = 14
        else:
            gz = 15

        lcp = _compute_lcp(w, gz)
        priority = ent_tot * (1.2 + ent_rate) + (neg * 0.2 if gz == 1 else 0.0)
        uni_candidates.append((priority, w, gz, lcp))

    uni_candidates.sort(key=lambda x: (-x[0], x[1]))
    for _, w, gz, lcp in uni_candidates:
        if w in uni_lex:
            continue
        uni_lex[w] = (gz, lcp)
        if len(uni_lex) >= max_uni_keys:
            break

    bi_candidates: List[Tuple[float, Tuple[str, str], int]] = []
    for pair, tot in bi_tot.items():
        if tot < min_bi_freq:
            continue
        wl, wr = pair
        vec = bi_cls[pair]
        ent_tot = float(vec.sum())
        cvec = bi_ctx_cls[pair]
        ctx_tot = float(cvec.sum())
        neg = float(bi_neg[pair])

        if ent_tot >= 1.0 and ent_tot >= neg * 0.5:
            top_c = int(np.argmax(vec))
            top_share = float(vec[top_c]) / ent_tot
            if top_c == 1 and wr in CURATED_STREET_SUFFIXES and top_share >= 0.60:
                bg_c = 6
            elif top_c == 0 and top_share >= 0.70:
                bg_c = 4
            elif top_c == 1 and top_share >= 0.70:
                bg_c = 5
            elif top_c == 2 and top_share >= 0.70:
                bg_c = 7
            elif top_c == 3 and top_share >= 0.70:
                bg_c = 8
            elif top_c == 4 and top_share >= 0.70:
                bg_c = 9
            elif top_c == 5 and top_share >= 0.70:
                bg_c = 10
            else:
                bg_c = 15
            prio = ent_tot * (1.5 + top_share)
            bi_candidates.append((prio, pair, bg_c))
        elif wr in CURATED_ORG_HEADS and neg >= float(min_bi_freq):
            bi_candidates.append((neg * 1.4, pair, 2))
        elif (wl in CURATED_PII_CAP_TRIGGERS or wr in CURATED_PII_CAP_TRIGGERS) and ctx_tot >= 1.0:
            bi_candidates.append((ctx_tot * 1.3, pair, 3))
        elif ctx_tot >= max(2.0, neg * 0.6):
            top_c = int(np.argmax(cvec))
            if top_c == 0:
                bg_c = 11
            elif top_c == 1:
                bg_c = 12
            elif top_c == 4:
                bg_c = 13
            else:
                bg_c = 14
            bi_candidates.append((ctx_tot, pair, bg_c))
        elif neg >= max(3.0, float(min_bi_freq) + 1.0):
            bi_candidates.append((neg * 0.6, pair, 1))

    bi_candidates.sort(key=lambda x: (-x[0], x[1]))
    bi_map: Dict[Tuple[str, str], int] = {}
    bi_weights: Dict[Tuple[str, str], float] = {}
    for prio, pair, bg_c in bi_candidates:
        if pair in bi_map:
            continue
        bi_map[pair] = bg_c
        bi_weights[pair] = prio
        if len(bi_map) >= max_bi_pairs:
            break

    return uni_lex, bi_map, bi_weights


def build_shared_xor_filters(
    rows: Sequence[Mapping[str, Any]],
    tokens_list: Sequence[Sequence[Token]],
    *,
    max_uni_keys: int = 48000,
    max_bi_pairs: int = 40000,
    min_uni_freq: int = 2,
    min_bi_freq: int = 2,
) -> Tuple[XorBloomierFilter, BigramXorBloomierFilter, Dict[str, Any], Dict[str, Any]]:
    uni_lex, bi_map, bi_weights = _collect_word_and_bigram_stats(
        rows,
        tokens_list,
        max_uni_keys=max_uni_keys,
        max_bi_pairs=max_bi_pairs,
        min_uni_freq=min_uni_freq,
        min_bi_freq=min_bi_freq,
    )
    max_n = max(len(uni_lex), len(bi_map), 256)
    primes, mults = select_xor_primes(max_n)

    unigram_xf = XorBloomierFilter.build_with_purity(
        uni_lex,
        UNIGRAM_CLASS_NAMES,
        max_attempts=60,
        base_rng_seed=1337,
        primes=primes,
        mults=mults,
        hi_bits=UNIGRAM_HI_BITS,
        lo_bits=UNIGRAM_LO_BITS,
        xlc_bits=UNIGRAM_XLC_BITS,
    )
    bigram_xf = BigramXorBloomierFilter.build(
        bi_map,
        BIGRAM_CLASS_NAMES,
        pair_counts=bi_weights,
        max_hub_degree=BIGRAM_MAX_HUB_DEGREE,
        primes=primes,
        mults=mults,
        seeds=unigram_xf.seeds,
        hi_bits=BIGRAM_HI_BITS,
        lo_bits=BIGRAM_LO_BITS,
        xlc_bits=BIGRAM_XLC_BITS,
        base_rng_seed=271828,
        allow_cycle_drop=True,
    )

    lcp_counts = Counter(lcp for _, lcp in uni_lex.values())
    uni_stats = {
        "num_keys": len(uni_lex),
        "total_slots": sum(unigram_xf.partition_sizes),
        "lcp_counts": dict(sorted(lcp_counts.items())),
        "attempt_used": unigram_xf.attempt_used,
    }
    bi_stats = {
        "num_keys": bigram_xf.num_keys,
        "dropped_hub": bigram_xf.dropped_hub,
        "dropped_cycle": bigram_xf.dropped_cycle,
    }
    return unigram_xf, bigram_xf, uni_stats, bi_stats


def encode_token_word_id(
    tok: Token,
    folded_case: str,
    folded_lower: str,
    unigram_xf: Optional[XorBloomierFilter],
    af_matcher: AffixMatcher,
    ct_words: Mapping[str, int],
    ct_ci_words: Mapping[str, int],
    *,
    zero_xor: bool = False,
) -> Tuple[int, int, int]:
    if tok.is_punct:
        wid = CT_FIXED.get(tok.punct_kind, BOS_ID if tok.punct_kind == "BOS" else CT_OTHER_ID)
        return wid, 0, 0
    if tok.struct_state == ST_SECRET_PFX or not is_pure_alpha_token(tok.text):
        return CT_STRUCT_CAND_ID, 0, 0
    if len(folded_lower) == 1:
        return ct_words.get(folded_lower, CT_OTHER_ID), 0, 0
    if tok.struct_state == ST_ALPHA_LOWER:
        hit = ct_words.get(folded_lower)
        if hit is not None:
            return hit, 0, 0
        if zero_xor or unigram_xf is None or len(folded_lower) > MAX_XOR_WORD_LEN or not _is_pure_ascii_alpha(folded_lower):
            gz, lcp = 0, 0
        else:
            gz, lcp = unigram_xf.query_with_purity(folded_lower)
            if gz == 0:
                lcp = 0
        af = compute_affix(folded_lower, af_matcher)
        wid = pack_lowercase_word_id(gz, lcp, af, LC_CAND_OFFSET, LC_NUM_LCP, CAP_NUM_AF)
        return wid, gz, lcp
    if tok.struct_state == ST_ALPHA_CAMEL and folded_case and folded_case[0].islower():
        return CT_LC_CAMEL_ID, 0, 0
    if tok.struct_state in (ST_ALPHA_TI_BOS, ST_ALPHA_TI_MID, ST_ALPHA_UPPER):
        hit = ct_ci_words.get(folded_lower)
        if hit is not None:
            return hit, 0, 0
    shape = SHAPE_FROM_STF.get(tok.struct_state, 1)
    if zero_xor or unigram_xf is None or len(folded_lower) > MAX_XOR_WORD_LEN or not _is_pure_ascii_alpha(folded_lower):
        gz = 0
    else:
        gz, _ = unigram_xf.query_with_purity(folded_lower)
    af = compute_affix(folded_lower, af_matcher)
    wid = pack_capitalized_word_id(gz, shape, af, CAP_NUM_SH, CAP_NUM_AF)
    return wid, gz, 0


def encode_sentence_tapes(
    toks: Sequence[Token],
    unigram_xf: Optional[XorBloomierFilter],
    bigram_xf: Optional[BigramXorBloomierFilter],
    af_matcher: AffixMatcher,
    ct_words: Mapping[str, int],
    ct_ci_words: Mapping[str, int],
    *,
    zero_xor: bool = False,
) -> Tuple[List[int], List[int], List[int], List[int], List[int], List[int]]:
    T = len(toks)
    w_ids = [0] * T
    w_noxor = [0] * T
    stf_ids = [0] * T
    bg_ids = [0] * T
    gz_ids = [0] * T
    folded_lowers = [""] * T
    for i, tok in enumerate(toks):
        fc, fl = _fold_token(tok)
        folded_lowers[i] = fl
        stf_ids[i] = tok.struct_state
        wid, gz, _ = encode_token_word_id(
            tok, fc, fl, unigram_xf, af_matcher, ct_words, ct_ci_words, zero_xor=zero_xor
        )
        w_ids[i] = wid
        gz_ids[i] = gz
        if wid < CTX_OFFSET:
            wnx, _, _ = encode_token_word_id(
                tok, fc, fl, None, af_matcher, ct_words, ct_ci_words, zero_xor=True
            )
            w_noxor[i] = wnx
        else:
            w_noxor[i] = wid

    if not zero_xor and bigram_xf is not None:
        for i in range(1, T):
            if w_ids[i - 1] < CTX_OFFSET and w_ids[i] < CTX_OFFSET:
                pl = folded_lowers[i - 1]
                cl = folded_lowers[i]
                if 2 <= len(pl) <= MAX_XOR_WORD_LEN and 2 <= len(cl) <= MAX_XOR_WORD_LEN:
                    bg_ids[i] = int(bigram_xf.query(pl, cl))
    return w_ids, w_noxor, stf_ids, bg_ids, gz_ids, [0] * T


def _w_id_to_p1_non_cand(wid: int) -> int:
    for key, fid in CT_FIXED.items():
        if wid == fid and key in P1_NON_CAND_MAP:
            return P1_NON_CAND_MAP[key]
    return P1_NON_CAND_MAP["OTHER"]


def _align_teacher_probs(
    teacher: Optional[Mapping[str, Any]],
    toks: Sequence[Token],
) -> np.ndarray:
    T = len(toks)
    p_teacher = np.zeros((T, NUM_CLASSES), dtype=np.float32)
    if teacher is None:
        return p_teacher
    for sp in teacher["spans"]:
        ci = CLASS_TO_IDX.get(str(sp["label"]).upper())
        if ci is None:
            continue
        ss, se = int(sp["start"]), int(sp["end"])
        sc = float(max(0.0, min(1.0, float(sp["score"]))))
        for ti, tok in enumerate(toks):
            if tok.struct_state != ST_NON_CAND and tok.start < se and tok.end > ss:
                if sc > p_teacher[ti, ci]:
                    p_teacher[ti, ci] = sc
    return p_teacher


def encode_corpus(
    rows: List[Dict[str, Any]],
    tokens_list: List[List[Token]],
    teacher_by_sha: Mapping[str, Dict[str, Any]],
    unigram_xf: XorBloomierFilter,
    bigram_xf: BigramXorBloomierFilter,
    af_matcher: AffixMatcher,
    ct_words: Mapping[str, int],
    ct_ci_words: Mapping[str, int],
    *,
    alpha_kd: float,
    n_folds: int,
) -> EncodedCorpus:
    w_list: List[List[int]] = []
    stf_list: List[List[int]] = []
    bg_list: List[List[int]] = []
    cs_idx: List[int] = []
    ct_idx: List[int] = []
    xw_rows: List[List[int]] = []
    xwnx_rows: List[List[int]] = []
    xstf_rows: List[List[int]] = []
    xbg_rows: List[List[int]] = []
    yg_rows: List[np.ndarray] = []
    ykd_rows: List[np.ndarray] = []
    gs_rows: List[np.ndarray] = []
    sw_rows: List[float] = []
    seen_rows: List[bool] = []
    fold_ids = np.zeros(len(rows), dtype=np.int32)
    sec_idx = CLASS_TO_IDX["SECRET"]

    for si, (row, toks) in enumerate(zip(rows, tokens_list)):
        sha = str(row["sha256"])
        fold_ids[si] = zlib.crc32(str(row["uid"]).encode("utf-8")) % n_folds

        w_ids, w_noxor, stf_ids, bg_ids, gz_ids, _ = encode_sentence_tapes(
            toks, unigram_xf, bigram_xf, af_matcher, ct_words, ct_ci_words,
        )
        w_list.append(w_ids)
        stf_list.append(stf_ids)
        bg_list.append(bg_ids)

        T = len(toks)
        row_w = 1.0
        is_boshom = str(row.get("id", "")).startswith("boshom_")
        yg_mat = np.zeros((T, NUM_CLASSES), dtype=np.float32)
        gs_mat = np.full((T, NUM_CLASSES), -1, dtype=np.int32)
        text = str(row["text"])
        for sp_idx, sp in enumerate(row["spans"]):
            ci = CLASS_TO_IDX.get(str(sp["label"]).upper())
            if ci is None:
                continue
            ss, se = int(sp["start"]), int(sp["end"])
            if ci == sec_idx:
                span_text = str(sp.get("text", text[ss:se]))
                semi_idx = span_text.find(";")
                if semi_idx >= 0:
                    se = ss + semi_idx
                    while se > ss and text[se - 1].isspace():
                        se -= 1
                    if se <= ss:
                        continue
            for ti, tok in enumerate(toks):
                if tok.struct_state != ST_NON_CAND and tok.start < se and tok.end > ss:
                    yg_mat[ti, ci] = 1.0
                    gs_mat[ti, ci] = sp_idx

        teacher = teacher_by_sha.get(sha) if alpha_kd > 0.0 else None
        pt_mat = _align_teacher_probs(teacher, toks) if teacher is not None else None

        for ti, tok in enumerate(toks):
            if tok.struct_state == ST_NON_CAND:
                continue
            cs_idx.append(si)
            ct_idx.append(ti)
            xw_rows.append([w_ids[ti + o] if 0 <= ti + o < T else BOS_ID for o in W_OFFSETS])
            xwnx_rows.append([w_noxor[ti + o] if 0 <= ti + o < T else BOS_ID for o in W_OFFSETS])
            xstf_rows.append([stf_ids[ti + o] if 0 <= ti + o < T else ST_NON_CAND for o in STF_OFFSETS])
            xbg_rows.append([bg_ids[ti + o] if 0 <= ti + o < T else 0 for o in BG_OFFSETS])

            yg = yg_mat[ti]
            s_yg = float(yg.sum())
            if s_yg > 1.0:
                yg = yg / s_yg
            if pt_mat is not None:
                pt = pt_mat[ti]
                s_pt = float(pt.sum())
                if s_pt > 1.0:
                    pt = pt / s_pt
                ykd = (1.0 - alpha_kd) * yg + alpha_kd * pt
            else:
                ykd = yg
            yg_rows.append(yg)
            ykd_rows.append(ykd.astype(np.float32))
            gs_rows.append(gs_mat[ti])
            if s_yg > 0.5:
                pos_boost = float(sum(float(yg[c]) * CLASS_SAMPLE_WEIGHTS[c] for c in range(NUM_CLASSES)))
            else:
                pos_boost = 2.0 if is_boshom else 1.0
            sw_rows.append(row_w * pos_boost)
            seen_rows.append(gz_ids[ti] >= 4)

    n_cand = len(cs_idx)
    if n_cand == 0:
        return EncodedCorpus(
            rows=rows,
            tokens_list=tokens_list,
            w_list=w_list,
            stf_list=stf_list,
            bg_list=bg_list,
            cand_sent_idx=np.zeros(0, dtype=np.int32),
            cand_tok_idx=np.zeros(0, dtype=np.int32),
            X_w=np.zeros((0, len(W_OFFSETS)), dtype=np.int16),
            X_w_noxor=np.zeros((0, len(W_OFFSETS)), dtype=np.int16),
            X_stf=np.zeros((0, len(STF_OFFSETS)), dtype=np.int8),
            X_bg=np.zeros((0, len(BG_OFFSETS)), dtype=np.int8),
            y_gold=np.zeros((0, NUM_CLASSES), dtype=np.float32),
            y_kd=np.zeros((0, NUM_CLASSES), dtype=np.float32),
            gold_span_id=np.zeros((0, NUM_CLASSES), dtype=np.int32),
            sample_w=np.zeros(0, dtype=np.float32),
            is_seen_uni=np.zeros(0, dtype=bool),
            fold_ids=fold_ids,
        )

    return EncodedCorpus(
        rows=rows,
        tokens_list=tokens_list,
        w_list=w_list,
        stf_list=stf_list,
        bg_list=bg_list,
        cand_sent_idx=np.asarray(cs_idx, dtype=np.int32),
        cand_tok_idx=np.asarray(ct_idx, dtype=np.int32),
        X_w=np.asarray(xw_rows, dtype=np.int16),
        X_w_noxor=np.asarray(xwnx_rows, dtype=np.int16),
        X_stf=np.asarray(xstf_rows, dtype=np.int8),
        X_bg=np.asarray(xbg_rows, dtype=np.int8),
        y_gold=np.stack(yg_rows, axis=0),
        y_kd=np.stack(ykd_rows, axis=0),
        gold_span_id=np.stack(gs_rows, axis=0),
        sample_w=np.asarray(sw_rows, dtype=np.float32),
        is_seen_uni=np.asarray(seen_rows, dtype=bool),
        fold_ids=fold_ids,
    )


def _build_small_masks(k: int) -> List[np.ndarray]:
    masks: List[np.ndarray] = []
    for v in range(k):
        m = np.zeros(k, dtype=bool)
        m[v] = True
        masks.append(m)
    if k <= 8:
        for a in range(k):
            for b in range(a + 1, k):
                m = np.zeros(k, dtype=bool)
                m[a] = True
                m[b] = True
                masks.append(m)
    return masks


def _build_word_semantic_masks(
    ct_words: Mapping[str, int],
    ct_ci_words: Mapping[str, int],
    total_states: int,
) -> List[np.ndarray]:
    masks: List[np.ndarray] = []
    cap_ids = np.arange(CAP_TOTAL, dtype=np.int32)
    lc_ids = np.arange(LC_CAND_OFFSET, CTX_OFFSET, dtype=np.int32)

    cap_gz = cap_ids // (CAP_NUM_SH * CAP_NUM_AF)
    cap_sh = (cap_ids // CAP_NUM_AF) % CAP_NUM_SH
    cap_af = cap_ids % CAP_NUM_AF
    lc_gz = (lc_ids - LC_CAND_OFFSET) // (LC_NUM_LCP * CAP_NUM_AF)
    lc_lcp = ((lc_ids - LC_CAND_OFFSET) // CAP_NUM_AF) % LC_NUM_LCP
    lc_af = (lc_ids - LC_CAND_OFFSET) % CAP_NUM_AF

    def _add_ids(ids: Sequence[int]) -> None:
        m = np.zeros(total_states, dtype=bool)
        valid = [i for i in ids if 0 <= i < total_states]
        if valid:
            m[np.asarray(valid, dtype=np.int32)] = True
            masks.append(m)

    for gz in range(1, CAP_NUM_GZ):
        _add_ids(cap_ids[cap_gz == gz])
        _add_ids(lc_ids[(lc_gz == gz) & (lc_lcp >= 1)])
        _add_ids(np.concatenate([cap_ids[cap_gz == gz], lc_ids[(lc_gz == gz) & (lc_lcp >= 1)]]))
    _add_ids(cap_ids[cap_gz >= 4])
    _add_ids(cap_ids[(cap_gz >= 4) & (cap_gz <= 5)])
    _add_ids(cap_ids[(cap_gz >= 6) & (cap_gz <= 7)])
    _add_ids(cap_ids[(cap_gz >= 1) & (cap_gz <= 2)])
    _add_ids(lc_ids[lc_lcp >= 2])
    _add_ids(lc_ids[lc_lcp >= 1])
    for sh in range(CAP_NUM_SH):
        _add_ids(cap_ids[cap_sh == sh])
    _add_ids(cap_ids)
    _add_ids(lc_ids)
    for af in (1, 2, 3, 4, 5, 6, 7, 8):
        _add_ids(np.concatenate([cap_ids[cap_af == af], lc_ids[lc_af == af]]))
    for _, fid in CT_FIXED.items():
        _add_ids([fid])
    for grp in (
        TRIGGER_DOB, TRIGGER_SSN_GOV, TRIGGER_MED, TRIGGER_FIN, TRIGGER_SEC,
        TRIGGER_CNT, TRIGGER_ADDR, TRIGGER_PER, SUPPRESS_DATE, BOS_VERB_FOLLOWERS,
        set(CURATED_SUPPRESSORS), set(CURATED_FUNCTION_WORDS),
    ):
        _add_ids([ct_words[w] for w in grp if w in ct_words])
    all_ct_words = set(ct_words.values())
    all_ct_ci_words = set(ct_ci_words.values())
    _add_ids(sorted(all_ct_words))
    _add_ids(sorted(all_ct_ci_words))
    return masks


def _build_stf_semantic_masks() -> List[np.ndarray]:
    masks: List[np.ndarray] = []

    def _add(states: Sequence[int]) -> None:
        m = np.zeros(NUM_STRUCT_STATES, dtype=bool)
        m[np.asarray(states, dtype=np.int32)] = True
        masks.append(m)

    for s in range(NUM_STRUCT_STATES):
        _add([s])
    _add([ST_ISO_DATE, ST_SLASH_DATE])
    _add([ST_PHONE_E164, ST_PHONE_3_3_4, ST_PHONE_3_4, ST_DIGITS_DASH])
    _add([ST_EMAIL, ST_URL_LIKE])
    _add([ST_IPV4, ST_IPV6, ST_MAC])
    _add([ST_SSN_DASH, ST_TYPED_ID_DASH, ST_IBAN_LIKE, ST_DIGITS_DASH])
    _add([ST_CARD_DASH, ST_CARD_RAW, ST_DIGITS_15])
    _add([ST_DIGITS_8_12, ST_DIGITS_6_7, ST_DIGITS_5, ST_DIGITS_DASH])
    _add([ST_DIGITS_13_14, ST_CARD_RAW, ST_DIGITS_15, ST_DIGITS_8_12])
    _add([ST_DIGITS_1_2, ST_DIGITS_3, ST_DIGITS_4, ST_YEAR_4])
    _add([ST_DIGITS_13_14, ST_DIGITS_15, ST_DIGITS_8_12, ST_DIGITS_6_7, ST_DIGITS_5, ST_YEAR_4, ST_DIGITS_4, ST_DIGITS_3, ST_DIGITS_1_2, ST_CARD_RAW, ST_DIGITS_DASH])
    _add([ST_ENT_HIGH_SYM, ST_ENT_HIGH_MIXED, ST_ENT_HEX_LONG, ST_ENT_VOWELLESS_ALNUM, ST_SECRET_PFX, ST_KEYVAL_TOK])
    _add([ST_UP_ALNUM_LONG, ST_UP_ALNUM_MED, ST_ALNUM_LOW_ENT])
    _add([ST_ALPHA_TI_BOS, ST_ALPHA_TI_MID, ST_ALPHA_UPPER, ST_ALPHA_CAMEL, ST_ALPHA_HYPHEN_TI])
    _add([ST_ALPHA_TI_BOS, ST_ALPHA_TI_MID, ST_ALPHA_UPPER, ST_ALPHA_CAMEL, ST_ALPHA_HYPHEN_TI, ST_ALPHA_LOWER])
    _add([ST_ALPHA_SYM, ST_ALNUM_LOW_ENT, ST_DECIMAL_NUM])
    _add(list(range(1, ST_ALPHA_TI_BOS)) + [ST_DIGITS_DASH, ST_DIGITS_15])
    return masks


def _build_bg_semantic_masks() -> List[np.ndarray]:
    masks: List[np.ndarray] = []

    def _add(vals: Sequence[int]) -> None:
        m = np.zeros(16, dtype=bool)
        m[np.asarray(vals, dtype=np.int32)] = True
        masks.append(m)

    for v in range(1, 16):
        _add([v])
    _add([1, 2])
    _add([4, 5, 6, 7, 8, 9, 10, 15])
    _add([5, 6])
    _add([3, 11, 12, 13, 14])
    _add([7, 8, 9, 10])
    return masks


def _build_p1_semantic_masks() -> List[np.ndarray]:
    masks: List[np.ndarray] = []

    def _add(vals: Sequence[int]) -> None:
        m = np.zeros(P1_TOTAL_STATES, dtype=bool)
        m[np.asarray(vals, dtype=np.int32)] = True
        masks.append(m)

    for c in range(NUM_CLASSES):
        base = 1 + c * 4
        _add([base, base + 1, base + 2, base + 3])
        _add([base + 1, base + 2, base + 3])
        _add([base + 2, base + 3])
        _add([base + 3])
    _add(list(range(1, P1_ACTIVE_STATES)))
    _add(list(range(P1_ACTIVE_STATES, P1_TOTAL_STATES)))
    for v in range(P1_ACTIVE_STATES, P1_TOTAL_STATES):
        _add([v])
    return masks


def _best_vec_split_for_feature(
    x_col: np.ndarray,
    leaf_ids: np.ndarray,
    num_leaves: int,
    gk_mat: np.ndarray,
    hk_mat: np.ndarray,
    K: int,
    semantic_masks: List[np.ndarray],
    *,
    lam: float = 30.0,
    min_leaf_h: float = 15.0,
    reg_cat: float = 40.0,
) -> Tuple[float, np.ndarray]:
    LK = num_leaves * K
    idx = leaf_ids * K + x_col
    G = np.empty((num_leaves, K, NUM_CLASSES), dtype=np.float64)
    H = np.empty((num_leaves, K, NUM_CLASSES), dtype=np.float64)
    for c in range(NUM_CLASSES):
        G[:, :, c] = np.bincount(idx, weights=gk_mat[:, c], minlength=LK).reshape(num_leaves, K)
        H[:, :, c] = np.bincount(idx, weights=hk_mat[:, c], minlength=LK).reshape(num_leaves, K)

    G_tot = G.sum(axis=1)
    H_tot = H.sum(axis=1)
    base_score = float(np.sum(np.where(H_tot >= min_leaf_h, (G_tot * G_tot) / (H_tot + lam), 0.0)))

    G_k = G.sum(axis=0)
    H_k = H.sum(axis=0)
    cand_masks: List[np.ndarray] = []

    if K <= 16:
        for c in range(NUM_CLASSES):
            ts = -G_k[:, c] / (H_k[:, c] + reg_cat)
            order = np.argsort(ts)
            for pos in range(1, K):
                m = np.zeros(K, dtype=bool)
                m[order[pos:]] = True
                cand_masks.append(m)
    else:
        qs = (0.02, 0.05, 0.10, 0.18, 0.28, 0.40, 0.50, 0.62, 0.74, 0.84, 0.90, 0.94, 0.97, 0.985, 0.993)
        orderings = [-G_k[:, c] / (H_k[:, c] + reg_cat) for c in range(NUM_CLASSES)]
        orderings.append(-G_k.sum(axis=1) / (H_k.sum(axis=1) + reg_cat))
        H_sum_k = H_k.sum(axis=1)
        for ts in orderings:
            order = np.argsort(ts)
            h_ord = H_sum_k[order]
            h_tot_all = float(h_ord.sum())
            if h_tot_all <= 1e-9:
                continue
            cdf = np.cumsum(h_ord) / h_tot_all
            cuts = sorted({int(np.searchsorted(cdf, q)) for q in qs} | {int(np.searchsorted(ts[order], 0.0))})
            for cp in cuts:
                if cp <= 0 or cp >= K:
                    continue
                m = np.zeros(K, dtype=bool)
                m[order[cp:]] = True
                cand_masks.append(m)

    if semantic_masks:
        cand_masks.extend(semantic_masks)
    if not cand_masks:
        return -1.0, np.zeros(K, dtype=bool)

    mask_matrix = np.stack(cand_masks, axis=1).astype(np.float64)
    G1 = np.einsum("lkc,km->lmc", G, mask_matrix, optimize=True)
    H1 = np.einsum("lkc,km->lmc", H, mask_matrix, optimize=True)
    G0 = G_tot[:, None, :] - G1
    H0 = H_tot[:, None, :] - H1
    valid = (H1.sum(axis=(0, 2)) >= min_leaf_h) & (H0.sum(axis=(0, 2)) >= min_leaf_h)
    scores = np.sum(
        np.where(H1 >= min_leaf_h, (G1 * G1) / (H1 + lam), 0.0)
        + np.where(H0 >= min_leaf_h, (G0 * G0) / (H0 + lam), 0.0),
        axis=(0, 2),
    ) - base_score
    scores = np.where(valid, scores, -1.0)
    best_idx = int(np.argmax(scores))
    best_gain = float(scores[best_idx])
    if not valid[best_idx] or best_gain <= -1.0:
        return -1.0, np.zeros(K, dtype=bool)
    if K > 16 and best_gain < reg_cat:
        return -1.0, np.zeros(K, dtype=bool)
    return best_gain, cand_masks[best_idx]


def eval_shared_trunk_softmax_ensemble(
    trees: Sequence[Mapping[str, Any]],
    X_cols: Sequence[np.ndarray],
    feat_names: Sequence[str],
    *,
    init_acc: Optional[np.ndarray] = None,
) -> np.ndarray:
    N = X_cols[0].shape[0]
    acc = np.full((N, NUM_CLASSES), ACC_CENTER, dtype=np.int32) if init_acc is None else init_acc.astype(np.int32).copy()
    if N == 0 or not trees:
        return acc
    name_to_idx = {nm: i for i, nm in enumerate(feat_names)}
    for tree in trees:
        leaf_ids = np.zeros(N, dtype=np.int32)
        for sp in tree["splits"]:
            fi = name_to_idx[sp["feature"]]
            vals = sp["mask_values"]
            col = X_cols[fi]
            max_v = max(int(col.max()), max(vals) if vals else 0) + 1
            lut = np.zeros(max_v, dtype=np.int32)
            if vals:
                lut[np.asarray(vals, dtype=np.int32)] = 1
            leaf_ids = (leaf_ids << 1) | lut[col]
        for c, cname in enumerate(CLASSES):
            ql = np.asarray(tree["leaves"][cname], dtype=np.int32)
            acc[:, c] = np.clip(acc[:, c] + ql[leaf_ids], ACC_MIN, ACC_MAX)
    return acc


def fit_shared_trunk_softmax_ensemble(
    X_cols: Sequence[np.ndarray],
    feat_names: Sequence[str],
    feat_cards: Sequence[int],
    feat_sem_masks: Sequence[List[np.ndarray]],
    y_mat: np.ndarray,
    sw_vec: np.ndarray,
    *,
    num_trees: int,
    depth: int = TREE_DEPTH,
    lr: float = 0.58,
    logit_scale: float = 0.125,
    lam: float = 24.0,
    min_leaf_h: float = 12.0,
    reg_cat: float = 40.0,
    init_acc: Optional[np.ndarray] = None,
    col_dropout_fn: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    N = y_mat.shape[0]
    F = len(X_cols)
    trees: List[Dict[str, Any]] = []
    if N == 0:
        return trees, np.full((0, NUM_CLASSES), ACC_CENTER, dtype=np.int32)

    X_i32 = [c.astype(np.int32, copy=False) for c in X_cols]
    y64 = y_mat.astype(np.float64)
    sw64 = sw_vec.astype(np.float64)[:, None]
    acc = np.full((N, NUM_CLASSES), ACC_CENTER, dtype=np.int32) if init_acc is None else init_acc.astype(np.int32).copy()

    for t in range(num_trees):
        X_t = col_dropout_fn(t, X_i32) if col_dropout_fn is not None else X_i32
        z = (acc - ACC_CENTER).astype(np.float64) * logit_scale
        z_max = np.maximum(0.0, z.max(axis=1, keepdims=True))
        exp_z = np.exp(np.clip(z - z_max, -30.0, 30.0))
        denom = np.exp(-z_max) + exp_z.sum(axis=1, keepdims=True)
        p = exp_z / np.maximum(denom, 1e-12)
        gk = sw64 * (p - y64)
        hk = sw64 * np.maximum(p * (1.0 - p), 1e-4)

        leaf_ids = np.zeros(N, dtype=np.int32)
        splits: List[Dict[str, Any]] = []
        for d in range(depth):
            num_l = 1 << d
            best_gain = -1.0
            best_f = 0
            best_mask: Optional[np.ndarray] = None
            for f in range(F):
                gain, mask = _best_vec_split_for_feature(
                    X_t[f], leaf_ids, num_l, gk, hk, feat_cards[f], feat_sem_masks[f],
                    lam=lam, min_leaf_h=min_leaf_h, reg_cat=reg_cat,
                )
                if gain > best_gain:
                    best_gain = gain
                    best_f = f
                    best_mask = mask
            if best_mask is None:
                best_mask = np.zeros(feat_cards[0], dtype=bool)
                best_f = 0
            leaf_ids = (leaf_ids << 1) | best_mask[X_t[best_f]].astype(np.int32)
            splits.append({
                "feature": feat_names[best_f],
                "mask_values": [int(v) for v in np.nonzero(best_mask)[0]],
            })

        num_final = 1 << depth
        leaves_out: Dict[str, List[int]] = {}
        for c, cname in enumerate(CLASSES):
            Gl = np.bincount(leaf_ids, weights=gk[:, c], minlength=num_final)
            Hl = np.bincount(leaf_ids, weights=hk[:, c], minlength=num_final)
            raw_step = np.where(Hl >= min_leaf_h, -Gl / (Hl + lam), 0.0)
            ql = np.clip(np.rint(raw_step * (lr / logit_scale)), LEAF_MIN, LEAF_MAX).astype(np.int32)
            acc[:, c] = np.clip(acc[:, c] + ql[leaf_ids], ACC_MIN, ACC_MAX)
            leaves_out[cname] = [int(v) for v in ql]

        trees.append({"splits": splits, "leaves": leaves_out})

    acc_clean = eval_shared_trunk_softmax_ensemble(trees, X_cols, feat_names, init_acc=init_acc)
    return trees, acc_clean


def make_dropout_fn(
    X_wnx: List[np.ndarray],
    is_seen_uni: np.ndarray,
    rng_seed: int,
    *,
    ent_drop_p: float = 0.45,
    other_drop_p: float = 0.05,
    bg_drop_p: float = 0.45,
    w_count: int = 6,
    bg_indices: Sequence[int] = (11, 12, 13),
):
    def _drop(tree_idx: int, X_act: List[np.ndarray]) -> List[np.ndarray]:
        rng = np.random.default_rng(rng_seed + 1009 * tree_idx)
        n = is_seen_uni.shape[0]
        p_vec = np.where(is_seen_uni, ent_drop_p, other_drop_p)
        u_mask = rng.random(n) < p_vec
        b_mask = rng.random(n) < bg_drop_p
        out = list(X_act)
        for f in range(w_count):
            col = X_act[f].copy()
            col[u_mask] = X_wnx[f][u_mask]
            out[f] = col
        for f in bg_indices:
            col = X_act[f].copy()
            col[b_mask] = 0
            out[f] = col
        return out
    return _drop


def fit_scalar_odt_ensemble(
    X_cols: Sequence[np.ndarray],
    feat_names: Sequence[str],
    feat_cards: Sequence[int],
    feat_sem_masks: Sequence[List[np.ndarray]],
    y: np.ndarray,
    sw: np.ndarray,
    *,
    num_trees: int,
    depth: int = BIO_DEPTH,
    lr: float = 0.70,
    scale: float = 0.22,
    lam: float = 18.0,
    min_leaf_h: float = 6.0,
    reg_cat: float = 24.0,
) -> List[Dict[str, Any]]:
    N = y.shape[0]
    if N == 0:
        return []
    F = len(X_cols)
    acc = np.full(N, BIO_ACC_CENTER, dtype=np.int32)
    X_i32 = [c.astype(np.int32, copy=False) for c in X_cols]
    y64 = y.astype(np.float64)
    sw64 = sw.astype(np.float64)
    trees: List[Dict[str, Any]] = []

    for _ in range(num_trees):
        z = (acc - BIO_ACC_CENTER).astype(np.float64) * scale
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        g = sw64 * (p - y64)
        h = sw64 * np.maximum(p * (1.0 - p), 1e-4)

        leaf_ids = np.zeros(N, dtype=np.int32)
        splits: List[Dict[str, Any]] = []
        for d in range(depth):
            num_l = 1 << d
            best_gain = -1.0
            best_f = 0
            best_mask: Optional[np.ndarray] = None
            for f in range(F):
                K = feat_cards[f]
                LK = num_l * K
                idx = leaf_ids * K + X_i32[f]
                Gm = np.bincount(idx, weights=g, minlength=LK).reshape(num_l, K)
                Hm = np.bincount(idx, weights=h, minlength=LK).reshape(num_l, K)
                Gt = Gm.sum(axis=1)
                Ht = Hm.sum(axis=1)
                base = float(np.sum((Gt * Gt) / (Ht + lam)))
                Gk, Hk = Gm.sum(axis=0), Hm.sum(axis=0)
                ts = -Gk / (Hk + reg_cat)
                order = np.argsort(ts)
                f_best = -1.0
                f_mask: Optional[np.ndarray] = None
                if K <= 16:
                    for pos in range(1, K):
                        m = np.zeros(K, dtype=bool)
                        m[order[pos:]] = True
                        G1, H1 = Gm[:, m].sum(axis=1), Hm[:, m].sum(axis=1)
                        G0, H0 = Gt - G1, Ht - H1
                        if float(H1.sum()) < min_leaf_h or float(H0.sum()) < min_leaf_h:
                            continue
                        sc = float(np.sum((G1 * G1) / (H1 + lam) + (G0 * G0) / (H0 + lam))) - base
                        if sc > f_best:
                            f_best, f_mask = sc, m
                else:
                    h_ord = Hk[order]
                    hs = float(h_ord.sum())
                    if hs > 1e-9:
                        cdf = np.cumsum(h_ord) / hs
                        qs = (0.03, 0.08, 0.16, 0.28, 0.42, 0.56, 0.70, 0.82, 0.90, 0.95, 0.98)
                        for cp in sorted({int(np.searchsorted(cdf, q)) for q in qs} | {int(np.searchsorted(ts[order], 0.0))}):
                            if 0 < cp < K:
                                m = np.zeros(K, dtype=bool)
                                m[order[cp:]] = True
                                G1, H1 = Gm[:, m].sum(axis=1), Hm[:, m].sum(axis=1)
                                G0, H0 = Gt - G1, Ht - H1
                                if float(H1.sum()) < min_leaf_h or float(H0.sum()) < min_leaf_h:
                                    continue
                                sc = float(np.sum((G1 * G1) / (H1 + lam) + (G0 * G0) / (H0 + lam))) - base
                                if sc > f_best:
                                    f_best, f_mask = sc, m
                for m in feat_sem_masks[f]:
                    G1, H1 = Gm[:, m].sum(axis=1), Hm[:, m].sum(axis=1)
                    G0, H0 = Gt - G1, Ht - H1
                    if float(H1.sum()) < min_leaf_h or float(H0.sum()) < min_leaf_h:
                        continue
                    sc = float(np.sum((G1 * G1) / (H1 + lam) + (G0 * G0) / (H0 + lam))) - base
                    if sc > f_best:
                        f_best, f_mask = sc, m
                if f_mask is not None and f_best > best_gain:
                    best_gain, best_f, best_mask = f_best, f, f_mask
            if best_mask is None:
                best_mask = np.zeros(feat_cards[0], dtype=bool)
                best_f = 0
            leaf_ids = (leaf_ids << 1) | best_mask[X_i32[best_f]].astype(np.int32)
            splits.append({
                "feature": feat_names[best_f],
                "mask_values": [int(v) for v in np.nonzero(best_mask)[0]],
            })

        num_final = 1 << depth
        Gl = np.bincount(leaf_ids, weights=g, minlength=num_final)
        Hl = np.bincount(leaf_ids, weights=h, minlength=num_final)
        raw = np.where(Hl >= min_leaf_h, -Gl / (Hl + lam), 0.0)
        ql = np.clip(np.rint(raw * (lr / scale)), BIO_LEAF_MIN, BIO_LEAF_MAX).astype(np.int32)
        acc = np.clip(acc + ql[leaf_ids], BIO_ACC_MIN, BIO_ACC_MAX)
        trees.append({"splits": splits, "leaves": [int(v) for v in ql]})
    return trees


def eval_scalar_odt_ensemble(
    trees: Sequence[Mapping[str, Any]],
    X_cols: Sequence[np.ndarray],
    feat_names: Sequence[str],
) -> np.ndarray:
    N = X_cols[0].shape[0]
    acc = np.full(N, BIO_ACC_CENTER, dtype=np.int32)
    if N == 0 or not trees:
        return acc
    n2i = {nm: i for i, nm in enumerate(feat_names)}
    for tree in trees:
        leaf_ids = np.zeros(N, dtype=np.int32)
        for sp in tree["splits"]:
            fi = n2i[sp["feature"]]
            vals = sp["mask_values"]
            col = X_cols[fi]
            max_v = max(int(col.max()), max(vals) if vals else 0) + 1
            lut = np.zeros(max_v, dtype=np.int32)
            if vals:
                lut[np.asarray(vals, dtype=np.int32)] = 1
            leaf_ids = (leaf_ids << 1) | lut[col]
        acc = np.clip(acc + np.asarray(tree["leaves"], dtype=np.int32)[leaf_ids], BIO_ACC_MIN, BIO_ACC_MAX)
    return acc


def compute_p1_ids(scores: np.ndarray, bin_edges: Mapping[str, Sequence[int]]) -> np.ndarray:
    N = scores.shape[0]
    if N == 0:
        return np.zeros(0, dtype=np.int8)
    bins = np.empty((N, NUM_CLASSES), dtype=np.int32)
    for c, cname in enumerate(CLASSES):
        t1, t2, t3 = bin_edges[cname]
        v = scores[:, c]
        bins[:, c] = (v >= t1).astype(np.int32) + (v >= t2).astype(np.int32) + (v >= t3).astype(np.int32)

    out = np.zeros(N, dtype=np.int8)
    for i in range(N):
        p0 = _pair_p1_tier(int(bins[i, 0]), int(bins[i, 1]))
        p1 = _pair_p1_tier(int(bins[i, 2]), int(bins[i, 3]))
        p2 = _pair_p1_tier(int(bins[i, 4]), int(bins[i, 5]))
        wc01, wt01 = _merge_p1_groups(p0, p1, 2)
        m01 = 0 if wt01 == 0 else 1 + wc01 * 4 + (wt01 - 1)
        wc, wt = _merge_p1_groups(m01, p2, 4)
        out[i] = 0 if wt == 0 else 1 + wc * 4 + (wt - 1)
    return out


def build_p1_window_features(corp: EncodedCorpus, p1_cand_ids: np.ndarray) -> np.ndarray:
    S = len(corp.rows)
    sent_p1: List[List[int]] = [
        [_w_id_to_p1_non_cand(wid) for wid in corp.w_list[si]]
        for si in range(S)
    ]
    for idx in range(len(corp.cand_sent_idx)):
        sent_p1[int(corp.cand_sent_idx[idx])][int(corp.cand_tok_idx[idx])] = int(p1_cand_ids[idx])
    N = len(corp.cand_sent_idx)
    if N == 0:
        return np.zeros((0, len(P2_P1_OFFSETS)), dtype=np.int8)
    Xp1 = np.empty((N, len(P2_P1_OFFSETS)), dtype=np.int8)
    for idx in range(N):
        si = int(corp.cand_sent_idx[idx])
        ti = int(corp.cand_tok_idx[idx])
        row_p1 = sent_p1[si]
        T = len(row_p1)
        for j, off in enumerate(P2_P1_OFFSETS):
            ni = ti + off
            Xp1[idx, j] = row_p1[ni] if 0 <= ni < T else P1_BOS_ID
    return Xp1


def margin_tournament_hysteresis(
    scores: np.ndarray,
    t_high: Sequence[int],
    hyst_gap: int,
) -> np.ndarray:
    N = scores.shape[0]
    if N == 0:
        return np.zeros(0, dtype=np.int32)
    t_hi = np.asarray(t_high, dtype=np.int32)[None, :]
    t_lo = t_hi - int(hyst_gap)
    mv = np.where(
        scores < t_lo,
        0,
        np.where(
            scores < t_hi,
            scores - t_lo + 1,
            np.minimum(15, int(hyst_gap) + 1 + (scores - t_hi) // 4),
        ),
    )
    best_c = np.argmax(mv, axis=1)
    best_mv = mv[np.arange(N), best_c]
    out = np.zeros(N, dtype=np.int32)
    strong = best_mv > hyst_gap
    weak = (best_mv >= 1) & (~strong)
    out[strong] = best_c[strong] + 1
    out[weak] = best_c[weak] + 1 + NUM_CLASSES
    return out


def apply_hysteresis_crf(tok_p2: np.ndarray, crf_cfg: Mapping[str, Any]) -> np.ndarray:
    out = tok_p2.copy()
    T = out.shape[0]
    if crf_cfg.get("hysteresis_same_class", True):
        for i in range(1, T):
            v = int(out[i])
            if NUM_CLASSES < v <= 2 * NUM_CLASSES:
                c = v - NUM_CLASSES
                if int(out[i - 1]) == c:
                    out[i] = c
        for i in range(T - 2, -1, -1):
            v = int(out[i])
            if NUM_CLASSES < v <= 2 * NUM_CLASSES:
                c = v - NUM_CLASSES
                if int(out[i + 1]) == c:
                    out[i] = c
    return np.where((out > NUM_CLASSES) & (out <= 2 * NUM_CLASSES), 0, out).astype(np.int32)


def decode_sentence(
    toks: Sequence[Token],
    tok_cls: np.ndarray,
    split_before: Optional[Set[int]] = None,
    crf_cfg: Optional[Mapping[str, Any]] = None,
    text: Optional[str] = None,
) -> List[Tuple[int, int, str]]:
    if split_before is None:
        split_before = set()
    if crf_cfg is None:
        crf_cfg = {}

    bridge_hyphen = bool(crf_cfg.get("bridge_hyphen", True))
    bridge_amp_set = {int(x) + 1 for x in crf_cfg.get("bridge_amp_class_indices", ())}
    bridge_comma_set = {int(x) + 1 for x in crf_cfg.get("bridge_comma_class_indices", ())}
    bridge_parens_set = {int(x) + 1 for x in crf_cfg.get("bridge_phone_parens_class_indices", ())}
    bridge_initial_dot_set = {int(x) + 1 for x in crf_cfg.get("bridge_initial_dot_class_indices", ())}

    def _is_space_gap(a: int, b: int) -> bool:
        return text is None or (a < b and all(ch == " " for ch in text[a:b]))

    def _is_opt_space_gap(a: int, b: int) -> bool:
        return text is None or (a <= b and all(ch == " " for ch in text[a:b]))

    T = len(toks)
    painted: List[Optional[Tuple[int, int, int]]] = []
    i = 0
    while i < T:
        cid = int(tok_cls[i])
        if cid == 0 or toks[i].is_punct:
            i += 1
            continue
        s_start, s_end = toks[i].start, toks[i].end
        if (
            cid in bridge_parens_set
            and i >= 1
            and i + 2 < T
            and toks[i - 1].is_punct
            and toks[i - 1].text == "("
            and toks[i + 1].is_punct
            and toks[i + 1].text == ")"
            and len(toks[i].text) == 3
            and s_start == toks[i - 1].end
            and toks[i + 1].start == s_end
            and not toks[i + 2].is_punct
            and int(tok_cls[i + 2]) == cid
            and _is_opt_space_gap(toks[i + 1].end, toks[i + 2].start)
        ):
            s_start = toks[i - 1].start

        j = i + 1
        while j < T:
            if (
                cid in bridge_initial_dot_set
                and j + 2 < T
                and j not in split_before
                and not toks[j].is_punct
                and len(toks[j].text) == 1
                and "A" <= toks[j].text <= "Z"
                and toks[j + 1].is_punct
                and toks[j + 1].text == "."
                and not toks[j + 2].is_punct
                and int(tok_cls[j + 2]) == cid
                and _is_space_gap(s_end, toks[j].start)
                and toks[j].end == toks[j + 1].start
                and _is_space_gap(toks[j + 1].end, toks[j + 2].start)
            ):
                s_end = toks[j + 2].end
                j += 3
                continue
            if not toks[j].is_punct and int(tok_cls[j]) == cid:
                if j in split_before or not _is_space_gap(s_end, toks[j].start):
                    break
                s_end = toks[j].end
                j += 1
                continue
            if (
                cid in bridge_parens_set
                and j + 1 < T
                and toks[j].is_punct
                and toks[j].text == ")"
                and len(toks[j - 1].text) == 3
                and j >= 2
                and toks[j - 2].is_punct
                and toks[j - 2].text == "("
                and s_end == toks[j].start
                and not toks[j + 1].is_punct
                and int(tok_cls[j + 1]) == cid
                and _is_opt_space_gap(toks[j].end, toks[j + 1].start)
            ):
                s_end = toks[j + 1].end
                j += 2
                continue
            if (
                j + 1 < T
                and toks[j].is_punct
                and toks[j].punct_kind == "HYPHEN"
                and bridge_hyphen
                and not toks[j + 1].is_punct
                and int(tok_cls[j + 1]) == cid
                and _is_opt_space_gap(s_end, toks[j].start)
                and _is_opt_space_gap(toks[j].end, toks[j + 1].start)
            ):
                s_end = toks[j + 1].end
                j += 2
                continue
            if (
                j + 1 < T
                and toks[j].is_punct
                and toks[j].punct_kind == "AMP"
                and cid in bridge_amp_set
                and not toks[j + 1].is_punct
                and int(tok_cls[j + 1]) == cid
                and _is_opt_space_gap(s_end, toks[j].start)
                and _is_opt_space_gap(toks[j].end, toks[j + 1].start)
            ):
                s_end = toks[j + 1].end
                j += 2
                continue
            if (
                j + 1 < T
                and toks[j].is_punct
                and toks[j].punct_kind == "COMMA"
                and cid in bridge_comma_set
                and not toks[j + 1].is_punct
                and int(tok_cls[j + 1]) == cid
                and s_end == toks[j].start
                and _is_space_gap(toks[j].end, toks[j + 1].start)
            ):
                s_end = toks[j + 1].end
                j += 2
                continue
            break
        painted.append((s_start, s_end, cid))
        i = j

    return [(s, e, CLASSES[cid - 1]) for s, e, cid in painted]


def scatter_cand_to_sent(corp: EncodedCorpus, cand_vals: np.ndarray) -> List[np.ndarray]:
    out = [np.zeros(len(corp.tokens_list[si]), dtype=np.int32) for si in range(len(corp.rows))]
    for idx in range(len(corp.cand_sent_idx)):
        out[int(corp.cand_sent_idx[idx])][int(corp.cand_tok_idx[idx])] = int(cand_vals[idx])
    return out


def eval_sent_cls(
    corp: EncodedCorpus,
    sent_cls: Sequence[np.ndarray],
    split_before_by_sent: Optional[Mapping[int, Set[int]]] = None,
    *,
    crf_cfg: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    allowed = set(CLASSES)
    for si, row in enumerate(corp.rows):
        toks = corp.tokens_list[si]
        sb = split_before_by_sent.get(si) if split_before_by_sent else None
        pred_set = {sp for sp in decode_sentence(toks, sent_cls[si], sb, crf_cfg=crf_cfg, text=row["text"]) if sp[2] in allowed}
        gold_set = {(int(sp["start"]), int(sp["end"]), str(sp["label"]).upper()) for sp in row["spans"] if str(sp["label"]).upper() in allowed}
        for sp in gold_set & pred_set:
            tp[sp[2]] += 1
        for sp in pred_set - gold_set:
            fp[sp[2]] += 1
        for sp in gold_set - pred_set:
            fn[sp[2]] += 1

    per_class: Dict[str, Dict[str, float]] = {}
    f1s: List[float] = []
    tot_tp = tot_fp = tot_fn = 0
    for cn in CLASSES:
        t, f, m = tp[cn], fp[cn], fn[cn]
        tot_tp += t
        tot_fp += f
        tot_fn += m
        p = t / max(t + f, 1)
        r = t / max(t + m, 1)
        f1 = (2 * p * r / max(p + r, 1e-12)) if (p + r) > 0 else 0.0
        per_class[cn] = {"P": round(p, 4), "R": round(r, 4), "F1": round(f1, 4), "TP": t, "FP": f, "FN": m}
        f1s.append(f1)
    mp = tot_tp / max(tot_tp + tot_fp, 1)
    mr = tot_tp / max(tot_tp + tot_fn, 1)
    mf1 = (2 * mp * mr / max(mp + mr, 1e-12)) if (mp + mr) > 0 else 0.0
    return {
        "micro_P": round(mp, 4),
        "micro_R": round(mr, 4),
        "micro_F1": round(mf1, 4),
        "macro_F1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "TP": tot_tp,
        "FP": tot_fp,
        "FN": tot_fn,
        "per_class": per_class,
    }


def build_bio_split_dataset(
    corp: EncodedCorpus,
    sent_p2_cls: Sequence[np.ndarray],
    *,
    include_gold_pairs: bool,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    S = len(corp.rows)
    sent_cidx: List[np.ndarray] = [np.full(len(corp.tokens_list[si]), -1, dtype=np.int32) for si in range(S)]
    for idx in range(len(corp.cand_sent_idx)):
        sent_cidx[int(corp.cand_sent_idx[idx])][int(corp.cand_tok_idx[idx])] = idx

    cols: List[List[int]] = [[] for _ in range(len(BIO_SPLIT_FEAT_NAMES))]
    ys: List[float] = []
    sws: List[float] = []
    refs: List[Tuple[int, int]] = []

    for si in range(S):
        toks = corp.tokens_list[si]
        w_ids = corp.w_list[si]
        stf_ids = corp.stf_list[si]
        bg_ids = corp.bg_list[si]
        p2 = sent_p2_cls[si]
        cidx = sent_cidx[si]
        T = len(toks)
        for cur_ti in range(1, T):
            prev_ti = cur_ti - 1
            if toks[prev_ti].struct_state == ST_NON_CAND or toks[cur_ti].struct_state == ST_NON_CAND:
                continue
            ci_p, ci_c = int(cidx[prev_ti]), int(cidx[cur_ti])
            if ci_p < 0 or ci_c < 0:
                continue
            if include_gold_pairs:
                gp, gc = corp.y_gold[ci_p], corp.y_gold[ci_c]
                if not (gp.max() > 0.5 and gc.max() > 0.5):
                    continue
                cp_g, cc_g = int(np.argmax(gp)), int(np.argmax(gc))
                if cp_g != cc_g:
                    continue
                gp_id = int(corp.gold_span_id[ci_p, cc_g])
                gc_id = int(corp.gold_span_id[ci_c, cc_g])
                if gp_id < 0 or gc_id < 0:
                    continue
                yb = 0.0 if gp_id == gc_id else 1.0
                wv = 4.0 if yb > 0.5 else 1.0
                pc_f = cc_f = cc_g + 1
            else:
                pc_f, cc_f = int(p2[prev_ti]), int(p2[cur_ti])
                if not (cc_f > 0 and pc_f == cc_f):
                    continue
                yb, wv = 0.0, 1.0

            cols[0].append(w_ids[cur_ti - 2] if cur_ti >= 2 else BOS_ID)
            cols[1].append(w_ids[prev_ti])
            cols[2].append(w_ids[cur_ti])
            cols[3].append(w_ids[cur_ti + 1] if cur_ti + 1 < T else BOS_ID)
            cols[4].append(stf_ids[prev_ti])
            cols[5].append(stf_ids[cur_ti])
            cols[6].append(bg_ids[cur_ti])
            cols[7].append(pc_f)
            cols[8].append(cc_f)
            cols[9].append(int(p2[cur_ti + 1]) if cur_ti + 1 < T else 0)
            ys.append(yb)
            sws.append(wv)
            refs.append((si, cur_ti))

    dtypes = (np.int16, np.int16, np.int16, np.int16, np.int8, np.int8, np.int8, np.int8, np.int8, np.int8)
    X_cols = [np.asarray(cols[i], dtype=dtypes[i]) for i in range(len(BIO_SPLIT_FEAT_NAMES))]
    return X_cols, np.asarray(ys, dtype=np.float32), np.asarray(sws, dtype=np.float32), refs


_MD_LABEL_SUBS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Date of Birth:", ("DOB ", "date of birth ")),
    ("Bank Routing Number:", ("routing ", "routing number ")),
    ("Routing Number:", ("routing ", "routing number ")),
    ("Passport Number:", ("passport ", "passport number ")),
    ("Driver's License Number:", ("driver license ", "Driver license ")),
    ("Drivers License Number:", ("driver license ", "Driver license ")),
    ("Driver's License:", ("driver license ", "Driver license ")),
    ("Drivers License:", ("driver license ", "Driver license ")),
    ("Medical Record Number:", ("medical record ", "MRN ")),
    ("Medical Record:", ("medical record ", "MRN ")),
    ("Social Security Number:", ("SSN ", "social security number ")),
    ("SWIFT BIC:", ("SWIFT ", "SWIFT code ")),
    ("SWIFT:", ("SWIFT ",)),
    ("IBAN:", ("IBAN ",)),
    ("CVV:", ("CVV ",)),
    ("SSN:", ("SSN ",)),
    ("MRN:", ("MRN ", "medical record ")),
    ("DOB:", ("DOB ",)),
)
_PHONE_DASH_RE = re.compile(r"^(\d{3})-(\d{3})-(\d{4})$")
_CARD_SPACE_RE = re.compile(r"^(\d{4}) (\d{4}) (\d{4}) (\d{4})$")
_SSN_DASH_RE = re.compile(r"^(\d{3})-(\d{2})-(\d{4})$")
_SWIFT_RE = re.compile(r"^[A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?$")
_SWIFT_COUNTRIES: Tuple[str, ...] = ("US", "DE", "GB", "FR", "NL", "CH", "JP", "CA", "AU", "ES", "IT")
_ALNUM_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
_UPPER_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_LOWER_CHARS = "abcdefghijklmnopqrstuvwxyz"
_DIGIT_CHARS = "0123456789"
_PW_SYMS = "!@#$%^&*_-+"

_BOS_HOMOGRAPH_HEADS: Tuple[str, ...] = (
    "Chase", "Mark", "Grant", "Bill", "Will", "Rob", "Sue", "Drew",
    "Wade", "Reed", "Grace", "Dawn", "Hope", "Frank", "Page", "Ward",
    "Cash", "Rich", "Young", "Clear", "Bright", "Swift", "Brook", "Pierce",
    "Park", "Lane", "Clay", "Cole", "Ford", "Miles", "Rose", "Stone",
    "Wood", "Hill", "King", "Brown", "White", "Green", "Black", "Cliff",
    "Jack", "Joy", "Faith", "Dean", "June", "Max", "Olive", "Sage",
    "Sky", "Ruby", "Holly", "Iris", "Ivy", "Lily", "Summer",
)
_BOS_VERB_TAILS: Tuple[str, ...] = (
    "down the dusty staircase before moving the shelving units.",
    "up the spare cables tucked behind the conference credenza.",
    "out every stale entry from the quarterly inventory ledger.",
    "off the balcony lamps once daylight reaches the courtyard.",
    "over the revised blueprint prior to scheduling the carpenter.",
    "through the narrow corridor toward the loading elevator.",
    "into the cedar cabinet where folded linen towels stay dry.",
    "every loose fastener along the southern fence perimeter.",
    "all expired coupons clipped onto the pantry bulletin board.",
    "an extra folding chair beside the oak dining table.",
    "this ceramic pitcher onto the top pantry rack carefully.",
    "that rusted padlock securing the garden toolshed door.",
    "these printed handouts into the blue presentation binder.",
    "those spare batteries inside the waterproof tackle box.",
    "the brass hinges before painting the cellar doorframe.",
    "a folded tarp beneath the freshly trimmed hedge branches.",
    "our canvas awning whenever afternoon gusts roll inland.",
    "your spare notebook next to the hallway coat rack.",
    "the stacked crates beside the north garage pillar.",
    "all wooden shutters prior to the forecast thunderclouds.",
    "rooms glowed warmly beside the brick fireplace after dusk.",
    "signals faded slowly along the winding valley highway.",
    "winds swept dry leaves across the empty tennis courts.",
    "several draft diagrams before archiving the older folder.",
    "access for contractors inspecting the rooftop ventilation units.",
    "windows rattled softly whenever freight trains passed nearby.",
    "paths curved gently around the shaded botanical pond.",
    "lamps flickered twice during the brief voltage drop.",
    "notes waited neatly stacked near the reception desk.",
    "clouds gathered quickly above the distant timber ridge.",
    "bells echoed clearly across the quiet stone plaza.",
    "petals drifted lightly over the wet garden terrace.",
    "trails narrowed sharply past the weathered wooden footbridge.",
    "sheets hung still beneath the sunlit patio pergola.",
    "quietly across the porch while sprinklers watered the lawn.",
    "steadily toward the ferry terminal before boarding closed.",
    "carefully onto the workbench away from stray sawdust.",
    "slowly behind the hedgerow as evening fog settled.",
    "rows of potted herbs lined the narrow kitchen sill.",
    "frames rested flat against the freshly painted wall.",
)


def _norm_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _rand_chars(rng: random.Random, alphabet: str, k: int) -> str:
    return "".join(rng.choice(alphabet) for _ in range(k))


def _rand_swift(rng: random.Random) -> str:
    base = _rand_chars(rng, _UPPER_CHARS, 4) + rng.choice(_SWIFT_COUNTRIES) + _rand_chars(rng, _UPPER_CHARS, 2)
    return base + "XXX" if rng.random() < 0.5 else base


def _rand_secret(rng: random.Random, kind: int) -> str:
    if kind == 0:
        return "sk_live_" + _rand_chars(rng, _ALNUM_CHARS, rng.randint(18, 24))
    if kind == 1:
        return "ghp_" + _rand_chars(rng, _ALNUM_CHARS, rng.randint(20, 26))
    if kind == 2:
        return (
            "eyJ" + _rand_chars(rng, _ALNUM_CHARS, 14)
            + ".eyJ" + _rand_chars(rng, _ALNUM_CHARS, 14)
            + "." + _rand_chars(rng, _ALNUM_CHARS, 12)
        )
    pw_len = rng.randint(10, 14)
    chars = [
        rng.choice(_UPPER_CHARS),
        rng.choice(_LOWER_CHARS),
        rng.choice(_DIGIT_CHARS),
        rng.choice(_PW_SYMS),
    ]
    pool = _ALNUM_CHARS + _PW_SYMS
    chars.extend(rng.choice(pool) for _ in range(pw_len - len(chars)))
    rng.shuffle(chars)
    return "".join(chars)


def _apply_span_safe_edits(
    text: str,
    spans: Sequence[Mapping[str, Any]],
    edits: Sequence[Tuple[int, int, str, bool]],
) -> Optional[Tuple[str, List[Dict[str, Any]]]]:
    if not edits:
        return None
    ordered = sorted(edits, key=lambda e: (e[0], e[1]))
    for idx in range(1, len(ordered)):
        if ordered[idx][0] < ordered[idx - 1][1]:
            return None
    out_parts: List[str] = []
    pos = 0
    span_list = [dict(sp) for sp in spans]
    edit_by_span: Dict[int, str] = {}
    for es, ee, rep, is_span in ordered:
        out_parts.append(text[pos:es])
        out_parts.append(rep)
        pos = ee
        if is_span:
            for si, sp in enumerate(span_list):
                if int(sp["start"]) == es and int(sp["end"]) == ee:
                    edit_by_span[si] = rep
                    break
    out_parts.append(text[pos:])
    new_text = "".join(out_parts)

    new_spans: List[Dict[str, Any]] = []
    for si, sp in enumerate(span_list):
        os_, oe_ = int(sp["start"]), int(sp["end"])
        shift_s = 0
        shift_e = 0
        for es, ee, rep, _ in ordered:
            d = len(rep) - (ee - es)
            if ee <= os_:
                shift_s += d
                shift_e += d
            elif es == os_ and ee == oe_:
                shift_e += d
            elif es >= oe_:
                continue
            else:
                return None
        ns = os_ + shift_s
        ne = oe_ + shift_e
        if not (0 <= ns < ne <= len(new_text)):
            return None
        rep_txt = edit_by_span.get(si)
        if rep_txt is not None and new_text[ns:ne] != rep_txt:
            return None
        if rep_txt is None and new_text[ns:ne] != str(sp["text"]):
            return None
        new_spans.append({
            "start": ns,
            "end": ne,
            "label": str(sp["label"]),
            "text": new_text[ns:ne],
        })
    return new_text, new_spans


def _strip_markdown_outside_spans(
    text: str,
    spans: Sequence[Mapping[str, Any]],
    rng: random.Random,
) -> Optional[Tuple[str, List[Dict[str, Any]]]]:
    edits: List[Tuple[int, int, str, bool]] = []
    used: List[Tuple[int, int]] = [(int(sp["start"]), int(sp["end"])) for sp in spans]

    def _free(a: int, b: int) -> bool:
        return all(b <= us or a >= ue for us, ue in used)

    m_lead = re.match(r"^(?:[-*]\s+|\d+\.\s+)", text)
    if m_lead and _free(0, m_lead.end()):
        edits.append((0, m_lead.end(), "", False))

    for m in re.finditer(r"\*\*", text):
        if _free(m.start(), m.end()):
            edits.append((m.start(), m.end(), "", False))

    if edits:
        res = _apply_span_safe_edits(text, spans, edits)
        if res is None:
            return None
        cur_text, cur_spans = res
    else:
        cur_text, cur_spans = text, [dict(sp) for sp in spans]

    sub_edits: List[Tuple[int, int, str, bool]] = []
    used2 = [(int(sp["start"]), int(sp["end"])) for sp in cur_spans]

    def _free2(a: int, b: int) -> bool:
        return all(b <= us or a >= ue for us, ue in used2)

    for src, dst_opts in _MD_LABEL_SUBS:
        idx = cur_text.find(src)
        while idx >= 0:
            dst = rng.choice(dst_opts)
            end = idx + len(src)
            while dst.endswith(" ") and end < len(cur_text) and cur_text[end] == " " and _free2(idx, end + 1):
                end += 1
            if _free2(idx, end):
                sub_edits.append((idx, end, dst, False))
                used2.append((idx, end))
                break
            idx = cur_text.find(src, end)

    if sub_edits:
        res2 = _apply_span_safe_edits(cur_text, cur_spans, sub_edits)
        if res2 is not None:
            cur_text, cur_spans = res2
    else:
        colon_edits: List[Tuple[int, int, str, bool]] = []
        for m in re.finditer(r":\s+", cur_text):
            if m.start() < 40 and _free2(m.start(), m.end()):
                colon_edits.append((m.start(), m.end(), " ", False))
                break
        if colon_edits:
            res2 = _apply_span_safe_edits(cur_text, cur_spans, colon_edits)
            if res2 is not None:
                cur_text, cur_spans = res2

    lead_trim = len(cur_text) - len(cur_text.lstrip())
    if lead_trim > 0:
        if any(int(sp["start"]) < lead_trim for sp in cur_spans):
            return None
        cur_text = cur_text[lead_trim:]
        cur_spans = [
            {
                "start": int(sp["start"]) - lead_trim,
                "end": int(sp["end"]) - lead_trim,
                "label": sp["label"],
                "text": sp["text"],
            }
            for sp in cur_spans
        ]
    if cur_text == text or len(cur_text) < 12:
        return None
    return cur_text, cur_spans


def generate_bos_homograph_negatives(
    count: int = 500,
    seed: int = 20261230,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed + 7919)
    traps_lower = {t.strip().lower() for t in load_redact_negative_traps()}
    pairs = [(h, t) for h in _BOS_HOMOGRAPH_HEADS for t in _BOS_VERB_TAILS]
    rng.shuffle(pairs)
    out: List[Dict[str, Any]] = []
    for head, tail in pairs:
        text = f"{head} {tail}"
        if text.lower() in traps_lower:
            continue
        idx = len(out)
        out.append({
            "id": f"boshom_{idx:04d}",
            "uid": f"boshom_{idx:04d}",
            "domain": "bos_homograph_neg",
            "sha256": _norm_sha(text),
            "text": text,
            "spans": [],
            "has_hard_neg_label": True,
        })
        if len(out) >= count:
            break
    return out


def augment_train_rows(
    train_rows: Sequence[Dict[str, Any]],
    seed: int = 20261230,
    max_aug_rows: int = 12000,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    aug_rows: List[Dict[str, Any]] = []
    seen_shas = {str(r.get("sha256", "")) for r in train_rows}

    def _emit(src_row: Mapping[str, Any], new_text: str, new_spans: List[Dict[str, Any]], tag: str) -> None:
        sha = _norm_sha(new_text)
        if sha in seen_shas:
            return
        seen_shas.add(sha)
        aug_rows.append({
            "id": f"{src_row['id']}_{tag}",
            "uid": str(src_row["uid"]),
            "domain": str(src_row.get("domain", "aug")),
            "sha256": sha,
            "text": new_text,
            "spans": new_spans,
            "has_hard_neg_label": bool(src_row.get("has_hard_neg_label", False)),
        })

    for row in train_rows:
        text = str(row["text"])
        spans = row["spans"]
        if ("**" in text or text.startswith("- ") or ":" in text) and rng.random() < 0.25:
            res = _strip_markdown_outside_spans(text, spans, rng)
            if res is not None:
                _emit(row, res[0], res[1], "md")

        if not spans:
            continue

        span_edits: List[Tuple[int, int, str, bool]] = []
        edit_tag = ""
        for sp in spans:
            st = str(sp["text"])
            lbl = str(sp["label"])
            s, e = int(sp["start"]), int(sp["end"])
            if lbl == "CONTACT" and _PHONE_DASH_RE.match(st) and rng.random() < 0.15:
                m = _PHONE_DASH_RE.match(st)
                assert m is not None
                span_edits.append((s, e, f"({m.group(1)}) {m.group(2)}-{m.group(3)}", True))
                edit_tag = edit_tag or "ph"
            elif lbl == "FIN-PAY" and _CARD_SPACE_RE.match(st) and rng.random() < 0.15:
                span_edits.append((s, e, st.replace(" ", ""), True))
                edit_tag = edit_tag or "cc"
            elif lbl == "GOV-ID" and _SSN_DASH_RE.match(st):
                if rng.random() < 0.15:
                    span_edits.append((s, e, st.replace("-", " "), True))
                    edit_tag = edit_tag or "ssn"
                if rng.random() < 0.10:
                    bos_text = f"{st}{rng.choice((' is on file.', ' was verified.'))}"
                    bos_spans = [{"start": 0, "end": len(st), "label": "GOV-ID", "text": st}]
                    _emit(row, bos_text, bos_spans, "ssnbos")
            elif lbl == "FIN-PAY" and _SWIFT_RE.match(st) and rng.random() < 0.15:
                span_edits.append((s, e, _rand_swift(rng), True))
                edit_tag = edit_tag or "sw"
            elif lbl == "SECRET" and ";" not in st and len(st) >= 8 and rng.random() < 0.15:
                span_edits.append((s, e, _rand_secret(rng, rng.randint(0, 3)), True))
                edit_tag = edit_tag or "sec"

        if span_edits:
            res = _apply_span_safe_edits(text, spans, span_edits)
            if res is not None:
                _emit(row, res[0], res[1], edit_tag)

    rng.shuffle(aug_rows)
    aug_rows = aug_rows[:max_aug_rows]
    bos_negs = generate_bos_homograph_negatives(count=500, seed=seed)
    return list(train_rows) + aug_rows + bos_negs


def calibrate_thresholds_with_traps(
    val_corp: EncodedCorpus,
    val_scores: np.ndarray,
    trap_texts: Sequence[str],
    trap_toks: Sequence[Sequence[Token]],
    trap_cands: Sequence[np.ndarray],
    trap_scores: Sequence[np.ndarray],
    *,
    hrec_shift: int,
    hyst_gap: int,
    crf_cfg: Optional[Mapping[str, Any]] = None,
    init_th: Optional[Sequence[int]] = None,
    trap_penalty: float = 0.50,
) -> List[int]:
    eff_crf = dict(crf_cfg) if crf_cfg is not None else {
        "hyst_gap": int(hyst_gap),
        "hysteresis_same_class": True,
        "bridge_hyphen": True,
        "bridge_amp_class_indices": [],
        "bridge_phone_parens_class_indices": [1],
        "bridge_comma_class_indices": [],
        "bridge_initial_dot_class_indices": [0],
    }
    eff_crf["hyst_gap"] = int(hyst_gap)
    min_allowed = 64 + hrec_shift + hyst_gap + 1
    th = [max(min_allowed, int(x)) for x in (init_th if init_th is not None else [max(min_allowed, 70)] * NUM_CLASSES)]
    for _ in range(3):
        improved = False
        for c in range(NUM_CLASSES):
            best_t = th[c]
            best_sc = -1e9
            for t_val in range(min_allowed, 96):
                cand = list(th)
                cand[c] = t_val
                p2 = margin_tournament_hysteresis(val_scores, cand, hyst_gap)
                sp2 = scatter_cand_to_sent(val_corp, p2)
                sent_cls = [apply_hysteresis_crf(sp2[i], eff_crf) for i in range(len(val_corp.rows))]
                res = eval_sent_cls(val_corp, sent_cls, crf_cfg=eff_crf)
                sc = 0.50 * res["micro_F1"] + 0.50 * res["macro_F1"]
                if trap_scores:
                    tfps = _count_trap_fps(trap_texts, trap_toks, trap_cands, trap_scores, cand, eff_crf)
                    sc -= trap_penalty * tfps
                sc += 0.00002 * min(t_val, 78)
                if sc > best_sc:
                    best_sc = sc
                    best_t = t_val
            if best_t != th[c]:
                th[c] = best_t
                improved = True
        if not improved:
            break
    return th


def predict_texts(
    model: Mapping[str, Any],
    texts: Sequence[str],
    *,
    unigram_xf: Optional[XorBloomierFilter] = None,
    bigram_xf: Optional[BigramXorBloomierFilter] = None,
    zero_xor: bool = False,
) -> List[List[Tuple[int, int, str, str]]]:
    if unigram_xf is None and not zero_xor:
        unigram_xf = XorBloomierFilter.from_dict(model["unigram_xor"])
    if bigram_xf is None and not zero_xor:
        bigram_xf = BigramXorBloomierFilter.from_dict(model["bigram_xor"])
    af_matcher = _prepare_affix_matcher(model["affix_rules"])
    ct_words = {str(k).lower(): int(v) for k, v in model["context_triggers"]["word_to_id"].items()}
    ct_ci_words = {str(k).lower(): int(v) for k, v in model["context_triggers"]["ci_word_to_id"].items()}
    p1_edges = model["p1_spec"]["bin_edges"]
    p1_fn = model["pass1_trees"]["feature_names"]
    p2_fn = model["pass2_trees"]["feature_names"]
    t_high = [int(model["thresholds"][c]) for c in CLASSES]
    crf_cfg = model["crf"]
    hyst_gap = int(crf_cfg["hyst_gap"])
    bio_cfg = model["bio"]

    results: List[List[Tuple[int, int, str, str]]] = []
    for text in texts:
        toks = tokenize(text)
        w_ids, _, stf_ids, bg_ids, _, _ = encode_sentence_tapes(
            toks, unigram_xf, bigram_xf, af_matcher, ct_words, ct_ci_words, zero_xor=zero_xor
        )
        T = len(toks)
        cands = [ti for ti in range(T) if toks[ti].struct_state != ST_NON_CAND]
        if not cands:
            results.append([])
            continue

        Xw = np.array([[w_ids[ti + o] if 0 <= ti + o < T else BOS_ID for o in W_OFFSETS] for ti in cands], dtype=np.int16)
        Xstf = np.array([[stf_ids[ti + o] if 0 <= ti + o < T else ST_NON_CAND for o in STF_OFFSETS] for ti in cands], dtype=np.int8)
        Xbg = np.array([[bg_ids[ti + o] if 0 <= ti + o < T else 0 for o in BG_OFFSETS] for ti in cands], dtype=np.int8)
        p1_cols = (
            [Xw[:, j] for j in range(len(W_OFFSETS))]
            + [Xstf[:, j] for j in range(len(STF_OFFSETS))]
            + [Xbg[:, j] for j in range(len(BG_OFFSETS))]
        )
        p1_sc = eval_shared_trunk_softmax_ensemble(model["pass1_trees"]["trees"], p1_cols, p1_fn)
        p1_cids = compute_p1_ids(p1_sc, p1_edges)
        sp1 = [_w_id_to_p1_non_cand(wid) for wid in w_ids]
        for ci, ti in enumerate(cands):
            sp1[ti] = int(p1_cids[ci])
        Xp1 = np.array([[sp1[ti + o] if 0 <= ti + o < T else P1_BOS_ID for o in P2_P1_OFFSETS] for ti in cands], dtype=np.int8)
        p2_cols = p1_cols + [Xp1[:, j] for j in range(len(P2_P1_OFFSETS))]
        p2_sc = eval_shared_trunk_softmax_ensemble(model["pass2_trees"]["trees"], p2_cols, p2_fn, init_acc=p1_sc)

        cand_p2 = margin_tournament_hysteresis(p2_sc, t_high, hyst_gap)
        tok_p2 = np.zeros(T, dtype=np.int32)
        for ci, ti in enumerate(cands):
            tok_p2[ti] = int(cand_p2[ci])
        tok_cls = apply_hysteresis_crf(tok_p2, crf_cfg)

        split_before: Set[int] = set()
        if bio_cfg["trees"]:
            bcols: List[List[int]] = [[] for _ in range(len(BIO_SPLIT_FEAT_NAMES))]
            brefs: List[int] = []
            for cur_ti in range(1, T):
                if (
                    toks[cur_ti - 1].struct_state != ST_NON_CAND
                    and toks[cur_ti].struct_state != ST_NON_CAND
                    and int(tok_cls[cur_ti]) > 0
                    and int(tok_cls[cur_ti - 1]) == int(tok_cls[cur_ti])
                ):
                    bcols[0].append(w_ids[cur_ti - 2] if cur_ti >= 2 else BOS_ID)
                    bcols[1].append(w_ids[cur_ti - 1])
                    bcols[2].append(w_ids[cur_ti])
                    bcols[3].append(w_ids[cur_ti + 1] if cur_ti + 1 < T else BOS_ID)
                    bcols[4].append(stf_ids[cur_ti - 1])
                    bcols[5].append(stf_ids[cur_ti])
                    bcols[6].append(bg_ids[cur_ti])
                    bcols[7].append(int(tok_cls[cur_ti - 1]))
                    bcols[8].append(int(tok_cls[cur_ti]))
                    bcols[9].append(int(tok_cls[cur_ti + 1]) if cur_ti + 1 < T else 0)
                    brefs.append(cur_ti)
            if brefs:
                sc_b = eval_scalar_odt_ensemble(
                    bio_cfg["trees"], [np.asarray(c, dtype=np.int32) for c in bcols], bio_cfg["features"]
                )
                bthr = int(bio_cfg["split_thr"])
                for ti, sc in zip(brefs, sc_b):
                    if int(sc) >= bthr:
                        split_before.add(ti)

        raw = decode_sentence(toks, tok_cls, split_before, crf_cfg=crf_cfg, text=text)
        results.append([(s, e, lbl, text[s:e]) for s, e, lbl in raw])
    return results


def _score_traps_p2(
    texts_in: Sequence[str],
    unigram_xf: XorBloomierFilter,
    bigram_xf: BigramXorBloomierFilter,
    af_matcher: AffixMatcher,
    ct_words: Mapping[str, int],
    ct_ci_words: Mapping[str, int],
    p1_trees: Sequence[Mapping[str, Any]],
    p2_trees: Sequence[Mapping[str, Any]],
    p1_edges: Mapping[str, Sequence[int]],
) -> Tuple[List[List[Token]], List[np.ndarray], List[np.ndarray]]:
    toks_all: List[List[Token]] = []
    cands_all: List[np.ndarray] = []
    scores_all: List[np.ndarray] = []
    for txt in texts_in:
        toks = tokenize(txt)
        w_ids, _, stf_ids, bg_ids, _, _ = encode_sentence_tapes(
            toks, unigram_xf, bigram_xf, af_matcher, ct_words, ct_ci_words
        )
        T = len(toks)
        cands = [ti for ti in range(T) if toks[ti].struct_state != ST_NON_CAND]
        toks_all.append(toks)
        cands_all.append(np.asarray(cands, dtype=np.int32))
        if not cands:
            scores_all.append(np.zeros((0, NUM_CLASSES), dtype=np.int32))
            continue
        Xw = np.array([[w_ids[ti + o] if 0 <= ti + o < T else BOS_ID for o in W_OFFSETS] for ti in cands], dtype=np.int16)
        Xstf = np.array([[stf_ids[ti + o] if 0 <= ti + o < T else ST_NON_CAND for o in STF_OFFSETS] for ti in cands], dtype=np.int8)
        Xbg = np.array([[bg_ids[ti + o] if 0 <= ti + o < T else 0 for o in BG_OFFSETS] for ti in cands], dtype=np.int8)
        p1_cols = (
            [Xw[:, j] for j in range(len(W_OFFSETS))]
            + [Xstf[:, j] for j in range(len(STF_OFFSETS))]
            + [Xbg[:, j] for j in range(len(BG_OFFSETS))]
        )
        p1_sc = eval_shared_trunk_softmax_ensemble(p1_trees, p1_cols, P1_FEAT_NAMES)
        p1_cids = compute_p1_ids(p1_sc, p1_edges)
        sp1 = [_w_id_to_p1_non_cand(wid) for wid in w_ids]
        for ci, ti in enumerate(cands):
            sp1[ti] = int(p1_cids[ci])
        Xp1 = np.array([[sp1[ti + o] if 0 <= ti + o < T else P1_BOS_ID for o in P2_P1_OFFSETS] for ti in cands], dtype=np.int8)
        p2_cols = p1_cols + [Xp1[:, j] for j in range(len(P2_P1_OFFSETS))]
        scores_all.append(eval_shared_trunk_softmax_ensemble(p2_trees, p2_cols, P2_FEAT_NAMES, init_acc=p1_sc))
    return toks_all, cands_all, scores_all


def _count_trap_fps(
    trap_texts: Sequence[str],
    trap_toks: Sequence[Sequence[Token]],
    trap_cands: Sequence[np.ndarray],
    trap_scores: Sequence[np.ndarray],
    th: Sequence[int],
    crf_cfg: Mapping[str, Any],
) -> int:
    hyst_gap = int(crf_cfg["hyst_gap"])
    fps = 0
    for txt, toks, cands, sc in zip(trap_texts, trap_toks, trap_cands, trap_scores):
        if sc.shape[0] == 0:
            continue
        p2_c = margin_tournament_hysteresis(sc, th, hyst_gap)
        tok_p2 = np.zeros(len(toks), dtype=np.int32)
        for ci, ti in enumerate(cands):
            tok_p2[int(ti)] = int(p2_c[ci])
        tok_cls = apply_hysteresis_crf(tok_p2, crf_cfg)
        if decode_sentence(toks, tok_cls, None, crf_cfg=crf_cfg, text=txt):
            fps += 1
    return fps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--teacher-train", type=Path, default=TEACHER_TRAIN_PATH)
    parser.add_argument("--val", type=Path, default=VAL_PATH)
    parser.add_argument("--teacher-val", type=Path, default=TEACHER_VAL_PATH)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-val-rows", type=int, default=None)
    parser.add_argument("--n-folds", type=int, default=3)
    parser.add_argument("--p1-trees", type=int, default=26)
    parser.add_argument("--p2-trees", type=int, default=26)
    parser.add_argument("--bio-trees", type=int, default=8)
    parser.add_argument("--logit-scale", type=float, default=0.125)
    parser.add_argument("--alpha-kd", type=float, default=None)
    parser.add_argument("--hrec-shift", type=int, default=3)
    parser.add_argument("--lam", type=float, default=24.0)
    parser.add_argument("--min-leaf-h", type=float, default=12.0)
    parser.add_argument("--reg-cat", type=float, default=40.0)
    parser.add_argument("--max-uni-keys", type=int, default=48000)
    parser.add_argument("--max-bi-pairs", type=int, default=40000)
    parser.add_argument("--max-ctx-words", type=int, default=240)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--out", type=Path, default=OUT_MODEL_PATH)
    args = parser.parse_args()

    t0_all = time.perf_counter()
    train_rows, teacher_train = load_rows_and_teacher(args.train, args.teacher_train, max_rows=args.max_train_rows)
    val_rows, teacher_val = load_rows_and_teacher(args.val, args.teacher_val, max_rows=args.max_val_rows)
    train_rows = augment_train_rows(train_rows, seed=args.seed)
    if args.alpha_kd is None:
        alpha_kd = 0.20 if teacher_train else 0.0
    else:
        alpha_kd = float(args.alpha_kd) if teacher_train else 0.0

    train_toks = [tokenize(r["text"]) for r in train_rows]
    val_toks = [tokenize(r["text"]) for r in val_rows]

    affix_raw = build_affix_rules(train_rows, train_toks)
    af_matcher = _prepare_affix_matcher(affix_raw)
    ctx_triggers = build_context_triggers(train_rows, train_toks, max_words=args.max_ctx_words)
    ct_words = ctx_triggers["word_to_id"]
    ct_ci_words = ctx_triggers["ci_word_to_id"]
    total_word_states = CT_WORDS_OFFSET + len(ct_words)

    unigram_xf, bigram_xf, uni_stats, bi_stats = build_shared_xor_filters(
        train_rows, train_toks, max_uni_keys=args.max_uni_keys, max_bi_pairs=args.max_bi_pairs
    )

    train_corp = encode_corpus(
        train_rows, train_toks, teacher_train, unigram_xf, bigram_xf, af_matcher, ct_words, ct_ci_words,
        alpha_kd=alpha_kd, n_folds=args.n_folds,
    )
    val_corp = encode_corpus(
        val_rows, val_toks, teacher_val, unigram_xf, bigram_xf, af_matcher, ct_words, ct_ci_words,
        alpha_kd=alpha_kd, n_folds=args.n_folds,
    )

    word_masks = _build_word_semantic_masks(ct_words, ct_ci_words, total_word_states)
    stf_masks = _build_stf_semantic_masks()
    bg_masks = _build_bg_semantic_masks()
    p1_masks_all = _build_p1_semantic_masks()
    p2cls_masks = _build_small_masks(NUM_CLASSES + 1)

    p1_cards = [total_word_states] * len(W_OFFSETS) + [NUM_STRUCT_STATES] * len(STF_OFFSETS) + [16] * len(BG_OFFSETS)
    p1_masks = [word_masks] * len(W_OFFSETS) + [stf_masks] * len(STF_OFFSETS) + [bg_masks] * len(BG_OFFSETS)

    p1_tr_cols = (
        [train_corp.X_w[:, j] for j in range(len(W_OFFSETS))]
        + [train_corp.X_stf[:, j] for j in range(len(STF_OFFSETS))]
        + [train_corp.X_bg[:, j] for j in range(len(BG_OFFSETS))]
    )
    p1_wnx_tr = [train_corp.X_w_noxor[:, j] for j in range(len(W_OFFSETS))]
    p1_va_cols = (
        [val_corp.X_w[:, j] for j in range(len(W_OFFSETS))]
        + [val_corp.X_stf[:, j] for j in range(len(STF_OFFSETS))]
        + [val_corp.X_bg[:, j] for j in range(len(BG_OFFSETS))]
    )

    N_tr = train_corp.X_w.shape[0]
    cand_folds = train_corp.fold_ids[train_corp.cand_sent_idx]
    oof_p1 = np.full((N_tr, NUM_CLASSES), ACC_CENTER, dtype=np.int32)
    for fold in range(args.n_folds):
        tr_idx = [i for i in range(len(train_rows)) if int(train_corp.fold_ids[i]) != fold]
        va_idx = [i for i in range(len(train_rows)) if int(train_corp.fold_ids[i]) == fold]
        tr_rows_f = [train_rows[i] for i in tr_idx]
        tr_toks_f = [train_toks[i] for i in tr_idx]
        va_rows_f = [train_rows[i] for i in va_idx]
        va_toks_f = [train_toks[i] for i in va_idx]
        af_f = _prepare_affix_matcher(build_affix_rules(tr_rows_f, tr_toks_f))
        uxf_f, bxf_f, _, _ = build_shared_xor_filters(
            tr_rows_f, tr_toks_f, max_uni_keys=args.max_uni_keys, max_bi_pairs=args.max_bi_pairs
        )
        tr_c_f = encode_corpus(
            tr_rows_f, tr_toks_f, teacher_train, uxf_f, bxf_f, af_f, ct_words, ct_ci_words,
            alpha_kd=alpha_kd, n_folds=args.n_folds,
        )
        va_c_f = encode_corpus(
            va_rows_f, va_toks_f, teacher_train, uxf_f, bxf_f, af_f, ct_words, ct_ci_words,
            alpha_kd=alpha_kd, n_folds=args.n_folds,
        )
        X_tr_f = (
            [tr_c_f.X_w[:, j] for j in range(len(W_OFFSETS))]
            + [tr_c_f.X_stf[:, j] for j in range(len(STF_OFFSETS))]
            + [tr_c_f.X_bg[:, j] for j in range(len(BG_OFFSETS))]
        )
        X_va_f = (
            [va_c_f.X_w[:, j] for j in range(len(W_OFFSETS))]
            + [va_c_f.X_stf[:, j] for j in range(len(STF_OFFSETS))]
            + [va_c_f.X_bg[:, j] for j in range(len(BG_OFFSETS))]
        )
        X_wnx_f = [tr_c_f.X_w_noxor[:, j] for j in range(len(W_OFFSETS))]
        df_f = make_dropout_fn(X_wnx_f, tr_c_f.is_seen_uni, 1000 + 73 * fold)
        trees_f, _ = fit_shared_trunk_softmax_ensemble(
            X_tr_f, P1_FEAT_NAMES, p1_cards, p1_masks, tr_c_f.y_kd, tr_c_f.sample_w,
            num_trees=args.p1_trees, depth=TREE_DEPTH, logit_scale=args.logit_scale,
            lam=args.lam, min_leaf_h=args.min_leaf_h, reg_cat=args.reg_cat, col_dropout_fn=df_f,
        )
        va_pos = np.nonzero(cand_folds == fold)[0]
        oof_p1[va_pos] = eval_shared_trunk_softmax_ensemble(trees_f, X_va_f, P1_FEAT_NAMES)
        print(f"OOF fold {fold + 1}/{args.n_folds} complete")

    p1_drop = make_dropout_fn(p1_wnx_tr, train_corp.is_seen_uni, 5555)
    p1_trees, _ = fit_shared_trunk_softmax_ensemble(
        p1_tr_cols, P1_FEAT_NAMES, p1_cards, p1_masks, train_corp.y_kd, train_corp.sample_w,
        num_trees=args.p1_trees, depth=TREE_DEPTH, logit_scale=args.logit_scale,
        lam=args.lam, min_leaf_h=args.min_leaf_h, reg_cat=args.reg_cat, col_dropout_fn=p1_drop,
    )
    val_p1 = eval_shared_trunk_softmax_ensemble(p1_trees, p1_va_cols, P1_FEAT_NAMES)
    p1_th = calibrate_thresholds_with_traps(
        val_corp, val_p1, (), (), (), (), hrec_shift=0, hyst_gap=0, init_th=[68] * NUM_CLASSES, trap_penalty=0.0
    )
    bin_edges = {
        cn: [max(1, p1_th[c] - 8), max(2, p1_th[c]), min(126, max(3, p1_th[c] + 10))]
        for c, cn in enumerate(CLASSES)
    }

    oof_p1_ids = compute_p1_ids(oof_p1, bin_edges)
    val_p1_ids = compute_p1_ids(val_p1, bin_edges)
    Xp1_tr = build_p1_window_features(train_corp, oof_p1_ids)
    Xp1_va = build_p1_window_features(val_corp, val_p1_ids)

    p2_cards = p1_cards + [P1_TOTAL_STATES] * len(P2_P1_OFFSETS)
    p2_masks = p1_masks + [p1_masks_all] * len(P2_P1_OFFSETS)
    p2_tr_cols = p1_tr_cols + [Xp1_tr[:, j] for j in range(len(P2_P1_OFFSETS))]
    p2_va_cols = p1_va_cols + [Xp1_va[:, j] for j in range(len(P2_P1_OFFSETS))]
    p2_drop = make_dropout_fn(p1_wnx_tr, train_corp.is_seen_uni, 8888, ent_drop_p=0.35, other_drop_p=0.03, bg_drop_p=0.35)
    p2_trees, _ = fit_shared_trunk_softmax_ensemble(
        p2_tr_cols, P2_FEAT_NAMES, p2_cards, p2_masks, train_corp.y_kd, train_corp.sample_w,
        num_trees=args.p2_trees, depth=TREE_DEPTH, lr=0.45, logit_scale=args.logit_scale,
        lam=args.lam, min_leaf_h=args.min_leaf_h, reg_cat=args.reg_cat,
        init_acc=oof_p1, col_dropout_fn=p2_drop,
    )
    train_p2 = eval_shared_trunk_softmax_ensemble(p2_trees, p2_tr_cols, P2_FEAT_NAMES, init_acc=oof_p1)
    val_p2 = eval_shared_trunk_softmax_ensemble(p2_trees, p2_va_cols, P2_FEAT_NAMES, init_acc=val_p1)

    traps = list(load_redact_negative_traps())
    trap_toks, trap_cands, trap_scores = _score_traps_p2(
        traps, unigram_xf, bigram_xf, af_matcher, ct_words, ct_ci_words, p1_trees, p2_trees, bin_edges
    )

    hrec_shift = int(args.hrec_shift)
    best_gap = 2
    best_th = [max(64 + hrec_shift + best_gap + 1, x) for x in p1_th]
    best_obj = -1e9
    base_crf_template: Dict[str, Any] = {
        "hysteresis_same_class": True,
        "bridge_hyphen": True,
        "bridge_amp_class_indices": [],
        "bridge_phone_parens_class_indices": [1],
        "bridge_comma_class_indices": [],
        "bridge_initial_dot_class_indices": [0],
    }
    for gap in (1, 2, 3, 4):
        trial_crf = dict(base_crf_template)
        trial_crf["hyst_gap"] = gap
        th_g = calibrate_thresholds_with_traps(
            val_corp, val_p2, traps, trap_toks, trap_cands, trap_scores,
            hrec_shift=hrec_shift, hyst_gap=gap, crf_cfg=trial_crf, init_th=p1_th,
        )
        p2m = margin_tournament_hysteresis(val_p2, th_g, gap)
        sp2 = scatter_cand_to_sent(val_corp, p2m)
        scls = [apply_hysteresis_crf(sp2[i], trial_crf) for i in range(len(val_rows))]
        res_g = eval_sent_cls(val_corp, scls, crf_cfg=trial_crf)
        fps_g = _count_trap_fps(traps, trap_toks, trap_cands, trap_scores, th_g, trial_crf)
        obj_g = 0.50 * res_g["micro_F1"] + 0.50 * res_g["macro_F1"] - 0.50 * fps_g
        if obj_g > best_obj:
            best_obj = obj_g
            best_gap = gap
            best_th = th_g

    if 64 + hrec_shift >= min(best_th) - best_gap:
        raise RuntimeError("hrec_shift violates 64 + hrec_shift < min(thr) - hyst_gap")

    crf_cfg: Dict[str, Any] = {
        "hyst_gap": int(best_gap),
        "hrec_shift": hrec_shift,
        "hysteresis_same_class": True,
        "bridge_hyphen": True,
        "bridge_amp_class_indices": [],
        "bridge_phone_parens_class_indices": [1],
        "bridge_comma_class_indices": [],
        "bridge_initial_dot_class_indices": [0],
    }

    va_sp2 = scatter_cand_to_sent(val_corp, margin_tournament_hysteresis(val_p2, best_th, best_gap))
    va_scls = [apply_hysteresis_crf(va_sp2[i], crf_cfg) for i in range(len(val_rows))]
    base_res = eval_sent_cls(val_corp, va_scls, crf_cfg=crf_cfg)
    base_obj = 0.50 * base_res["micro_F1"] + 0.50 * base_res["macro_F1"]
    base_fps = _count_trap_fps(traps, trap_toks, trap_cands, trap_scores, best_th, crf_cfg)

    for toggle_key in ("hysteresis_same_class", "bridge_hyphen"):
        trial = dict(crf_cfg)
        trial[toggle_key] = not crf_cfg[toggle_key]
        scls_t = [apply_hysteresis_crf(va_sp2[i], trial) for i in range(len(val_rows))]
        res_t = eval_sent_cls(val_corp, scls_t, crf_cfg=trial)
        obj_t = 0.50 * res_t["micro_F1"] + 0.50 * res_t["macro_F1"]
        fps_t = _count_trap_fps(traps, trap_toks, trap_cands, trap_scores, best_th, trial)
        if obj_t > base_obj + 0.0002 and fps_t <= base_fps:
            crf_cfg = trial
            va_scls = scls_t
            base_obj = obj_t
            base_fps = fps_t

    for list_key, cand_idx in (
        ("bridge_comma_class_indices", 1),
        ("bridge_amp_class_indices", 0),
    ):
        trial = dict(crf_cfg)
        trial[list_key] = [cand_idx]
        res_t = eval_sent_cls(val_corp, va_scls, crf_cfg=trial)
        obj_t = 0.50 * res_t["micro_F1"] + 0.50 * res_t["macro_F1"]
        fps_t = _count_trap_fps(traps, trap_toks, trap_cands, trap_scores, best_th, trial)
        if obj_t > base_obj + 0.0002 and fps_t <= base_fps:
            crf_cfg = trial
            base_obj = obj_t
            base_fps = fps_t

    tr_sp2 = scatter_cand_to_sent(train_corp, margin_tournament_hysteresis(train_p2, best_th, best_gap))
    tr_scls = [apply_hysteresis_crf(tr_sp2[i], crf_cfg) for i in range(len(train_rows))]

    bio_cards = [total_word_states] * 4 + [NUM_STRUCT_STATES] * 2 + [16] + [NUM_CLASSES + 1] * 3
    bio_masks = [word_masks] * 4 + [stf_masks] * 2 + [bg_masks] + [p2cls_masks] * 3
    X_b_tr, y_b_tr, w_b_tr, _ = build_bio_split_dataset(train_corp, tr_scls, include_gold_pairs=True)
    bio_trees = fit_scalar_odt_ensemble(
        X_b_tr, BIO_SPLIT_FEAT_NAMES, bio_cards, bio_masks, y_b_tr, w_b_tr,
        num_trees=args.bio_trees, depth=BIO_DEPTH,
    )
    bio_thr = 36
    val_sb: Dict[int, Set[int]] = {}
    if bio_trees:
        X_b_va, _, _, b_refs_va = build_bio_split_dataset(val_corp, va_scls, include_gold_pairs=False)
        if b_refs_va:
            sc_b_va = eval_scalar_odt_ensemble(bio_trees, X_b_va, BIO_SPLIT_FEAT_NAMES)
            best_b_obj = base_obj
            for thr in range(33, 49):
                cand_sb: Dict[int, Set[int]] = defaultdict(set)
                for (si, ti), sc in zip(b_refs_va, sc_b_va):
                    if int(sc) >= thr:
                        cand_sb[si].add(ti)
                res_b = eval_sent_cls(val_corp, va_scls, dict(cand_sb), crf_cfg=crf_cfg)
                obj_b = 0.50 * res_b["micro_F1"] + 0.50 * res_b["macro_F1"]
                if obj_b > best_b_obj or (obj_b == best_b_obj and thr > bio_thr):
                    best_b_obj = obj_b
                    bio_thr = thr
                    val_sb = dict(cand_sb)

    res_final = eval_sent_cls(val_corp, va_scls, val_sb, crf_cfg=crf_cfg)
    model: Dict[str, Any] = {
        "format": MODEL_FORMAT,
        "task": TASK_NAME,
        "classes": list(CLASSES),
        "font": {
            "family_name": "Glimpse Sans Redact",
            "ps_name": "GlimpseSansRedact",
            "palette_prefix": "--glimpseredact",
            "embed_css": "embed-redact.css",
            "style_underline_chars": True,
            "style_redact_chars": True,
            "disable_feature": "NPII",
            "redact_feature": "RDCT",
            "hide_badges_feature": "NBDG",
            "extra_features": ["HREC"],
            "classes": FONT_CLASS_SPECS,
            "extra_palettes": [
                {
                    "name": "classified",
                    "body_ink": [28, 27, 24, 255],
                    "palettes": [CLASSIFIED_PALETTE_QUAD for _ in range(NUM_CLASSES)],
                }
            ],
        },
        "unigram_xor": unigram_xf.to_dict(),
        "bigram_xor": bigram_xf.to_dict(),
        "affix_rules": affix_raw,
        "context_triggers": ctx_triggers,
        "word_tape": {
            "cap_num_gz": CAP_NUM_GZ,
            "cap_num_sh": CAP_NUM_SH,
            "cap_num_af": CAP_NUM_AF,
            "cap_total": CAP_TOTAL,
            "lc_cand_offset": LC_CAND_OFFSET,
            "lc_num_lcp": LC_NUM_LCP,
            "lc_cand_total": LC_CAND_TOTAL,
            "ctx_offset": CTX_OFFSET,
            "ctx_count": len(CT_FIXED_KEYS) + len(ct_words),
            "bos_id": BOS_ID,
            "total_states": total_word_states,
        },
        "p1_spec": {
            "active_states": P1_ACTIVE_STATES,
            "total_states": P1_TOTAL_STATES,
            "bin_edges": bin_edges,
            "non_cand_map": P1_NON_CAND_MAP,
        },
        "pass1_trees": {
            "depth": TREE_DEPTH,
            "num_trees": len(p1_trees),
            "shared_trunk_vector_leaf": True,
            "acc_min": ACC_MIN,
            "acc_max": ACC_MAX,
            "acc_center": ACC_CENTER,
            "leaf_min": LEAF_MIN,
            "leaf_max": LEAF_MAX,
            "logit_scale": float(args.logit_scale),
            "leaf_indexing": "msb_first",
            "feature_names": P1_FEAT_NAMES,
            "trees": p1_trees,
        },
        "pass2_trees": {
            "depth": TREE_DEPTH,
            "num_trees": len(p2_trees),
            "shared_trunk_vector_leaf": True,
            "init_from_pass1": True,
            "acc_min": ACC_MIN,
            "acc_max": ACC_MAX,
            "acc_center": ACC_CENTER,
            "leaf_min": LEAF_MIN,
            "leaf_max": LEAF_MAX,
            "logit_scale": float(args.logit_scale),
            "leaf_indexing": "msb_first",
            "p1_offsets": list(P2_P1_OFFSETS),
            "feature_names": P2_FEAT_NAMES,
            "trees": p2_trees,
        },
        "crf": crf_cfg,
        "bio": {
            "num_trees": len(bio_trees),
            "depth": BIO_DEPTH,
            "features": BIO_SPLIT_FEAT_NAMES,
            "acc_center": BIO_ACC_CENTER,
            "acc_max": BIO_ACC_MAX,
            "leaf_min": BIO_LEAF_MIN,
            "leaf_max": BIO_LEAF_MAX,
            "split_thr": int(bio_thr),
            "trees": bio_trees,
        },
        "thresholds": {CLASSES[c]: int(best_th[c]) for c in range(NUM_CLASSES)},
    }

    _write_json_auto(args.out, model)
    trap_preds = predict_texts(model, traps, unigram_xf=unigram_xf, bigram_xf=bigram_xf)
    trap_fp_count = sum(1 for p in trap_preds if p)
    wall_s = time.perf_counter() - t0_all

    print(f"Model     : {args.out} ({args.out.stat().st_size:,} bytes) | wall={wall_s:.2f}s")
    print(f"XOR       : uni={uni_stats['num_keys']}/{uni_stats['total_slots']} bi={bi_stats['num_keys']} ctx={len(ct_words)} alpha_kd={alpha_kd:.2f}")
    print(f"Val Final : P={res_final['micro_P']:.4f} R={res_final['micro_R']:.4f} MicroF1={res_final['micro_F1']:.4f} MacroF1={res_final['macro_F1']:.4f}")
    for cn in CLASSES:
        m = res_final["per_class"][cn]
        print(f"  {cn:8s}: P={m['P']:.4f} R={m['R']:.4f} F1={m['F1']:.4f} (TP={m['TP']}, FP={m['FP']}, FN={m['FN']})")
    print(f"Thresholds: {model['thresholds']} | hyst_gap={best_gap} | hrec_shift={hrec_shift}")
    print(f"BIO       : trees={len(bio_trees)} thr={bio_thr} active_val_splits={sum(len(v) for v in val_sb.values())}")
    print(f"Neg traps : {trap_fp_count}/{len(traps)} FP sentences")


if __name__ == "__main__":
    main()
