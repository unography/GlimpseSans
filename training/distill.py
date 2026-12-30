from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from glimpsesans.xor_filter import (
    BIGRAM_HI_BITS,
    BIGRAM_LO_BITS,
    BIGRAM_MAX_HUB_DEGREE,
    BIGRAM_XLC_BITS,
    BigramXorBloomierFilter,
    NER_MULTS,
    NER_PARTITION_SIZES,
    NER_PRIMES,
    UNIGRAM_HI_BITS,
    UNIGRAM_LO_BITS,
    UNIGRAM_XLC_BITS,
    XorBloomierFilter,
    fold_latin_alpha,
    fold_latin_keep_case,
)
from training.prepare_datasets import load_negative_prose_probes, load_showcase_probes

MODEL_FORMAT = "glimpsesans-ner-1"

MAX_XOR_WORD_LEN = 16

DATA_DIR = REPO_ROOT / "training" / "data"
TRAIN_PATH = DATA_DIR / "train.jsonl"
TEACHER_TRAIN_PATH = DATA_DIR / "teacher_train.jsonl"
AFFIX_STATS_PATH = DATA_DIR / "affix_teacher_stats.npz"
MANIFEST_PATH = DATA_DIR / "quarantine_manifest.json"
DEV_PATH = DATA_DIR / "dev.jsonl"
TEACHER_DEV_PATH = DATA_DIR / "teacher_dev.jsonl"
OUT_MODEL_PATH = REPO_ROOT / "model" / "ner_model.json.gz"

CLASSES: Tuple[str, ...] = ("PER", "ORG", "LOC", "PROD")
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = 4

CAP_NUM_GZ = 16
CAP_NUM_SH = 4
CAP_NUM_AF = 16
CAP_TOTAL = CAP_NUM_GZ * CAP_NUM_SH * CAP_NUM_AF

LC_CAND_OFFSET = 1024
LC_CAND_NUM_LCP = 4
LC_CAND_TOTAL = CAP_NUM_GZ * LC_CAND_NUM_LCP * CAP_NUM_AF

CTX_OFFSET = 2048
CTX_OTHER_ID = 2048
CTX_COMMA_ID = 2049
CTX_AMP_ID = 2050
CTX_HYPHEN_ID = 2051
CTX_POSS_ID = 2052
CTX_CONN_OF_ID = 2053
CTX_CONN_AND_ID = 2054
CTX_CONN_THE_ID = 2055
CTX_CONN_DE_ID = 2056
CTX_PARENS_QUOTE_ID = 2057
CTX_CONN_FOR_ID = 2058
CTX_PREP_IN_ID = 2059
CTX_PREP_AT_ID = 2060
CTX_PREP_TO_FROM_ID = 2061
CTX_PREP_BY_WITH_ID = 2062
CTX_DET_INDEF_ID = 2063
CTX_POSS_DEM_ID = 2064
CTX_TITLE_ROLE_ID = 2065
CTX_VERB_LOC_ID = 2066
CTX_VERB_ORG_ID = 2067
CTX_VERB_PER_ID = 2068
CTX_VERB_PROD_ID = 2069
CTX_ANTI_COMMON_ID = 2070
CTX_LEARNED_OFFSET = 2071
CTX_NUM_LEARNED_BUCKETS = 121
CTX_TOTAL = 144

SPECIAL_OFFSET = 2192
W_LC_CAMEL_PROD = 2192
W_INITIAL = 2193
W_DOTTED_LOC = 2194
W_DOTTED_ORG = 2195
W_AMP_ORG = 2196
W_AMP_STOP = 2197
W_NUM = 2198
W_ALNUM_CAND = 2199
W_ABBR_DOT = 2200
W_BOS = 2201
TOTAL_WORD_TAPE_STATES = 2202

MORPH_NUM_REGIMES = 6
MORPH_NUM_FINE_AF = 64
MORPH_TOTAL_STATES = MORPH_NUM_REGIMES * MORPH_NUM_FINE_AF
MORPH_NON_CAP_ID = 0
FINE_AF_DEFAULT = 1
FINE_AF_NON_ENT = 2
FINE_AF_VOWELLESS = 3
FINE_AF_SHORT = 4
FINE_AF_CLUSTER_OFFSET = 5
FINE_AF_NUM_CLUSTERS = 59

UNIGRAM_CLASS_NAMES: List[str] = [
    "NONE",
    "STOP_STRICT",
    "STOP_THE",
    "PER_GIVEN",
    "PER_SURNAME",
    "ORG_CORE",
    "LOC_CORE",
    "PROD_CORE",
    "AMB_PER_LOC",
    "AMB_ORG_PROD",
    "AMB_PER_ORG",
    "AMB_MODIFIER",
    "TITLE_ROLE",
    "ORG_HEAD",
    "LOC_HEAD",
    "PROD_HEAD",
]

BIGRAM_CLASS_NAMES: List[str] = [
    "BG_NONE",
    "BG_STOP",
    "BG_PER_PURE",
    "BG_ORG_PURE",
    "BG_LOC_PURE",
    "BG_PROD_PURE",
    "BG_SPLIT",
    "BG_AMB_LOC_ORG",
    "BG_PER_CTX",
    "BG_ORG_CTX",
    "BG_LOC_CTX",
    "BG_PROD_CTX",
    "BG_AMB_PER_ORG",
    "BG_AMB_ORG_PROD",
    "BG_AMB_PER_LOC",
    "BG_MULTI_PURE",
]

P1_NON_CAND_OFFSET = 48
P1_NON_CAND_MAP: Dict[str, int] = {
    "OTHER": 48,
    "COMMA": 49,
    "AMP": 50,
    "HYPHEN": 51,
    "POSS": 52,
    "CONN_OF": 53,
    "CONN_AND": 54,
    "CONN_THE": 55,
    "CONN_DE": 56,
    "NUM": 57,
    "CONN_FOR": 58,
    "PREP_IN": 59,
    "PREP_AT": 60,
    "PREP_TO_FROM": 61,
    "PREP_BY_WITH": 62,
    "DET_INDEF": 63,
    "POSS_DEM": 64,
    "TITLE_ROLE": 65,
    "VERB_LOC": 66,
    "VERB_ORG": 67,
    "VERB_PER": 68,
    "VERB_PROD": 69,
    "ANTI_COMMON": 70,
    "BOS": 71,
}
P1_BOS_ID = P1_NON_CAND_MAP["BOS"]
P1_TOTAL_STATES = 72

ACC_MIN = 0
ACC_MAX = 127
ACC_CENTER = 64
LEAF_MIN = -8
LEAF_MAX = 8
TREE_DEPTH = 7

P1_NUM_TREES = 38
P2_NUM_TREES = 22

BIO_ACC_MIN = 0
BIO_ACC_MAX = 63
BIO_ACC_CENTER = 32
BIO_LEAF_MIN = -4
BIO_LEAF_MAX = 4
BIO_DEPTH = 6
BIO_SANDWICH_TREES = 4
BIO_SPLIT_TREES = 12

WINDOW_OFFSETS: Tuple[int, ...] = (-3, -2, -1, 0, 1, 2, 3)
BIGRAM_OFFSETS: Tuple[int, ...] = (-1, 0, 1)
MORPH_OFFSETS: Tuple[int, ...] = (-1, 0, 1)
P2_P1_OFFSETS: Tuple[int, ...] = (-3, -2, -1, 1, 2, 3)

SOURCE_WEIGHTS: Dict[str, float] = {
    "conll2003": 3.0,
    "fewnerd": 1.0,
    "wikineural": 0.85,
    "modern_tech": 3.5,
}

DOTTED_LOC_LIST: List[str] = ["U.S.", "U.S.A.", "U.K.", "D.C.", "L.A.", "N.Y."]
DOTTED_ORG_LIST: List[str] = ["U.N.", "E.U.", "J.P.", "I.B.M."]
AMP_ORG_LIST: List[str] = [
    "AT&T", "S&P", "H&M", "P&G", "B&B", "J&J", "M&S", "D&B", "L&G", "A&W", "E&Y",
]
AMP_STOP_LIST: List[str] = ["R&D", "P&L", "Q&A", "M&A", "B&W", "F&Q"]

DOTTED_LOC_SET: Set[str] = {s.upper() for s in DOTTED_LOC_LIST}
AMP_STOP_SET: Set[str] = {s.upper() for s in AMP_STOP_LIST}

ABBR_DOT_WORDS: List[str] = [
    "dr", "mr", "mrs", "ms", "prof", "sen", "rep", "gov", "pres",
    "gen", "col", "lt", "capt", "sgt", "rev",
    "st", "mt", "ft", "jr", "sr",
    "inc", "corp", "ltd", "co", "plc", "bros",
    "v", "vs",
]
ABBR_DOT_SET: Set[str] = set(ABBR_DOT_WORDS)
ABBR_DOT_TRAILING_ORG: Set[str] = {"inc", "corp", "ltd", "co", "plc", "bros"}
ABBR_DOT_ALLOW_EOS: Set[str] = ABBR_DOT_TRAILING_ORG | {"jr", "sr"}

CONN_DE_WORDS: Set[str] = {
    "de", "van", "von", "di", "la", "del", "al", "bin", "da", "dos", "du", "le",
    "der", "den", "el", "ibn", "las", "los", "des",
}

NON_ENT_SUFFIXES: List[str] = [
    "ings", "tion", "sion", "ment", "ness", "able", "ible", "ship", "hood",
    "ward", "wise", "ing", "ful", "less", "ous", "ive", "ize", "ise", "ers", "ed",
]
NON_ENT_SUFFIX_SET: Set[str] = set(NON_ENT_SUFFIXES)

REQUIRED_CONTEXT_TRIGGERS: List[str] = [
    "met", "said", "announced", "founded", "acquired", "visited", "flew",
    "pie", "juice", "ask", "march", "sat", "sun",
    "in", "at", "from", "to", "by", "with",
    "ceo", "president", "minister", "dr", "mr", "ms",
    "inc", "corp", "labs", "university", "bank", "city", "state", "county",
    "released", "launched", "prescribed", "using", "version", "pro", "max",
]

COMMON_ENGLISH_HOMOGRAPHS: Set[str] = {
    "apple", "orange", "target", "chase", "sprint", "shell", "coach", "gap",
    "square", "box", "mint", "sage", "nest", "ring", "tile", "spark", "slack",
    "zoom", "prime", "steam", "switch", "surface", "pixel", "echo", "kindle",
    "glass", "cloud", "core", "edge", "wave", "amazon", "turkey", "polish",
    "china", "jersey", "oracle", "stripe", "figma", "linear", "notion", "discord",
    "signal", "eclipse", "spring", "ruby", "swift", "rust", "pearl", "java",
    "unity", "unreal", "blender", "crown", "eagle", "hawk", "delta",
    "united", "national", "general", "capital", "summit", "atlas", "aurora",
    "cosmos", "horizon", "meridian", "phoenix", "apollo", "titan", "viper",
    "fox", "cat", "dog", "ram", "jaguar", "mustang", "falcon",
    "mercury", "saturn", "mars", "venus", "jupiter", "visa", "discover",
    "mastercard", "express", "ally", "sofi", "wise", "bolt", "lime", "bird",
    "rover", "voyager", "pathfinder", "explorer", "frontier", "pioneer",
    "liberty", "freedom", "patriot", "ranger", "blazer", "charger", "challenger",
    "civic", "accord", "focus", "fiesta", "fusion", "escape", "flex",
    "pilot", "ridgeline", "odyssey", "prelude", "legend", "insight", "element",
    "mark", "will", "may", "june", "april", "august", "bill", "bob", "jack",
    "rose", "grace", "hope", "faith", "joy", "robin", "chase", "hunter",
    "mason", "parker", "cooper", "baker", "miller", "cook", "smith", "taylor",
    "brown", "white", "black", "green", "gray", "grey", "young", "king",
    "queen", "prince", "lord", "grant", "reed", "ward", "bell", "wood",
    "hill", "west", "east", "north", "south", "long", "short", "reading",
    "bath", "deal", "nice", "orange", "mobile", "york", "march",
}

CURATED_PREP_IN: Set[str] = {"in", "inside", "within", "throughout"}
CURATED_PREP_AT: Set[str] = {"at", "on"}
CURATED_PREP_TO_FROM: Set[str] = {"to", "from", "into", "onto", "toward", "towards"}
CURATED_PREP_BY_WITH: Set[str] = {"by", "with", "near", "via", "against", "between", "among", "under", "over"}
CURATED_DET_INDEF: Set[str] = {"a", "an", "some", "another", "every", "each", "any"}
CURATED_POSS_DEM: Set[str] = {
    "my", "your", "his", "her", "their", "our", "its",
    "this", "that", "these", "those",
}
CURATED_VERB_LOC: Set[str] = {
    "visited", "visit", "visiting", "flew", "fly", "flying", "arrived", "arrive",
    "traveled", "travelled", "travel", "live", "lived", "living", "moved", "moving",
    "located", "headquartered", "born", "based", "flight", "trip", "border", "near",
    "outside", "across", "left", "reached", "returning", "returned",
}
CURATED_VERB_ORG: Set[str] = {
    "acquired", "acquire", "founded", "found", "joined", "join", "sued", "sue",
    "merged", "merge", "hired", "hire", "fired", "fire", "partnered", "invested",
    "subsidiary", "spokesman", "spokeswoman", "spokesperson", "headquarters",
    "employs", "employed", "announced", "announce", "reported", "filed",
}
CURATED_VERB_PER: Set[str] = {
    "met", "meet", "told", "tell", "asked", "ask", "warned", "thanked",
    "interviewed", "married", "arrested", "elected", "named", "quoted",
    "wrote", "died", "killed", "spoke", "speaks", "said", "says", "added",
}
CURATED_VERB_PROD: Set[str] = {
    "released", "release", "prescribed", "prescribe", "upgraded", "upgrade",
    "installed", "install", "using", "running", "download", "downloaded",
    "powered", "ships", "shipping", "version", "update", "updated", "patch",
    "firmware", "launched", "launch", "shipped",
}
CURATED_ANTI_COMMON: Set[str] = {
    "ate", "eat", "eating", "eaten", "drank", "drink", "drinking",
    "painted", "paint", "painting", "jumped", "jump", "jumping",
    "fence", "lunch", "dinner", "breakfast", "pie", "juice", "salad", "sauce",
    "cake", "bread", "soup", "coffee", "tea", "milk", "sugar", "fruit",
    "tree", "trees", "grass", "garden", "kitchen", "flower", "flowers",
    "wooden", "metal", "plastic", "ripe", "fresh", "sweet", "sour",
    "baked", "cooked", "slice", "slices", "bite", "taste", "shirt", "shoes",
    "weather", "window", "floor", "wall", "roof", "door", "chair", "desk",
    "walk", "walked", "walking", "went", "going", "reading", "read",
}

LOWERCASE_HOMOGRAPH_TRAPS: Tuple[str, ...] = (
    "will mark the apple in may.",
    "she went reading in the park.",
    "the brown fox jumped over the fence.",
    "she ate an apple for lunch.",
    "he painted the white fence.",
)

DEMONYM_LANGUAGE_WORDS: Set[str] = {
    "english", "french", "german", "russian", "chinese", "japanese", "spanish",
    "italian", "british", "american", "indian", "syrian", "samoan", "arabic",
    "latin", "greek", "dutch", "polish", "turkish", "korean", "portuguese",
    "swedish", "norwegian", "danish", "finnish", "irish", "scottish", "welsh",
    "canadian", "australian", "mexican", "brazilian", "argentine", "egyptian",
    "iranian", "iraqi", "israeli", "palestinian", "ukrainian", "czech",
    "hungarian", "romanian", "bulgarian", "serbian", "croatian", "bosnian",
    "albanian", "thai", "vietnamese", "indonesian", "filipino", "nigerian",
    "kenyan", "ethiopian", "moroccan", "algerian", "tunisian", "afghan",
    "pakistani", "bangladeshi", "sri", "cuban", "chilean", "peruvian",
    "colombian", "venezuelan", "belgian", "swiss", "austrian", "taiwanese",
    "cantonese", "mandarin", "hindi", "urdu", "persian", "hebrew", "swahili",
    "tamil", "bengali",
}

CURATED_STOP_STRICT: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "done", "each", "either", "else",
    "even", "every", "few", "for", "from", "get", "got", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
    "keep", "last", "less", "let", "like", "many", "me", "might", "mine",
    "more", "most", "much", "must", "my", "myself", "neither", "never", "next",
    "no", "none", "nor", "not", "nothing", "now", "of", "off", "often", "on",
    "once", "one", "only", "or", "other", "others", "our", "ours", "ourselves",
    "out", "over", "own", "per", "please", "put", "quite", "rather", "really",
    "same", "saw", "say", "says", "said", "see", "seem", "seems", "seen",
    "self", "several", "shall", "she", "should", "since", "so", "some",
    "someone", "something", "sometimes", "soon", "still", "such", "sure",
    "take", "taken", "than", "that", "their", "theirs", "them", "themselves",
    "then", "there", "therefore", "these", "they", "thing", "things", "think",
    "this", "those", "though", "through", "thus", "till", "to", "today",
    "together", "tomorrow", "too", "toward", "towards", "try", "under", "until",
    "up", "upon", "us", "use", "used", "using", "very", "via", "want", "was",
    "we", "well", "were", "what", "whatever", "when", "where", "whether",
    "which", "while", "who", "whom", "whose", "why", "will", "with", "within",
    "without", "would", "yes", "yesterday", "yet", "you", "your", "yours",
    "yourself",
    "about", "above", "across", "after", "again", "against", "all", "almost",
    "along", "already", "also", "although", "always", "among", "another",
    "any", "anybody", "anyone", "anything", "anyway", "anywhere", "around",
    "ask", "asked", "asking", "away", "back", "bad", "based", "because",
    "become", "becomes", "before", "began", "begin", "beginning", "begins",
    "behind", "below", "between", "beyond", "big", "both", "bring", "built",
    "call", "called", "calling", "came", "cannot", "case", "certain", "change",
    "changed", "check", "checked", "close", "closed", "come", "comes", "coming",
    "common", "complete", "completed", "consider", "continue", "continued",
    "course", "create", "created", "current", "currently", "data", "day",
    "days", "deal", "decided", "despite", "different", "direct", "directly",
    "doing", "double", "down", "during", "early", "easy", "end", "ended",
    "enough", "entire", "especially", "ever", "everyone", "everything",
    "exact", "exactly", "example", "except", "expected", "explain", "extra",
    "fact", "far", "fast", "feel", "felt", "file", "files", "final", "finally",
    "find", "finding", "fine", "finished", "five", "following", "follows",
    "found", "four", "free", "full", "further", "gave", "give", "given",
    "gives", "going", "good", "grab", "half", "hand", "happen", "happened",
    "hard", "hear", "heard", "help", "helped", "high", "higher", "hold",
    "home", "hope", "hour", "hours", "however", "huge", "hundred", "idea",
    "important", "include", "included", "includes", "including", "increase",
    "increased", "indeed", "inside", "instead", "issue", "issues", "item",
    "items", "job", "jobs", "kind", "knew", "know", "known", "knows", "large",
    "later", "lead", "least", "leave", "left", "level", "life", "likely",
    "line", "lines", "list", "little", "live", "lived", "living", "local",
    "long", "longer", "look", "looked", "looking", "looks", "lost", "lot",
    "lots", "low", "lower", "made", "main", "mainly", "make", "makes",
    "making", "man", "matter", "may", "mean", "means", "meant", "meet",
    "meeting", "member", "members", "men", "million", "mind", "minute",
    "minutes", "miss", "missed", "moment", "money", "month", "months",
    "morning", "move", "moved", "moving", "name", "named", "near", "nearly",
    "need", "needed", "needs", "night", "nine", "note", "notes", "notice",
    "number", "numbers", "okay", "old", "open", "opened", "order", "ordered",
    "outside", "page", "paid", "part", "parts", "passed", "past", "pay",
    "people", "percent", "perhaps", "period", "person", "plan", "planned",
    "plans", "play", "played", "players", "playing", "points", "possible",
    "present", "pretty", "price", "prices", "probably", "problem", "problems",
    "process", "program", "provide", "provided", "public", "pull", "question",
    "questions", "quick", "quickly", "rate", "rates", "read", "ready", "real",
    "reason", "recent", "recently", "record", "remember", "report", "reported",
    "reports", "request", "required", "result", "results", "return", "returned",
    "right", "rise", "room", "run", "running", "runs", "save", "second",
    "section", "security", "send", "sent", "service", "services", "set", "sets",
    "setting", "seven", "share", "shares", "short", "show", "showed", "showing",
    "shown", "shows", "side", "sign", "signs", "similar", "simple", "simply",
    "single", "site", "six", "size", "small", "smaller", "social", "source",
    "sources", "space", "speak", "special", "spend", "stage", "start",
    "started", "starts", "stay", "step", "steps", "stop", "stopped", "strong",
    "study", "stuff", "support", "system", "table", "tables", "talk", "talked",
    "talking", "team", "tell", "ten", "term", "terms", "test", "testing",
    "thank", "thanks", "third", "thought", "thousand", "three", "time", "told",
    "took", "top", "total", "track", "trade", "training", "tried", "true",
    "turn", "turned", "two", "type", "types", "understand", "unit", "units",
    "unless", "update", "updated", "upgraded", "users", "usually", "value",
    "values", "various", "version", "view", "visit", "wait", "waiting", "walk",
    "wanted", "wants", "warning", "warnings", "water", "week", "weeks", "went",
    "whole", "wide", "win", "women", "word", "words", "work", "worked",
    "working", "works", "wrong", "wrote", "year", "years", "young", "zero",
    "cat", "sat", "wet", "pet", "rat", "abc", "arriving", "subscribers", "cup",
    "pound", "tea", "code", "ratio", "pie", "dollars", "color", "markdown",
    "identifier", "chapter", "book", "invalid", "prefix", "domains", "myhost",
    "foo", "bar", "baz", "sun", "forward", "hey", "pts", "cal", "files",
    "ssns", "ssn", "ip", "ipv", "http", "https", "url", "uri", "html", "css",
    "json", "xml", "csv", "pdf", "png", "jpg", "svg", "gif", "zip", "tar",
    "utf", "ascii", "award", "awards", "film", "festival", "festivals",
    "sales", "dealers", "standings", "average", "figure", "destination", "ago",
    "wk", "yr", "lst", "curr", "summary", "overview", "alert", "error",
    "status", "subtotal", "discount", "balance", "payment", "invoice",
    "receipt", "account", "reference", "subject", "message", "reply", "sender",
    "recipient", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "january", "february", "april", "june", "july",
    "august", "september", "october", "november", "december", "jan", "feb",
    "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "quarter", "quarterly", "annual", "monthly", "fiscal", "backup", "staging",
    "credentials", "maintenance", "window", "budget", "spreadsheet", "variance",
    "finalizing", "retry", "attempts", "rotate", "researchers", "plaintiff",
    "defendant", "violated", "contact", "meanwhile", "furthermore", "moreover",
    "nonetheless", "nevertheless", "otherwise", "accordingly", "additionally",
    "consequently", "subsequently", "specifically", "importantly", "notably",
    "unfortunately", "fortunately", "clearly", "obviously", "essentially",
    "basically", "generally", "typically", "normally", "primarily", "largely",
    "mostly", "partly", "partially", "completely", "entirely", "totally",
    "absolutely", "definitely", "certainly", "possibly", "potentially",
    "allegedly", "reportedly", "supposedly", "apparently", "evidently",
    "initially", "originally", "previously", "formerly", "recently", "lately",
    "presently", "immediately", "suddenly", "quickly", "slowly", "carefully",
    "quietly", "strongly", "heavily", "lightly", "widely", "broadly", "closely",
    "deeply", "highly", "greatly", "sharply", "slightly", "briefly", "roughly",
    "approximately", "barely", "hardly", "merely", "solely", "purely",
    "frankly", "honestly", "luckily", "sadly", "overall", "besides", "anyhow",
    "elsewhere", "thereafter", "thereby", "wherein", "whereby", "hereby",
    "herein", "hereto", "hitherto", "reb", "ast", "avg", "era", "rbi", "pct",
    "gdp", "cpi", "ipo", "etf", "apy", "roi", "eps", "ebitda", "faq", "tbd",
    "tba", "vol", "qty", "amt", "ref", "ext", "dept", "tel", "fax", "attn",
    "memo",
}

PROTECTED_STOP_STRICT: Set[str] = {
    "abc", "ip", "ipv", "cat", "sat", "wet", "pet", "rat", "color", "code",
    "room", "pay", "ssn", "ssns", "cal", "pts", "http", "https", "url", "uri",
    "html", "css", "json", "xml", "csv", "pdf", "png", "jpg", "svg", "gif",
    "zip", "tar", "utf", "ascii", "foo", "bar", "baz", "myhost",
}

CURATED_TITLE_ROLE: Set[str] = {
    "dr", "mr", "mrs", "ms", "prof", "professor", "ceo", "cto", "cfo", "coo",
    "cio", "cmo", "president", "minister", "senator", "governor", "mayor",
    "judge", "justice", "king", "queen", "prince", "princess", "pope", "sir",
    "lord", "lady", "general", "admiral", "captain", "colonel", "major",
    "lieutenant", "sergeant", "chairman", "chairwoman", "director", "chief",
    "coach", "manager", "ambassador", "chancellor", "premier", "speaker",
    "secretary", "attorney", "rep", "sen", "gov", "pres", "rev", "father",
    "bishop", "cardinal", "rabbi", "imam", "capt", "col", "gen", "lt", "sgt",
    "duke", "earl", "baron", "count", "emperor", "empress", "tsar", "sultan",
    "sheikh", "commander", "marshal", "brigadier", "officer", "detective",
    "inspector", "commissioner", "superintendent", "sheriff", "dean", "provost",
    "rector", "founder", "cofounder", "executive", "editor", "correspondent",
    "analyst", "spokesman", "spokeswoman", "spokesperson",
}

CURATED_ORG_HEAD: Set[str] = {
    "inc", "corp", "corporation", "llc", "ltd", "limited", "plc", "gmbh", "ag",
    "co", "company", "labs", "lab", "laboratory", "laboratories", "bank",
    "group", "holdings", "partners", "partnership", "ventures", "capital",
    "technologies", "technology", "systems", "solutions", "university",
    "college", "institute", "academy", "school", "foundation", "association",
    "federation", "council", "commission", "committee", "board", "agency",
    "department", "ministry", "administration", "bureau", "office", "court",
    "hospital", "clinic", "airlines", "airways", "aviation", "motors",
    "pharma", "pharmaceuticals", "studios", "studio", "media", "press",
    "times", "post", "journal", "herald", "gazette", "tribune", "news",
    "party", "union", "league", "club", "fc", "band", "orchestra", "army",
    "navy", "police", "force", "church", "cathedral", "mosque", "temple",
    "society", "organization", "organisation", "trust", "fund", "exchange",
    "network", "networks", "broadcasting", "communications", "telecom",
    "electric", "energy", "power", "petroleum", "mining", "steel", "rail",
    "railway", "railways", "shipping", "insurance", "financial", "securities",
    "investments", "advisors", "associates", "consulting", "industries",
    "enterprises", "international", "global", "biosciences", "semiconductor",
    "semiconductors", "robotics", "software", "analytics", "cloud", "ai",
    "research", "museum", "library", "symphony", "opera", "theater", "theatre",
    "cinema", "records", "publishing", "magazines", "weekly", "daily",
    "observer", "chronicle", "telegraph", "guardian", "independent", "review",
    "digest", "magazine", "channel", "television", "radio", "brigade",
    "battalion", "regiment", "division", "corps", "fleet", "parliament",
    "senate", "congress", "assembly", "legislature", "cabinet", "embassy",
    "consulate", "tribunal", "authorities", "authority", "coalition", "alliance",
    "movement", "front", "campaign", "guild", "syndicate", "coop",
    "cooperative", "charity", "center", "centre", "polytechnic", "seminary",
    "conservatory", "teams", "observatory", "bundestag",
}

CURATED_LOC_HEAD: Set[str] = {
    "city", "county", "state", "province", "region", "district", "island",
    "islands", "river", "lake", "mountain", "mountains", "mount", "mt",
    "valley", "bay", "beach", "harbor", "harbour", "port", "airport",
    "station", "street", "avenue", "boulevard", "road", "square", "park",
    "bridge", "tower", "san", "los", "las", "santa", "saint", "st", "fort",
    "cape", "gulf", "sea", "ocean", "peninsula", "desert", "forest", "hills",
    "heights", "springs", "falls", "republic", "kingdom", "emirates", "strait",
    "straits", "canal", "channel", "coast", "basin", "plateau", "plains",
    "plain", "ridge", "peak", "peaks", "pass", "gorge", "canyon", "glacier",
    "fjord", "lagoon", "reef", "atoll", "archipelago", "delta", "estuary",
    "town", "township", "village", "borough", "parish", "prefecture",
    "canton", "oblast", "territory", "territories", "commonwealth", "zone",
    "border", "corridor", "plaza", "drive", "lane", "court", "place",
    "highway", "freeway", "expressway", "turnpike", "trail", "way",
    "interstate", "route", "hwy", "rte", "gardens", "woods", "grove", "meadow",
    "meadows", "acres", "point", "head", "sound", "inlet", "cove", "marsh",
    "swamp", "pond", "reservoir", "dam", "volcano", "range", "ranges", "alps",
    "andes", "rockies", "north", "south", "east", "west",
}

CURATED_PROD_HEAD: Set[str] = {
    "pro", "max", "ultra", "mini", "plus", "air", "fold", "flip", "lite",
    "studio", "cloud", "os", "db", "js", "sdk", "api", "cli", "ui", "ai",
    "gpt", "xl", "se", "edition", "series", "model", "engine", "browser",
    "framework", "database", "phone", "watch", "tablet", "laptop", "chip",
    "processor", "car", "sedan", "suv", "truck", "fighter", "missile",
    "rocket", "tank", "ship", "cruiser", "destroyer", "rifle", "pistol",
    "drug", "vaccine", "server", "router", "switch", "console", "camera",
    "lens", "drone", "satellite", "helicopter", "bomber", "submarine",
    "frigate", "carrier", "aircraft", "jet", "plane", "airliner", "coupe",
    "hatchback", "roadster", "minivan", "pickup", "scooter", "motorcycle",
    "bike", "bus", "train", "locomotive", "ferry", "yacht", "boat", "vessel",
    "module", "plugin", "toolkit", "compiler", "runtime", "kernel", "platform",
    "suite", "workspace", "notebook", "desktop", "workstation", "monitor",
    "display", "keyboard", "mouse", "headset", "earbuds", "speaker", "sensor",
    "modem", "gpu", "cpu", "tpu", "npu", "soc", "app", "wallet", "card",
    "coin", "token", "pill", "capsule", "serum", "cream",
}

CURATED_PROD_CORE: Set[str] = {
    "iphone", "ipad", "ipod", "imac", "macbook", "airpods", "homepod", "ios",
    "ipados", "macos", "watchos", "tvos", "visionos", "pixel", "chromebook",
    "android", "windows", "xbox", "surface", "linux", "ubuntu", "debian",
    "fedora", "centos", "alpine", "pytorch", "tensorflow", "jax", "keras",
    "kubernetes", "docker", "podman", "terraform", "ansible", "jenkins",
    "postgresql", "postgres", "mysql", "mariadb", "sqlite", "mongodb", "redis",
    "cassandra", "elasticsearch", "kafka", "rabbitmq", "graphql", "fastapi",
    "django", "flask", "nextjs", "nuxt", "svelte", "react", "angular", "vue",
    "typescript", "javascript", "python", "rust", "golang", "kotlin", "swift",
    "chatgpt", "claude", "gemini", "llama", "mistral", "copilot", "midjourney",
    "cursor", "windsurf", "notion", "linear", "airtable", "snowflake",
    "bigquery", "redshift", "clickhouse", "supabase", "vercel", "netlify",
    "cloudflare", "heroku", "dynamodb", "sagemaker", "bedrock", "openai",
    "photoshop", "illustrator", "lightroom", "premiere", "blender", "autocad",
    "excel", "powerpoint", "outlook", "onenote", "teams", "zoom", "discord",
    "telegram", "whatsapp", "signal", "spotify", "netflix", "kindle", "alexa",
    "siri", "cortana", "playstation", "nintendo", "gameboy", "steam",
    "metformin", "ibuprofen", "aspirin", "tylenol", "advil", "ozempic",
    "wegovy", "lipitor", "prozac", "zoloft", "adderall", "ritalin", "insulin",
    "penicillin", "amoxicillin", "lisinopril", "atorvastatin", "omeprazole",
    "paracetamol", "acetaminophen", "morphine", "fentanyl", "ketamine",
    "moderna", "pfizer", "corolla", "camry", "civic", "accord", "mustang",
    "wrangler", "silverado", "cybertruck", "porsche", "ferrari", "lamborghini",
    "bugatti", "maserati", "bentley", "mclaren", "ducati", "harley", "vespa",
    "concorde", "dreamliner", "blackhawk", "apache", "patriot", "tomahawk",
    "javelin", "himars", "abrams", "leopard", "challenger", "spitfire",
    "sherman", "kalashnikov", "glock", "beretta", "browning", "colt",
    "remington", "winchester", "pepsi", "sprite", "fanta", "gatorade",
    "nutella", "oreo", "doritos", "cheetos", "pringles", "heinz", "starlink",
    "falcon", "starship", "dragon", "voyager", "hubble", "webb", "apollo",
    "artemis", "orion", "curiosity", "perseverance", "ingenuity",
}

CURATED_AMB_PER_LOC: Set[str] = {
    "washington", "jordan", "paris", "austin", "madison", "lincoln", "jackson",
    "jefferson", "franklin", "hamilton", "cleveland", "kennedy", "clinton",
    "monroe", "harrison", "taylor", "tyler", "pierce", "buchanan", "grant",
    "hayes", "garfield", "arthur", "mckinley", "wilson", "harding", "coolidge",
    "hoover", "truman", "carter", "reagan", "bush", "dallas", "houston",
    "denver", "orlando", "tampa", "fremont", "charlotte", "savannah", "sydney",
    "victoria", "alexandria", "georgia", "virginia", "carolina", "dakota",
    "florida", "nevada", "montana", "wyoming", "york", "london", "berlin",
    "milan", "florence", "venice", "roman", "santiago", "francisco", "diego",
    "jose", "antonio", "pedro", "paulo", "lorenzo", "martin", "douglas",
    "lawrence", "bradley", "marshall", "wayne", "logan", "hunter", "parker",
    "mason", "cooper", "harper", "blake", "fulton", "burlington", "cambridge",
    "oxford", "chelsea", "brooklyn", "queens", "bronx", "harlem", "hollywood",
    "malibu", "laguna", "aspen",
}

CURATED_AMB_ORG_PROD: Set[str] = {
    "apple", "google", "amazon", "microsoft", "tesla", "oracle", "sony",
    "nintendo", "honda", "toyota", "boeing", "airbus", "nvidia", "intel",
    "samsung", "figma", "slack", "stripe", "docker", "github", "gitlab",
    "atlassian", "adobe", "salesforce", "datadog", "cloudflare", "cisco",
    "vmware", "dell", "lenovo", "asus", "acer", "hp", "lg", "panasonic",
    "toshiba", "canon", "nikon", "philips", "bosch", "nokia", "qualcomm",
    "broadcom", "amd", "arm", "tsmc", "spotify", "uber", "lyft", "airbnb",
    "shopify", "ebay", "paypal", "coinbase", "meta", "facebook", "instagram",
    "twitter", "tiktok", "reddit", "linkedin", "youtube", "dropbox", "notion",
    "snowflake", "databricks", "mongodb", "redis", "supabase", "vercel",
    "sentry", "ford", "chevrolet", "bmw", "mercedes", "volvo", "volkswagen",
    "audi", "subaru", "mazda", "nissan", "hyundai", "kia", "starbucks",
    "nike", "adidas", "disney", "netflix",
}

CURATED_AMB_PER_ORG: Set[str] = {
    "ford", "morgan", "sachs", "goldman", "bloomberg", "reuters", "hilton",
    "disney", "trump", "clinton", "ferrari", "porsche", "siemens", "barclays",
    "merrill", "lynch", "lehman", "stanley", "chase", "wells", "fargo",
    "schwab", "blackrock", "fidelity", "vanguard", "pfizer", "merck", "bayer",
    "roche", "novartis", "sanofi", "hughes", "bell", "edison", "carnegie",
    "mellon", "stanford", "harvard", "yale", "princeton", "cornell", "duke",
    "walmart", "forbes", "deloitte", "mckinsey", "bain", "kpmg", "miller",
    "anderson", "walker", "wright", "roberts", "thompson", "harris", "clark",
    "lewis", "robinson", "adams", "nelson", "campbell", "mitchell", "phillips",
    "evans", "turner", "collins", "stewart", "morris", "rogers", "cook",
    "murphy", "bailey", "rivera", "richardson", "howard", "peterson", "ramirez",
    "watson", "brooks", "kelly", "sanders", "bennett", "barnes", "henderson",
    "schmidt", "muller", "schneider", "fischer", "weber", "meyer", "wagner",
    "becker", "schulz", "hoffmann", "koch", "richter", "klein", "schroder",
}

CURATED_AMB_MODIFIER: Set[str] = {
    "united", "national", "federal", "general", "royal", "first", "central",
    "international", "european", "asian", "african", "global", "northern",
    "southern", "eastern", "western", "new", "grand", "great", "world",
    "state", "public", "people", "republic", "democratic", "christian",
    "social", "liberal", "labour", "conservative", "progressive", "communist",
    "socialist", "radical", "independent", "green", "popular", "civic",
    "municipal", "regional", "provincial", "metropolitan", "urban", "rural",
    "coastal", "alpine", "arctic", "atlantic", "pacific", "mediterranean",
    "caribbean", "baltic", "nordic", "latin", "hispanic", "slavic", "arab",
    "middle", "upper", "lower", "inner", "outer", "greater", "lesser", "old",
    "ancient", "modern", "classic", "standard", "prime", "supreme", "superior",
    "imperial", "sovereign", "crown", "free", "open", "common", "mutual",
    "cooperative", "union", "allied", "associated", "consolidated",
    "integrated", "advanced", "applied", "strategic", "dynamic", "digital",
    "virtual", "cyber", "smart", "blue", "red", "white", "black", "gold",
    "golden", "silver", "iron", "steel", "catholic", "orthodox", "protestant",
    "lutheran", "methodist", "baptist", "presbyterian", "anglican", "islamic",
    "muslim", "jewish", "hebrew", "buddhist", "hindu", "sikh",
}

CURATED_MODERN_BIGRAMS: List[Tuple[str, str, int, int]] = [
    ("macbook", "pro", 5, 25), ("macbook", "air", 5, 25),
    ("apple", "watch", 5, 20), ("apple", "tv", 5, 18), ("apple", "music", 5, 18),
    ("visual", "studio", 5, 22), ("google", "cloud", 5, 22),
    ("google", "maps", 5, 20), ("google", "chrome", 5, 20), ("google", "pixel", 5, 20),
    ("microsoft", "teams", 5, 18), ("microsoft", "office", 5, 18), ("microsoft", "azure", 5, 18),
    ("goldman", "sachs", 3, 30), ("morgan", "stanley", 3, 30),
    ("apple", "inc", 3, 30), ("microsoft", "corp", 3, 25),
    ("superior", "court", 3, 25), ("supreme", "court", 3, 30),
    ("new", "york", 4, 80), ("york", "times", 3, 40), ("york", "city", 4, 45),
    ("united", "states", 4, 120), ("united", "kingdom", 4, 60),
    ("united", "nations", 3, 80), ("united", "airlines", 3, 30),
    ("european", "union", 3, 70), ("wall", "street", 4, 40), ("street", "journal", 3, 35),
    ("white", "house", 3, 60), ("san", "francisco", 4, 60), ("los", "angeles", 4, 60),
    ("las", "vegas", 4, 40), ("san", "diego", 4, 40), ("hong", "kong", 4, 60),
    ("saudi", "arabia", 4, 45), ("south", "korea", 4, 50), ("north", "korea", 4, 50),
    ("south", "africa", 4, 50), ("new", "zealand", 4, 45), ("sri", "lanka", 4, 40),
    ("prime", "minister", 1, 60), ("good", "morning", 1, 30),
    ("high", "school", 1, 30), ("social", "media", 1, 25), ("human", "rights", 1, 30),
    ("chief", "executive", 1, 40), ("executive", "officer", 1, 40),
    ("central", "bank", 3, 25), ("world", "bank", 3, 40), ("federal", "reserve", 3, 35),
    ("rolls", "royce", 5, 22), ("hewlett", "packard", 3, 22), ("coca", "cola", 5, 25),
    ("tim", "cook", 2, 25), ("satya", "nadella", 2, 25), ("bill", "gates", 2, 25),
    ("steve", "jobs", 2, 25), ("elon", "musk", 2, 25), ("john", "doe", 2, 20),
    ("apple", "ceo", 6, 30), ("microsoft", "ceo", 6, 30), ("google", "ceo", 6, 25),
    ("ceo", "tim", 6, 25), ("ceo", "satya", 6, 25), ("judge", "sarah", 6, 20),
    ("president", "trump", 6, 25), ("president", "biden", 6, 25), ("president", "obama", 6, 25),
]

_DOTTED_ALL_LIST = sorted(DOTTED_LOC_LIST + DOTTED_ORG_LIST, key=len, reverse=True)
_DOTTED_ALL_RE = "|".join(re.escape(x) for x in _DOTTED_ALL_LIST)
_AMP_ALL_LIST = sorted(AMP_STOP_LIST + AMP_ORG_LIST, key=len, reverse=True)
_AMP_ALL_RE = "|".join(re.escape(x) for x in _AMP_ALL_LIST)

_TOKEN_MASTER_RE = re.compile(
    r"(?P<dotted>(?<![A-Za-z])(?i:" + _DOTTED_ALL_RE + r")(?![A-Za-z]))"
    r"|(?P<amp_acro>(?<![A-Za-z])(?i:" + _AMP_ALL_RE + r")(?![A-Za-z]))"
    r"|(?P<initial>(?<![A-Za-z])[A-Z]\.(?![A-Za-z]))"
    r"|(?P<lc_camel>(?<![A-Za-z])[a-z]{1,3}[A-Z][A-Za-z]*(?![A-Za-z]))"
    r"|(?P<alnum_cand>\b(?=[A-Za-z0-9]{3,}\b)[A-Z]{1,6}\d+[A-Za-z0-9]*\b|(?<![A-Za-z])[A-Z](?=-\d))"
    r"|(?P<num>\b\d+(?:,\d{3})*(?:\.\d+)?[A-Za-z]{0,3}\b|(?<![A-Za-z])[A-Z]\d(?![A-Za-z0-9]))"
    r"|(?P<word>[A-Za-z]+)"
    r"|(?P<poss>['’]s\b|['’](?=\s|$|[,.;:!?)\]]))"
    r"|(?P<comma>,)"
    r"|(?P<amp>&)"
    r"|(?P<hyphen>[-–—])"
    r"|(?P<sep>[/|+=\\])"
    r"|(?P<parens>[\(\)\[\]\"“”])"
    r"|(?P<eos>[.!?:;]+)"
)

_VOWELS = frozenset("aeiouy")


def is_ascii_alpha(s: str) -> bool:
    return bool(s) and s.isascii() and s.isalpha()


@dataclass
class Token:
    start: int
    end: int
    text: str
    folded: str
    lower: str
    kind: str
    is_bos: bool
    w_id: int = CTX_OTHER_ID
    gz: int = 0
    lcp: int = 0
    sh: int = 0
    af: int = 0
    mf_id: int = 0
    fine_af: int = 0
    regime: int = 0
    is_cand: bool = False


def segment_text_raw(text: str) -> List[Token]:
    folded_text = fold_latin_keep_case(text)
    tokens: List[Token] = []
    at_bos = True
    for m in _TOKEN_MASTER_RE.finditer(folded_text):
        kind = m.lastgroup
        s, e = m.start(), m.end()
        if kind == "dotted":
            fw = folded_text[s:e]
            up = fw.upper()
            letters = up.replace(".", "").lower()
            if up in DOTTED_LOC_SET:
                tokens.append(Token(s, e, text[s:e], fw, letters, "dotted_loc", at_bos, w_id=W_DOTTED_LOC, is_cand=True))
            else:
                tokens.append(Token(s, e, text[s:e], fw, letters, "dotted_org", at_bos, w_id=W_DOTTED_ORG, is_cand=True))
            at_bos = False
        elif kind == "amp_acro":
            fw = folded_text[s:e]
            up = fw.upper()
            if up in AMP_STOP_SET:
                tokens.append(Token(s, e, text[s:e], fw, up.lower(), "amp_stop", at_bos, w_id=W_AMP_STOP, is_cand=False))
            else:
                tokens.append(Token(s, e, text[s:e], fw, up.lower(), "amp_org", at_bos, w_id=W_AMP_ORG, is_cand=True))
            at_bos = False
        elif kind == "initial":
            fw = folded_text[s:e]
            tokens.append(Token(s, e, text[s:e], fw, fw[0].lower(), "initial", at_bos, w_id=W_INITIAL, is_cand=True))
            at_bos = False
        elif kind == "lc_camel":
            fw = folded_text[s:e]
            tokens.append(Token(s, e, text[s:e], fw, fw.lower(), "lc_camel", at_bos, w_id=W_LC_CAMEL_PROD, is_cand=True))
            at_bos = False
        elif kind == "alnum_cand":
            fw = folded_text[s:e]
            tokens.append(Token(s, e, text[s:e], fw, fw.lower(), "alnum_cand", at_bos, w_id=W_ALNUM_CAND, is_cand=True))
            at_bos = False
        elif kind == "num":
            fw = folded_text[s:e]
            tokens.append(Token(s, e, text[s:e], fw, fw.lower(), "num", at_bos, w_id=W_NUM, is_cand=False))
            at_bos = False
        elif kind == "word":
            fw = folded_text[s:e]
            lw = fw.lower()
            if len(fw) >= 2 and fw[0].isupper() and is_ascii_alpha(lw):
                tokens.append(Token(s, e, text[s:e], fw, lw, "cap", at_bos, is_cand=True))
            else:
                if lw == "of":
                    wid = CTX_CONN_OF_ID
                elif lw == "and":
                    wid = CTX_CONN_AND_ID
                elif lw == "the":
                    wid = CTX_CONN_THE_ID
                elif lw == "for":
                    wid = CTX_CONN_FOR_ID
                elif lw in CONN_DE_WORDS:
                    wid = CTX_CONN_DE_ID
                else:
                    wid = CTX_OTHER_ID
                tokens.append(Token(s, e, text[s:e], fw, lw, "ctx", at_bos, w_id=wid, is_cand=False))
            at_bos = False
        elif kind == "poss":
            if tokens and tokens[-1].end == s:
                tokens.append(Token(s, e, text[s:e], folded_text[s:e], "'s", "poss", False, w_id=CTX_POSS_ID))
        elif kind == "comma":
            tokens.append(Token(s, e, text[s:e], ",", ",", "comma", False, w_id=CTX_COMMA_ID))
        elif kind == "amp":
            tokens.append(Token(s, e, text[s:e], "&", "&", "amp", False, w_id=CTX_AMP_ID))
        elif kind == "hyphen":
            tokens.append(Token(s, e, text[s:e], "-", "-", "hyphen", False, w_id=CTX_HYPHEN_ID))
        elif kind == "sep":
            tokens.append(Token(s, e, text[s:e], folded_text[s:e], folded_text[s:e], "sep", False, w_id=CTX_OTHER_ID))
        elif kind == "parens":
            tokens.append(Token(s, e, text[s:e], folded_text[s:e], folded_text[s:e], "parens", False, w_id=CTX_PARENS_QUOTE_ID))
        elif kind == "eos":
            tok_txt = folded_text[s:e]
            if tok_txt == "." and tokens and tokens[-1].end == s and tokens[-1].lower in ABBR_DOT_SET:
                has_more = bool(folded_text[e:].strip())
                if has_more or tokens[-1].lower in ABBR_DOT_ALLOW_EOS:
                    tokens.append(Token(s, e, text[s:e], ".", ".", "abbr_dot", False, w_id=W_ABBR_DOT))
                    at_bos = False
                    continue
            tokens.append(Token(s, e, text[s:e], tok_txt, ".", "bos", False, w_id=W_BOS))
            at_bos = True
    return tokens


def _compute_shape(folded_word: str, is_bos: bool) -> int:
    if len(folded_word) >= 2 and folded_word.isupper():
        return 2
    for i in range(1, len(folded_word)):
        if folded_word[i - 1].islower() and folded_word[i].isupper():
            return 3
    return 0 if is_bos else 1


def _match_coarse_affix(lower_word: str, affix_rules: Mapping[str, Any]) -> int:
    n = len(lower_word)
    if n <= 3:
        return int(affix_rules["short_cluster"])
    non_ent_set: Set[str] = affix_rules["_non_ent_set"]
    for k in (4, 3, 2):
        if n > k and lower_word[-k:] in non_ent_set:
            return int(affix_rules["non_ent_cluster"])
    suf_map: Dict[str, int] = affix_rules["_suf_map"]
    for k in (5, 4, 3, 2):
        if n > k:
            cid = suf_map.get(lower_word[-k:])
            if cid is not None:
                return cid
    pre_map: Dict[str, int] = affix_rules["_pre_map"]
    for k in (5, 4, 3, 2):
        if n > k:
            cid = pre_map.get(lower_word[:k])
            if cid is not None:
                return cid
    return int(affix_rules["default_cluster"])


def _match_fine_affix(lower_word: str, fine_rules: Mapping[str, Any]) -> int:
    if not any(ch in _VOWELS for ch in lower_word):
        return FINE_AF_VOWELLESS
    n = len(lower_word)
    if n <= 3:
        return FINE_AF_SHORT
    non_ent_set: Set[str] = fine_rules["_non_ent_set"]
    for k in (4, 3, 2):
        if n > k and lower_word[-k:] in non_ent_set:
            return FINE_AF_NON_ENT
    suf_map: Dict[str, int] = fine_rules["_suf_map"]
    for k in (5, 4, 3, 2):
        if n > k:
            cid = suf_map.get(lower_word[-k:])
            if cid is not None:
                return cid
    pre_map: Dict[str, int] = fine_rules["_pre_map"]
    for k in (5, 4, 3, 2):
        if n > k:
            cid = pre_map.get(lower_word[:k])
            if cid is not None:
                return cid
    return FINE_AF_DEFAULT


def _prepare_affix_rules(raw: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(raw)
    out["_non_ent_set"] = set(raw["non_ent_suffixes"])
    out["_suf_map"] = {s: int(c) for s, c in raw["suffixes"]}
    out["_pre_map"] = {p: int(c) for p, c in raw["prefixes"]}
    return out


def _deterministic_kmeans(X: np.ndarray, k: int, n_iter: int = 40, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    k_eff = min(k, max(1, n))
    centers = np.empty((k_eff, X.shape[1]), dtype=np.float64)
    centers[0] = X[int(rng.integers(0, n))]
    dist_sq = np.sum((X - centers[0]) ** 2, axis=1)
    for c in range(1, k_eff):
        total = float(dist_sq.sum())
        if total <= 1e-12:
            centers[c] = X[c % n]
        else:
            centers[c] = X[int(rng.choice(n, p=dist_sq / total))]
        dist_sq = np.minimum(dist_sq, np.sum((X - centers[c]) ** 2, axis=1))
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(n_iter):
        d2 = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d2, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k_eff):
            m = labels == c
            if np.any(m):
                centers[c] = X[m].mean(axis=0)
    return labels


def build_coarse_and_fine_affix_rules(npz_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    z = np.load(npz_path, allow_pickle=False)
    kinds = z["kinds"]
    affixes = z["affixes"]
    lengths = z["lengths"]
    counts = z["counts"].astype(np.float64)
    emb_mean = z["emb_mean"].astype(np.float64)
    prob_mean = z["prob_mean"].astype(np.float64)
    n_prob_dims = prob_mean.shape[1]

    p_bg = np.average(prob_mean, axis=0, weights=np.maximum(counts, 1.0))
    p_bg = np.clip(p_bg, 1e-4, 1.0)
    p_sum = np.clip(prob_mean.sum(axis=1), 0.0, 1.0)
    p_bg_o = max(float(np.average(1.0 - p_sum, weights=np.maximum(counts, 1.0))), 1e-4)
    p_c = np.clip(prob_mean, 1e-5, 1.0)
    p_o = np.clip(1.0 - p_sum, 1e-5, 1.0)
    kl = np.sum(p_c * np.log(p_c / p_bg[None, :]), axis=1) + p_o * np.log(p_o / p_bg_o)
    scores = kl * np.log1p(counts)

    suf_cands: List[Tuple[float, int, str]] = []
    pre_cands: List[Tuple[float, int, str]] = []
    for i in range(len(affixes)):
        aff = fold_latin_alpha(str(affixes[i]))
        ln = int(lengths[i])
        if ln < 2 or ln > 5 or not is_ascii_alpha(aff):
            continue
        if str(kinds[i]) == "suffix":
            if aff in NON_ENT_SUFFIX_SET:
                continue
            suf_cands.append((float(scores[i]), i, aff))
        else:
            pre_cands.append((float(scores[i]), i, aff))
    suf_cands.sort(key=lambda x: (-x[0], x[2]))
    pre_cands.sort(key=lambda x: (-x[0], x[2]))

    csuf, cpre = suf_cands[:150], pre_cands[:45]
    cidx = np.array([x[1] for x in csuf] + [x[1] for x in cpre], dtype=np.int32)
    Ec = emb_mean[cidx]
    Ec = Ec - Ec.mean(axis=0, keepdims=True)
    uc, sc, _ = np.linalg.svd(Ec, full_matrices=False)
    e_svd = uc[:, :16] * sc[:16][None, :]
    e_svd = e_svd / np.maximum(np.linalg.norm(e_svd, axis=1, keepdims=True), 1e-8)
    coarse_feat = np.concatenate([e_svd, 3.0 * prob_mean[cidx]], axis=1)
    clabels = _deterministic_kmeans(coarse_feat, k=13, n_iter=50, seed=42) + 2

    csuf_list = [[aff, int(clabels[j])] for j, (_, _, aff) in enumerate(csuf)]
    cpre_list = [[aff, int(clabels[len(csuf) + j])] for j, (_, _, aff) in enumerate(cpre)]
    csuf_list.sort(key=lambda x: (-len(x[0]), x[0]))
    cpre_list.sort(key=lambda x: (-len(x[0]), x[0]))
    coarse_raw: Dict[str, Any] = {
        "short_len_max": 3,
        "short_cluster": 15,
        "non_ent_cluster": 1,
        "default_cluster": 0,
        "non_ent_suffixes": sorted(NON_ENT_SUFFIXES, key=lambda s: (-len(s), s)),
        "suffixes": csuf_list,
        "prefixes": cpre_list,
    }

    fsuf, fpre = suf_cands[:240], pre_cands[:80]
    fidx = np.array([x[1] for x in fsuf] + [x[1] for x in fpre], dtype=np.int32)
    Ef = emb_mean[fidx]
    Ef = Ef / np.maximum(np.linalg.norm(Ef, axis=1, keepdims=True), 1e-8)
    Pf = prob_mean[fidx]
    fine_feat = np.concatenate([Ef * 0.45, Pf * 2.5], axis=1)
    flabels = _deterministic_kmeans(fine_feat, k=FINE_AF_NUM_CLUSTERS, n_iter=50, seed=1337) + FINE_AF_CLUSTER_OFFSET

    fsuf_list = [[aff, int(flabels[j])] for j, (_, _, aff) in enumerate(fsuf)]
    fpre_list = [[aff, int(flabels[len(fsuf) + j])] for j, (_, _, aff) in enumerate(fpre)]
    fsuf_list.sort(key=lambda x: (-len(x[0]), x[0]))
    fpre_list.sort(key=lambda x: (-len(x[0]), x[0]))
    fine_raw: Dict[str, Any] = {
        "num_clusters": MORPH_NUM_FINE_AF,
        "non_cap_id": MORPH_NON_CAP_ID,
        "default_cluster": FINE_AF_DEFAULT,
        "non_ent_cluster": FINE_AF_NON_ENT,
        "vowelless_cluster": FINE_AF_VOWELLESS,
        "short_cluster": FINE_AF_SHORT,
        "short_len_max": 3,
        "prob_dims": int(n_prob_dims),
        "non_ent_suffixes": sorted(NON_ENT_SUFFIXES, key=lambda s: (-len(s), s)),
        "suffixes": fsuf_list,
        "prefixes": fpre_list,
    }
    return coarse_raw, fine_raw


def encode_tokens(
    tokens: List[Token],
    unigram_xf: Optional[XorBloomierFilter],
    coarse_affix: Mapping[str, Any],
    fine_affix: Mapping[str, Any],
    ctx_word_to_id: Mapping[str, int],
    *,
    zero_xor: bool = False,
) -> None:
    T = len(tokens)
    for tok in tokens:
        if tok.kind == "cap":
            sh = _compute_shape(tok.folded, tok.is_bos)
            af = _match_coarse_affix(tok.lower, coarse_affix)
            if (
                zero_xor
                or unigram_xf is None
                or len(tok.lower) > MAX_XOR_WORD_LEN
                or not is_ascii_alpha(tok.lower)
            ):
                gz, lcp = 0, 0
            else:
                gz, lcp = unigram_xf.query_with_purity(tok.lower)
            tok.gz = gz
            tok.lcp = lcp
            tok.sh = sh
            tok.af = af
            tok.w_id = ((gz * CAP_NUM_SH) + sh) * CAP_NUM_AF + af
            tok.fine_af = _match_fine_affix(tok.lower, fine_affix)
        elif tok.kind == "ctx":
            if tok.w_id == CTX_OTHER_ID:
                mapped = ctx_word_to_id.get(tok.lower)
                if mapped is not None:
                    tok.w_id = mapped
                    tok.mf_id = MORPH_NON_CAP_ID
                elif len(tok.lower) >= 2 and is_ascii_alpha(tok.lower) and tok.folded.islower():
                    af = _match_coarse_affix(tok.lower, coarse_affix)
                    if zero_xor or unigram_xf is None or len(tok.lower) > MAX_XOR_WORD_LEN:
                        gz, lcp = 0, 0
                    else:
                        gz, lcp = unigram_xf.query_with_purity(tok.lower)
                    tok.kind = "lc_cand"
                    tok.is_cand = True
                    tok.gz = gz
                    tok.lcp = lcp
                    tok.af = af
                    tok.w_id = LC_CAND_OFFSET + ((gz * LC_CAND_NUM_LCP) + lcp) * CAP_NUM_AF + af
                    tok.fine_af = _match_fine_affix(tok.lower, fine_affix)
                else:
                    tok.mf_id = MORPH_NON_CAP_ID
            else:
                tok.mf_id = MORPH_NON_CAP_ID
        else:
            tok.mf_id = MORPH_NON_CAP_ID

    sent_has_mid_cap = [False] * T
    s_start = 0
    for ti in range(T + 1):
        if ti == T or tokens[ti].kind == "bos":
            has_mc = any(
                tokens[k].kind == "cap" and tokens[k].sh in (1, 2, 3)
                for k in range(s_start, ti)
            )
            if has_mc:
                for k in range(s_start, ti):
                    sent_has_mid_cap[k] = True
            s_start = ti + 1

    is_allcaps = [(t.kind == "cap" and t.sh == 2) for t in tokens]
    for ti, tok in enumerate(tokens):
        if tok.kind == "cap":
            if tok.sh == 2:
                in_run = False
                if ti > 0 and is_allcaps[ti - 1]:
                    in_run = True
                elif ti + 1 < T and is_allcaps[ti + 1]:
                    in_run = True
                elif ti > 1 and tokens[ti - 1].w_id in (CTX_HYPHEN_ID, CTX_COMMA_ID) and is_allcaps[ti - 2]:
                    in_run = True
                elif ti + 2 < T and tokens[ti + 1].w_id in (CTX_HYPHEN_ID, CTX_COMMA_ID) and is_allcaps[ti + 2]:
                    in_run = True
                regime = 3 if in_run else 2
            else:
                regime = 0 if len(tok.folded) <= 6 else 1
            tok.regime = regime
            tok.mf_id = regime * MORPH_NUM_FINE_AF + tok.fine_af
        elif tok.kind == "lc_cand":
            regime = 5 if sent_has_mid_cap[ti] else 4
            tok.regime = regime
            tok.mf_id = regime * MORPH_NUM_FINE_AF + tok.fine_af
        else:
            tok.mf_id = MORPH_NON_CAP_ID


def verify_manifest(manifest_path: Path) -> Dict[str, Any]:
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest.get("zero_leakage_verified") is True, f"{manifest_path.name}: zero_leakage_verified != True"
    assert manifest.get("wnut17_train_val_used") is False, f"{manifest_path.name}: wnut17_train_val_used != False"
    for k, v in manifest.get("overlap_counts", {}).items():
        assert v == 0, f"Leakage in {manifest_path.name}: {k} = {v}"
    return manifest


def load_train_and_teacher(
    data_path: Path,
    teacher_path: Path,
    *,
    max_rows: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if max_rows is not None and len(rows) >= max_rows:
                break
    wanted_sha = {r["sha256"] for r in rows}
    teacher_by_sha: Dict[str, Dict[str, Any]] = {}
    if teacher_path.exists():
        with teacher_path.open("r", encoding="utf-8") as f:
            for line in f:
                rt = json.loads(line)
                sha = rt["sha256"]
                if sha in wanted_sha:
                    teacher_by_sha[sha] = rt
    return rows, teacher_by_sha


def _align_row_labels(
    row: Dict[str, Any],
    teacher: Optional[Dict[str, Any]],
    tokens: List[Token],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    T = len(tokens)
    y_gold = np.zeros((T, NUM_CLASSES), dtype=np.float32)
    gold_span_id = np.full((T, NUM_CLASSES), -1, dtype=np.int32)
    gold_span_len = np.ones((T, NUM_CLASSES), dtype=np.float32)
    p_teacher = np.zeros((T, NUM_CLASSES), dtype=np.float32)
    split_delta = np.zeros((T, NUM_CLASSES), dtype=np.float32)
    p_neg = np.zeros(T, dtype=np.float32)
    eval_mask = np.zeros(NUM_CLASSES, dtype=bool)
    for cname in row["eval_classes"]:
        eval_mask[CLASS_TO_IDX[cname]] = True

    for sp_idx, sp in enumerate(row["gold_spans"]):
        c = CLASS_TO_IDX.get(sp["label"])
        if c is None:
            continue
        ss, se = int(sp["start"]), int(sp["end"])
        hit_tis = [ti for ti, tok in enumerate(tokens) if tok.is_cand and tok.start < se and tok.end > ss]
        slen = float(max(1, len(hit_tis)))
        for ti in hit_tis:
            y_gold[ti, c] = 1.0
            gold_span_id[ti, c] = sp_idx
            gold_span_len[ti, c] = slen

    if teacher is not None:
        t_words = teacher["words"]
        t_ps = teacher["p_span"]
        t_sd = teacher["split_delta"]
        t_pneg = teacher.get("p_neg")
        wi = 0
        num_tw = len(t_words)
        for ti, tok in enumerate(tokens):
            if not tok.is_cand:
                continue
            ts, te = tok.start, tok.end
            while wi < num_tw and t_words[wi][1] <= ts:
                wi += 1
            best_j = -1
            best_ov = 0
            j = wi
            while j < num_tw and t_words[j][0] < te:
                ov = min(te, t_words[j][1]) - max(ts, t_words[j][0])
                if ov > best_ov:
                    best_ov = ov
                    best_j = j
                j += 1
            if best_j >= 0:
                p_teacher[ti] = np.asarray(t_ps[best_j], dtype=np.float32)
                split_delta[ti] = np.asarray(t_sd[best_j], dtype=np.float32)
                if t_pneg is not None:
                    p_neg[ti] = float(t_pneg[best_j])
    return y_gold, gold_span_id, gold_span_len, p_teacher, split_delta, p_neg, eval_mask


def _lowercase_preserve_len(text: str) -> str:
    low = text.lower()
    if len(low) == len(text):
        return low
    out: List[str] = []
    for ch in text:
        lc = ch.lower()
        out.append(lc if len(lc) == len(ch) else ch)
    return "".join(out)


def _augment_case_dropout_rows(
    base_rows: Sequence[Dict[str, Any]],
    *,
    full_lc_frac: float = 0.25,
    partial_lc_frac: float = 0.10,
    lc_weight: float = 0.65,
    seed: int = 20261229,
) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    n = len(base_rows)
    aug: List[Dict[str, Any]] = []
    for row in base_rows:
        r = dict(row)
        r["fold_sha"] = row["sha256"]
        r["row_weight"] = 1.0
        aug.append(r)

    if n == 0:
        return aug

    n_full = int(round(n * full_lc_frac))
    full_indices = rng.choice(n, size=min(n, n_full), replace=False) if n_full > 0 else []
    for idx in full_indices:
        row = base_rows[int(idx)]
        low_text = _lowercase_preserve_len(row["text"])
        if low_text == row["text"]:
            continue
        r = dict(row)
        r["text"] = low_text
        r["gold_spans"] = [
            {
                "start": int(sp["start"]),
                "end": int(sp["end"]),
                "label": sp["label"],
                "text": low_text[int(sp["start"]) : int(sp["end"])],
            }
            for sp in row["gold_spans"]
        ]
        r["fold_sha"] = row["sha256"]
        r["row_weight"] = float(lc_weight)
        aug.append(r)

    n_part = int(round(n * partial_lc_frac))
    part_indices = rng.choice(n, size=min(n, n_part), replace=False) if n_part > 0 else []
    for idx in part_indices:
        row = base_rows[int(idx)]
        text = row["text"]
        toks = segment_text_raw(text)
        chars = list(text)
        drop_p = float(rng.uniform(0.50, 0.80))
        changed = False
        for tok in toks:
            if tok.kind not in ("cap", "initial", "alnum_cand"):
                continue
            p = 0.50 if tok.is_bos else drop_p
            if float(rng.random()) < p:
                seg = _lowercase_preserve_len(text[tok.start : tok.end])
                if len(seg) == (tok.end - tok.start) and seg != text[tok.start : tok.end]:
                    chars[tok.start : tok.end] = list(seg)
                    changed = True
        if not changed:
            continue
        new_text = "".join(chars)
        r = dict(row)
        r["text"] = new_text
        r["gold_spans"] = [
            {
                "start": int(sp["start"]),
                "end": int(sp["end"]),
                "label": sp["label"],
                "text": new_text[int(sp["start"]) : int(sp["end"])],
            }
            for sp in row["gold_spans"]
        ]
        r["fold_sha"] = row["sha256"]
        r["row_weight"] = float(lc_weight)
        aug.append(r)

    return aug


def _make_lowercase_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        low_text = _lowercase_preserve_len(row["text"])
        r = dict(row)
        r["text"] = low_text
        r["gold_spans"] = [
            {
                "start": int(sp["start"]),
                "end": int(sp["end"]),
                "label": sp["label"],
                "text": low_text[int(sp["start"]) : int(sp["end"])],
            }
            for sp in row["gold_spans"]
        ]
        r["fold_sha"] = row["sha256"]
        r["row_weight"] = 1.0
        out.append(r)
    return out


def _collect_word_ent_stats(
    train_rows: Sequence[Dict[str, Any]],
    raw_train_tokens: Sequence[List[Token]],
) -> Tuple[Counter[str], Counter[str]]:
    word_any_total: Counter[str] = Counter()
    word_any_ent: Counter[str] = Counter()
    for row, toks in zip(train_rows, raw_train_tokens):
        gold_spans = row["gold_spans"]
        for tok in toks:
            if tok.kind not in ("cap", "ctx") or not is_ascii_alpha(tok.lower):
                continue
            lw = tok.lower
            if len(lw) < 2:
                continue
            word_any_total[lw] += 1
            if any(tok.start < int(sp["end"]) and tok.end > int(sp["start"]) for sp in gold_spans):
                word_any_ent[lw] += 1
    return word_any_total, word_any_ent


def build_context_triggers(
    train_rows: Sequence[Dict[str, Any]],
    raw_train_tokens: Sequence[List[Token]],
    pure_bg_words: Set[str],
    word_any_total: Mapping[str, int],
    word_any_ent: Mapping[str, int],
    *,
    firewall_max_words: int = 950,
    target_learned_vocab: int = 1200,
) -> Dict[str, Any]:
    fixed_map: Dict[str, int] = {
        "OTHER": CTX_OTHER_ID,
        "COMMA": CTX_COMMA_ID,
        "AMP": CTX_AMP_ID,
        "HYPHEN": CTX_HYPHEN_ID,
        "POSS": CTX_POSS_ID,
        "CONN_OF": CTX_CONN_OF_ID,
        "CONN_AND": CTX_CONN_AND_ID,
        "CONN_THE": CTX_CONN_THE_ID,
        "CONN_DE": CTX_CONN_DE_ID,
        "PARENS_QUOTE": CTX_PARENS_QUOTE_ID,
        "CONN_FOR": CTX_CONN_FOR_ID,
        "PREP_IN": CTX_PREP_IN_ID,
        "PREP_AT": CTX_PREP_AT_ID,
        "PREP_TO_FROM": CTX_PREP_TO_FROM_ID,
        "PREP_BY_WITH": CTX_PREP_BY_WITH_ID,
        "DET_INDEF": CTX_DET_INDEF_ID,
        "POSS_DEM": CTX_POSS_DEM_ID,
        "TITLE_ROLE": CTX_TITLE_ROLE_ID,
        "VERB_LOC": CTX_VERB_LOC_ID,
        "VERB_ORG": CTX_VERB_ORG_ID,
        "VERB_PER": CTX_VERB_PER_ID,
        "VERB_PROD": CTX_VERB_PROD_ID,
        "ANTI_COMMON": CTX_ANTI_COMMON_ID,
    }
    head_exclusions = CURATED_ORG_HEAD | CURATED_LOC_HEAD | CURATED_PROD_HEAD
    connectors = {"of", "and", "the", "for"} | CONN_DE_WORDS
    reserved = connectors | head_exclusions

    word_to_id: Dict[str, int] = {}
    for ch_ord in range(ord("a"), ord("z") + 1):
        ch = chr(ch_ord)
        word_to_id[ch] = CTX_DET_INDEF_ID if ch == "a" else CTX_OTHER_ID

    grammatical_groups: List[Tuple[int, Set[str]]] = [
        (CTX_PREP_IN_ID, CURATED_PREP_IN),
        (CTX_PREP_AT_ID, CURATED_PREP_AT),
        (CTX_PREP_TO_FROM_ID, CURATED_PREP_TO_FROM),
        (CTX_PREP_BY_WITH_ID, CURATED_PREP_BY_WITH),
        (CTX_DET_INDEF_ID, CURATED_DET_INDEF),
        (CTX_POSS_DEM_ID, CURATED_POSS_DEM),
        (CTX_TITLE_ROLE_ID, CURATED_TITLE_ROLE),
        (CTX_VERB_LOC_ID, CURATED_VERB_LOC),
        (CTX_VERB_ORG_ID, CURATED_VERB_ORG),
        (CTX_VERB_PER_ID, CURATED_VERB_PER),
        (CTX_VERB_PROD_ID, CURATED_VERB_PROD),
        (CTX_ANTI_COMMON_ID, CURATED_ANTI_COMMON),
    ]
    for wid, wset in grammatical_groups:
        for w in sorted(wset):
            wl = w.lower()
            if wl in reserved or len(wl) == 1:
                continue
            if wl not in word_to_id:
                word_to_id[wl] = wid

    fixed_trigger_words = set(word_to_id.keys())
    stats: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros(20, dtype=np.float64))
    counts: Counter[str] = Counter()
    hop_offsets = (-2, -1, 1, 2)

    for row, toks in zip(train_rows, raw_train_tokens):
        T = len(toks)
        if T == 0:
            continue
        tok_cls = [4] * T
        for sp in row["gold_spans"]:
            c = CLASS_TO_IDX.get(sp["label"])
            if c is None:
                continue
            ss, se = int(sp["start"]), int(sp["end"])
            for ti, tok in enumerate(toks):
                if tok.start < se and tok.end > ss:
                    tok_cls[ti] = c
        for ti, tok in enumerate(toks):
            if tok.kind != "ctx":
                continue
            lw = tok.lower
            if lw in reserved or lw in fixed_trigger_words or not is_ascii_alpha(lw) or len(lw) < 2:
                continue
            counts[lw] += 1
            vec = stats[lw]
            for h_idx, off in enumerate(hop_offsets):
                pos = ti + off
                if 0 <= pos < T and toks[pos].is_cand:
                    vec[h_idx * 5 + tok_cls[pos]] += 1.0
                else:
                    vec[h_idx * 5 + 4] += 1.0

    bg = np.zeros(20, dtype=np.float64)
    for vec in stats.values():
        bg += vec
    bg_hops = [
        np.clip(bg[h * 5 : (h + 1) * 5] / max(bg[h * 5 : (h + 1) * 5].sum(), 1.0), 1e-5, 1.0)
        for h in range(4)
    ]

    scored: List[Tuple[float, str]] = []
    for lw, cnt in counts.items():
        if cnt < 5:
            continue
        tot_all = word_any_total.get(lw, cnt)
        ent_all = word_any_ent.get(lw, 0)
        if (ent_all / max(tot_all, 1)) >= 0.15:
            continue
        vec = stats[lw]
        mi_sum = 0.0
        for h in range(4):
            sl = vec[h * 5 : (h + 1) * 5]
            ph = np.clip((sl + 0.5) / (sl.sum() + 2.5), 1e-5, 1.0)
            mi_sum += float(np.sum(ph * np.log(ph / bg_hops[h])))
        scored.append((mi_sum * math.log1p(cnt), lw))
    scored.sort(key=lambda x: (-x[0], x[1]))

    selected: List[str] = []
    selected_set: Set[str] = set()
    for w in REQUIRED_CONTEXT_TRIGGERS:
        wl = w.lower()
        if wl in reserved or wl in fixed_trigger_words or wl in selected_set or len(wl) < 2:
            continue
        if word_any_total.get(wl, 0) >= 5 and (word_any_ent.get(wl, 0) / max(word_any_total.get(wl, 1), 1)) >= 0.15:
            continue
        selected_set.add(wl)
        selected.append(wl)
    for _, lw in scored:
        if len(selected) >= target_learned_vocab:
            break
        if lw not in selected_set:
            selected_set.add(lw)
            selected.append(lw)

    if selected:
        X = np.zeros((len(selected), 20), dtype=np.float64)
        for i, lw in enumerate(selected):
            vec = stats.get(lw)
            if vec is None:
                continue
            for h in range(4):
                sl = vec[h * 5 : (h + 1) * 5]
                ph = (sl + 0.25) / (sl.sum() + 1.25)
                X[i, h * 5 : (h + 1) * 5] = np.log(ph / bg_hops[h])
        X = X / np.maximum(X.std(axis=0, keepdims=True), 1e-4)
        labels = _deterministic_kmeans(X, k=CTX_NUM_LEARNED_BUCKETS, n_iter=40, seed=42)
        for i, w in enumerate(selected):
            word_to_id[w] = CTX_LEARNED_OFFSET + int(labels[i])

    fw_candidates: List[Tuple[int, str]] = []
    fw_pool = set(CURATED_STOP_STRICT) | set(word_any_total.keys())
    for lw in fw_pool:
        if len(lw) < 2 or not is_ascii_alpha(lw):
            continue
        if lw in reserved or lw in word_to_id or lw in pure_bg_words:
            continue
        tot_all = word_any_total.get(lw, 0)
        ent_all = word_any_ent.get(lw, 0)
        p_ent_all = ent_all / max(tot_all, 1)
        if p_ent_all >= 0.015:
            continue
        if lw not in CURATED_STOP_STRICT and tot_all < 15:
            continue
        fw_candidates.append((tot_all, lw))
    fw_candidates.sort(key=lambda x: (-x[0], x[1]))
    firewall_added = 0
    for _, lw in fw_candidates[:firewall_max_words]:
        word_to_id[lw] = CTX_OTHER_ID
        firewall_added += 1

    assert not (set(word_to_id.keys()) & head_exclusions)
    return {
        "other_id": CTX_OTHER_ID,
        "fixed": fixed_map,
        "conn_de_words": sorted(CONN_DE_WORDS),
        "bucket_offset": CTX_LEARNED_OFFSET,
        "num_learned_buckets": CTX_NUM_LEARNED_BUCKETS,
        "firewall_count": firewall_added,
        "word_to_id": dict(sorted(word_to_id.items())),
    }


def _compute_lcp(
    lw: str,
    cid: int,
    ent_sum: float,
    cap_total: int,
    lc_o: int,
    lc_ent_sum: float,
    top_share: float,
) -> int:
    if cid in (1, 2):
        return 0
    if lw in COMMON_ENGLISH_HOMOGRAPHS:
        return 0 if (lc_o >= 3 or cid == 11) else 1
    denom = max(cap_total + lc_o + int(round(lc_ent_sum)), 1)
    p_ent_all = ent_sum / denom
    if (lc_o >= 5 and p_ent_all < 0.15) or p_ent_all < 0.08:
        return 0
    if cid in (3, 4, 5, 6, 7) and lc_o == 0 and p_ent_all >= 0.90 and top_share >= 0.85:
        return 3
    if cid in (3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15) and lc_o <= 2 and p_ent_all >= 0.60:
        return 2
    return 1


def build_unigram_xor(
    train_rows: Sequence[Dict[str, Any]],
    teacher_by_sha: Mapping[str, Dict[str, Any]],
    raw_train_tokens: Sequence[List[Token]],
    *,
    max_keys: int = 96000,
    min_doc_freq: int = 2,
    measure_oov: bool = True,
) -> Tuple[XorBloomierFilter, Dict[str, Tuple[int, int]], Dict[str, Any]]:
    word_total: Counter[str] = Counter()
    word_lower_o: Counter[str] = Counter()
    word_lc_ent: Counter[str] = Counter()
    word_gold_ent: Counter[str] = Counter()
    word_max_pt: Dict[str, float] = {}
    word_doc_freq: Counter[str] = Counter()
    word_cls: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros(NUM_CLASSES, dtype=np.float64))
    word_first: Counter[str] = Counter()
    word_trail: Counter[str] = Counter()

    for row, toks in zip(train_rows, raw_train_tokens):
        teacher = teacher_by_sha.get(row["sha256"])
        y_gold, gold_sid, _, p_teacher, _, p_neg, eval_mask = _align_row_labels(row, teacher, toks)
        gold_spans = row["gold_spans"]
        seen_in_doc: Set[str] = set()
        for ti, tok in enumerate(toks):
            lw = tok.lower
            if len(lw) < 2 or len(lw) > MAX_XOR_WORD_LEN or not is_ascii_alpha(lw):
                continue
            if tok.kind == "ctx" and tok.folded.islower():
                hit_c = -1
                for sp in gold_spans:
                    c = CLASS_TO_IDX.get(sp["label"])
                    if c is not None and tok.start < int(sp["end"]) and tok.end > int(sp["start"]):
                        hit_c = c
                        break
                if hit_c >= 0:
                    word_lc_ent[lw] += 1
                    word_gold_ent[lw] += 1
                    word_cls[lw][hit_c] += 1.0
                    seen_in_doc.add(lw)
                else:
                    word_lower_o[lw] += 1
                continue
            if tok.kind != "cap":
                continue
            word_total[lw] += 1
            seen_in_doc.add(lw)
            yg = y_gold[ti]
            if yg.max() > 0.5:
                word_cls[lw] += yg
                word_gold_ent[lw] += 1
                if yg[0] > 0.5:
                    sp_idx = gold_sid[ti, 0]
                    is_cont = (ti > 0 and gold_sid[ti - 1, 0] == sp_idx) or (
                        ti > 1 and toks[ti - 1].kind in ("ctx", "hyphen", "abbr_dot") and gold_sid[ti - 2, 0] == sp_idx
                    )
                    if is_cont:
                        word_trail[lw] += 1
                    else:
                        word_first[lw] += 1
            elif teacher is not None and not eval_mask[3] and p_neg[ti] < 0.35 and p_teacher[ti, 3] >= 0.85:
                pv = float(p_teacher[ti, 3])
                word_cls[lw][3] += pv
                if pv > word_max_pt.get(lw, 0.0):
                    word_max_pt[lw] = pv
        for lw in seen_in_doc:
            word_doc_freq[lw] += 1

    vetoed_stops: List[str] = []
    lexicon: Dict[str, Tuple[int, int]] = {}
    role_priority: Dict[str, Tuple[int, float]] = {}

    def _put(word: str, cls_id: int, prio: int, score: float, force_lcp: Optional[int] = None) -> None:
        w = word.lower()
        if len(w) < 2 or len(w) > MAX_XOR_WORD_LEN or not is_ascii_alpha(w):
            return
        if w in role_priority and role_priority[w][0] >= prio:
            return
        vec = word_cls.get(w)
        esum = float(vec.sum()) if vec is not None else 0.0
        tshare = float(vec.max() / max(esum, 1e-8)) if (vec is not None and esum > 0.0) else 1.0
        if force_lcp is not None:
            lcp = force_lcp
        else:
            lcp = _compute_lcp(
                w, cls_id, esum, word_total.get(w, 0), word_lower_o.get(w, 0),
                float(word_lc_ent.get(w, 0)), tshare,
            )
            if cls_id == 7 and w not in COMMON_ENGLISH_HOMOGRAPHS and word_lower_o.get(w, 0) == 0 and esum == 0.0:
                lcp = 3
        lexicon[w] = (cls_id, lcp)
        role_priority[w] = (prio, score)

    _put("the", 2, 100, 1e6, force_lcp=0)
    for w in CURATED_STOP_STRICT:
        cap_tot = word_total.get(w, 0)
        esum = float(word_cls[w].sum()) if w in word_cls else 0.0
        if w not in PROTECTED_STOP_STRICT:
            cap_rate = esum / max(cap_tot, 1)
            all_rate = esum / max(cap_tot + word_lower_o.get(w, 0), 1)
            if esum >= 15 and cap_rate > 0.30 and all_rate > 0.05:
                vetoed_stops.append(w)
                continue
        _put(w, 1, 90, 1e5 + cap_tot, force_lcp=0)
    for w in CURATED_TITLE_ROLE:
        _put(w, 12, 92, 1e5 + word_total.get(w, 0), force_lcp=0)
    for w in CURATED_ORG_HEAD:
        _put(w, 13, 88, 1e5 + word_total.get(w, 0))
    for w in CURATED_LOC_HEAD:
        _put(w, 14, 88, 1e5 + word_total.get(w, 0))
    for w in CURATED_PROD_HEAD:
        _put(w, 15, 88, 1e5 + word_total.get(w, 0))
    for w in CURATED_AMB_PER_LOC:
        _put(w, 8, 86, 1e5 + word_total.get(w, 0))
    for w in CURATED_AMB_ORG_PROD:
        _put(w, 9, 86, 1e5 + word_total.get(w, 0))
    for w in CURATED_AMB_PER_ORG:
        _put(w, 10, 86, 1e5 + word_total.get(w, 0))
    for w in CURATED_AMB_MODIFIER:
        _put(w, 11, 84, 1e5 + word_total.get(w, 0))
    for w in CURATED_PROD_CORE:
        _put(w, 7, 82, 1e5 + word_total.get(w, 0))

    for w in DEMONYM_LANGUAGE_WORDS:
        if w in role_priority and role_priority[w][0] >= 88:
            continue
        tot = word_total.get(w, 0)
        loc_cnt = float(word_cls[w][2]) if w in word_cls else 0.0
        if tot >= 5 and (loc_cnt / tot) >= 0.75:
            _put(w, 6, 85, 1e5 + tot)
        else:
            _put(w, 11, 85, 1e5 + tot, force_lcp=0)

    mined_candidates: List[Tuple[float, str, int, int]] = []
    for lw, df in word_doc_freq.items():
        if lw in lexicon or len(lw) > MAX_XOR_WORD_LEN:
            continue
        total = word_total[lw]
        lc_o = word_lower_o.get(lw, 0)
        lc_e = word_lc_ent.get(lw, 0)
        cls_vec = word_cls.get(lw)
        ent_sum = float(cls_vec.sum()) if cls_vec is not None else 0.0
        if df < min_doc_freq:
            if df == 1 and lc_o == 0 and ent_sum >= 0.85 and (word_gold_ent.get(lw, 0) >= 1 or word_max_pt.get(lw, 0.0) >= 0.85):
                probs = cls_vec / max(ent_sum, 1e-8)
                top = int(np.argmax(probs))
                if top == 0:
                    cid = 3 if word_first[lw] >= word_trail[lw] else 4
                elif top == 1:
                    cid = 5
                elif top == 2:
                    cid = 6
                else:
                    cid = 7
                lcp = _compute_lcp(lw, cid, ent_sum, total, lc_o, float(lc_e), float(probs.max()))
                mined_candidates.append((0.15 + 0.05 * float(probs.max()), lw, cid, lcp))
            continue

        ent_rate = ent_sum / max(total + lc_e, 1)
        if total >= 4 and ent_rate < 0.08:
            mined_candidates.append((float(total) * 1.5, lw, 1, 0))
            continue
        if ent_sum < 1.0:
            continue
        if total >= 5 and ent_rate < 0.25:
            cid = 1 if ent_sum < 3.0 else 11
            lcp = 0 if cid == 1 else _compute_lcp(lw, cid, ent_sum, total, lc_o, float(lc_e), 0.5)
            mined_candidates.append((float(total) if cid == 1 else float(ent_sum) * 0.6, lw, cid, lcp))
            continue
        if lc_o >= 30 and (ent_sum / max(total + lc_o + lc_e, 1)) < 0.03:
            cid = 1 if ent_rate < 0.25 else 11
            mined_candidates.append((float(total + lc_o) * 0.5 if cid == 1 else float(ent_sum) * 0.5, lw, cid, 0))
            continue

        probs = cls_vec / max(ent_sum, 1e-8)
        p_per, p_org, p_loc, p_prod = float(probs[0]), float(probs[1]), float(probs[2]), float(probs[3])
        if ent_sum >= 4.0 and p_per >= 0.25 and p_loc >= 0.25:
            cid = 8
        elif ent_sum >= 4.0 and p_org >= 0.25 and p_prod >= 0.25:
            cid = 9
        elif ent_sum >= 4.0 and p_per >= 0.25 and p_org >= 0.25:
            cid = 10
        elif ent_rate < 0.40 and total >= 5:
            cid = 11
        elif lw in DEMONYM_LANGUAGE_WORDS and (p_loc * ent_rate) < 0.75:
            cid = 11
        elif p_per >= 0.65:
            cid = 3 if word_first[lw] >= word_trail[lw] else 4
        elif p_org >= 0.65:
            cid = 5
        elif p_loc >= 0.65:
            cid = 6
        elif p_prod >= 0.65:
            cid = 7
        else:
            top = int(np.argmax(probs))
            if ent_sum >= 3.0 and probs[top] < 0.50:
                cid = 11
            elif top == 0:
                cid = 3 if word_first[lw] >= word_trail[lw] else 4
            elif top == 1:
                cid = 5
            elif top == 2:
                cid = 6
            else:
                cid = 7

        lcp = _compute_lcp(lw, cid, ent_sum, total, lc_o, float(lc_e), float(probs.max()))
        score = float(ent_sum) * (0.4 + 0.6 * float(probs.max())) * (0.4 + 0.6 * min(1.0, ent_rate))
        mined_candidates.append((score, lw, cid, lcp))

    mined_candidates.sort(key=lambda x: (-x[0], x[1]))
    for _, lw, cid, lcp in mined_candidates:
        if len(lexicon) >= max_keys:
            break
        lexicon[lw] = (cid, lcp)

    xf = XorBloomierFilter.build_with_purity(
        lexicon,
        UNIGRAM_CLASS_NAMES,
        max_attempts=60,
        base_rng_seed=1337,
        primes=NER_PRIMES,
        mults=NER_MULTS,
        hi_bits=UNIGRAM_HI_BITS,
        lo_bits=UNIGRAM_LO_BITS,
        xlc_bits=UNIGRAM_XLC_BITS,
    )
    matched = 0
    for w, exp in lexicon.items():
        got = xf.query_with_purity(w)
        assert got == exp, f"Unigram XOR purity mismatch on {w!r}: {got} != {exp}"
        matched += 1
    oov_check_map = {w: gz for w, (gz, _) in lexicon.items()}
    oov_fp = xf.measure_oov_fp_rate(oov_check_map, num_samples=10000, rng_seed=20261229) if measure_oov else 0.0
    role_counts = Counter(gz for gz, _ in lexicon.values())
    lcp_counts = Counter(lcp for _, lcp in lexicon.values())
    stats = {
        "num_keys": len(lexicon),
        "matched": matched,
        "exact_recovery": 1.0,
        "min_doc_freq": min_doc_freq,
        "attempt_used": xf.attempt_used,
        "oov_fp_rate": round(oov_fp, 6),
        "partition_sizes": list(NER_PARTITION_SIZES),
        "total_slots": sum(NER_PARTITION_SIZES),
        "vetoed_stops_count": len(vetoed_stops),
        "vetoed_stops_sample": sorted(vetoed_stops)[:40],
        "role_counts": {UNIGRAM_CLASS_NAMES[k]: int(role_counts.get(k, 0)) for k in range(1, 16)},
        "lcp_counts": {str(k): int(lcp_counts.get(k, 0)) for k in range(4)},
    }
    return xf, lexicon, stats


_BIGRAM_RAW_EXCLUDED_LC: Set[str] = (
    CURATED_PREP_IN
    | CURATED_PREP_AT
    | CURATED_PREP_TO_FROM
    | CURATED_PREP_BY_WITH
    | CURATED_DET_INDEF
    | CURATED_POSS_DEM
    | CURATED_ANTI_COMMON
)


def _is_bigram_word_raw(tok: Token) -> bool:
    if len(tok.lower) < 2 or len(tok.lower) > MAX_XOR_WORD_LEN or not is_ascii_alpha(tok.lower):
        return False
    if tok.kind in ("cap", "dotted_loc", "dotted_org"):
        return True
    if tok.kind == "ctx" and tok.w_id == CTX_OTHER_ID and tok.folded.islower() and tok.lower not in _BIGRAM_RAW_EXCLUDED_LC:
        return True
    return False


def _is_bigram_word(tok: Token) -> bool:
    return (
        tok.kind in ("cap", "lc_cand", "dotted_loc", "dotted_org")
        and 2 <= len(tok.lower) <= MAX_XOR_WORD_LEN
        and is_ascii_alpha(tok.lower)
    )


def build_bigram_xor(
    train_rows: Sequence[Dict[str, Any]],
    raw_train_tokens: Sequence[List[Token]],
    unigram_xf: XorBloomierFilter,
    *,
    max_pairs: int = 90000,
    min_doc_freq: int = 2,
    max_hub_degree: int = BIGRAM_MAX_HUB_DEGREE,
    measure_oov: bool = True,
) -> Tuple[BigramXorBloomierFilter, Dict[Tuple[str, str], int], Set[str], Dict[str, Any]]:
    pair_ent: Dict[Tuple[str, str], np.ndarray] = defaultdict(lambda: np.zeros(NUM_CLASSES, dtype=np.float64))
    pair_split: Counter[Tuple[str, str]] = Counter()
    pair_stop_cased: Counter[Tuple[str, str]] = Counter()
    pair_lc_o: Counter[Tuple[str, str]] = Counter()
    pair_doc_freq: Counter[Tuple[str, str]] = Counter()

    for row, toks in zip(train_rows, raw_train_tokens):
        gold_spans = row["gold_spans"]
        tok_cls = [-1] * len(toks)
        tok_sid = [-1] * len(toks)
        for sp_idx, sp in enumerate(gold_spans):
            c = CLASS_TO_IDX.get(sp["label"])
            if c is None:
                continue
            ss, se = int(sp["start"]), int(sp["end"])
            for ti, tok in enumerate(toks):
                if tok.start < se and tok.end > ss:
                    tok_cls[ti] = c
                    tok_sid[ti] = sp_idx
        seen_pairs: Set[Tuple[str, str]] = set()
        for ti in range(1, len(toks)):
            t1, t2 = toks[ti - 1], toks[ti]
            if not (_is_bigram_word_raw(t1) and _is_bigram_word_raw(t2)):
                continue
            key = (t1.lower, t2.lower)
            seen_pairs.add(key)
            c1, c2 = tok_cls[ti - 1], tok_cls[ti]
            if c1 >= 0 and c2 >= 0:
                if c1 == c2 and tok_sid[ti - 1] == tok_sid[ti]:
                    pair_ent[key][c1] += 1.0
                else:
                    pair_split[key] += 1
            elif c1 >= 0 or c2 >= 0:
                pair_split[key] += 1
            else:
                if t1.kind == "ctx" and t2.kind == "ctx":
                    pair_lc_o[key] += 1
                else:
                    pair_stop_cased[key] += 1
        for key in seen_pairs:
            pair_doc_freq[key] += 1

    pair_to_class: Dict[Tuple[str, str], int] = {}
    pair_counts_out: Dict[Tuple[str, str], float] = {}
    pair_meta: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for wl, wr, cid, sc in CURATED_MODERN_BIGRAMS:
        if 2 <= len(wl) <= MAX_XOR_WORD_LEN and 2 <= len(wr) <= MAX_XOR_WORD_LEN and is_ascii_alpha(wl) and is_ascii_alpha(wr):
            k = (wl, wr)
            pair_to_class[k] = cid
            pair_counts_out[k] = float(max(sc, pair_doc_freq.get(k, 0)))
            if cid in (2, 3, 4, 5):
                pair_meta[k] = (float(sc), 1.0)

    scored: List[Tuple[float, Tuple[str, str], int, float, float]] = []
    for key, df in pair_doc_freq.items():
        if key in pair_to_class:
            continue
        vec = pair_ent.get(key)
        ent_sum = float(vec.sum()) if vec is not None else 0.0
        sp_cnt = float(pair_split.get(key, 0))
        sc_cnt = float(pair_stop_cased.get(key, 0))
        lc_o = float(pair_lc_o.get(key, 0))
        total = ent_sum + sp_cnt + sc_cnt + lc_o
        if total < 1.0:
            continue
        p_ent_all = ent_sum / total
        p_split = sp_cnt / total
        p_stop = (sc_cnt + lc_o) / total
        is_pure = (lc_o == 0.0 and p_ent_all >= 0.85)

        if df < min_doc_freq:
            if df == 1 and lc_o == 0.0 and p_ent_all >= 0.99 and ent_sum >= 1.0 and vec is not None:
                top_c = int(np.argmax(vec))
                cid = 2 + top_c
                scored.append((0.25, key, cid, ent_sum, p_ent_all))
            continue

        if total < 1.5:
            continue

        if vec is not None and ent_sum >= 2.0:
            p_per, p_org, p_loc, p_prod = float(vec[0] / ent_sum), float(vec[1] / ent_sum), float(vec[2] / ent_sum), float(vec[3] / ent_sum)
            if vec[1] >= 1.0 and vec[2] >= 1.0 and (p_org + p_loc) >= 0.70 and p_ent_all >= 0.55:
                cid = 7
            elif vec[0] >= 1.0 and vec[1] >= 1.0 and (p_per + p_org) >= 0.70 and p_ent_all >= 0.55:
                cid = 12
            elif vec[1] >= 1.0 and vec[3] >= 1.0 and (p_org + p_prod) >= 0.70 and p_ent_all >= 0.55:
                cid = 13
            elif vec[0] >= 1.0 and vec[2] >= 1.0 and (p_per + p_loc) >= 0.70 and p_ent_all >= 0.55:
                cid = 14
            elif is_pure:
                top_c = int(np.argmax(vec))
                cid = 15 if float(vec[top_c] / ent_sum) < 0.70 else (2 + top_c)
            elif p_ent_all >= 0.55:
                cid = 8 + int(np.argmax(vec))
            elif p_split >= 0.55:
                cid = 6
            elif p_stop >= 0.70:
                cid = 1
            else:
                continue
        elif vec is not None and p_ent_all >= 0.55:
            top_c = int(np.argmax(vec))
            cid = (2 + top_c) if is_pure else (8 + top_c)
        elif p_split >= 0.55:
            cid = 6
        elif p_stop >= 0.70:
            cid = 1
        else:
            continue

        mult = 1.6 if cid in (2, 3, 4, 5, 12, 13, 14, 15) else (1.2 if cid in (6, 7, 8, 9, 10, 11) else 0.9)
        scored.append((float(df) * mult, key, cid, ent_sum, p_ent_all))

    scored.sort(key=lambda x: (-x[0], x[1]))
    for _, key, cid, esum, pea in scored:
        if len(pair_to_class) >= max_pairs:
            break
        pair_to_class[key] = cid
        pair_counts_out[key] = float(pair_doc_freq[key])
        pair_meta[key] = (esum, pea)

    bf = BigramXorBloomierFilter.build(
        pair_to_class,
        BIGRAM_CLASS_NAMES,
        pair_counts=pair_counts_out,
        max_hub_degree=max_hub_degree,
        primes=NER_PRIMES,
        mults=NER_MULTS,
        seeds=unigram_xf.seeds,
        hi_bits=BIGRAM_HI_BITS,
        lo_bits=BIGRAM_LO_BITS,
        xlc_bits=BIGRAM_XLC_BITS,
        allow_cycle_drop=True,
    )
    dropped_set = set(bf.dropped_pairs)
    verified: Dict[Tuple[str, str], int] = {
        k: v for k, v in pair_to_class.items() if k not in dropped_set and bf.query(k[0], k[1]) == v
    }
    matched, total_k = bf.verify_exact(verified)
    assert matched == total_k and total_k == bf.num_keys
    oov_fp = bf.measure_oov_fp_rate(verified, num_samples=10000, rng_seed=20261230) if measure_oov else 0.0

    pure_bg_words: Set[str] = set()
    for k, cid in verified.items():
        if cid in (2, 3, 4, 12, 14):
            esum, pea = pair_meta.get(k, (0.0, 0.0))
            if esum >= 5.0 and pea >= 0.80:
                pure_bg_words.add(k[0])
                pure_bg_words.add(k[1])

    role_counts = Counter(verified.values())
    stats = {
        "requested_pairs": len(pair_to_class),
        "num_keys": bf.num_keys,
        "min_doc_freq": min_doc_freq,
        "dropped_hub": bf.dropped_hub,
        "dropped_cycle": bf.dropped_cycle,
        "max_hub_degree": max_hub_degree,
        "pure_bg_words_count": len(pure_bg_words),
        "exact_recovery": 1.0,
        "oov_fp_rate": round(oov_fp, 6),
        "role_counts": {BIGRAM_CLASS_NAMES[k]: int(role_counts.get(k, 0)) for k in range(1, 16)},
    }
    return bf, verified, pure_bg_words, stats


@dataclass
class EncodedCorpus:
    rows: List[Dict[str, Any]]
    tokens_list: List[List[Token]]
    bg_edges_list: List[np.ndarray]
    fold_ids: np.ndarray
    cand_sent_idx: np.ndarray
    cand_tok_idx: np.ndarray
    X_w: np.ndarray
    X_w_noxor: np.ndarray
    X_bg: np.ndarray
    X_mf: np.ndarray
    y_gold: np.ndarray
    y_kd: np.ndarray
    sample_w: np.ndarray
    split_delta: np.ndarray
    eval_mask: np.ndarray
    gold_span_id: np.ndarray
    is_seen_uni: np.ndarray


def _compute_bg_edges(tokens: List[Token], bigram_xf: Optional[BigramXorBloomierFilter]) -> np.ndarray:
    T = len(tokens)
    edges = np.zeros(T, dtype=np.int8)
    if bigram_xf is None:
        return edges
    for ti in range(1, T):
        t1, t2 = tokens[ti - 1], tokens[ti]
        if _is_bigram_word(t1) and _is_bigram_word(t2):
            edges[ti] = bigram_xf.query(t1.lower, t2.lower)
    return edges


def _cap_strip_gz(w_id: int) -> int:
    if 0 <= w_id < CAP_TOTAL:
        return w_id & 63
    if LC_CAND_OFFSET <= w_id < CTX_OFFSET:
        return LC_CAND_OFFSET + (w_id & 15)
    return w_id


def _extract_gz_col(w_col: np.ndarray) -> np.ndarray:
    gz = np.zeros_like(w_col, dtype=np.int32)
    cap_m = (w_col >= 0) & (w_col < CAP_TOTAL)
    lc_m = (w_col >= LC_CAND_OFFSET) & (w_col < CTX_OFFSET)
    gz[cap_m] = w_col[cap_m] // (CAP_NUM_SH * CAP_NUM_AF)
    gz[lc_m] = (w_col[lc_m] - LC_CAND_OFFSET) // (LC_CAND_NUM_LCP * CAP_NUM_AF)
    return gz


def encode_corpus(
    rows: Sequence[Dict[str, Any]],
    teacher_by_sha: Mapping[str, Dict[str, Any]],
    unigram_xf: XorBloomierFilter,
    bigram_xf: BigramXorBloomierFilter,
    coarse_affix: Mapping[str, Any],
    fine_affix: Mapping[str, Any],
    ctx_word_to_id: Mapping[str, int],
    *,
    alpha_kd: float = 0.30,
    prod_kd_weight: float = 0.25,
    n_folds: int = 5,
) -> EncodedCorpus:
    tokens_list: List[List[Token]] = []
    bg_edges_list: List[np.ndarray] = []
    fold_ids = np.zeros(len(rows), dtype=np.int32)

    c_sent, c_tok = [], []
    c_w, c_wnx, c_bg, c_mf = [], [], [], []
    c_yg, c_ykd, c_sw, c_sd, c_em, c_gs, c_seen = [], [], [], [], [], [], []

    for si, row in enumerate(rows):
        sha = row["sha256"]
        fold_sha = row.get("fold_sha", sha)
        row_w_mult = float(row.get("row_weight", 1.0))
        fold_ids[si] = int(fold_sha[:8], 16) % n_folds
        toks = segment_text_raw(row["text"])
        encode_tokens(
            toks, unigram_xf, coarse_affix, fine_affix, ctx_word_to_id, zero_xor=False
        )
        edges = _compute_bg_edges(toks, bigram_xf)
        tokens_list.append(toks)
        bg_edges_list.append(edges)

        teacher = teacher_by_sha.get(sha)
        is_kd = teacher is not None
        yg_all, gsid_all, gslen_all, pt_all, sd_all, pneg_all, emask = _align_row_labels(row, teacher, toks)
        T = len(toks)
        w_ids = [t.w_id for t in toks]
        wnx_ids = [_cap_strip_gz(w) for w in w_ids]
        mf_ids = [t.mf_id for t in toks]

        for ti, tok in enumerate(toks):
            if not tok.is_cand:
                continue
            row_w = [w_ids[ti + off] if 0 <= ti + off < T else W_BOS for off in WINDOW_OFFSETS]
            row_wnx = [wnx_ids[ti + off] if 0 <= ti + off < T else W_BOS for off in WINDOW_OFFSETS]
            row_bg = [int(edges[ti + off]) if 0 <= ti + off < T else 0 for off in BIGRAM_OFFSETS]
            row_mf = [mf_ids[ti + off] if 0 <= ti + off < T else MORPH_NON_CAP_ID for off in MORPH_OFFSETS]

            yg = yg_all[ti]
            pt = pt_all[ti]
            ykd = np.zeros(NUM_CLASSES, dtype=np.float32)
            sw = np.zeros(NUM_CLASSES, dtype=np.float32)
            has_gold_pol = bool(yg[:3].max() > 0.5)
            src_w = SOURCE_WEIGHTS.get(row["source"], 1.0) * row_w_mult

            for c in range(NUM_CLASSES):
                if emask[c]:
                    span_w = min(1.5, 1.35 / math.sqrt(float(gslen_all[ti, c]))) if yg[c] > 0.5 else 1.0
                    ykd[c] = ((1.0 - alpha_kd) * yg[c] + alpha_kd * pt[c]) if is_kd else yg[c]
                    sw[c] = span_w * src_w
                elif c == 3:
                    if has_gold_pol or tok.lower in CURATED_TITLE_ROLE or tok.gz in (1, 2):
                        ykd[3] = 0.0
                        sw[3] = src_w
                    elif is_kd and tok.kind in ("cap", "lc_camel", "alnum_cand", "lc_cand"):
                        ykd[3] = 0.0 if pneg_all[ti] >= 0.50 else pt[3]
                        sw[3] = prod_kd_weight * src_w

            c_sent.append(si)
            c_tok.append(ti)
            c_w.append(row_w)
            c_wnx.append(row_wnx)
            c_bg.append(row_bg)
            c_mf.append(row_mf)
            c_yg.append(yg)
            c_ykd.append(ykd)
            c_sw.append(sw)
            c_sd.append(sd_all[ti])
            c_em.append(emask)
            c_gs.append(gsid_all[ti])
            c_seen.append(tok.gz > 0)

    return EncodedCorpus(
        rows=list(rows),
        tokens_list=tokens_list,
        bg_edges_list=bg_edges_list,
        fold_ids=fold_ids,
        cand_sent_idx=np.asarray(c_sent, dtype=np.int32),
        cand_tok_idx=np.asarray(c_tok, dtype=np.int32),
        X_w=np.asarray(c_w, dtype=np.int16),
        X_w_noxor=np.asarray(c_wnx, dtype=np.int16),
        X_bg=np.asarray(c_bg, dtype=np.int8),
        X_mf=np.asarray(c_mf, dtype=np.int16),
        y_gold=np.asarray(c_yg, dtype=np.float32),
        y_kd=np.asarray(c_ykd, dtype=np.float32),
        sample_w=np.asarray(c_sw, dtype=np.float32),
        split_delta=np.asarray(c_sd, dtype=np.float32),
        eval_mask=np.asarray(c_em, dtype=bool),
        gold_span_id=np.asarray(c_gs, dtype=np.int32),
        is_seen_uni=np.asarray(c_seen, dtype=bool),
    )


def build_p1_spec(bin_edges: Dict[str, List[int]]) -> Dict[str, Any]:
    pairs_6 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    dir_12 = [(a, b) for a in range(4) for b in range(4) if a != b]
    dir_idx = {p: i for i, p in enumerate(dir_12)}
    pair_idx = {p: i for i, p in enumerate(pairs_6)}
    top7_strong = [(0, 1), (1, 0), (1, 2), (2, 1), (1, 3), (3, 1), (0, 2)]
    top7_idx = {p: i for i, p in enumerate(top7_strong)}

    state_names = ["O_CLEAR"]
    for c in CLASSES:
        for t in ("W", "M", "S"):
            state_names.append(f"PURE_{c}_{t}")
    for a, b in dir_12:
        state_names.append(f"DOM_{CLASSES[a]}>{CLASSES[b]}")
    for a, b in pairs_6:
        state_names.append(f"TIE_{CLASSES[a]}_{CLASSES[b]}_W")
        state_names.append(f"TIE_{CLASSES[a]}_{CLASSES[b]}_S")
    for c in CLASSES:
        state_names.append(f"MULTI_{c}")
    for a, b in top7_strong:
        state_names.append(f"DOMS_{CLASSES[a]}>{CLASSES[b]}")
    state_names.extend([
        "OTHER", "COMMA", "AMP", "HYPHEN", "POSS",
        "CONN_OF", "CONN_AND", "CONN_THE", "CONN_DE",
        "NUM", "CONN_FOR",
        "PREP_IN", "PREP_AT", "PREP_TO_FROM", "PREP_BY_WITH",
        "DET_INDEF", "POSS_DEM", "TITLE_ROLE",
        "VERB_LOC", "VERB_ORG", "VERB_PER", "VERB_PROD",
        "ANTI_COMMON", "BOS",
    ])
    assert len(state_names) == P1_TOTAL_STATES

    po_lpr_to_p1: List[List[int]] = []
    for po in range(16):
        bp, bo = divmod(po, 4)
        row_lut: List[int] = []
        for lpr in range(16):
            bl, bpr = divmod(lpr, 4)
            bins = [bp, bo, bl, bpr]
            active = [(bins[i], i) for i in range(4) if bins[i] > 0]
            if not active:
                p1 = 0
            elif len(active) == 1:
                b0, c0 = active[0]
                p1 = 1 + c0 * 3 + (b0 - 1)
            else:
                active.sort(key=lambda x: (-x[0], x[1]))
                b0, c0 = active[0]
                b1, c1 = active[1]
                if b0 == b1:
                    pa, pb = (c0, c1) if c0 < c1 else (c1, c0)
                    p1 = 25 + pair_idx[(pa, pb)] * 2 + (1 if b0 >= 2 else 0)
                elif len(active) >= 3:
                    p1 = 37 + c0
                elif b0 == 3 and (c0, c1) in top7_idx:
                    p1 = 41 + top7_idx[(c0, c1)]
                else:
                    p1 = 13 + dir_idx[(c0, c1)]
            row_lut.append(p1)
        po_lpr_to_p1.append(row_lut)

    return {
        "total_states": P1_TOTAL_STATES,
        "num_cand_states": 48,
        "non_cand_offset": P1_NON_CAND_OFFSET,
        "non_cand_map": P1_NON_CAND_MAP,
        "bin_edges": bin_edges,
        "po_lpr_to_p1": po_lpr_to_p1,
        "state_names": state_names,
    }


_WID_TO_P1_NON_CAND: Dict[int, int] = {
    CTX_COMMA_ID: P1_NON_CAND_MAP["COMMA"],
    CTX_AMP_ID: P1_NON_CAND_MAP["AMP"],
    CTX_HYPHEN_ID: P1_NON_CAND_MAP["HYPHEN"],
    CTX_POSS_ID: P1_NON_CAND_MAP["POSS"],
    CTX_CONN_OF_ID: P1_NON_CAND_MAP["CONN_OF"],
    CTX_CONN_AND_ID: P1_NON_CAND_MAP["CONN_AND"],
    CTX_CONN_THE_ID: P1_NON_CAND_MAP["CONN_THE"],
    CTX_CONN_DE_ID: P1_NON_CAND_MAP["CONN_DE"],
    W_NUM: P1_NON_CAND_MAP["NUM"],
    CTX_CONN_FOR_ID: P1_NON_CAND_MAP["CONN_FOR"],
    CTX_PREP_IN_ID: P1_NON_CAND_MAP["PREP_IN"],
    CTX_PREP_AT_ID: P1_NON_CAND_MAP["PREP_AT"],
    CTX_PREP_TO_FROM_ID: P1_NON_CAND_MAP["PREP_TO_FROM"],
    CTX_PREP_BY_WITH_ID: P1_NON_CAND_MAP["PREP_BY_WITH"],
    CTX_DET_INDEF_ID: P1_NON_CAND_MAP["DET_INDEF"],
    CTX_POSS_DEM_ID: P1_NON_CAND_MAP["POSS_DEM"],
    CTX_TITLE_ROLE_ID: P1_NON_CAND_MAP["TITLE_ROLE"],
    CTX_VERB_LOC_ID: P1_NON_CAND_MAP["VERB_LOC"],
    CTX_VERB_ORG_ID: P1_NON_CAND_MAP["VERB_ORG"],
    CTX_VERB_PER_ID: P1_NON_CAND_MAP["VERB_PER"],
    CTX_VERB_PROD_ID: P1_NON_CAND_MAP["VERB_PROD"],
    CTX_ANTI_COMMON_ID: P1_NON_CAND_MAP["ANTI_COMMON"],
    W_BOS: P1_NON_CAND_MAP["BOS"],
}


def w_id_to_p1_non_cand(w_id: int) -> int:
    return _WID_TO_P1_NON_CAND.get(w_id, P1_NON_CAND_MAP["OTHER"])


def compute_p1_bins_and_ids(p1_scores: np.ndarray, p1_spec: Mapping[str, Any]) -> np.ndarray:
    N = p1_scores.shape[0]
    bins = np.zeros((N, 4), dtype=np.int32)
    edges_map = p1_spec["bin_edges"]
    for c, cname in enumerate(CLASSES):
        t1, t2, t3 = edges_map[cname]
        s = p1_scores[:, c]
        bins[:, c] = (s >= t1).astype(np.int32) + (s >= t2).astype(np.int32) + (s >= t3).astype(np.int32)
    po = bins[:, 0] * 4 + bins[:, 1]
    lpr = bins[:, 2] * 4 + bins[:, 3]
    lut = np.asarray(p1_spec["po_lpr_to_p1"], dtype=np.int8)
    return lut[po, lpr]


def build_p1_window_features(
    corpus: EncodedCorpus,
    p1_cand_ids: np.ndarray,
    offsets: Sequence[int] = P2_P1_OFFSETS,
) -> np.ndarray:
    S = len(corpus.rows)
    N = len(corpus.cand_sent_idx)
    sent_p1: List[np.ndarray] = [
        np.array([w_id_to_p1_non_cand(t.w_id) for t in corpus.tokens_list[si]], dtype=np.int8)
        for si in range(S)
    ]
    for idx in range(N):
        sent_p1[int(corpus.cand_sent_idx[idx])][int(corpus.cand_tok_idx[idx])] = p1_cand_ids[idx]
    X_p1 = np.empty((N, len(offsets)), dtype=np.int8)
    for idx in range(N):
        arr = sent_p1[int(corpus.cand_sent_idx[idx])]
        ti = int(corpus.cand_tok_idx[idx])
        T = len(arr)
        for j, off in enumerate(offsets):
            pos = ti + off
            X_p1[idx, j] = arr[pos] if 0 <= pos < T else P1_BOS_ID
    return X_p1


def _build_word_semantic_masks() -> List[np.ndarray]:
    ids = np.arange(TOTAL_WORD_TAPE_STATES)
    is_cap = ids < CAP_TOTAL
    is_lc_cand = (ids >= LC_CAND_OFFSET) & (ids < CTX_OFFSET)
    is_cand_word = is_cap | is_lc_cand
    gz_cap = np.where(is_cap, ids // (CAP_NUM_SH * CAP_NUM_AF), -1)
    gz_lc = np.where(is_lc_cand, (ids - LC_CAND_OFFSET) // (LC_CAND_NUM_LCP * CAP_NUM_AF), -1)
    gz = np.where(is_cap, gz_cap, np.where(is_lc_cand, gz_lc, -1))
    sh = np.where(is_cap, (ids // CAP_NUM_AF) % CAP_NUM_SH, -1)
    lcp = np.where(is_lc_cand, ((ids - LC_CAND_OFFSET) // CAP_NUM_AF) % LC_CAND_NUM_LCP, -1)
    af = np.where(is_cand_word, ids % CAP_NUM_AF, -1)

    masks: List[np.ndarray] = [is_cap, is_lc_cand, is_cand_word]
    for g in range(CAP_NUM_GZ):
        masks.append(gz == g)
        masks.append(is_cap & (gz == g))
    for s in range(CAP_NUM_SH):
        masks.append(sh == s)
    masks.append((sh == 1) | (sh == 3))
    masks.append(lcp == 3)
    masks.append(lcp >= 2)
    masks.append(lcp == 1)
    masks.append(lcp == 0)
    masks.append(is_lc_cand & (lcp <= 1))
    masks.append(is_lc_cand & (lcp == 0))
    for g in range(3, CAP_NUM_GZ):
        masks.append(is_lc_cand & (gz == g) & (lcp >= 2))
    for sid in range(SPECIAL_OFFSET, TOTAL_WORD_TAPE_STATES):
        masks.append(ids == sid)
    for cid in (
        CTX_COMMA_ID, CTX_AMP_ID, CTX_HYPHEN_ID, CTX_POSS_ID, CTX_CONN_FOR_ID,
        CTX_PREP_IN_ID, CTX_PREP_AT_ID, CTX_PREP_TO_FROM_ID, CTX_PREP_BY_WITH_ID,
        CTX_DET_INDEF_ID, CTX_POSS_DEM_ID, CTX_TITLE_ROLE_ID,
        CTX_VERB_LOC_ID, CTX_VERB_ORG_ID, CTX_VERB_PER_ID, CTX_VERB_PROD_ID,
        CTX_ANTI_COMMON_ID,
    ):
        masks.append(ids == cid)
    masks.append(((ids >= CTX_CONN_OF_ID) & (ids <= CTX_CONN_DE_ID)) | (ids == CTX_CONN_FOR_ID))
    masks.append((ids >= CTX_PREP_IN_ID) & (ids <= CTX_PREP_BY_WITH_ID))
    masks.append((ids >= CTX_VERB_LOC_ID) & (ids <= CTX_VERB_PROD_ID))
    for a in range(CAP_NUM_AF):
        masks.append(af == a)
    return masks


def _build_morph_semantic_masks() -> List[np.ndarray]:
    ids = np.arange(MORPH_TOTAL_STATES)
    is_cand = ids > 0
    reg = np.where(is_cand, ids // MORPH_NUM_FINE_AF, -1)
    faf = np.where(is_cand, ids % MORPH_NUM_FINE_AF, -1)
    masks: List[np.ndarray] = [ids == 0]
    for r in range(MORPH_NUM_REGIMES):
        masks.append(reg == r)
    masks.append((reg == 2) | (reg == 3))
    masks.append((reg >= 0) & (reg <= 3))
    masks.append((reg == 4) | (reg == 5))
    for a in (FINE_AF_DEFAULT, FINE_AF_NON_ENT, FINE_AF_VOWELLESS, FINE_AF_SHORT):
        masks.append(faf == a)
    return masks


def _build_bigram_semantic_masks() -> List[np.ndarray]:
    masks = _build_small_masks(16)
    groups = (
        (2, 3, 4, 5, 15),
        (8, 9, 10, 11),
        (7, 12, 13, 14),
        (2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        (2, 8, 12, 14),
        (3, 7, 9, 12, 13),
        (4, 7, 10, 14),
        (5, 11, 13),
    )
    for grp in groups:
        m = np.zeros(16, dtype=bool)
        for v in grp:
            m[v] = True
        masks.append(m)
    return masks


def _build_p1_semantic_masks(p1_spec: Mapping[str, Any]) -> List[np.ndarray]:
    names = p1_spec["state_names"]
    masks: List[np.ndarray] = []
    for cname in CLASSES:
        masks.append(np.array([cname in nm for nm in names], dtype=bool))
        masks.append(np.array([nm.startswith(f"PURE_{cname}_") for nm in names], dtype=bool))
        masks.append(np.array([nm.startswith(f"DOM_{cname}>") or nm.startswith(f"DOMS_{cname}>") or nm == f"MULTI_{cname}" for nm in names], dtype=bool))
    masks.append(np.array([nm == "O_CLEAR" for nm in names], dtype=bool))
    masks.append(np.array([nm.startswith("TIE_") for nm in names], dtype=bool))
    masks.append(np.array([i >= P1_NON_CAND_OFFSET for i in range(P1_TOTAL_STATES)], dtype=bool))
    masks.append(np.array([i < P1_NON_CAND_OFFSET for i in range(P1_TOTAL_STATES)], dtype=bool))
    return masks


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


def _best_vec_split_for_feature(
    x_col: np.ndarray,
    leaf_ids: np.ndarray,
    num_leaves: int,
    g4: np.ndarray,
    h4: np.ndarray,
    K: int,
    semantic_masks: List[np.ndarray],
    *,
    lam: float = 30.0,
    min_leaf_h: float = 15.0,
    reg_cat: float = 40.0,
) -> Tuple[float, np.ndarray]:
    LK = num_leaves * K
    idx = leaf_ids * K + x_col
    G = np.empty((num_leaves, K, 4), dtype=np.float64)
    H = np.empty((num_leaves, K, 4), dtype=np.float64)
    for c in range(4):
        G[:, :, c] = np.bincount(idx, weights=g4[:, c], minlength=LK).reshape(num_leaves, K)
        H[:, :, c] = np.bincount(idx, weights=h4[:, c], minlength=LK).reshape(num_leaves, K)

    G_tot = G.sum(axis=1)
    H_tot = H.sum(axis=1)
    base_score = float(np.sum(np.where(H_tot >= min_leaf_h, (G_tot * G_tot) / (H_tot + lam), 0.0)))

    G_k = G.sum(axis=0)
    H_k = H.sum(axis=0)
    cand_masks: List[np.ndarray] = []

    if K <= 16:
        for c in range(4):
            ts = -G_k[:, c] / (H_k[:, c] + reg_cat)
            order = np.argsort(ts)
            for pos in range(1, K):
                m = np.zeros(K, dtype=bool)
                m[order[pos:]] = True
                cand_masks.append(m)
    else:
        qs = (0.02, 0.05, 0.10, 0.18, 0.28, 0.40, 0.50, 0.62, 0.74, 0.84, 0.90, 0.94, 0.97, 0.985, 0.993)
        orderings = [-G_k[:, c] / (H_k[:, c] + reg_cat) for c in range(4)]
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


def fit_shared_trunk_softmax_ensemble(
    X_cols: Sequence[np.ndarray],
    feat_names: Sequence[str],
    feat_cards: Sequence[int],
    feat_sem_masks: Sequence[List[np.ndarray]],
    y4: np.ndarray,
    sw4: np.ndarray,
    *,
    num_trees: int,
    depth: int = TREE_DEPTH,
    lr: float = 0.60,
    logit_scale: float = 0.125,
    lam: float = 30.0,
    min_leaf_h: float = 15.0,
    reg_cat: float = 40.0,
    init_acc4: Optional[np.ndarray] = None,
    col_dropout_fn: Optional[Any] = None,
    keep_mask: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    N_all = y4.shape[0]
    F = len(X_cols)
    trees: List[Dict[str, Any]] = []
    if N_all == 0:
        acc_empty = np.full((0, 4), ACC_CENTER, dtype=np.int32)
        return trees, acc_empty

    if keep_mask is not None:
        active_idx = np.nonzero(keep_mask)[0].astype(np.int32)
        X_i32 = [c[active_idx].astype(np.int32, copy=False) for c in X_cols]
        y64 = y4[active_idx].astype(np.float64)
        sw64 = sw4[active_idx].astype(np.float64)
        acc = np.full((active_idx.size, 4), ACC_CENTER, dtype=np.int32) if init_acc4 is None else init_acc4[active_idx].astype(np.int32).copy()
    else:
        active_idx = np.arange(N_all, dtype=np.int32)
        X_i32 = [c.astype(np.int32, copy=False) for c in X_cols]
        y64 = y4.astype(np.float64)
        sw64 = sw4.astype(np.float64)
        acc = np.full((N_all, 4), ACC_CENTER, dtype=np.int32) if init_acc4 is None else init_acc4.astype(np.int32).copy()
    N = active_idx.size
    if N == 0:
        return trees, np.full((N_all, 4), ACC_CENTER, dtype=np.int32)

    for t in range(num_trees):
        X_t = col_dropout_fn(t, X_i32, active_idx) if col_dropout_fn is not None else X_i32
        z = (acc - ACC_CENTER).astype(np.float64) * logit_scale
        z_max = np.maximum(0.0, z.max(axis=1, keepdims=True))
        exp_z = np.exp(np.clip(z - z_max, -30.0, 30.0))
        denom = np.exp(-z_max) + exp_z.sum(axis=1, keepdims=True)
        p = exp_z / np.maximum(denom, 1e-12)
        g4 = sw64 * (p - y64)
        h4 = sw64 * np.maximum(p * (1.0 - p), 1e-4)

        leaf_ids = np.zeros(N, dtype=np.int32)
        splits: List[Dict[str, Any]] = []
        for d in range(depth):
            num_l = 1 << d
            best_gain = -1.0
            best_f = 0
            best_mask: Optional[np.ndarray] = None
            for f in range(F):
                gain, mask = _best_vec_split_for_feature(
                    X_t[f], leaf_ids, num_l, g4, h4, feat_cards[f], feat_sem_masks[f],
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
            Gl = np.bincount(leaf_ids, weights=g4[:, c], minlength=num_final)
            Hl = np.bincount(leaf_ids, weights=h4[:, c], minlength=num_final)
            raw_step = np.where(Hl >= min_leaf_h, -Gl / (Hl + lam), 0.0)
            ql = np.clip(np.rint(raw_step * (lr / logit_scale)), LEAF_MIN, LEAF_MAX).astype(np.int32)
            acc[:, c] = np.clip(acc[:, c] + ql[leaf_ids], ACC_MIN, ACC_MAX)
            leaves_out[cname] = [int(v) for v in ql]

        trees.append({"splits": splits, "leaves": leaves_out})

    acc_clean = eval_shared_trunk_softmax_ensemble(trees, X_cols, feat_names, init_acc4=init_acc4)
    return trees, acc_clean


def eval_shared_trunk_softmax_ensemble(
    trees: Sequence[Mapping[str, Any]],
    X_cols: Sequence[np.ndarray],
    feat_names: Sequence[str],
    *,
    init_acc4: Optional[np.ndarray] = None,
) -> np.ndarray:
    N = X_cols[0].shape[0]
    acc = np.full((N, 4), ACC_CENTER, dtype=np.int32) if init_acc4 is None else init_acc4.astype(np.int32).copy()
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


def make_dropout_fn(
    X_wnx_full: List[np.ndarray],
    is_ent_role_full: np.ndarray,
    rng_seed: int,
    *,
    ent_drop_p: float = 0.55,
    stop_drop_p: float = 0.03,
    bg_drop_p: float = 0.55,
    bg_indices: Sequence[int] = (7, 8, 9),
):
    def _drop(tree_idx: int, X_act: List[np.ndarray], active_idx: np.ndarray) -> List[np.ndarray]:
        rng = np.random.default_rng(rng_seed + 1009 * tree_idx)
        n = active_idx.size
        p_vec = np.where(is_ent_role_full[active_idx], ent_drop_p, stop_drop_p)
        u_mask = rng.random(n) < p_vec
        b_mask = rng.random(n) < bg_drop_p
        out: List[np.ndarray] = list(X_act)
        for f in range(7):
            col = X_act[f].copy()
            col[u_mask] = X_wnx_full[f][active_idx][u_mask]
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
    col_dropout_fn: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    N = y.shape[0]
    if N == 0:
        return []
    F = len(X_cols)
    acc = np.full(N, BIO_ACC_CENTER, dtype=np.int32)
    X_i32 = [c.astype(np.int32, copy=False) for c in X_cols]
    y64 = y.astype(np.float64)
    sw64 = sw.astype(np.float64)
    active_idx = np.arange(N, dtype=np.int32)
    trees: List[Dict[str, Any]] = []

    for t in range(num_trees):
        X_t = col_dropout_fn(t, X_i32, active_idx) if col_dropout_fn is not None else X_i32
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
                idx = leaf_ids * K + X_t[f]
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
                        bio_qs = (0.03, 0.08, 0.16, 0.28, 0.42, 0.56, 0.70, 0.82, 0.90, 0.95, 0.98)
                        for cp in sorted({int(np.searchsorted(cdf, q)) for q in bio_qs} | {int(np.searchsorted(ts[order], 0.0))}):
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
            leaf_ids = (leaf_ids << 1) | best_mask[X_t[best_f]].astype(np.int32)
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
    out[weak] = best_c[weak] + 5
    return out


_CRF_CONN_IDS: Set[int] = {
    CTX_HYPHEN_ID, CTX_AMP_ID, CTX_CONN_OF_ID, CTX_CONN_AND_ID,
    CTX_CONN_FOR_ID, CTX_CONN_THE_ID, CTX_CONN_DE_ID, W_ABBR_DOT,
}


def apply_phrase_crf(
    tokens: List[Token],
    tok_p2: np.ndarray,
    crf_cfg: Mapping[str, Any],
) -> np.ndarray:
    out = tok_p2.copy()
    T = len(tokens)

    def _is_strong(i: int) -> bool:
        return 1 <= out[i] <= 4

    def _is_active(i: int) -> bool:
        return 1 <= out[i] <= 8

    if crf_cfg.get("hysteresis_same_class", False):
        for _ in range(2):
            for i in range(T):
                v = int(out[i])
                if not (5 <= v <= 8):
                    continue
                c = v - 4
                if (i > 0 and out[i - 1] == c) or (i + 1 < T and out[i + 1] == c):
                    out[i] = c
                elif i > 1 and tokens[i - 1].w_id in _CRF_CONN_IDS and out[i - 2] == c:
                    out[i] = c
                elif i + 2 < T and tokens[i + 1].w_id in _CRF_CONN_IDS and out[i + 2] == c:
                    out[i] = c

    if crf_cfg.get("org_head_right_override", False):
        for i in range(T):
            if out[i] == 2 and tokens[i].gz == 13:
                for d in (1, 2):
                    if i - d >= 0 and tokens[i - d].is_cand and _is_active(i - d):
                        out[i - d] = 2
                    else:
                        break

    if crf_cfg.get("org_head_of_loc_override", False):
        for i in range(T):
            if out[i] == 2 and tokens[i].gz == 13:
                j = i + 1
                if j + 1 < T and tokens[j].w_id in (CTX_CONN_OF_ID, CTX_CONN_FOR_ID):
                    k = j + 2 if (j + 2 < T and tokens[j].w_id == CTX_CONN_OF_ID and tokens[j + 1].w_id == CTX_CONN_THE_ID) else j + 1
                    for _step in range(2):
                        if k < T and out[k] in (2, 3, 6, 7):
                            out[k] = 2
                            k += 1
                        else:
                            break

    if crf_cfg.get("demonym_org_head_promote", False):
        for i in range(1, T):
            if out[i] == 2 and tokens[i].gz == 13:
                if tokens[i - 1].kind in ("cap", "lc_cand") and tokens[i - 1].gz in (6, 11) and (out[i - 1] == 0 or 5 <= out[i - 1] <= 8):
                    out[i - 1] = 2

    if crf_cfg.get("per_given_surname_override", False):
        for i in range(T - 1):
            if out[i] == 1 and tokens[i].gz == 3 and tokens[i + 1].kind in ("cap", "lc_cand"):
                if out[i + 1] in (3, 5, 7) and tokens[i + 1].gz in (0, 4, 8):
                    out[i + 1] = 1

    if crf_cfg.get("hyphen_harmonize_right_head", False):
        for i in range(1, T - 1):
            if tokens[i].w_id == CTX_HYPHEN_ID and tokens[i - 1].is_cand and tokens[i + 1].is_cand:
                if _is_active(i - 1) and _is_strong(i + 1):
                    out[i - 1] = out[i + 1]
                elif _is_strong(i - 1) and 5 <= out[i + 1] <= 8:
                    out[i + 1] = out[i - 1]

    return np.where((out >= 5) & (out <= 8), 0, out).astype(np.int32)


def _is_prod_tail_num(text: str) -> bool:
    if re.fullmatch(r"\d{4}", text):
        yr = int(text)
        if 1900 <= yr <= 2099:
            return False
    return bool(re.fullmatch(r"\d+(?:\.\d+)?[A-Za-z]{0,3}", text))


def decode_sentence(
    tokens: List[Token],
    tok_cls: np.ndarray,
    split_before: Optional[Set[int]] = None,
    crf_cfg: Optional[Mapping[str, Any]] = None,
    text: Optional[str] = None,
) -> List[Tuple[int, int, str]]:
    if split_before is None:
        split_before = set()
    if crf_cfg is None:
        crf_cfg = {}

    def _is_space_gap(a: int, b: int) -> bool:
        return text is None or (a < b and all(ch == " " for ch in text[a:b]))

    def _is_opt_space_gap(a: int, b: int) -> bool:
        return text is None or (a <= b and all(ch == " " for ch in text[a:b]))

    b_of_the = bool(crf_cfg.get("bridge_of_the", False))
    b_for_org = bool(crf_cfg.get("bridge_for_org", False))
    b_and_org = bool(crf_cfg.get("bridge_and_org", False))
    b_poss_org = bool(crf_cfg.get("bridge_poss_org", False))

    bridge_map: Dict[str, Set[int]] = {
        "ORG": {CTX_AMP_ID, CTX_HYPHEN_ID, CTX_CONN_OF_ID, CTX_CONN_DE_ID},
        "LOC": {CTX_HYPHEN_ID, CTX_CONN_OF_ID, CTX_CONN_DE_ID},
        "PER": {CTX_HYPHEN_ID, CTX_CONN_DE_ID},
        "PROD": {CTX_HYPHEN_ID},
    }
    if b_for_org:
        bridge_map["ORG"].add(CTX_CONN_FOR_ID)
    if b_and_org:
        bridge_map["ORG"].add(CTX_CONN_AND_ID)
    if b_poss_org:
        bridge_map["ORG"].add(CTX_POSS_ID)

    T = len(tokens)
    spans: List[Tuple[int, int, str]] = []
    i = 0
    while i < T:
        cid = int(tok_cls[i])
        if cid == 0 or not tokens[i].is_cand:
            i += 1
            continue
        label = CLASSES[cid - 1]
        conn_set = bridge_map.get(label, set())
        s_start, s_end = tokens[i].start, tokens[i].end
        j = i + 1
        while j < T:
            if tokens[j].is_cand and int(tok_cls[j]) == cid:
                if j in split_before or not _is_space_gap(s_end, tokens[j].start):
                    break
                s_end = tokens[j].end
                j += 1
                continue
            if (
                j + 1 < T
                and tokens[j].w_id == W_ABBR_DOT
                and tokens[j - 1].lower not in ABBR_DOT_TRAILING_ORG
                and tokens[j + 1].is_cand
                and int(tok_cls[j + 1]) == cid
                and (j + 1) not in split_before
                and (text is None or s_end == tokens[j].start)
                and _is_space_gap(tokens[j].end, tokens[j + 1].start)
            ):
                s_end = tokens[j + 1].end
                j += 2
                continue
            if (
                b_of_the
                and label in ("ORG", "LOC")
                and j + 2 < T
                and tokens[j].w_id == CTX_CONN_OF_ID
                and tokens[j + 1].w_id == CTX_CONN_THE_ID
                and tokens[j + 2].is_cand
                and int(tok_cls[j + 2]) == cid
                and (j + 2) not in split_before
                and _is_space_gap(s_end, tokens[j].start)
                and _is_space_gap(tokens[j].end, tokens[j + 1].start)
                and _is_space_gap(tokens[j + 1].end, tokens[j + 2].start)
            ):
                s_end = tokens[j + 2].end
                j += 3
                continue
            if (
                j + 1 < T
                and tokens[j].w_id in conn_set
                and tokens[j + 1].is_cand
                and int(tok_cls[j + 1]) == cid
                and (j + 1) not in split_before
                and (
                    (tokens[j].w_id in (CTX_HYPHEN_ID, CTX_AMP_ID) and _is_opt_space_gap(s_end, tokens[j].start) and _is_opt_space_gap(tokens[j].end, tokens[j + 1].start))
                    or (tokens[j].w_id == CTX_POSS_ID and (text is None or s_end == tokens[j].start) and _is_opt_space_gap(tokens[j].end, tokens[j + 1].start))
                    or (tokens[j].w_id not in (CTX_HYPHEN_ID, CTX_AMP_ID, CTX_POSS_ID) and _is_space_gap(s_end, tokens[j].start) and _is_space_gap(tokens[j].end, tokens[j + 1].start))
                )
            ):
                s_end = tokens[j + 1].end
                j += 2
                continue
            if label == "PROD":
                if (
                    j + 1 < T
                    and tokens[j].w_id == W_NUM
                    and tokens[j + 1].is_cand
                    and int(tok_cls[j + 1]) == cid
                    and _is_space_gap(s_end, tokens[j].start)
                    and _is_space_gap(tokens[j].end, tokens[j + 1].start)
                ):
                    s_end = tokens[j + 1].end
                    j += 2
                    continue
                if (
                    j + 1 < T
                    and tokens[j].w_id == CTX_HYPHEN_ID
                    and tokens[j + 1].w_id == W_NUM
                    and _is_prod_tail_num(tokens[j + 1].text)
                    and _is_opt_space_gap(s_end, tokens[j].start)
                    and _is_opt_space_gap(tokens[j].end, tokens[j + 1].start)
                ):
                    s_end = tokens[j + 1].end
                    j += 2
                    if j < T and tokens[j].is_cand and int(tok_cls[j]) == cid:
                        continue
                    break
                if tokens[j].w_id == W_NUM and _is_prod_tail_num(tokens[j].text) and _is_space_gap(s_end, tokens[j].start):
                    s_end = tokens[j].end
                    j += 1
                    break
            if (
                label == "LOC"
                and tokens[j - 1].gz == 14
                and tokens[j].w_id == W_NUM
                and len(tokens[j].text) <= 3
                and tokens[j].text.isdigit()
                and _is_space_gap(s_end, tokens[j].start)
            ):
                s_end = tokens[j].end
                j += 1
                continue
            if (
                label == "ORG"
                and tokens[j].w_id == W_ABBR_DOT
                and tokens[j - 1].lower in ABBR_DOT_TRAILING_ORG
                and (text is None or s_end == tokens[j].start)
            ):
                s_end = tokens[j].end
                j += 1
                break
            break
        spans.append((s_start, s_end, label))
        i = j
    return spans


SANDWICH_FEAT_NAMES = ["w-1", "w0", "w+1", "bg0", "bg+1", "mf0", "p1_0", "p2-1"]
BIO_SPLIT_FEAT_NAMES = ["w-2", "w-1", "w0", "w+1", "bg0", "mf0", "p2-1", "p2_0", "p2+1"]


def build_sandwich_dataset(
    corpus: EncodedCorpus,
    p1_cand_ids: np.ndarray,
    sent_p2_cls: Sequence[np.ndarray],
    *,
    is_train: bool,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, List[Tuple[int, int, int]]]:
    S = len(corpus.rows)
    sent_p1: List[np.ndarray] = [
        np.array([w_id_to_p1_non_cand(t.w_id) for t in corpus.tokens_list[si]], dtype=np.int8)
        for si in range(S)
    ]
    sent_cidx: List[np.ndarray] = [np.full(len(corpus.tokens_list[si]), -1, dtype=np.int32) for si in range(S)]
    for idx in range(len(corpus.cand_sent_idx)):
        si = int(corpus.cand_sent_idx[idx])
        ti = int(corpus.cand_tok_idx[idx])
        sent_p1[si][ti] = p1_cand_ids[idx]
        sent_cidx[si][ti] = idx

    cols: List[List[int]] = [[] for _ in range(8)]
    ys, sws = [], []
    refs: List[Tuple[int, int, int]] = []

    for si in range(S):
        toks = corpus.tokens_list[si]
        edges = corpus.bg_edges_list[si]
        p1 = sent_p1[si]
        p2 = sent_p2_cls[si]
        cidx = sent_cidx[si]
        T = len(toks)
        for ti in range(1, T - 1):
            if not toks[ti].is_cand or int(p2[ti]) != 0:
                continue
            cl, cr = int(p2[ti - 1]), int(p2[ti + 1])
            if cl <= 0 or cl != cr:
                continue
            if is_train:
                ci_m, ci_l, ci_r = int(cidx[ti]), int(cidx[ti - 1]), int(cidx[ti + 1])
                if ci_l < 0 or ci_r < 0:
                    continue
                c0 = cl - 1
                gl = int(corpus.gold_span_id[ci_l, c0])
                gr = int(corpus.gold_span_id[ci_r, c0])
                gm = int(corpus.gold_span_id[ci_m, c0])
                y_val = 1.0 if (gl >= 0 and gl == gr and gm == gl) else 0.0
                w_val = 2.0 if y_val > 0.5 else 1.0
            else:
                y_val, w_val = 0.0, 1.0
            cols[0].append(toks[ti - 1].w_id)
            cols[1].append(toks[ti].w_id)
            cols[2].append(toks[ti + 1].w_id)
            cols[3].append(int(edges[ti]))
            cols[4].append(int(edges[ti + 1]))
            cols[5].append(toks[ti].mf_id)
            cols[6].append(int(p1[ti]))
            cols[7].append(cl)
            ys.append(y_val)
            sws.append(w_val)
            refs.append((si, ti, cl))

    dtypes = (np.int16, np.int16, np.int16, np.int8, np.int8, np.int16, np.int8, np.int8)
    X_cols = [np.asarray(cols[i], dtype=dtypes[i]) for i in range(8)]
    return X_cols, np.asarray(ys, dtype=np.float32), np.asarray(sws, dtype=np.float32), refs


def build_bio_split_dataset(
    corpus: EncodedCorpus,
    sent_p2_cls: Sequence[np.ndarray],
    *,
    include_gold_pairs: bool = False,
    synth_b_pairs: int = 0,
    bigram_xf: Optional[BigramXorBloomierFilter] = None,
    rng_seed: int = 20261229,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    S = len(corpus.rows)
    sent_cidx: List[np.ndarray] = [np.full(len(corpus.tokens_list[si]), -1, dtype=np.int32) for si in range(S)]
    for idx in range(len(corpus.cand_sent_idx)):
        sent_cidx[int(corpus.cand_sent_idx[idx])][int(corpus.cand_tok_idx[idx])] = idx

    cols: List[List[int]] = [[] for _ in range(9)]
    ys, sws = [], []
    refs: List[Tuple[int, int]] = []
    spans_by_cls: List[List[Tuple[int, int, int]]] = [[] for _ in range(NUM_CLASSES)]

    for si in range(S):
        toks = corpus.tokens_list[si]
        edges = corpus.bg_edges_list[si]
        p2 = sent_p2_cls[si]
        cidx = sent_cidx[si]
        T = len(toks)
        if synth_b_pairs > 0:
            seen_sp: Dict[Tuple[int, int], List[int]] = defaultdict(list)
            for ti in range(T):
                if not toks[ti].is_cand:
                    continue
                yg = corpus.y_gold[int(cidx[ti])]
                if yg.max() > 0.5:
                    c0 = int(np.argmax(yg))
                    sid = int(corpus.gold_span_id[int(cidx[ti]), c0])
                    if sid >= 0:
                        seen_sp[(c0, sid)].append(ti)
            for (c0, _), tis in seen_sp.items():
                if tis and tis[-1] - tis[0] + 1 == len(tis) and len(tis) <= 3:
                    spans_by_cls[c0].append((si, tis[0], tis[-1]))

        for cur_ti in range(1, T):
            prev_ti = cur_ti - 1
            if not (toks[prev_ti].is_cand and toks[cur_ti].is_cand):
                continue
            ci_p, ci_c = int(cidx[prev_ti]), int(cidx[cur_ti])
            if include_gold_pairs:
                gp, gc = corpus.y_gold[ci_p], corpus.y_gold[ci_c]
                if not (gp.max() > 0.5 and gc.max() > 0.5):
                    continue
                cp_g, cc_g = int(np.argmax(gp)), int(np.argmax(gc))
                if cp_g != cc_g:
                    continue
                gp_id = int(corpus.gold_span_id[ci_p, cc_g])
                gc_id = int(corpus.gold_span_id[ci_c, cc_g])
                if gp_id < 0 or gc_id < 0:
                    continue
                yb = 0.0 if gp_id == gc_id else 1.0
                sd_val = float(corpus.split_delta[ci_c, cc_g])
                pt_b = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, sd_val / 2.0))))
                y_val = 0.80 * yb + 0.20 * pt_b
                w_val = 4.0 if yb > 0.5 else 1.0
                pc_f = cc_f = cc_g + 1
            else:
                pc_f, cc_f = int(p2[prev_ti]), int(p2[cur_ti])
                if not (cc_f > 0 and pc_f == cc_f):
                    continue
                y_val, w_val = 0.0, 1.0

            cols[0].append(toks[cur_ti - 2].w_id if cur_ti >= 2 else W_BOS)
            cols[1].append(toks[prev_ti].w_id)
            cols[2].append(toks[cur_ti].w_id)
            cols[3].append(toks[cur_ti + 1].w_id if cur_ti + 1 < T else W_BOS)
            cols[4].append(int(edges[cur_ti]))
            cols[5].append(toks[cur_ti].mf_id)
            cols[6].append(pc_f)
            cols[7].append(cc_f)
            cols[8].append(int(p2[cur_ti + 1]) if cur_ti + 1 < T else 0)
            ys.append(y_val)
            sws.append(w_val)
            refs.append((si, cur_ti))

    if include_gold_pairs and synth_b_pairs > 0:
        rng = np.random.default_rng(rng_seed)
        per_cls = max(1, synth_b_pairs // NUM_CLASSES)
        for c0 in range(NUM_CLASSES):
            pool = spans_by_cls[c0]
            if len(pool) < 4:
                continue
            for _ in range(per_cls):
                ia, ib = int(rng.integers(0, len(pool))), int(rng.integers(0, len(pool)))
                if ia == ib:
                    continue
                sa, af, al = pool[ia]
                sb, bf_, bl = pool[ib]
                ta, tb = corpus.tokens_list[sa], corpus.tokens_list[sb]
                tl, tr = ta[al], tb[bf_]
                if tl.lower and tl.lower == tr.lower:
                    continue
                wm2 = ta[al - 1].w_id if al > af else (ta[af - 1].w_id if af > 0 else W_BOS)
                wp1 = tb[bf_ + 1].w_id if bl > bf_ else (tb[bl + 1].w_id if bl + 1 < len(tb) else W_BOS)
                p2p1 = (c0 + 1) if bl > bf_ else (int(sent_p2_cls[sb][bl + 1]) if bl + 1 < len(tb) else 0)
                bg_v = int(bigram_xf.query(tl.lower, tr.lower)) if (bigram_xf and _is_bigram_word(tl) and _is_bigram_word(tr)) else 0
                cols[0].append(wm2)
                cols[1].append(tl.w_id)
                cols[2].append(tr.w_id)
                cols[3].append(wp1)
                cols[4].append(bg_v)
                cols[5].append(tr.mf_id)
                cols[6].append(c0 + 1)
                cols[7].append(c0 + 1)
                cols[8].append(p2p1)
                ys.append(1.0)
                sws.append(2.5)
                refs.append((-1, -1))

    dtypes = (np.int16, np.int16, np.int16, np.int16, np.int8, np.int16, np.int8, np.int8, np.int8)
    X_cols = [np.asarray(cols[i], dtype=dtypes[i]) for i in range(9)]
    return X_cols, np.asarray(ys, dtype=np.float32), np.asarray(sws, dtype=np.float32), refs


def scatter_cand_to_sent(corpus: EncodedCorpus, cand_vals: np.ndarray) -> List[np.ndarray]:
    out = [np.zeros(len(corpus.tokens_list[si]), dtype=np.int32) for si in range(len(corpus.rows))]
    for idx in range(len(corpus.cand_sent_idx)):
        out[int(corpus.cand_sent_idx[idx])][int(corpus.cand_tok_idx[idx])] = int(cand_vals[idx])
    return out


def eval_sent_cls(
    corpus: EncodedCorpus,
    sent_cls: Sequence[np.ndarray],
    split_before_by_sent: Optional[Dict[int, Set[int]]] = None,
    *,
    crf_cfg: Optional[Mapping[str, Any]] = None,
    source_filter: Optional[str] = None,
    only_seen_mode: Optional[str] = None,
) -> Dict[str, Any]:
    sent_seen: Optional[List[np.ndarray]] = None
    if only_seen_mode is not None:
        sent_seen = [np.zeros(len(corpus.tokens_list[si]), dtype=bool) for si in range(len(corpus.rows))]
        for idx in range(len(corpus.cand_sent_idx)):
            sent_seen[int(corpus.cand_sent_idx[idx])][int(corpus.cand_tok_idx[idx])] = bool(corpus.is_seen_uni[idx])

    tp, fp, fn = Counter(), Counter(), Counter()
    active_cls: Set[str] = set()
    for si, row in enumerate(corpus.rows):
        if source_filter is not None and row["source"] != source_filter:
            continue
        ec = set(row["eval_classes"])
        active_cls |= ec
        toks = corpus.tokens_list[si]
        sb = split_before_by_sent.get(si) if split_before_by_sent else None
        pred_raw = decode_sentence(toks, sent_cls[si], sb, crf_cfg=crf_cfg, text=row["text"])
        gold_set = {(int(sp["start"]), int(sp["end"]), sp["label"]) for sp in row["gold_spans"] if sp["label"] in ec}
        pred_set = {sp for sp in pred_raw if sp[2] in ec}
        if only_seen_mode is not None and sent_seen is not None:
            def _keep(s0: int, e0: int) -> bool:
                cs = [sent_seen[si][ti] for ti, t in enumerate(toks) if t.is_cand and t.start < e0 and t.end > s0]
                return bool(cs) and (all(cs) if only_seen_mode == "seen" else not any(cs))
            gold_set = {sp for sp in gold_set if _keep(sp[0], sp[1])}
            pred_set = {sp for sp in pred_set if _keep(sp[0], sp[1])}
        for sp in gold_set & pred_set:
            tp[sp[2]] += 1
        for sp in pred_set - gold_set:
            fp[sp[2]] += 1
        for sp in gold_set - pred_set:
            fn[sp[2]] += 1

    per_class: Dict[str, Dict[str, float]] = {}
    f1s = []
    tot_tp = tot_fp = tot_fn = 0
    for cn in CLASSES:
        if cn not in active_cls:
            continue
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


def predict_texts(
    texts: Sequence[str],
    model: Mapping[str, Any],
    *,
    unigram_xf: Optional[XorBloomierFilter] = None,
    bigram_xf: Optional[BigramXorBloomierFilter] = None,
    zero_xor: bool = False,
) -> List[List[Tuple[int, int, str, str]]]:
    if unigram_xf is None and not zero_xor:
        unigram_xf = XorBloomierFilter.from_dict(model["unigram_xor"])
    if bigram_xf is None and not zero_xor:
        bigram_xf = BigramXorBloomierFilter.from_dict(model["bigram_xor"])
    coarse_af = _prepare_affix_rules(model["affix_rules"])
    fine_af = _prepare_affix_rules(model["morph_tape"]["fine_affix_rules"])
    ctx_map = model["context_triggers"]["word_to_id"]
    p1_spec = model["p1_spec"]
    p1_fn = model["pass1_trees"]["feature_names"]
    p2_fn = model["pass2_trees"]["feature_names"]
    th_map = model["thresholds"]
    t_high = [int(th_map[c]) for c in CLASSES]
    hyst_gap = int(model["crf"]["hyst_gap"])
    crf_cfg = model["crf"]
    sw_cfg = model["bio_sandwich"]
    bio_cfg = model["bio"]

    p1_bos = int(p1_spec["non_cand_map"]["BOS"])
    results: List[List[Tuple[int, int, str, str]]] = []
    for text in texts:
        toks = segment_text_raw(text)
        encode_tokens(toks, unigram_xf, coarse_af, fine_af, ctx_map, zero_xor=zero_xor)
        edges = _compute_bg_edges(toks, None if zero_xor else bigram_xf)
        T = len(toks)
        cands = [ti for ti in range(T) if toks[ti].is_cand]
        if not cands:
            results.append([])
            continue
        wids = [t.w_id for t in toks]
        mfids = [t.mf_id for t in toks]
        Xw = np.array([[wids[ti + o] if 0 <= ti + o < T else W_BOS for o in WINDOW_OFFSETS] for ti in cands], dtype=np.int16)
        Xbg = np.array([[int(edges[ti + o]) if 0 <= ti + o < T else 0 for o in BIGRAM_OFFSETS] for ti in cands], dtype=np.int8)
        Xmf = np.array([[mfids[ti + o] if 0 <= ti + o < T else 0 for o in MORPH_OFFSETS] for ti in cands], dtype=np.int16)
        p1_cols = [Xw[:, j] for j in range(7)] + [Xbg[:, j] for j in range(3)] + [Xmf[:, j] for j in range(3)]
        p1_sc = eval_shared_trunk_softmax_ensemble(model["pass1_trees"]["trees"], p1_cols, p1_fn)
        p1_cids = compute_p1_bins_and_ids(p1_sc, p1_spec)
        sp1 = np.array([w_id_to_p1_non_cand(t.w_id) for t in toks], dtype=np.int8)
        for ci, ti in enumerate(cands):
            sp1[ti] = p1_cids[ci]
        Xp1 = np.array([[int(sp1[ti + o]) if 0 <= ti + o < T else p1_bos for o in P2_P1_OFFSETS] for ti in cands], dtype=np.int8)
        p2_sc = eval_shared_trunk_softmax_ensemble(model["pass2_trees"]["trees"], p1_cols + [Xp1[:, j] for j in range(6)], p2_fn, init_acc4=p1_sc)
        cand_p2 = margin_tournament_hysteresis(p2_sc, t_high, hyst_gap)
        tok_p2 = np.zeros(T, dtype=np.int32)
        for ci, ti in enumerate(cands):
            tok_p2[ti] = cand_p2[ci]
        tok_cls = apply_phrase_crf(toks, tok_p2, crf_cfg)

        if sw_cfg.get("enabled") and sw_cfg["trees"]:
            cols: List[List[int]] = [[] for _ in range(8)]
            srefs = []
            for ti in range(1, T - 1):
                if toks[ti].is_cand and tok_cls[ti] == 0 and tok_cls[ti - 1] > 0 and tok_cls[ti - 1] == tok_cls[ti + 1]:
                    cols[0].append(toks[ti - 1].w_id)
                    cols[1].append(toks[ti].w_id)
                    cols[2].append(toks[ti + 1].w_id)
                    cols[3].append(int(edges[ti]))
                    cols[4].append(int(edges[ti + 1]))
                    cols[5].append(toks[ti].mf_id)
                    cols[6].append(int(sp1[ti]))
                    cols[7].append(int(tok_cls[ti - 1]))
                    srefs.append((ti, int(tok_cls[ti - 1])))
            if srefs:
                sc_sw = eval_scalar_odt_ensemble(
                    sw_cfg["trees"], [np.asarray(c, dtype=np.int32) for c in cols], sw_cfg["features"]
                )
                for (ti, cl), sc in zip(srefs, sc_sw):
                    if int(sc) >= int(sw_cfg["thr"]):
                        tok_cls[ti] = cl

        split_before: Set[int] = set()
        if bio_cfg["trees"]:
            bcols: List[List[int]] = [[] for _ in range(9)]
            brefs = []
            for cur_ti in range(1, T):
                if toks[cur_ti - 1].is_cand and toks[cur_ti].is_cand and tok_cls[cur_ti] > 0 and tok_cls[cur_ti - 1] == tok_cls[cur_ti]:
                    bcols[0].append(toks[cur_ti - 2].w_id if cur_ti >= 2 else W_BOS)
                    bcols[1].append(toks[cur_ti - 1].w_id)
                    bcols[2].append(toks[cur_ti].w_id)
                    bcols[3].append(toks[cur_ti + 1].w_id if cur_ti + 1 < T else W_BOS)
                    bcols[4].append(int(edges[cur_ti]))
                    bcols[5].append(toks[cur_ti].mf_id)
                    bcols[6].append(int(tok_cls[cur_ti - 1]))
                    bcols[7].append(int(tok_cls[cur_ti]))
                    bcols[8].append(int(tok_cls[cur_ti + 1]) if cur_ti + 1 < T else 0)
                    brefs.append(cur_ti)
            if brefs:
                sc_b = eval_scalar_odt_ensemble(
                    bio_cfg["trees"], [np.asarray(c, dtype=np.int32) for c in bcols], bio_cfg["features"]
                )
                for ti, sc in zip(brefs, sc_b):
                    if int(sc) >= int(bio_cfg["split_thr"]):
                        split_before.add(ti)

        raw = decode_sentence(toks, tok_cls, split_before, crf_cfg=crf_cfg, text=text)
        results.append([(s, e, lbl, text[s:e]) for s, e, lbl in raw])
    return results


def make_no_xor_model(model: Dict[str, Any]) -> Dict[str, Any]:
    clone = json.loads(json.dumps(model))
    for k in ("lut1", "lut2", "lut3"):
        clone["unigram_xor"][k] = [0] * len(clone["unigram_xor"][k])
        clone["bigram_xor"][k] = [0] * len(clone["bigram_xor"][k])
    return clone


def _write_json_auto(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
    else:
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)


def calibrate_thresholds(
    dev_corpus: EncodedCorpus,
    dev_scores: np.ndarray,
    *,
    dev_lower_corpus: Optional[EncodedCorpus] = None,
    dev_lower_scores: Optional[np.ndarray] = None,
    lower_weight: float = 0.35,
    init_th: Optional[Sequence[int]] = None,
    trap_scores: Optional[Sequence[np.ndarray]] = None,
    trap_penalty: float = 0.015,
) -> List[int]:
    th = list(init_th) if init_th is not None else [64, 64, 64, 64]
    for _ in range(3):
        improved = False
        for c in range(NUM_CLASSES):
            best_t = th[c]
            best_sc = -1e9
            for t_val in range(54, 86):
                cand = list(th)
                cand[c] = t_val
                p2 = margin_tournament_hysteresis(dev_scores, cand, 0)
                sent_cls = scatter_cand_to_sent(dev_corpus, np.where(p2 > 4, p2 - 4, p2))
                res = eval_sent_cls(dev_corpus, sent_cls)
                sc = 0.75 * res["micro_F1"] + 0.25 * res["macro_F1"]
                if dev_lower_corpus is not None and dev_lower_scores is not None:
                    p2l = margin_tournament_hysteresis(dev_lower_scores, cand, 0)
                    sent_clsl = scatter_cand_to_sent(dev_lower_corpus, np.where(p2l > 4, p2l - 4, p2l))
                    resl = eval_sent_cls(dev_lower_corpus, sent_clsl)
                    sc += lower_weight * (0.75 * resl["micro_F1"] + 0.25 * resl["macro_F1"])
                if trap_scores:
                    tfps = sum(
                        1 for ts in trap_scores
                        if ts.shape[0] > 0 and bool((margin_tournament_hysteresis(ts, cand, 0) > 0).any())
                    )
                    sc -= trap_penalty * tfps
                sc += 0.00005 * min(t_val, 68)
                if sc > best_sc:
                    best_sc, best_t = sc, t_val
            if best_t != th[c]:
                th[c] = best_t
                improved = True
        if not improved:
            break
    return th


def _build_balanced_fit_mask(corp: EncodedCorpus, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    w0 = corp.X_w[:, 3]
    mf0 = corp.X_mf[:, 1]
    is_lc = (w0 >= LC_CAND_OFFSET) & (w0 < CTX_OFFSET)
    lcp0 = np.where(is_lc, ((w0 - LC_CAND_OFFSET) // CAP_NUM_AF) % LC_CAND_NUM_LCP, -1)
    is_rg5 = mf0 >= (5 * MORPH_NUM_FINE_AF)
    is_pos = (corp.y_gold.max(axis=1) > 0.5) | (corp.y_kd.max(axis=1) > 0.10)
    trivial = is_lc & is_rg5 & (lcp0 == 0) & (~is_pos)
    rng = np.random.default_rng(seed)
    keep = (~trivial) | (rng.random(w0.shape[0]) < 0.25)
    sw_adj = corp.sample_w.copy()
    sw_adj[trivial & keep] *= 2.5
    return keep, sw_adj


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill GlimpseSans NER model.")
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--teacher-train", type=Path, default=TEACHER_TRAIN_PATH)
    parser.add_argument("--affix-stats", type=Path, default=AFFIX_STATS_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--dev", type=Path, default=DEV_PATH)
    parser.add_argument("--teacher-dev", type=Path, default=TEACHER_DEV_PATH)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-dev-rows", type=int, default=None)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--p1-trees", type=int, default=P1_NUM_TREES)
    parser.add_argument("--p2-trees", type=int, default=P2_NUM_TREES)
    parser.add_argument("--sandwich-trees", type=int, default=BIO_SANDWICH_TREES)
    parser.add_argument("--bio-trees", type=int, default=BIO_SPLIT_TREES)
    parser.add_argument("--synth-b-pairs", type=int, default=16000)
    parser.add_argument("--logit-scale", type=float, default=0.125)
    parser.add_argument("--alpha-kd", type=float, default=0.30)
    parser.add_argument("--prod-kd-weight", type=float, default=0.25)
    parser.add_argument("--ent-drop-p", type=float, default=0.55)
    parser.add_argument("--bg-drop-p", type=float, default=0.55)
    parser.add_argument("--stop-drop-p", type=float, default=0.03)
    parser.add_argument("--lam", type=float, default=30.0)
    parser.add_argument("--min-leaf-h", type=float, default=15.0)
    parser.add_argument("--reg-cat", type=float, default=40.0)
    parser.add_argument("--max-uni-keys", type=int, default=96000)
    parser.add_argument("--max-bi-pairs", type=int, default=90000)
    parser.add_argument("--full-lc-frac", type=float, default=0.25)
    parser.add_argument("--partial-lc-frac", type=float, default=0.10)
    parser.add_argument("--lc-weight", type=float, default=0.65)
    parser.add_argument("--out", type=Path, default=OUT_MODEL_PATH)
    parser.add_argument("--out-blindfold", type=Path, default=None)
    args = parser.parse_args()

    t0_all = time.perf_counter()
    print("[0/9] Verifying quarantine manifest...")
    manifest = verify_manifest(args.manifest)
    print(f"      zero_leakage_verified=True, wnut17_train_val_used=False, overlaps={manifest['overlap_counts']}")

    print(f"[1/9] Loading train ({args.train.name}) + teacher ({args.teacher_train.name}) + dev...")
    t0 = time.perf_counter()
    base_train_rows, teacher_by_sha = load_train_and_teacher(args.train, args.teacher_train, max_rows=args.max_train_rows)
    dev_rows, dev_teacher_by_sha = load_train_and_teacher(args.dev, args.teacher_dev, max_rows=args.max_dev_rows)
    dev_lower_rows = _make_lowercase_rows(dev_rows)
    train_rows = _augment_case_dropout_rows(
        base_train_rows,
        full_lc_frac=args.full_lc_frac,
        partial_lc_frac=args.partial_lc_frac,
        lc_weight=args.lc_weight,
    )
    print(
        f"      base_train={len(base_train_rows)} -> aug_train={len(train_rows)} "
        f"(kd_matched={len(teacher_by_sha)}), dev={len(dev_rows)} ({time.perf_counter()-t0:.2f}s)"
    )

    print(f"[2/9] Building coarse 16-cluster and fine 64-cluster affix rules ({args.affix_stats.name})...")
    t0 = time.perf_counter()
    coarse_raw, fine_raw = build_coarse_and_fine_affix_rules(args.affix_stats)
    coarse_af = _prepare_affix_rules(coarse_raw)
    fine_af = _prepare_affix_rules(fine_raw)
    print(f"      coarse={len(coarse_raw['suffixes'])}s/{len(coarse_raw['prefixes'])}p fine={len(fine_raw['suffixes'])}s/{len(fine_raw['prefixes'])}p dims={fine_raw['prob_dims']} ({time.perf_counter()-t0:.2f}s)")

    print("[3/9] Tokenizing cased corpus & building 15-bit Dual-Purity XOR gazetteers...")
    t0 = time.perf_counter()
    raw_base_toks = [segment_text_raw(r["text"]) for r in base_train_rows]
    word_any_total, word_any_ent = _collect_word_ent_stats(base_train_rows, raw_base_toks)
    unigram_xf, _, uni_stats = build_unigram_xor(
        base_train_rows, teacher_by_sha, raw_base_toks, max_keys=args.max_uni_keys, min_doc_freq=2, measure_oov=True,
    )
    bigram_xf, _, pure_bg_words, bi_stats = build_bigram_xor(
        base_train_rows, raw_base_toks, unigram_xf, max_pairs=args.max_bi_pairs, min_doc_freq=2, max_hub_degree=BIGRAM_MAX_HUB_DEGREE, measure_oov=True,
    )
    print(f"      unigram={uni_stats['num_keys']}/{uni_stats['total_slots']} lcp={uni_stats['lcp_counts']} vetoed_stops={uni_stats['vetoed_stops_count']} oov_fp={uni_stats['oov_fp_rate']*100:.3f}%")
    print(f"      bigram={bi_stats['num_keys']} hub_drop={bi_stats['dropped_hub']} cyc_drop={bi_stats['dropped_cycle']} pure_bg_words={bi_stats['pure_bg_words_count']} oov_fp={bi_stats['oov_fp_rate']*100:.3f}% ({time.perf_counter()-t0:.2f}s)")

    print("[4/9] Building 2-hop grammatical context triggers & bigram-safe stopword firewall...")
    t0 = time.perf_counter()
    ctx_triggers = build_context_triggers(
        base_train_rows, raw_base_toks, pure_bg_words, word_any_total, word_any_ent,
        firewall_max_words=950, target_learned_vocab=1200,
    )
    ctx_map = ctx_triggers["word_to_id"]
    print(f"      ctx_words={len(ctx_map)} (firewall={ctx_triggers['firewall_count']}, learned_buckets={CTX_NUM_LEARNED_BUCKETS}) ({time.perf_counter()-t0:.2f}s)")

    print("[5/9] Encoding augmented train, dev cased, and dev lower corpora...")
    t0 = time.perf_counter()
    train_corp = encode_corpus(
        train_rows, teacher_by_sha, unigram_xf, bigram_xf, coarse_af, fine_af, ctx_map,
        alpha_kd=args.alpha_kd, prod_kd_weight=args.prod_kd_weight, n_folds=args.n_folds,
    )
    dev_corp = encode_corpus(
        dev_rows, dev_teacher_by_sha, unigram_xf, bigram_xf, coarse_af, fine_af, ctx_map,
        alpha_kd=args.alpha_kd, prod_kd_weight=args.prod_kd_weight, n_folds=args.n_folds,
    )
    dev_lower_corp = encode_corpus(
        dev_lower_rows, {}, unigram_xf, bigram_xf, coarse_af, fine_af, ctx_map,
        alpha_kd=args.alpha_kd, prod_kd_weight=args.prod_kd_weight, n_folds=args.n_folds,
    )
    N_tr, N_dv, N_dvl = train_corp.X_w.shape[0], dev_corp.X_w.shape[0], dev_lower_corp.X_w.shape[0]
    print(f"      candidates: train={N_tr} (seen={train_corp.is_seen_uni.sum()}), dev={N_dv}, dev_lower={N_dvl} ({time.perf_counter()-t0:.2f}s)")

    word_masks = _build_word_semantic_masks()
    morph_masks = _build_morph_semantic_masks()
    bg_masks = _build_bigram_semantic_masks()
    p2cls_masks = _build_small_masks(5)

    p1_feat_names = [
        "w-3", "w-2", "w-1", "w0", "w+1", "w+2", "w+3",
        "bg-1", "bg0", "bg+1", "mf-1", "mf0", "mf+1",
    ]
    p1_cards = [TOTAL_WORD_TAPE_STATES] * 7 + [16] * 3 + [MORPH_TOTAL_STATES] * 3
    p1_masks = [word_masks] * 7 + [bg_masks] * 3 + [morph_masks] * 3

    p1_tr_cols = [train_corp.X_w[:, j] for j in range(7)] + [train_corp.X_bg[:, j] for j in range(3)] + [train_corp.X_mf[:, j] for j in range(3)]
    p1_wnx_tr = [train_corp.X_w_noxor[:, j] for j in range(7)]
    is_ent_tr = _extract_gz_col(train_corp.X_w[:, 3]) >= 3
    p1_dv_cols = [dev_corp.X_w[:, j] for j in range(7)] + [dev_corp.X_bg[:, j] for j in range(3)] + [dev_corp.X_mf[:, j] for j in range(3)]
    p1_dvl_cols = [dev_lower_corp.X_w[:, j] for j in range(7)] + [dev_lower_corp.X_bg[:, j] for j in range(3)] + [dev_lower_corp.X_mf[:, j] for j in range(3)]
    p1_dv_nx_cols = [dev_corp.X_w_noxor[:, j] for j in range(7)] + [np.zeros(N_dv, dtype=np.int8)] * 3 + [dev_corp.X_mf[:, j] for j in range(3)]

    print(f"[6/9] Training leak-free {args.n_folds}-fold XOR OOF Pass-1 + Full Pass-1 ({args.p1_trees} trees)...")
    t0 = time.perf_counter()
    base_fold_ids = np.array([int(r["sha256"][:8], 16) % args.n_folds for r in base_train_rows], dtype=np.int32)
    cand_folds = train_corp.fold_ids[train_corp.cand_sent_idx]
    oof_p1 = np.full((N_tr, 4), ACC_CENTER, dtype=np.int32)
    for fold in range(args.n_folds):
        tr_bi = [i for i in range(len(base_train_rows)) if int(base_fold_ids[i]) != fold]
        tr_r_f_base = [base_train_rows[i] for i in tr_bi]
        raw_t_f = [raw_base_toks[i] for i in tr_bi]
        tr_r_f = [train_rows[i] for i in range(len(train_rows)) if int(train_corp.fold_ids[i]) != fold]
        va_r_f = [train_rows[i] for i in range(len(train_rows)) if int(train_corp.fold_ids[i]) == fold]
        uxf_f, _, _ = build_unigram_xor(tr_r_f_base, teacher_by_sha, raw_t_f, max_keys=args.max_uni_keys, min_doc_freq=2, measure_oov=False)
        bxf_f, _, _, _ = build_bigram_xor(tr_r_f_base, raw_t_f, uxf_f, max_pairs=args.max_bi_pairs, min_doc_freq=2, max_hub_degree=BIGRAM_MAX_HUB_DEGREE, measure_oov=False)
        tr_c_f = encode_corpus(
            tr_r_f, teacher_by_sha, uxf_f, bxf_f, coarse_af, fine_af, ctx_map,
            alpha_kd=args.alpha_kd, prod_kd_weight=args.prod_kd_weight, n_folds=args.n_folds,
        )
        va_c_f = encode_corpus(
            va_r_f, teacher_by_sha, uxf_f, bxf_f, coarse_af, fine_af, ctx_map,
            alpha_kd=args.alpha_kd, prod_kd_weight=args.prod_kd_weight, n_folds=args.n_folds,
        )
        va_idx = np.nonzero(cand_folds == fold)[0]
        assert va_c_f.X_w.shape[0] == va_idx.size
        X_tr_f = [tr_c_f.X_w[:, j] for j in range(7)] + [tr_c_f.X_bg[:, j] for j in range(3)] + [tr_c_f.X_mf[:, j] for j in range(3)]
        X_va_f = [va_c_f.X_w[:, j] for j in range(7)] + [va_c_f.X_bg[:, j] for j in range(3)] + [va_c_f.X_mf[:, j] for j in range(3)]
        X_wnx_f = [tr_c_f.X_w_noxor[:, j] for j in range(7)]
        is_ent_f = _extract_gz_col(tr_c_f.X_w[:, 3]) >= 3
        df_f = make_dropout_fn(X_wnx_f, is_ent_f, 1000 + 73 * fold, ent_drop_p=args.ent_drop_p, stop_drop_p=args.stop_drop_p, bg_drop_p=args.bg_drop_p)
        keep_f, sw_f = _build_balanced_fit_mask(tr_c_f, 3000 + 73 * fold)
        trees_f, _ = fit_shared_trunk_softmax_ensemble(
            X_tr_f, p1_feat_names, p1_cards, p1_masks, tr_c_f.y_kd, sw_f,
            num_trees=args.p1_trees, depth=TREE_DEPTH, logit_scale=args.logit_scale,
            lam=args.lam, min_leaf_h=args.min_leaf_h, reg_cat=args.reg_cat, col_dropout_fn=df_f,
            keep_mask=keep_f,
        )
        oof_p1[va_idx] = eval_shared_trunk_softmax_ensemble(trees_f, X_va_f, p1_feat_names)
        print(f"      OOF fold {fold+1}/{args.n_folds} done ({time.perf_counter()-t0:.2f}s)")

    t_full_p1 = time.perf_counter()
    p1_drop = make_dropout_fn(p1_wnx_tr, is_ent_tr, 5555, ent_drop_p=args.ent_drop_p, stop_drop_p=args.stop_drop_p, bg_drop_p=args.bg_drop_p)
    keep_full, sw_full = _build_balanced_fit_mask(train_corp, 5555)
    p1_trees, _ = fit_shared_trunk_softmax_ensemble(
        p1_tr_cols, p1_feat_names, p1_cards, p1_masks, train_corp.y_kd, sw_full,
        num_trees=args.p1_trees, depth=TREE_DEPTH, logit_scale=args.logit_scale,
        lam=args.lam, min_leaf_h=args.min_leaf_h, reg_cat=args.reg_cat, col_dropout_fn=p1_drop,
        keep_mask=keep_full,
    )
    p1_tree_time = time.perf_counter() - t_full_p1
    dev_p1 = eval_shared_trunk_softmax_ensemble(p1_trees, p1_dv_cols, p1_feat_names)
    devl_p1 = eval_shared_trunk_softmax_ensemble(p1_trees, p1_dvl_cols, p1_feat_names)
    dev_p1_nx = eval_shared_trunk_softmax_ensemble(p1_trees, p1_dv_nx_cols, p1_feat_names)
    p1_th = calibrate_thresholds(dev_corp, dev_p1, dev_lower_corpus=dev_lower_corp, dev_lower_scores=devl_p1)
    bin_edges = {cn: [max(1, p1_th[c] - 10), max(2, p1_th[c]), min(126, max(3, p1_th[c] + 12))] for c, cn in enumerate(CLASSES)}
    p1_spec = build_p1_spec(bin_edges)
    p1_masks_72 = _build_p1_semantic_masks(p1_spec)
    oof_p1_ids = compute_p1_bins_and_ids(oof_p1, p1_spec)
    dev_p1_ids = compute_p1_bins_and_ids(dev_p1, p1_spec)
    devl_p1_ids = compute_p1_bins_and_ids(devl_p1, p1_spec)
    dev_p1_nx_ids = compute_p1_bins_and_ids(dev_p1_nx, p1_spec)
    Xp1_tr = build_p1_window_features(train_corp, oof_p1_ids, P2_P1_OFFSETS)
    Xp1_dv = build_p1_window_features(dev_corp, dev_p1_ids, P2_P1_OFFSETS)
    Xp1_dvl = build_p1_window_features(dev_lower_corp, devl_p1_ids, P2_P1_OFFSETS)
    Xp1_dv_nx = build_p1_window_features(dev_corp, dev_p1_nx_ids, P2_P1_OFFSETS)
    print(f"      Full Pass-1 ({args.p1_trees} trees) in {p1_tree_time:.2f}s, p1_th={p1_th}")

    print(f"[7/9] Training residual Pass-2 ({args.p2_trees} trees)...")
    t0 = time.perf_counter()
    p2_feat_names = p1_feat_names + ["p1-3", "p1-2", "p1-1", "p1+1", "p1+2", "p1+3"]
    p2_cards = p1_cards + [P1_TOTAL_STATES] * 6
    p2_masks = p1_masks + [p1_masks_72] * 6
    p2_tr_cols = p1_tr_cols + [Xp1_tr[:, j] for j in range(6)]
    p2_dv_cols = p1_dv_cols + [Xp1_dv[:, j] for j in range(6)]
    p2_dvl_cols = p1_dvl_cols + [Xp1_dvl[:, j] for j in range(6)]
    p2_dv_nx_cols = p1_dv_nx_cols + [Xp1_dv_nx[:, j] for j in range(6)]
    p2_drop = make_dropout_fn(p1_wnx_tr, is_ent_tr, 8888, ent_drop_p=0.35, stop_drop_p=0.02, bg_drop_p=0.45)
    p2_trees, _ = fit_shared_trunk_softmax_ensemble(
        p2_tr_cols, p2_feat_names, p2_cards, p2_masks, train_corp.y_kd, sw_full,
        num_trees=args.p2_trees, depth=TREE_DEPTH, lr=0.45, logit_scale=args.logit_scale,
        lam=args.lam, min_leaf_h=args.min_leaf_h, reg_cat=args.reg_cat,
        init_acc4=oof_p1, col_dropout_fn=p2_drop, keep_mask=keep_full,
    )
    p2_tree_time = time.perf_counter() - t0
    train_p2 = eval_shared_trunk_softmax_ensemble(p2_trees, p2_tr_cols, p2_feat_names, init_acc4=oof_p1)
    dev_p2 = eval_shared_trunk_softmax_ensemble(p2_trees, p2_dv_cols, p2_feat_names, init_acc4=dev_p1)
    devl_p2 = eval_shared_trunk_softmax_ensemble(p2_trees, p2_dvl_cols, p2_feat_names, init_acc4=devl_p1)
    dev_p2_nx = eval_shared_trunk_softmax_ensemble(p2_trees, p2_dv_nx_cols, p2_feat_names, init_acc4=dev_p1_nx)

    traps_cased = list(load_negative_prose_probes())
    traps_lower = [_lowercase_preserve_len(t) for t in traps_cased] + list(LOWERCASE_HOMOGRAPH_TRAPS)

    def _score_traps_p2(texts_in: Sequence[str]) -> List[np.ndarray]:
        scores_out: List[np.ndarray] = []
        for t_txt in texts_in:
            tt = segment_text_raw(t_txt)
            encode_tokens(tt, unigram_xf, coarse_af, fine_af, ctx_map)
            te = _compute_bg_edges(tt, bigram_xf)
            T_t = len(tt)
            c_t = [ti for ti in range(T_t) if tt[ti].is_cand]
            if not c_t:
                scores_out.append(np.zeros((0, 4), dtype=np.int32))
                continue
            w_t = [tk.w_id for tk in tt]
            mf_t = [tk.mf_id for tk in tt]
            Xw_t = np.array([[w_t[ti + o] if 0 <= ti + o < T_t else W_BOS for o in WINDOW_OFFSETS] for ti in c_t], dtype=np.int16)
            Xb_t = np.array([[int(te[ti + o]) if 0 <= ti + o < T_t else 0 for o in BIGRAM_OFFSETS] for ti in c_t], dtype=np.int8)
            Xm_t = np.array([[mf_t[ti + o] if 0 <= ti + o < T_t else 0 for o in MORPH_OFFSETS] for ti in c_t], dtype=np.int16)
            p1c_t = [Xw_t[:, j] for j in range(7)] + [Xb_t[:, j] for j in range(3)] + [Xm_t[:, j] for j in range(3)]
            p1s_t = eval_shared_trunk_softmax_ensemble(p1_trees, p1c_t, p1_feat_names)
            p1i_t = compute_p1_bins_and_ids(p1s_t, p1_spec)
            sp1_t = np.array([w_id_to_p1_non_cand(tk.w_id) for tk in tt], dtype=np.int8)
            for ci, ti in enumerate(c_t):
                sp1_t[ti] = p1i_t[ci]
            Xp1_t = np.array([[int(sp1_t[ti + o]) if 0 <= ti + o < T_t else P1_BOS_ID for o in P2_P1_OFFSETS] for ti in c_t], dtype=np.int8)
            p2s_t = eval_shared_trunk_softmax_ensemble(p2_trees, p1c_t + [Xp1_t[:, j] for j in range(6)], p2_feat_names, init_acc4=p1s_t)
            scores_out.append(p2s_t)
        return scores_out

    trap_p2_scores = _score_traps_p2(traps_cased) + _score_traps_p2(traps_lower)
    p2_th = calibrate_thresholds(
        dev_corp, dev_p2, dev_lower_corpus=dev_lower_corp, dev_lower_scores=devl_p2,
        init_th=p1_th, trap_scores=trap_p2_scores,
    )
    print(f"      Pass-2 ({args.p2_trees} trees) in {p2_tree_time:.2f}s, p2_th={p2_th}")

    print("[8/9] Ablating hysteresis/CRF flags (cased + lower traps) and training bidirectional BIO...")
    best_gap, best_gap_sc = 4, -1.0
    for gap in range(3, 8):
        p2m = margin_tournament_hysteresis(dev_p2, p2_th, gap)
        sp2 = scatter_cand_to_sent(dev_corp, p2m)
        scls = [apply_phrase_crf(dev_corp.tokens_list[i], sp2[i], {"hysteresis_same_class": True}) for i in range(len(dev_rows))]
        p2ml = margin_tournament_hysteresis(devl_p2, p2_th, gap)
        sp2l = scatter_cand_to_sent(dev_lower_corp, p2ml)
        sclsl = [apply_phrase_crf(dev_lower_corp.tokens_list[i], sp2l[i], {"hysteresis_same_class": True}) for i in range(len(dev_lower_rows))]
        sc = eval_sent_cls(dev_corp, scls)["micro_F1"] + 0.35 * eval_sent_cls(dev_lower_corp, sclsl)["micro_F1"]
        if sc > best_gap_sc:
            best_gap_sc, best_gap = sc, gap

    crf_cfg: Dict[str, Any] = {
        "hyst_gap": best_gap,
        "hrec_shift": 4,
        "hysteresis_same_class": True,
        "org_head_right_override": False,
        "org_head_of_loc_override": False,
        "demonym_org_head_promote": False,
        "per_given_surname_override": False,
        "hyphen_harmonize_right_head": False,
        "bridge_of_the": False,
        "bridge_for_org": False,
        "bridge_and_org": False,
        "bridge_poss_org": False,
    }

    traps_cased = list(load_negative_prose_probes())
    traps_lower = [_lowercase_preserve_len(t) for t in traps_cased] + list(LOWERCASE_HOMOGRAPH_TRAPS)
    tutorials = load_showcase_probes()

    def _encode_trap_list(texts_in: Sequence[str]) -> Tuple[List[List[Token]], List[np.ndarray]]:
        t_toks_all: List[List[Token]] = []
        t_p2_all: List[np.ndarray] = []
        for t_txt in texts_in:
            tt = segment_text_raw(t_txt)
            encode_tokens(tt, unigram_xf, coarse_af, fine_af, ctx_map)
            te = _compute_bg_edges(tt, bigram_xf)
            T_t = len(tt)
            c_t = [ti for ti in range(T_t) if tt[ti].is_cand]
            p2_t = np.zeros(T_t, dtype=np.int32)
            if c_t:
                w_t = [tk.w_id for tk in tt]
                mf_t = [tk.mf_id for tk in tt]
                Xw_t = np.array([[w_t[ti + o] if 0 <= ti + o < T_t else W_BOS for o in WINDOW_OFFSETS] for ti in c_t], dtype=np.int16)
                Xb_t = np.array([[int(te[ti + o]) if 0 <= ti + o < T_t else 0 for o in BIGRAM_OFFSETS] for ti in c_t], dtype=np.int8)
                Xm_t = np.array([[mf_t[ti + o] if 0 <= ti + o < T_t else 0 for o in MORPH_OFFSETS] for ti in c_t], dtype=np.int16)
                p1c_t = [Xw_t[:, j] for j in range(7)] + [Xb_t[:, j] for j in range(3)] + [Xm_t[:, j] for j in range(3)]
                p1s_t = eval_shared_trunk_softmax_ensemble(p1_trees, p1c_t, p1_feat_names)
                p1i_t = compute_p1_bins_and_ids(p1s_t, p1_spec)
                sp1_t = np.array([w_id_to_p1_non_cand(tk.w_id) for tk in tt], dtype=np.int8)
                for ci, ti in enumerate(c_t):
                    sp1_t[ti] = p1i_t[ci]
                Xp1_t = np.array([[int(sp1_t[ti + o]) if 0 <= ti + o < T_t else P1_BOS_ID for o in P2_P1_OFFSETS] for ti in c_t], dtype=np.int8)
                p2s_t = eval_shared_trunk_softmax_ensemble(p2_trees, p1c_t + [Xp1_t[:, j] for j in range(6)], p2_feat_names, init_acc4=p1s_t)
                cp2_t = margin_tournament_hysteresis(p2s_t, p2_th, best_gap)
                for ci, ti in enumerate(c_t):
                    p2_t[ti] = cp2_t[ci]
            t_toks_all.append(tt)
            t_p2_all.append(p2_t)
        return t_toks_all, t_p2_all

    trap_toks_c, trap_p2_c = _encode_trap_list(traps_cased)
    trap_toks_l, trap_p2_l = _encode_trap_list(traps_lower)

    def _count_fps(text_list: Sequence[str], tok_list: Sequence[List[Token]], p2_list: Sequence[np.ndarray], cfg: Mapping[str, Any]) -> int:
        return sum(
            1 for txt, tt, tp2 in zip(text_list, tok_list, p2_list)
            if any(decode_sentence(tt, apply_phrase_crf(tt, tp2, cfg), None, crf_cfg=cfg, text=txt))
        )

    dv_p2_m = margin_tournament_hysteresis(dev_p2, p2_th, best_gap)
    dv_sp2 = scatter_cand_to_sent(dev_corp, dv_p2_m)
    dvl_p2_m = margin_tournament_hysteresis(devl_p2, p2_th, best_gap)
    dvl_sp2 = scatter_cand_to_sent(dev_lower_corp, dvl_p2_m)
    base_f1 = eval_sent_cls(
        dev_corp, [apply_phrase_crf(dev_corp.tokens_list[i], dv_sp2[i], crf_cfg) for i in range(len(dev_rows))], crf_cfg=crf_cfg
    )["micro_F1"]
    base_f1_l = eval_sent_cls(
        dev_lower_corp, [apply_phrase_crf(dev_lower_corp.tokens_list[i], dvl_sp2[i], crf_cfg) for i in range(len(dev_lower_rows))], crf_cfg=crf_cfg
    )["micro_F1"]
    base_joint = base_f1 + 0.35 * base_f1_l
    base_trap_c = _count_fps(traps_cased, trap_toks_c, trap_p2_c, crf_cfg)
    base_trap_l = _count_fps(traps_lower, trap_toks_l, trap_p2_l, crf_cfg)
    for flag in (
        "org_head_right_override", "org_head_of_loc_override", "demonym_org_head_promote",
        "per_given_surname_override", "hyphen_harmonize_right_head",
        "bridge_of_the", "bridge_for_org", "bridge_and_org", "bridge_poss_org",
    ):
        trial = dict(crf_cfg)
        trial[flag] = True
        scls_t = [apply_phrase_crf(dev_corp.tokens_list[i], dv_sp2[i], trial) for i in range(len(dev_rows))]
        sclsl_t = [apply_phrase_crf(dev_lower_corp.tokens_list[i], dvl_sp2[i], trial) for i in range(len(dev_lower_rows))]
        f1_t = eval_sent_cls(dev_corp, scls_t, crf_cfg=trial)["micro_F1"]
        f1l_t = eval_sent_cls(dev_lower_corp, sclsl_t, crf_cfg=trial)["micro_F1"]
        joint_t = f1_t + 0.35 * f1l_t
        trap_c_t = _count_fps(traps_cased, trap_toks_c, trap_p2_c, trial)
        trap_l_t = _count_fps(traps_lower, trap_toks_l, trap_p2_l, trial)
        if joint_t >= base_joint + 0.0003 and trap_c_t <= base_trap_c and trap_l_t <= base_trap_l:
            crf_cfg[flag] = True
            base_f1 = f1_t
            base_f1_l = f1l_t
            base_joint = joint_t
            base_trap_c = trap_c_t
            base_trap_l = trap_l_t

    tr_sp2_raw = scatter_cand_to_sent(train_corp, margin_tournament_hysteresis(train_p2, p2_th, best_gap))
    tr_scls = [apply_phrase_crf(train_corp.tokens_list[i], tr_sp2_raw[i], crf_cfg) for i in range(len(train_rows))]
    dv_scls = [apply_phrase_crf(dev_corp.tokens_list[i], dv_sp2[i], crf_cfg) for i in range(len(dev_rows))]
    dvl_scls = [apply_phrase_crf(dev_lower_corp.tokens_list[i], dvl_sp2[i], crf_cfg) for i in range(len(dev_lower_rows))]
    dv_nx_sp2 = scatter_cand_to_sent(dev_corp, margin_tournament_hysteresis(dev_p2_nx, p2_th, best_gap))
    dv_nx_scls = [apply_phrase_crf(dev_corp.tokens_list[i], dv_nx_sp2[i], crf_cfg) for i in range(len(dev_rows))]

    sw_cards = [TOTAL_WORD_TAPE_STATES] * 3 + [16, 16, MORPH_TOTAL_STATES, P1_TOTAL_STATES, 5]
    sw_masks = [word_masks] * 3 + [bg_masks, bg_masks, morph_masks, p1_masks_72, p2cls_masks]
    X_sw_tr, y_sw_tr, w_sw_tr, _ = build_sandwich_dataset(train_corp, oof_p1_ids, tr_scls, is_train=True)
    sw_trees = fit_scalar_odt_ensemble(
        X_sw_tr, SANDWICH_FEAT_NAMES, sw_cards, sw_masks, y_sw_tr, w_sw_tr,
        num_trees=args.sandwich_trees, depth=BIO_DEPTH,
    )
    sw_thr = 38
    sw_enabled = False
    if sw_trees:
        X_sw_dv, _, _, sw_refs_dv = build_sandwich_dataset(dev_corp, dev_p1_ids, dv_scls, is_train=False)
        if sw_refs_dv:
            sc_sw_dv = eval_scalar_odt_ensemble(sw_trees, X_sw_dv, SANDWICH_FEAT_NAMES)
            best_sw_f1 = base_f1
            for thr in range(32, 56):
                cand_scls = [a.copy() for a in dv_scls]
                for (si, ti, cl), sc in zip(sw_refs_dv, sc_sw_dv):
                    if int(sc) >= thr:
                        cand_scls[si][ti] = cl
                f1 = eval_sent_cls(dev_corp, cand_scls, crf_cfg=crf_cfg)["micro_F1"]
                if f1 > best_sw_f1:
                    best_sw_f1, sw_thr, sw_enabled = f1, thr, True
            if sw_enabled:
                for (si, ti, cl), sc in zip(sw_refs_dv, sc_sw_dv):
                    if int(sc) >= sw_thr:
                        dv_scls[si][ti] = cl

    bio_cards = [TOTAL_WORD_TAPE_STATES] * 4 + [16, MORPH_TOTAL_STATES, 5, 5, 5]
    bio_masks = [word_masks] * 4 + [bg_masks, morph_masks] + [p2cls_masks] * 3
    X_b_tr, y_b_tr, w_b_tr, _ = build_bio_split_dataset(
        train_corp, tr_scls, include_gold_pairs=True, synth_b_pairs=args.synth_b_pairs, bigram_xf=bigram_xf
    )
    bio_wnx_cols = [np.array([_cap_strip_gz(int(v)) for v in X_b_tr[j]], dtype=np.int16) for j in range(4)]

    def _bio_drop(tree_idx: int, X_act: List[np.ndarray], active_idx: np.ndarray) -> List[np.ndarray]:
        rng_d = np.random.default_rng(7777 + 1009 * tree_idx)
        n_d = active_idx.size
        u_m = rng_d.random(n_d) < 0.35
        b_m = rng_d.random(n_d) < 0.50
        out_d: List[np.ndarray] = list(X_act)
        for j in range(4):
            col_d = X_act[j].copy()
            col_d[u_m] = bio_wnx_cols[j][active_idx][u_m]
            out_d[j] = col_d
        bg_d = X_act[4].copy()
        bg_d[b_m] = 0
        out_d[4] = bg_d
        return out_d

    print(f"      BIO split train pairs: {len(y_b_tr)} (pos B-rate={float((y_b_tr > 0.5).mean()):.3f})")
    bio_trees = fit_scalar_odt_ensemble(
        X_b_tr, BIO_SPLIT_FEAT_NAMES, bio_cards, bio_masks, y_b_tr, w_b_tr,
        num_trees=args.bio_trees, depth=BIO_DEPTH, col_dropout_fn=_bio_drop,
    )
    bio_thr = 36
    dev_sb: Dict[int, Set[int]] = {}
    if bio_trees:
        X_b_dv, _, _, b_refs_dv = build_bio_split_dataset(dev_corp, dv_scls, include_gold_pairs=False)
        if b_refs_dv:
            sc_b_dv = eval_scalar_odt_ensemble(bio_trees, X_b_dv, BIO_SPLIT_FEAT_NAMES)
            best_b_f1 = -1.0
            for thr in range(28, 48):
                cand_sb: Dict[int, Set[int]] = defaultdict(set)
                for (si, ti), sc in zip(b_refs_dv, sc_b_dv):
                    if int(sc) >= thr:
                        cand_sb[si].add(ti)
                f1 = eval_sent_cls(dev_corp, dv_scls, dict(cand_sb), crf_cfg=crf_cfg)["micro_F1"]
                if f1 > best_b_f1 or (f1 == best_b_f1 and thr > bio_thr):
                    best_b_f1, bio_thr, dev_sb = f1, thr, dict(cand_sb)
    bio_active_splits = sum(len(v) for v in dev_sb.values())
    print(f"      BIO split thr={bio_thr}, active dev splits={bio_active_splits}")

    print("[9/9] Evaluating dev metrics and writing model artifact...")
    p1_m = margin_tournament_hysteresis(dev_p1, p1_th, 0)
    res_p1 = eval_sent_cls(dev_corp, scatter_cand_to_sent(dev_corp, np.where(p1_m > 4, 0, p1_m)), crf_cfg={})
    res_p1_conll = eval_sent_cls(dev_corp, scatter_cand_to_sent(dev_corp, np.where(p1_m > 4, 0, p1_m)), crf_cfg={}, source_filter="conll2003")
    res_p1_fn = eval_sent_cls(dev_corp, scatter_cand_to_sent(dev_corp, np.where(p1_m > 4, 0, p1_m)), crf_cfg={}, source_filter="fewnerd")

    p2_raw_m = margin_tournament_hysteresis(dev_p2, p2_th, 0)
    res_p2_raw = eval_sent_cls(dev_corp, scatter_cand_to_sent(dev_corp, np.where(p2_raw_m > 4, 0, p2_raw_m)), crf_cfg={})
    dv_scls_crf = [apply_phrase_crf(dev_corp.tokens_list[i], dv_sp2[i], crf_cfg) for i in range(len(dev_rows))]
    res_crf = eval_sent_cls(dev_corp, dv_scls_crf, crf_cfg=crf_cfg)
    res_sw = eval_sent_cls(dev_corp, dv_scls, crf_cfg=crf_cfg)

    res_final = eval_sent_cls(dev_corp, dv_scls, dev_sb, crf_cfg=crf_cfg)
    res_final_lower = eval_sent_cls(dev_lower_corp, dvl_scls, {}, crf_cfg=crf_cfg)
    res_final_conll = eval_sent_cls(dev_corp, dv_scls, dev_sb, crf_cfg=crf_cfg, source_filter="conll2003")
    res_final_fn = eval_sent_cls(dev_corp, dv_scls, dev_sb, crf_cfg=crf_cfg, source_filter="fewnerd")
    res_seen = eval_sent_cls(dev_corp, dv_scls, dev_sb, crf_cfg=crf_cfg, only_seen_mode="seen")
    res_oov = eval_sent_cls(dev_corp, dv_scls, dev_sb, crf_cfg=crf_cfg, only_seen_mode="oov")
    res_noxor = eval_sent_cls(dev_corp, dv_nx_scls, {}, crf_cfg=crf_cfg)

    model: Dict[str, Any] = {
        "format": MODEL_FORMAT,
        "task": "ner",
        "font": {
            "family_name": "Glimpse Sans",
            "ps_name": "GlimpseSans",
            "palette_prefix": "--glimpse",
            "embed_css": "embed.css",
            "style_underline_chars": True,
            "disable_feature": "NNER",
            "extra_features": ["HREC"],
            "classes": [
                {
                    "key": "per",
                    "label": "PER",
                    "disable_feature": "NPER",
                    "solid": False,
                    "light": [[132, 36, 78, 255], [196, 82, 130, 255], [252, 234, 242, 255], [115, 28, 66, 255]],
                    "dark": [[246, 154, 194, 255], [198, 86, 134, 255], [64, 22, 40, 255], [253, 202, 224, 255]],
                },
                {
                    "key": "org",
                    "label": "ORG",
                    "disable_feature": "NORG",
                    "solid": False,
                    "light": [[28, 62, 156, 255], [74, 112, 214, 255], [232, 238, 254, 255], [22, 51, 134, 255]],
                    "dark": [[144, 174, 255, 255], [84, 120, 218, 255], [24, 38, 78, 255], [198, 214, 255, 255]],
                },
                {
                    "key": "loc",
                    "label": "LOC",
                    "disable_feature": "NLOC",
                    "solid": False,
                    "light": [[14, 102, 74, 255], [46, 160, 124, 255], [224, 247, 239, 255], [10, 84, 60, 255]],
                    "dark": [[110, 224, 186, 255], [52, 164, 128, 255], [18, 56, 44, 255], [178, 240, 218, 255]],
                },
                {
                    "key": "prod",
                    "label": "PROD",
                    "disable_feature": "NPRD",
                    "solid": False,
                    "light": [[168, 54, 18, 255], [226, 104, 58, 255], [254, 237, 229, 255], [142, 42, 12, 255]],
                    "dark": [[255, 166, 128, 255], [230, 112, 68, 255], [68, 28, 16, 255], [255, 208, 186, 255]],
                },
            ],
        },
        "classes": list(CLASSES),
        "unigram_xor": unigram_xf.to_dict(),
        "bigram_xor": bigram_xf.to_dict(),
        "affix_rules": coarse_raw,
        "morph_tape": {
            "total_states": MORPH_TOTAL_STATES,
            "num_regimes": MORPH_NUM_REGIMES,
            "num_fine_af": MORPH_NUM_FINE_AF,
            "fine_affix_rules": fine_raw,
        },
        "special_tokens": {
            "lc_camel_prod_id": W_LC_CAMEL_PROD,
            "initial_id": W_INITIAL,
            "dotted_loc_id": W_DOTTED_LOC,
            "dotted_org_id": W_DOTTED_ORG,
            "amp_org_id": W_AMP_ORG,
            "amp_stop_id": W_AMP_STOP,
            "num_id": W_NUM,
            "alnum_cand_id": W_ALNUM_CAND,
            "abbr_dot_id": W_ABBR_DOT,
            "bos_id": W_BOS,
            "abbr_dot_words": ABBR_DOT_WORDS,
            "abbr_dot_trailing_org": sorted(ABBR_DOT_TRAILING_ORG),
            "dotted_loc": DOTTED_LOC_LIST,
            "dotted_org": DOTTED_ORG_LIST,
            "amp_org": AMP_ORG_LIST,
            "amp_stop": AMP_STOP_LIST,
        },
        "context_triggers": ctx_triggers,
        "word_tape": {
            "cap_num_gz": CAP_NUM_GZ,
            "cap_num_sh": CAP_NUM_SH,
            "cap_num_af": CAP_NUM_AF,
            "cap_total": CAP_TOTAL,
            "lc_cand_offset": LC_CAND_OFFSET,
            "lc_num_lcp": LC_CAND_NUM_LCP,
            "lc_cand_total": LC_CAND_TOTAL,
            "ctx_offset": CTX_OFFSET,
            "ctx_count": CTX_TOTAL,
            "special_offset": SPECIAL_OFFSET,
            "bos_id": W_BOS,
            "total_states": TOTAL_WORD_TAPE_STATES,
        },
        "p1_spec": p1_spec,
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
            "feature_names": p1_feat_names,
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
            "feature_names": p2_feat_names,
            "trees": p2_trees,
        },
        "crf": crf_cfg,
        "bio_sandwich": {
            "enabled": bool(sw_enabled),
            "num_trees": len(sw_trees),
            "depth": BIO_DEPTH,
            "features": SANDWICH_FEAT_NAMES,
            "acc_center": BIO_ACC_CENTER,
            "acc_max": BIO_ACC_MAX,
            "leaf_min": BIO_LEAF_MIN,
            "leaf_max": BIO_LEAF_MAX,
            "thr": int(sw_thr),
            "trees": sw_trees,
        },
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
        "thresholds": {
            "PER": int(p2_th[0]),
            "ORG": int(p2_th[1]),
            "LOC": int(p2_th[2]),
            "PROD": int(p2_th[3]),
        },
    }

    _write_json_auto(args.out, model)
    blindfold_sz = 0
    if args.out_blindfold is not None:
        _write_json_auto(args.out_blindfold, make_no_xor_model(model))
        blindfold_sz = args.out_blindfold.stat().st_size

    trap_preds = predict_texts(traps_cased, model, unigram_xf=unigram_xf, bigram_xf=bigram_xf)
    trap_fps = [(i, traps_cased[i], p) for i, p in enumerate(trap_preds) if p]
    trap_l_preds = predict_texts(traps_lower, model, unigram_xf=unigram_xf, bigram_xf=bigram_xf)
    trap_l_fps = [(i, traps_lower[i], p) for i, p in enumerate(trap_l_preds) if p]
    tut_texts = [x[0] for x in tutorials]
    tut_preds = predict_texts(tut_texts, model, unigram_xf=unigram_xf, bigram_xf=bigram_xf)
    tut_tp = tut_fp = tut_fn = 0
    for i, (_, gold_targets, _) in enumerate(tutorials):
        gset = set(gold_targets)
        pset = {(x[3], x[2]) for x in tut_preds[i]}
        tut_tp += len(gset & pset)
        tut_fp += len(pset - gset)
        tut_fn += len(gset - pset)
    tut_f1 = 2 * tut_tp / max(1, 2 * tut_tp + tut_fp + tut_fn)

    oof_p1_cls = margin_tournament_hysteresis(oof_p1, p1_th, 0)
    res_train_oof = eval_sent_cls(train_corp, scatter_cand_to_sent(train_corp, np.where(oof_p1_cls > 4, 0, oof_p1_cls)), crf_cfg={})
    wall_s = round(time.perf_counter() - t0_all, 2)

    print(f"Model      : {args.out} ({args.out.stat().st_size:,} bytes) | wall={wall_s:.2f}s")
    if args.out_blindfold is not None:
        print(f"Blindfold  : {args.out_blindfold} ({blindfold_sz:,} bytes)")
    print(f"Unigram XOR: {uni_stats['num_keys']}/{uni_stats['total_slots']} lcp={uni_stats['lcp_counts']} veto={uni_stats['vetoed_stops_count']} oov_fp={uni_stats['oov_fp_rate']*100:.3f}%")
    print(f"Bigram  XOR: {bi_stats['num_keys']} hub_drop={bi_stats['dropped_hub']} cyc_drop={bi_stats['dropped_cycle']} oov_fp={bi_stats['oov_fp_rate']*100:.3f}%")
    print(f"Train OOF P1: {res_train_oof['micro_F1']:.4f} | Dev P1: {res_p1['micro_F1']:.4f} (gap={res_train_oof['micro_F1']-res_p1['micro_F1']:+.4f})")
    for nm, r in (
        ("Pass-1", res_p1),
        ("Pass-2 raw", res_p2_raw),
        ("Pass-2 + Hyst/CRF", res_crf),
        ("Pass-2 + CRF + Sandwich", res_sw),
        ("Final + BIO Split", res_final),
        ("Final Lower (dev)", res_final_lower),
    ):
        pc = r["per_class"]
        print(
            f"  {nm:<24} All={r['micro_F1']:.4f} "
            f"PER={pc.get('PER',{}).get('F1',0):.3f} ORG={pc.get('ORG',{}).get('F1',0):.3f} "
            f"LOC={pc.get('LOC',{}).get('F1',0):.3f} PROD={pc.get('PROD',{}).get('F1',0):.3f}"
        )
    print(f"CoNLL val  : P1={res_p1_conll['micro_F1']:.4f} -> Final={res_final_conll['micro_F1']:.4f}")
    print(f"FewNERD val: P1={res_p1_fn['micro_F1']:.4f} -> Final={res_final_fn['micro_F1']:.4f}")
    print(f"Seen/OOV/NoXOR: seen={res_seen['micro_F1']:.4f} oov={res_oov['micro_F1']:.4f} no_xor={res_noxor['micro_F1']:.4f}")
    print(f"Neg traps  : cased={len(trap_fps)}/{len(traps_cased)} lower={len(trap_l_fps)}/{len(traps_lower)} FP sentences")
    for idx, txt, pr in trap_fps:
        print(f"  TRAP_C [{idx:02d}]: {txt} -> {pr}")
    for idx, txt, pr in trap_l_fps:
        print(f"  TRAP_L [{idx:02d}]: {txt} -> {pr}")
    print(f"Showcase F1: {tut_f1:.4f} (TP={tut_tp}, FP={tut_fp}, FN={tut_fn})")
    print(f"Active CRF : { {k: v for k, v in crf_cfg.items() if v} }")
    print(f"BIO        : sandwich enabled={sw_enabled} thr={sw_thr} | split thr={bio_thr} active_dev_splits={bio_active_splits}")
    print(f"Speed      : P1={p1_tree_time/max(1,args.p1_trees):.2f}s/tree P2={p2_tree_time/max(1,args.p2_trees):.2f}s/tree")


if __name__ == "__main__":
    main()
