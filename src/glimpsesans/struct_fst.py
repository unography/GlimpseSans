from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from glimpsesans.xor_filter import LATIN_ALL_CASE_MAP

NUM_STRUCT_STATES: int = 43

ST_NON_CAND: int = 0
ST_EMAIL: int = 1
ST_IPV6: int = 2
ST_MAC: int = 3
ST_IPV4: int = 4
ST_SSN_DASH: int = 5
ST_CARD_DASH: int = 6
ST_PHONE_E164: int = 7
ST_PHONE_3_3_4: int = 8
ST_PHONE_3_4: int = 9
ST_ISO_DATE: int = 10
ST_SLASH_DATE: int = 11
ST_URL_LIKE: int = 12
ST_SECRET_PFX: int = 13
ST_KEYVAL_TOK: int = 14
ST_IBAN_LIKE: int = 15
ST_TYPED_ID_DASH: int = 16
ST_CARD_RAW: int = 17
ST_DIGITS_13_14: int = 18
ST_DIGITS_8_12: int = 19
ST_DIGITS_6_7: int = 20
ST_DIGITS_5: int = 21
ST_YEAR_4: int = 22
ST_DIGITS_4: int = 23
ST_DIGITS_3: int = 24
ST_DIGITS_1_2: int = 25
ST_DECIMAL_NUM: int = 26
ST_ENT_HIGH_SYM: int = 27
ST_ENT_HIGH_MIXED: int = 28
ST_ENT_HEX_LONG: int = 29
ST_ENT_VOWELLESS_ALNUM: int = 30
ST_UP_ALNUM_LONG: int = 31
ST_UP_ALNUM_MED: int = 32
ST_ALNUM_LOW_ENT: int = 33
ST_ALPHA_SYM: int = 34
ST_ALPHA_TI_BOS: int = 35
ST_ALPHA_TI_MID: int = 36
ST_ALPHA_UPPER: int = 37
ST_ALPHA_CAMEL: int = 38
ST_ALPHA_LOWER: int = 39
ST_DIGITS_DASH: int = 40
ST_DIGITS_15: int = 41
ST_ALPHA_HYPHEN_TI: int = 42

NON_COLON_CONNECTORS: frozenset[str] = frozenset(".-–@/_+$=#!&%~")
INTERNAL_CONNECTORS: frozenset[str] = frozenset(".-–@:/_+$=#!&%~")
ENT_SYM_CHARS: frozenset[str] = frozenset("_$+-./")
HEX_CHARS: frozenset[str] = frozenset("0123456789abcdefABCDEF")
VOWELS: frozenset[str] = frozenset("aeiouyAEIOUY")
SECRET_PREFIXES: Tuple[str, ...] = (
    "sk-",
    "sk_",
    "pk_",
    "rk_",
    "whsec_",
    "ghp_",
    "gho_",
    "ghs_",
    "glpat-",
    "AKIA",
    "ASIA",
    "xoxb-",
    "xoxp-",
    "api_live_",
    "api_dev_",
    "eyJ",
)
URL_PREFIXES_LOWER: Tuple[str, ...] = ("http://", "https://", "www.")

SENT_END_CHARS: frozenset[str] = frozenset(".!?:;")
OPEN_WRAP_CHARS: frozenset[str] = frozenset("([")
PUNCT_CHARS: frozenset[str] = frozenset(".!?:;,()[]/|+=\\-–—&#$%<>@^_{}~")

PUNCT_TOKEN_KINDS: Tuple[str, ...] = (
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
    "OTHER",
)

PUNCT_CHAR_TO_KIND: Dict[str, str] = {
    ".": "BOS",
    "!": "BOS",
    "?": "BOS",
    ";": "BOS",
    ":": "COLON",
    ",": "COMMA",
    "(": "PAREN_OPEN",
    "[": "PAREN_OPEN",
    ")": "PAREN_CLOSE",
    "]": "PAREN_CLOSE",
    "-": "HYPHEN",
    "–": "HYPHEN",
    "—": "HYPHEN",
    "&": "AMP",
    "#": "HASH",
    "$": "DOLLAR",
    "/": "SEP",
    "|": "SEP",
    "+": "SEP",
    "=": "SEP",
    "\\": "SEP",
}


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int
    is_bos: bool
    is_punct: bool
    punct_kind: str
    struct_state: int


def fold_char_case(ch: str) -> Optional[str]:
    if not ch:
        return None
    if "A" <= ch <= "Z" or "a" <= ch <= "z":
        return ch
    return LATIN_ALL_CASE_MAP.get(ord(ch))


def is_letter(ch: str) -> bool:
    return fold_char_case(ch) is not None


def is_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def is_alnum(ch: str) -> bool:
    return is_digit(ch) or is_letter(ch)


def normalize_token(raw: str) -> str:
    out: List[str] = []
    for ch in raw:
        if "0" <= ch <= "9":
            out.append(ch)
        elif ch == "–":
            out.append("-")
        elif ch in INTERNAL_CONNECTORS:
            out.append(ch)
        else:
            folded = fold_char_case(ch)
            if folded is not None:
                out.append(folded)
            else:
                out.append(ch)
    return "".join(out)


def classify_punct_kind(ch: str) -> str:
    return PUNCT_CHAR_TO_KIND.get(ch, "OTHER")


def _coarse_class(ch: str) -> str:
    if "0" <= ch <= "9":
        return "D"
    if "A" <= ch <= "Z" or "a" <= ch <= "z":
        return "A"
    return "S"


def _build_runs(norm: str) -> List[Tuple[str, int]]:
    runs: List[Tuple[str, int]] = []
    for ch in norm:
        if "0" <= ch <= "9":
            kind = "D"
        elif "A" <= ch <= "Z":
            kind = "U"
        elif "a" <= ch <= "z":
            kind = "L"
        else:
            runs.append((ch, 1))
            continue
        if runs and runs[-1][0] == kind:
            runs[-1] = (kind, runs[-1][1] + 1)
        else:
            runs.append((kind, 1))
    return runs


def _is_hex_pair_seq(norm: str, sep: str) -> bool:
    parts = norm.split(sep)
    if len(parts) != 6:
        return False
    return all(len(p) == 2 and all(ch in HEX_CHARS for ch in p) for p in parts)


def _is_ipv4_runs(runs: Sequence[Tuple[str, int]]) -> bool:
    if len(runs) != 7:
        return False
    for idx in (1, 3, 5):
        if runs[idx][0] != ".":
            return False
    for idx in (0, 2, 4, 6):
        k, ln = runs[idx]
        if k != "D" or not (1 <= ln <= 3):
            return False
    return True


def _is_ssn_dash_runs(runs: Sequence[Tuple[str, int]]) -> bool:
    return (
        len(runs) == 5
        and runs[0] == ("D", 3)
        and runs[1][0] == "-"
        and runs[2] == ("D", 2)
        and runs[3][0] == "-"
        and runs[4] == ("D", 4)
    )


def _is_card_dash_runs(runs: Sequence[Tuple[str, int]]) -> bool:
    if (
        len(runs) == 7
        and runs[0] == ("D", 4)
        and runs[1][0] == "-"
        and runs[2] == ("D", 4)
        and runs[3][0] == "-"
        and runs[4] == ("D", 4)
        and runs[5][0] == "-"
        and runs[6] == ("D", 4)
    ):
        return True
    return (
        len(runs) == 5
        and runs[0] == ("D", 4)
        and runs[1][0] == "-"
        and runs[2] == ("D", 6)
        and runs[3][0] == "-"
        and runs[4] == ("D", 5)
    )


def _strip_optional_phone_ext(runs: Sequence[Tuple[str, int]], norm: str) -> Sequence[Tuple[str, int]]:
    if len(runs) >= 7 and runs[-1][0] == "D" and runs[-2][1] == 1 and runs[-2][0] in ("U", "L"):
        ext_char_idx = len(norm) - runs[-1][1] - 1
        if ext_char_idx >= 0 and norm[ext_char_idx] in ("x", "X"):
            return runs[:-2]
    return runs


def _is_phone_3_3_4_runs(runs: Sequence[Tuple[str, int]], norm: str) -> bool:
    core = _strip_optional_phone_ext(runs, norm)
    return (
        len(core) == 5
        and core[0] == ("D", 3)
        and core[1][0] in ("-", ".")
        and core[2] == ("D", 3)
        and core[3][0] in ("-", ".")
        and core[4] == ("D", 4)
    )


def _is_phone_3_4_runs(runs: Sequence[Tuple[str, int]]) -> bool:
    return (
        len(runs) == 3
        and runs[0] == ("D", 3)
        and runs[1][0] in ("-", ".")
        and runs[2] == ("D", 4)
    )


def _is_iso_date_runs(runs: Sequence[Tuple[str, int]]) -> bool:
    return (
        len(runs) == 5
        and runs[0] == ("D", 4)
        and runs[1][0] in ("-", ".")
        and runs[2] == ("D", 2)
        and runs[3][0] in ("-", ".")
        and runs[4] == ("D", 2)
    )


def _is_slash_date_runs(runs: Sequence[Tuple[str, int]]) -> bool:
    if len(runs) != 5:
        return False
    if runs[1][0] not in ("/", "-", ".") or runs[3][0] not in ("/", "-", "."):
        return False
    k0, l0 = runs[0]
    k2, l2 = runs[2]
    k4, l4 = runs[4]
    return k0 == "D" and 1 <= l0 <= 2 and k2 == "D" and 1 <= l2 <= 2 and k4 == "D" and l4 in (2, 4)


def _is_phone_e164(norm: str) -> bool:
    if not norm.startswith("+") or len(norm) < 8:
        return False
    digit_count = 0
    saw_ext = False
    for idx in range(1, len(norm)):
        ch = norm[idx]
        if "0" <= ch <= "9":
            digit_count += 1
        elif ch in ("-", ".") and not saw_ext:
            continue
        elif ch in ("x", "X") and not saw_ext and idx + 1 < len(norm) and digit_count >= 7:
            saw_ext = True
        else:
            return False
    return digit_count >= 7


def _is_email_shape(norm: str) -> bool:
    at_idx = norm.find("@")
    if at_idx <= 0 or at_idx >= len(norm) - 3:
        return False
    if norm.count("@") != 1:
        return False
    local = norm[:at_idx]
    domain = norm[at_idx + 1 :]
    if not any(is_alnum(ch) for ch in local):
        return False
    dot_idx = domain.find(".")
    if dot_idx <= 0 or dot_idx >= len(domain) - 1:
        return False
    after_dot = domain[dot_idx + 1 :]
    return any(is_alnum(ch) for ch in domain[:dot_idx]) and any(is_alnum(ch) for ch in after_dot)


def _is_typed_id_dash_runs(runs: Sequence[Tuple[str, int]]) -> bool:
    if (
        len(runs) == 3
        and runs[0][0] == "U"
        and 1 <= runs[0][1] <= 5
        and runs[1][0] == "-"
        and runs[2][0] == "D"
        and runs[2][1] >= 3
    ):
        return True
    return (
        len(runs) == 5
        and runs[0][0] == "D"
        and 2 <= runs[0][1] <= 4
        and runs[1][0] == "-"
        and runs[2][0] == "U"
        and 2 <= runs[2][1] <= 4
        and runs[3][0] == "-"
        and runs[4][0] == "D"
        and 2 <= runs[4][1] <= 6
    )


def _is_decimal_num_runs(runs: Sequence[Tuple[str, int]]) -> bool:
    return len(runs) == 3 and runs[0][0] == "D" and runs[1][0] == "." and runs[2][0] == "D"


def _is_alpha_hyphen_ti_runs(runs: Sequence[Tuple[str, int]]) -> bool:
    return (
        len(runs) == 5
        and runs[0] == ("U", 1)
        and runs[1][0] == "L"
        and runs[2][0] == "-"
        and runs[3] == ("U", 1)
        and runs[4][0] == "L"
    )


def _is_iban_like(norm: str, total_len: int) -> bool:
    if total_len < 12:
        return False
    if not (
        "A" <= norm[0] <= "Z"
        and "A" <= norm[1] <= "Z"
        and "0" <= norm[2] <= "9"
        and "0" <= norm[3] <= "9"
    ):
        return False
    return all(("A" <= ch <= "Z") or ("0" <= ch <= "9") for ch in norm)


def _is_secret_prefix(norm: str, total_len: int) -> bool:
    for pfx in SECRET_PREFIXES:
        if norm.startswith(pfx) and total_len >= len(pfx) + 6:
            return True
    return False


def _is_keyval_tok(norm: str) -> bool:
    eq_idx = norm.find("=")
    if eq_idx <= 0:
        return False
    lhs = norm[:eq_idx]
    rhs = norm[eq_idx + 1 :]
    return len(rhs) >= 6 and any(is_alnum(ch) for ch in lhs) and is_alnum(rhs[-1])


def _is_url_like(norm: str, has_alpha: bool) -> bool:
    low = norm.lower()
    for pfx in URL_PREFIXES_LOWER:
        if low.startswith(pfx):
            return True
    return ("/" in norm) and has_alpha


def classify_struct_state(raw_token: str, is_bos: bool = False) -> int:
    if not raw_token:
        return ST_NON_CAND
    norm = normalize_token(raw_token)
    total_len = len(norm)

    has_up = False
    has_lo = False
    has_dig = False
    has_sym = False
    has_ent_sym = False
    has_col = 0
    has_nonhex = False
    has_vowel = False
    coarse_trans = 0
    prev_coarse = ""

    for ch in norm:
        if "A" <= ch <= "Z":
            has_up = True
            if ch not in HEX_CHARS:
                has_nonhex = True
            if ch in VOWELS:
                has_vowel = True
        elif "a" <= ch <= "z":
            has_lo = True
            if ch not in HEX_CHARS:
                has_nonhex = True
            if ch in VOWELS:
                has_vowel = True
        elif "0" <= ch <= "9":
            has_dig = True
        elif ch in INTERNAL_CONNECTORS:
            has_sym = True
            if ch in ENT_SYM_CHARS:
                has_ent_sym = True
            if ch == ":":
                has_col += 1
            if ch not in HEX_CHARS:
                has_nonhex = True
        else:
            return ST_NON_CAND
        cc = _coarse_class(ch)
        if prev_coarse and cc != prev_coarse:
            coarse_trans = min(4, coarse_trans + 1)
        prev_coarse = cc

    has_alpha = has_up or has_lo
    if not (has_alpha or has_dig):
        return ST_NON_CAND

    runs = _build_runs(norm)

    if _is_email_shape(norm):
        return ST_EMAIL
    if _is_hex_pair_seq(norm, ":") or _is_hex_pair_seq(norm, "-"):
        return ST_MAC
    if has_col >= 2 and total_len >= 6 and all(ch in HEX_CHARS or ch == ":" for ch in norm):
        return ST_IPV6
    if _is_ipv4_runs(runs):
        return ST_IPV4
    if _is_ssn_dash_runs(runs):
        return ST_SSN_DASH
    if _is_card_dash_runs(runs):
        return ST_CARD_DASH
    if _is_phone_e164(norm):
        return ST_PHONE_E164
    if _is_phone_3_3_4_runs(runs, norm):
        return ST_PHONE_3_3_4
    if _is_phone_3_4_runs(runs):
        return ST_PHONE_3_4
    if _is_iso_date_runs(runs):
        return ST_ISO_DATE
    if _is_slash_date_runs(runs):
        return ST_SLASH_DATE
    if _is_url_like(norm, has_alpha):
        return ST_URL_LIKE
    if _is_secret_prefix(norm, total_len):
        return ST_SECRET_PFX
    if _is_keyval_tok(norm):
        return ST_KEYVAL_TOK
    if _is_iban_like(norm, total_len):
        return ST_IBAN_LIKE
    if _is_typed_id_dash_runs(runs):
        return ST_TYPED_ID_DASH

    if has_dig and not has_alpha and not has_sym:
        if total_len == 16:
            return ST_CARD_RAW
        if total_len == 15:
            return ST_DIGITS_15
        if 13 <= total_len <= 14 or total_len >= 17:
            return ST_DIGITS_13_14
        if 8 <= total_len <= 12:
            return ST_DIGITS_8_12
        if 6 <= total_len <= 7:
            return ST_DIGITS_6_7
        if total_len == 5:
            return ST_DIGITS_5
        if total_len == 4:
            if norm.startswith("19") or norm.startswith("20"):
                return ST_YEAR_4
            return ST_DIGITS_4
        if total_len == 3:
            return ST_DIGITS_3
        return ST_DIGITS_1_2

    if _is_decimal_num_runs(runs):
        return ST_DECIMAL_NUM

    if has_dig and not has_alpha and total_len >= 6 and all(ch in "0123456789-" for ch in norm) and "-" in norm:
        return ST_DIGITS_DASH

    if not has_alpha:
        return ST_NON_CAND

    if has_alpha and has_dig:
        if has_ent_sym and total_len >= 8 and (coarse_trans >= 4 or (has_up and coarse_trans >= 3)):
            return ST_ENT_HIGH_SYM
        if has_up and has_lo and total_len >= 8 and coarse_trans >= 3:
            return ST_ENT_HIGH_MIXED
        if not has_nonhex and total_len >= 12:
            return ST_ENT_HEX_LONG
        if has_up and not has_lo and not has_sym:
            if total_len >= 11:
                return ST_UP_ALNUM_LONG
            if 5 <= total_len <= 10:
                return ST_UP_ALNUM_MED
        if not has_vowel and not has_sym and total_len >= 7:
            return ST_ENT_VOWELLESS_ALNUM
        return ST_ALNUM_LOW_ENT

    if has_alpha and has_sym:
        if _is_alpha_hyphen_ti_runs(runs):
            return ST_ALPHA_HYPHEN_TI
        return ST_ALPHA_SYM

    if has_up and not has_lo:
        if total_len >= 2:
            return ST_ALPHA_UPPER
        return ST_ALPHA_TI_BOS if is_bos else ST_ALPHA_TI_MID
    if has_lo and not has_up:
        return ST_ALPHA_LOWER
    if "A" <= norm[0] <= "Z" and all("a" <= ch <= "z" for ch in norm[1:]):
        return ST_ALPHA_TI_BOS if is_bos else ST_ALPHA_TI_MID
    return ST_ALPHA_CAMEL


def is_pure_alpha_token(raw_token: str) -> bool:
    return bool(raw_token) and all(is_letter(ch) for ch in raw_token)


def tokenize(text: str) -> List[Token]:
    tokens: List[Token] = []
    n = len(text)
    i = 0
    at_bos = True

    while i < n:
        ch = text[i]
        starts_e164 = ch == "+" and i + 1 < n and is_digit(text[i + 1])
        starts_und = ch == "_" and i + 2 < n and is_alnum(text[i + 1]) and is_alnum(text[i + 2])
        if is_alnum(ch) or starts_e164 or starts_und:
            start = i
            i += 1
            while i < n:
                cur = text[i]
                if is_alnum(cur):
                    i += 1
                    continue
                if cur == ":" and i + 2 < n and text[i + 1] == "/" and text[i + 2] == "/" and i + 3 < n and is_alnum(text[i + 3]):
                    i += 3
                    continue
                if cur == ":":
                    prev_ch = text[i - 1]
                    if is_alnum(prev_ch) or prev_ch == ":":
                        col_end = i
                        while col_end < n and text[col_end] == ":":
                            col_end += 1
                        if (col_end - i) <= 3 and col_end < n and is_alnum(text[col_end]):
                            i = col_end
                            continue
                    break
                if cur in NON_COLON_CONNECTORS:
                    prev_ch = text[i - 1]
                    next_ch = text[i + 1] if i + 1 < n else ""
                    if is_alnum(prev_ch) and is_alnum(next_ch):
                        i += 1
                        continue
                    if (
                        cur in "$#@"
                        and not is_alnum(next_ch)
                        and (i - start) >= 2
                        and is_alnum(prev_ch)
                        and is_alnum(text[i - 2])
                    ):
                        i += 1
                        break
                    break
                break
            raw = text[start:i]
            st = classify_struct_state(raw, is_bos=at_bos)
            tokens.append(Token(
                text=raw,
                start=start,
                end=i,
                is_bos=at_bos,
                is_punct=False,
                punct_kind="",
                struct_state=st,
            ))
            at_bos = False
            continue

        if ch in PUNCT_CHARS:
            kind = classify_punct_kind(ch)
            tokens.append(Token(
                text=ch,
                start=i,
                end=i + 1,
                is_bos=at_bos,
                is_punct=True,
                punct_kind=kind,
                struct_state=ST_NON_CAND,
            ))
            if ch in SENT_END_CHARS:
                at_bos = True
            elif ch not in OPEN_WRAP_CHARS:
                at_bos = False
            i += 1
            continue

        i += 1

    return tokens
