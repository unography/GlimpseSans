from __future__ import annotations

import string
from typing import Dict, List, Optional, Sequence, Set, Tuple

from fontTools.ttLib import TTFont
from fontTools.ttLib.tables import otTables as ot

from glimpsesans.ot_primitives import (
    LF_IGNORE_BASE_GLYPHS,
    LF_IGNORE_MARKS,
    OTLBuilder,
    chunk_ligature_subst,
    chunk_multiple_subst,
    emit_trash_cleanup,
)
from glimpsesans.spec import LATIN_ALL_NER_CHARS, visual_spec_from_model
from glimpsesans.struct_fst import (
    NUM_STRUCT_STATES,
    OPEN_WRAP_CHARS,
    PUNCT_CHARS,
    PUNCT_TOKEN_KINDS,
    SECRET_PREFIXES,
    SENT_END_CHARS,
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
    URL_PREFIXES_LOWER,
    classify_punct_kind,
)
from glimpsesans.xor_filter import LATIN_ALL_CASE_MAP

BIT_WEIGHTS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
MAX_HASH_PASSES: int = 15
PAIR_LIG_CHUNK: int = 3450
LUT_MULTI_CHUNK: int = 5500
CTX_LIG_CHUNK: int = 1850
REDACT_SINGLE_SUBST_CHUNK: int = 10000
REDACT_HOST_TRASH_CHUNK: int = 2500
REDACT_TRASH_FOLD_PASSES: int = 8

SCORE_DELTAS_D6: Tuple[int, ...] = (-4, -3, -2, -1, 1, 2, 3, 4)

_MAX_LEN_BUCKET: int = 17
_MAX_DIGIT_RUN: int = 7
_MAX_UPPER_RUN: int = 6
_MAX_DIGIT_CNT: int = 7
_MAX_CT_CNT: int = 4

_SEP_TOKEN_NAMES: Tuple[str, ...] = (
    "dot", "dash", "col", "sl", "at", "und", "plus", "dol", "eq", "oth",
)


def word_glyph_name(state_id: int) -> str:
    return f"gl_w_{state_id:04d}"


def struct_glyph_name(state_id: int) -> str:
    return f"gl_stf_{state_id:02d}"


def bucket_glyph_name(index: int) -> str:
    return f"xb_{index:05d}"


def hash_glyph_name(hash_idx: int, value: int) -> str:
    return f"gl_h{hash_idx}_{value:03d}"


def bigram_hash_glyph_name(hash_idx: int, value: int) -> str:
    return f"gl_bh{hash_idx}_{value:03d}"


def word_char_glyph_name(hash_idx: int, ch: str) -> str:
    return f"gl_wc{hash_idx}_{ch}"


def score_glyph_name(class_idx: int, value: int) -> str:
    return f"gl_sc{class_idx}_{value:03d}"


def tree_reg_glyph_name(bits: int) -> str:
    return f"gl_tr_{bits:03d}"


def bio_score_glyph_name(value: int) -> str:
    return f"gl_bsc_{value:02d}"


def leaf_vote_glyph_name(delta: int) -> str:
    return f"gl_lv_m{-delta}" if delta < 0 else f"gl_lv_p{delta}"


def pack_capitalized_word_id(gz: int, shape: int, affix: int, num_sh: int, num_af: int) -> int:
    return ((gz * num_sh) + shape) * num_af + affix


def pack_lowercase_word_id(
    gz: int,
    lcp: int,
    affix: int,
    lc_offset: int,
    num_lcp: int,
    num_af: int,
) -> int:
    return lc_offset + ((gz * num_lcp) + lcp) * num_af + affix


def parse_feature_spec(feature_name: str) -> Tuple[str, int]:
    stripped = feature_name.strip()
    for prefix in ("stf", "bg", "p1", "p2", "w"):
        if stripped.startswith(prefix):
            rest = stripped[len(prefix) :].strip()
            if rest.startswith("[") and rest.endswith("]"):
                rest = rest[1:-1].strip()
            elif rest.startswith("_"):
                rest = rest[1:].strip()
            return prefix, int(rest)
    raise ValueError(f"Unknown tree feature name: {feature_name!r}")


def _used_gzlc_indices(num_gz: int, num_lcp: int) -> List[int]:
    out = [0]
    for gz in range(1, num_gz):
        for lcp in range(num_lcp):
            out.append(gz * num_lcp + lcp)
    return out


def _pair_p1_tier(t_a: int, t_b: int) -> int:
    if t_a == 0 and t_b == 0:
        return 0
    if t_a >= t_b:
        tier = 4 if (t_a == 3 and t_b == 0) else t_a
        return tier
    tier = 4 if (t_b == 3 and t_a == 0) else t_b
    return 4 + tier


def _merge_p1_groups(
    code_a: int,
    code_b: int,
    offset_b: int,
) -> Tuple[int, int]:
    if code_a == 0 and code_b == 0:
        return 0, 0
    if code_a == 0:
        cb = (code_b - 1) // 4
        tb = ((code_b - 1) % 4) + 1
        return offset_b + cb, tb
    if code_b == 0:
        ca = (code_a - 1) // 4
        ta = ((code_a - 1) % 4) + 1
        return ca, ta
    ca = (code_a - 1) // 4
    ta = ((code_a - 1) % 4) + 1
    cb = (code_b - 1) // 4
    tb = ((code_b - 1) % 4) + 1
    if ta >= tb:
        win_t = 3 if (ta == 4 and tb == 4) else ta
        return ca, win_t
    return offset_b + cb, tb


def _pair_margin_win(m_a: int, m_b: int) -> int:
    if m_a == 0 and m_b == 0:
        return 0
    return m_a if m_a >= m_b else 15 + m_b


def _pair_margin_decode(w: int) -> Tuple[int, int]:
    if w == 0:
        return 0, 0
    if w <= 15:
        return 0, w
    return 1, w - 15


def _extract_model_params(model: dict) -> dict:
    vspec = visual_spec_from_model(model)
    class_keys = tuple(f.key for f in vspec.families)
    class_labels = tuple(str(c) for c in model.get("classes", [b.label for b in vspec.badges]))
    num_classes = len(class_keys)
    if num_classes < 2 or num_classes > 8 or len(class_labels) != num_classes:
        raise ValueError(f"Expected 2..8 matching classes, got keys={len(class_keys)} labels={len(class_labels)}")
    fam_to_badge = {b.family: b.glyph_name for b in vspec.badges}
    disable_feat = vspec.disable_feature
    hrec_feat = vspec.extra_features[0] if vspec.extra_features else ""
    redact_feat = vspec.redact_feature
    hide_badges_feat = vspec.hide_badges_feature
    class_disable_features = vspec.class_disable_features

    ux = model["unigram_xor"]
    bx = model["bigram_xor"]
    primes = [int(x) for x in ux["primes"]]
    mults = [int(x) for x in ux["mults"]]
    u_seeds = [int(x) for x in ux["seeds"]]
    b_seeds = [int(x) for x in bx["seeds"]]
    if u_seeds != b_seeds:
        raise ValueError(f"Unigram and bigram seeds must match: {u_seeds} vs {b_seeds}")
    u_hi_bits = int(ux["hi_bits"])
    u_lo_bits = int(ux["lo_bits"])
    u_xlc_bits = int(ux["xlc_bits"])
    b_hi_bits = int(bx["hi_bits"])
    b_lo_bits = int(bx["lo_bits"])
    b_xlc_bits = int(bx["xlc_bits"])
    if (u_hi_bits, u_lo_bits, u_xlc_bits) != (6, 5, 4):
        raise ValueError(f"Expected 15-bit unigram XOR (6, 5, 4), got {(u_hi_bits, u_lo_bits, u_xlc_bits)}")
    if (b_hi_bits, b_lo_bits, b_xlc_bits) != (6, 5, 4):
        raise ValueError(f"Expected 15-bit bigram XOR (6, 5, 4), got {(b_hi_bits, b_lo_bits, b_xlc_bits)}")
    part_sizes = [int(x) for x in ux["partition_sizes"]]

    wt = model["word_tape"]
    ct = model["context_triggers"]
    af = model["affix_rules"]
    p1 = model["p1_spec"]
    p1_active_states = 1 + num_classes * 4
    p1_total = int(p1.get("total_states", p1_active_states + 15))
    p1_bin_edges = {c: [int(x) for x in p1["bin_edges"][c]] for c in class_labels}
    p1_non_cand_map = {str(k): int(v) for k, v in p1["non_cand_map"].items()}

    thr_raw = model["thresholds"]
    thr = {c: int(thr_raw[c]) for c in class_labels}
    crf_raw = model["crf"]

    return {
        "num_classes": num_classes,
        "class_keys": class_keys,
        "class_labels": class_labels,
        "fam_to_badge": fam_to_badge,
        "disable_feat": disable_feat,
        "hrec_feat": hrec_feat,
        "redact_feat": redact_feat,
        "hide_badges_feat": hide_badges_feat,
        "class_disable_features": class_disable_features,
        "primes": primes,
        "mults": mults,
        "seeds": u_seeds,
        "b_seeds": b_seeds,
        "part_sizes": part_sizes,
        "b_max": max(part_sizes),
        "u_luts": [ux["lut1"], ux["lut2"], ux["lut3"]],
        "b_luts": [bx["lut1"], bx["lut2"], bx["lut3"]],
        "u_hi_bits": u_hi_bits,
        "u_lo_bits": u_lo_bits,
        "u_xlc_bits": u_xlc_bits,
        "b_hi_bits": b_hi_bits,
        "b_lo_bits": b_lo_bits,
        "b_xlc_bits": b_xlc_bits,
        "u_num_cls": int(ux["num_classes"]),
        "b_num_cls": int(bx["num_classes"]),
        "cap_num_gz": int(wt["cap_num_gz"]),
        "cap_num_sh": int(wt["cap_num_sh"]),
        "cap_num_af": int(wt["cap_num_af"]),
        "cap_total": int(wt["cap_total"]),
        "lc_cand_offset": int(wt["lc_cand_offset"]),
        "lc_num_lcp": int(wt["lc_num_lcp"]),
        "lc_cand_total": int(wt["lc_cand_total"]),
        "ctx_offset": int(wt["ctx_offset"]),
        "ctx_count": int(wt["ctx_count"]),
        "total_states": int(wt["total_states"]),
        "bos_id": int(wt["bos_id"]),
        "ct_fixed": {str(k): int(v) for k, v in ct["fixed"].items()},
        "ct_other_id": int(ct["other_id"]),
        "ct_words": {str(w).lower(): int(wid) for w, wid in ct["word_to_id"].items()},
        "ct_ci_words": {str(w).lower(): int(wid) for w, wid in ct.get("ci_word_to_id", {}).items()},
        "default_cluster": int(af["default_cluster"]),
        "non_ent_cluster": int(af["non_ent_cluster"]),
        "short_cluster": int(af["short_cluster"]),
        "short_len_max": int(af["short_len_max"]),
        "non_ent_suffixes": [str(w).lower() for w in af["non_ent_suffixes"]],
        "suffixes": [(str(s).lower(), int(c)) for s, c in af["suffixes"]],
        "prefixes": [(str(px).lower(), int(c)) for px, c in af["prefixes"]],
        "p1_active_states": p1_active_states,
        "p1_total": p1_total,
        "p1_bin_edges": p1_bin_edges,
        "p1_non_cand_map": p1_non_cand_map,
        "pass1_trees": list(model["pass1_trees"]["trees"]),
        "pass2_trees": list(model["pass2_trees"]["trees"]),
        "bio_trees": list(model["bio"]["trees"]),
        "bio_split_thr": int(model["bio"]["split_thr"]),
        "thr": thr,
        "hyst_gap": int(crf_raw["hyst_gap"]),
        "hrec_shift": int(crf_raw["hrec_shift"]),
        "hysteresis_same_class": bool(crf_raw.get("hysteresis_same_class", True)),
        "bridge_hyphen": bool(crf_raw.get("bridge_hyphen", True)),
        "bridge_amp_class_indices": tuple(int(x) for x in crf_raw.get("bridge_amp_class_indices", ())),
        "bridge_phone_parens_class_indices": tuple(int(x) for x in crf_raw.get("bridge_phone_parens_class_indices", ())),
        "bridge_comma_class_indices": tuple(int(x) for x in crf_raw.get("bridge_comma_class_indices", ())),
        "bridge_initial_dot_class_indices": tuple(int(x) for x in crf_raw.get("bridge_initial_dot_class_indices", ())),
    }


def collect_mark_glyph_names(model: dict) -> List[str]:
    p = _extract_model_params(model)
    num_classes = p["num_classes"]
    used_pf = sorted({c for _, c in p["prefixes"] if 0 <= c < p["cap_num_af"]})
    used_gzlc = _used_gzlc_indices(p["cap_num_gz"], p["lc_num_lcp"])

    names: List[str] = [
        "gl_tk_m", "gl_url_sl", "gl_td_m", "gl_ts_m", "gl_tk_e", "gl_tk_end_pa", "gl_tk_end_st",
        "gl_tk_pa", "gl_tk_st", "gl_rk_s", "gl_rk_e", "gl_we", "gl_bos_0", "gl_bos_1",
        "gl_lw_s", "gl_lw_e", "gl_sh_lc", "gl_m_lcmix", "gl_tk_end_lc_cm",
        "gl_st_bos", "gl_st_mid", "gl_st_ti_bos", "gl_st_ti_mid",
        "gl_st_up_bos", "gl_st_up_mid", "gl_st_cm",
        "gl_mk_u", "gl_mk_l", "gl_af_init", "gl_pf_init",
        "gl_cc_a", "gl_cc_d", "gl_cc_s",
        "gl_m_up", "gl_m_lo", "gl_m_dig", "gl_m_sym", "gl_m_esym",
        "gl_m_nhex", "gl_m_vwl", "gl_m_sl", "gl_m_alnum", "gl_m_x", "gl_m_nds",
        "gl_m_em_ok", "gl_m_em_bad", "gl_m_ne164", "gl_m_mac_ok",
        "gl_m_url_pfx", "gl_m_sec_pfx", "gl_m_kv_ok", "gl_m_iban_ok",
        "gl_m_yr_ok",
        "gl_fu_0", "gl_fu_1", "gl_fl_0", "gl_fl_1", "gl_fd_0", "gl_fd_1",
        "gl_fs_0", "gl_fs_1", "gl_fe_0", "gl_fe_1", "gl_fnh_0", "gl_fnh_1",
        "gl_fv_0", "gl_fv_1", "gl_fsl_0", "gl_fsl_1", "gl_fc2_0", "gl_fc2_1",
        "gl_fne_0", "gl_fne_1", "gl_fnd_0", "gl_fnd_1",
        "gl_stf_cand", "gl_stf_pad", "gl_rl_1", "gl_rl_2",
        "gl_bsep", "gl_bg_bar", "gl_gz_fail", "gl_lo_ok", "gl_lo_fail", "gl_xlc_fail",
        "gl_lm", "gl_bm", "gl_sp_bar", "gl_trash",
    ]
    names.extend(f"gl_rs_{sn}" for sn in _SEP_TOKEN_NAMES)
    names.extend(f"gl_rd_{k}" for k in range(1, _MAX_DIGIT_RUN + 1))
    names.extend(f"gl_ru_{k}" for k in range(1, _MAX_UPPER_RUN + 1))
    names.extend(f"gl_ln_{k:02d}" for k in range(1, _MAX_LEN_BUCKET + 1))
    names.extend(f"gl_dc_{k}" for k in range(1, _MAX_DIGIT_CNT + 1))
    names.extend(f"gl_ct_{k}" for k in range(1, _MAX_CT_CNT + 1))

    names.extend(f"gl_hd_{c}" for c in string.ascii_uppercase)
    names.extend(f"gl_lhd_{c}" for c in string.ascii_uppercase)
    names.extend(f"gl_cu_{c}" for c in string.ascii_uppercase)
    names.extend(f"gl_cl_{c}" for c in string.ascii_lowercase)
    names.extend(f"gl_sh_{i}" for i in range(p["cap_num_sh"]))
    names.extend(f"gl_af_{i}" for i in range(p["cap_num_af"]))
    names.extend(f"gl_pf_{i}" for i in used_pf)

    for j in range(6):
        pj = p["primes"][j]
        names.extend(hash_glyph_name(j, s) for s in range(pj))
        names.extend(bigram_hash_glyph_name(j, s) for s in range(pj))
        names.extend(word_char_glyph_name(j, c) for c in string.ascii_lowercase)
    for j in (0, 2, 4):
        names.extend(f"gl_bb{j}_{bit}" for bit in BIT_WEIGHTS)
    names.extend(bucket_glyph_name(k) for k in range(p["b_max"]))
    names.extend(f"gl_xhi_{i:02d}" for i in range(1 << p["u_hi_bits"]))
    names.extend(f"gl_xlo_{i:02d}" for i in range(1 << p["u_lo_bits"]))
    names.extend(f"gl_xlc_{i:02d}" for i in range(1 << p["u_xlc_bits"]))
    names.extend(f"gl_tag_hi_{i}" for i in range(4))
    names.extend(f"gl_tag_lo_{i:02d}" for i in range(32))
    names.extend(f"gl_tag_lc_{i}" for i in range(4))
    names.extend(f"gl_btag_hi_{i}" for i in range(4))
    names.extend(f"gl_btag_lo_{i:02d}" for i in range(32))
    names.extend(f"gl_btag_lc_{i:02d}" for i in range(16))
    names.extend(f"gl_gz_cand_{i}" for i in range(p["u_num_cls"]))
    names.extend(f"gl_gz_tmp_{i}" for i in range(p["u_num_cls"]))
    names.extend(f"gl_lcp_cand_{i}" for i in range(p["lc_num_lcp"]))
    names.extend(f"gl_gzlc_{idx:02d}" for idx in used_gzlc)
    names.extend(f"gl_gze_{idx:02d}" for idx in used_gzlc)
    names.extend(f"gl_bg_cand_{i}" for i in range(p["b_num_cls"]))
    names.append("gl_bg_fail")
    names.extend(f"gl_bg_raw_{i}" for i in range(p["b_num_cls"]))
    names.extend(f"gl_bg_{i}" for i in range(p["b_num_cls"]))

    names.extend(word_glyph_name(i) for i in range(p["total_states"]))
    names.extend(struct_glyph_name(i) for i in range(NUM_STRUCT_STATES))

    for class_idx in range(num_classes):
        names.extend(score_glyph_name(class_idx, v) for v in range(128))
        names.extend(f"gl_p1b{class_idx}_{b}" for b in range(4))
        names.extend(f"gl_m{class_idx}_{m:02d}" for m in range(16))
    names.extend(tree_reg_glyph_name(k) for k in range(128))
    names.extend(leaf_vote_glyph_name(d) for d in SCORE_DELTAS_D6)

    num_pairs = (num_classes + 1) // 2
    for pair_idx in range(num_pairs):
        names.extend(f"gl_p1p{pair_idx}_{k}" for k in range(9))
        names.extend(f"gl_p2p{pair_idx}_{k:02d}" for k in range(31))
    names.extend(f"gl_p1m_{k:02d}" for k in range(17))
    names.extend(f"gl_p1_{i:02d}" for i in range(p["p1_total"]))
    names.extend(f"gl_p2m_{k:02d}" for k in range(61))
    if num_pairs >= 4:
        names.extend(f"gl_p1m2_{k:02d}" for k in range(17))
        names.extend(f"gl_p2m2_{k:02d}" for k in range(121))
    names.append("gl_p2_0")
    names.append("gl_p2_pad")
    for c_i in range(1, num_classes + 1):
        names.append(f"gl_p2_{c_i}")
        names.append(f"gl_p2_w{c_i}")

    names.extend(bio_score_glyph_name(v) for v in range(64))
    names.extend(["gl_bio_split", "gl_bio_cont"])
    names.append("gl_v_O")
    for c_i in range(1, num_classes + 1):
        names.append(f"gl_v_B_{c_i}")
        names.append(f"gl_v_I_{c_i}")

    seen: Set[str] = set()
    return [n for n in names if not (n in seen or seen.add(n))]


def attach_tables(
    font: TTFont,
    model: dict,
    base_cmap: Optional[Dict[str, str]] = None,
) -> None:
    p = _extract_model_params(model)
    num_classes: int = p["num_classes"]
    class_keys: Tuple[str, ...] = p["class_keys"]
    class_labels: Tuple[str, ...] = p["class_labels"]

    glyph_map = font.getReverseGlyphMap()
    full_cmap = font.getBestCmap() or {}
    if base_cmap is None:
        base_cmap = {chr(cp): gname for cp, gname in full_cmap.items()}
    builder = OTLBuilder(font, glyph_map)

    upper_chars = string.ascii_uppercase
    lower_chars = string.ascii_lowercase

    def glyph_for(ch: str) -> Optional[str]:
        gname = base_cmap.get(ch) or full_cmap.get(ord(ch))
        return gname if gname and gname in glyph_map else None

    def glyphs_for(chars: str) -> List[str]:
        return [gname for ch in chars if (gname := glyph_for(ch)) is not None]

    latin_all_cps = {ord(ch) for ch in LATIN_ALL_NER_CHARS}
    fold_up_map: Dict[str, str] = {}
    fold_lo_map: Dict[str, str] = {}
    for cp in sorted(latin_all_cps):
        gname = full_cmap.get(cp)
        if not gname or gname not in glyph_map:
            continue
        folded_case = LATIN_ALL_CASE_MAP.get(cp)
        if not folded_case:
            continue
        if folded_case.isupper():
            fold_up_map[gname] = folded_case
        else:
            fold_lo_map[gname] = folded_case
    for c in upper_chars:
        if (gname := glyph_for(c)) is not None:
            fold_up_map[gname] = c
    for c in lower_chars:
        if (gname := glyph_for(c)) is not None:
            fold_lo_map[gname] = c

    ascii_up = glyphs_for(upper_chars)
    ascii_lo = glyphs_for(lower_chars)
    alpha_up = list(fold_up_map.keys())
    alpha_lo = list(fold_lo_map.keys())
    alpha_all = list(dict.fromkeys(alpha_up + alpha_lo))
    digit_g = glyphs_for(string.digits)
    alnum_all = list(dict.fromkeys(alpha_all + digit_g))
    latin_all = [g for g in list(fold_up_map) + list(fold_lo_map) if g not in set(ascii_up + ascii_lo)]
    extra_alpha_g = sorted({
        g for cp, g in full_cmap.items()
        if chr(cp).isalpha() and g in glyph_map and g not in set(alpha_all)
    })

    badge_glyphs_all = sorted(g for g in glyph_map if g.startswith("badge_"))
    base_all = [g for g in base_cmap.values() if g in glyph_map]
    space_g = glyphs_for(" ")
    dot_g = glyphs_for(".")
    dash_g = glyphs_for("-–")
    hyphen_g = glyphs_for("-–—")
    colon_g = glyphs_for(":")
    slash_g = glyphs_for("/")
    at_g = glyphs_for("@")
    und_g = glyphs_for("_")
    plus_g = glyphs_for("+")
    dol_g = glyphs_for("$")
    eq_g = glyphs_for("=")
    comma_g = glyphs_for(",")
    amp_g = glyphs_for("&")
    hash_g = glyphs_for("#")
    bang_g = glyphs_for("!")
    pct_g = glyphs_for("%")
    tilde_g = glyphs_for("~")
    open_paren_g = glyphs_for("(")
    close_paren_g = glyphs_for(")")
    oth_conn_g = list(dict.fromkeys(hash_g + bang_g + amp_g + pct_g + tilde_g))
    trail_sym_g = list(dict.fromkeys(dol_g + hash_g + at_g))
    non_col_conn_g = list(dict.fromkeys(dot_g + dash_g + at_g + slash_g + und_g + plus_g + dol_g + eq_g + oth_conn_g))
    internal_conn_g = list(dict.fromkeys(non_col_conn_g + colon_g))
    ent_sym_g = list(dict.fromkeys(und_g + dol_g + plus_g + dash_g + dot_g + slash_g))
    tok_any_g = list(dict.fromkeys(alnum_all + internal_conn_g))

    hex_up_g = [g for g, ch in fold_up_map.items() if ch in "ABCDEF"]
    hex_lo_g = [g for g, ch in fold_lo_map.items() if ch in "abcdef"]
    hex_all_g = list(dict.fromkeys(digit_g + hex_up_g + hex_lo_g))
    nonhex_up_g = [g for g, ch in fold_up_map.items() if ch not in "ABCDEF"]
    nonhex_lo_g = [g for g, ch in fold_lo_map.items() if ch not in "abcdef"]
    vowel_up_g = [g for g, ch in fold_up_map.items() if ch in "AEIOUY"]
    vowel_lo_g = [g for g, ch in fold_lo_map.items() if ch in "aeiouy"]
    x_any_g = [g for g, ch in fold_up_map.items() if ch == "X"] + [g for g, ch in fold_lo_map.items() if ch == "x"]

    ch_to_glyphs_up: Dict[str, List[str]] = {c: [] for c in upper_chars}
    ch_to_glyphs_lo: Dict[str, List[str]] = {c: [] for c in lower_chars}
    for g, ch in fold_up_map.items():
        ch_to_glyphs_up[ch].append(g)
    for g, ch in fold_lo_map.items():
        ch_to_glyphs_lo[ch].append(g)

    def ci_glyphs(ch: str) -> List[str]:
        if ch.isalpha():
            return ch_to_glyphs_up[ch.upper()] + ch_to_glyphs_lo[ch.lower()]
        return glyphs_for(ch)

    def exact_glyphs(ch: str) -> List[str]:
        if "A" <= ch <= "Z":
            return ch_to_glyphs_up[ch]
        if "a" <= ch <= "z":
            return ch_to_glyphs_lo[ch]
        if ch == "-":
            return dash_g
        return glyphs_for(ch)

    family_suffixes: Tuple[str, ...] = tuple(f".{fk}" for fk in class_keys)
    styled_all = [g for g in glyph_map if any(g.endswith(sfx) for sfx in family_suffixes)]
    styled_all_set = set(styled_all)

    fx = p["ct_fixed"]
    w_other = word_glyph_name(p["ct_other_id"])
    w_bos = word_glyph_name(p["bos_id"])
    w_struct_cand = word_glyph_name(fx.get("STRUCT_CAND", p["ct_other_id"]))
    punct_kind_to_w: Dict[str, str] = {
        k: word_glyph_name(fx[k]) if k in fx else (w_bos if k == "BOS" else w_other)
        for k in PUNCT_TOKEN_KINDS
    }

    gl_hd = [f"gl_hd_{c}" for c in upper_chars]
    gl_cu = [f"gl_cu_{c}" for c in upper_chars]
    gl_cl = [f"gl_cl_{c}" for c in lower_chars]
    gl_cap_active = gl_hd + gl_cu + gl_cl
    gl_st_all = [
        "gl_st_bos", "gl_st_mid", "gl_st_ti_bos", "gl_st_ti_mid",
        "gl_st_up_bos", "gl_st_up_mid", "gl_st_cm",
    ]
    gl_sh_all = [f"gl_sh_{i}" for i in range(p["cap_num_sh"])] + ["gl_sh_lc"]
    gl_af_all = [f"gl_af_{i}" for i in range(p["cap_num_af"])]
    gl_stf_all = [struct_glyph_name(i) for i in range(NUM_STRUCT_STATES)]
    gl_stf_tape = gl_stf_all + ["gl_stf_pad"]
    gl_w_all = [word_glyph_name(i) for i in range(p["total_states"])]
    gl_h_groups = [[hash_glyph_name(j, s) for s in range(p["primes"][j])] for j in range(6)]
    gl_bh_groups = [[bigram_hash_glyph_name(j, s) for s in range(p["primes"][j])] for j in range(6)]
    gl_wc_groups = [[word_char_glyph_name(j, c) for c in lower_chars] for j in range(6)]
    gl_xhi_all = [f"gl_xhi_{i:02d}" for i in range(1 << p["u_hi_bits"])]
    gl_bxhi_all = [f"gl_xhi_{i:02d}" for i in range(1 << p["b_hi_bits"])]
    gl_xlo_all = [f"gl_xlo_{i:02d}" for i in range(1 << p["u_lo_bits"])]
    gl_xlc_all = [f"gl_xlc_{i:02d}" for i in range(1 << p["u_xlc_bits"])]
    gl_tag_hi_all = [f"gl_tag_hi_{i}" for i in range(4)]
    gl_tag_lo_all = [f"gl_tag_lo_{i:02d}" for i in range(32)]
    gl_tag_lc_all = [f"gl_tag_lc_{i}" for i in range(4)]
    gl_btag_hi_all = [f"gl_btag_hi_{i}" for i in range(4)]
    gl_btag_lo_all = [f"gl_btag_lo_{i:02d}" for i in range(32)]
    gl_btag_lc_all = [f"gl_btag_lc_{i:02d}" for i in range(16)]
    gl_gz_cand_all = [f"gl_gz_cand_{i}" for i in range(p["u_num_cls"])]
    gl_gz_tmp_all = [f"gl_gz_tmp_{i}" for i in range(p["u_num_cls"])]
    gl_lcp_cand_all = [f"gl_lcp_cand_{i}" for i in range(p["lc_num_lcp"])]
    used_gzlc = _used_gzlc_indices(p["cap_num_gz"], p["lc_num_lcp"])
    gl_gzlc_all = [f"gl_gzlc_{idx:02d}" for idx in used_gzlc]
    gl_gze_all = [f"gl_gze_{idx:02d}" for idx in used_gzlc]
    gl_bg_cand_all = [f"gl_bg_cand_{i}" for i in range(p["b_num_cls"])]
    gl_bg_raw_all = [f"gl_bg_raw_{i}" for i in range(p["b_num_cls"])]
    gl_bg_all = [f"gl_bg_{i}" for i in range(p["b_num_cls"])]
    gl_p1_all = [f"gl_p1_{i:02d}" for i in range(p["p1_total"])]
    gl_p2_strong = [f"gl_p2_{c}" for c in range(1, num_classes + 1)]
    gl_p2_weak = [f"gl_p2_w{c}" for c in range(1, num_classes + 1)]
    gl_p2_active = gl_p2_strong + gl_p2_weak
    gl_p2_all = ["gl_p2_0"] + gl_p2_active
    gl_p2_tape = gl_p2_all + ["gl_p2_pad"]
    gl_sc_groups = [[score_glyph_name(c, v) for v in range(128)] for c in range(num_classes)]
    gl_tr_all = [tree_reg_glyph_name(k) for k in range(128)]
    gl_lv_all = [leaf_vote_glyph_name(d) for d in SCORE_DELTAS_D6]
    gl_biosc_all = [bio_score_glyph_name(v) for v in range(64)]
    gl_v_active = [f"gl_v_B_{c}" for c in range(1, num_classes + 1)] + [f"gl_v_I_{c}" for c in range(1, num_classes + 1)]

    gl_rd_all = [f"gl_rd_{k}" for k in range(1, _MAX_DIGIT_RUN + 1)]
    gl_ru_all = [f"gl_ru_{k}" for k in range(1, _MAX_UPPER_RUN + 1)]
    gl_rs_all = [f"gl_rs_{sn}" for sn in _SEP_TOKEN_NAMES]
    gl_skel_all = gl_rd_all + gl_ru_all + ["gl_rl_1", "gl_rl_2"] + gl_rs_all + ["gl_rk_s", "gl_rk_e"]
    gl_ln_all = [f"gl_ln_{k:02d}" for k in range(1, _MAX_LEN_BUCKET + 1)]
    gl_dc_all = [f"gl_dc_{k}" for k in range(1, _MAX_DIGIT_CNT + 1)]
    gl_ct_all = [f"gl_ct_{k}" for k in range(1, _MAX_CT_CNT + 1)]
    gl_cc_all = ["gl_cc_a", "gl_cc_d", "gl_cc_s"]

    ms_tok_prop = builder.add_mark_set(["gl_tk_m", "gl_url_sl"])
    ms_tok_end = builder.add_mark_set(["gl_tk_m", "gl_tk_e", "gl_tk_end_pa", "gl_tk_end_st", "gl_tk_pa", "gl_tk_st", "gl_rk_s", "gl_rk_e"])
    ms_tok_kind = builder.add_mark_set(["gl_rk_s", "gl_td_m", "gl_ts_m", "gl_tk_e", "gl_tk_end_pa", "gl_tk_end_st"])
    ms_tok_kind_prop = builder.add_mark_set(["gl_tk_m", "gl_tk_end_pa", "gl_tk_end_st", "gl_tk_pa", "gl_tk_st"])
    ms_tk_pa = builder.add_mark_set(["gl_tk_pa", "gl_st_bos", "gl_mk_u", "gl_mk_l", "gl_lw_s", "gl_lw_e", "gl_we"])
    ms_rd = builder.add_mark_set(gl_rd_all + gl_rs_all + ["gl_ru_1", "gl_rl_1", "gl_rl_2", "gl_rk_s", "gl_rk_e"])
    ms_ru = builder.add_mark_set(gl_ru_all + gl_rs_all + gl_rd_all + ["gl_rl_1", "gl_rl_2", "gl_rk_s", "gl_rk_e"])
    ms_rl = builder.add_mark_set(["gl_rl_1", "gl_rl_2"] + gl_rs_all + gl_rd_all + gl_ru_all + ["gl_rk_s", "gl_rk_e"])
    ms_len = builder.add_mark_set(gl_ln_all + ["gl_rk_s", "gl_rk_e"])
    ms_dc = builder.add_mark_set(gl_dc_all + ["gl_m_x", "gl_rk_s", "gl_rk_e"])
    ms_cc = builder.add_mark_set(gl_cc_all + ["gl_rk_s", "gl_rk_e"])
    ms_ct = builder.add_mark_set(gl_ct_all + ["gl_rk_s", "gl_rk_e"])

    emit_tk_m_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_tk_m"] for g in tok_any_g})])
    emit_tk_url_sl_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_tk_m", "gl_url_sl"] for g in list(dict.fromkeys(colon_g + slash_g))})])

    tok_rules = []
    if colon_g and slash_g and alnum_all:
        tok_rules.append(builder.chain3_sub([["gl_tk_m"]], [colon_g], [slash_g, slash_g, alnum_all], [(0, emit_tk_url_sl_lk)]))
        tok_rules.append(builder.chain3_sub([["gl_url_sl"]], [slash_g], [slash_g, alnum_all], [(0, emit_tk_url_sl_lk)]))
        tok_rules.append(builder.chain3_sub([["gl_url_sl"]], [slash_g], [alnum_all], [(0, emit_tk_m_lk)]))
    if colon_g and alnum_all:
        tok_rules.append(builder.chain3_sub([["gl_tk_m"]], [colon_g], [alnum_all], [(0, emit_tk_m_lk)]))
        tok_rules.append(builder.chain3_sub([["gl_tk_m"]], [colon_g], [colon_g, alnum_all], [(0, emit_tk_m_lk)]))
        tok_rules.append(builder.chain3_sub([["gl_tk_m"]], [colon_g], [colon_g, colon_g, alnum_all], [(0, emit_tk_m_lk)]))
    if non_col_conn_g and alnum_all:
        tok_rules.append(builder.chain3_sub([["gl_tk_m"]], [non_col_conn_g], [alnum_all], [(0, emit_tk_m_lk)]))
    tok_rules.append(builder.chain3_sub([["gl_tk_m"]], [alnum_all], [], [(0, emit_tk_m_lk)]))
    if trail_sym_g and alnum_all:
        tok_rules.append(builder.chain3_sub([["gl_tk_m"], alnum_all, ["gl_tk_m"], alnum_all], [trail_sym_g], [], [(0, emit_tk_m_lk)]))
    if plus_g and digit_g:
        tok_rules.append(builder.chain3_sub([], [plus_g], [digit_g], [(0, emit_tk_m_lk)]))
    if und_g and alnum_all:
        tok_rules.append(builder.chain3_sub([], [und_g], [alnum_all, alnum_all], [(0, emit_tk_m_lk)]))
    tok_rules.append(builder.chain3_sub([], [alnum_all], [], [(0, emit_tk_m_lk)]))
    builder.add_lookup(6, tok_rules, mark_set_idx=ms_tok_prop, in_calt=True)

    emit_tk_e_lk = builder.add_lookup(2, [builder.multi_sub({"gl_tk_m": ["gl_tk_m", "gl_rk_e", "gl_tk_e"]})])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([], [["gl_tk_m"]], [tok_any_g, ["gl_tk_m"]], []),
            builder.chain3_sub([], [["gl_tk_m"]], [], [(0, emit_tk_e_lk)]),
        ],
        mark_set_idx=ms_tok_end,
        in_calt=True,
    )

    ds_tag_map: Dict[str, List[str]] = {}
    for g in digit_g:
        ds_tag_map[g] = [g, "gl_td_m"]
    for g in internal_conn_g:
        ds_tag_map[g] = [g, "gl_ts_m"]
    if ds_tag_map:
        emit_ds_lk = builder.add_lookup(2, [builder.multi_sub(ds_tag_map)])
        builder.add_lookup(
            6,
            [builder.chain3_sub([], [list(ds_tag_map.keys())], [["gl_tk_m"]], [(0, emit_ds_lk)])],
            mark_set_idx=ms_tok_prop,
            in_calt=True,
        )

    alpha_sec_prefixes = [pfx for pfx in SECRET_PREFIXES if pfx and all(ch.isalpha() for ch in pfx)]
    if alpha_sec_prefixes and tok_any_g:
        emit_ts_m_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_ts_m"] for g in alpha_all})])
        alpha_sec_rules = [builder.chain3_sub([["gl_tk_m"]], [alpha_all], [], [])]
        for pfx in alpha_sec_prefixes:
            la: List[List[str]] = [["gl_tk_m"]]
            for ch in pfx[1:]:
                la.extend([exact_glyphs(ch), ["gl_tk_m"]])
            for _ in range(6):
                la.extend([tok_any_g, ["gl_tk_m"]])
            first_g = exact_glyphs(pfx[0])
            if first_g and all(bool(s) for s in la):
                alpha_sec_rules.append(builder.chain3_sub([], [first_g], la, [(0, emit_ts_m_lk)]))
        if len(alpha_sec_rules) > 1:
            builder.add_lookup(6, alpha_sec_rules, mark_set_idx=ms_tok_prop, in_calt=True)

    to_end_st_lk = builder.add_lookup(2, [builder.multi_sub({"gl_tk_e": ["gl_tk_end_st", "gl_bos_0"]})])
    to_end_pa_lk = builder.add_lookup(2, [builder.multi_sub({"gl_tk_e": ["gl_tk_end_pa", "gl_bos_0"]})])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([["gl_td_m", "gl_ts_m"]], [["gl_tk_e"]], [], [(0, to_end_st_lk)]),
            builder.chain3_sub([], [["gl_tk_e"]], [], [(0, to_end_pa_lk)]),
        ],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_tok_kind,
        in_calt=True,
    )
    builder.add_lookup(
        8,
        [builder.rchain_sub({"gl_tk_m": "gl_tk_st"}, lookahead=[["gl_tk_end_st", "gl_tk_st"]])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_tok_kind_prop,
        in_calt=True,
    )
    builder.add_lookup(
        8,
        [builder.rchain_sub({"gl_tk_m": "gl_tk_pa"}, lookahead=[["gl_tk_end_pa", "gl_tk_pa"]])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_tok_kind_prop,
        in_calt=True,
    )

    punct_emit_map: Dict[str, List[str]] = {}
    for ch in sorted(PUNCT_CHARS):
        if (gn := glyph_for(ch)) is not None:
            kind = classify_punct_kind(ch)
            seq = [gn, punct_kind_to_w[kind], struct_glyph_name(ST_NON_CAND)]
            if ch in SENT_END_CHARS:
                seq.append("gl_bos_1")
            elif ch not in OPEN_WRAP_CHARS:
                seq.append("gl_bos_0")
            punct_emit_map[gn] = seq
    if punct_emit_map:
        emit_punct_lk = builder.add_lookup(2, [builder.multi_sub(punct_emit_map)])
        pkeys = list(punct_emit_map.keys())
        builder.add_lookup(
            6,
            [
                builder.chain3_sub([], [pkeys], [["gl_tk_pa", "gl_tk_st"]], []),
                builder.chain3_sub([], [pkeys], [], [(0, emit_punct_lk)]),
            ],
            mark_set_idx=ms_tok_kind_prop,
            in_calt=True,
        )

    st_char_emit: Dict[str, List[str]] = {}
    st_char_emit_s: Dict[str, List[str]] = {}
    sep_glyph_pairs: List[Tuple[List[str], str]] = [
        (dot_g, "gl_rs_dot"), (dash_g, "gl_rs_dash"), (colon_g, "gl_rs_col"),
        (slash_g, "gl_rs_sl"), (at_g, "gl_rs_at"), (und_g, "gl_rs_und"),
        (plus_g, "gl_rs_plus"), (dol_g, "gl_rs_dol"), (eq_g, "gl_rs_eq"),
        (oth_conn_g, "gl_rs_oth"),
    ]
    ent_sym_set = set(ent_sym_g)
    nonhex_up_set = set(nonhex_up_g)
    nonhex_lo_set = set(nonhex_lo_g)
    vowel_up_set = set(vowel_up_g)
    vowel_lo_set = set(vowel_lo_g)
    x_any_set = set(x_any_g)
    e164_ok_chars = set(digit_g + dash_g + dot_g + plus_g)
    for g in digit_g:
        tail = ["gl_rd_1", "gl_ln_01", "gl_dc_1", "gl_cc_d", "gl_m_alnum", "gl_m_dig"]
        st_char_emit[g] = [g] + tail
        st_char_emit_s[g] = [g, "gl_rk_s"] + tail
    for g in alpha_up:
        tail = ["gl_ru_1", "gl_ln_01", "gl_cc_a", "gl_m_alnum", "gl_m_up"]
        if g in nonhex_up_set:
            tail.append("gl_m_nhex")
        if g in vowel_up_set:
            tail.append("gl_m_vwl")
        if g in x_any_set:
            tail.append("gl_m_x")
        elif g not in e164_ok_chars:
            tail.append("gl_m_ne164")
        st_char_emit[g] = [g] + tail
        st_char_emit_s[g] = [g, "gl_rk_s"] + tail
    for g in alpha_lo:
        tail = ["gl_rl_1", "gl_ln_01", "gl_cc_a", "gl_m_alnum", "gl_m_lo"]
        if g in nonhex_lo_set:
            tail.append("gl_m_nhex")
        if g in vowel_lo_set:
            tail.append("gl_m_vwl")
        if g in x_any_set:
            tail.append("gl_m_x")
        elif g not in e164_ok_chars:
            tail.append("gl_m_ne164")
        st_char_emit[g] = [g] + tail
        st_char_emit_s[g] = [g, "gl_rk_s"] + tail
    for gs, sep_mk in sep_glyph_pairs:
        for g in gs:
            tail = [sep_mk, "gl_ln_01", "gl_cc_s", "gl_m_sym"]
            if sep_mk != "gl_rs_col":
                tail.append("gl_m_nhex")
            if sep_mk != "gl_rs_dash":
                tail.append("gl_m_nds")
            if g in ent_sym_set:
                tail.append("gl_m_esym")
            if sep_mk == "gl_rs_sl":
                tail.append("gl_m_sl")
            if g not in e164_ok_chars:
                tail.append("gl_m_ne164")
            st_char_emit[g] = [g] + tail
            st_char_emit_s[g] = [g, "gl_rk_s"] + tail

    emit_st_ch_lk = builder.add_lookup(2, [builder.multi_sub(ch) for ch in chunk_multiple_subst(st_char_emit, glyph_map)])
    emit_st_ch_s_lk = builder.add_lookup(2, [builder.multi_sub(ch) for ch in chunk_multiple_subst(st_char_emit_s, glyph_map)])
    st_ch_keys = list(st_char_emit.keys())
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([["gl_tk_st"]], [st_ch_keys], [["gl_tk_st"]], [(0, emit_st_ch_lk)]),
            builder.chain3_sub([], [st_ch_keys], [["gl_tk_st"]], [(0, emit_st_ch_s_lk)]),
        ],
        mark_set_idx=ms_tok_kind_prop,
        in_calt=True,
    )

    rd_fold = builder.lig_sub({
        (f"gl_rd_{a}", f"gl_rd_{b}"): f"gl_rd_{min(_MAX_DIGIT_RUN, a + b)}"
        for a in range(1, _MAX_DIGIT_RUN + 1) for b in range(1, _MAX_DIGIT_RUN + 1)
    })
    for _ in range(8):
        builder.add_lookup(4, [rd_fold], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_rd, in_calt=True)

    ru_fold = builder.lig_sub({
        (f"gl_ru_{a}", f"gl_ru_{b}"): f"gl_ru_{min(_MAX_UPPER_RUN, a + b)}"
        for a in range(1, _MAX_UPPER_RUN + 1) for b in range(1, _MAX_UPPER_RUN + 1)
    })
    for _ in range(8):
        builder.add_lookup(4, [ru_fold], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_ru, in_calt=True)

    rl_fold = builder.lig_sub({
        ("gl_rl_1", "gl_rl_1"): "gl_rl_2",
        ("gl_rl_1", "gl_rl_2"): "gl_rl_2",
        ("gl_rl_2", "gl_rl_1"): "gl_rl_2",
        ("gl_rl_2", "gl_rl_2"): "gl_rl_2",
    })
    for _ in range(8):
        builder.add_lookup(4, [rl_fold], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_rl, in_calt=True)

    ln_fold = builder.lig_sub({
        (f"gl_ln_{a:02d}", f"gl_ln_{b:02d}"): f"gl_ln_{min(_MAX_LEN_BUCKET, a + b):02d}"
        for a in range(1, _MAX_LEN_BUCKET + 1) for b in range(1, _MAX_LEN_BUCKET + 1)
    })
    for _ in range(8):
        builder.add_lookup(4, [ln_fold], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_len, in_calt=True)

    dc_fold = builder.lig_sub({
        (f"gl_dc_{a}", f"gl_dc_{b}"): f"gl_dc_{min(_MAX_DIGIT_CNT, a + b)}"
        for a in range(1, _MAX_DIGIT_CNT + 1) for b in range(1, _MAX_DIGIT_CNT + 1)
    })
    for _ in range(8):
        builder.add_lookup(4, [dc_fold], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_dc, in_calt=True)

    emit_ct1_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_ct_1"] for g in gl_cc_all})])
    ct_rules = []
    for a in gl_cc_all:
        others = [b for b in gl_cc_all if b != a]
        ct_rules.append(builder.chain3_sub([others], [[a]], [], [(0, emit_ct1_lk)]))
    builder.add_lookup(6, ct_rules, flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_cc, in_calt=True)
    ct_fold = builder.lig_sub({
        (f"gl_ct_{a}", f"gl_ct_{b}"): f"gl_ct_{min(_MAX_CT_CNT, a + b)}"
        for a in range(1, _MAX_CT_CNT + 1) for b in range(1, _MAX_CT_CNT + 1)
    })
    for _ in range(8):
        builder.add_lookup(4, [ct_fold], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_ct, in_calt=True)

    ms_st_raw = builder.add_mark_set(["gl_rk_s", "gl_rk_e"])
    def _emit_flag_at_s(flag_mk: str, sequences: Sequence[Sequence[List[str]]]) -> None:
        if not sequences:
            return
        lk = builder.add_lookup(2, [builder.multi_sub({"gl_rk_s": ["gl_rk_s", flag_mk]})])
        rules = [
            builder.chain3_sub([seq[0]], [["gl_rk_s"]], list(seq[1:]), [(0, lk)])
            for seq in sequences if seq and all(bool(s) for s in seq)
        ]
        if rules:
            builder.add_lookup(6, rules, mark_set_idx=ms_st_raw, in_calt=True)

    mac_rules = []
    for sep_g in (colon_g, dash_g):
        if sep_g and hex_all_g:
            mac_seq = [hex_all_g, hex_all_g]
            for _ in range(5):
                mac_seq.extend([sep_g, hex_all_g, hex_all_g])
            mac_rules.append(mac_seq)
    if mac_rules:
        lk_mac = builder.add_lookup(2, [builder.multi_sub({"gl_rk_s": ["gl_rk_s", "gl_m_mac_ok"]})])
        builder.add_lookup(
            6,
            [builder.chain3_sub([seq[0]], [["gl_rk_s"]], seq[1:] + [["gl_rk_e"]], [(0, lk_mac)]) for seq in mac_rules],
            mark_set_idx=ms_st_raw,
            in_calt=True,
        )

    url_seqs = [[ci_glyphs(ch) for ch in pfx] for pfx in URL_PREFIXES_LOWER]
    _emit_flag_at_s("gl_m_url_pfx", url_seqs)

    sec_seqs = [
        [exact_glyphs(ch) for ch in pfx] + [tok_any_g] * 6
        for pfx in SECRET_PREFIXES
    ]
    _emit_flag_at_s("gl_m_sec_pfx", sec_seqs)

    d1_g, d2_g, d9_g, d0_g = glyphs_for("1"), glyphs_for("2"), glyphs_for("9"), glyphs_for("0")
    yr_seqs = []
    if d1_g and d9_g:
        yr_seqs.append([d1_g, d9_g, digit_g, digit_g, ["gl_rk_e"]])
    if d2_g and d0_g:
        yr_seqs.append([d2_g, d0_g, digit_g, digit_g, ["gl_rk_e"]])
    _emit_flag_at_s("gl_m_yr_ok", yr_seqs)

    if alpha_up and digit_g:
        _emit_flag_at_s("gl_m_iban_ok", [[alpha_up, alpha_up, digit_g, digit_g]])

    if x_any_g:
        emit_ne164_lk = builder.add_lookup(2, [builder.multi_sub({"gl_m_x": ["gl_m_x", "gl_m_ne164"]})])
        builder.add_lookup(
            6,
            [
                builder.chain3_sub([], [["gl_m_x"]], [gl_rd_all, ["gl_rk_e"]], []),
                builder.chain3_sub([], [["gl_m_x"]], [], [(0, emit_ne164_lk)]),
            ],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=builder.add_mark_set(gl_skel_all + ["gl_m_x"]),
            in_calt=True,
        )

    if at_g and dot_g:
        ms_at_only = builder.add_mark_set(["gl_rk_s", "gl_rs_at"])
        lk_em_bad = builder.add_lookup(2, [builder.multi_sub({"gl_rs_at": ["gl_rs_at", "gl_m_em_bad"]})])
        builder.add_lookup(
            6,
            [builder.chain3_sub([["gl_rs_at"]], [["gl_rs_at"]], [], [(0, lk_em_bad)])],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=ms_at_only,
            in_calt=True,
        )
        ms_at_dot = builder.add_mark_set(["gl_rk_s", "gl_rk_e", "gl_rs_at", "gl_rs_dot"])
        lk_em_ok = builder.add_lookup(2, [builder.multi_sub({"gl_rs_at": ["gl_rs_at", "gl_m_em_ok"]})])
        builder.add_lookup(
            6,
            [builder.chain3_sub([], [["gl_rs_at"]], [["gl_rs_dot"]], [(0, lk_em_ok)])],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=ms_at_dot,
            in_calt=True,
        )

    if eq_g:
        lk_kv = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_m_kv_ok"] for g in eq_g})])
        builder.add_lookup(
            6,
            [builder.chain3_sub([], [eq_g], [tok_any_g] * 6, [(0, lk_kv)])],
            mark_set_idx=ms_st_raw,
            in_calt=True,
        )

    if plus_g:
        ms_plus_only = builder.add_mark_set(["gl_rk_s", "gl_rs_plus"])
        lk_plus_dup = builder.add_lookup(2, [builder.multi_sub({"gl_rs_plus": ["gl_rs_plus", "gl_m_ne164"]})])
        builder.add_lookup(
            6,
            [builder.chain3_sub([["gl_rs_plus"]], [["gl_rs_plus"]], [], [(0, lk_plus_dup)])],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=ms_plus_only,
            in_calt=True,
        )

    init_stf_map = {
        "gl_tk_end_st": [
            "gl_fu_0", "gl_fl_0", "gl_fd_0", "gl_fs_0", "gl_fe_0",
            "gl_fnh_0", "gl_fv_0", "gl_fsl_0", "gl_fc2_0", "gl_fne_0", "gl_fnd_0",
            w_struct_cand, "gl_stf_cand",
        ],
    }
    builder.add_lookup(2, [builder.multi_sub(init_stf_map)], in_calt=True)

    flag_defs: List[Tuple[str, str, str, int]] = [
        ("gl_fu_0", "gl_fu_1", "gl_m_up", 0),
        ("gl_fl_0", "gl_fl_1", "gl_m_lo", 0),
        ("gl_fd_0", "gl_fd_1", "gl_m_dig", 0),
        ("gl_fs_0", "gl_fs_1", "gl_m_sym", 0),
        ("gl_fe_0", "gl_fe_1", "gl_m_esym", 0),
        ("gl_fnh_0", "gl_fnh_1", "gl_m_nhex", 0),
        ("gl_fv_0", "gl_fv_1", "gl_m_vwl", 0),
        ("gl_fsl_0", "gl_fsl_1", "gl_m_sl", 0),
        ("gl_fc2_0", "gl_fc2_1", "gl_rs_col", 1),
        ("gl_fne_0", "gl_fne_1", "gl_m_ne164", 0),
        ("gl_fnd_0", "gl_fnd_1", "gl_m_nds", 0),
    ]
    for f0, f1, mk, need_two in flag_defs:
        ms_f = builder.add_mark_set(["gl_rk_s", mk, f0])
        flip_lk = builder.add_lookup(1, [builder.single_sub({f0: f1})])
        bt = [[mk], [mk]] if need_two else [[mk]]
        builder.add_lookup(6, [builder.chain3_sub(bt, [[f0]], [], [(0, flip_lk)])], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_f, in_calt=True)

    stf_set_lks: Dict[int, int] = {}
    def _stf_lk(state_id: int) -> int:
        lk = stf_set_lks.get(state_id)
        if lk is None:
            lk = builder.add_lookup(1, [builder.single_sub({"gl_stf_cand": struct_glyph_name(state_id)})])
            stf_set_lks[state_id] = lk
        return lk

    def _emit_flag_match(state_id: int, bt_marks: Sequence[str], extra_ms: Sequence[str] = ()) -> None:
        ms_fm = builder.add_mark_set(["gl_rk_s", "gl_stf_cand"] + list(extra_ms))
        builder.add_lookup(
            6,
            [builder.chain3_sub([[m] for m in bt_marks], [["gl_stf_cand"]], [], [(0, _stf_lk(state_id))])],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=ms_fm,
            in_calt=True,
        )

    ms_em_chk = builder.add_mark_set(["gl_rk_s", "gl_m_em_ok", "gl_m_em_bad", "gl_stf_cand"])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([["gl_m_em_bad"]], [["gl_stf_cand"]], [], []),
            builder.chain3_sub([["gl_m_em_ok"]], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_EMAIL))]),
        ],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_em_chk,
        in_calt=True,
    )

    _emit_flag_match(ST_MAC, ["gl_m_mac_ok"], ["gl_m_mac_ok"])

    ms_ipv6 = builder.add_mark_set(["gl_rk_s", "gl_fc2_1", "gl_fnh_0"] + gl_ln_all + ["gl_stf_cand"])
    ln_ge6 = [f"gl_ln_{k:02d}" for k in range(6, _MAX_LEN_BUCKET + 1)]
    ln_ge7 = [f"gl_ln_{k:02d}" for k in range(7, _MAX_LEN_BUCKET + 1)]
    ln_ge8 = [f"gl_ln_{k:02d}" for k in range(8, _MAX_LEN_BUCKET + 1)]
    ln_ge11 = [f"gl_ln_{k:02d}" for k in range(11, _MAX_LEN_BUCKET + 1)]
    ln_ge12 = [f"gl_ln_{k:02d}" for k in range(12, _MAX_LEN_BUCKET + 1)]
    ln_5_10 = [f"gl_ln_{k:02d}" for k in range(5, 11)]
    builder.add_lookup(
        6,
        [builder.chain3_sub([["gl_fc2_1"], ["gl_fnh_0"], ln_ge6], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_IPV6))])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_ipv6,
        in_calt=True,
    )

    d13 = ["gl_rd_1", "gl_rd_2", "gl_rd_3"]
    d12 = ["gl_rd_1", "gl_rd_2"]
    d24 = ["gl_rd_2", "gl_rd_3", "gl_rd_4"]
    d26 = ["gl_rd_2", "gl_rd_3", "gl_rd_4", "gl_rd_5", "gl_rd_6"]
    d3p = ["gl_rd_3", "gl_rd_4", "gl_rd_5", "gl_rd_6", "gl_rd_7"]
    u15 = ["gl_ru_1", "gl_ru_2", "gl_ru_3", "gl_ru_4", "gl_ru_5"]
    u24 = ["gl_ru_2", "gl_ru_3", "gl_ru_4"]
    dd = ["gl_rs_dash", "gl_rs_dot"]
    sd = ["gl_rs_sl", "gl_rs_dash", "gl_rs_dot"]

    ms_skel_stf = builder.add_mark_set(gl_skel_all + ["gl_stf_cand"])
    ms_skel_phone_ext = builder.add_mark_set(gl_skel_all + ["gl_m_x", "gl_stf_cand"])
    def _skel_stf_rules(patterns: Sequence[Sequence[List[str]]], state_id: int) -> None:
        rules = [
            builder.chain3_sub([["gl_rk_e"]] + list(reversed(pat)) + [["gl_rk_s"]], [["gl_stf_cand"]], [], [(0, _stf_lk(state_id))])
            for pat in patterns
        ]
        builder.add_lookup(6, rules, flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_skel_stf, in_calt=True)

    _skel_stf_rules([[d13, ["gl_rs_dot"], d13, ["gl_rs_dot"], d13, ["gl_rs_dot"], d13]], ST_IPV4)
    _skel_stf_rules([[["gl_rd_3"], ["gl_rs_dash"], ["gl_rd_2"], ["gl_rs_dash"], ["gl_rd_4"]]], ST_SSN_DASH)
    _skel_stf_rules([
        [["gl_rd_4"], ["gl_rs_dash"], ["gl_rd_4"], ["gl_rs_dash"], ["gl_rd_4"], ["gl_rs_dash"], ["gl_rd_4"]],
        [["gl_rd_4"], ["gl_rs_dash"], ["gl_rd_6"], ["gl_rs_dash"], ["gl_rd_5"]],
    ], ST_CARD_DASH)

    ms_e164_chk = builder.add_mark_set(["gl_rk_s", "gl_rs_plus"] + gl_dc_all + ["gl_fne_0", "gl_stf_cand"])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([["gl_fne_0"], ["gl_dc_7"], ["gl_rs_plus"], ["gl_rk_s"]], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_PHONE_E164))]),
            builder.chain3_sub([["gl_fne_0"], gl_dc_all, ["gl_dc_7"], ["gl_rs_plus"], ["gl_rk_s"]], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_PHONE_E164))]),
        ],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_e164_chk,
        in_calt=True,
    )

    _skel_stf_rules([[["gl_rd_3"], dd, ["gl_rd_3"], dd, ["gl_rd_4"]]], ST_PHONE_3_3_4)
    builder.add_lookup(
        6,
        [builder.chain3_sub(
            [["gl_rk_e"]] + list(reversed([["gl_rd_3"], dd, ["gl_rd_3"], dd, ["gl_rd_4"], ["gl_ru_1", "gl_rl_1"], ["gl_m_x"], gl_rd_all])) + [["gl_rk_s"]],
            [["gl_stf_cand"]],
            [],
            [(0, _stf_lk(ST_PHONE_3_3_4))],
        )],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_skel_phone_ext,
        in_calt=True,
    )
    _skel_stf_rules([[["gl_rd_3"], dd, ["gl_rd_4"]]], ST_PHONE_3_4)
    _skel_stf_rules([[["gl_rd_4"], dd, ["gl_rd_2"], dd, ["gl_rd_2"]]], ST_ISO_DATE)
    _skel_stf_rules([[d12, sd, d12, sd, ["gl_rd_2", "gl_rd_4"]]], ST_SLASH_DATE)

    _emit_flag_match(ST_URL_LIKE, ["gl_m_url_pfx"], ["gl_m_url_pfx"])
    ms_url_sl = builder.add_mark_set(["gl_rk_s", "gl_fsl_1", "gl_fu_1", "gl_fl_1", "gl_stf_cand"])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([["gl_fsl_1"], ["gl_fu_1"]], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_URL_LIKE))]),
            builder.chain3_sub([["gl_fsl_1"], ["gl_fl_1"]], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_URL_LIKE))]),
        ],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_url_sl,
        in_calt=True,
    )

    _emit_flag_match(ST_SECRET_PFX, ["gl_m_sec_pfx"], ["gl_m_sec_pfx"])
    _emit_flag_match(ST_KEYVAL_TOK, ["gl_m_kv_ok"], ["gl_m_kv_ok"])

    ms_iban = builder.add_mark_set(["gl_rk_s", "gl_m_iban_ok", "gl_fl_0", "gl_fs_0"] + gl_ln_all + ["gl_stf_cand"])
    builder.add_lookup(
        6,
        [builder.chain3_sub([["gl_fs_0"], ["gl_fl_0"], ln_ge12, ["gl_m_iban_ok"]], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_IBAN_LIKE))])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_iban,
        in_calt=True,
    )

    _skel_stf_rules([
        [u15, ["gl_rs_dash"], d3p],
        [d24, ["gl_rs_dash"], u24, ["gl_rs_dash"], d26],
    ], ST_TYPED_ID_DASH)

    ms_pdig_yr = builder.add_mark_set(["gl_rk_s", "gl_fu_0", "gl_fl_0", "gl_fs_0", "gl_m_yr_ok"] + gl_ln_all + ["gl_stf_cand"])
    ms_pdig = builder.add_mark_set(["gl_rk_s", "gl_fu_0", "gl_fl_0", "gl_fs_0"] + gl_ln_all + ["gl_stf_cand"])
    pdig_bt = [["gl_fs_0"], ["gl_fl_0"], ["gl_fu_0"]]
    builder.add_lookup(
        6,
        [builder.chain3_sub(pdig_bt + [["gl_ln_04"], ["gl_m_yr_ok"]], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_YEAR_4))])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_pdig_yr,
        in_calt=True,
    )
    builder.add_lookup(
        6,
        [
            builder.chain3_sub(pdig_bt + [["gl_ln_16"]], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_CARD_RAW))]),
            builder.chain3_sub(pdig_bt + [["gl_ln_15"]], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_DIGITS_15))]),
            builder.chain3_sub(pdig_bt + [["gl_ln_13", "gl_ln_14", "gl_ln_17"]], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_DIGITS_13_14))]),
            builder.chain3_sub(pdig_bt + [[f"gl_ln_{k:02d}" for k in range(8, 13)]], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_DIGITS_8_12))]),
            builder.chain3_sub(pdig_bt + [["gl_ln_06", "gl_ln_07"]], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_DIGITS_6_7))]),
            builder.chain3_sub(pdig_bt + [["gl_ln_05"]], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_DIGITS_5))]),
            builder.chain3_sub(pdig_bt + [["gl_ln_04"]], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_DIGITS_4))]),
            builder.chain3_sub(pdig_bt + [["gl_ln_03"]], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_DIGITS_3))]),
            builder.chain3_sub(pdig_bt + [["gl_ln_01", "gl_ln_02"]], [["gl_stf_cand"]], [], [(0, _stf_lk(ST_DIGITS_1_2))]),
        ],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_pdig,
        in_calt=True,
    )

    _skel_stf_rules([[gl_rd_all, ["gl_rs_dot"], gl_rd_all]], ST_DECIMAL_NUM)

    def _ent_rule(marks: Sequence[str], bt: Sequence[List[str]], state_id: int) -> None:
        ms_e = builder.add_mark_set(["gl_rk_s", "gl_stf_cand"] + list(marks))
        builder.add_lookup(
            6,
            [builder.chain3_sub(bt, [["gl_stf_cand"]], [], [(0, _stf_lk(state_id))])],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=ms_e,
            in_calt=True,
        )

    _ent_rule(
        gl_ln_all + ["gl_fd_1", "gl_fu_0", "gl_fl_0", "gl_fs_1", "gl_fnd_0"],
        [["gl_fnd_0"], ["gl_fs_1"], ["gl_fd_1"], ["gl_fl_0"], ["gl_fu_0"], ln_ge6],
        ST_DIGITS_DASH,
    )
    _ent_rule(["gl_fu_0", "gl_fl_0"], [["gl_fl_0"], ["gl_fu_0"]], ST_NON_CAND)
    _ent_rule(gl_ln_all + gl_ct_all + ["gl_fd_1", "gl_fe_1"], [["gl_fe_1"], ["gl_fd_1"], ["gl_ct_4"], ln_ge8], ST_ENT_HIGH_SYM)
    _ent_rule(gl_ln_all + gl_ct_all + ["gl_fu_1", "gl_fd_1", "gl_fe_1"], [["gl_fe_1"], ["gl_fd_1"], ["gl_fu_1"], ["gl_ct_3", "gl_ct_4"], ln_ge8], ST_ENT_HIGH_SYM)
    _ent_rule(gl_ln_all + gl_ct_all + ["gl_fu_1", "gl_fl_1", "gl_fd_1"], [["gl_fd_1"], ["gl_fl_1"], ["gl_fu_1"], ["gl_ct_3", "gl_ct_4"], ln_ge8], ST_ENT_HIGH_MIXED)
    _ent_rule(gl_ln_all + ["gl_fd_1", "gl_fnh_0", "gl_fs_0"], [["gl_fnh_0"], ["gl_fs_0"], ["gl_fd_1"], ln_ge12], ST_ENT_HEX_LONG)
    _ent_rule(gl_ln_all + ["gl_fu_1", "gl_fl_0", "gl_fd_1", "gl_fs_0"], [["gl_fs_0"], ["gl_fd_1"], ["gl_fl_0"], ["gl_fu_1"], ln_ge11], ST_UP_ALNUM_LONG)
    _ent_rule(gl_ln_all + ["gl_fu_1", "gl_fl_0", "gl_fd_1", "gl_fs_0"], [["gl_fs_0"], ["gl_fd_1"], ["gl_fl_0"], ["gl_fu_1"], ln_5_10], ST_UP_ALNUM_MED)
    _ent_rule(gl_ln_all + ["gl_fd_1", "gl_fs_0", "gl_fv_0"], [["gl_fv_0"], ["gl_fs_0"], ["gl_fd_1"], ln_ge7], ST_ENT_VOWELLESS_ALNUM)
    _ent_rule(["gl_fd_1"], [["gl_fd_1"]], ST_ALNUM_LOW_ENT)
    _skel_stf_rules([[["gl_ru_1"], ["gl_rl_1", "gl_rl_2"], ["gl_rs_dash"], ["gl_ru_1"], ["gl_rl_1", "gl_rl_2"]]], ST_ALPHA_HYPHEN_TI)
    _ent_rule(["gl_fs_1"], [["gl_fs_1"]], ST_ALPHA_SYM)
    builder.add_lookup(1, [builder.single_sub({"gl_stf_cand": struct_glyph_name(ST_NON_CAND)})], in_calt=True)

    cap_hd_map = {
        gn: [gn, f"gl_hd_{fold_up}", "gl_pf_init", "gl_st_bos"]
        for gn, fold_up in fold_up_map.items()
    }
    emit_cap_hd_lk = builder.add_lookup(2, [builder.multi_sub(cap_hd_map)])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([["gl_tk_pa"]], [alpha_up], [], []),
            builder.chain3_sub([], [alpha_up], [["gl_tk_pa"], alpha_all, ["gl_tk_pa"]], [(0, emit_cap_hd_lk)]),
        ],
        mark_set_idx=ms_tk_pa,
        in_calt=True,
    )

    one_cap_bos_lk = builder.add_lookup(2, [builder.multi_sub({
        gn: [gn, word_glyph_name(p["ct_ci_words"].get(fold_up.lower(), p["ct_words"].get(fold_up.lower(), p["ct_other_id"]))), struct_glyph_name(ST_ALPHA_TI_BOS)]
        for gn, fold_up in fold_up_map.items()
    })])
    ms_one_cap = builder.add_mark_set(["gl_tk_pa", "gl_tk_end_pa"])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([["gl_tk_pa"]], [alpha_up], [["gl_tk_pa"], ["gl_tk_end_pa"]], []),
            builder.chain3_sub([], [alpha_up], [["gl_tk_pa"], ["gl_tk_end_pa"]], [(0, one_cap_bos_lk)]),
        ],
        mark_set_idx=ms_one_cap,
        in_calt=True,
    )

    cap_cont_map: Dict[str, List[str]] = {}
    for gn, fold_up in fold_up_map.items():
        cap_cont_map[gn] = [gn, f"gl_cu_{fold_up}", "gl_mk_u"]
    for gn, fold_lo in fold_lo_map.items():
        cap_cont_map[gn] = [gn, f"gl_cl_{fold_lo}", "gl_mk_l"]
    emit_cap_cont_lk = builder.add_lookup(2, [builder.multi_sub(cap_cont_map)])
    builder.add_lookup(
        6,
        [builder.chain3_sub([["gl_tk_pa"], ["gl_st_bos", "gl_mk_u", "gl_mk_l"]], [alpha_all], [["gl_tk_pa"]], [(0, emit_cap_cont_lk)])],
        mark_set_idx=ms_tk_pa,
        in_calt=True,
    )

    emit_we_lk = builder.add_lookup(2, [builder.multi_sub({
        "gl_mk_u": ["gl_mk_u", "gl_we", "gl_af_init"],
        "gl_mk_l": ["gl_mk_l", "gl_we", "gl_af_init"],
    })])
    builder.add_lookup(
        6,
        [builder.chain3_sub([], [["gl_mk_u", "gl_mk_l"]], [["gl_tk_pa"], ["gl_tk_end_pa"]], [(0, emit_we_lk)])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=builder.add_mark_set(["gl_mk_u", "gl_mk_l", "gl_tk_pa", "gl_tk_end_pa"]),
        in_calt=True,
    )

    ms_lcmix_det = builder.add_mark_set(["gl_tk_pa", "gl_tk_end_pa", "gl_tk_end_lc_cm", "gl_m_lcmix"])
    emit_lcmix_u = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_m_lcmix"] for g in alpha_up})])
    builder.add_lookup(
        6,
        [builder.chain3_sub([["gl_tk_pa"]], [alpha_up], [["gl_tk_pa"]], [(0, emit_lcmix_u)])],
        mark_set_idx=ms_tk_pa,
        in_calt=True,
    )
    to_lcmix_end = builder.add_lookup(1, [builder.single_sub({"gl_tk_end_pa": "gl_tk_end_lc_cm"})])
    ms_lcmix_chk = builder.add_mark_set(["gl_mk_u", "gl_mk_l", "gl_m_lcmix", "gl_tk_end_pa", "gl_tk_end_lc_cm"])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([["gl_mk_u", "gl_mk_l"]], [["gl_tk_end_pa"]], [], []),
            builder.chain3_sub([["gl_m_lcmix"]], [["gl_tk_end_pa"]], [], [(0, to_lcmix_end)]),
        ],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_lcmix_chk,
        in_calt=True,
    )
    builder.add_lookup(
        8,
        [builder.rchain_sub({"gl_tk_pa": "gl_m_lcmix"}, lookahead=[["gl_tk_end_lc_cm", "gl_m_lcmix"]])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_lcmix_det,
        in_calt=True,
    )
    builder.add_lookup(2, [builder.multi_sub({
        "gl_tk_end_lc_cm": [word_glyph_name(fx.get("LC_CAMEL", p["ct_other_id"])), struct_glyph_name(ST_ALPHA_CAMEL)],
    })], in_calt=True)

    lw_s_map = {gn: [gn, "gl_lw_s", f"gl_cl_{fold_lo}"] for gn, fold_lo in fold_lo_map.items()}
    lw_c_map = {gn: [gn, f"gl_cl_{fold_lo}"] for gn, fold_lo in fold_lo_map.items()}
    lw_e_map = {f"gl_cl_{c}": [f"gl_cl_{c}", "gl_lw_e", struct_glyph_name(ST_ALPHA_LOWER)] for c in lower_chars}
    emit_lw_s_lk = builder.add_lookup(2, [builder.multi_sub(lw_s_map)])
    emit_lw_c_lk = builder.add_lookup(2, [builder.multi_sub(lw_c_map)])
    emit_lw_e_lk = builder.add_lookup(2, [builder.multi_sub(lw_e_map)])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([["gl_tk_pa"], ["gl_st_bos", "gl_mk_l", "gl_mk_u"]], [alpha_lo], [["gl_tk_pa"]], []),
            builder.chain3_sub([["gl_tk_pa"], gl_cl], [alpha_lo], [["gl_tk_pa"]], [(0, emit_lw_c_lk)]),
            builder.chain3_sub([], [alpha_lo], [["gl_tk_pa"]], [(0, emit_lw_s_lk)]),
        ],
        mark_set_idx=builder.add_mark_set(gl_cl + ["gl_tk_pa", "gl_st_bos", "gl_mk_l", "gl_mk_u", "gl_lw_s"]),
        in_calt=True,
    )
    builder.add_lookup(
        6,
        [builder.chain3_sub([], [gl_cl], [["gl_tk_pa"], ["gl_tk_end_pa"]], [(0, emit_lw_e_lk)])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=builder.add_mark_set(gl_cl + ["gl_mk_l", "gl_tk_pa", "gl_tk_end_pa"]),
        in_calt=True,
    )

    ctx_ligs: Dict[Tuple[str, ...], str] = {}
    lc_words = dict(p["ct_words"])
    lc_words.update(p["ct_ci_words"])
    for word, wid in lc_words.items():
        if word and all(ch in lower_chars for ch in word):
            key_seq = tuple(["gl_lw_s"] + [f"gl_cl_{ch}" for ch in word] + ["gl_lw_e"])
            ctx_ligs[key_seq] = word_glyph_name(wid)
    for ch in lower_chars:
        key_seq = ("gl_lw_s", f"gl_cl_{ch}", "gl_lw_e")
        if key_seq not in ctx_ligs:
            ctx_ligs[key_seq] = w_other
    sorted_ctx = sorted(ctx_ligs.items(), key=lambda kv: (-len(kv[0]), kv[0]))
    ctx_chunks = [
        builder.lig_sub(dict(sorted_ctx[i : i + CTX_LIG_CHUNK]))
        for i in range(0, len(sorted_ctx), CTX_LIG_CHUNK)
    ]
    builder.add_lookup(4, ctx_chunks, flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_cl + ["gl_lw_s", "gl_lw_e"]), in_calt=True)

    l1_head_ligs = {("gl_lw_s", f"gl_cl_{c}"): f"gl_lhd_{c.upper()}" for c in lower_chars}
    builder.add_lookup(4, [builder.lig_sub(l1_head_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_cl + ["gl_lw_s", "gl_lw_e"]), in_calt=True)
    l1_promote_map: Dict[str, List[str]] = {f"gl_lhd_{c}": [f"gl_hd_{c}", "gl_pf_init"] for c in upper_chars}
    l1_promote_map["gl_lw_e"] = ["gl_sh_lc", "gl_we", "gl_af_init"]
    builder.add_lookup(2, [builder.multi_sub(l1_promote_map)], in_calt=True)

    ms_bos_reg = builder.add_mark_set(["gl_bos_0", "gl_bos_1", "gl_st_bos", struct_glyph_name(ST_ALPHA_TI_BOS)])
    to_bos_mid_lk = builder.add_lookup(1, [builder.single_sub({
        "gl_st_bos": "gl_st_mid",
        struct_glyph_name(ST_ALPHA_TI_BOS): struct_glyph_name(ST_ALPHA_TI_MID),
    })])
    builder.add_lookup(
        6,
        [builder.chain3_sub([["gl_bos_0"]], [["gl_st_bos", struct_glyph_name(ST_ALPHA_TI_BOS)]], [], [(0, to_bos_mid_lk)])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_bos_reg,
        in_calt=True,
    )

    to_ti_bos = builder.add_lookup(1, [builder.single_sub({"gl_mk_l": "gl_st_ti_bos", "gl_mk_u": "gl_st_ti_bos"})])
    to_ti_mid = builder.add_lookup(1, [builder.single_sub({"gl_mk_l": "gl_st_ti_mid", "gl_mk_u": "gl_st_ti_mid"})])
    to_up_bos = builder.add_lookup(1, [builder.single_sub({"gl_mk_l": "gl_st_up_bos", "gl_mk_u": "gl_st_up_bos"})])
    to_up_mid = builder.add_lookup(1, [builder.single_sub({"gl_mk_l": "gl_st_up_mid", "gl_mk_u": "gl_st_up_mid"})])
    to_cm = builder.add_lookup(1, [builder.single_sub({"gl_mk_l": "gl_st_cm", "gl_mk_u": "gl_st_cm"})])
    fsm_bt = {
        "gl_st_bos": 1, "gl_st_mid": 2, "gl_st_ti_bos": 3,
        "gl_st_ti_mid": 4, "gl_st_up_bos": 5, "gl_st_up_mid": 6, "gl_st_cm": 7,
    }
    builder.add_lookup(
        6,
        [builder.chain2_sub(
            ["gl_mk_l", "gl_mk_u"], fsm_bt, {"gl_mk_l": 1, "gl_mk_u": 2}, {},
            {
                1: [([1], [], [], [(0, to_ti_bos)]), ([2], [], [], [(0, to_ti_mid)]), ([3], [], [], [(0, to_ti_bos)]), ([4], [], [], [(0, to_ti_mid)]), ([5], [], [], [(0, to_cm)]), ([6], [], [], [(0, to_cm)]), ([7], [], [], [(0, to_cm)])],
                2: [([1], [], [], [(0, to_up_bos)]), ([2], [], [], [(0, to_up_mid)]), ([3], [], [], [(0, to_cm)]), ([4], [], [], [(0, to_cm)]), ([5], [], [], [(0, to_up_bos)]), ([6], [], [], [(0, to_up_mid)]), ([7], [], [], [(0, to_cm)])],
            },
        )],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=builder.add_mark_set(gl_st_all + ["gl_mk_u", "gl_mk_l", "gl_we"]),
        in_calt=True,
    )
    st_to_sh_lk = builder.add_lookup(1, [builder.single_sub({
        "gl_st_bos": "gl_sh_0", "gl_st_ti_bos": "gl_sh_0",
        "gl_st_mid": "gl_sh_1", "gl_st_ti_mid": "gl_sh_1",
        "gl_st_up_bos": "gl_sh_2", "gl_st_up_mid": "gl_sh_2",
        "gl_st_cm": "gl_sh_3",
    })])
    builder.add_lookup(
        6,
        [builder.chain3_sub([], [gl_st_all], [["gl_we"]], [(0, st_to_sh_lk)])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=builder.add_mark_set(gl_st_all + ["gl_we"]),
        in_calt=True,
    )

    cap_ctx_ligs: Dict[Tuple[str, ...], str] = {}
    for word, wid in p["ct_ci_words"].items():
        if len(word) >= 2 and all(ch in lower_chars for ch in word):
            wg = word_glyph_name(wid)
            cap_ctx_ligs[tuple([f"gl_hd_{word[0].upper()}"] + [f"gl_cl_{ch}" for ch in word[1:]] + ["gl_we"])] = wg
            cap_ctx_ligs[tuple([f"gl_hd_{word[0].upper()}"] + [f"gl_cu_{ch.upper()}" for ch in word[1:]] + ["gl_we"])] = wg
    if cap_ctx_ligs:
        sorted_cap_ctx = sorted(cap_ctx_ligs.items(), key=lambda kv: (-len(kv[0]), kv[0]))
        cap_ctx_chunks = [
            builder.lig_sub(dict(sorted_cap_ctx[i : i + CTX_LIG_CHUNK]))
            for i in range(0, len(sorted_cap_ctx), CTX_LIG_CHUNK)
        ]
        builder.add_lookup(
            4,
            cap_ctx_chunks,
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=builder.add_mark_set(gl_cap_active + ["gl_we"]),
            in_calt=True,
        )

    ch_to_cls = {c: idx for idx, c in enumerate(lower_chars, start=1)}
    letter_bt_cls: Dict[str, int] = {"gl_we": 27}
    for idx, c in enumerate(lower_chars, start=1):
        letter_bt_cls[f"gl_cl_{c}"] = idx
        letter_bt_cls[f"gl_cu_{c.upper()}"] = idx
        letter_bt_cls[f"gl_hd_{c.upper()}"] = 27 + idx

    set_af: Dict[int, int] = {}
    def _get_af_lk(cid: int) -> int:
        lk = set_af.get(cid)
        if lk is None:
            lk = builder.add_lookup(1, [builder.single_sub({"gl_af_init": f"gl_af_{cid}"})])
            set_af[cid] = lk
        return lk

    short_cls: Dict[str, int] = {"gl_we": 27}
    for c in lower_chars:
        short_cls[f"gl_hd_{c.upper()}"] = 28
        short_cls[f"gl_cu_{c.upper()}"] = 29
        short_cls[f"gl_cl_{c}"] = 29
    short_rules = [
        ([27] + [29] * (sl - 1) + [28], [], [], [(0, _get_af_lk(p["short_cluster"]))])
        for sl in range(2, p["short_len_max"] + 1)
    ]
    ms_af_sfx = builder.add_mark_set(gl_cap_active + ["gl_we", "gl_af_init"])
    if short_rules:
        builder.add_lookup(6, [builder.chain2_sub(["gl_af_init"], short_cls, {"gl_af_init": 1}, {}, {1: short_rules})], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_af_sfx, in_calt=True)
    sfx_all = sorted([(s, p["non_ent_cluster"]) for s in p["non_ent_suffixes"]] + list(p["suffixes"]), key=lambda x: (-len(x[0]), x[0]))
    seen_sfx: Set[str] = set()
    sfx_rules = []
    for sw, cid in sfx_all:
        if sw in seen_sfx or not (0 <= cid < p["cap_num_af"]) or not all(ch in ch_to_cls for ch in sw):
            continue
        seen_sfx.add(sw)
        sfx_rules.append(([27] + [ch_to_cls[ch] for ch in reversed(sw)], [], [], [(0, _get_af_lk(cid))]))
    if sfx_rules:
        builder.add_lookup(6, [builder.chain2_sub(["gl_af_init"], letter_bt_cls, {"gl_af_init": 1}, {}, {1: sfx_rules})], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_af_sfx, in_calt=True)

    used_pf = sorted({c for _, c in p["prefixes"] if 0 <= c < p["cap_num_af"]})
    if used_pf:
        set_pf = {c: builder.add_lookup(1, [builder.single_sub({"gl_pf_init": f"gl_pf_{c}"})]) for c in used_pf}
        pfx_sorted = sorted(p["prefixes"], key=lambda x: (-len(x[0]), x[0]))
        pfx_dict = {pw: cid for pw, cid in pfx_sorted if 0 <= cid < p["cap_num_af"] and all(ch in ch_to_cls for ch in pw)}
        pfx_rules = []
        seen_pfx: Set[str] = set()
        for pw, cid in pfx_sorted:
            if pw in seen_pfx or not (0 <= cid < p["cap_num_af"]) or not all(ch in ch_to_cls for ch in pw):
                continue
            seen_pfx.add(pw)
            bt = [27 + ch_to_cls[pw[0]]]
            la = [ch_to_cls[ch] for ch in pw[1:]]
            shorter_cid = next((pfx_dict[pw[:k]] for k in range(len(pw) - 1, 1, -1) if pw[:k] in pfx_dict), None)
            pfx_rules.append((bt, [], la + [27], [(0, set_pf[shorter_cid])] if shorter_cid is not None else []))
            pfx_rules.append((bt, [], la, [(0, set_pf[cid])]))
        if pfx_rules:
            builder.add_lookup(6, [builder.chain2_sub(["gl_pf_init"], letter_bt_cls, {"gl_pf_init": 1}, letter_bt_cls, {1: pfx_rules})], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_cap_active + ["gl_pf_init", "gl_we"]), in_calt=True)
            builder.add_lookup(
                6,
                [builder.chain2_sub(["gl_af_init"], {f"gl_pf_{c}": c + 1 for c in used_pf}, {"gl_af_init": 1}, {}, {1: [([c + 1], [], [], [(0, _get_af_lk(c))]) for c in used_pf]})],
                flag=LF_IGNORE_BASE_GLYPHS,
                mark_set_idx=builder.add_mark_set([f"gl_pf_{c}" for c in used_pf] + gl_af_all + ["gl_af_init", "gl_pf_init"]),
                in_calt=True,
            )
    builder.add_lookup(1, [builder.single_sub({"gl_af_init": f"gl_af_{p['default_cluster']}"})], in_calt=True)

    primes, mults, seeds = p["primes"], p["mults"], p["seeds"]
    hd_expand = {
        f"gl_hd_{c}": [hash_glyph_name(j, (mults[j] * seeds[j] + (ord(c) - 64)) % primes[j]) for j in range(6)]
        for c in upper_chars
    }
    builder.add_lookup(2, [builder.multi_sub(hd_expand)], in_calt=True)
    cont_expand: Dict[str, List[str]] = {}
    for c in upper_chars:
        cont_expand[f"gl_cu_{c}"] = [word_char_glyph_name(j, c.lower()) for j in range(6)]
    for c in lower_chars:
        cont_expand[f"gl_cl_{c}"] = [word_char_glyph_name(j, c) for j in range(6)]
    builder.add_lookup(2, [builder.multi_sub(cont_expand)], in_calt=True)

    ms_h_wc = [builder.add_mark_set(gl_h_groups[j] + gl_wc_groups[j] + ["gl_we"]) for j in range(6)]
    hash_lig_tables: List[List[ot.LigatureSubst]] = []
    for j in range(6):
        pj, mj = primes[j], mults[j]
        ligs = {
            (hash_glyph_name(j, s), word_char_glyph_name(j, c)): hash_glyph_name(j, (s * mj + (ord(c) - 96)) % pj)
            for s in range(pj) for c in lower_chars
        }
        hash_lig_tables.append([builder.lig_sub(ch) for ch in chunk_ligature_subst(ligs, max_first=0, glyph_map=glyph_map, max_entries=PAIR_LIG_CHUNK)])
    for _ in range(MAX_HASH_PASSES):
        for j in range(6):
            builder.add_lookup(4, hash_lig_tables[j], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_h_wc[j], in_calt=True)

    dup_map: Dict[str, List[str]] = {}
    for j in range(6):
        for s in range(primes[j]):
            hg = hash_glyph_name(j, s)
            seq = [hg]
            if j == 0:
                seq.append(f"gl_tag_hi_{s & 3}")
            elif j == 1:
                seq.append(f"gl_tag_lo_{s & 31:02d}")
            elif j == 2:
                seq.append(f"gl_tag_lc_{s & 3}")
            if j in (0, 2, 4):
                seq.extend(f"gl_bb{j}_{bit}" for bit in BIT_WEIGHTS if s & bit)
            else:
                if j == 1:
                    seq.append(f"gl_btag_lo_{s & 31:02d}")
                elif j == 3:
                    seq.append(f"gl_btag_lc_{s & 15:02d}")
                seq.append(bigram_hash_glyph_name(j, s))
            dup_map[hg] = seq
    builder.add_lookup(2, [builder.multi_sub(ch) for ch in chunk_multiple_subst(dup_map, glyph_map)], in_calt=True)

    to_lo_fail_lk = builder.add_lookup(1, [builder.single_sub({g: "gl_lo_fail" for g in gl_tag_lo_all})])
    builder.add_lookup(6, [builder.chain3_sub([], [gl_tag_lo_all], [gl_wc_groups[0]], [(0, to_lo_fail_lk)])], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_tag_lo_all + gl_wc_groups[0] + ["gl_we"]), in_calt=True)
    to_blo_fail_lk = builder.add_lookup(1, [builder.single_sub({g: "gl_lo_fail" for g in gl_btag_lo_all})])
    builder.add_lookup(6, [builder.chain3_sub([], [gl_btag_lo_all], [gl_wc_groups[0]], [(0, to_blo_fail_lk)])], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_btag_lo_all + gl_wc_groups[0] + ["gl_we"]), in_calt=True)

    ms_pairs = [builder.add_mark_set(gl_h_groups[2 * i] + gl_h_groups[2 * i + 1] + ["gl_we"]) for i in range(3)]
    u_lo_xlc_shift = p["u_lo_bits"] + p["u_xlc_bits"]
    u_xlc_bits = p["u_xlc_bits"]
    for part in range(3):
        p_even, p_odd = primes[2 * part], primes[2 * part + 1]
        pair_ligs = {
            (hash_glyph_name(2 * part, a), hash_glyph_name(2 * part + 1, cv)): bucket_glyph_name(a * p_odd + cv)
            for a in range(p_even) for cv in range(p_odd)
        }
        builder.add_lookup(4, [builder.lig_sub(ch) for ch in chunk_ligature_subst(pair_ligs, max_first=0, glyph_map=glyph_map, max_entries=PAIR_LIG_CHUNK)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_pairs[part], in_calt=True)
        lut = p["u_luts"][part]
        lut_map = {
            bucket_glyph_name(k): [
                f"gl_xhi_{(lut[k] >> u_lo_xlc_shift) & 63:02d}",
                f"gl_xlo_{(lut[k] >> u_xlc_bits) & 31:02d}",
                f"gl_xlc_{lut[k] & 15:02d}",
            ]
            for k in range(p["part_sizes"][part])
        }
        builder.add_lookup(2, [builder.multi_sub(ch) for ch in chunk_multiple_subst(lut_map, glyph_map, LUT_MULTI_CHUNK)], in_calt=True)

    xhi64_chunks = [
        builder.lig_sub(ch)
        for ch in chunk_ligature_subst(
            {(f"gl_xhi_{a:02d}", f"gl_xhi_{c:02d}"): f"gl_xhi_{a ^ c:02d}" for a in range(64) for c in range(64)},
            max_first=0, glyph_map=glyph_map, max_entries=PAIR_LIG_CHUNK,
        )
    ]
    xlo32_xor = builder.lig_sub({(f"gl_xlo_{a:02d}", f"gl_xlo_{c:02d}"): f"gl_xlo_{a ^ c:02d}" for a in range(32) for c in range(32)})
    xlc16_xor = builder.lig_sub({(f"gl_xlc_{a:02d}", f"gl_xlc_{c:02d}"): f"gl_xlc_{a ^ c:02d}" for a in range(16) for c in range(16)})
    ms_xhi = builder.add_mark_set(gl_xhi_all + ["gl_we"])
    ms_xlo = builder.add_mark_set(gl_xlo_all + ["gl_we"])
    ms_xlc = builder.add_mark_set(gl_xlc_all + ["gl_we"])
    for _ in range(2):
        builder.add_lookup(4, xhi64_chunks, flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_xhi, in_calt=True)
    for _ in range(2):
        builder.add_lookup(4, [xlo32_xor], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_xlo, in_calt=True)
    for _ in range(2):
        builder.add_lookup(4, [xlc16_xor], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_xlc, in_calt=True)

    u_tag_hi_ligs = {
        (f"gl_xhi_{v:02d}", f"gl_tag_hi_{t}"): (
            f"gl_gz_cand_{(v >> 2) & (p['u_num_cls'] - 1)}" if (v & 3) == t else "gl_gz_fail"
        )
        for t in range(4) for v in range(64)
    }
    builder.add_lookup(4, [builder.lig_sub(u_tag_hi_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_tag_hi_all + gl_xhi_all + ["gl_we"]), in_calt=True)
    tag_lo_ligs = {(f"gl_xlo_{v:02d}", f"gl_tag_lo_{t:02d}"): ("gl_lo_ok" if v == t else "gl_lo_fail") for t in range(32) for v in range(32)}
    builder.add_lookup(4, [builder.lig_sub(tag_lo_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_tag_lo_all + gl_xlo_all + ["gl_we"]), in_calt=True)
    u_tag_lc_ligs = {
        (f"gl_xlc_{v:02d}", f"gl_tag_lc_{t}"): (
            f"gl_lcp_cand_{(v >> 2) & (p['lc_num_lcp'] - 1)}" if (v & 3) == t else "gl_xlc_fail"
        )
        for t in range(4) for v in range(16)
    }
    builder.add_lookup(4, [builder.lig_sub(u_tag_lc_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_tag_lc_all + gl_xlc_all + ["gl_we"]), in_calt=True)

    gz_comb_ligs: Dict[Tuple[str, ...], str] = {}
    for cid in range(p["u_num_cls"]):
        gz_comb_ligs[(f"gl_gz_cand_{cid}", "gl_lo_ok")] = f"gl_gz_tmp_{cid}"
        gz_comb_ligs[(f"gl_gz_cand_{cid}", "gl_lo_fail")] = "gl_gz_tmp_0"
    gz_comb_ligs[("gl_gz_fail", "gl_lo_ok")] = "gl_gz_tmp_0"
    gz_comb_ligs[("gl_gz_fail", "gl_lo_fail")] = "gl_gz_tmp_0"
    builder.add_lookup(4, [builder.lig_sub(gz_comb_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_gz_cand_all + ["gl_gz_fail", "gl_lo_ok", "gl_lo_fail", "gl_we"]), in_calt=True)

    gz_xlc_comb_ligs: Dict[Tuple[str, ...], str] = {}
    for cid in range(p["u_num_cls"]):
        for lcp in range(p["lc_num_lcp"]):
            out_idx = 0 if cid == 0 else cid * p["lc_num_lcp"] + lcp
            gz_xlc_comb_ligs[(f"gl_gz_tmp_{cid}", f"gl_lcp_cand_{lcp}")] = f"gl_gzlc_{out_idx:02d}"
        gz_xlc_comb_ligs[(f"gl_gz_tmp_{cid}", "gl_xlc_fail")] = "gl_gzlc_00"
    builder.add_lookup(4, [builder.lig_sub(gz_xlc_comb_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_gz_tmp_all + gl_lcp_cand_all + ["gl_xlc_fail", "gl_we"]), in_calt=True)

    we_to_gze_lks = {idx: builder.add_lookup(1, [builder.single_sub({"gl_we": f"gl_gze_{idx:02d}"})]) for idx in used_gzlc}
    builder.add_lookup(
        6,
        [builder.chain2_sub(["gl_we"], {f"gl_gzlc_{idx:02d}": pos for pos, idx in enumerate(used_gzlc, start=1)}, {"gl_we": 1}, {}, {1: [([pos], [], [], [(0, we_to_gze_lks[idx])]) for pos, idx in enumerate(used_gzlc, start=1)]})],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=builder.add_mark_set(gl_gzlc_all + ["gl_we"]),
        in_calt=True,
    )

    sh_to_stf = {
        "gl_sh_0": struct_glyph_name(ST_ALPHA_TI_BOS),
        "gl_sh_1": struct_glyph_name(ST_ALPHA_TI_MID),
        "gl_sh_2": struct_glyph_name(ST_ALPHA_UPPER),
        "gl_sh_3": struct_glyph_name(ST_ALPHA_CAMEL),
    }
    pack_ligs: Dict[Tuple[str, ...], str] = {}
    for idx in used_gzlc:
        gz = idx // p["lc_num_lcp"]
        lcp = idx % p["lc_num_lcp"]
        gze_g = f"gl_gze_{idx:02d}"
        for sh in range(p["cap_num_sh"]):
            for af in range(p["cap_num_af"]):
                pack_ligs[(f"gl_sh_{sh}", gze_g, f"gl_af_{af}")] = word_glyph_name(
                    pack_capitalized_word_id(gz, sh, af, p["cap_num_sh"], p["cap_num_af"])
                )
        for af in range(p["cap_num_af"]):
            pack_ligs[("gl_sh_lc", gze_g, f"gl_af_{af}")] = word_glyph_name(
                pack_lowercase_word_id(gz, lcp, af, p["lc_cand_offset"], p["lc_num_lcp"], p["cap_num_af"])
            )
    sh_emit_stf_map = {sh_g: [sh_g, stf_g] for sh_g, stf_g in sh_to_stf.items()}
    builder.add_lookup(2, [builder.multi_sub(sh_emit_stf_map)], in_calt=True)
    builder.add_lookup(
        4,
        [builder.lig_sub(ch) for ch in chunk_ligature_subst(pack_ligs, max_first=0, glyph_map=glyph_map, max_entries=PAIR_LIG_CHUNK)],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=builder.add_mark_set(gl_sh_all + gl_gze_all + gl_af_all),
        in_calt=True,
    )

    gl_w_xor = [word_glyph_name(wid) for wid in range(p["ctx_offset"])]
    gl_w_ctx = [word_glyph_name(wid) for wid in range(p["ctx_offset"], p["total_states"])]
    emit_bg_xor_lk = builder.add_lookup(2, [builder.multi_sub({
        sg: [sg, "gl_bsep", bigram_hash_glyph_name(0, 0), bigram_hash_glyph_name(2, 0), bigram_hash_glyph_name(4, 0)]
        for sg in gl_stf_all
    })])
    emit_bg_bar_lk = builder.add_lookup(2, [builder.multi_sub({
        sg: [sg, "gl_bg_bar"]
        for sg in gl_stf_all
    })])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([gl_w_xor], [gl_stf_all], [], [(0, emit_bg_xor_lk)]),
            builder.chain3_sub([gl_w_ctx], [gl_stf_all], [], [(0, emit_bg_bar_lk)]),
        ],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=builder.add_mark_set(gl_w_all + gl_stf_all),
        in_calt=True,
    )

    ms_b_bits = {
        (j, bit): builder.add_mark_set([f"gl_bb{j}_{bit}"] + gl_bh_groups[j] + ["gl_bsep"])
        for j in (0, 2, 4) for bit in BIT_WEIGHTS
    }
    for bit in BIT_WEIGHTS:
        add_map = {
            bigram_hash_glyph_name(j, s): bigram_hash_glyph_name(j, s + bit)
            for j in (0, 2, 4) for s in range(primes[j]) if s + bit < primes[j]
        }
        if not add_map:
            continue
        add_bit_lk = builder.add_lookup(1, [builder.single_sub(add_map)])
        for j in (0, 2, 4):
            in_g = [bigram_hash_glyph_name(j, s) for s in range(primes[j]) if s + bit < primes[j]]
            if in_g:
                builder.add_lookup(6, [builder.chain3_sub([["gl_bsep"], [f"gl_bb{j}_{bit}"]], [in_g], [], [(0, add_bit_lk)])], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_b_bits[(j, bit)], in_calt=True)

    builder.add_lookup(2, [builder.multi_sub({bigram_hash_glyph_name(0, s): [f"gl_btag_hi_{s & 3}", bigram_hash_glyph_name(0, s)] for s in range(primes[0])})], in_calt=True)
    ms_bh_pairs = [builder.add_mark_set(gl_bh_groups[2 * i] + gl_bh_groups[2 * i + 1] + ["gl_bg_bar"]) for i in range(3)]
    b_lo_xlc_shift = p["b_lo_bits"] + p["b_xlc_bits"]
    b_xlc_bits = p["b_xlc_bits"]
    for part in range(3):
        p_even, p_odd = primes[2 * part], primes[2 * part + 1]
        bpair_ligs = {
            (bigram_hash_glyph_name(2 * part, a), bigram_hash_glyph_name(2 * part + 1, cv)): bucket_glyph_name(a * p_odd + cv)
            for a in range(p_even) for cv in range(p_odd)
        }
        builder.add_lookup(4, [builder.lig_sub(ch) for ch in chunk_ligature_subst(bpair_ligs, max_first=0, glyph_map=glyph_map, max_entries=PAIR_LIG_CHUNK)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_bh_pairs[part], in_calt=True)
        blut = p["b_luts"][part]
        blut_map = {
            bucket_glyph_name(k): [
                f"gl_xhi_{(blut[k] >> b_lo_xlc_shift) & 63:02d}",
                f"gl_xlo_{(blut[k] >> b_xlc_bits) & 31:02d}",
                f"gl_xlc_{blut[k] & 15:02d}",
            ]
            for k in range(p["part_sizes"][part])
        }
        builder.add_lookup(2, [builder.multi_sub(ch) for ch in chunk_multiple_subst(blut_map, glyph_map, LUT_MULTI_CHUNK)], in_calt=True)

    for _ in range(2):
        builder.add_lookup(4, xhi64_chunks, flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_bxhi_all + ["gl_bsep"]), in_calt=True)
    for _ in range(2):
        builder.add_lookup(4, [xlo32_xor], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_xlo_all + ["gl_bsep"]), in_calt=True)
    for _ in range(2):
        builder.add_lookup(4, [xlc16_xor], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_xlc_all + ["gl_bsep"]), in_calt=True)

    b_tag_hi_ligs = {
        (f"gl_btag_hi_{t}", f"gl_xhi_{v:02d}"): (
            f"gl_bg_cand_{(v >> 2) & (p['b_num_cls'] - 1)}" if (v & 3) == t else "gl_bg_fail"
        )
        for t in range(4) for v in range(64)
    }
    builder.add_lookup(4, [builder.lig_sub(b_tag_hi_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_btag_hi_all + gl_bxhi_all + ["gl_bsep"]), in_calt=True)
    b_tag_lo_ligs = {(f"gl_xlo_{v:02d}", f"gl_btag_lo_{t:02d}"): ("gl_lo_ok" if v == t else "gl_lo_fail") for t in range(32) for v in range(32)}
    builder.add_lookup(4, [builder.lig_sub(b_tag_lo_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_btag_lo_all + gl_xlo_all + ["gl_bsep", "gl_bg_bar"]), in_calt=True)
    b_tag_lc_ligs = {(f"gl_xlc_{v:02d}", f"gl_btag_lc_{t:02d}"): ("gl_lo_ok" if v == t else "gl_xlc_fail") for t in range(16) for v in range(16)}
    builder.add_lookup(4, [builder.lig_sub(b_tag_lc_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_btag_lc_all + gl_xlc_all + ["gl_bsep", "gl_bg_bar"]), in_calt=True)

    bg_comb_ligs: Dict[Tuple[str, ...], str] = {}
    for cid in range(p["b_num_cls"]):
        bg_comb_ligs[(f"gl_bg_cand_{cid}", "gl_lo_ok", "gl_lo_ok")] = f"gl_bg_raw_{cid}"
        for lo_r in ("gl_lo_ok", "gl_lo_fail"):
            for lc_r in ("gl_lo_ok", "gl_xlc_fail"):
                if (lo_r, lc_r) != ("gl_lo_ok", "gl_lo_ok"):
                    bg_comb_ligs[(f"gl_bg_cand_{cid}", lo_r, lc_r)] = "gl_bg_raw_0"
    for lo_r in ("gl_lo_ok", "gl_lo_fail"):
        for lc_r in ("gl_lo_ok", "gl_xlc_fail"):
            bg_comb_ligs[("gl_bg_fail", lo_r, lc_r)] = "gl_bg_raw_0"
    builder.add_lookup(4, [builder.lig_sub(bg_comb_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(gl_bg_cand_all + ["gl_bg_fail", "gl_lo_ok", "gl_lo_fail", "gl_xlc_fail", "gl_bsep"]), in_calt=True)

    ms_wtape = builder.add_mark_set(gl_w_all)
    ms_stftape = builder.add_mark_set(gl_stf_all)
    pad_lead_map = {wg: [w_bos, "gl_stf_pad", w_bos, "gl_stf_pad", w_bos, "gl_stf_pad", wg] for wg in gl_w_all}
    pad_lead_lk = builder.add_lookup(2, [builder.multi_sub(ch) for ch in chunk_multiple_subst(pad_lead_map, glyph_map)])
    builder.add_lookup(6, [builder.chain3_sub([gl_w_all], [gl_w_all], [], []), builder.chain3_sub([], [gl_w_all], [], [(0, pad_lead_lk)])], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_wtape, in_calt=True)
    pad_trail_map = {sg: [sg, w_bos, struct_glyph_name(ST_NON_CAND), w_bos, struct_glyph_name(ST_NON_CAND), w_bos, struct_glyph_name(ST_NON_CAND)] for sg in gl_stf_all}
    pad_trail_lk = builder.add_lookup(2, [builder.multi_sub(ch) for ch in chunk_multiple_subst(pad_trail_map, glyph_map)])
    builder.add_lookup(6, [builder.chain3_sub([], [gl_stf_all], [gl_stf_all], []), builder.chain3_sub([], [gl_stf_all], [], [(0, pad_trail_lk)])], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_stftape, in_calt=True)

    stf_init_map: Dict[str, List[str]] = {
        struct_glyph_name(ST_NON_CAND): [struct_glyph_name(ST_NON_CAND), "gl_bg_0", tree_reg_glyph_name(0)],
        "gl_stf_pad": ["gl_stf_pad", "gl_bg_0", tree_reg_glyph_name(0)],
    }
    base_scores = [score_glyph_name(c, 64) for c in range(num_classes)]
    for st_i in range(1, NUM_STRUCT_STATES):
        sg = struct_glyph_name(st_i)
        stf_init_map[sg] = [sg, "gl_bg_0"] + base_scores + [tree_reg_glyph_name(0)]
    builder.add_lookup(2, [builder.multi_sub(stf_init_map)], in_calt=True)

    bg_set_lks = [builder.add_lookup(1, [builder.single_sub({"gl_bg_0": f"gl_bg_{cid}"})]) for cid in range(1, p["b_num_cls"])]
    builder.add_lookup(
        6,
        [builder.chain2_sub(["gl_bg_0"], {f"gl_bg_raw_{cid}": cid for cid in range(1, p["b_num_cls"])}, {"gl_bg_0": 1}, {}, {1: [([cid], [], [], [(0, bg_set_lks[cid - 1])]) for cid in range(1, p["b_num_cls"])]})],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=builder.add_mark_set(gl_bg_raw_all + gl_bg_all + ["gl_bg_bar"]),
        in_calt=True,
    )

    ms_wtape_tr = builder.add_mark_set(gl_w_all + gl_tr_all)
    ms_stftape_tr = builder.add_mark_set(gl_stf_tape + gl_tr_all)
    ms_bgtape_tr = builder.add_mark_set(gl_bg_all + gl_tr_all)
    ms_p1tape_tr = builder.add_mark_set(gl_p1_all + gl_tr_all)
    ms_p2tape_tr = builder.add_mark_set(gl_p2_tape + gl_tr_all)
    ms_sc_tr = [builder.add_mark_set(gl_sc_groups[c] + gl_tr_all) for c in range(num_classes)]

    set_bit_lks = [
        builder.add_lookup(1, [builder.single_sub({tree_reg_glyph_name(k): tree_reg_glyph_name(k | (1 << d)) for k in range(128)})])
        for d in range(7)
    ]
    reset_tr_subtable = builder.single_sub({tree_reg_glyph_name(k): tree_reg_glyph_name(0) for k in range(128)})
    sc_delta_lk: List[Dict[int, int]] = [{} for _ in range(num_classes)]

    def _get_sc_delta_lk(class_idx: int, delta_val: int) -> int:
        lk = sc_delta_lk[class_idx].get(delta_val)
        if lk is None:
            lk = builder.add_lookup(
                1,
                [builder.single_sub({score_glyph_name(class_idx, v): score_glyph_name(class_idx, max(0, min(127, v + delta_val))) for v in range(128)})],
            )
            sc_delta_lk[class_idx][delta_val] = lk
        return lk

    def _emit_split(split_spec: dict, bit_lk: int) -> None:
        tape, offset = parse_feature_spec(str(split_spec["feature"]))
        values = [int(x) for x in split_spec.get("mask_values", [])]
        if tape == "w":
            tape_all, mfs = gl_w_all, ms_wtape_tr
            mask_glyphs = [word_glyph_name(x) for x in values if 0 <= x < p["total_states"]]
        elif tape == "stf":
            tape_all, mfs = gl_stf_tape, ms_stftape_tr
            mask_glyphs = [struct_glyph_name(x) for x in values if 0 <= x < NUM_STRUCT_STATES]
            if 0 in values:
                mask_glyphs.append("gl_stf_pad")
        elif tape == "bg":
            tape_all, mfs = gl_bg_all, ms_bgtape_tr
            mask_glyphs = [f"gl_bg_{x}" for x in values if 0 <= x < p["b_num_cls"]]
        elif tape == "p1":
            tape_all, mfs = gl_p1_all, ms_p1tape_tr
            mask_glyphs = [f"gl_p1_{x:02d}" for x in values if 0 <= x < p["p1_total"]]
        elif tape == "p2":
            tape_all, mfs = gl_p2_tape, ms_p2tape_tr
            mask_glyphs = [f"gl_p2_{x}" for x in values if 0 <= x <= num_classes]
            if 0 in values:
                mask_glyphs.append("gl_p2_pad")
        else:
            raise ValueError(f"Unsupported tape: {tape!r}")
        if not mask_glyphs:
            return
        if offset == 0:
            bt, la = [mask_glyphs], []
        elif offset < 0:
            bt = [tape_all, gl_tr_all] * (-offset) + [mask_glyphs]
            la = []
        else:
            bt = []
            la = [tape_all, gl_tr_all] * (offset - 1) + [mask_glyphs]
        builder.add_lookup(6, [builder.chain3_sub(bt, [gl_tr_all], la, [(0, bit_lk)])], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=mfs, in_calt=True)

    def _run_shared_trunk_trees(trees: Sequence[dict]) -> None:
        for tree in trees:
            splits = tree["splits"][:7]
            num_splits = len(splits)
            for depth_idx, split_spec in enumerate(splits):
                _emit_split(split_spec, set_bit_lks[num_splits - 1 - depth_idx])
            leaves_by_cls = tree["leaves"]
            num_leaves = 1 << num_splits
            for class_idx, class_name in enumerate(class_labels):
                leaf_vals = leaves_by_cls.get(class_name, [])
                if not leaf_vals:
                    continue
                la_cls: Dict[str, int] = {}
                used_deltas: List[int] = []
                delta_to_bkt: Dict[int, int] = {}
                for k in range(min(num_leaves, len(leaf_vals))):
                    delta_val = max(-8, min(8, int(leaf_vals[k])))
                    if delta_val == 0:
                        continue
                    if delta_val not in delta_to_bkt:
                        delta_to_bkt[delta_val] = len(used_deltas) + 1
                        used_deltas.append(delta_val)
                    la_cls[tree_reg_glyph_name(k)] = delta_to_bkt[delta_val]
                if used_deltas:
                    rules = [([], [], [delta_to_bkt[dv]], [(0, _get_sc_delta_lk(class_idx, dv))]) for dv in used_deltas]
                    sc_in = gl_sc_groups[class_idx]
                    builder.add_lookup(6, [builder.chain2_sub(sc_in, {}, {g: 1 for g in sc_in}, la_cls, {1: rules})], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_sc_tr[class_idx], in_calt=True)
            builder.add_lookup(1, [reset_tr_subtable], in_calt=True)

    _run_shared_trunk_trees(p["pass1_trees"])

    for class_idx, class_name in enumerate(class_labels):
        t1, t2, t3 = p["p1_bin_edges"][class_name]
        bmap = {
            score_glyph_name(class_idx, v): [score_glyph_name(class_idx, v), f"gl_p1b{class_idx}_{int(v >= t1) + int(v >= t2) + int(v >= t3)}"]
            for v in range(128)
        }
        builder.add_lookup(2, [builder.multi_sub(bmap)], in_calt=True)

    num_pairs = (num_classes + 1) // 2
    for pair_idx in range(num_pairs):
        c_a = pair_idx * 2
        c_b = c_a + 1
        out_prefix = f"gl_p1p{pair_idx}"
        if c_b < num_classes:
            ga_all = [f"gl_p1b{c_a}_{k}" for k in range(4)]
            gb_all = [f"gl_p1b{c_b}_{k}" for k in range(4)]
            builder.add_lookup(
                4,
                [builder.lig_sub({(f"gl_p1b{c_a}_{a}", f"gl_p1b{c_b}_{b}"): f"{out_prefix}_{_pair_p1_tier(a, b)}" for a in range(4) for b in range(4)})],
                flag=LF_IGNORE_BASE_GLYPHS,
                mark_set_idx=builder.add_mark_set(ga_all + gb_all),
                in_calt=True,
            )
        else:
            builder.add_lookup(
                1,
                [builder.single_sub({f"gl_p1b{c_a}_{a}": f"{out_prefix}_{4 if a == 3 else a}" for a in range(4)})],
                in_calt=True,
            )

    def _p1_final_glyph(c_local: int, tier: int) -> str:
        if tier == 0:
            return "gl_p1_00"
        return f"gl_p1_{1 + c_local * 4 + (tier - 1):02d}"

    if num_pairs == 1:
        single_p1_map = {"gl_p1p0_0": "gl_p1_00"}
        for k in range(1, 9):
            single_p1_map[f"gl_p1p0_{k}"] = _p1_final_glyph((k - 1) // 4, ((k - 1) % 4) + 1)
        builder.add_lookup(1, [builder.single_sub(single_p1_map)], in_calt=True)
    elif num_pairs == 2:
        p0_g = [f"gl_p1p0_{k}" for k in range(9)]
        p1_g = [f"gl_p1p1_{k}" for k in range(9)]
        ligs = {}
        for a in range(9):
            for b in range(9):
                wc, wt = _merge_p1_groups(a, b, 2)
                ligs[(f"gl_p1p0_{a}", f"gl_p1p1_{b}")] = _p1_final_glyph(wc, wt)
        builder.add_lookup(4, [builder.lig_sub(ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(p0_g + p1_g), in_calt=True)
    elif num_pairs == 3:
        p0_g = [f"gl_p1p0_{k}" for k in range(9)]
        p1_g = [f"gl_p1p1_{k}" for k in range(9)]
        p2_g = [f"gl_p1p2_{k}" for k in range(9)]
        m01_g = [f"gl_p1m_{k:02d}" for k in range(17)]
        ligs_01 = {}
        for a in range(9):
            for b in range(9):
                wc, wt = _merge_p1_groups(a, b, 2)
                ligs_01[(f"gl_p1p0_{a}", f"gl_p1p1_{b}")] = "gl_p1m_00" if wt == 0 else f"gl_p1m_{1 + wc * 4 + (wt - 1):02d}"
        builder.add_lookup(4, [builder.lig_sub(ligs_01)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(p0_g + p1_g), in_calt=True)
        ligs_fin = {}
        for a in range(17):
            for b in range(9):
                wc, wt = _merge_p1_groups(a, b, 4)
                ligs_fin[(f"gl_p1m_{a:02d}", f"gl_p1p2_{b}")] = _p1_final_glyph(wc, wt)
        builder.add_lookup(4, [builder.lig_sub(ligs_fin)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(m01_g + p2_g), in_calt=True)
    else:
        p0_g = [f"gl_p1p0_{k}" for k in range(9)]
        p1_g = [f"gl_p1p1_{k}" for k in range(9)]
        p2_g = [f"gl_p1p2_{k}" for k in range(9)]
        p3_g = [f"gl_p1p3_{k}" for k in range(9)]
        m01_g = [f"gl_p1m_{k:02d}" for k in range(17)]
        m23_g = [f"gl_p1m2_{k:02d}" for k in range(17)]
        ligs_01 = {
            (f"gl_p1p0_{a}", f"gl_p1p1_{b}"): (
                "gl_p1m_00" if (wt := _merge_p1_groups(a, b, 2))[1] == 0 else f"gl_p1m_{1 + wt[0] * 4 + (wt[1] - 1):02d}"
            )
            for a in range(9) for b in range(9)
        }
        ligs_23 = {
            (f"gl_p1p2_{a}", f"gl_p1p3_{b}"): (
                "gl_p1m2_00" if (wt := _merge_p1_groups(a, b, 2))[1] == 0 else f"gl_p1m2_{1 + wt[0] * 4 + (wt[1] - 1):02d}"
            )
            for a in range(9) for b in range(9)
        }
        builder.add_lookup(4, [builder.lig_sub(ligs_01)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(p0_g + p1_g), in_calt=True)
        builder.add_lookup(4, [builder.lig_sub(ligs_23)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(p2_g + p3_g), in_calt=True)
        ligs_fin = {}
        for a in range(17):
            for b in range(17):
                wc, wt = _merge_p1_groups(a, b, 4)
                ligs_fin[(f"gl_p1m_{a:02d}", f"gl_p1m2_{b:02d}")] = _p1_final_glyph(wc, wt)
        builder.add_lookup(4, [builder.lig_sub(ligs_fin)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set(m01_g + m23_g), in_calt=True)

    ncm = p["p1_non_cand_map"]
    default_p1_nc = ncm.get("OTHER", p["p1_active_states"])
    w_to_p1_nc: Dict[str, str] = {}
    for k, wid in fx.items():
        if k in ncm:
            w_to_p1_nc[word_glyph_name(wid)] = f"gl_p1_{ncm[k]:02d}"
    w_to_p1_nc[w_bos] = f"gl_p1_{ncm.get('BOS', default_p1_nc):02d}"
    ms_nc_p1 = builder.add_mark_set(gl_w_all + [struct_glyph_name(ST_NON_CAND)])
    nc_lks: Dict[str, int] = {}
    for wg, p1g in w_to_p1_nc.items():
        lk = nc_lks.get(p1g)
        if lk is None:
            lk = builder.add_lookup(2, [builder.multi_sub({struct_glyph_name(ST_NON_CAND): [struct_glyph_name(ST_NON_CAND), p1g]})])
            nc_lks[p1g] = lk
    nc_def_lk = nc_lks.setdefault(
        f"gl_p1_{default_p1_nc:02d}",
        builder.add_lookup(2, [builder.multi_sub({struct_glyph_name(ST_NON_CAND): [struct_glyph_name(ST_NON_CAND), f"gl_p1_{default_p1_nc:02d}"]})]),
    )
    builder.add_lookup(
        6,
        [builder.chain3_sub([[wg]], [[struct_glyph_name(ST_NON_CAND)]], [], [(0, nc_lks[p1g])]) for wg, p1g in w_to_p1_nc.items()]
        + [builder.chain3_sub([], [[struct_glyph_name(ST_NON_CAND)]], [], [(0, nc_def_lk)])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_nc_p1,
        in_calt=True,
    )
    builder.add_lookup(2, [builder.multi_sub({"gl_stf_pad": ["gl_stf_pad", f"gl_p1_{ncm.get('BOS', default_p1_nc):02d}"]})], in_calt=True)

    _run_shared_trunk_trees(p["pass2_trees"])

    hrec_shift = p["hrec_shift"]
    hrec_map = {score_glyph_name(c, v): score_glyph_name(c, min(127, v + hrec_shift)) for c in range(num_classes) for v in range(128)}
    hrec_lk = builder.add_lookup(1, [builder.single_sub(hrec_map)], in_calt=False)

    hyst_gap = p["hyst_gap"]
    margin_map: Dict[str, str] = {}
    for class_idx, class_name in enumerate(class_labels):
        t_high = p["thr"][class_name]
        t_low = t_high - hyst_gap
        for v in range(128):
            if v < t_low:
                mv = 0
            elif v < t_high:
                mv = v - t_low + 1
            else:
                mv = min(15, hyst_gap + 1 + (v - t_high) // 4)
            margin_map[score_glyph_name(class_idx, v)] = f"gl_m{class_idx}_{mv:02d}"
    builder.add_lookup(1, [builder.single_sub(margin_map)], in_calt=True)

    for pair_idx in range(num_pairs):
        c_a = pair_idx * 2
        c_b = c_a + 1
        out_p = f"gl_p2p{pair_idx}"
        if c_b < num_classes:
            ga = [f"gl_m{c_a}_{k:02d}" for k in range(16)]
            gb = [f"gl_m{c_b}_{k:02d}" for k in range(16)]
            builder.add_lookup(
                4,
                [builder.lig_sub({(f"gl_m{c_a}_{a:02d}", f"gl_m{c_b}_{b:02d}"): f"{out_p}_{_pair_margin_win(a, b):02d}" for a in range(16) for b in range(16)})],
                flag=LF_IGNORE_BASE_GLYPHS,
                mark_set_idx=builder.add_mark_set(ga + gb),
                in_calt=True,
            )
        else:
            builder.add_lookup(1, [builder.single_sub({f"gl_m{c_a}_{a:02d}": f"{out_p}_{a:02d}" for a in range(16)})], in_calt=True)

    def _p2_final(win_c: int, win_m: int) -> str:
        if win_m == 0:
            return "gl_p2_0"
        return f"gl_p2_{win_c}" if win_m > hyst_gap else f"gl_p2_w{win_c}"

    if num_pairs == 1:
        builder.add_lookup(1, [builder.single_sub({f"gl_p2p0_{w:02d}": (_p2_final(1 + _pair_margin_decode(w)[0], _pair_margin_decode(w)[1]) if w else "gl_p2_0") for w in range(31)})], in_calt=True)
    elif num_pairs == 2:
        t_ligs: Dict[Tuple[str, ...], str] = {}
        for wa in range(31):
            ca, ma = _pair_margin_decode(wa)
            for wb in range(31):
                cb, mb = _pair_margin_decode(wb)
                t_ligs[(f"gl_p2p0_{wa:02d}", f"gl_p2p1_{wb:02d}")] = "gl_p2_0" if (wa == 0 and wb == 0) else (_p2_final(1 + ca, ma) if ma >= mb else _p2_final(3 + cb, mb))
        builder.add_lookup(4, [builder.lig_sub(t_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set([f"gl_p2p0_{k:02d}" for k in range(31)] + [f"gl_p2p1_{k:02d}" for k in range(31)]), in_calt=True)
    elif num_pairs == 3:
        m01_ligs: Dict[Tuple[str, ...], str] = {}
        for wa in range(31):
            ca, ma = _pair_margin_decode(wa)
            for wb in range(31):
                cb, mb = _pair_margin_decode(wb)
                if wa == 0 and wb == 0:
                    m01_ligs[(f"gl_p2p0_{wa:02d}", f"gl_p2p1_{wb:02d}")] = "gl_p2m_00"
                elif ma >= mb:
                    m01_ligs[(f"gl_p2p0_{wa:02d}", f"gl_p2p1_{wb:02d}")] = f"gl_p2m_{ca * 15 + ma:02d}"
                else:
                    m01_ligs[(f"gl_p2p0_{wa:02d}", f"gl_p2p1_{wb:02d}")] = f"gl_p2m_{(2 + cb) * 15 + mb:02d}"
        builder.add_lookup(4, [builder.lig_sub(m01_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set([f"gl_p2p0_{k:02d}" for k in range(31)] + [f"gl_p2p1_{k:02d}" for k in range(31)]), in_calt=True)
        fin_ligs: Dict[Tuple[str, ...], str] = {}
        for wab in range(61):
            cab, mab = (0, 0) if wab == 0 else ((wab - 1) // 15, ((wab - 1) % 15) + 1)
            for wc in range(31):
                cc, mc = _pair_margin_decode(wc)
                if wab == 0 and wc == 0:
                    fin_ligs[(f"gl_p2m_{wab:02d}", f"gl_p2p2_{wc:02d}")] = "gl_p2_0"
                elif mab >= mc:
                    fin_ligs[(f"gl_p2m_{wab:02d}", f"gl_p2p2_{wc:02d}")] = _p2_final(1 + cab, mab)
                else:
                    fin_ligs[(f"gl_p2m_{wab:02d}", f"gl_p2p2_{wc:02d}")] = _p2_final(5 + cc, mc)
        builder.add_lookup(4, [builder.lig_sub(fin_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set([f"gl_p2m_{k:02d}" for k in range(61)] + [f"gl_p2p2_{k:02d}" for k in range(31)]), in_calt=True)
    else:
        for group_i, out_pfx in ((0, "gl_p2m"), (2, "gl_p2m2")):
            pa, pb = f"gl_p2p{group_i}", f"gl_p2p{group_i + 1}"
            mligs: Dict[Tuple[str, ...], str] = {}
            for wa in range(31):
                ca, ma = _pair_margin_decode(wa)
                for wb in range(31):
                    cb, mb = _pair_margin_decode(wb)
                    if wa == 0 and wb == 0:
                        mligs[(f"{pa}_{wa:02d}", f"{pb}_{wb:02d}")] = f"{out_pfx}_00"
                    elif ma >= mb:
                        mligs[(f"{pa}_{wa:02d}", f"{pb}_{wb:02d}")] = f"{out_pfx}_{ca * 15 + ma:02d}"
                    else:
                        mligs[(f"{pa}_{wa:02d}", f"{pb}_{wb:02d}")] = f"{out_pfx}_{(2 + cb) * 15 + mb:02d}"
            builder.add_lookup(4, [builder.lig_sub(mligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set([f"{pa}_{k:02d}" for k in range(31)] + [f"{pb}_{k:02d}" for k in range(31)]), in_calt=True)
        fin_ligs = {}
        for wa in range(61):
            ca, ma = (0, 0) if wa == 0 else ((wa - 1) // 15, ((wa - 1) % 15) + 1)
            for wb in range(61):
                cb, mb = (0, 0) if wb == 0 else ((wb - 1) // 15, ((wb - 1) % 15) + 1)
                if wa == 0 and wb == 0:
                    fin_ligs[(f"gl_p2m_{wa:02d}", f"gl_p2m2_{wb:02d}")] = "gl_p2_0"
                elif ma >= mb:
                    fin_ligs[(f"gl_p2m_{wa:02d}", f"gl_p2m2_{wb:02d}")] = _p2_final(1 + ca, ma)
                else:
                    fin_ligs[(f"gl_p2m_{wa:02d}", f"gl_p2m2_{wb:02d}")] = _p2_final(5 + cb, mb)
        builder.add_lookup(4, [builder.lig_sub(fin_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=builder.add_mark_set([f"gl_p2m_{k:02d}" for k in range(61)] + [f"gl_p2m2_{k:02d}" for k in range(61)]), in_calt=True)

    builder.add_lookup(2, [builder.multi_sub({
        struct_glyph_name(ST_NON_CAND): [struct_glyph_name(ST_NON_CAND), "gl_p2_0"],
        "gl_stf_pad": ["gl_stf_pad", "gl_p2_pad"],
    })], in_calt=True)

    ms_p2_only = builder.add_mark_set(gl_p2_tape)
    if p["hysteresis_same_class"]:
        prom_to_strong = {c: builder.add_lookup(1, [builder.single_sub({f"gl_p2_w{c}": f"gl_p2_{c}"})]) for c in range(1, num_classes + 1)}
        builder.add_lookup(
            6,
            [builder.chain3_sub([[f"gl_p2_{c}"]], [[f"gl_p2_w{c}"]], [], [(0, prom_to_strong[c])]) for c in range(1, num_classes + 1)],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=ms_p2_only,
            in_calt=True,
        )
        for c in range(1, num_classes + 1):
            builder.add_lookup(8, [builder.rchain_sub({f"gl_p2_w{c}": f"gl_p2_{c}"}, lookahead=[[f"gl_p2_{c}"]])], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_p2_only, in_calt=True)
    builder.add_lookup(1, [builder.single_sub({g: "gl_p2_0" for g in gl_p2_weak})], in_calt=True)

    reset_bio_tr_sub = builder.single_sub({
        **{g: tree_reg_glyph_name(0) for g in gl_lv_all},
        **{tree_reg_glyph_name(k): tree_reg_glyph_name(0) for k in range(1, 64)},
    })
    lv_la_cls = {leaf_vote_glyph_name(d): i + 1 for i, d in enumerate(SCORE_DELTAS_D6)}
    init_bio_lk = builder.add_lookup(2, [builder.multi_sub({f"gl_p2_{c}": [f"gl_p2_{c}", bio_score_glyph_name(32)] for c in range(1, num_classes + 1)})])
    builder.add_lookup(
        6,
        [builder.chain3_sub([[f"gl_p2_{c}"]], [[f"gl_p2_{c}"]], [], [(0, init_bio_lk)]) for c in range(1, num_classes + 1)],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_p2_only,
        in_calt=True,
    )
    bio_dlks = {
        d: builder.add_lookup(1, [builder.single_sub({bio_score_glyph_name(v): bio_score_glyph_name(max(0, min(63, v + d))) for v in range(64)})])
        for d in SCORE_DELTAS_D6
    }
    bio_add_st = builder.chain2_sub(
        gl_biosc_all, {}, {g: 1 for g in gl_biosc_all}, lv_la_cls,
        {1: [([], [], [i + 1], [(0, bio_dlks[d])]) for i, d in enumerate(SCORE_DELTAS_D6)]},
    )
    ms_biosc_lv = builder.add_mark_set(gl_biosc_all + gl_lv_all + gl_tr_all)
    for tree in p["bio_trees"]:
        splits = tree["splits"][:6]
        num_splits = len(splits)
        leaves = [int(v) for v in tree["leaves"]]
        leaf_map = {
            tree_reg_glyph_name(k): leaf_vote_glyph_name(max(-4, min(4, leaves[k] if k < len(leaves) else 0)))
            for k in range(1 << num_splits)
            if (leaves[k] if k < len(leaves) else 0) != 0
        }
        if not leaf_map:
            continue
        for depth_idx, split_spec in enumerate(splits):
            _emit_split(split_spec, set_bit_lks[num_splits - 1 - depth_idx])
        builder.add_lookup(1, [builder.single_sub(leaf_map)], in_calt=True)
        builder.add_lookup(6, [bio_add_st], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_biosc_lv, in_calt=True)
        builder.add_lookup(1, [reset_bio_tr_sub], in_calt=True)

    bio_thr = p["bio_split_thr"]
    builder.add_lookup(1, [builder.single_sub({bio_score_glyph_name(v): ("gl_bio_split" if v >= bio_thr else "gl_bio_cont") for v in range(64)})], in_calt=True)

    p2_to_v_b = {f"gl_p2_{c}": [f"gl_p2_{c}", f"gl_v_B_{c}"] for c in range(1, num_classes + 1)}
    p2_to_v_b["gl_p2_0"] = ["gl_p2_0", "gl_v_O"]
    p2_to_v_i_lks = {c: builder.add_lookup(2, [builder.multi_sub({f"gl_p2_{c}": [f"gl_p2_{c}", f"gl_v_I_{c}"]})]) for c in range(1, num_classes + 1)}
    emit_v_b_lk = builder.add_lookup(2, [builder.multi_sub(p2_to_v_b)])
    builder.add_lookup(
        6,
        [builder.chain3_sub([], [[f"gl_p2_{c}"]], [["gl_bio_cont"]], [(0, p2_to_v_i_lks[c])]) for c in range(1, num_classes + 1)]
        + [builder.chain3_sub([], [gl_p2_all], [], [(0, emit_v_b_lk)])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=builder.add_mark_set(gl_p2_tape + ["gl_bio_split", "gl_bio_cont"]),
        in_calt=True,
    )

    disable_all_lk = builder.add_lookup(1, [builder.single_sub({g: "gl_v_O" for g in gl_v_active})], in_calt=False)
    cls_disable_lks: List[Tuple[str, int]] = []
    for slot_idx, feat_tag in p["class_disable_features"]:
        c_i = slot_idx + 1
        if 1 <= c_i <= num_classes:
            lk = builder.add_lookup(1, [builder.single_sub({f"gl_v_B_{c_i}": "gl_v_O", f"gl_v_I_{c_i}": "gl_v_O"})], in_calt=False)
            cls_disable_lks.append((feat_tag, lk))

    paint_chars = list(dict.fromkeys(tok_any_g + base_all + latin_all + extra_alpha_g))
    cand_chars = list(dict.fromkeys(tok_any_g))
    to_fam_lk: Dict[str, int] = {}
    fam_nonspace: Dict[str, List[str]] = {}
    fam_all: Dict[str, List[str]] = {}
    fam_seed_map: Dict[str, Dict[str, str]] = {}
    for fk in class_keys:
        f_map = {g: f"{g}.{fk}" for g in paint_chars if f"{g}.{fk}" in glyph_map}
        to_fam_lk[fk] = builder.add_lookup(1, [builder.single_sub(f_map)])
        fam_all[fk] = list(f_map.values())
        ns_map = {g: f"{g}.{fk}" for g in cand_chars if f"{g}.{fk}" in glyph_map}
        fam_nonspace[fk] = list(ns_map.values())
        fam_seed_map[fk] = ns_map

    ms_v_active = builder.add_mark_set(gl_v_active)
    ms_tok_v = builder.add_mark_set(["gl_v_O"] + gl_v_active)
    ms_lm_v = builder.add_mark_set(["gl_lm", "gl_bm", "gl_sp_bar"] + gl_v_active)
    ms_lm_bm = builder.add_mark_set(["gl_lm", "gl_bm", "gl_sp_bar"])
    ms_bm_prop = builder.add_mark_set(["gl_lm", "gl_bm", "gl_sp_bar", "gl_v_O"] + gl_v_active)

    seed_in = [g for g in cand_chars if any(f"{g}.{fk}" in glyph_map for fk in class_keys)]
    v_la_cls: Dict[str, int] = {}
    for c_i in range(1, num_classes + 1):
        v_la_cls[f"gl_v_B_{c_i}"] = c_i
        v_la_cls[f"gl_v_I_{c_i}"] = c_i
    if seed_in:
        builder.add_lookup(
            6,
            [builder.chain2_sub(seed_in, {}, {g: 1 for g in seed_in}, v_la_cls, {1: [([], [], [c_i], [(0, to_fam_lk[class_keys[c_i - 1]])]) for c_i in range(1, num_classes + 1)]})],
            mark_set_idx=ms_v_active,
            in_calt=True,
        )
    for fk in class_keys:
        if fam_seed_map[fk] and fam_nonspace[fk]:
            builder.add_lookup(8, [builder.rchain_sub(fam_seed_map[fk], lookahead=[fam_nonspace[fk]])], mark_set_idx=ms_tok_v, in_calt=True)

    all_fam_ns = [g for fk in class_keys for g in fam_nonspace[fk]]
    lm_emit_map: Dict[str, List[str]] = {g: [g, "gl_lm"] for g in all_fam_ns}
    for sp in space_g:
        lm_emit_map[sp] = [sp, "gl_sp_bar"]
    if lm_emit_map:
        builder.add_lookup(2, [builder.multi_sub(lm_emit_map)], in_calt=True)

    lm_to_bm_lk = builder.add_lookup(1, [builder.single_sub({"gl_lm": "gl_bm"})])
    builder.add_lookup(
        6,
        [builder.chain3_sub([], [["gl_lm"]], [[f"gl_v_B_{c}" for c in range(1, num_classes + 1)]], [(0, lm_to_bm_lk)])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_lm_v,
        in_calt=True,
    )
    builder.add_lookup(8, [builder.rchain_sub({"gl_lm": "gl_bm"}, lookahead=[["gl_bm"]])], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_bm_prop, in_calt=True)

    if space_g:
        for fk in class_keys:
            fg = fam_nonspace[fk]
            if fg:
                builder.add_lookup(
                    6,
                    [builder.chain3_sub([["gl_lm", "gl_bm"], fg], [space_g], [["gl_sp_bar"], fg, ["gl_lm"]], [(0, to_fam_lk[fk])])],
                    mark_set_idx=ms_lm_bm,
                    in_calt=True,
                )

    w_hyphen = punct_kind_to_w["HYPHEN"]
    w_amp = punct_kind_to_w["AMP"]
    w_comma = punct_kind_to_w["COMMA"]
    ms_bridge = builder.add_mark_set([w_hyphen, w_amp, w_comma, "gl_lm", "gl_bm", "gl_sp_bar"])

    def _bridge_single_char(fk: str, ch_g: List[str], w_tok: str) -> None:
        fg = fam_nonspace[fk]
        if not (fg and ch_g):
            return
        ch_f = [f"{g}.{fk}" for g in ch_g if f"{g}.{fk}" in glyph_map]
        builder.add_lookup(6, [builder.chain3_sub([["gl_lm", "gl_bm"], fg], [ch_g], [[w_tok], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])], mark_set_idx=ms_bridge, in_calt=True)
        if space_g:
            builder.add_lookup(6, [builder.chain3_sub([["gl_lm", "gl_bm"], fg], [space_g], [["gl_sp_bar"], ch_g, [w_tok], space_g, ["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])], mark_set_idx=ms_bridge, in_calt=True)
            sp_f = [f"{s}.{fk}" for s in space_g if f"{s}.{fk}" in glyph_map]
            builder.add_lookup(6, [builder.chain3_sub([["gl_sp_bar"], sp_f], [ch_g], [[w_tok], space_g, ["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])], mark_set_idx=ms_bridge, in_calt=True)
            builder.add_lookup(6, [builder.chain3_sub([[w_tok], ch_f], [space_g], [["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])], mark_set_idx=ms_bridge, in_calt=True)

    if p["bridge_hyphen"]:
        for fk in class_keys:
            _bridge_single_char(fk, hyphen_g, w_hyphen)
    for ci in p["bridge_amp_class_indices"]:
        if 0 <= ci < num_classes:
            _bridge_single_char(class_keys[ci], amp_g, w_amp)
    for ci in p["bridge_comma_class_indices"]:
        if 0 <= ci < num_classes and comma_g and space_g:
            fk = class_keys[ci]
            fg = fam_nonspace[fk]
            if fg:
                cm_f = [f"{g}.{fk}" for g in comma_g if f"{g}.{fk}" in glyph_map]
                builder.add_lookup(6, [builder.chain3_sub([["gl_lm", "gl_bm"], fg], [comma_g], [[w_comma], space_g, ["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])], mark_set_idx=ms_bridge, in_calt=True)
                builder.add_lookup(6, [builder.chain3_sub([[w_comma], cm_f], [space_g], [["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])], mark_set_idx=ms_bridge, in_calt=True)

    for ci in p["bridge_phone_parens_class_indices"]:
        if 0 <= ci < num_classes and open_paren_g and close_paren_g:
            fk = class_keys[ci]
            fg = fam_nonspace[fk]
            op_f = [f"{g}.{fk}" for g in open_paren_g if f"{g}.{fk}" in glyph_map]
            cp_f = [f"{g}.{fk}" for g in close_paren_g if f"{g}.{fk}" in glyph_map]
            if not (fg and op_f):
                continue
            op_rules = [builder.chain3_sub([], [open_paren_g], [fg, fg, fg, close_paren_g, fg], [(0, to_fam_lk[fk])])]
            cp_rules = [builder.chain3_sub([fg, fg, fg, op_f], [close_paren_g], [fg], [(0, to_fam_lk[fk])])]
            if space_g:
                op_rules.insert(0, builder.chain3_sub([], [open_paren_g], [fg, fg, fg, close_paren_g, space_g, fg], [(0, to_fam_lk[fk])]))
                cp_rules.insert(0, builder.chain3_sub([fg, fg, fg, op_f], [close_paren_g], [space_g, fg], [(0, to_fam_lk[fk])]))
            builder.add_lookup(6, op_rules, flag=LF_IGNORE_MARKS, in_calt=True)
            builder.add_lookup(6, cp_rules, flag=LF_IGNORE_MARKS, in_calt=True)
            if space_g and cp_f:
                builder.add_lookup(6, [builder.chain3_sub([cp_f], [space_g], [fg], [(0, to_fam_lk[fk])])], flag=LF_IGNORE_MARKS, in_calt=True)

    for ci in p["bridge_initial_dot_class_indices"]:
        if 0 <= ci < num_classes and space_g and dot_g and alpha_up:
            fk = class_keys[ci]
            fg = fam_nonspace[fk]
            up_raw = [g for g in alpha_up if f"{g}.{fk}" in glyph_map]
            up_f = [f"{g}.{fk}" for g in up_raw]
            sp_f = [f"{s}.{fk}" for s in space_g if f"{s}.{fk}" in glyph_map]
            dot_f = [f"{d}.{fk}" for d in dot_g if f"{d}.{fk}" in glyph_map]
            if not (fg and up_raw and sp_f and dot_f):
                continue
            ms_init_pre = builder.add_mark_set(["gl_lm", "gl_bm", "gl_sp_bar"])
            ms_init_dot = builder.add_mark_set(["gl_bos_1", "gl_lm", "gl_bm", "gl_sp_bar"])
            builder.add_lookup(
                6,
                [
                    builder.chain3_sub([["gl_lm", "gl_bm"], fg], [space_g], [["gl_sp_bar"], up_raw, dot_g, space_g, ["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])]),
                    builder.chain3_sub([["gl_lm", "gl_bm"], fg], [space_g], [["gl_sp_bar"], up_f, ["gl_lm", "gl_bm"], dot_g, space_g, ["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])]),
                ],
                mark_set_idx=ms_init_pre,
                in_calt=True,
            )
            builder.add_lookup(
                6,
                [builder.chain3_sub([["gl_sp_bar"], sp_f], [up_raw], [dot_g, space_g, ["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])],
                mark_set_idx=ms_init_pre,
                in_calt=True,
            )
            builder.add_lookup(
                6,
                [
                    builder.chain3_sub([up_f, ["gl_sp_bar"], sp_f], [dot_g], [["gl_bos_1"], space_g, ["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])]),
                    builder.chain3_sub([["gl_lm", "gl_bm"], up_f, ["gl_sp_bar"], sp_f], [dot_g], [["gl_bos_1"], space_g, ["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])]),
                ],
                mark_set_idx=ms_init_dot,
                in_calt=True,
            )
            builder.add_lookup(
                6,
                [builder.chain3_sub([["gl_bos_1"], dot_f], [space_g], [["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])],
                mark_set_idx=ms_init_dot,
                in_calt=True,
            )

    fam_to_badge = p["fam_to_badge"]
    badge_emit_map: Dict[str, List[str]] = {}
    badge_in_cls: Dict[str, int] = {}
    la_cls_map: Dict[str, int] = {g: num_classes + 1 for g in badge_glyphs_all}
    present_fks = [fk for fk in class_keys if fk in fam_to_badge and fam_to_badge[fk] in glyph_map and fam_all[fk]]
    for cls_i, fk in enumerate(present_fks, start=1):
        bg = fam_to_badge[fk]
        for fg in fam_all[fk]:
            badge_emit_map[fg] = [fg, bg]
            badge_in_cls[fg] = cls_i
            la_cls_map[fg] = cls_i
    if badge_emit_map:
        emit_badge_lk = builder.add_lookup(2, [builder.multi_sub(ch) for ch in chunk_multiple_subst(badge_emit_map, glyph_map)])
        badge_rules: Dict[int, List[Tuple[Sequence[int], Sequence[int], Sequence[int], Sequence[Tuple[int, int]]]]] = {
            cls_i: [([], [], [cls_i], []), ([], [], [num_classes + 1], []), ([], [], [], [(0, emit_badge_lk)])]
            for cls_i in range(1, len(present_fks) + 1)
        }
        builder.add_lookup(6, [builder.chain2_sub(list(badge_emit_map.keys()), {}, badge_in_cls, la_cls_map, badge_rules)], flag=LF_IGNORE_MARKS, in_calt=True)

    hide_badges_lk: Optional[int] = None
    if badge_glyphs_all:
        hide_badges_lk = builder.add_lookup(1, [builder.single_sub({bg: "gl_trash" for bg in badge_glyphs_all})], in_calt=False)

    all_marks = collect_mark_glyph_names(model)
    host_glyphs = [".notdef"] + base_all + latin_all + extra_alpha_g + styled_all + badge_glyphs_all
    emit_trash_cleanup(
        builder,
        all_marks,
        host_glyphs,
        glyph_map,
        "gl_trash",
        single_chunk=REDACT_SINGLE_SUBST_CHUNK,
        host_chunk=REDACT_HOST_TRASH_CHUNK,
        fold_passes=REDACT_TRASH_FOLD_PASSES,
    )

    redact_map: Dict[str, str] = {}
    for fk in class_keys:
        sfx = f".{fk}"
        for g in paint_chars:
            ul_g = f"{g}{sfx}"
            rd_g = f"{g}.rdct_{fk}"
            if ul_g in styled_all_set and rd_g in glyph_map:
                redact_map[ul_g] = rd_g
    redact_lk: Optional[int] = None
    if redact_map:
        redact_lk = builder.add_lookup(1, [builder.single_sub(redact_map)], in_calt=False)

    new_features: List[Tuple[str, List[int]]] = []
    if p["hrec_feat"]:
        new_features.append((p["hrec_feat"], [hrec_lk]))
    if p["disable_feat"]:
        new_features.append((p["disable_feat"], [disable_all_lk]))
    for feat_tag, lk in cls_disable_lks:
        new_features.append((feat_tag, [lk]))
    if p["hide_badges_feat"] and hide_badges_lk is not None:
        new_features.append((p["hide_badges_feat"], [hide_badges_lk]))
    if p["redact_feat"] and redact_lk is not None:
        new_features.append((p["redact_feat"], [redact_lk]))
    builder.finalize(new_features)
