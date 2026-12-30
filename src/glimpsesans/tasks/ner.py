from __future__ import annotations

import string
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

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
from glimpsesans.xor_filter import LATIN_ALL_CASE_MAP, compute_hashes

BIT_WEIGHTS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
MAX_HASH_PASSES: int = 15
PAIR_LIG_CHUNK: int = 3450
LUT_MULTI_CHUNK: int = 5500
CTX_LIG_CHUNK: int = 1850
NER_SINGLE_SUBST_CHUNK: int = 10000
NER_HOST_TRASH_CHUNK: int = 2500
NER_TRASH_FOLD_PASSES: int = 8

SCORE_DELTAS_D6: Tuple[int, ...] = (-4, -3, -2, -1, 1, 2, 3, 4)


def word_glyph_name(state_id: int) -> str:
    return f"gl_w_{state_id:04d}"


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


def morph_glyph_name(state_id: int) -> str:
    return f"gl_mf_{state_id:03d}"


def fine_suffix_glyph_name(cluster_id: int) -> str:
    return f"gl_faf_{cluster_id:02d}"


def fine_prefix_glyph_name(cluster_id: int) -> str:
    return f"gl_fpf_{cluster_id:02d}"


def bio_score_glyph_name(value: int) -> str:
    return f"gl_bsc_{value:02d}"


def sandwich_score_glyph_name(value: int) -> str:
    return f"gl_snd_{value:02d}"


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


def normalize_dotted_key(token: str) -> str:
    return "".join(ch for ch in token.lower() if "a" <= ch <= "z")


def parse_feature_spec(feature_name: str) -> Tuple[str, int]:
    stripped = feature_name.strip()
    for prefix in ("mf", "bg", "p1", "p2", "w"):
        if stripped.startswith(prefix):
            rest = stripped[len(prefix) :].strip()
            if rest.startswith("[") and rest.endswith("]"):
                rest = rest[1:-1].strip()
            elif rest.startswith("_"):
                rest = rest[1:].strip()
            return prefix, int(rest)
    raise ValueError(f"Unknown tree feature name: {feature_name!r}")


def _extract_model_params(model: dict) -> dict:
    vspec = visual_spec_from_model(model)
    class_keys = tuple(f.key for f in vspec.families)
    class_labels = tuple(str(c) for c in model.get("classes", [b.label for b in vspec.badges]))
    if len(class_keys) != 4 or len(class_labels) != 4:
        raise ValueError(f"Expected 4 classes, got keys={len(class_keys)} labels={len(class_labels)}")
    fam_to_badge = {b.family: b.glyph_name for b in vspec.badges}
    disable_feat = vspec.disable_feature
    hrec_feat = vspec.extra_features[0] if vspec.extra_features else ""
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
    cap_num_gz = int(wt["cap_num_gz"])
    cap_num_sh = int(wt["cap_num_sh"])
    cap_num_af = int(wt["cap_num_af"])
    cap_total = int(wt["cap_total"])
    lc_cand_offset = int(wt["lc_cand_offset"])
    lc_num_lcp = int(wt["lc_num_lcp"])
    lc_cand_total = int(wt["lc_cand_total"])
    ctx_offset = int(wt["ctx_offset"])
    ctx_count = int(wt["ctx_count"])
    total_states = int(wt["total_states"])
    bos_id = int(wt["bos_id"])

    ct = model["context_triggers"]
    ct_fixed = {str(k): int(v) for k, v in ct["fixed"].items()}
    ct_other_id = int(ct["other_id"])
    ct_words = {str(w).lower(): int(wid) for w, wid in ct["word_to_id"].items()}
    conn_de_words = [str(w).lower() for w in ct["conn_de_words"]]

    st = model["special_tokens"]
    af = model["affix_rules"]
    mt = model["morph_tape"]
    faf = mt["fine_affix_rules"]

    p1 = model["p1_spec"]
    p1_total = int(p1["total_states"])
    p1_bin_edges = {c: [int(x) for x in p1["bin_edges"][c]] for c in class_labels}
    p1_lut = [[int(p1["po_lpr_to_p1"][r][c]) for c in range(16)] for r in range(16)]
    p1_non_cand_map = {str(k): int(v) for k, v in p1["non_cand_map"].items()}

    thr_raw = model["thresholds"]
    thr = {c: int(thr_raw[c]) for c in class_labels}
    crf_raw = model["crf"]
    hyst_gap = int(crf_raw["hyst_gap"])
    hrec_shift = int(crf_raw["hrec_shift"])

    crf = {
        "hysteresis_same_class": bool(crf_raw["hysteresis_same_class"]),
        "org_head_right_override": bool(crf_raw["org_head_right_override"]),
        "org_head_of_loc_override": bool(crf_raw["org_head_of_loc_override"]),
        "demonym_org_head_promote": bool(crf_raw["demonym_org_head_promote"]),
        "per_given_surname_override": bool(crf_raw["per_given_surname_override"]),
        "hyphen_harmonize_right_head": bool(crf_raw["hyphen_harmonize_right_head"]),
        "bridge_of_the": bool(crf_raw["bridge_of_the"]),
        "bridge_for_org": bool(crf_raw["bridge_for_org"]),
        "bridge_and_org": bool(crf_raw["bridge_and_org"]),
        "bridge_poss_org": bool(crf_raw["bridge_poss_org"]),
    }

    snd_raw = model["bio_sandwich"]
    bio_raw = model["bio"]

    return {
        "class_keys": class_keys,
        "class_labels": class_labels,
        "fam_to_badge": fam_to_badge,
        "disable_feat": disable_feat,
        "hrec_feat": hrec_feat,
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
        "cap_num_gz": cap_num_gz,
        "cap_num_sh": cap_num_sh,
        "cap_num_af": cap_num_af,
        "cap_total": cap_total,
        "lc_cand_offset": lc_cand_offset,
        "lc_num_lcp": lc_num_lcp,
        "lc_cand_total": lc_cand_total,
        "ctx_offset": ctx_offset,
        "ctx_count": ctx_count,
        "total_states": total_states,
        "bos_id": bos_id,
        "ct_fixed": ct_fixed,
        "ct_other_id": ct_other_id,
        "ct_words": ct_words,
        "conn_de_words": conn_de_words,
        "lc_camel_prod_id": int(st["lc_camel_prod_id"]),
        "initial_id": int(st["initial_id"]),
        "dotted_loc_id": int(st["dotted_loc_id"]),
        "dotted_org_id": int(st["dotted_org_id"]),
        "amp_org_id": int(st["amp_org_id"]),
        "amp_stop_id": int(st["amp_stop_id"]),
        "num_id": int(st["num_id"]),
        "alnum_cand_id": int(st["alnum_cand_id"]),
        "abbr_dot_id": int(st["abbr_dot_id"]),
        "abbr_dot_words": [str(w).lower() for w in st["abbr_dot_words"]],
        "abbr_dot_trailing_org": {str(w).lower() for w in st["abbr_dot_trailing_org"]},
        "dotted_loc": list(st["dotted_loc"]),
        "dotted_org": list(st["dotted_org"]),
        "amp_org": list(st["amp_org"]),
        "amp_stop": list(st["amp_stop"]),
        "default_cluster": int(af["default_cluster"]),
        "non_ent_cluster": int(af["non_ent_cluster"]),
        "short_cluster": int(af["short_cluster"]),
        "short_len_max": int(af["short_len_max"]),
        "non_ent_suffixes": [str(w).lower() for w in af["non_ent_suffixes"]],
        "suffixes": [(str(s).lower(), int(c)) for s, c in af["suffixes"]],
        "prefixes": [(str(px).lower(), int(c)) for px, c in af["prefixes"]],
        "morph_total": int(mt["total_states"]),
        "faf_num_clusters": int(faf["num_clusters"]),
        "faf_non_cap_id": int(faf["non_cap_id"]),
        "faf_default_cluster": int(faf["default_cluster"]),
        "faf_non_ent_cluster": int(faf["non_ent_cluster"]),
        "faf_vowelless_cluster": int(faf["vowelless_cluster"]),
        "faf_short_cluster": int(faf["short_cluster"]),
        "faf_short_len_max": int(faf["short_len_max"]),
        "faf_non_ent_suffixes": [str(w).lower() for w in faf["non_ent_suffixes"]],
        "faf_suffixes": [(str(s).lower(), int(c)) for s, c in faf["suffixes"]],
        "faf_prefixes": [(str(px).lower(), int(c)) for px, c in faf["prefixes"]],
        "p1_total": p1_total,
        "p1_bin_edges": p1_bin_edges,
        "p1_lut": p1_lut,
        "p1_non_cand_map": p1_non_cand_map,
        "pass1_trees": list(model["pass1_trees"]["trees"]),
        "pass2_trees": list(model["pass2_trees"]["trees"]),
        "bio_sandwich_enabled": bool(snd_raw["enabled"]),
        "bio_sandwich_trees": list(snd_raw["trees"]),
        "bio_sandwich_thr": int(snd_raw["thr"]),
        "bio_trees": list(bio_raw["trees"]),
        "bio_split_thr": int(bio_raw["split_thr"]),
        "thr": thr,
        "hyst_gap": hyst_gap,
        "hrec_shift": hrec_shift,
        "crf": crf,
    }


def _used_gzlc_indices(num_gz: int, num_lcp: int) -> List[int]:
    out = [0]
    for gz in range(1, num_gz):
        for lcp in range(num_lcp):
            out.append(gz * num_lcp + lcp)
    return out


def collect_mark_glyph_names(model: dict) -> List[str]:
    p = _extract_model_params(model)
    used_pf = sorted({c for _, c in p["prefixes"] if 0 <= c < p["cap_num_af"]})
    used_fpf = sorted({c for _, c in p["faf_prefixes"] if 0 <= c < p["faf_num_clusters"]})
    used_gzlc = _used_gzlc_indices(p["cap_num_gz"], p["lc_num_lcp"])
    sp_keys = set()
    for tok in p["dotted_loc"] + p["dotted_org"]:
        sp_keys.add(normalize_dotted_key(tok))
    names: List[str] = [
        "gl_lock", "gl_num_lk", "gl_w_brk",
        "gl_lc_s", "gl_lc_u", "gl_lc_m", "gl_lc_e",
        "gl_al_s", "gl_al_d", "gl_al_e",
        "gl_mk_u", "gl_mk_l", "gl_we",
        "gl_st_bos", "gl_st_mid", "gl_st_ti_bos", "gl_st_ti_mid",
        "gl_st_up_bos", "gl_st_up_mid", "gl_st_cm",
        "gl_af_init", "gl_pf_init",
        "gl_faf_init", "gl_fpf_init", "gl_vw_0", "gl_vw_1",
        "gl_rg_0", "gl_rg_1", "gl_rg_2", "gl_rg_4", "gl_rg_5", "gl_rg_cand0",
        "gl_lw_s", "gl_lw_e", "gl_sh_lc",
        "gl_trail_dot",
        "gl_nt_0", "gl_nt_1", "gl_nt_2", "gl_nt_3",
    ]
    names.extend(f"gl_hd_{c}" for c in string.ascii_uppercase)
    names.extend(f"gl_lhd_{c}" for c in string.ascii_uppercase)
    names.extend(f"gl_cu_{c}" for c in string.ascii_uppercase)
    names.extend(f"gl_cl_{c}" for c in string.ascii_lowercase)
    names.extend(f"gl_sh_{i}" for i in range(p["cap_num_sh"]))
    names.extend(f"gl_af_{i}" for i in range(p["cap_num_af"]))
    names.extend(f"gl_pf_{i}" for i in used_pf)
    names.extend(fine_suffix_glyph_name(i) for i in range(1, p["faf_num_clusters"]))
    names.extend(fine_prefix_glyph_name(i) for i in used_fpf)
    names.extend(f"gl_bd_{k}" for k in sorted(sp_keys))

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
    names.extend(["gl_gz_fail", "gl_lo_ok", "gl_lo_fail", "gl_xlc_fail", "gl_bsep", "gl_bg_bar"])
    names.extend(f"gl_gzlc_{idx:02d}" for idx in used_gzlc)
    names.extend(f"gl_gze_{idx:02d}" for idx in used_gzlc)
    names.extend(f"gl_bg_cand_{i}" for i in range(p["b_num_cls"]))
    names.append("gl_bg_fail")
    names.extend(f"gl_bg_raw_{i}" for i in range(p["b_num_cls"]))
    names.extend(f"gl_bg_{i}" for i in range(p["b_num_cls"]))

    names.extend(word_glyph_name(i) for i in range(p["total_states"]))
    names.extend(morph_glyph_name(i) for i in range(p["morph_total"]))

    for class_idx in range(4):
        names.extend(score_glyph_name(class_idx, v) for v in range(128))
        names.extend(f"gl_p1b{class_idx}_{b}" for b in range(4))
        names.extend(f"gl_m{class_idx}_{m:02d}" for m in range(16))
    names.extend(tree_reg_glyph_name(k) for k in range(128))
    names.extend(leaf_vote_glyph_name(d) for d in SCORE_DELTAS_D6)
    names.extend(f"gl_po_{i:02d}" for i in range(16))
    names.extend(f"gl_lpr_{i:02d}" for i in range(16))
    names.extend(f"gl_p1_{i:02d}" for i in range(p["p1_total"]))
    names.extend(f"gl_wa_{i:02d}" for i in range(31))
    names.extend(f"gl_wb_{i:02d}" for i in range(31))
    names.extend([
        "gl_p2_0", "gl_p2_1", "gl_p2_2", "gl_p2_3", "gl_p2_4",
        "gl_p2_w1", "gl_p2_w2", "gl_p2_w3", "gl_p2_w4",
    ])
    names.extend(sandwich_score_glyph_name(v) for v in range(64))
    names.extend(["gl_snd_ok", "gl_snd_no"])
    names.extend(bio_score_glyph_name(v) for v in range(64))
    names.extend(["gl_bio_split", "gl_bio_cont"])

    names.append("gl_v_O")
    for c_idx in (1, 2, 3, 4):
        names.append(f"gl_v_B_{c_idx}")
        names.append(f"gl_v_I_{c_idx}")
    names.extend(["gl_lm", "gl_bm", "gl_sp_bar", "gl_trash"])

    seen: Set[str] = set()
    return [name for name in names if not (name in seen or seen.add(name))]


def attach_tables(
    font: TTFont,
    model: dict,
    base_cmap: Optional[Dict[str, str]] = None,
) -> None:
    p = _extract_model_params(model)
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
    ascii_alpha = ascii_up + ascii_lo
    ascii_up_set = set(ascii_up)
    ascii_lo_set = set(ascii_lo)
    latin_up = [g for g in fold_up_map if g not in ascii_up_set]
    latin_lo = [g for g in fold_lo_map if g not in ascii_lo_set]
    latin_all = latin_up + latin_lo
    alpha_up = list(fold_up_map.keys())
    alpha_lo = list(fold_lo_map.keys())
    alpha_all = alpha_up + alpha_lo
    digit_g = glyphs_for(string.digits)
    word_base = list(dict.fromkeys(alpha_all + digit_g))
    alpha_set = set(alpha_all)
    extra_alpha_g = sorted({
        g for cp, g in full_cmap.items()
        if chr(cp).isalpha() and g in glyph_map and g not in alpha_set
    })
    word_base = list(dict.fromkeys(word_base + extra_alpha_g))

    badge_glyphs_all = sorted(g for g in glyph_map if g.startswith("badge_"))
    base_all = [g for g in base_cmap.values() if g in glyph_map]
    space_g = glyphs_for(" ")
    dot_g = glyphs_for(".")
    comma_g = glyphs_for(",")
    amp_g = glyphs_for("&")
    hyphen_g = glyphs_for("-–—")
    apos_g = glyphs_for("'’")
    sent_punct = glyphs_for(".!?:;")
    open_quote_paren = glyphs_for("([\"“‘")
    close_quote_paren = glyphs_for(")]\"”’")
    parens_quote_g = open_quote_paren + [g for g in close_quote_paren if g not in open_quote_paren]
    sep_g = glyphs_for("/|+=\\")
    filler_g = glyphs_for(" ([\"“‘'’),–—-&]/+=\\")

    class_keys: Tuple[str, ...] = p["class_keys"]
    class_labels: Tuple[str, ...] = p["class_labels"]
    k0, k1, k2, k3 = class_keys
    family_suffixes: Tuple[str, ...] = tuple(f".{fk}" for fk in class_keys)
    styled_all = [g for g in glyph_map if any(g.endswith(sfx) for sfx in family_suffixes)]
    word_base_set = set(word_base)
    styled_word = [
        g for g in styled_all
        if any(g.endswith(sfx) and g[: -len(sfx)] in word_base_set for sfx in family_suffixes)
    ]
    word_any = word_base + styled_word

    used_pf_ids = sorted({c for _, c in p["prefixes"] if 0 <= c < p["cap_num_af"]})
    used_fpf_ids = sorted({c for _, c in p["faf_prefixes"] if 0 <= c < p["faf_num_clusters"]})
    used_gzlc = _used_gzlc_indices(p["cap_num_gz"], p["lc_num_lcp"])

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
    gl_pf_all = [f"gl_pf_{i}" for i in used_pf_ids]
    gl_faf_all = [fine_suffix_glyph_name(i) for i in range(1, p["faf_num_clusters"])]
    gl_fpf_all = [fine_prefix_glyph_name(i) for i in used_fpf_ids]
    gl_rg_all = ["gl_rg_0", "gl_rg_1", "gl_rg_2", "gl_rg_4", "gl_rg_5"]
    gl_mf_all = [morph_glyph_name(i) for i in range(p["morph_total"])]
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
    gl_gzlc_all = [f"gl_gzlc_{idx:02d}" for idx in used_gzlc]
    gl_gze_all = [f"gl_gze_{idx:02d}" for idx in used_gzlc]
    gl_bg_cand_all = [f"gl_bg_cand_{i}" for i in range(p["b_num_cls"])]
    gl_bg_raw_all = [f"gl_bg_raw_{i}" for i in range(p["b_num_cls"])]
    gl_bg_all = [f"gl_bg_{i}" for i in range(p["b_num_cls"])]
    gl_w_all = [word_glyph_name(i) for i in range(p["total_states"])]
    gl_p1_all = [f"gl_p1_{i:02d}" for i in range(p["p1_total"])]
    gl_p2_strong = ["gl_p2_1", "gl_p2_2", "gl_p2_3", "gl_p2_4"]
    gl_p2_weak = ["gl_p2_w1", "gl_p2_w2", "gl_p2_w3", "gl_p2_w4"]
    gl_p2_active = gl_p2_strong + gl_p2_weak
    gl_p2_all = ["gl_p2_0"] + gl_p2_active
    gl_sc_groups = [[score_glyph_name(c, v) for v in range(128)] for c in range(4)]
    gl_tr_all = [tree_reg_glyph_name(k) for k in range(128)]
    gl_lv_all = [leaf_vote_glyph_name(d) for d in SCORE_DELTAS_D6]
    gl_sndsc_all = [sandwich_score_glyph_name(v) for v in range(64)]
    gl_biosc_all = [bio_score_glyph_name(v) for v in range(64)]
    gl_v_active = [f"gl_v_B_{c}" for c in (1, 2, 3, 4)] + [f"gl_v_I_{c}" for c in (1, 2, 3, 4)]

    fx = p["ct_fixed"]
    w_other = word_glyph_name(p["ct_other_id"])
    w_comma = word_glyph_name(fx["COMMA"])
    w_amp = word_glyph_name(fx["AMP"])
    w_hyphen = word_glyph_name(fx["HYPHEN"])
    w_poss = word_glyph_name(fx["POSS"])
    w_conn_of = word_glyph_name(fx["CONN_OF"])
    w_conn_and = word_glyph_name(fx["CONN_AND"])
    w_conn_the = word_glyph_name(fx["CONN_THE"])
    w_conn_de = word_glyph_name(fx["CONN_DE"])
    w_parens = word_glyph_name(fx["PARENS_QUOTE"])
    w_conn_for = word_glyph_name(fx["CONN_FOR"])
    w_bos = word_glyph_name(p["bos_id"])
    w_abbr_dot = word_glyph_name(p["abbr_dot_id"])
    w_num = word_glyph_name(p["num_id"])
    w_alnum = word_glyph_name(p["alnum_cand_id"])
    w_lc_mix = word_glyph_name(p["lc_camel_prod_id"])
    w_initial = word_glyph_name(p["initial_id"])
    w_dotted_loc = word_glyph_name(p["dotted_loc_id"])
    w_dotted_org = word_glyph_name(p["dotted_org_id"])
    w_amp_org = word_glyph_name(p["amp_org_id"])
    w_amp_stop = word_glyph_name(p["amp_stop_id"])

    special_non_bos = [
        w_abbr_dot, w_lc_mix, w_initial, w_dotted_loc, w_dotted_org,
        w_amp_org, w_amp_stop, w_num, w_alnum, w_poss,
    ]
    non_bos_prev = word_any + special_non_bos

    ms_lock = builder.add_mark_set(["gl_lock"])
    ms_num_lk = builder.add_mark_set(["gl_num_lk"])
    ms_sp_lc = builder.add_mark_set(["gl_lc_s", "gl_lc_u", "gl_lc_m", "gl_lc_e", "gl_w_brk"])
    ms_sp_al = builder.add_mark_set(["gl_al_s", "gl_al_d", "gl_al_e", "gl_w_brk"])
    ms_cap_prop = builder.add_mark_set(["gl_st_bos", "gl_st_mid", "gl_mk_u", "gl_mk_l", "gl_lock"])
    ms_cap_we = builder.add_mark_set(gl_cu + gl_cl + ["gl_mk_u", "gl_mk_l"])
    ms_lw_start = builder.add_mark_set(["gl_lock", "gl_mk_l", "gl_mk_u"])
    ms_lw_guard = builder.add_mark_set(gl_cl + ["gl_lw_s", "gl_lw_e", "gl_lock", "gl_mk_l", "gl_mk_u"])
    ms_lw_end = builder.add_mark_set(gl_cl + ["gl_mk_l", "gl_mk_u"])
    ms_lw_prop = builder.add_mark_set(gl_cl + ["gl_lw_s", "gl_lw_e", "gl_lock"])
    ms_bos_chk = builder.add_mark_set(["gl_st_bos", w_bos] + special_non_bos)
    ms_abbr = builder.add_mark_set(gl_cap_active + gl_cl + ["gl_we", "gl_lw_s", "gl_lw_e", w_bos])
    ms_st_fsm = builder.add_mark_set(gl_st_all + ["gl_mk_u", "gl_mk_l", "gl_we"])
    ms_st_we = builder.add_mark_set(gl_st_all + ["gl_we"])
    ms_sent_case = builder.add_mark_set(["gl_rg_4", "gl_rg_5", "gl_sh_1", "gl_sh_2", "gl_sh_3", w_bos])
    ms_affix_sfx = builder.add_mark_set(gl_cap_active + ["gl_we", "gl_af_init"])
    ms_affix_pfx = builder.add_mark_set(gl_cap_active + ["gl_pf_init", "gl_we"])
    ms_pf_af = builder.add_mark_set(gl_pf_all + gl_af_all + ["gl_af_init", "gl_pf_init"])
    vowel_marks = (
        [f"gl_hd_{v}" for v in "AEIOUY"]
        + [f"gl_cu_{v}" for v in "AEIOUY"]
        + [f"gl_cl_{v}" for v in "aeiouy"]
    )
    consonant_hd_marks = [f"gl_hd_{c}" for c in "BCDFGHJKLMNPQRSTVWXZ"]
    ms_vw = builder.add_mark_set(vowel_marks + consonant_hd_marks + ["gl_we", "gl_vw_0", "gl_vw_1"])
    ms_vw_faf = builder.add_mark_set(["gl_vw_0", "gl_vw_1", "gl_faf_init"])
    ms_faffix_sfx = builder.add_mark_set(gl_cap_active + ["gl_we", "gl_faf_init"])
    ms_faffix_pfx = builder.add_mark_set(gl_cap_active + ["gl_fpf_init", "gl_we"])
    ms_fpf_faf = builder.add_mark_set(gl_fpf_all + gl_faf_all + ["gl_faf_init", "gl_fpf_init"])
    ms_rg_len = builder.add_mark_set(gl_cap_active + ["gl_we", "gl_rg_0", "gl_rg_1"])
    ms_rg_sh = builder.add_mark_set(gl_sh_all + ["gl_rg_0", "gl_rg_1", "gl_rg_2"])
    ms_rg_pack = builder.add_mark_set(gl_rg_all + gl_faf_all)
    ms_wtape = builder.add_mark_set(gl_w_all)
    ms_mftape = builder.add_mark_set(gl_mf_all)
    ms_wtape_mf = builder.add_mark_set(gl_w_all + gl_mf_all)
    ms_h_wc = [builder.add_mark_set(gl_h_groups[j] + gl_wc_groups[j] + ["gl_we"]) for j in range(6)]
    ms_wc0_taglo = builder.add_mark_set(gl_tag_lo_all + gl_wc_groups[0] + ["gl_we"])
    ms_wc0_btaglo = builder.add_mark_set(gl_btag_lo_all + gl_wc_groups[0] + ["gl_we"])
    ms_pairs = [builder.add_mark_set(gl_h_groups[2 * i] + gl_h_groups[2 * i + 1] + ["gl_we"]) for i in range(3)]
    ms_xhi = builder.add_mark_set(gl_xhi_all + ["gl_we"])
    ms_xlo = builder.add_mark_set(gl_xlo_all + ["gl_we"])
    ms_xlc = builder.add_mark_set(gl_xlc_all + ["gl_we"])
    ms_taghi_xhi = builder.add_mark_set(gl_tag_hi_all + gl_xhi_all + ["gl_we"])
    ms_taglo_xlo = builder.add_mark_set(gl_tag_lo_all + gl_xlo_all + ["gl_we"])
    ms_taglc_xlc = builder.add_mark_set(gl_tag_lc_all + gl_xlc_all + ["gl_we"])
    ms_gz_comb = builder.add_mark_set(gl_gz_cand_all + ["gl_gz_fail", "gl_lo_ok", "gl_lo_fail", "gl_we"])
    ms_gz_xlc_comb = builder.add_mark_set(gl_gz_tmp_all + gl_lcp_cand_all + ["gl_xlc_fail", "gl_we"])
    ms_gz_we = builder.add_mark_set(gl_gzlc_all + ["gl_we"])
    ms_gze_pack = builder.add_mark_set(gl_sh_all + gl_gze_all + gl_af_all)
    ms_b_bits = {
        (j, bit): builder.add_mark_set([f"gl_bb{j}_{bit}"] + gl_bh_groups[j] + ["gl_bsep"])
        for j in (0, 2, 4) for bit in BIT_WEIGHTS
    }
    ms_bh_pairs = [builder.add_mark_set(gl_bh_groups[2 * i] + gl_bh_groups[2 * i + 1] + ["gl_bg_bar"]) for i in range(3)]
    ms_bxhi = builder.add_mark_set(gl_bxhi_all + ["gl_bsep"])
    ms_bxlo = builder.add_mark_set(gl_xlo_all + ["gl_bsep"])
    ms_bxlc = builder.add_mark_set(gl_xlc_all + ["gl_bsep"])
    ms_btaghi_xhi = builder.add_mark_set(gl_btag_hi_all + gl_bxhi_all + ["gl_bsep"])
    ms_btaglo_xlo = builder.add_mark_set(gl_btag_lo_all + gl_xlo_all + ["gl_bsep", "gl_bg_bar"])
    ms_btaglc_xlc = builder.add_mark_set(gl_btag_lc_all + gl_xlc_all + ["gl_bsep", "gl_bg_bar"])
    ms_bg_comb = builder.add_mark_set(gl_bg_cand_all + ["gl_bg_fail", "gl_lo_ok", "gl_lo_fail", "gl_xlc_fail", "gl_bsep"])
    ms_bg_copy = builder.add_mark_set(gl_bg_raw_all + gl_bg_all + ["gl_bg_bar"])
    ms_wtape_tr = builder.add_mark_set(gl_w_all + gl_tr_all)
    ms_mftape_tr = builder.add_mark_set(gl_mf_all + gl_tr_all)
    ms_bgtape_tr = builder.add_mark_set(gl_bg_all + gl_tr_all)
    ms_p1tape_tr = builder.add_mark_set(gl_p1_all + gl_tr_all)
    ms_p2tape_tr = builder.add_mark_set(gl_p2_all + gl_tr_all)
    ms_sc_tr = [builder.add_mark_set(gl_sc_groups[c] + gl_tr_all) for c in range(4)]
    ms_sndsc_lv = builder.add_mark_set(gl_sndsc_all + gl_lv_all)
    ms_biosc_lv = builder.add_mark_set(gl_biosc_all + gl_lv_all)
    ms_p1b01 = builder.add_mark_set([f"gl_p1b0_{k}" for k in range(4)] + [f"gl_p1b1_{k}" for k in range(4)])
    ms_p1b23 = builder.add_mark_set([f"gl_p1b2_{k}" for k in range(4)] + [f"gl_p1b3_{k}" for k in range(4)])
    ms_po_lpr = builder.add_mark_set([f"gl_po_{k:02d}" for k in range(16)] + [f"gl_lpr_{k:02d}" for k in range(16)])
    ms_m01 = builder.add_mark_set([f"gl_m0_{k:02d}" for k in range(16)] + [f"gl_m1_{k:02d}" for k in range(16)])
    ms_m23 = builder.add_mark_set([f"gl_m2_{k:02d}" for k in range(16)] + [f"gl_m3_{k:02d}" for k in range(16)])
    ms_wawb = builder.add_mark_set([f"gl_wa_{k:02d}" for k in range(31)] + [f"gl_wb_{k:02d}" for k in range(31)])
    ms_wtape_p2 = builder.add_mark_set(gl_w_all + gl_p2_all)
    ms_p2_only = builder.add_mark_set(gl_p2_all)
    ms_p2_snd = builder.add_mark_set(gl_p2_all + ["gl_snd_ok", "gl_snd_no"])
    ms_p2_bio = builder.add_mark_set(gl_p2_all + ["gl_bio_split", "gl_bio_cont"])
    ms_v_active = builder.add_mark_set(gl_v_active)
    ms_tok_v = builder.add_mark_set(["gl_v_O"] + gl_v_active)
    ms_lm_v = builder.add_mark_set(["gl_lm", "gl_bm", "gl_sp_bar"] + gl_v_active)
    ms_lm_bm = builder.add_mark_set(["gl_lm", "gl_bm", "gl_sp_bar"])
    ms_bm_prop = builder.add_mark_set(["gl_lm", "gl_bm", "gl_sp_bar", "gl_v_O"] + gl_v_active)
    ms_bridge_w = builder.add_mark_set([
        w_amp, w_hyphen, w_poss, w_conn_of, w_conn_and, w_conn_for, w_conn_the, w_conn_de,
        w_abbr_dot, "gl_trail_dot", "gl_nt_2", "gl_nt_3",
        "gl_lm", "gl_bm", "gl_sp_bar",
    ])

    def gz_word_glyphs(gz_ids: Sequence[int]) -> List[str]:
        out: List[str] = []
        for gz in gz_ids:
            for sh in range(p["cap_num_sh"]):
                for af in range(p["cap_num_af"]):
                    out.append(word_glyph_name(pack_capitalized_word_id(gz, sh, af, p["cap_num_sh"], p["cap_num_af"])))
            for lcp in range(p["lc_num_lcp"]):
                for af in range(p["cap_num_af"]):
                    out.append(
                        word_glyph_name(
                            pack_lowercase_word_id(gz, lcp, af, p["lc_cand_offset"], p["lc_num_lcp"], p["cap_num_af"])
                        )
                    )
        return out

    allcaps_w = [
        word_glyph_name(wid) for wid in range(p["cap_total"])
        if ((wid // p["cap_num_af"]) % p["cap_num_sh"]) == 2
    ]
    loc_head_w_all = gz_word_glyphs([14])
    org_head_w_all = gz_word_glyphs([13])
    demonym_org_w_all = gz_word_glyphs([11, 6])
    per_given_w_all = gz_word_glyphs([3])
    per_surname_w_all = gz_word_glyphs([0, 4, 8])
    ms_loc_head = builder.add_mark_set(loc_head_w_all + ["gl_nt_2"])

    lock_map: Dict[str, List[str]] = {g: [g, "gl_lock"] for g in set(alpha_all + digit_g + dot_g + amp_g + apos_g)}
    emit_lock_lk = builder.add_lookup(2, [builder.multi_sub(lock_map)])
    non_alnum_brk = [g for g in set(base_all) if g not in set(alpha_all + digit_g)]
    if non_alnum_brk:
        emit_brk_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_w_brk"] for g in non_alnum_brk})])
        builder.add_lookup(6, [builder.chain3_sub([], [non_alnum_brk], [], [(0, emit_brk_lk)])], flag=LF_IGNORE_MARKS, in_calt=True)

    sp_entries: List[Tuple[str, str, Optional[str]]] = []
    seen_sp: Set[str] = set()

    def _add_sp(tok: str, wid_g: str, bd_g: Optional[str]) -> None:
        if tok not in seen_sp:
            seen_sp.add(tok)
            sp_entries.append((tok, wid_g, bd_g))
        low = tok.lower()
        if low not in seen_sp:
            seen_sp.add(low)
            sp_entries.append((low, wid_g, bd_g))

    for tok in p["dotted_loc"]:
        _add_sp(tok, w_dotted_loc, f"gl_bd_{normalize_dotted_key(tok)}")
    for tok in p["dotted_org"]:
        _add_sp(tok, w_dotted_org, f"gl_bd_{normalize_dotted_key(tok)}")
    for tok in p["amp_org"]:
        _add_sp(tok, w_amp_org, None)
    for tok in p["amp_stop"]:
        _add_sp(tok, w_amp_stop, None)
    sp_entries.sort(key=lambda x: (-len(x[0]), x[0]))

    sp_end_lks: Dict[Tuple[str, Optional[str]], int] = {}
    sp_end_chars = set(dot_g + alpha_up + alpha_lo + amp_g)
    for _tok, wid_g, bd_g in sp_entries:
        key = (wid_g, bd_g)
        if key not in sp_end_lks:
            em: Dict[str, List[str]] = {}
            for ch_g in sp_end_chars:
                seq = [ch_g, "gl_lock", wid_g]
                if bd_g is not None:
                    seq.append(bd_g)
                em[ch_g] = seq
            sp_end_lks[key] = builder.add_lookup(2, [builder.multi_sub(em)])

    sp_subtables = []
    for tok, wid_g, bd_g in sp_entries:
        gs = [glyph_for(ch) for ch in tok]
        if any(gg is None for gg in gs):
            continue
        gs_l = [gg for gg in gs if gg is not None]
        end_lk = sp_end_lks[(wid_g, bd_g)]
        recs = [(len(gs_l) - 1, end_lk)] + [(i, emit_lock_lk) for i in range(len(gs_l) - 2, -1, -1)]
        sp_subtables.append(builder.chain3_sub([alpha_all], [[gg] for gg in gs_l], [], []))
        sp_subtables.append(builder.chain3_sub([], [[gg] for gg in gs_l], [alpha_all], []))
        sp_subtables.append(builder.chain3_sub([], [[gg] for gg in gs_l], [], recs))
    if sp_subtables:
        builder.add_lookup(
            6,
            [builder.chain3_sub([], [list(lock_map.keys())], [["gl_lock"]], [])] + sp_subtables,
            mark_set_idx=ms_lock,
            in_calt=True,
        )

    if dot_g and ascii_up:
        init_end_lk = builder.add_lookup(2, [builder.multi_sub({d: [d, "gl_lock", w_initial] for d in dot_g})])
        builder.add_lookup(
            6,
            [
                builder.chain3_sub([], [ascii_up], [["gl_lock"]], []),
                builder.chain3_sub([word_any], [ascii_up, dot_g], [], []),
                builder.chain3_sub([], [ascii_up, dot_g], [alpha_all], []),
                builder.chain3_sub([], [ascii_up, dot_g], [], [(1, init_end_lk), (0, emit_lock_lk)]),
            ],
            mark_set_idx=ms_lock,
            in_calt=True,
        )

    emit_lc_s_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_lc_s"] for g in ascii_lo})])
    emit_lc_u_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_lc_u"] for g in ascii_up})])
    emit_lc_m_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_lc_m"] for g in ascii_alpha})])
    lc_mix_end_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_lock", w_lc_mix] for g in ascii_alpha})])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([word_any + dot_g], [ascii_lo], [], []),
            builder.chain3_sub([], [ascii_lo], [["gl_lock"]], []),
            builder.chain3_sub([], [ascii_lo, ascii_up], [], [(1, emit_lc_u_lk), (0, emit_lc_s_lk)]),
            builder.chain3_sub([], [ascii_lo, ascii_lo, ascii_up], [], [(2, emit_lc_u_lk), (1, emit_lc_s_lk), (0, emit_lc_s_lk)]),
            builder.chain3_sub([], [ascii_lo, ascii_lo, ascii_lo, ascii_up], [], [(3, emit_lc_u_lk), (2, emit_lc_s_lk), (1, emit_lc_s_lk), (0, emit_lc_s_lk)]),
        ],
        mark_set_idx=ms_lock,
        in_calt=True,
    )
    builder.add_lookup(
        6,
        [builder.chain3_sub([["gl_lc_u", "gl_lc_m"]], [ascii_alpha], [], [(0, emit_lc_m_lk)])],
        mark_set_idx=ms_sp_lc,
        in_calt=True,
    )
    lc_to_e_lk = builder.add_lookup(1, [builder.single_sub({"gl_lc_u": "gl_lc_e", "gl_lc_m": "gl_lc_e"})])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([], [["gl_lc_u", "gl_lc_m"]], [ascii_alpha], []),
            builder.chain3_sub([], [["gl_lc_u", "gl_lc_m"]], [], [(0, lc_to_e_lk)]),
        ],
        mark_set_idx=ms_sp_lc,
        in_calt=True,
    )
    builder.add_lookup(
        6,
        [builder.chain3_sub([], [ascii_alpha], [["gl_lc_e"]], [(0, lc_mix_end_lk)])],
        mark_set_idx=ms_sp_lc,
        in_calt=True,
    )
    if dot_g and ascii_lo:
        lc_to_other_lk = builder.add_lookup(1, [builder.single_sub({w_lc_mix: w_other})])
        builder.add_lookup(
            6,
            [builder.chain3_sub([], [[w_lc_mix]], [dot_g, ascii_lo], [(0, lc_to_other_lk)])],
            mark_set_idx=builder.add_mark_set([w_lc_mix]),
            in_calt=True,
        )
    builder.add_lookup(
        8,
        [builder.rchain_sub({"gl_lc_s": "gl_lc_e", "gl_lc_u": "gl_lc_e", "gl_lc_m": "gl_lc_e"}, lookahead=[["gl_lc_e"]])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_sp_lc,
        in_calt=True,
    )
    builder.add_lookup(1, [builder.single_sub({"gl_lc_e": "gl_lock"})], in_calt=True)

    alnum_chars = ascii_alpha + digit_g
    al_end_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_lock", w_alnum] for g in alnum_chars})])
    if ascii_up and hyphen_g and digit_g:
        single_hyph_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_lock", w_alnum] for g in ascii_up})])
        builder.add_lookup(
            6,
            [
                builder.chain3_sub([word_any], [ascii_up], [], []),
                builder.chain3_sub([], [ascii_up], [["gl_lock"]], []),
                builder.chain3_sub([], [ascii_up], [hyphen_g, digit_g], [(0, single_hyph_lk)]),
            ],
            mark_set_idx=ms_lock,
            in_calt=True,
        )
    emit_al_s_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_al_s"] for g in ascii_up})])
    emit_al_d_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_al_d"] for g in alnum_chars})])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([word_any], [ascii_up], [], []),
            builder.chain3_sub([], [ascii_up], [["gl_lock"]], []),
            builder.chain3_sub([], [ascii_up], [ascii_up + digit_g, alnum_chars], [(0, emit_al_s_lk)]),
        ],
        mark_set_idx=ms_lock,
        in_calt=True,
    )
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([["gl_al_s", "gl_al_d"]], [digit_g], [], [(0, emit_al_d_lk)]),
            builder.chain3_sub([["gl_al_s"]], [ascii_up], [], [(0, emit_al_s_lk)]),
            builder.chain3_sub([["gl_al_d"]], [ascii_alpha], [], [(0, emit_al_d_lk)]),
        ],
        mark_set_idx=ms_sp_al,
        in_calt=True,
    )
    al_to_e_lk = builder.add_lookup(1, [builder.single_sub({"gl_al_d": "gl_al_e"})])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([], [["gl_al_d"]], [alnum_chars], []),
            builder.chain3_sub([], [["gl_al_d"]], [], [(0, al_to_e_lk)]),
        ],
        mark_set_idx=ms_sp_al,
        in_calt=True,
    )
    builder.add_lookup(6, [builder.chain3_sub([], [alnum_chars], [["gl_al_e"]], [(0, al_end_lk)])], mark_set_idx=ms_sp_al, in_calt=True)
    builder.add_lookup(
        8,
        [builder.rchain_sub({"gl_al_s": "gl_al_e", "gl_al_d": "gl_al_e"}, lookahead=[["gl_al_e"]])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_sp_al,
        in_calt=True,
    )
    builder.add_lookup(1, [builder.single_sub({"gl_al_e": "gl_lock"})], in_calt=True)

    if ascii_up and digit_g:
        az_num_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_lock", w_num, "gl_nt_3"] for g in digit_g})])
        builder.add_lookup(
            6,
            [
                builder.chain3_sub([], [ascii_up], [["gl_lock"]], []),
                builder.chain3_sub([word_any], [ascii_up, digit_g], [], []),
                builder.chain3_sub([], [ascii_up, digit_g], [word_any], []),
                builder.chain3_sub([], [ascii_up, digit_g], [], [(1, az_num_lk), (0, emit_lock_lk)]),
            ],
            mark_set_idx=ms_lock,
            in_calt=True,
        )
    if digit_g:
        emit_num_head_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_num_lk", w_num] for g in digit_g})])
        emit_num_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_num_lk"] for g in alnum_chars})])
        emit_nt_end_lk = builder.add_lookup(2, [builder.multi_sub({"gl_num_lk": ["gl_num_lk", "gl_nt_0"]})])
        builder.add_lookup(
            6,
            [
                builder.chain3_sub([word_any], [digit_g], [], []),
                builder.chain3_sub([], [digit_g], [["gl_lock"]], []),
                builder.chain3_sub([], [digit_g], [], [(0, emit_num_head_lk)]),
            ],
            mark_set_idx=ms_lock,
            in_calt=True,
        )
        builder.add_lookup(6, [builder.chain3_sub([["gl_num_lk"]], [alnum_chars], [], [(0, emit_num_lk)])], mark_set_idx=ms_num_lk, in_calt=True)
        builder.add_lookup(
            6,
            [
                builder.chain3_sub([], [["gl_num_lk"]], [alnum_chars], []),
                builder.chain3_sub([], [["gl_num_lk"]], [], [(0, emit_nt_end_lk)]),
            ],
            mark_set_idx=ms_num_lk,
            in_calt=True,
        )
        builder.add_lookup(1, [builder.single_sub({"gl_num_lk": "gl_lock"})], in_calt=True)
        nt_to_3_lk = builder.add_lookup(1, [builder.single_sub({"gl_nt_0": "gl_nt_3"})])
        ms_nt_cls = builder.add_mark_set(["gl_nt_0", "gl_nt_3", "gl_nt_2", "gl_nt_1"])
        d1 = glyphs_for("1")
        d2 = glyphs_for("2")
        d9 = glyphs_for("9")
        d0 = glyphs_for("0")
        builder.add_lookup(
            6,
            [builder.chain3_sub([alnum_chars] * k, [["gl_nt_0"]], [], [(0, nt_to_3_lk)]) for k in (1, 2, 3, 4, 5, 6)],
            mark_set_idx=ms_nt_cls,
            in_calt=True,
        )
        nt_3_to_1 = builder.add_lookup(1, [builder.single_sub({"gl_nt_3": "gl_nt_1"})])
        year_rules = []
        if d1 and d9:
            year_rules.append(builder.chain3_sub([digit_g, digit_g, d9, d1], [["gl_nt_3"]], [], [(0, nt_3_to_1)]))
        if d2 and d0:
            year_rules.append(builder.chain3_sub([digit_g, digit_g, d0, d2], [["gl_nt_3"]], [], [(0, nt_3_to_1)]))
        if year_rules:
            builder.add_lookup(6, year_rules, mark_set_idx=ms_nt_cls, in_calt=True)
        nt_3_to_2 = builder.add_lookup(1, [builder.single_sub({"gl_nt_3": "gl_nt_2"})])
        builder.add_lookup(
            6,
            [builder.chain3_sub([digit_g] * 4, [["gl_nt_3"]], [], [])]
            + [builder.chain3_sub([digit_g] * k, [["gl_nt_3"]], [], [(0, nt_3_to_2)]) for k in (3, 2, 1)],
            mark_set_idx=ms_nt_cls,
            in_calt=True,
        )
        nt_2_to_3 = builder.add_lookup(1, [builder.single_sub({"gl_nt_2": "gl_nt_3"})])
        builder.add_lookup(
            6,
            [builder.chain3_sub([digit_g] * 4, [["gl_nt_2"]], [], [(0, nt_2_to_3)])],
            mark_set_idx=ms_nt_cls,
            in_calt=True,
        )

    s_lo = glyphs_for("s")
    if apos_g and s_lo:
        emit_poss_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "gl_lock", w_poss] for g in apos_g})])
        builder.add_lookup(
            6,
            [
                builder.chain3_sub([], [apos_g], [["gl_lock"]], []),
                builder.chain3_sub([word_any], [apos_g, s_lo], [word_any], []),
                builder.chain3_sub([word_any], [apos_g, s_lo], [], [(1, emit_lock_lk), (0, emit_poss_lk)]),
                builder.chain3_sub([word_any], [apos_g], [word_any], []),
                builder.chain3_sub([word_any], [apos_g], [], [(0, emit_poss_lk)]),
            ],
            mark_set_idx=ms_lock,
            in_calt=True,
        )

    punct_map: Dict[str, List[str]] = {}
    for ch_g in sent_punct:
        punct_map[ch_g] = [ch_g, w_bos]
    for ch_g in comma_g:
        punct_map[ch_g] = [ch_g, w_comma]
    for ch_g in amp_g:
        punct_map[ch_g] = [ch_g, w_amp]
    for ch_g in hyphen_g:
        punct_map[ch_g] = [ch_g, w_hyphen]
    for ch_g in parens_quote_g:
        punct_map[ch_g] = [ch_g, w_parens]
    for ch_g in sep_g:
        punct_map[ch_g] = [ch_g, w_other]
    if punct_map:
        emit_punct_lk = builder.add_lookup(2, [builder.multi_sub(punct_map)])
        punct_keys = list(punct_map.keys())
        builder.add_lookup(
            6,
            [
                builder.chain3_sub([], [punct_keys], [["gl_lock"]], []),
                builder.chain3_sub([], [punct_keys], [], [(0, emit_punct_lk)]),
            ],
            mark_set_idx=ms_lock,
            in_calt=True,
        )

    cap_hd_map = {
        gn: [gn, f"gl_hd_{fold_up}", "gl_st_bos", "gl_pf_init", "gl_fpf_init"]
        for gn, fold_up in fold_up_map.items()
    }
    emit_cap_hd_lk = builder.add_lookup(2, [builder.multi_sub(cap_hd_map)])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([], [alpha_up], [["gl_lock"]], []),
            builder.chain3_sub([word_any], [alpha_up], [], []),
            builder.chain3_sub([], [alpha_up], [alpha_all], [(0, emit_cap_hd_lk)]),
        ],
        mark_set_idx=ms_lock,
        in_calt=True,
    )

    one_cap_map = {
        gn: [gn, word_glyph_name(p["ct_words"].get(fold_up.lower(), p["ct_other_id"]))]
        for gn, fold_up in fold_up_map.items()
    }
    emit_one_cap_lk = builder.add_lookup(2, [builder.multi_sub(one_cap_map)])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([], [alpha_up], [["gl_lock"]], []),
            builder.chain3_sub([word_any], [alpha_up], [], []),
            builder.chain3_sub([], [alpha_up], [word_any], []),
            builder.chain3_sub([], [alpha_up], [], [(0, emit_one_cap_lk)]),
        ],
        mark_set_idx=ms_lock,
        in_calt=True,
    )

    cap_cont_map: Dict[str, List[str]] = {}
    for gn, fold_up in fold_up_map.items():
        cap_cont_map[gn] = [gn, "gl_mk_u", f"gl_cu_{fold_up}"]
    for gn, fold_lo in fold_lo_map.items():
        cap_cont_map[gn] = [gn, "gl_mk_l", f"gl_cl_{fold_lo}"]
    emit_cap_cont_lk = builder.add_lookup(2, [builder.multi_sub(cap_cont_map)])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([], [alpha_all], [["gl_lock"]], []),
            builder.chain3_sub([["gl_st_bos", "gl_mk_u", "gl_mk_l"]], [alpha_all], [], [(0, emit_cap_cont_lk)]),
        ],
        mark_set_idx=ms_cap_prop,
        in_calt=True,
    )

    emit_we_lk = builder.add_lookup(2, [builder.multi_sub({
        mg: [mg, "gl_we", "gl_af_init", "gl_faf_init", "gl_rg_0", "gl_vw_0"]
        for mg in gl_cu + gl_cl
    })])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([], [gl_cu + gl_cl], [alpha_all], []),
            builder.chain3_sub([["gl_mk_u", "gl_mk_l"]], [gl_cu + gl_cl], [], [(0, emit_we_lk)]),
        ],
        mark_set_idx=ms_cap_we,
        in_calt=True,
    )

    lw_s_map = {gn: [gn, "gl_lw_s", f"gl_cl_{fold_lo}"] for gn, fold_lo in fold_lo_map.items()}
    lw_c_map = {gn: [gn, f"gl_cl_{fold_lo}"] for gn, fold_lo in fold_lo_map.items()}
    lw_e_map = {f"gl_cl_{c}": [f"gl_cl_{c}", "gl_lw_e"] for c in lower_chars}
    emit_lw_s_lk = builder.add_lookup(2, [builder.multi_sub(lw_s_map)])
    emit_lw_c_lk = builder.add_lookup(2, [builder.multi_sub(lw_c_map)])
    emit_lw_e_lk = builder.add_lookup(2, [builder.multi_sub(lw_e_map)])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([], [alpha_lo], [["gl_lock", "gl_mk_l", "gl_mk_u"]], []),
            builder.chain3_sub([word_any], [alpha_lo], [], []),
            builder.chain3_sub([], [alpha_lo], [], [(0, emit_lw_s_lk)]),
        ],
        mark_set_idx=ms_lw_start,
        in_calt=True,
    )
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([], [alpha_lo], [["gl_lock", "gl_mk_l", "gl_mk_u", "gl_lw_s"]], []),
            builder.chain3_sub([gl_cl], [alpha_lo], [], [(0, emit_lw_c_lk)]),
        ],
        mark_set_idx=ms_lw_guard,
        in_calt=True,
    )
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([["gl_mk_l", "gl_mk_u"]], [gl_cl], [], []),
            builder.chain3_sub([], [gl_cl], [word_any], []),
            builder.chain3_sub([], [gl_cl], [], [(0, emit_lw_e_lk)]),
        ],
        mark_set_idx=ms_lw_end,
        in_calt=True,
    )

    ch_to_cls = {c: idx for idx, c in enumerate(lower_chars, start=1)}
    abbr_bt_cls: Dict[str, int] = {"gl_we": 27, "gl_lw_e": 27, "gl_lw_s": 54}
    for idx, c in enumerate(lower_chars, start=1):
        abbr_bt_cls[f"gl_hd_{c.upper()}"] = 27 + idx
        abbr_bt_cls[f"gl_cu_{c.upper()}"] = idx
        abbr_bt_cls[f"gl_cl_{c}"] = idx
    to_abbr_lk = builder.add_lookup(1, [builder.single_sub({w_bos: w_abbr_dot})])
    to_abbr_trail_lk = builder.add_lookup(2, [builder.multi_sub({w_bos: [w_abbr_dot, "gl_trail_dot"]})])
    abbr_rules = []
    for aw in sorted(p["abbr_dot_words"], key=lambda x: (-len(x), x)):
        if not all(ch in ch_to_cls for ch in aw):
            continue
        lk = to_abbr_trail_lk if aw in p["abbr_dot_trailing_org"] else to_abbr_lk
        bt_cap = [27] + [ch_to_cls[ch] for ch in reversed(aw[1:])] + [27 + ch_to_cls[aw[0]]]
        abbr_rules.append((bt_cap, [], [], [(0, lk)]))
        bt_lo = [27] + [ch_to_cls[ch] for ch in reversed(aw)] + [54]
        abbr_rules.append((bt_lo, [], [], [(0, lk)]))
    if abbr_rules:
        builder.add_lookup(
            6,
            [builder.chain2_sub([w_bos], abbr_bt_cls, {w_bos: 1}, {}, {1: abbr_rules})],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=ms_abbr,
            in_calt=True,
        )

    ctx_ligs: Dict[Tuple[str, ...], str] = {}
    for cw in p["conn_de_words"]:
        if cw and all(ch in lower_chars for ch in cw):
            ctx_ligs[tuple(["gl_lw_s"] + [f"gl_cl_{ch}" for ch in cw] + ["gl_lw_e"])] = w_conn_de
    ctx_ligs[("gl_lw_s", "gl_cl_o", "gl_cl_f", "gl_lw_e")] = w_conn_of
    ctx_ligs[("gl_lw_s", "gl_cl_a", "gl_cl_n", "gl_cl_d", "gl_lw_e")] = w_conn_and
    ctx_ligs[("gl_lw_s", "gl_cl_t", "gl_cl_h", "gl_cl_e", "gl_lw_e")] = w_conn_the
    ctx_ligs[("gl_lw_s", "gl_cl_f", "gl_cl_o", "gl_cl_r", "gl_lw_e")] = w_conn_for
    for word, wid in p["ct_words"].items():
        if word and all(ch in lower_chars for ch in word) and word not in ("of", "and", "the", "for"):
            key_seq = tuple(["gl_lw_s"] + [f"gl_cl_{ch}" for ch in word] + ["gl_lw_e"])
            if key_seq not in ctx_ligs:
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
    builder.add_lookup(4, ctx_chunks, flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_lw_prop, in_calt=True)

    l1_head_ligs = {("gl_lw_s", f"gl_cl_{c}"): f"gl_lhd_{c.upper()}" for c in lower_chars}
    builder.add_lookup(4, [builder.lig_sub(l1_head_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_lw_prop, in_calt=True)
    l1_promote_map: Dict[str, List[str]] = {
        f"gl_lhd_{c}": [f"gl_hd_{c}", "gl_pf_init", "gl_fpf_init"]
        for c in upper_chars
    }
    l1_promote_map["gl_lw_e"] = ["gl_sh_lc", "gl_we", "gl_af_init", "gl_faf_init", "gl_rg_4", "gl_vw_0"]
    builder.add_lookup(2, [builder.multi_sub(l1_promote_map)], in_calt=True)

    to_st_mid_lk = builder.add_lookup(1, [builder.single_sub({"gl_st_bos": "gl_st_mid"})])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([alpha_up, non_bos_prev], [["gl_st_bos"]], [], [(0, to_st_mid_lk)]),
            builder.chain3_sub([alpha_up, filler_g, non_bos_prev], [["gl_st_bos"]], [], [(0, to_st_mid_lk)]),
            builder.chain3_sub([alpha_up, filler_g, filler_g, non_bos_prev], [["gl_st_bos"]], [], [(0, to_st_mid_lk)]),
            builder.chain3_sub([alpha_up, filler_g, filler_g, filler_g, non_bos_prev], [["gl_st_bos"]], [], [(0, to_st_mid_lk)]),
            builder.chain3_sub([alpha_up, filler_g, filler_g, filler_g, filler_g, non_bos_prev], [["gl_st_bos"]], [], [(0, to_st_mid_lk)]),
        ],
        mark_set_idx=ms_bos_chk,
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
            ["gl_mk_l", "gl_mk_u"],
            fsm_bt,
            {"gl_mk_l": 1, "gl_mk_u": 2},
            {},
            {
                1: [
                    ([1], [], [], [(0, to_ti_bos)]),
                    ([2], [], [], [(0, to_ti_mid)]),
                    ([3], [], [], [(0, to_ti_bos)]),
                    ([4], [], [], [(0, to_ti_mid)]),
                    ([5], [], [], [(0, to_ti_bos)]),
                    ([6], [], [], [(0, to_ti_mid)]),
                    ([7], [], [], [(0, to_cm)]),
                ],
                2: [
                    ([1], [], [], [(0, to_up_bos)]),
                    ([2], [], [], [(0, to_up_mid)]),
                    ([3], [], [], [(0, to_cm)]),
                    ([4], [], [], [(0, to_cm)]),
                    ([5], [], [], [(0, to_up_bos)]),
                    ([6], [], [], [(0, to_up_mid)]),
                    ([7], [], [], [(0, to_cm)]),
                ],
            },
        )],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_st_fsm,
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
        mark_set_idx=ms_st_we,
        in_calt=True,
    )

    builder.add_lookup(
        8,
        [builder.rchain_sub({"gl_rg_4": "gl_rg_5"}, lookahead=[["gl_sh_1", "gl_sh_2", "gl_sh_3", "gl_rg_5"]])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_sent_case,
        in_calt=True,
    )
    to_rg5_lk = builder.add_lookup(1, [builder.single_sub({"gl_rg_4": "gl_rg_5"})])
    builder.add_lookup(
        6,
        [builder.chain3_sub([["gl_sh_1", "gl_sh_2", "gl_sh_3", "gl_rg_5"]], [["gl_rg_4"]], [], [(0, to_rg5_lk)])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_sent_case,
        in_calt=True,
    )

    letter_bt_cls: Dict[str, int] = {"gl_we": 27}
    for idx, c in enumerate(lower_chars, start=1):
        letter_bt_cls[f"gl_cl_{c}"] = idx
        letter_bt_cls[f"gl_cu_{c.upper()}"] = idx
        letter_bt_cls[f"gl_hd_{c.upper()}"] = 27 + idx

    def emit_affix_stage(
        init_af: str,
        init_pf: str,
        af_fn: Callable[[int], str],
        pf_fn: Callable[[int], str],
        num_clusters: int,
        short_cluster: int,
        short_len_max: int,
        non_ent_cluster: int,
        non_ent_suffixes: Sequence[str],
        suffixes: Sequence[Tuple[str, int]],
        prefixes: Sequence[Tuple[str, int]],
        default_cluster: int,
        mfs_sfx: int,
        mfs_pfx: int,
        mfs_merge: int,
    ) -> None:
        set_af: Dict[int, int] = {}

        def get_af_lk(cid: int) -> int:
            lk = set_af.get(cid)
            if lk is None:
                lk = builder.add_lookup(1, [builder.single_sub({init_af: af_fn(cid)})])
                set_af[cid] = lk
            return lk

        short_cls: Dict[str, int] = {"gl_we": 27}
        for c in lower_chars:
            short_cls[f"gl_hd_{c.upper()}"] = 28
            short_cls[f"gl_cu_{c.upper()}"] = 29
            short_cls[f"gl_cl_{c}"] = 29
        short_rules = [
            ([27] + [29] * (sl - 1) + [28], [], [], [(0, get_af_lk(short_cluster))])
            for sl in range(2, short_len_max + 1)
        ]
        if short_rules:
            builder.add_lookup(
                6,
                [builder.chain2_sub([init_af], short_cls, {init_af: 1}, {}, {1: short_rules})],
                flag=LF_IGNORE_BASE_GLYPHS,
                mark_set_idx=mfs_sfx,
                in_calt=True,
            )
        sfx_all: List[Tuple[str, int]] = [(s, non_ent_cluster) for s in non_ent_suffixes] + list(suffixes)
        sfx_all.sort(key=lambda x: (-len(x[0]), x[0]))
        sfx_rules = []
        seen_sfx: Set[str] = set()
        for sw, cid in sfx_all:
            if sw in seen_sfx or not (0 <= cid < num_clusters) or not all(ch in ch_to_cls for ch in sw):
                continue
            seen_sfx.add(sw)
            bt = [27] + [ch_to_cls[ch] for ch in reversed(sw)]
            sfx_rules.append((bt, [], [], [(0, get_af_lk(cid))]))
        if sfx_rules:
            builder.add_lookup(
                6,
                [builder.chain2_sub([init_af], letter_bt_cls, {init_af: 1}, {}, {1: sfx_rules})],
                flag=LF_IGNORE_BASE_GLYPHS,
                mark_set_idx=mfs_sfx,
                in_calt=True,
            )
        used_pf = sorted({c for _, c in prefixes if 0 <= c < num_clusters})
        if used_pf:
            set_pf = {c: builder.add_lookup(1, [builder.single_sub({init_pf: pf_fn(c)})]) for c in used_pf}
            pfx_sorted = sorted(prefixes, key=lambda x: (-len(x[0]), x[0]))
            pfx_dict = {pw: cid for pw, cid in pfx_sorted if 0 <= cid < num_clusters and all(ch in ch_to_cls for ch in pw)}
            pfx_rules = []
            seen_pfx: Set[str] = set()
            for pw, cid in pfx_sorted:
                if pw in seen_pfx or not (0 <= cid < num_clusters) or not all(ch in ch_to_cls for ch in pw):
                    continue
                seen_pfx.add(pw)
                bt = [27 + ch_to_cls[pw[0]]]
                la = [ch_to_cls[ch] for ch in pw[1:]]
                shorter_cid = next((pfx_dict[pw[:k]] for k in range(len(pw) - 1, 1, -1) if pw[:k] in pfx_dict), None)
                pfx_rules.append((bt, [], la + [27], [(0, set_pf[shorter_cid])] if shorter_cid is not None else []))
                pfx_rules.append((bt, [], la, [(0, set_pf[cid])]))
            if pfx_rules:
                builder.add_lookup(
                    6,
                    [builder.chain2_sub([init_pf], letter_bt_cls, {init_pf: 1}, letter_bt_cls, {1: pfx_rules})],
                    flag=LF_IGNORE_BASE_GLYPHS,
                    mark_set_idx=mfs_pfx,
                    in_calt=True,
                )
                builder.add_lookup(
                    6,
                    [builder.chain2_sub(
                        [init_af],
                        {pf_fn(c): c + 1 for c in used_pf},
                        {init_af: 1},
                        {},
                        {1: [([c + 1], [], [], [(0, get_af_lk(c))]) for c in used_pf]},
                    )],
                    flag=LF_IGNORE_BASE_GLYPHS,
                    mark_set_idx=mfs_merge,
                    in_calt=True,
                )
        builder.add_lookup(1, [builder.single_sub({init_af: af_fn(default_cluster)})], in_calt=True)

    emit_affix_stage(
        "gl_af_init", "gl_pf_init", lambda c: f"gl_af_{c}", lambda c: f"gl_pf_{c}",
        p["cap_num_af"], p["short_cluster"], p["short_len_max"], p["non_ent_cluster"],
        p["non_ent_suffixes"], p["suffixes"], p["prefixes"], p["default_cluster"],
        ms_affix_sfx, ms_affix_pfx, ms_pf_af,
    )

    to_vw1_lk = builder.add_lookup(1, [builder.single_sub({"gl_vw_0": "gl_vw_1"})])
    builder.add_lookup(
        6,
        [builder.chain3_sub([["gl_we"], vowel_marks], [["gl_vw_0"]], [], [(0, to_vw1_lk)])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_vw,
        in_calt=True,
    )
    to_faf_vw = builder.add_lookup(1, [builder.single_sub({"gl_faf_init": fine_suffix_glyph_name(p["faf_vowelless_cluster"])})])
    builder.add_lookup(
        6,
        [builder.chain3_sub([], [["gl_faf_init"]], [["gl_vw_0"]], [(0, to_faf_vw)])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_vw_faf,
        in_calt=True,
    )
    emit_affix_stage(
        "gl_faf_init", "gl_fpf_init", fine_suffix_glyph_name, fine_prefix_glyph_name,
        p["faf_num_clusters"], p["faf_short_cluster"], p["faf_short_len_max"], p["faf_non_ent_cluster"],
        p["faf_non_ent_suffixes"], p["faf_suffixes"], p["faf_prefixes"], p["faf_default_cluster"],
        ms_faffix_sfx, ms_faffix_pfx, ms_fpf_faf,
    )

    cont_marks = gl_cu + gl_cl
    to_rg1_lk = builder.add_lookup(1, [builder.single_sub({"gl_rg_0": "gl_rg_1"})])
    builder.add_lookup(
        6,
        [builder.chain3_sub([["gl_we"]] + [cont_marks] * 6, [["gl_rg_0"]], [], [(0, to_rg1_lk)])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_rg_len,
        in_calt=True,
    )
    to_rg2_lk = builder.add_lookup(1, [builder.single_sub({"gl_rg_0": "gl_rg_2", "gl_rg_1": "gl_rg_2"})])
    builder.add_lookup(
        6,
        [builder.chain3_sub([["gl_sh_2"]], [["gl_rg_0", "gl_rg_1"]], [], [(0, to_rg2_lk)])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_rg_sh,
        in_calt=True,
    )
    mf_pack_ligs = {
        (fine_suffix_glyph_name(af), f"gl_rg_{rg}"): morph_glyph_name(rg * 64 + af)
        for rg in (0, 1, 2, 4, 5) for af in range(1, p["faf_num_clusters"])
    }
    builder.add_lookup(4, [builder.lig_sub(mf_pack_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_rg_pack, in_calt=True)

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

    hash_lig_tables: List[List[ot.LigatureSubst]] = []
    for j in range(6):
        pj, mj = primes[j], mults[j]
        ligs = {
            (hash_glyph_name(j, s), word_char_glyph_name(j, c)): hash_glyph_name(j, (s * mj + (ord(c) - 96)) % pj)
            for s in range(pj) for c in lower_chars
        }
        chunks = [
            builder.lig_sub(ch)
            for ch in chunk_ligature_subst(ligs, max_first=0, glyph_map=glyph_map, max_entries=PAIR_LIG_CHUNK)
        ]
        hash_lig_tables.append(chunks)
    for _pass in range(MAX_HASH_PASSES):
        for j in range(6):
            builder.add_lookup(4, hash_lig_tables[j], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_h_wc[j], in_calt=True)

    dup_map: Dict[str, List[str]] = {}
    for j in range(6):
        pj = primes[j]
        for s in range(pj):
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
    builder.add_lookup(6, [builder.chain3_sub([], [gl_tag_lo_all], [gl_wc_groups[0]], [(0, to_lo_fail_lk)])], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_wc0_taglo, in_calt=True)
    to_blo_fail_lk = builder.add_lookup(1, [builder.single_sub({g: "gl_lo_fail" for g in gl_btag_lo_all})])
    builder.add_lookup(6, [builder.chain3_sub([], [gl_btag_lo_all], [gl_wc_groups[0]], [(0, to_blo_fail_lk)])], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_wc0_btaglo, in_calt=True)

    u_lo_xlc_shift = p["u_lo_bits"] + p["u_xlc_bits"]
    u_xlc_bits = p["u_xlc_bits"]
    for part in range(3):
        p_even, p_odd = primes[2 * part], primes[2 * part + 1]
        pair_ligs = {
            (hash_glyph_name(2 * part, a), hash_glyph_name(2 * part + 1, c_val)): bucket_glyph_name(a * p_odd + c_val)
            for a in range(p_even) for c_val in range(p_odd)
        }
        chunks = [builder.lig_sub(ch) for ch in chunk_ligature_subst(pair_ligs, max_first=0, glyph_map=glyph_map, max_entries=PAIR_LIG_CHUNK)]
        builder.add_lookup(4, chunks, flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_pairs[part], in_calt=True)

        lut = p["u_luts"][part]
        lut_map = {
            bucket_glyph_name(k): [
                f"gl_xhi_{(lut[k] >> u_lo_xlc_shift) & 63:02d}",
                f"gl_xlo_{(lut[k] >> u_xlc_bits) & 31:02d}",
                f"gl_xlc_{lut[k] & 15:02d}",
            ]
            for k in range(p["part_sizes"][part])
        }
        lut_chunks = [builder.multi_sub(ch) for ch in chunk_multiple_subst(lut_map, glyph_map, LUT_MULTI_CHUNK)]
        builder.add_lookup(2, lut_chunks, in_calt=True)

    xhi64_ligs = {(f"gl_xhi_{a:02d}", f"gl_xhi_{c:02d}"): f"gl_xhi_{a ^ c:02d}" for a in range(64) for c in range(64)}
    xhi64_chunks = [
        builder.lig_sub(ch)
        for ch in chunk_ligature_subst(xhi64_ligs, max_first=0, glyph_map=glyph_map, max_entries=PAIR_LIG_CHUNK)
    ]
    xlo32_xor = builder.lig_sub({(f"gl_xlo_{a:02d}", f"gl_xlo_{c:02d}"): f"gl_xlo_{a ^ c:02d}" for a in range(32) for c in range(32)})
    xlc16_xor = builder.lig_sub({(f"gl_xlc_{a:02d}", f"gl_xlc_{c:02d}"): f"gl_xlc_{a ^ c:02d}" for a in range(16) for c in range(16)})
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
    builder.add_lookup(4, [builder.lig_sub(u_tag_hi_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_taghi_xhi, in_calt=True)
    tag_lo_ligs = {(f"gl_xlo_{v:02d}", f"gl_tag_lo_{t:02d}"): ("gl_lo_ok" if v == t else "gl_lo_fail") for t in range(32) for v in range(32)}
    builder.add_lookup(4, [builder.lig_sub(tag_lo_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_taglo_xlo, in_calt=True)
    u_tag_lc_ligs = {
        (f"gl_xlc_{v:02d}", f"gl_tag_lc_{t}"): (
            f"gl_lcp_cand_{(v >> 2) & (p['lc_num_lcp'] - 1)}" if (v & 3) == t else "gl_xlc_fail"
        )
        for t in range(4) for v in range(16)
    }
    builder.add_lookup(4, [builder.lig_sub(u_tag_lc_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_taglc_xlc, in_calt=True)

    gz_comb_ligs: Dict[Tuple[str, ...], str] = {}
    for cid in range(p["u_num_cls"]):
        gz_comb_ligs[(f"gl_gz_cand_{cid}", "gl_lo_ok")] = f"gl_gz_tmp_{cid}"
        gz_comb_ligs[(f"gl_gz_cand_{cid}", "gl_lo_fail")] = "gl_gz_tmp_0"
    gz_comb_ligs[("gl_gz_fail", "gl_lo_ok")] = "gl_gz_tmp_0"
    gz_comb_ligs[("gl_gz_fail", "gl_lo_fail")] = "gl_gz_tmp_0"
    builder.add_lookup(4, [builder.lig_sub(gz_comb_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_gz_comb, in_calt=True)

    gz_xlc_comb_ligs: Dict[Tuple[str, ...], str] = {}
    for cid in range(p["u_num_cls"]):
        for lcp in range(p["lc_num_lcp"]):
            out_idx = 0 if cid == 0 else cid * p["lc_num_lcp"] + lcp
            gz_xlc_comb_ligs[(f"gl_gz_tmp_{cid}", f"gl_lcp_cand_{lcp}")] = f"gl_gzlc_{out_idx:02d}"
        gz_xlc_comb_ligs[(f"gl_gz_tmp_{cid}", "gl_xlc_fail")] = "gl_gzlc_00"
    builder.add_lookup(4, [builder.lig_sub(gz_xlc_comb_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_gz_xlc_comb, in_calt=True)

    we_to_gze_lks = {
        idx: builder.add_lookup(1, [builder.single_sub({"gl_we": f"gl_gze_{idx:02d}"})])
        for idx in used_gzlc
    }
    builder.add_lookup(
        6,
        [builder.chain2_sub(
            ["gl_we"],
            {f"gl_gzlc_{idx:02d}": pos for pos, idx in enumerate(used_gzlc, start=1)},
            {"gl_we": 1},
            {},
            {1: [([pos], [], [], [(0, we_to_gze_lks[idx])]) for pos, idx in enumerate(used_gzlc, start=1)]},
        )],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_gz_we,
        in_calt=True,
    )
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
    pack_chunks = [
        builder.lig_sub(ch)
        for ch in chunk_ligature_subst(pack_ligs, max_first=0, glyph_map=glyph_map, max_entries=PAIR_LIG_CHUNK)
    ]
    builder.add_lookup(4, pack_chunks, flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_gze_pack, in_calt=True)

    cand_w_ids = (
        set(range(p["cap_total"]))
        | set(range(p["lc_cand_offset"], p["lc_cand_offset"] + p["lc_cand_total"]))
        | {
            p["lc_camel_prod_id"], p["initial_id"], p["dotted_loc_id"], p["dotted_org_id"],
            p["amp_org_id"], p["alnum_cand_id"],
        }
    )
    cap_bg_init: Dict[str, List[str]] = {}
    for mid in range(1, p["morph_total"]):
        mg = morph_glyph_name(mid)
        cap_bg_init[mg] = [mg, "gl_bsep", bigram_hash_glyph_name(0, 0), bigram_hash_glyph_name(2, 0), bigram_hash_glyph_name(4, 0)]
    for wid in range(p["lc_cand_offset"] + p["lc_cand_total"], p["total_states"]):
        if wid in (p["dotted_loc_id"], p["dotted_org_id"]):
            continue
        wg = word_glyph_name(wid)
        cap_bg_init[wg] = [wg, "gl_bg_bar", morph_glyph_name(0)]
    builder.add_lookup(2, [builder.multi_sub(ch) for ch in chunk_multiple_subst(cap_bg_init, glyph_map)], in_calt=True)

    for bit in BIT_WEIGHTS:
        add_map: Dict[str, str] = {}
        for j in (0, 2, 4):
            pj = primes[j]
            for s in range(pj):
                if s + bit < pj:
                    add_map[bigram_hash_glyph_name(j, s)] = bigram_hash_glyph_name(j, s + bit)
        if not add_map:
            continue
        add_bit_lk = builder.add_lookup(1, [builder.single_sub(add_map)])
        for j in (0, 2, 4):
            pj = primes[j]
            in_g = [bigram_hash_glyph_name(j, s) for s in range(pj) if s + bit < pj]
            if in_g:
                builder.add_lookup(
                    6,
                    [builder.chain3_sub([["gl_bsep"], [f"gl_bb{j}_{bit}"]], [in_g], [], [(0, add_bit_lk)])],
                    flag=LF_IGNORE_BASE_GLYPHS,
                    mark_set_idx=ms_b_bits[(j, bit)],
                    in_calt=True,
                )

    builder.add_lookup(
        2,
        [builder.multi_sub({bigram_hash_glyph_name(0, s): [f"gl_btag_hi_{s & 3}", bigram_hash_glyph_name(0, s)] for s in range(primes[0])})],
        in_calt=True,
    )

    bd_expand: Dict[str, List[str]] = {}
    for tok in p["dotted_loc"] + p["dotted_org"]:
        key = normalize_dotted_key(tok)
        if f"gl_bd_{key}" in bd_expand:
            continue
        hs = compute_hashes(key, p["b_seeds"], primes=primes, mults=mults)
        bd_expand[f"gl_bd_{key}"] = [
            f"gl_btag_lo_{hs[1] & 31:02d}",
            f"gl_btag_lc_{hs[3] & 15:02d}",
            bigram_hash_glyph_name(1, hs[1]), bigram_hash_glyph_name(3, hs[3]), bigram_hash_glyph_name(5, hs[5]),
            morph_glyph_name(0),
            "gl_bsep",
            f"gl_btag_hi_{hs[0] & 3}",
            bigram_hash_glyph_name(0, hs[0]), bigram_hash_glyph_name(2, hs[2]), bigram_hash_glyph_name(4, hs[4]),
        ]
    if bd_expand:
        builder.add_lookup(2, [builder.multi_sub(bd_expand)], in_calt=True)

    b_lo_xlc_shift = p["b_lo_bits"] + p["b_xlc_bits"]
    b_xlc_bits = p["b_xlc_bits"]
    for part in range(3):
        p_even, p_odd = primes[2 * part], primes[2 * part + 1]
        bpair_ligs = {
            (bigram_hash_glyph_name(2 * part, a), bigram_hash_glyph_name(2 * part + 1, c_val)): bucket_glyph_name(a * p_odd + c_val)
            for a in range(p_even) for c_val in range(p_odd)
        }
        bchunks = [builder.lig_sub(ch) for ch in chunk_ligature_subst(bpair_ligs, max_first=0, glyph_map=glyph_map, max_entries=PAIR_LIG_CHUNK)]
        builder.add_lookup(4, bchunks, flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_bh_pairs[part], in_calt=True)

        blut = p["b_luts"][part]
        blut_map = {
            bucket_glyph_name(k): [
                f"gl_xhi_{(blut[k] >> b_lo_xlc_shift) & 63:02d}",
                f"gl_xlo_{(blut[k] >> b_xlc_bits) & 31:02d}",
                f"gl_xlc_{blut[k] & 15:02d}",
            ]
            for k in range(p["part_sizes"][part])
        }
        blut_chunks = [builder.multi_sub(ch) for ch in chunk_multiple_subst(blut_map, glyph_map, LUT_MULTI_CHUNK)]
        builder.add_lookup(2, blut_chunks, in_calt=True)

    for _ in range(2):
        builder.add_lookup(4, xhi64_chunks, flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_bxhi, in_calt=True)
    for _ in range(2):
        builder.add_lookup(4, [xlo32_xor], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_bxlo, in_calt=True)
    for _ in range(2):
        builder.add_lookup(4, [xlc16_xor], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_bxlc, in_calt=True)

    b_tag_hi_ligs = {
        (f"gl_btag_hi_{t}", f"gl_xhi_{v:02d}"): (
            f"gl_bg_cand_{(v >> 2) & (p['b_num_cls'] - 1)}" if (v & 3) == t else "gl_bg_fail"
        )
        for t in range(4) for v in range(64)
    }
    builder.add_lookup(4, [builder.lig_sub(b_tag_hi_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_btaghi_xhi, in_calt=True)
    b_tag_lo_ligs = {(f"gl_xlo_{v:02d}", f"gl_btag_lo_{t:02d}"): ("gl_lo_ok" if v == t else "gl_lo_fail") for t in range(32) for v in range(32)}
    builder.add_lookup(4, [builder.lig_sub(b_tag_lo_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_btaglo_xlo, in_calt=True)
    b_tag_lc_ligs = {(f"gl_xlc_{v:02d}", f"gl_btag_lc_{t:02d}"): ("gl_lo_ok" if v == t else "gl_xlc_fail") for t in range(16) for v in range(16)}
    builder.add_lookup(4, [builder.lig_sub(b_tag_lc_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_btaglc_xlc, in_calt=True)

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
    builder.add_lookup(4, [builder.lig_sub(bg_comb_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_bg_comb, in_calt=True)

    pad_lead_map = {wg: [w_bos, morph_glyph_name(0), w_bos, morph_glyph_name(0), w_bos, morph_glyph_name(0), wg] for wg in gl_w_all}
    pad_lead_lk = builder.add_lookup(2, [builder.multi_sub(ch) for ch in chunk_multiple_subst(pad_lead_map, glyph_map)])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([gl_w_all], [gl_w_all], [], []),
            builder.chain3_sub([], [gl_w_all], [], [(0, pad_lead_lk)]),
        ],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_wtape,
        in_calt=True,
    )
    pad_trail_map = {mg: [mg, w_bos, morph_glyph_name(0), w_bos, morph_glyph_name(0), w_bos, morph_glyph_name(0)] for mg in gl_mf_all}
    pad_trail_lk = builder.add_lookup(2, [builder.multi_sub(ch) for ch in chunk_multiple_subst(pad_trail_map, glyph_map)])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([], [gl_mf_all], [gl_mf_all], []),
            builder.chain3_sub([], [gl_mf_all], [], [(0, pad_trail_lk)]),
        ],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_mftape,
        in_calt=True,
    )

    mf_rg2 = [morph_glyph_name(128 + af) for af in range(1, p["faf_num_clusters"])]
    to_rg3_lk = builder.add_lookup(1, [builder.single_sub({morph_glyph_name(128 + af): morph_glyph_name(192 + af) for af in range(1, p["faf_num_clusters"])})])
    sep_run_w = [w_comma, w_hyphen]
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([gl_w_all, gl_mf_all, allcaps_w], [mf_rg2], [], [(0, to_rg3_lk)]),
            builder.chain3_sub([], [mf_rg2], [allcaps_w], [(0, to_rg3_lk)]),
            builder.chain3_sub([gl_w_all, gl_mf_all, sep_run_w, gl_mf_all, allcaps_w], [mf_rg2], [], [(0, to_rg3_lk)]),
            builder.chain3_sub([], [mf_rg2], [sep_run_w, gl_mf_all, allcaps_w], [(0, to_rg3_lk)]),
        ],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_wtape_mf,
        in_calt=True,
    )

    noncap_cand_w = [
        word_glyph_name(wid) for wid in cand_w_ids
        if wid >= p["lc_cand_offset"] + p["lc_cand_total"]
    ]
    if noncap_cand_w:
        to_cand0_lk = builder.add_lookup(1, [builder.single_sub({morph_glyph_name(0): "gl_rg_cand0"})])
        builder.add_lookup(
            6,
            [builder.chain3_sub([noncap_cand_w], [[morph_glyph_name(0)]], [], [(0, to_cand0_lk)])],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=builder.add_mark_set(gl_w_all + [morph_glyph_name(0)]),
            in_calt=True,
        )
    mf_init_map: Dict[str, List[str]] = {
        morph_glyph_name(0): [morph_glyph_name(0), "gl_bg_0", tree_reg_glyph_name(0)],
        "gl_rg_cand0": [
            morph_glyph_name(0), "gl_bg_0",
            score_glyph_name(0, 64), score_glyph_name(1, 64), score_glyph_name(2, 64), score_glyph_name(3, 64),
            tree_reg_glyph_name(0),
        ],
    }
    for mid in range(1, p["morph_total"]):
        mg = morph_glyph_name(mid)
        mf_init_map[mg] = [
            mg, "gl_bg_0",
            score_glyph_name(0, 64), score_glyph_name(1, 64), score_glyph_name(2, 64), score_glyph_name(3, 64),
            tree_reg_glyph_name(0),
        ]
    builder.add_lookup(2, [builder.multi_sub(ch) for ch in chunk_multiple_subst(mf_init_map, glyph_map)], in_calt=True)

    bg_set_lks = [builder.add_lookup(1, [builder.single_sub({"gl_bg_0": f"gl_bg_{cid}"})]) for cid in range(1, p["b_num_cls"])]
    builder.add_lookup(
        6,
        [builder.chain2_sub(
            ["gl_bg_0"],
            {f"gl_bg_raw_{cid}": cid for cid in range(1, p["b_num_cls"])},
            {"gl_bg_0": 1},
            {},
            {1: [([cid], [], [], [(0, bg_set_lks[cid - 1])]) for cid in range(1, p["b_num_cls"])]},
        )],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_bg_copy,
        in_calt=True,
    )

    set_bit_lks = [
        builder.add_lookup(1, [builder.single_sub({tree_reg_glyph_name(k): tree_reg_glyph_name(k | (1 << d)) for k in range(128)})])
        for d in range(7)
    ]
    reset_tr_subtable = builder.single_sub({tree_reg_glyph_name(k): tree_reg_glyph_name(0) for k in range(128)})
    sc_delta_lk: List[Dict[int, int]] = [{} for _ in range(4)]

    def get_sc_delta_lk(class_idx: int, delta_val: int) -> int:
        lk = sc_delta_lk[class_idx].get(delta_val)
        if lk is None:
            lk = builder.add_lookup(
                1,
                [builder.single_sub({score_glyph_name(class_idx, v): score_glyph_name(class_idx, max(0, min(127, v + delta_val))) for v in range(128)})],
            )
            sc_delta_lk[class_idx][delta_val] = lk
        return lk

    def emit_split(split_spec: dict, bit_lk: int) -> None:
        tape, offset = parse_feature_spec(str(split_spec["feature"]))
        values = [int(x) for x in split_spec.get("mask_values", [])]
        if tape == "w":
            tape_all, mfs = gl_w_all, ms_wtape_tr
            mask_glyphs = [word_glyph_name(x) for x in values if 0 <= x < p["total_states"]]
        elif tape == "mf":
            tape_all, mfs = gl_mf_all, ms_mftape_tr
            mask_glyphs = [morph_glyph_name(x) for x in values if 0 <= x < p["morph_total"]]
        elif tape == "bg":
            tape_all, mfs = gl_bg_all, ms_bgtape_tr
            mask_glyphs = [f"gl_bg_{x}" for x in values if 0 <= x < p["b_num_cls"]]
        elif tape == "p1":
            tape_all, mfs = gl_p1_all, ms_p1tape_tr
            mask_glyphs = [f"gl_p1_{x:02d}" for x in values if 0 <= x < p["p1_total"]]
        elif tape == "p2":
            tape_all, mfs = gl_p2_all, ms_p2tape_tr
            mask_glyphs = [f"gl_p2_{x}" for x in values if 0 <= x < 5]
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
        builder.add_lookup(
            6,
            [builder.chain3_sub(bt, [gl_tr_all], la, [(0, bit_lk)])],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=mfs,
            in_calt=True,
        )

    def run_shared_trunk_trees(trees: Sequence[dict]) -> None:
        for tree in trees:
            splits = tree["splits"][:7]
            num_splits = len(splits)
            for depth_idx, split_spec in enumerate(splits):
                emit_split(split_spec, set_bit_lks[num_splits - 1 - depth_idx])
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
                    rules = [([], [], [delta_to_bkt[dv]], [(0, get_sc_delta_lk(class_idx, dv))]) for dv in used_deltas]
                    sc_in = gl_sc_groups[class_idx]
                    builder.add_lookup(
                        6,
                        [builder.chain2_sub(sc_in, {}, {g: 1 for g in sc_in}, la_cls, {1: rules})],
                        flag=LF_IGNORE_BASE_GLYPHS,
                        mark_set_idx=ms_sc_tr[class_idx],
                        in_calt=True,
                    )
            builder.add_lookup(1, [reset_tr_subtable], in_calt=True)

    run_shared_trunk_trees(p["pass1_trees"])

    for class_idx, class_name in enumerate(class_labels):
        t1, t2, t3 = p["p1_bin_edges"][class_name]
        bmap = {
            score_glyph_name(class_idx, v): [score_glyph_name(class_idx, v), f"gl_p1b{class_idx}_{int(v >= t1) + int(v >= t2) + int(v >= t3)}"]
            for v in range(128)
        }
        builder.add_lookup(2, [builder.multi_sub(bmap)], in_calt=True)
    builder.add_lookup(
        4,
        [builder.lig_sub({(f"gl_p1b0_{a}", f"gl_p1b1_{c}"): f"gl_po_{a * 4 + c:02d}" for a in range(4) for c in range(4)})],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_p1b01,
        in_calt=True,
    )
    builder.add_lookup(
        4,
        [builder.lig_sub({(f"gl_p1b2_{a}", f"gl_p1b3_{c}"): f"gl_lpr_{a * 4 + c:02d}" for a in range(4) for c in range(4)})],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_p1b23,
        in_calt=True,
    )
    po_lpr_ligs = {
        (f"gl_po_{po:02d}", f"gl_lpr_{lpr:02d}"): f"gl_p1_{p['p1_lut'][po][lpr]:02d}"
        for po in range(16) for lpr in range(16)
    }
    builder.add_lookup(4, [builder.lig_sub(po_lpr_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_po_lpr, in_calt=True)

    ncm = p["p1_non_cand_map"]
    wid_to_p1_nc: Dict[int, int] = {}
    for key_name, wid in fx.items():
        if key_name in ncm:
            wid_to_p1_nc[wid] = ncm[key_name]
    wid_to_p1_nc[p["num_id"]] = ncm["NUM"]
    wid_to_p1_nc[p["bos_id"]] = ncm["BOS"]
    nc_p1_map = {
        word_glyph_name(wid): [word_glyph_name(wid), f"gl_p1_{wid_to_p1_nc.get(wid, ncm['OTHER']):02d}"]
        for wid in range(p["total_states"]) if wid not in cand_w_ids
    }
    builder.add_lookup(2, [builder.multi_sub(ch) for ch in chunk_multiple_subst(nc_p1_map, glyph_map)], in_calt=True)

    run_shared_trunk_trees(p["pass2_trees"])

    hrec_shift = p["hrec_shift"]
    hrec_map = {score_glyph_name(c, v): score_glyph_name(c, min(127, v + hrec_shift)) for c in range(4) for v in range(128)}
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

    def pair_win(m_a: int, m_b: int) -> int:
        if m_a == 0 and m_b == 0:
            return 0
        return m_a if m_a >= m_b else 15 + m_b

    def pair_decode(w: int) -> Tuple[int, int]:
        if w == 0:
            return 0, 0
        if w <= 15:
            return 0, w
        return 1, w - 15

    builder.add_lookup(
        4,
        [builder.lig_sub({(f"gl_m0_{a:02d}", f"gl_m1_{c:02d}"): f"gl_wa_{pair_win(a, c):02d}" for a in range(16) for c in range(16)})],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_m01,
        in_calt=True,
    )
    builder.add_lookup(
        4,
        [builder.lig_sub({(f"gl_m2_{a:02d}", f"gl_m3_{c:02d}"): f"gl_wb_{pair_win(a, c):02d}" for a in range(16) for c in range(16)})],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_m23,
        in_calt=True,
    )
    tourney_ligs: Dict[Tuple[str, ...], str] = {}
    for wa in range(31):
        ca, ma = pair_decode(wa)
        for wb in range(31):
            cb, mb = pair_decode(wb)
            if wa == 0 and wb == 0:
                out_g = "gl_p2_0"
            else:
                if ma >= mb:
                    win_c, win_m = 1 + ca, ma
                else:
                    win_c, win_m = 3 + cb, mb
                out_g = f"gl_p2_{win_c}" if win_m > hyst_gap else f"gl_p2_w{win_c}"
            tourney_ligs[(f"gl_wa_{wa:02d}", f"gl_wb_{wb:02d}")] = out_g
    builder.add_lookup(4, [builder.lig_sub(tourney_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_wawb, in_calt=True)

    nc_p2_map = {word_glyph_name(wid): [word_glyph_name(wid), "gl_p2_0"] for wid in range(p["total_states"]) if wid not in cand_w_ids}
    builder.add_lookup(2, [builder.multi_sub(ch) for ch in chunk_multiple_subst(nc_p2_map, glyph_map)], in_calt=True)

    crf = p["crf"]
    prom_to_strong = {c: builder.add_lookup(1, [builder.single_sub({f"gl_p2_w{c}": f"gl_p2_{c}"})]) for c in (1, 2, 3, 4)}
    set_p2_any_lk: Dict[int, int] = {}
    set_p2_from_ow_lk: Dict[int, int] = {}

    def get_p2_any_lk(c: int) -> int:
        lk = set_p2_any_lk.get(c)
        if lk is None:
            lk = builder.add_lookup(1, [builder.single_sub({g: f"gl_p2_{c}" for g in gl_p2_active})])
            set_p2_any_lk[c] = lk
        return lk

    def get_p2_from_ow_lk(c: int) -> int:
        lk = set_p2_from_ow_lk.get(c)
        if lk is None:
            lk = builder.add_lookup(1, [builder.single_sub({g: f"gl_p2_{c}" for g in ["gl_p2_0"] + gl_p2_weak})])
            set_p2_from_ow_lk[c] = lk
        return lk

    conn_hyst_w = [w_hyphen, w_amp, w_conn_of, w_conn_and, w_conn_for, w_conn_the, w_conn_de, w_abbr_dot]

    if crf["hysteresis_same_class"]:
        builder.add_lookup(
            6,
            [builder.chain3_sub([[f"gl_p2_{c}"]], [[f"gl_p2_w{c}"]], [], [(0, prom_to_strong[c])]) for c in (1, 2, 3, 4)],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=ms_p2_only,
            in_calt=True,
        )
        for c in (1, 2, 3, 4):
            builder.add_lookup(
                8,
                [builder.rchain_sub({f"gl_p2_w{c}": f"gl_p2_{c}"}, lookahead=[[f"gl_p2_{c}"]])],
                flag=LF_IGNORE_BASE_GLYPHS,
                mark_set_idx=ms_p2_only,
                in_calt=True,
            )
        builder.add_lookup(
            6,
            [builder.chain3_sub([gl_w_all, ["gl_p2_0"], conn_hyst_w, [f"gl_p2_{c}"]], [[f"gl_p2_w{c}"]], [], [(0, prom_to_strong[c])]) for c in (1, 2, 3, 4)]
            + [builder.chain3_sub([], [[f"gl_p2_w{c}"]], [conn_hyst_w, ["gl_p2_0"], gl_w_all, [f"gl_p2_{c}"]], [(0, prom_to_strong[c])]) for c in (1, 2, 3, 4)],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=ms_wtape_p2,
            in_calt=True,
        )

    if crf["org_head_right_override"]:
        lk2 = get_p2_any_lk(2)
        builder.add_lookup(
            6,
            [
                builder.chain3_sub([], [gl_p2_active], [org_head_w_all, ["gl_p2_2"]], [(0, lk2)]),
                builder.chain3_sub([], [gl_p2_active], [gl_w_all, gl_p2_active, org_head_w_all, ["gl_p2_2"]], [(0, lk2)]),
            ],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=ms_wtape_p2,
            in_calt=True,
        )

    if crf["org_head_of_loc_override"]:
        lk2 = get_p2_any_lk(2)
        org_loc_tgts = ["gl_p2_2", "gl_p2_3", "gl_p2_w2", "gl_p2_w3"]
        builder.add_lookup(
            6,
            [
                builder.chain3_sub([gl_w_all, ["gl_p2_0"], [w_conn_of, w_conn_for], ["gl_p2_2"], org_head_w_all], [org_loc_tgts], [], [(0, lk2)]),
                builder.chain3_sub([gl_w_all, ["gl_p2_0"], [w_conn_the], ["gl_p2_0"], [w_conn_of], ["gl_p2_2"], org_head_w_all], [org_loc_tgts], [], [(0, lk2)]),
                builder.chain3_sub([gl_w_all, ["gl_p2_2"], gl_w_all, ["gl_p2_0"], [w_conn_of, w_conn_for], ["gl_p2_2"], org_head_w_all], [org_loc_tgts], [], [(0, lk2)]),
                builder.chain3_sub([gl_w_all, ["gl_p2_2"], gl_w_all, ["gl_p2_0"], [w_conn_the], ["gl_p2_0"], [w_conn_of], ["gl_p2_2"], org_head_w_all], [org_loc_tgts], [], [(0, lk2)]),
            ],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=ms_wtape_p2,
            in_calt=True,
        )

    if crf["demonym_org_head_promote"]:
        lk2_ow = get_p2_from_ow_lk(2)
        builder.add_lookup(
            6,
            [builder.chain3_sub([demonym_org_w_all], [["gl_p2_0"] + gl_p2_weak], [org_head_w_all, ["gl_p2_2"]], [(0, lk2_ow)])],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=ms_wtape_p2,
            in_calt=True,
        )

    if crf["per_given_surname_override"]:
        lk1 = get_p2_any_lk(1)
        builder.add_lookup(
            6,
            [builder.chain3_sub([per_surname_w_all, ["gl_p2_1"], per_given_w_all], [["gl_p2_3", "gl_p2_w1", "gl_p2_w3"]], [], [(0, lk1)])],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=ms_wtape_p2,
            in_calt=True,
        )

    if crf["hyphen_harmonize_right_head"]:
        builder.add_lookup(
            6,
            [builder.chain3_sub([], [gl_p2_active], [[w_hyphen], ["gl_p2_0"], gl_w_all, [f"gl_p2_{c}"]], [(0, get_p2_any_lk(c))]) for c in (1, 2, 3, 4)]
            + [builder.chain3_sub([gl_w_all, ["gl_p2_0"], [w_hyphen], [f"gl_p2_{c}"]], [gl_p2_weak], [], [(0, get_p2_any_lk(c))]) for c in (1, 2, 3, 4)],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=ms_wtape_p2,
            in_calt=True,
        )

    builder.add_lookup(1, [builder.single_sub({g: "gl_p2_0" for g in gl_p2_weak})], in_calt=True)

    reset_bio_tr_sub = builder.single_sub({
        **{g: tree_reg_glyph_name(0) for g in gl_lv_all},
        **{tree_reg_glyph_name(k): tree_reg_glyph_name(0) for k in range(1, 64)},
    })
    lv_la_cls = {leaf_vote_glyph_name(d): i + 1 for i, d in enumerate(SCORE_DELTAS_D6)}

    if p["bio_sandwich_enabled"] and p["bio_sandwich_trees"]:
        init_snd_lk = builder.add_lookup(2, [builder.multi_sub({"gl_p2_0": ["gl_p2_0", sandwich_score_glyph_name(32)]})])
        cand_w_list = [word_glyph_name(wid) for wid in sorted(cand_w_ids)]
        builder.add_lookup(
            6,
            [builder.chain3_sub([cand_w_list, [f"gl_p2_{c}"]], [["gl_p2_0"]], [gl_w_all, [f"gl_p2_{c}"]], [(0, init_snd_lk)]) for c in (1, 2, 3, 4)],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=ms_wtape_p2,
            in_calt=True,
        )
        snd_dlks = {
            d: builder.add_lookup(1, [builder.single_sub({sandwich_score_glyph_name(v): sandwich_score_glyph_name(max(0, min(63, v + d))) for v in range(64)})])
            for d in SCORE_DELTAS_D6
        }
        snd_add_st = builder.chain2_sub(
            gl_sndsc_all, {}, {g: 1 for g in gl_sndsc_all}, lv_la_cls,
            {1: [([], [], [i + 1], [(0, snd_dlks[d])]) for i, d in enumerate(SCORE_DELTAS_D6)]},
        )
        for tree in p["bio_sandwich_trees"]:
            splits = tree["splits"][:6]
            num_splits = len(splits)
            leaves = [int(v) for v in tree["leaves"]]
            leaf_map = {}
            for k in range(1 << num_splits):
                dv = max(-4, min(4, leaves[k] if k < len(leaves) else 0))
                if dv != 0:
                    leaf_map[tree_reg_glyph_name(k)] = leaf_vote_glyph_name(dv)
            if not leaf_map:
                continue
            for depth_idx, split_spec in enumerate(splits):
                emit_split(split_spec, set_bit_lks[num_splits - 1 - depth_idx])
            builder.add_lookup(1, [builder.single_sub(leaf_map)], in_calt=True)
            builder.add_lookup(6, [snd_add_st], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_sndsc_lv, in_calt=True)
            builder.add_lookup(1, [reset_bio_tr_sub], in_calt=True)
        snd_thr = p["bio_sandwich_thr"]
        builder.add_lookup(
            1,
            [builder.single_sub({sandwich_score_glyph_name(v): ("gl_snd_ok" if v >= snd_thr else "gl_snd_no") for v in range(64)})],
            in_calt=True,
        )
        promote_o_lks = {c: builder.add_lookup(1, [builder.single_sub({"gl_p2_0": f"gl_p2_{c}"})]) for c in (1, 2, 3, 4)}
        builder.add_lookup(
            6,
            [builder.chain3_sub([[f"gl_p2_{c}"]], [["gl_p2_0"]], [["gl_snd_ok"], [f"gl_p2_{c}"]], [(0, promote_o_lks[c])]) for c in (1, 2, 3, 4)],
            flag=LF_IGNORE_BASE_GLYPHS,
            mark_set_idx=ms_p2_snd,
            in_calt=True,
        )

    init_bio_lk = builder.add_lookup(2, [builder.multi_sub({f"gl_p2_{c}": [f"gl_p2_{c}", bio_score_glyph_name(32)] for c in (1, 2, 3, 4)})])
    builder.add_lookup(
        6,
        [builder.chain3_sub([[f"gl_p2_{c}"]], [[f"gl_p2_{c}"]], [], [(0, init_bio_lk)]) for c in (1, 2, 3, 4)],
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
    for tree in p["bio_trees"]:
        splits = tree["splits"][:6]
        num_splits = len(splits)
        leaves = [int(v) for v in tree["leaves"]]
        leaf_map = {}
        for k in range(1 << num_splits):
            dv = max(-4, min(4, leaves[k] if k < len(leaves) else 0))
            if dv != 0:
                leaf_map[tree_reg_glyph_name(k)] = leaf_vote_glyph_name(dv)
        if not leaf_map:
            continue
        for depth_idx, split_spec in enumerate(splits):
            emit_split(split_spec, set_bit_lks[num_splits - 1 - depth_idx])
        builder.add_lookup(1, [builder.single_sub(leaf_map)], in_calt=True)
        builder.add_lookup(6, [bio_add_st], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_biosc_lv, in_calt=True)
        builder.add_lookup(1, [reset_bio_tr_sub], in_calt=True)

    bio_thr = p["bio_split_thr"]
    builder.add_lookup(1, [builder.single_sub({bio_score_glyph_name(v): ("gl_bio_split" if v >= bio_thr else "gl_bio_cont") for v in range(64)})], in_calt=True)

    p2_to_v_b = {f"gl_p2_{c}": [f"gl_p2_{c}", f"gl_v_B_{c}"] for c in (1, 2, 3, 4)}
    p2_to_v_b["gl_p2_0"] = ["gl_p2_0", "gl_v_O"]
    p2_to_v_i_lks = {c: builder.add_lookup(2, [builder.multi_sub({f"gl_p2_{c}": [f"gl_p2_{c}", f"gl_v_I_{c}"]})]) for c in (1, 2, 3, 4)}
    emit_v_b_lk = builder.add_lookup(2, [builder.multi_sub(p2_to_v_b)])
    builder.add_lookup(
        6,
        [builder.chain3_sub([], [[f"gl_p2_{c}"]], [["gl_bio_cont"]], [(0, p2_to_v_i_lks[c])]) for c in (1, 2, 3, 4)]
        + [builder.chain3_sub([], [gl_p2_all], [], [(0, emit_v_b_lk)])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_p2_bio,
        in_calt=True,
    )

    disable_all_lk = builder.add_lookup(1, [builder.single_sub({g: "gl_v_O" for g in gl_v_active})], in_calt=False)
    cls_disable_lks: List[Tuple[str, int]] = []
    for slot_idx, feat_tag in p["class_disable_features"]:
        c_i = slot_idx + 1
        if 1 <= c_i <= 4:
            lk = builder.add_lookup(
                1,
                [builder.single_sub({f"gl_v_B_{c_i}": "gl_v_O", f"gl_v_I_{c_i}": "gl_v_O"})],
                in_calt=False,
            )
            cls_disable_lks.append((feat_tag, lk))

    cand_chars = list(dict.fromkeys(alpha_all + digit_g + dot_g + amp_g))
    paint_chars = list(dict.fromkeys(cand_chars + hyphen_g + apos_g + space_g))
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

    seed_in = [g for g in cand_chars if any(f"{g}.{fk}" in glyph_map for fk in class_keys)]
    v_la_cls: Dict[str, int] = {}
    for c_i in (1, 2, 3, 4):
        v_la_cls[f"gl_v_B_{c_i}"] = c_i
        v_la_cls[f"gl_v_I_{c_i}"] = c_i
    builder.add_lookup(
        6,
        [builder.chain2_sub(
            seed_in, {}, {g: 1 for g in seed_in}, v_la_cls,
            {1: [([], [], [c_i], [(0, to_fam_lk[class_keys[c_i - 1]])]) for c_i in (1, 2, 3, 4)]},
        )],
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
    builder.add_lookup(2, [builder.multi_sub(lm_emit_map)], in_calt=True)

    lm_to_bm_lk = builder.add_lookup(1, [builder.single_sub({"gl_lm": "gl_bm"})])
    builder.add_lookup(
        6,
        [builder.chain3_sub([], [["gl_lm"]], [[f"gl_v_B_{c}" for c in (1, 2, 3, 4)]], [(0, lm_to_bm_lk)])],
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

    def bridge_single_char(fk: str, ch_g: List[str], w_tok: str) -> None:
        fg = fam_nonspace[fk]
        if not (fg and ch_g):
            return
        ch_f = [f"{g}.{fk}" for g in ch_g if f"{g}.{fk}" in glyph_map]
        builder.add_lookup(
            6,
            [builder.chain3_sub([["gl_lm", "gl_bm"], fg], [ch_g], [[w_tok], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])],
            mark_set_idx=ms_bridge_w,
            in_calt=True,
        )
        if space_g:
            builder.add_lookup(
                6,
                [builder.chain3_sub([["gl_lm", "gl_bm"], fg], [space_g], [["gl_sp_bar"], ch_g, [w_tok], space_g, ["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])],
                mark_set_idx=ms_bridge_w,
                in_calt=True,
            )
            sp_f = [f"{s}.{fk}" for s in space_g if f"{s}.{fk}" in glyph_map]
            builder.add_lookup(
                6,
                [builder.chain3_sub([["gl_sp_bar"], sp_f], [ch_g], [[w_tok], space_g, ["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])],
                mark_set_idx=ms_bridge_w,
                in_calt=True,
            )
            builder.add_lookup(
                6,
                [builder.chain3_sub([[w_tok], ch_f], [space_g], [["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])],
                mark_set_idx=ms_bridge_w,
                in_calt=True,
            )

    def bridge_lc_word(fk: str, word: str) -> None:
        fg = fam_nonspace[fk]
        if not (space_g and fg):
            return
        w_gs = [glyphs_for(ch) for ch in word]
        if any(not gg for gg in w_gs):
            return
        builder.add_lookup(
            6,
            [builder.chain3_sub([["gl_lm", "gl_bm"], fg], [space_g], [["gl_sp_bar"]] + w_gs + [space_g, ["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])],
            mark_set_idx=ms_lm_bm,
            in_calt=True,
        )
        prev_f = [f"{s}.{fk}" for s in space_g if f"{s}.{fk}" in glyph_map]
        for idx, gg in enumerate(w_gs):
            la = w_gs[idx + 1 :] + [space_g, fg]
            builder.add_lookup(6, [builder.chain3_sub([prev_f], [gg], la, [(0, to_fam_lk[fk])])], flag=LF_IGNORE_MARKS, in_calt=True)
            prev_f = [f"{x}.{fk}" for x in gg if f"{x}.{fk}" in glyph_map]
        builder.add_lookup(
            6,
            [builder.chain3_sub([prev_f], [space_g], [["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])],
            mark_set_idx=ms_lm_bm,
            in_calt=True,
        )

    for fk in class_keys:
        bridge_single_char(fk, hyphen_g, w_hyphen)
    bridge_single_char(k1, amp_g, w_amp)

    if space_g:
        for fk in (k1, k2):
            bridge_lc_word(fk, "of")
        if crf["bridge_of_the"]:
            o_g, f_g, t_g, h_g, e_g = glyphs_for("o"), glyphs_for("f"), glyphs_for("t"), glyphs_for("h"), glyphs_for("e")
            for fk in (k1, k2):
                fg = fam_nonspace[fk]
                if not (fg and o_g and f_g and t_g and h_g and e_g):
                    continue
                builder.add_lookup(
                    6,
                    [builder.chain3_sub(
                        [["gl_lm", "gl_bm"], fg],
                        [space_g],
                        [["gl_sp_bar"], o_g, f_g, space_g, ["gl_sp_bar"], t_g, h_g, e_g, space_g, ["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]],
                        [(0, to_fam_lk[fk])],
                    )],
                    mark_set_idx=ms_lm_bm,
                    in_calt=True,
                )
                seq_gs = [o_g, f_g, space_g, t_g, h_g, e_g]
                prev_f = [f"{s}.{fk}" for s in space_g if f"{s}.{fk}" in glyph_map]
                for idx, gg in enumerate(seq_gs):
                    builder.add_lookup(
                        6,
                        [builder.chain3_sub([prev_f], [gg], seq_gs[idx + 1 :] + [space_g, fg], [(0, to_fam_lk[fk])])],
                        flag=LF_IGNORE_MARKS,
                        in_calt=True,
                    )
                    prev_f = [f"{x}.{fk}" for x in gg if f"{x}.{fk}" in glyph_map]
                builder.add_lookup(
                    6,
                    [builder.chain3_sub([prev_f], [space_g], [["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])],
                    mark_set_idx=ms_lm_bm,
                    in_calt=True,
                )
        if crf["bridge_for_org"]:
            bridge_lc_word(k1, "for")
        if crf["bridge_and_org"]:
            bridge_lc_word(k1, "and")
        if crf["bridge_poss_org"] and apos_g and s_lo and fam_nonspace[k1]:
            ofg = fam_nonspace[k1]
            ms_poss = builder.add_mark_set([w_poss])
            builder.add_lookup(
                6,
                [
                    builder.chain3_sub([ofg], [apos_g], [[w_poss], s_lo, space_g, ofg], [(0, to_fam_lk[k1])]),
                    builder.chain3_sub([ofg], [apos_g], [[w_poss], space_g, ofg], [(0, to_fam_lk[k1])]),
                ],
                mark_set_idx=ms_poss,
                in_calt=True,
            )
            ap_org = [f"{g}.{k1}" for g in apos_g if f"{g}.{k1}" in glyph_map]
            s_org = [f"{g}.{k1}" for g in s_lo if f"{g}.{k1}" in glyph_map]
            builder.add_lookup(
                6,
                [builder.chain3_sub([[w_poss], ap_org], [s_lo], [space_g, ofg], [(0, to_fam_lk[k1])])],
                mark_set_idx=ms_poss,
                in_calt=True,
            )
            builder.add_lookup(
                6,
                [
                    builder.chain3_sub([s_org], [space_g], [ofg], [(0, to_fam_lk[k1])]),
                    builder.chain3_sub([[w_poss], ap_org], [space_g], [ofg], [(0, to_fam_lk[k1])]),
                ],
                mark_set_idx=ms_poss,
                in_calt=True,
            )

        de_alpha = [g for g in ascii_lo if g in glyph_map]
        for fk in (k0, k1, k2):
            fg = fam_nonspace[fk]
            if fg and de_alpha:
                for k_len in (2, 3):
                    la_seq = [["gl_sp_bar"], de_alpha, [w_conn_de]] + [de_alpha] * (k_len - 1) + [space_g, ["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]]
                    builder.add_lookup(
                        6,
                        [builder.chain3_sub([["gl_lm", "gl_bm"], fg], [space_g], la_seq, [(0, to_fam_lk[fk])])],
                        mark_set_idx=ms_bridge_w,
                        in_calt=True,
                    )
                sp_f = [f"{s}.{fk}" for s in space_g if f"{s}.{fk}" in glyph_map]
                de_f = [f"{g}.{fk}" for g in de_alpha if f"{g}.{fk}" in glyph_map]
                builder.add_lookup(6, [builder.chain3_sub([sp_f + de_f], [de_alpha], [], [(0, to_fam_lk[fk])])], flag=LF_IGNORE_MARKS, in_calt=True)
                builder.add_lookup(
                    6,
                    [
                        builder.chain3_sub(
                            [de_f] * (k_len - 1) + [[w_conn_de], de_f],
                            [space_g],
                            [["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]],
                            [(0, to_fam_lk[fk])],
                        )
                        for k_len in (2, 3)
                    ],
                    mark_set_idx=ms_bridge_w,
                    in_calt=True,
                )

    if dot_g and space_g:
        for fk in class_keys:
            fg = fam_nonspace[fk]
            if not fg:
                continue
            dot_f = [f"{g}.{fk}" for g in dot_g if f"{g}.{fk}" in glyph_map]
            builder.add_lookup(
                6,
                [builder.chain3_sub([["gl_lm", "gl_bm"], fg], [dot_g], [[w_abbr_dot], space_g, ["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])],
                mark_set_idx=ms_bridge_w,
                in_calt=True,
            )
            builder.add_lookup(
                6,
                [builder.chain3_sub([[w_abbr_dot], dot_f], [space_g], [["gl_sp_bar"], fg, ["gl_lm", "gl_bm"]], [(0, to_fam_lk[fk])])],
                mark_set_idx=ms_bridge_w,
                in_calt=True,
            )

    if dot_g and fam_nonspace[k1]:
        builder.add_lookup(
            6,
            [builder.chain3_sub([["gl_lm", "gl_bm"], fam_nonspace[k1]], [dot_g], [[w_abbr_dot], ["gl_trail_dot"]], [(0, to_fam_lk[k1])])],
            mark_set_idx=ms_bridge_w,
            in_calt=True,
        )

    if fam_nonspace[k3]:
        pf_ns = fam_nonspace[k3]
        pf_sp = [f"{s}.{k3}" for s in space_g if f"{s}.{k3}" in glyph_map]
        pf_hy = [f"{h}.{k3}" for h in hyphen_g if f"{h}.{k3}" in glyph_map]
        nt_tail_chars = ascii_alpha + digit_g
        nt_tail_f = [f"{g}.{k3}" for g in nt_tail_chars if f"{g}.{k3}" in glyph_map]
        ms_nt_3_only = builder.add_mark_set(["gl_nt_2", "gl_nt_3"])
        if space_g:
            builder.add_lookup(
                6,
                [builder.chain3_sub([pf_ns], [space_g], [nt_tail_chars] * k + [["gl_nt_2", "gl_nt_3"]], [(0, to_fam_lk[k3])]) for k in (1, 2, 3, 4, 5, 6)],
                mark_set_idx=ms_nt_3_only,
                in_calt=True,
            )
        if hyphen_g:
            builder.add_lookup(
                6,
                [builder.chain3_sub([pf_ns], [hyphen_g], [nt_tail_chars] * k + [["gl_nt_2", "gl_nt_3"]], [(0, to_fam_lk[k3])]) for k in (1, 2, 3, 4, 5, 6)],
                mark_set_idx=ms_nt_3_only,
                in_calt=True,
            )
        if nt_tail_chars:
            builder.add_lookup(6, [builder.chain3_sub([pf_sp + pf_hy + nt_tail_f], [nt_tail_chars], [], [(0, to_fam_lk[k3])])], flag=LF_IGNORE_MARKS, in_calt=True)
        if space_g and nt_tail_f:
            builder.add_lookup(6, [builder.chain3_sub([nt_tail_f], [space_g], [pf_ns], [(0, to_fam_lk[k3])])], flag=LF_IGNORE_MARKS, in_calt=True)

    if space_g and digit_g and fam_nonspace[k2]:
        lf_sp = [f"{s}.{k2}" for s in space_g if f"{s}.{k2}" in glyph_map]
        lf_dig = [f"{d}.{k2}" for d in digit_g if f"{d}.{k2}" in glyph_map]
        builder.add_lookup(
            6,
            [builder.chain3_sub([loc_head_w_all, fam_nonspace[k2]], [space_g], [digit_g] * k + [["gl_nt_2"]], [(0, to_fam_lk[k2])]) for k in (1, 2, 3)],
            mark_set_idx=ms_loc_head,
            in_calt=True,
        )
        builder.add_lookup(6, [builder.chain3_sub([lf_sp + lf_dig], [digit_g], [], [(0, to_fam_lk[k2])])], flag=LF_IGNORE_MARKS, in_calt=True)

    fam_to_badge = p["fam_to_badge"]
    badge_emit_map: Dict[str, List[str]] = {}
    badge_in_cls: Dict[str, int] = {}
    la_cls_map: Dict[str, int] = {g: 5 for g in badge_glyphs_all}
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
            cls_i: [([], [], [cls_i], []), ([], [], [5], []), ([], [], [], [(0, emit_badge_lk)])]
            for cls_i in range(1, len(present_fks) + 1)
        }
        builder.add_lookup(6, [builder.chain2_sub(list(badge_emit_map.keys()), {}, badge_in_cls, la_cls_map, badge_rules)], flag=LF_IGNORE_MARKS, in_calt=True)

    all_marks = collect_mark_glyph_names(model)
    host_glyphs = [".notdef"] + base_all + latin_all + extra_alpha_g + styled_all + badge_glyphs_all
    emit_trash_cleanup(
        builder,
        all_marks,
        host_glyphs,
        glyph_map,
        "gl_trash",
        single_chunk=NER_SINGLE_SUBST_CHUNK,
        host_chunk=NER_HOST_TRASH_CHUNK,
        fold_passes=NER_TRASH_FOLD_PASSES,
    )

    new_features: List[Tuple[str, List[int]]] = []
    if p["hrec_feat"]:
        new_features.append((p["hrec_feat"], [hrec_lk]))
    if p["disable_feat"]:
        new_features.append((p["disable_feat"], [disable_all_lk]))
    for feat_tag, lk in cls_disable_lks:
        new_features.append((feat_tag, [lk]))
    builder.finalize(new_features)
