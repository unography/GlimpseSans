from __future__ import annotations

import string
from typing import Dict, List, Optional, Set, Tuple

from fontTools.ttLib import TTFont

from glimpsesans.ot_primitives import (
    LF_IGNORE_BASE_GLYPHS,
    LF_IGNORE_MARKS,
    LF_MARKS_ONLY,
    LF_USE_MARK_FILTERING_SET,
    OTLBuilder,
    chunk_ligature_subst,
    chunk_multiple_subst,
    emit_trash_cleanup,
)
from glimpsesans.spec import LATIN_ALL_NER_CHARS, visual_spec_from_model
from glimpsesans.xor_filter import FP_BITS_HI, FP_MASK_HI, LATIN_ALL_CASE_MAP

MAX_HASH_PASSES: int = 15
PAIR_LIG_CHUNK: int = 3450
PAIR_MAX_FIRST: int = 200
TOURNEY_MAX_FIRST: int = 15
TRASH_FOLD_PASSES: int = 7
MAX_CLASSES: int = 8
TRASH_MARK: str = "cls_trash"
SOFT_BARRIER_CHARS: str = ",;:—–()[]\"“”"
SENT_END_CHARS: str = ".!?"
APOS_CHARS: str = "'’"


def _vote_glyph(class_idx: int, value: int) -> str:
    return f"cls_c{class_idx}_v{value}"


def _sum_glyph(class_idx: int, margin: int) -> str:
    return f"cls_sum_{class_idx}_{margin}"


def _emit_glyph(class_idx: int) -> str:
    return f"cls_emit_{class_idx}"


def _bucket_glyph(index: int) -> str:
    return f"xb_{index:05d}"


def _hash_glyph(hash_idx: int, value: int) -> str:
    return f"cls_h{hash_idx}_{value:03d}"


def _wc_glyph(hash_idx: int, ch: str) -> str:
    return f"cls_wc{hash_idx}_{ch}"


def _extract_params(model: dict) -> dict:
    vspec = visual_spec_from_model(model)
    classes = [str(c) for c in model["classes"]]
    num_out_classes = len(classes)
    if not (1 <= num_out_classes <= MAX_CLASSES):
        raise ValueError(f"Expected 1..{MAX_CLASSES} classes, got {num_out_classes}")
    if len(vspec.families) != num_out_classes or len(vspec.badges) != num_out_classes:
        raise ValueError("Model font classes must match model['classes'] count")

    ux = model["unigram_xor"]
    primes = [int(x) for x in ux["primes"]]
    mults = [int(x) for x in ux["mults"]]
    seeds = [int(x) for x in ux["seeds"]]
    part_sizes = [int(x) for x in ux["partition_sizes"]]
    hi_bits = int(ux["hi_bits"])
    lo_bits = int(ux["lo_bits"])
    num_xor_codes = int(ux["num_classes"])

    clamp_max = max(1, int(model.get("clamp_max", 8)))
    raw_votes = model.get("code_to_vote", {})
    code_to_vote: Dict[int, Tuple[int, int]] = {}
    for k, v in raw_votes.items():
        code_id = int(k)
        if not (1 <= code_id < num_xor_codes):
            continue
        cls_idx = int(v[0])
        weight = max(1, min(clamp_max, int(v[1])))
        if not (0 <= cls_idx < num_out_classes):
            raise ValueError(f"Invalid class index {cls_idx} for code {code_id}")
        code_to_vote[code_id] = (cls_idx, weight)

    raw_thresholds = model.get("class_thresholds")
    if raw_thresholds is None or len(raw_thresholds) != num_out_classes:
        raise ValueError("class_thresholds must have length equal to number of classes")
    class_thresholds = [max(1, int(t)) for t in raw_thresholds]

    raw_neg_map = model.get("negation_map") or {}
    negation_map: Dict[int, Optional[int]] = {}
    for k, v in raw_neg_map.items():
        src_idx = int(k)
        if not (0 <= src_idx < num_out_classes):
            raise ValueError(f"Invalid negation_map source class {src_idx}")
        if v is None:
            negation_map[src_idx] = None
        else:
            tgt_idx = int(v)
            if not (0 <= tgt_idx < num_out_classes):
                raise ValueError(f"Invalid negation_map target class {tgt_idx}")
            negation_map[src_idx] = tgt_idx

    raw_tie = model.get("tie_priority")
    if raw_tie is None:
        tie_priority = list(range(num_out_classes))
    else:
        tie_priority = [int(x) for x in raw_tie]
        if sorted(tie_priority) != list(range(num_out_classes)):
            raise ValueError(f"tie_priority must be a permutation of 0..{num_out_classes - 1}")
    tie_rank = [0] * num_out_classes
    for rank, cls_idx in enumerate(tie_priority):
        tie_rank[cls_idx] = rank

    negators = [str(w).strip().lower() for w in model.get("negators", []) if str(w).strip()]
    return {
        "vspec": vspec,
        "num_out_classes": num_out_classes,
        "class_thresholds": class_thresholds,
        "negation_map": negation_map,
        "tie_rank": tie_rank,
        "primes": primes,
        "mults": mults,
        "seeds": seeds,
        "part_sizes": part_sizes,
        "b_max": max(part_sizes),
        "luts": [
            [int(x) for x in ux["lut1"]],
            [int(x) for x in ux["lut2"]],
            [int(x) for x in ux["lut3"]],
        ],
        "hi_bits": hi_bits,
        "lo_bits": lo_bits,
        "hi_count": 1 << hi_bits,
        "lo_count": 1 << lo_bits,
        "hi_mask": (1 << hi_bits) - 1,
        "lo_mask": (1 << lo_bits) - 1,
        "num_xor_codes": num_xor_codes,
        "code_to_vote": code_to_vote,
        "negators": negators,
        "neg_suffix_nt": bool(model.get("neg_suffix_nt", True)),
        "neg_window": max(0, int(model.get("neg_window", 2))),
        "clamp_max": clamp_max,
        "pool_passes": max(1, int(model.get("pool_passes", 6))),
        "max_hash_passes": max(1, int(model.get("max_hash_passes", MAX_HASH_PASSES))),
    }


def collect_mark_glyph_names(model: dict) -> List[str]:
    p = _extract_params(model)
    num_out = p["num_out_classes"]
    clamp_max = p["clamp_max"]
    thresholds = p["class_thresholds"]
    names: List[str] = [
        "cls_w_s", "cls_wsep",
        "cls_neg", "cls_neg_hit", "cls_nbar", "cls_bar",
        "cls_fail", "cls_lo_ok", "cls_lo_fail",
        TRASH_MARK,
    ]
    for j in range(6):
        names.extend(_hash_glyph(j, r) for r in range(p["primes"][j]))
        names.extend(_wc_glyph(j, c) for c in string.ascii_lowercase)
    names.extend(_bucket_glyph(k) for k in range(p["b_max"]))
    names.extend(f"cls_hi_{i:02d}" for i in range(p["hi_count"]))
    names.extend(f"cls_lo_{i:02d}" for i in range(p["lo_count"]))
    names.extend(f"cls_tag_hi_{t}" for t in range(FP_MASK_HI + 1))
    tag_lo_count = min(p["lo_count"], p["primes"][1])
    names.extend(f"cls_tag_lo_{t:02d}" for t in range(tag_lo_count))
    names.extend(f"cls_cand_{c}" for c in range(p["num_xor_codes"]))
    names.extend(f"cls_code_{c:02d}" for c in range(p["num_xor_codes"]))
    for k in range(num_out):
        names.extend(_vote_glyph(k, v) for v in range(1, clamp_max + 1))
        thr = thresholds[k]
        if thr <= clamp_max:
            names.extend(_sum_glyph(k, m) for m in range(0, clamp_max - thr + 1))
        names.append(_emit_glyph(k))
    seen: Set[str] = set()
    return [g for g in names if not (g in seen or seen.add(g))]


def attach_tables(
    font: TTFont,
    model: dict,
    base_cmap: Optional[Dict[str, str]] = None,
) -> None:
    p = _extract_params(model)
    vspec = p["vspec"]
    num_out = p["num_out_classes"]
    thresholds = p["class_thresholds"]
    tie_rank = p["tie_rank"]
    clamp_max = p["clamp_max"]

    glyph_map = font.getReverseGlyphMap()
    full_cmap = font.getBestCmap() or {}
    if base_cmap is None:
        base_cmap = {chr(cp): gname for cp, gname in full_cmap.items()}
    builder = OTLBuilder(font, glyph_map)

    def glyph_for(ch: str) -> Optional[str]:
        gname = base_cmap.get(ch) or full_cmap.get(ord(ch))
        return gname if gname and gname in glyph_map else None

    def glyphs_for(chars: str) -> List[str]:
        return [gname for ch in chars if (gname := glyph_for(ch)) is not None]

    fold_lower_map: Dict[str, str] = {}
    for cp in sorted(ord(ch) for ch in LATIN_ALL_NER_CHARS):
        gname = full_cmap.get(cp)
        if not gname or gname not in glyph_map:
            continue
        folded = LATIN_ALL_CASE_MAP.get(cp)
        if folded and folded.isascii() and folded.isalpha():
            fold_lower_map[gname] = folded.lower()
    for ch in string.ascii_uppercase + string.ascii_lowercase:
        gname = glyph_for(ch)
        if gname is not None:
            fold_lower_map[gname] = ch.lower()

    word_alpha = list(fold_lower_map.keys())
    apos_g = glyphs_for(APOS_CHARS)
    soft_barrier_g = glyphs_for(SOFT_BARRIER_CHARS)
    sent_end_g = glyphs_for(SENT_END_CHARS)
    base_all = [g for g in base_cmap.values() if g in glyph_map]
    badge_glyphs_all = sorted(g for g in glyph_map if g.startswith("badge_"))

    primes, mults, seeds = p["primes"], p["mults"], p["seeds"]
    hi_count, lo_count = p["hi_count"], p["lo_count"]
    hi_mask, lo_mask = p["hi_mask"], p["lo_mask"]
    lo_bits = p["lo_bits"]
    num_xor_codes = p["num_xor_codes"]

    cls_h_groups = [[_hash_glyph(j, r) for r in range(primes[j])] for j in range(6)]
    cls_wc_groups = [[_wc_glyph(j, c) for c in string.ascii_lowercase] for j in range(6)]
    cls_hi_all = [f"cls_hi_{i:02d}" for i in range(hi_count)]
    cls_lo_all = [f"cls_lo_{i:02d}" for i in range(lo_count)]
    cls_tag_hi_all = [f"cls_tag_hi_{t}" for t in range(FP_MASK_HI + 1)]
    tag_lo_count = min(p["lo_count"], p["primes"][1])
    cls_tag_lo_all = [f"cls_tag_lo_{t:02d}" for t in range(tag_lo_count)]
    cls_cand_all = [f"cls_cand_{c}" for c in range(num_xor_codes)]
    votes_by_class = [[_vote_glyph(k, v) for v in range(1, clamp_max + 1)] for k in range(num_out)]
    all_vote_glyphs = [g for grp in votes_by_class for g in grp]
    sum_by_class: List[List[Tuple[int, str]]] = [
        [(m, _sum_glyph(k, m)) for m in range(0, clamp_max - thresholds[k] + 1)]
        if thresholds[k] <= clamp_max
        else []
        for k in range(num_out)
    ]
    all_sum_entries: List[Tuple[int, int, str]] = [
        (k, m, g) for k in range(num_out) for m, g in sum_by_class[k]
    ]
    all_sum_glyphs = [g for _, _, g in all_sum_entries]
    all_emit_glyphs = [_emit_glyph(k) for k in range(num_out)]

    ms_h_wc = [builder.add_mark_set(cls_h_groups[j] + cls_wc_groups[j] + ["cls_wsep"]) for j in range(6)]
    ms_wc0_taglo = builder.add_mark_set(cls_tag_lo_all + cls_wc_groups[0] + ["cls_wsep"])
    ms_pairs = [builder.add_mark_set(cls_h_groups[2 * i] + cls_h_groups[2 * i + 1] + ["cls_wsep"]) for i in range(3)]
    ms_hi = builder.add_mark_set(cls_hi_all + ["cls_wsep"])
    ms_lo = builder.add_mark_set(cls_lo_all + ["cls_wsep"])
    ms_tag_hi = builder.add_mark_set(cls_tag_hi_all + cls_hi_all + ["cls_wsep"])
    ms_tag_lo = builder.add_mark_set(cls_tag_lo_all + cls_lo_all + ["cls_lo_fail", "cls_wsep"])
    ms_comb = builder.add_mark_set(cls_cand_all + ["cls_fail", "cls_lo_ok", "cls_lo_fail", "cls_wsep"])
    ms_neg_det = builder.add_mark_set(["cls_w_s", "cls_wsep"])
    ms_neg = builder.add_mark_set(["cls_neg", "cls_neg_hit", "cls_wsep", "cls_nbar", "cls_bar"] + all_vote_glyphs)
    ms_by_class = [builder.add_mark_set(votes_by_class[k] + ["cls_bar"]) for k in range(num_out)]
    ms_argmax = builder.add_mark_set(all_sum_glyphs + ["cls_bar"] + all_emit_glyphs)
    ms_emit = builder.add_mark_set(all_emit_glyphs)

    start_map = {
        g: [g, "cls_w_s"] + [_hash_glyph(j, (mults[j] * seeds[j] + (ord(ch) - 96)) % primes[j]) for j in range(6)]
        for g, ch in fold_lower_map.items()
    }
    emit_start_lk = builder.add_lookup(2, [builder.multi_sub(c) for c in chunk_multiple_subst(start_map, glyph_map)])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([word_alpha], [word_alpha], [], []),
            builder.chain3_sub([], [word_alpha], [word_alpha], [(0, emit_start_lk)]),
        ],
        flag=LF_IGNORE_MARKS,
        in_calt=True,
    )

    end_map = {g: [g, "cls_wsep"] for g in word_alpha}
    emit_end_lk = builder.add_lookup(2, [builder.multi_sub(c) for c in chunk_multiple_subst(end_map, glyph_map)])
    builder.add_lookup(
        6,
        [
            builder.chain3_sub([], [word_alpha], [word_alpha], []),
            builder.chain3_sub([word_alpha], [word_alpha], [], [(0, emit_end_lk)]),
        ],
        flag=LF_IGNORE_MARKS,
        in_calt=True,
    )

    cont_map = {
        g: [g] + [_wc_glyph(j, ch) for j in range(6)]
        for g, ch in fold_lower_map.items()
    }
    emit_cont_lk = builder.add_lookup(2, [builder.multi_sub(c) for c in chunk_multiple_subst(cont_map, glyph_map)])
    builder.add_lookup(
        6,
        [builder.chain3_sub([word_alpha], [word_alpha], [], [(0, emit_cont_lk)])],
        flag=LF_IGNORE_MARKS,
        in_calt=True,
    )

    hash_subtables = []
    for j in range(6):
        pj, mj = primes[j], mults[j]
        ligs = {
            (_hash_glyph(j, r), _wc_glyph(j, ch)): _hash_glyph(j, (r * mj + (ord(ch) - 96)) % pj)
            for r in range(pj)
            for ch in string.ascii_lowercase
        }
        chunks = [
            builder.lig_sub(ch)
            for ch in chunk_ligature_subst(ligs, max_first=PAIR_MAX_FIRST, glyph_map=glyph_map, max_entries=PAIR_LIG_CHUNK)
        ]
        hash_subtables.append(chunks)
    for _pass in range(p["max_hash_passes"]):
        for j in range(6):
            builder.add_lookup(4, hash_subtables[j], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_h_wc[j], in_calt=True)

    tag_map: Dict[str, List[str]] = {}
    for r in range(primes[0]):
        tag_map[_hash_glyph(0, r)] = [_hash_glyph(0, r), f"cls_tag_hi_{r & FP_MASK_HI}"]
    for r in range(primes[1]):
        tag_map[_hash_glyph(1, r)] = [_hash_glyph(1, r), f"cls_tag_lo_{r & lo_mask:02d}"]
    builder.add_lookup(2, [builder.multi_sub(c) for c in chunk_multiple_subst(tag_map, glyph_map)], in_calt=True)

    to_lo_fail_lk = builder.add_lookup(1, [builder.single_sub({g: "cls_lo_fail" for g in cls_tag_lo_all})])
    builder.add_lookup(
        6,
        [builder.chain3_sub([], [cls_tag_lo_all], [cls_wc_groups[0]], [(0, to_lo_fail_lk)])],
        flag=LF_IGNORE_BASE_GLYPHS,
        mark_set_idx=ms_wc0_taglo,
        in_calt=True,
    )

    for part in range(3):
        p_even, p_odd = primes[2 * part], primes[2 * part + 1]
        pair_ligs = {
            (_hash_glyph(2 * part, a), _hash_glyph(2 * part + 1, b)): _bucket_glyph(a * p_odd + b)
            for a in range(p_even)
            for b in range(p_odd)
        }
        pair_chunks = [
            builder.lig_sub(ch)
            for ch in chunk_ligature_subst(pair_ligs, max_first=PAIR_MAX_FIRST, glyph_map=glyph_map, max_entries=PAIR_LIG_CHUNK)
        ]
        builder.add_lookup(4, pair_chunks, flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_pairs[part], in_calt=True)

        lut = p["luts"][part]
        lut_map = {
            _bucket_glyph(k): [f"cls_hi_{(lut[k] >> lo_bits) & hi_mask:02d}", f"cls_lo_{lut[k] & lo_mask:02d}"]
            for k in range(p["part_sizes"][part])
        }
        lut_chunks = [builder.multi_sub(ch) for ch in chunk_multiple_subst(lut_map, glyph_map)]
        builder.add_lookup(2, lut_chunks, in_calt=True)

    hi_xor_ligs = {
        (f"cls_hi_{a:02d}", f"cls_hi_{b:02d}"): f"cls_hi_{a ^ b:02d}"
        for a in range(hi_count)
        for b in range(hi_count)
    }
    hi_xor_chunks = [
        builder.lig_sub(ch)
        for ch in chunk_ligature_subst(hi_xor_ligs, max_first=PAIR_MAX_FIRST, glyph_map=glyph_map, max_entries=PAIR_LIG_CHUNK)
    ]
    lo_xor_ligs = {
        (f"cls_lo_{a:02d}", f"cls_lo_{b:02d}"): f"cls_lo_{a ^ b:02d}"
        for a in range(lo_count)
        for b in range(lo_count)
    }
    lo_xor_chunks = [
        builder.lig_sub(ch)
        for ch in chunk_ligature_subst(lo_xor_ligs, max_first=PAIR_MAX_FIRST, glyph_map=glyph_map, max_entries=PAIR_LIG_CHUNK)
    ]
    for _ in range(2):
        builder.add_lookup(4, hi_xor_chunks, flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_hi, in_calt=True)
    for _ in range(2):
        builder.add_lookup(4, lo_xor_chunks, flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_lo, in_calt=True)

    tag_hi_ligs = {
        (f"cls_hi_{v:02d}", f"cls_tag_hi_{t}"): (
            f"cls_cand_{(v >> FP_BITS_HI) & (num_xor_codes - 1)}" if (v & FP_MASK_HI) == t else "cls_fail"
        )
        for t in range(FP_MASK_HI + 1)
        for v in range(hi_count)
    }
    builder.add_lookup(4, [builder.lig_sub(tag_hi_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_tag_hi, in_calt=True)

    tag_lo_ligs = {
        (f"cls_lo_{v:02d}", f"cls_tag_lo_{t:02d}"): ("cls_lo_ok" if v == t else "cls_lo_fail")
        for t in range(tag_lo_count)
        for v in range(lo_count)
    }
    builder.add_lookup(4, [builder.lig_sub(tag_lo_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_tag_lo, in_calt=True)

    comb_ligs: Dict[Tuple[str, ...], str] = {}
    for cid in range(num_xor_codes):
        comb_ligs[(f"cls_cand_{cid}", "cls_lo_ok")] = f"cls_code_{cid:02d}"
        comb_ligs[(f"cls_cand_{cid}", "cls_lo_fail")] = "cls_code_00"
    comb_ligs[("cls_fail", "cls_lo_ok")] = "cls_code_00"
    comb_ligs[("cls_fail", "cls_lo_fail")] = "cls_code_00"
    builder.add_lookup(4, [builder.lig_sub(comb_ligs)], flag=LF_IGNORE_BASE_GLYPHS, mark_set_idx=ms_comb, in_calt=True)

    code_to_glyph = {
        f"cls_code_{cid:02d}": _vote_glyph(cls_idx, weight)
        for cid, (cls_idx, weight) in p["code_to_vote"].items()
    }
    if code_to_glyph:
        builder.add_lookup(1, [builder.single_sub(code_to_glyph)], in_calt=True)

    char_to_glyphs: Dict[str, List[str]] = {}
    for gname, ch in fold_lower_map.items():
        char_to_glyphs.setdefault(ch, []).append(gname)

    neg_rules = []
    emit_neg_on_wsep_lk = builder.add_lookup(2, [builder.multi_sub({"cls_wsep": ["cls_wsep", "cls_neg"]})])
    for word in sorted(set(p["negators"]), key=lambda w: (-len(w), w)):
        if len(word) < 2 or not (word.isascii() and word.isalpha()):
            continue
        letter_sets = [char_to_glyphs.get(ch, []) for ch in word]
        if any(not gs for gs in letter_sets):
            continue
        bt = list(reversed(letter_sets[1:])) + [["cls_w_s"], letter_sets[0]]
        neg_rules.append(builder.chain3_sub(bt, [["cls_wsep"]], [], [(0, emit_neg_on_wsep_lk)]))
    if neg_rules:
        builder.add_lookup(
            6,
            neg_rules,
            flag=LF_USE_MARK_FILTERING_SET,
            mark_set_idx=ms_neg_det,
            in_calt=True,
        )
        if all_vote_glyphs:
            vote_to_trash_lk = builder.add_lookup(1, [builder.single_sub({g: TRASH_MARK for g in all_vote_glyphs})])
            builder.add_lookup(
                6,
                [builder.chain3_sub([], [all_vote_glyphs], [["cls_wsep"], ["cls_neg"]], [(0, vote_to_trash_lk)])],
                flag=LF_MARKS_ONLY,
                mark_set_idx=ms_neg,
                in_calt=True,
            )

    if p["neg_suffix_nt"] and apos_g:
        n_g = glyphs_for("nN")
        t_g = glyphs_for("tT")
        if n_g and t_g:
            emit_apos_neg_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "cls_neg"] for g in apos_g})])
            builder.add_lookup(
                6,
                [
                    builder.chain3_sub([n_g], [apos_g], [t_g, word_alpha], []),
                    builder.chain3_sub([n_g], [apos_g], [t_g], [(0, emit_apos_neg_lk)]),
                ],
                flag=LF_IGNORE_MARKS,
                in_calt=True,
            )

    if soft_barrier_g:
        emit_soft_nbar_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "cls_nbar"] for g in soft_barrier_g})])
        builder.add_lookup(
            6,
            [builder.chain3_sub([], [soft_barrier_g], [], [(0, emit_soft_nbar_lk)])],
            flag=LF_IGNORE_MARKS,
            in_calt=True,
        )

    if sent_end_g:
        emit_end_nbar_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "cls_nbar"] for g in sent_end_g})])
        emit_end_bar_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, "cls_nbar", "cls_bar"] for g in sent_end_g})])
        builder.add_lookup(
            6,
            [
                builder.chain3_sub([], [sent_end_g], [sent_end_g], [(0, emit_end_nbar_lk)]),
                builder.chain3_sub([], [sent_end_g], [], [(0, emit_end_bar_lk)]),
            ],
            flag=LF_IGNORE_MARKS,
            in_calt=True,
        )

    neg_sub_map: Dict[str, str] = {}
    for src_idx, tgt in p["negation_map"].items():
        for w in range(1, clamp_max + 1):
            src_g = _vote_glyph(src_idx, w)
            neg_sub_map[src_g] = "cls_neg_hit" if tgt is None else _vote_glyph(tgt, w)
    if neg_sub_map:
        affected_votes = list(neg_sub_map.keys())
        neg_subst_lk = builder.add_lookup(1, [builder.single_sub(neg_sub_map)])
        neg_scope_rules = [
            builder.chain3_sub([["cls_wsep"]] * w + [["cls_neg"]], [affected_votes], [], [(0, neg_subst_lk)])
            for w in range(p["neg_window"] + 1)
        ]
        builder.add_lookup(6, neg_scope_rules, flag=LF_MARKS_ONLY, mark_set_idx=ms_neg, in_calt=True)

    for k in range(num_out):
        pool_ligs = {
            (_vote_glyph(k, a), _vote_glyph(k, b)): _vote_glyph(k, min(clamp_max, a + b))
            for a in range(1, clamp_max + 1)
            for b in range(1, clamp_max + 1)
        }
        pool_subtables = [
            builder.lig_sub(ch)
            for ch in chunk_ligature_subst(pool_ligs, max_first=PAIR_MAX_FIRST, glyph_map=glyph_map, max_entries=PAIR_LIG_CHUNK)
        ]
        for _ in range(p["pool_passes"]):
            builder.add_lookup(4, pool_subtables, flag=LF_MARKS_ONLY, mark_set_idx=ms_by_class[k], in_calt=True)

    for k in range(num_out):
        thr = thresholds[k]
        if thr > clamp_max:
            continue
        gather_rules = []
        for v in range(thr, clamp_max + 1):
            margin = v - thr
            emit_sum_lk = builder.add_lookup(2, [builder.multi_sub({"cls_bar": [_sum_glyph(k, margin), "cls_bar"]})])
            gather_rules.append(builder.chain3_sub([[_vote_glyph(k, v)]], [["cls_bar"]], [], [(0, emit_sum_lk)]))
        if gather_rules:
            builder.add_lookup(6, gather_rules, flag=LF_MARKS_ONLY, mark_set_idx=ms_by_class[k], in_calt=True)

    if all_sum_entries:
        tourney_ligs: Dict[Tuple[str, ...], str] = {}
        for k1, m1, g1 in all_sum_entries:
            score1 = (m1, -tie_rank[k1])
            for k2, m2, g2 in all_sum_entries:
                score2 = (m2, -tie_rank[k2])
                tourney_ligs[(g1, g2)] = g1 if score1 >= score2 else g2
        tourney_subtables = [
            builder.lig_sub(ch)
            for ch in chunk_ligature_subst(tourney_ligs, max_first=TOURNEY_MAX_FIRST, glyph_map=glyph_map, max_entries=PAIR_LIG_CHUNK)
        ]
        tourney_passes = max(1, (num_out - 1).bit_length())
        for _ in range(tourney_passes):
            builder.add_lookup(4, tourney_subtables, flag=LF_MARKS_ONLY, mark_set_idx=ms_argmax, in_calt=True)

    classify_rules = []
    for k in range(num_out):
        sum_gs = [g for _, g in sum_by_class[k]]
        if not sum_gs:
            continue
        bar_to_emit_lk = builder.add_lookup(1, [builder.single_sub({"cls_bar": _emit_glyph(k)})])
        classify_rules.append(builder.chain3_sub([sum_gs], [["cls_bar"]], [], [(0, bar_to_emit_lk)]))
    if classify_rules:
        builder.add_lookup(6, classify_rules, flag=LF_MARKS_ONLY, mark_set_idx=ms_argmax, in_calt=True)

    disable_lk = builder.add_lookup(
        1,
        [builder.single_sub({_emit_glyph(k): TRASH_MARK for k in range(num_out)})],
        in_calt=False,
    )
    cls_disable_lks: List[Tuple[str, int]] = []
    for slot_idx, feat_tag in vspec.class_disable_features:
        if 0 <= slot_idx < num_out:
            lk = builder.add_lookup(
                1,
                [builder.single_sub({_emit_glyph(slot_idx): TRASH_MARK})],
                in_calt=False,
            )
            cls_disable_lks.append((feat_tag, lk))

    fam_to_idx = {fam.key: idx for idx, fam in enumerate(vspec.families)}
    badge_rules = []
    for badge in vspec.badges:
        cls_idx = fam_to_idx[badge.family]
        if sent_end_g and badge.glyph_name in glyph_map:
            emit_badge_lk = builder.add_lookup(2, [builder.multi_sub({g: [g, badge.glyph_name] for g in sent_end_g})])
            badge_rules.append(builder.chain3_sub([], [sent_end_g], [[_emit_glyph(cls_idx)]], [(0, emit_badge_lk)]))
    if badge_rules:
        builder.add_lookup(
            6,
            badge_rules,
            flag=LF_USE_MARK_FILTERING_SET,
            mark_set_idx=ms_emit,
            in_calt=True,
        )

    all_marks = collect_mark_glyph_names(model)
    host_glyphs = [".notdef"] + base_all + word_alpha + badge_glyphs_all
    emit_trash_cleanup(builder, all_marks, host_glyphs, glyph_map, TRASH_MARK, fold_passes=TRASH_FOLD_PASSES)

    new_features: List[Tuple[str, List[int]]] = []
    if vspec.disable_feature:
        new_features.append((vspec.disable_feature, [disable_lk]))
    for feat_tag, lk in cls_disable_lks:
        new_features.append((feat_tag, [lk]))
    builder.finalize(new_features)
