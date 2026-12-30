from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from fontTools.otlLib.builder import (
    buildLigatureSubstSubtable,
    buildMultipleSubstSubtable,
    buildSingleSubstSubtable,
)
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables import otTables as ot

LF_IGNORE_BASE_GLYPHS: int = 0x0002
LF_IGNORE_MARKS: int = 0x0008
LF_USE_MARK_FILTERING_SET: int = 0x0010
LF_MARKS_ONLY: int = LF_IGNORE_BASE_GLYPHS | LF_USE_MARK_FILTERING_SET

SINGLE_SUBST_CHUNK: int = 500
MULTIPLE_SUBST_CHUNK: int = 400
HOST_TRASH_CHUNK: int = 200
TRASH_FOLD_PASSES: int = 6


def chunk_single_subst(
    mapping: Dict[str, str],
    chunk_size: int = SINGLE_SUBST_CHUNK,
) -> List[Dict[str, str]]:
    if not mapping:
        return []
    if len(mapping) <= chunk_size:
        return [mapping]
    items = list(mapping.items())
    return [dict(items[i : i + chunk_size]) for i in range(0, len(items), chunk_size)]


def chunk_multiple_subst(
    mapping: Dict[str, Sequence[str]],
    glyph_map: Dict[str, int],
    max_keys: int = MULTIPLE_SUBST_CHUNK,
) -> List[Dict[str, Sequence[str]]]:
    keys = sorted((k for k in mapping if k in glyph_map), key=lambda g: glyph_map[g])
    return [
        {k: mapping[k] for k in keys[i : i + max_keys]}
        for i in range(0, len(keys), max_keys)
    ]


def chunk_ligature_subst(
    ligs: Dict[Tuple[str, ...], str],
    max_first: int = 200,
    glyph_map: Optional[Dict[str, int]] = None,
    max_entries: Optional[int] = None,
) -> List[Dict[Tuple[str, ...], str]]:
    by_first: Dict[str, List[Tuple[Tuple[str, ...], str]]] = defaultdict(list)
    for key, target in ligs.items():
        if glyph_map is not None:
            if target not in glyph_map or not all(g in glyph_map for g in key):
                continue
        by_first[key[0]].append((key, target))
    if glyph_map is not None:
        ordered_first = sorted(by_first.keys(), key=lambda g: glyph_map[g])
    else:
        ordered_first = sorted(by_first.keys())
    chunks: List[Dict[Tuple[str, ...], str]] = []
    current: Dict[Tuple[str, ...], str] = {}
    first_count = 0
    for first_glyph in ordered_first:
        group = by_first[first_glyph]
        hit_first = max_first > 0 and first_count >= max_first
        hit_entries = max_entries is not None and current and len(current) + len(group) > max_entries
        if current and (hit_first or hit_entries):
            chunks.append(current)
            current = {}
            first_count = 0
        for key, target in group:
            current[key] = target
        first_count += 1
    if current:
        chunks.append(current)
    return chunks


class OTLBuilder:
    def __init__(self, font: TTFont, glyph_map: Dict[str, int]) -> None:
        self.font = font
        self.glyph_map = glyph_map
        self.gsub = font["GSUB"].table
        self.lookups: List[ot.Lookup] = self.gsub.LookupList.Lookup
        self.calt_lookups: List[int] = []

        if "GDEF" not in font:
            gdef_tbl = font["GDEF"] = newTable("GDEF")
            gdef_tbl.table = ot.GDEF()
            gdef_tbl.table.Version = 0x00010002
            gdef_tbl.table.GlyphClassDef = None
            gdef_tbl.table.AttachList = None
            gdef_tbl.table.LigCaretList = None
            gdef_tbl.table.MarkAttachClassDef = None
            gdef_tbl.table.MarkGlyphSetsDef = None
        self.gdef = font["GDEF"].table
        if self.gdef.MarkGlyphSetsDef is None:
            msd = ot.MarkGlyphSetsDef()
            msd.MarkSetTableFormat = 1
            msd.Coverage = []
            msd.MarkSetCount = 0
            self.gdef.MarkGlyphSetsDef = msd
        self.gdef.Version = 0x00010002
        self._mark_set_cache: Dict[Tuple[str, ...], int] = {}
        for idx, cov in enumerate(self.gdef.MarkGlyphSetsDef.Coverage):
            key = tuple(self._sort_unique(cov.glyphs))
            self._mark_set_cache.setdefault(key, idx)

    def _sort_unique(self, glyphs: Iterable[str]) -> List[str]:
        unique = {g for g in glyphs if g in self.glyph_map}
        return sorted(unique, key=lambda g: self.glyph_map[g])

    def add_mark_set(self, glyphs: Iterable[str]) -> int:
        sorted_glyphs = tuple(self._sort_unique(glyphs))
        cached = self._mark_set_cache.get(sorted_glyphs)
        if cached is not None:
            return cached
        cov = ot.Coverage()
        cov.glyphs = list(sorted_glyphs)
        msd = self.gdef.MarkGlyphSetsDef
        index = len(msd.Coverage)
        msd.Coverage.append(cov)
        msd.MarkSetCount = len(msd.Coverage)
        self._mark_set_cache[sorted_glyphs] = index
        return index

    def _wrap_extension(self, ext_type: int, subtable: object) -> ot.ExtensionSubst:
        ext = ot.ExtensionSubst()
        ext.Format = 1
        ext.ExtensionLookupType = ext_type
        ext.ExtSubTable = subtable
        return ext

    def add_lookup(
        self,
        ext_type: int,
        subtables: Sequence[object],
        *,
        flag: int = 0,
        mark_set_idx: Optional[int] = None,
        in_calt: bool = False,
    ) -> int:
        lookup = ot.Lookup()
        lookup.LookupType = 7
        lookup.LookupFlag = flag | (LF_USE_MARK_FILTERING_SET if mark_set_idx is not None else 0)
        lookup.SubTable = [self._wrap_extension(ext_type, st) for st in subtables]
        lookup.SubTableCount = len(lookup.SubTable)
        if mark_set_idx is not None:
            lookup.MarkFilteringSet = mark_set_idx
        index = len(self.lookups)
        self.lookups.append(lookup)
        if in_calt:
            self.calt_lookups.append(index)
        return index

    def single_sub(self, mapping: Dict[str, str]) -> ot.SingleSubst:
        clean = {k: v for k, v in mapping.items() if k in self.glyph_map and v in self.glyph_map}
        return buildSingleSubstSubtable(clean)

    def multi_sub(self, mapping: Dict[str, Sequence[str]]) -> ot.MultipleSubst:
        clean: Dict[str, List[str]] = {}
        for k, v in mapping.items():
            if k not in self.glyph_map:
                continue
            seq = [g for g in v if g in self.glyph_map]
            if not seq:
                raise ValueError(f"Forbidden zero-length MultipleSubst for {k!r}")
            clean[k] = seq
        ordered = {k: clean[k] for k in sorted(clean.keys(), key=lambda g: self.glyph_map[g])}
        return buildMultipleSubstSubtable(ordered)

    def lig_sub(self, mapping: Dict[Tuple[str, ...], str]) -> ot.LigatureSubst:
        clean = {
            k: v
            for k, v in mapping.items()
            if v in self.glyph_map and all(g in self.glyph_map for g in k)
        }
        return buildLigatureSubstSubtable(clean)

    def coverage(self, glyphs: Iterable[str]) -> ot.Coverage:
        cov = ot.Coverage()
        cov.glyphs = self._sort_unique(glyphs)
        return cov

    def class_def(self, mapping: Dict[str, int]) -> ot.ClassDef:
        cd = ot.ClassDef()
        cd.classDefs = {g: c for g, c in mapping.items() if c > 0 and g in self.glyph_map}
        return cd

    def chain3_sub(
        self,
        backtrack: Sequence[Iterable[str]],
        inputs: Sequence[Iterable[str]],
        lookahead: Sequence[Iterable[str]],
        records: Sequence[Tuple[int, int]],
    ) -> ot.ChainContextSubst:
        cc = ot.ChainContextSubst()
        cc.Format = 3
        cc.BacktrackCoverage = [self.coverage(g) for g in backtrack]
        cc.BacktrackGlyphCount = len(cc.BacktrackCoverage)
        cc.InputCoverage = [self.coverage(g) for g in inputs]
        cc.InputGlyphCount = len(cc.InputCoverage)
        cc.LookAheadCoverage = [self.coverage(g) for g in lookahead]
        cc.LookAheadGlyphCount = len(cc.LookAheadCoverage)
        subst_records: List[ot.SubstLookupRecord] = []
        for seq_idx, lk_idx in records:
            rec = ot.SubstLookupRecord()
            rec.SequenceIndex = seq_idx
            rec.LookupListIndex = lk_idx
            subst_records.append(rec)
        cc.SubstLookupRecord = subst_records
        cc.SubstCount = len(subst_records)
        return cc

    def chain2_sub(
        self,
        input_cov_glyphs: Iterable[str],
        bt_classes: Dict[str, int],
        in_classes: Dict[str, int],
        la_classes: Dict[str, int],
        rules_by_in_cls: Dict[
            int,
            Sequence[Tuple[Sequence[int], Sequence[int], Sequence[int], Sequence[Tuple[int, int]]]],
        ],
    ) -> ot.ChainContextSubst:
        cc = ot.ChainContextSubst()
        cc.Format = 2
        cc.Coverage = self.coverage(input_cov_glyphs)
        cc.BacktrackClassDef = self.class_def(bt_classes)
        cc.InputClassDef = self.class_def(in_classes)
        cc.LookAheadClassDef = self.class_def(la_classes)
        max_cls = max(rules_by_in_cls.keys()) if rules_by_in_cls else 0
        sets: List[Optional[ot.ChainSubClassSet]] = []
        for cls_id in range(max_cls + 1):
            rule_list = rules_by_in_cls.get(cls_id)
            if not rule_list:
                sets.append(None)
                continue
            scset = ot.ChainSubClassSet()
            rules: List[ot.ChainSubClassRule] = []
            for bt_seq, in_seq, la_seq, recs in rule_list:
                rule = ot.ChainSubClassRule()
                rule.Backtrack = list(bt_seq)
                rule.BacktrackGlyphCount = len(rule.Backtrack)
                rule.Input = list(in_seq)
                rule.InputGlyphCount = len(rule.Input) + 1
                rule.LookAhead = list(la_seq)
                rule.LookAheadGlyphCount = len(rule.LookAhead)
                subst_records: List[ot.SubstLookupRecord] = []
                for seq_idx, lk_idx in recs:
                    sr = ot.SubstLookupRecord()
                    sr.SequenceIndex = seq_idx
                    sr.LookupListIndex = lk_idx
                    subst_records.append(sr)
                rule.SubstLookupRecord = subst_records
                rule.SubstCount = len(subst_records)
                rules.append(rule)
            scset.ChainSubClassRule = rules
            scset.ChainSubClassRuleCount = len(rules)
            sets.append(scset)
        cc.ChainSubClassSet = sets
        cc.ChainSubClassSetCount = len(sets)
        return cc

    def rchain_sub(
        self,
        input_map: Dict[str, str],
        backtrack: Sequence[Iterable[str]] = (),
        lookahead: Sequence[Iterable[str]] = (),
    ) -> ot.ReverseChainSingleSubst:
        clean = {k: v for k, v in input_map.items() if k in self.glyph_map and v in self.glyph_map}
        ordered_keys = sorted(clean.keys(), key=lambda g: self.glyph_map[g])
        rc = ot.ReverseChainSingleSubst()
        rc.Format = 1
        cov = ot.Coverage()
        cov.glyphs = ordered_keys
        rc.Coverage = cov
        rc.BacktrackCoverage = [self.coverage(g) for g in backtrack]
        rc.BacktrackGlyphCount = len(rc.BacktrackCoverage)
        rc.LookAheadCoverage = [self.coverage(g) for g in lookahead]
        rc.LookAheadGlyphCount = len(rc.LookAheadCoverage)
        rc.Substitute = [clean[k] for k in ordered_keys]
        rc.GlyphCount = len(ordered_keys)
        return rc

    def finalize(self, new_features: Sequence[Tuple[str, List[int]]]) -> None:
        self.gsub.LookupList.LookupCount = len(self.lookups)
        for rec in self.gsub.FeatureList.FeatureRecord:
            if rec.FeatureTag == "calt":
                rec.Feature.LookupListIndex.extend(self.calt_lookups)
                rec.Feature.LookupCount = len(rec.Feature.LookupListIndex)
        sort_feature_list_and_remap(self.gsub, sorted(new_features, key=lambda pair: pair[0]))
        self.gsub.Version = 0x00010000


def emit_trash_cleanup(
    builder: OTLBuilder,
    all_marks: Sequence[str],
    host_glyphs: Sequence[str],
    glyph_map: Dict[str, int],
    trash_mark: str,
    *,
    single_chunk: int = SINGLE_SUBST_CHUNK,
    host_chunk: int = HOST_TRASH_CHUNK,
    fold_passes: int = TRASH_FOLD_PASSES,
) -> None:
    ms_trash = builder.add_mark_set([trash_mark])
    trash_map = {m: trash_mark for m in all_marks if m != trash_mark and m in glyph_map}
    trash_chunks = [builder.single_sub(ch) for ch in chunk_single_subst(trash_map, single_chunk)]
    if trash_chunks:
        builder.add_lookup(1, trash_chunks, in_calt=True)

    trash_fold = builder.lig_sub({(trash_mark, trash_mark): trash_mark})
    for _ in range(fold_passes):
        builder.add_lookup(4, [trash_fold], mark_set_idx=ms_trash, in_calt=True)

    ordered_hosts = sorted({g for g in host_glyphs if g in glyph_map}, key=lambda g: glyph_map[g])
    host_subtables = [
        builder.lig_sub({(h, trash_mark): h for h in ordered_hosts[i : i + host_chunk]})
        for i in range(0, len(ordered_hosts), host_chunk)
    ]
    if host_subtables:
        builder.add_lookup(4, host_subtables, mark_set_idx=ms_trash, in_calt=True)


def sort_feature_list_and_remap(
    gsub: ot.GSUB,
    new_features: Sequence[Tuple[str, List[int]]],
    register_in_scripts: Tuple[str, ...] = ("DFLT", "latn"),
) -> None:
    feat_list = gsub.FeatureList
    old_records = list(feat_list.FeatureRecord)
    combined: List[Tuple[int, ot.FeatureRecord]] = [(i, rec) for i, rec in enumerate(old_records)]
    base_new_idx = len(old_records)
    for offset, (tag, lookup_indices) in enumerate(new_features):
        feat = ot.Feature()
        feat.FeatureParams = None
        feat.LookupListIndex = list(lookup_indices)
        feat.LookupCount = len(feat.LookupListIndex)
        rec = ot.FeatureRecord()
        rec.FeatureTag = tag
        rec.Feature = feat
        combined.append((base_new_idx + offset, rec))

    combined.sort(key=lambda pair: (pair[1].FeatureTag, pair[0]))

    old_to_new: Dict[int, int] = {}
    new_feat_indices: List[int] = []
    sorted_records: List[ot.FeatureRecord] = []
    for new_i, (orig_i, rec) in enumerate(combined):
        old_to_new[orig_i] = new_i
        sorted_records.append(rec)
        if orig_i >= base_new_idx:
            new_feat_indices.append(new_i)

    feat_list.FeatureRecord = sorted_records
    feat_list.FeatureCount = len(sorted_records)

    for srec in gsub.ScriptList.ScriptRecord:
        lang_systems: List[Tuple[ot.LangSys, bool]] = []
        if srec.Script.DefaultLangSys is not None:
            lang_systems.append((srec.Script.DefaultLangSys, True))
        for lrec in srec.Script.LangSysRecord:
            lang_systems.append((lrec.LangSys, False))
        for lsys, is_default in lang_systems:
            remapped = {old_to_new[fi] for fi in lsys.FeatureIndex if fi in old_to_new}
            if is_default and srec.ScriptTag in register_in_scripts:
                remapped.update(new_feat_indices)
            lsys.FeatureIndex = sorted(remapped)
            lsys.FeatureCount = len(lsys.FeatureIndex)
