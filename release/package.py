from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any, List, Optional

from fontTools.ttLib import TTFont

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from glimpsesans import spec
from glimpsesans.spec import discover_models, load_model

DEFAULT_MODELS_DIR = REPO_ROOT / "model"
MAX_GLYPHS = 65535
MAX_EXT_SUBTABLES = 8191
EXPECTED_LATIN_COUNT = 179
EXPECTED_CURLY_QUOTES = "\u2018\u2019\u201c\u201d"
FORBIDDEN_VARIABLE_TABLES = ("fvar", "gvar", "HVAR", "STAT")
HARFBUZZ_RESERVED_GID_START = 0x7F00
HARFBUZZ_RESERVED_GID_END = 0x7FFF
PACKAGED_SUFFIXES = (".ttf", ".woff2", ".css")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_font_invariants(
    ttf_path: Path,
    woff2_path: Path,
    vspec: Any,
) -> List[str]:
    errors: List[str] = []
    if not ttf_path.exists():
        errors.append(f"Missing {ttf_path}")
    if not woff2_path.exists():
        errors.append(f"Missing {woff2_path}")
    if errors:
        return errors

    expected_features = list(vspec.expected_features)
    expected_cpal = vspec.cpal_entry_count
    expected_palettes = 2 + len(vspec.extra_palettes)
    expected_version = spec.FONT_VERSION

    font = TTFont(str(ttf_path))
    woff2_font: Optional[TTFont] = None
    try:
        woff2_font = TTFont(str(woff2_path))
        ttf_order = font.getGlyphOrder()
        woff2_order = woff2_font.getGlyphOrder()
        if len(woff2_order) != len(ttf_order):
            errors.append(
                f"WOFF2 glyph count mismatch: ttf={len(ttf_order)}, woff2={len(woff2_order)}"
            )
        if font["maxp"].numGlyphs != woff2_font["maxp"].numGlyphs:
            errors.append(
                f"WOFF2 maxp.numGlyphs mismatch: ttf={font['maxp'].numGlyphs}, woff2={woff2_font['maxp'].numGlyphs}"
            )
        if woff2_font["post"].formatType == 2.0 and woff2_order != ttf_order:
            errors.append("WOFF2 post 2.0 glyph order mismatch against TTF")
        ttf_cmap_gids = {cp: font.getGlyphID(g) for cp, g in font.getBestCmap().items()}
        woff2_cmap_gids = {cp: woff2_font.getGlyphID(g) for cp, g in woff2_font.getBestCmap().items()}
        if woff2_cmap_gids != ttf_cmap_gids:
            errors.append("WOFF2 cmap codepoint-to-GID mapping differs from TTF")
        if "GSUB" in woff2_font:
            w2_tags = [rec.FeatureTag for rec in woff2_font["GSUB"].table.FeatureList.FeatureRecord]
            if w2_tags != expected_features or w2_tags != sorted(w2_tags):
                errors.append(
                    f"Unexpected WOFF2 GSUB features: {w2_tags} (expected {expected_features})"
                )
        else:
            errors.append("Missing GSUB table in WOFF2")
        if "CPAL" in woff2_font:
            if woff2_font["CPAL"].numPaletteEntries != expected_cpal:
                errors.append(
                    f"Expected {expected_cpal} WOFF2 CPAL entries, got {woff2_font['CPAL'].numPaletteEntries}"
                )
            if len(woff2_font["CPAL"].palettes) != expected_palettes:
                errors.append(
                    f"Expected {expected_palettes} WOFF2 CPAL palettes, got {len(woff2_font['CPAL'].palettes)}"
                )
        else:
            errors.append("Missing CPAL table in WOFF2")

        for tag in FORBIDDEN_VARIABLE_TABLES:
            if tag in font:
                errors.append(f"Unexpected variable font table in TTF: {tag}")
            if tag in woff2_font:
                errors.append(f"Unexpected variable font table in WOFF2: {tag}")

        name_table = font["name"]
        if name_table.getDebugName(1) != vspec.font_name:
            errors.append(
                f"Unexpected family name: {name_table.getDebugName(1)!r} (expected {vspec.font_name!r})"
            )
        expected_ps = f"{vspec.ps_name}-Regular"
        if name_table.getDebugName(6) != expected_ps:
            errors.append(
                f"Unexpected PS name: {name_table.getDebugName(6)!r} (expected {expected_ps!r})"
            )
        version_str = name_table.getDebugName(5) or ""
        if expected_version not in version_str:
            errors.append(
                f"Expected version {expected_version!r} in nameID 5, got {version_str!r}"
            )
        license_str = name_table.getDebugName(13) or ""
        if "SIL Open Font License" not in license_str or "1.1" not in license_str:
            errors.append(f"Missing SIL OFL 1.1 notice in nameID 13: {license_str!r}")

        glyph_count = len(ttf_order)
        maxp_glyphs = font["maxp"].numGlyphs if "maxp" in font else glyph_count
        if maxp_glyphs > MAX_GLYPHS or glyph_count > MAX_GLYPHS:
            errors.append(f"Glyph count exceeds {MAX_GLYPHS}: maxp={maxp_glyphs}, order={glyph_count}")

        if "GDEF" not in font:
            errors.append("Missing GDEF table")
        else:
            gdef_table = font["GDEF"].table
            glyph_class_def = getattr(gdef_table, "GlyphClassDef", None)
            class_defs = getattr(glyph_class_def, "classDefs", None)
            if not class_defs:
                errors.append("Missing GDEF GlyphClassDef")
            else:
                unclassified = [g for g in ttf_order if class_defs.get(g, 0) == 0]
                if unclassified:
                    errors.append(
                        f"Found {len(unclassified)} GDEF Class 0 unclassified glyphs: {unclassified[:6]}"
                    )
                ligature_glyphs = [g for g, cls in class_defs.items() if cls == 2]
                if ligature_glyphs:
                    errors.append(
                        f"Found {len(ligature_glyphs)} GDEF Class 2 ligature glyphs: {ligature_glyphs[:6]}"
                    )

        if "GSUB" not in font:
            errors.append("Missing GSUB table")
        else:
            gsub = font["GSUB"].table
            feat_tags = [rec.FeatureTag for rec in gsub.FeatureList.FeatureRecord]
            if feat_tags != expected_features or feat_tags != sorted(feat_tags):
                errors.append(f"Expected GSUB features {expected_features}, got {feat_tags}")

            ext_subtables = 0
            empty_mult = 0
            for lookup in gsub.LookupList.Lookup:
                if lookup.LookupType == 7:
                    ext_subtables += len(lookup.SubTable)
                for st in lookup.SubTable:
                    sub = st.ExtSubTable if lookup.LookupType == 7 else st
                    ltype = st.ExtensionLookupType if lookup.LookupType == 7 else lookup.LookupType
                    if ltype == 2:
                        for seq in sub.mapping.values():
                            if not seq:
                                empty_mult += 1
            if ext_subtables >= MAX_EXT_SUBTABLES:
                errors.append(f"ExtensionSubst subtable count {ext_subtables} >= {MAX_EXT_SUBTABLES}")
            if empty_mult > 0:
                errors.append(f"Found {empty_mult} empty MultipleSubst sequences")

        bad_xb = [
            (gid, gname)
            for gid, gname in enumerate(ttf_order)
            if HARFBUZZ_RESERVED_GID_START <= gid <= HARFBUZZ_RESERVED_GID_END
            and not gname.startswith("xb_")
        ]
        if bad_xb:
            errors.append(f"Non-xb_ glyphs in GID 0x7F00..0x7FFF: {bad_xb[:6]}")

        best_cmap = font.getBestCmap()
        latin_chars = spec.LATIN_ALL_NER_CHARS
        if len(latin_chars) != EXPECTED_LATIN_COUNT:
            errors.append(f"Expected {EXPECTED_LATIN_COUNT} Latin chars, got {len(latin_chars)}")
        missing_latin = [ch for ch in latin_chars if ord(ch) not in best_cmap]
        if missing_latin:
            errors.append(f"Missing Latin codepoints in cmap: {len(missing_latin)}")
        missing_quotes = [ch for ch in EXPECTED_CURLY_QUOTES if ord(ch) not in best_cmap]
        if missing_quotes:
            errors.append(
                f"Missing curly quote codepoints in cmap: {[hex(ord(c)) for c in missing_quotes]}"
            )

        if "CPAL" not in font:
            errors.append("Missing CPAL table")
        else:
            entries = font["CPAL"].numPaletteEntries
            if entries != expected_cpal:
                errors.append(f"Expected {expected_cpal} CPAL entries, got {entries}")
            pal_count = len(font["CPAL"].palettes)
            if pal_count != expected_palettes:
                errors.append(f"Expected {expected_palettes} CPAL palettes, got {pal_count}")

        if vspec.style_redact_chars:
            hmtx_metrics = font["hmtx"].metrics
            rdct_suffixes = tuple(f".rdct_{fam.key}" for fam in vspec.families)
            rdct_count = 0
            for gname in ttf_order:
                for sfx in rdct_suffixes:
                    if gname.endswith(sfx):
                        rdct_count += 1
                        base_g = gname[: -len(sfx)]
                        if base_g not in hmtx_metrics:
                            errors.append(f"Redaction glyph {gname!r} missing base glyph {base_g!r} in hmtx")
                        elif hmtx_metrics[gname][0] != hmtx_metrics[base_g][0]:
                            errors.append(
                                f"Zero-reflow violation for {gname!r}: adv={hmtx_metrics[gname][0]} != base {base_g!r} adv={hmtx_metrics[base_g][0]}"
                            )
                        break
            if rdct_count == 0:
                errors.append("style_redact_chars is True but no .rdct_* glyphs were found")
    except Exception as exc:
        errors.append(f"Failed reading font artifact: {exc}")
    finally:
        font.close()
        if woff2_font is not None:
            woff2_font.close()

    return errors


def build_embed_css(vspec: Any) -> str:
    blocks = [
        "@font-face {\n"
        f'  font-family: "{vspec.font_name}";\n'
        f'  src: url("./{vspec.ps_name}.woff2") format("woff2"),\n'
        f'       url("./{vspec.ps_name}.ttf") format("truetype");\n'
        "  font-weight: 400;\n"
        "  font-style: normal;\n"
        "  font-display: swap;\n"
        "}",
        f"@font-palette-values {vspec.palette_prefix}-light {{\n"
        f'  font-family: "{vspec.font_name}";\n'
        "  base-palette: 0;\n"
        "}",
        f"@font-palette-values {vspec.palette_prefix}-dark {{\n"
        f'  font-family: "{vspec.font_name}";\n'
        "  base-palette: 1;\n"
        "}",
    ]
    for idx, (slug, _, _) in enumerate(vspec.extra_palettes):
        blocks.append(
            f"@font-palette-values {vspec.palette_prefix}-{slug} {{\n"
            f'  font-family: "{vspec.font_name}";\n'
            f"  base-palette: {2 + idx};\n"
            "}"
        )
    return "\n\n".join(blocks) + "\n"


def package_release(
    model_path: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Path:
    target_dir = out_dir.resolve() if out_dir is not None else spec.DIST_DIR.resolve()
    model_paths = (
        [model_path.resolve()]
        if model_path is not None
        else discover_models((models_dir or DEFAULT_MODELS_DIR).resolve())
    )

    for current_model in model_paths:
        model = load_model(current_model)
        vspec = spec.visual_spec_from_model(model)
        ttf_path = target_dir / f"{vspec.ps_name}.ttf"
        woff2_path = target_dir / f"{vspec.ps_name}.woff2"

        errors = verify_font_invariants(ttf_path, woff2_path, vspec)
        if errors:
            raise RuntimeError(
                f"SFNT verification failed for [{vspec.ps_name}]:\n- " + "\n- ".join(errors)
            )

        if vspec.embed_css:
            embed_css_path = target_dir / vspec.embed_css
            embed_css_path.write_text(build_embed_css(vspec), encoding="utf-8")

    artifacts = sorted(
        (p for p in target_dir.iterdir() if p.is_file() and p.suffix in PACKAGED_SUFFIXES),
        key=lambda p: p.name,
    )
    checksum_lines = [f"{sha256_file(p)}  {p.name}" for p in artifacts]
    sums_path = target_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    print(f"Verified and packaged {len(artifacts)} artifacts into {target_dir}")
    for line in checksum_lines:
        print(f"  {line}")
    return sums_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="package")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--out-dir", type=Path, default=spec.DIST_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    package_release(
        model_path=args.model,
        models_dir=args.models_dir,
        out_dir=args.out_dir,
    )
