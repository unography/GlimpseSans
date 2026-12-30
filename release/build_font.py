from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from fontTools.ttLib import TTFont

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from glimpsesans import glyphs, spec
from glimpsesans.spec import discover_models, load_model

DEFAULT_MODELS_DIR = REPO_ROOT / "model"
DEMO_DIR = REPO_ROOT / "demo"
DEMO_TEMPLATE_PATH = DEMO_DIR / "template.html"
DEMO_OUTPUT_PATH = DEMO_DIR / "index.html"
WOFF2_MATERIALIZE_TABLES = ("head", "maxp", "hhea", "hmtx", "loca", "glyf", "post")


def _legend_entries(vspec: spec.FontVisualSpec) -> List[Dict[str, str]]:
    family_by_key = {family.key: family for family in vspec.families}
    entries: List[Dict[str, str]] = []
    for badge in vspec.badges:
        r, g, b, _ = family_by_key[badge.family].light[1]
        entries.append({"label": badge.label, "color": f"rgb({r},{g},{b})"})
    return entries


def _font_face_css(vspec: spec.FontVisualSpec, woff2_b64: str) -> str:
    blocks = [
        (
            f'@font-face {{\n'
            f'      font-family: "{vspec.font_name}";\n'
            f'      src: url("data:font/woff2;base64,{woff2_b64}") format("woff2");\n'
            f'      font-weight: 400;\n'
            f'      font-style: normal;\n'
            f'      font-display: block;\n'
            f'    }}'
        ),
        (
            f'@font-palette-values {vspec.palette_prefix}-light {{\n'
            f'      font-family: "{vspec.font_name}";\n'
            f'      base-palette: 0;\n'
            f'    }}'
        ),
    ]
    for idx, (slug, _, _) in enumerate(vspec.extra_palettes):
        blocks.append(
            f'@font-palette-values {vspec.palette_prefix}-{slug} {{\n'
            f'      font-family: "{vspec.font_name}";\n'
            f'      base-palette: {2 + idx};\n'
            f'    }}'
        )
    return "\n\n    ".join(blocks)


def render_unified_demo(
    models_dir: Path,
    out_dir: Path,
    extra_models: Sequence[Path] = (),
) -> Path:
    resolved_out = out_dir.resolve()
    seen_paths = set()
    seen_ps_names = set()
    specs_and_files: List[Tuple[spec.FontVisualSpec, Path]] = []
    for raw_path in (*extra_models, *discover_models(models_dir.resolve())):
        model_path = raw_path.resolve()
        if model_path in seen_paths or not model_path.is_file():
            continue
        seen_paths.add(model_path)
        vspec = spec.visual_spec_from_model(load_model(model_path))
        if vspec.ps_name in seen_ps_names:
            continue
        woff2_path = resolved_out / f"{vspec.ps_name}.woff2"
        if woff2_path.is_file():
            seen_ps_names.add(vspec.ps_name)
            specs_and_files.append((vspec, woff2_path))

    specs_and_files.sort(key=lambda item: (len(item[0].ps_name), item[0].ps_name))
    font_css_blocks: List[str] = []
    models_payload: List[Dict[str, object]] = []
    for vspec, woff2_path in specs_and_files:
        woff2_bytes = woff2_path.read_bytes()
        b64 = base64.b64encode(woff2_bytes).decode("ascii")
        font_css_blocks.append(_font_face_css(vspec, b64))
        models_payload.append(
            {
                "id": vspec.ps_name,
                "fontFamily": vspec.font_name,
                "palette": f"{vspec.palette_prefix}-light",
                "legend": _legend_entries(vspec),
                "redactFeature": vspec.redact_feature,
                "hideBadgesFeature": vspec.hide_badges_feature,
                "redactPalette": (
                    f"{vspec.palette_prefix}-{vspec.extra_palettes[0][0]}"
                    if vspec.extra_palettes
                    else ""
                ),
            }
        )

    template_html = DEMO_TEMPLATE_PATH.read_text(encoding="utf-8")
    demo_html = (
        template_html.replace("__FONT_FACES_CSS__", "\n\n    ".join(font_css_blocks))
        .replace("__MODELS_JSON__", json.dumps(models_payload, ensure_ascii=False))
    )
    DEMO_OUTPUT_PATH.write_text(demo_html, encoding="utf-8")
    return DEMO_OUTPUT_PATH


def build_from_model(
    model_path: Path,
    out_dir: Path,
) -> Path:
    t0 = time.perf_counter()
    resolved_model = model_path.resolve()
    if not resolved_model.is_file():
        raise FileNotFoundError(f"Model file not found: {resolved_model}")

    resolved_out = out_dir.resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Loading model {resolved_model.name}...")
    model = load_model(resolved_model)
    vspec = spec.visual_spec_from_model(model)
    ctx = spec.FontContext()

    print(
        f"[2/3] [{vspec.ps_name}] Compiling glyphs, COLRv0/CPAL tables, and OpenType lookups..."
    )
    font = glyphs.build_font(ctx, model)

    ttf_path = resolved_out / f"{vspec.ps_name}.ttf"
    woff2_path = resolved_out / f"{vspec.ps_name}.woff2"
    print(f"[3/3] [{vspec.ps_name}] Saving {ttf_path.name} and {woff2_path.name}...")
    font.flavor = None
    font["post"].formatType = 2.0
    font.save(str(ttf_path))

    n_glyphs = len(font.getGlyphOrder())
    n_lookups = len(font["GSUB"].table.LookupList.Lookup) if "GSUB" in font else 0
    font.close()

    woff2_font = TTFont(str(ttf_path), lazy=True)
    try:
        for table_tag in WOFF2_MATERIALIZE_TABLES:
            _ = woff2_font[table_tag]
        woff2_font["post"].formatType = 3.0
        woff2_font.flavor = "woff2"
        woff2_font.save(str(woff2_path))
    finally:
        woff2_font.close()

    elapsed = time.perf_counter() - t0
    ttf_kb = os.path.getsize(ttf_path) / 1024
    woff2_kb = os.path.getsize(woff2_path) / 1024
    print(
        f"Done [{vspec.ps_name}] in {elapsed:.1f}s -> {ttf_path.name} ({ttf_kb:.1f} KB), "
        f"{woff2_path.name} ({woff2_kb:.1f} KB) | {n_glyphs} glyphs, {n_lookups} GSUB lookups"
    )
    return woff2_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="build_font")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--out-dir", type=Path, default=spec.DIST_DIR)
    parser.add_argument("--no-demo", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    models_dir = args.models_dir.resolve()
    model_paths = (
        [args.model.resolve()]
        if args.model is not None
        else discover_models(models_dir)
    )
    for model_path in model_paths:
        build_from_model(model_path=model_path, out_dir=out_dir)

    if not args.no_demo and out_dir == spec.DIST_DIR.resolve() and DEMO_TEMPLATE_PATH.is_file():
        render_unified_demo(models_dir, out_dir, extra_models=model_paths)


if __name__ == "__main__":
    main()
