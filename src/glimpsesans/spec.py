from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from fontTools.ttLib import TTFont

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "assets"
DIST_DIR = REPO_ROOT / "dist"
_PACKAGED_BASE_FONT = Path(__file__).resolve().parent / "_assets" / "Geist-Regular.ttf"
BASE_FONT_PATH = _PACKAGED_BASE_FONT if _PACKAGED_BASE_FONT.is_file() else ASSETS_DIR / "Geist-Regular.ttf"

FONT_VERSION = "0.1.0"

ASCII_PRINTABLE = "".join(chr(c) for c in range(32, 127))
EXTRA_CHARS = "–—‘’“”"
CHARSET = ASCII_PRINTABLE + EXTRA_CHARS

LATIN_EXT_A_EXCLUDED_NON_GEIST: Tuple[int, ...] = (
    0x0114, 0x0115, 0x012C, 0x012D, 0x0138, 0x013F,
    0x0140, 0x0149, 0x014E, 0x014F, 0x017F,
)
LATIN1_NER_CHARS = "".join(chr(cp) for cp in range(0x00C0, 0x0100) if cp not in (0x00D7, 0x00F7))
LATIN_EXT_A_NER_CHARS = "".join(
    chr(cp) for cp in range(0x0100, 0x0180) if cp not in LATIN_EXT_A_EXCLUDED_NON_GEIST
)
LATIN_ALL_NER_CHARS = LATIN1_NER_CHARS + LATIN_EXT_A_NER_CHARS

ASCENT = 1020
DESCENT = -320
UNDERLINE_Y0 = -245
UNDERLINE_Y1 = -180
REDACT_Y0 = -70
REDACT_Y1 = 760
HORIZ_BLEED = 14

BADGE_Y0 = 285
BADGE_Y1 = 795
BADGE_RADIUS = 140
BADGE_LEFT_GAP = 72
BADGE_RIGHT_GAP = 44
BADGE_PAD_X = 92
BADGE_CAP_H = 330
BADGE_STROKE = 62
BADGE_TRACKING = 38

BODY_INK_IDX = 0
FAMILY_PALETTE_BASE = 1

BODY_INK_LIGHT: Tuple[int, int, int, int] = (28, 27, 24, 255)
BODY_INK_DARK: Tuple[int, int, int, int] = (236, 235, 230, 255)

PaletteRGBA = Tuple[int, int, int, int]
PaletteQuad = Tuple[PaletteRGBA, PaletteRGBA, PaletteRGBA, PaletteRGBA]

DEFAULT_PALETTE_CYCLE: Tuple[Tuple[PaletteQuad, PaletteQuad], ...] = (
    (
        ((132, 36, 78, 255), (168, 52, 102, 255), (252, 234, 242, 255), (115, 28, 66, 255)),
        ((246, 154, 194, 255), (224, 116, 162, 255), (64, 22, 40, 255), (253, 202, 224, 255)),
    ),
    (
        ((28, 62, 156, 255), (44, 82, 190, 255), (232, 238, 254, 255), (22, 51, 134, 255)),
        ((144, 174, 255, 255), (118, 154, 248, 255), (24, 38, 78, 255), (198, 214, 255, 255)),
    ),
    (
        ((14, 102, 74, 255), (22, 126, 90, 255), (224, 247, 239, 255), (10, 84, 60, 255)),
        ((110, 224, 186, 255), (78, 202, 160, 255), (18, 56, 44, 255), (178, 240, 218, 255)),
    ),
    (
        ((156, 50, 18, 255), (184, 68, 30, 255), (254, 237, 229, 255), (142, 42, 12, 255)),
        ((255, 166, 128, 255), (242, 140, 98, 255), (68, 28, 16, 255), (255, 208, 186, 255)),
    ),
    (
        ((138, 84, 8, 255), (168, 104, 14, 255), (254, 245, 222, 255), (120, 70, 4, 255)),
        ((252, 202, 102, 255), (238, 182, 76, 255), (64, 44, 12, 255), (255, 228, 168, 255)),
    ),
    (
        ((96, 42, 142, 255), (120, 58, 174, 255), (242, 232, 254, 255), (82, 32, 124, 255)),
        ((204, 162, 248, 255), (184, 134, 238, 255), (48, 22, 74, 255), (228, 202, 255, 255)),
    ),
    (
        ((12, 96, 112, 255), (18, 120, 138, 255), (222, 244, 248, 255), (8, 80, 94, 255)),
        ((112, 216, 232, 255), (82, 196, 214, 255), (14, 50, 58, 255), (180, 236, 244, 255)),
    ),
    (
        ((158, 26, 44, 255), (186, 38, 58, 255), (254, 230, 234, 255), (136, 18, 34, 255)),
        ((255, 134, 150, 255), (242, 104, 124, 255), (68, 20, 28, 255), (255, 196, 204, 255)),
    ),
)

_SOLID_PILL_FG_LIGHT: PaletteRGBA = (255, 255, 255, 255)
_SOLID_PILL_FG_DARK: PaletteRGBA = (18, 18, 22, 255)
_BADGE_LABEL_RE = re.compile(r"[A-Z0-9 _-]+")
_PALETTE_SLUG_RE = re.compile(r"[a-z0-9-]+")


def load_model(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def discover_models(models_dir: Path) -> List[Path]:
    models_dir = Path(models_dir)
    if not models_dir.is_dir():
        return []
    return sorted(p for p in models_dir.iterdir() if p.is_file() and p.name.endswith(".json.gz"))


def _coerce_rgba(raw: Sequence[Any]) -> PaletteRGBA:
    if len(raw) != 4:
        raise ValueError(f"Expected 4 RGBA channels, got {len(raw)}")
    return (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))


def _coerce_palette(raw: Sequence[Any]) -> PaletteQuad:
    if len(raw) != 4:
        raise ValueError(f"Expected 4 RGBA tuples per palette, got {len(raw)}")
    return (
        _coerce_rgba(raw[0]),
        _coerce_rgba(raw[1]),
        _coerce_rgba(raw[2]),
        _coerce_rgba(raw[3]),
    )


@dataclass(frozen=True)
class FamilySpec:
    key: str
    slot: int
    light: PaletteQuad
    dark: PaletteQuad
    disable_feature: Optional[str] = None

    @property
    def _pbase(self) -> int:
        return FAMILY_PALETTE_BASE + self.slot * 4

    @property
    def ink_idx(self) -> int:
        return self._pbase + 0

    @property
    def underline_idx(self) -> int:
        return self._pbase + 1

    @property
    def pill_bg_idx(self) -> int:
        return self._pbase + 2

    @property
    def pill_fg_idx(self) -> int:
        return self._pbase + 3


@dataclass(frozen=True)
class BadgeSpec:
    glyph_name: str
    family: str
    label: str
    solid: bool = False


@dataclass(frozen=True)
class FontVisualSpec:
    task: str
    font_name: str
    ps_name: str
    palette_prefix: str
    embed_css: str
    families: Tuple[FamilySpec, ...]
    badges: Tuple[BadgeSpec, ...]
    style_underline_chars: bool
    disable_feature: str
    class_disable_features: Tuple[Tuple[int, str], ...]
    extra_features: Tuple[str, ...]
    style_redact_chars: bool
    redact_feature: str
    hide_badges_feature: str
    extra_palettes: Tuple[Tuple[str, PaletteRGBA, Tuple[PaletteQuad, ...]], ...]

    @property
    def cpal_entry_count(self) -> int:
        return 1 + 4 * len(self.families)

    @property
    def expected_features(self) -> Tuple[str, ...]:
        tags = {tag for _, tag in self.class_disable_features} | set(self.extra_features) | {"calt"}
        if self.disable_feature:
            tags.add(self.disable_feature)
        if self.redact_feature:
            tags.add(self.redact_feature)
        if self.hide_badges_feature:
            tags.add(self.hide_badges_feature)
        return tuple(sorted(tags))


def visual_spec_from_model(model: Mapping[str, Any]) -> FontVisualSpec:
    font_cfg = model.get("font") or {}
    task = str(model["task"])
    font_name = str(font_cfg.get("family_name", "Glimpse Sans"))
    ps_name = str(font_cfg.get("ps_name") or re.sub(r"[^A-Za-z0-9]", "", font_name))
    palette_prefix = str(font_cfg.get("palette_prefix", f"--{ps_name.lower()}"))
    embed_css = str(font_cfg.get("embed_css", f"embed-{ps_name.lower()}.css"))
    style_underline_chars = bool(font_cfg.get("style_underline_chars", task in ("ner", "redact")))
    style_redact_chars = bool(font_cfg.get("style_redact_chars", task == "redact"))
    if "disable_feature" not in font_cfg:
        disable_feature = "NDIS"
    else:
        raw_dis = font_cfg["disable_feature"]
        disable_feature = "" if raw_dis is None else str(raw_dis)
    raw_redact_feat = font_cfg.get("redact_feature")
    redact_feature = "" if raw_redact_feat is None else str(raw_redact_feat)
    raw_hide_badges_feat = font_cfg.get("hide_badges_feature")
    hide_badges_feature = "" if raw_hide_badges_feat is None else str(raw_hide_badges_feat)
    extra_features = tuple(str(t) for t in font_cfg.get("extra_features", ()))

    raw_classes = font_cfg.get("classes")
    if not raw_classes:
        raw_classes = [
            {"key": str(c).lower(), "label": str(c).upper()}
            for c in model["classes"]
        ]

    families: List[FamilySpec] = []
    badges: List[BadgeSpec] = []
    class_disable_features: List[Tuple[int, str]] = []
    seen_keys: set[str] = set()
    seen_labels: set[str] = set()
    seen_glyph_names: set[str] = set()

    for idx, entry in enumerate(raw_classes):
        key = str(entry["key"]).lower()
        label = str(entry.get("label", key.upper())).upper()
        if not _BADGE_LABEL_RE.fullmatch(label):
            raise ValueError(f"Invalid badge label {label!r}; expected [A-Z0-9 _-]+")
        safe_glyph = re.sub(r"[^A-Z0-9_]+", "_", label).strip("_")
        if not safe_glyph:
            raise ValueError(f"Invalid badge label {label!r}; cannot derive PostScript glyph name")
        glyph_name = f"badge_{safe_glyph}"
        if key in seen_keys:
            raise ValueError(f"Duplicate class key {key!r}")
        if label in seen_labels:
            raise ValueError(f"Duplicate badge label {label!r}")
        if glyph_name in seen_glyph_names:
            raise ValueError(f"Duplicate badge glyph name {glyph_name!r} from label {label!r}")
        seen_keys.add(key)
        seen_labels.add(label)
        seen_glyph_names.add(glyph_name)
        solid = bool(entry.get("solid", not style_underline_chars))
        def_light, def_dark = DEFAULT_PALETTE_CYCLE[idx % len(DEFAULT_PALETTE_CYCLE)]
        if entry.get("light") is not None:
            light = _coerce_palette(entry["light"])
        elif solid:
            light = (def_light[0], def_light[1], def_light[2], _SOLID_PILL_FG_LIGHT)
        else:
            light = def_light
        if entry.get("dark") is not None:
            dark = _coerce_palette(entry["dark"])
        elif solid:
            dark = (def_dark[0], def_dark[1], def_dark[2], _SOLID_PILL_FG_DARK)
        else:
            dark = def_dark
        cls_dis_raw = entry.get("disable_feature")
        cls_dis = str(cls_dis_raw) if cls_dis_raw else None
        families.append(FamilySpec(key=key, slot=idx, light=light, dark=dark, disable_feature=cls_dis))
        badges.append(BadgeSpec(glyph_name=glyph_name, family=key, label=label, solid=solid))
        if cls_dis:
            class_disable_features.append((idx, cls_dis))

    extra_palettes: List[Tuple[str, PaletteRGBA, Tuple[PaletteQuad, ...]]] = []
    seen_pal_slugs: set[str] = {"light", "dark"}
    for pentry in font_cfg.get("extra_palettes", ()):
        slug = str(pentry["name"])
        if not _PALETTE_SLUG_RE.fullmatch(slug):
            raise ValueError(f"Invalid palette name {slug!r}; expected [a-z0-9-]+")
        if slug in seen_pal_slugs:
            raise ValueError(f"Duplicate or reserved palette name {slug!r}")
        seen_pal_slugs.add(slug)
        raw_quads = pentry["palettes"]
        if len(raw_quads) != len(families):
            raise ValueError(
                f"Palette {slug!r} has {len(raw_quads)} family quads, expected {len(families)}"
            )
        family_quads = tuple(_coerce_palette(q) for q in raw_quads)
        body_ink = _coerce_rgba(pentry["body_ink"]) if pentry.get("body_ink") is not None else BODY_INK_LIGHT
        extra_palettes.append((slug, body_ink, family_quads))

    return FontVisualSpec(
        task=task,
        font_name=font_name,
        ps_name=ps_name,
        palette_prefix=palette_prefix,
        embed_css=embed_css,
        families=tuple(families),
        badges=tuple(badges),
        style_underline_chars=style_underline_chars,
        disable_feature=disable_feature,
        class_disable_features=tuple(class_disable_features),
        extra_features=extra_features,
        style_redact_chars=style_redact_chars,
        redact_feature=redact_feature,
        hide_badges_feature=hide_badges_feature,
        extra_palettes=tuple(extra_palettes),
    )


class FontContext:

    def __init__(self, base_font_path: Path = BASE_FONT_PATH) -> None:
        font = TTFont(str(base_font_path))
        raw_cmap = font.getBestCmap()
        font.close()
        self.cmap: Dict[str, str] = {}
        for ch in CHARSET:
            cp = ord(ch)
            if cp not in raw_cmap:
                raise KeyError(f"Base font missing U+{cp:04X} ({ch!r})")
            self.cmap[ch] = raw_cmap[cp]
        self.latin_ner_cmap: Dict[str, str] = {}
        for ch in LATIN_ALL_NER_CHARS:
            cp = ord(ch)
            if cp in raw_cmap:
                self.latin_ner_cmap[ch] = raw_cmap[cp]

    def g(self, ch: str) -> str:
        return self.cmap[ch]
