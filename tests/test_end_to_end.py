from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pytest
import uharfbuzz as hb
from fontTools.ttLib import TTFont

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from glimpsesans import spec
from glimpsesans.spec import discover_models, load_model
from release.package import sha256_file, verify_font_invariants

MODELS_DIR = REPO_ROOT / "model"
DIST_DIR = REPO_ROOT / "dist"
DEMO_DIR = REPO_ROOT / "demo"
TTF_PATH = DIST_DIR / "GlimpseSans.ttf"
EMOTIONS_TTF_PATH = DIST_DIR / "GlimpseSansEmotions.ttf"
CHECKSUMS_PATH = DIST_DIR / "SHA256SUMS.txt"

NER_BADGES = {"badge_PER", "badge_ORG", "badge_LOC", "badge_PROD"}
NER_UNDERLINE_SUFFIXES = (".per", ".org", ".loc", ".prod")
EMOTION_BADGES = {
    "badge_JOY",
    "badge_ANGER",
    "badge_SAD",
    "badge_SURPRISE",
    "badge_FEAR",
    "badge_DISGUST",
}
DEMO_PLACEHOLDERS = (
    "__FONT_FACES_CSS__",
    "__MODELS_JSON__",
)
HB_SHAPE_BIN = shutil.which("hb-shape")


@pytest.fixture(scope="module")
def compiled_font() -> TTFont:
    font = TTFont(str(TTF_PATH))
    yield font
    font.close()


@pytest.fixture(scope="module")
def emotions_compiled_font() -> TTFont:
    font = TTFont(str(EMOTIONS_TTF_PATH))
    yield font
    font.close()


@pytest.fixture(scope="module")
def gdef_mark_glyphs(compiled_font: TTFont) -> Set[str]:
    gdef = compiled_font["GDEF"].table
    return {
        glyph_name
        for glyph_name, glyph_class in gdef.GlyphClassDef.classDefs.items()
        if glyph_class == 3
    }


@pytest.fixture(scope="module")
def emotions_gdef_mark_glyphs(emotions_compiled_font: TTFont) -> Set[str]:
    gdef = emotions_compiled_font["GDEF"].table
    return {
        glyph_name
        for glyph_name, glyph_class in gdef.GlyphClassDef.classDefs.items()
        if glyph_class == 3
    }


@pytest.fixture(scope="module")
def hb_font() -> hb.Font:
    blob = hb.Blob.from_file_path(str(TTF_PATH))
    face = hb.Face(blob)
    return hb.Font(face)


@pytest.fixture(scope="module")
def emotions_hb_font() -> hb.Font:
    blob = hb.Blob.from_file_path(str(EMOTIONS_TTF_PATH))
    face = hb.Face(blob)
    return hb.Font(face)


def shape_glyphs(
    font: hb.Font,
    text: str,
    features: Optional[Dict[str, bool]] = None,
) -> Tuple[List[str], List[int]]:
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf, features or {})
    glyphs = [font.glyph_to_string(info.codepoint) for info in buf.glyph_infos]
    advances = [pos.x_advance for pos in buf.glyph_positions]
    return glyphs, advances


def extract_badges(glyphs: List[str]) -> List[str]:
    return [g for g in glyphs if g.startswith("badge_")]


def count_underlined_glyphs(glyphs: List[str]) -> int:
    return sum(1 for g in glyphs if g.endswith(NER_UNDERLINE_SUFFIXES))


def assert_no_leaked_marks(glyphs: List[str], mark_glyphs: Set[str], context: str) -> None:
    leaked = [g for g in glyphs if g in mark_glyphs]
    assert not leaked, f"Leaked GDEF Class 3 marks in {context!r}: {leaked[:8]}"


def assert_ot_matches_coretext(
    text: str,
    feature_flags: Optional[str] = None,
    font_path: Path = TTF_PATH,
) -> None:
    if sys.platform != "darwin" or not HB_SHAPE_BIN:
        return
    base_cmd = [HB_SHAPE_BIN, str(font_path), "--no-positions", "--no-clusters"]
    if feature_flags:
        base_cmd.extend(["--features", feature_flags])
    ot_out = subprocess.check_output(
        base_cmd + ["--shapers=ot", "--", text], text=True
    ).strip()
    ct_out = subprocess.check_output(
        base_cmd + ["--shapers=coretext", "--", text], text=True
    ).strip()
    assert ot_out == ct_out, (
        f"HarfBuzz OT vs CoreText mismatch on {text!r} ({feature_flags}):\n"
        f"  ot:       {ot_out}\n"
        f"  coretext: {ct_out}"
    )


def test_release_artifacts_and_sfnt_invariants() -> None:
    model_paths = discover_models(MODELS_DIR)
    assert CHECKSUMS_PATH.exists() and CHECKSUMS_PATH.stat().st_size > 0

    checksum_entries = [
        line.strip().split("  ", 1)
        for line in CHECKSUMS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    checksum_files = {filename for _, filename in checksum_entries}
    for expected_hex, filename in checksum_entries:
        assert sha256_file(DIST_DIR / filename) == expected_hex

    for model_path in model_paths:
        vspec = spec.visual_spec_from_model(load_model(model_path))
        ttf_path = DIST_DIR / f"{vspec.ps_name}.ttf"
        woff2_path = DIST_DIR / f"{vspec.ps_name}.woff2"
        assert ttf_path.exists() and ttf_path.stat().st_size > 0
        assert woff2_path.exists() and woff2_path.stat().st_size > 0
        assert ttf_path.name in checksum_files
        assert woff2_path.name in checksum_files

        if vspec.embed_css:
            embed_css_path = DIST_DIR / vspec.embed_css
            assert embed_css_path.exists() and embed_css_path.stat().st_size > 0
            assert embed_css_path.name in checksum_files
            embed_css = embed_css_path.read_text(encoding="utf-8")
            assert f'url("./{vspec.ps_name}.woff2")' in embed_css
            assert f'url("./{vspec.ps_name}.ttf")' in embed_css
            assert f"{vspec.palette_prefix}-light" in embed_css
            assert f"{vspec.palette_prefix}-dark" in embed_css
            assert f'font-family: "{vspec.font_name}"' in embed_css

        errors = verify_font_invariants(ttf_path, woff2_path, vspec)
        assert not errors, f"SFNT invariant failures for {vspec.ps_name}: {errors}"

    demo_path = DEMO_DIR / "index.html"
    assert demo_path.exists() and demo_path.stat().st_size > 0
    demo_html = demo_path.read_text(encoding="utf-8")
    for placeholder in DEMO_PLACEHOLDERS:
        assert placeholder not in demo_html
    for model_path in model_paths:
        vspec = spec.visual_spec_from_model(load_model(model_path))
        assert f'font-family: "{vspec.font_name}"' in demo_html
        assert f"{vspec.palette_prefix}-light" in demo_html


def test_named_entities_diacritics_and_smart_quotes(
    hb_font: hb.Font,
    gdef_mark_glyphs: Set[str],
) -> None:
    cases = [
        (
            "Tim Cook visited Tokyo with Apple Inc. to unveil MacBook Pro.",
            {"badge_PER", "badge_LOC", "badge_ORG", "badge_PROD"},
        ),
        (
            "François Müller visited Zürich and Bihać.",
            {"badge_PER", "badge_LOC"},
        ),
        (
            "Novak Đoković drove a Škoda through Łódź to meet Erdoğan.",
            {"badge_PER", "badge_ORG"},
        ),
        (
            "Douglas C-47 Skytrain flew past Procter & Gamble in California.",
            {"badge_PROD", "badge_ORG", "badge_LOC"},
        ),
        (
            "Researchers at RAND/UCLA deployed kubernetes on iphone.",
            {"badge_ORG", "badge_PROD"},
        ),
    ]
    for sentence, expected_badges in cases:
        glyphs, _ = shape_glyphs(hb_font, sentence)
        assert_no_leaked_marks(glyphs, gdef_mark_glyphs, sentence)
        found = set(extract_badges(glyphs))
        assert expected_badges.issubset(found), (
            f"Missing badges on {sentence!r}: expected {expected_badges}, got {found}"
        )
        assert_ot_matches_coretext(sentence)

    curly_phrase = "Sotheby\u2019s Auction House"
    straight_phrase = "Sotheby's Auction House"
    curly_phrase_glyphs, _ = shape_glyphs(hb_font, curly_phrase)
    straight_phrase_glyphs, _ = shape_glyphs(hb_font, straight_phrase)
    assert_no_leaked_marks(curly_phrase_glyphs, gdef_mark_glyphs, curly_phrase)
    assert_no_leaked_marks(straight_phrase_glyphs, gdef_mark_glyphs, straight_phrase)
    assert extract_badges(curly_phrase_glyphs) == extract_badges(straight_phrase_glyphs)
    assert count_underlined_glyphs(curly_phrase_glyphs) == count_underlined_glyphs(
        straight_phrase_glyphs
    )
    assert count_underlined_glyphs(curly_phrase_glyphs) > 0
    assert_ot_matches_coretext(curly_phrase)

    curly_text = "Sotheby\u2019s Auction House met \u201cTim Cook\u201d in Z\u00fcrich."
    straight_text = "Sotheby's Auction House met \"Tim Cook\" in Z\u00fcrich."
    curly_glyphs, _ = shape_glyphs(hb_font, curly_text)
    straight_glyphs, _ = shape_glyphs(hb_font, straight_text)
    assert_no_leaked_marks(curly_glyphs, gdef_mark_glyphs, curly_text)
    assert_no_leaked_marks(straight_glyphs, gdef_mark_glyphs, straight_text)
    assert extract_badges(curly_glyphs) == extract_badges(straight_glyphs)
    assert count_underlined_glyphs(curly_glyphs) == count_underlined_glyphs(straight_glyphs)
    assert {"badge_PER", "badge_LOC"}.issubset(set(extract_badges(curly_glyphs)))
    assert_ot_matches_coretext(curly_text)

    abbr_text = "Dr. Priya Nair visited St. Louis."
    abbr_glyphs, _ = shape_glyphs(hb_font, abbr_text)
    assert_no_leaked_marks(abbr_glyphs, gdef_mark_glyphs, abbr_text)
    abbr_badges = extract_badges(abbr_glyphs)
    assert abbr_badges == ["badge_PER", "badge_LOC"], (
        f"Unexpected abbreviation badges on {abbr_text!r}: {abbr_badges}"
    )
    assert_ot_matches_coretext(abbr_text)

    emoji_text = "Apple \U0001f92a Inc."
    emoji_glyphs, _ = shape_glyphs(hb_font, emoji_text)
    assert_no_leaked_marks(emoji_glyphs, gdef_mark_glyphs, emoji_text)
    assert "badge_ORG" in extract_badges(emoji_glyphs)


def test_lowercase_named_entities_and_homograph_guardrails(
    hb_font: hb.Font,
    gdef_mark_glyphs: Set[str],
) -> None:
    positive_cases = [
        (
            "tim cook visited tokyo with apple inc.",
            {"badge_PER", "badge_LOC", "badge_ORG"},
        ),
        (
            "will smith met barack obama in new york.",
            {"badge_PER", "badge_LOC"},
        ),
        (
            "she works at apple in cupertino.",
            {"badge_ORG", "badge_LOC"},
        ),
        (
            "he studied at stanford university.",
            {"badge_ORG"},
        ),
    ]
    for sentence, expected_badges in positive_cases:
        glyphs, _ = shape_glyphs(hb_font, sentence)
        assert_no_leaked_marks(glyphs, gdef_mark_glyphs, sentence)
        found = set(extract_badges(glyphs))
        assert expected_badges.issubset(found), (
            f"Missing lowercase NER badges on {sentence!r}: expected {expected_badges}, got {found}"
        )
        assert_ot_matches_coretext(sentence)

    negative_cases = [
        "will mark the apple in may.",
        "she went reading in the park.",
        "the brown fox jumped over the fence.",
        "she ate an apple for lunch.",
    ]
    for sentence in negative_cases:
        glyphs, _ = shape_glyphs(hb_font, sentence)
        assert_no_leaked_marks(glyphs, gdef_mark_glyphs, sentence)
        assert extract_badges(glyphs) == [], (
            f"Unexpected badges on homograph trap {sentence!r}: {extract_badges(glyphs)}"
        )


def test_opentype_feature_toggles(
    hb_font: hb.Font,
    gdef_mark_glyphs: Set[str],
) -> None:
    sample = "Tim Cook visited Tokyo with Apple Inc. to unveil MacBook Pro."
    default_glyphs, _ = shape_glyphs(hb_font, sample)
    assert_no_leaked_marks(default_glyphs, gdef_mark_glyphs, sample)
    default_badges = extract_badges(default_glyphs)
    assert NER_BADGES.issubset(set(default_badges))
    assert_ot_matches_coretext(sample)

    no_ner_glyphs, _ = shape_glyphs(hb_font, sample, features={"NNER": True})
    assert_no_leaked_marks(no_ner_glyphs, gdef_mark_glyphs, "NNER=1")
    assert not (NER_BADGES & set(extract_badges(no_ner_glyphs)))
    assert_ot_matches_coretext(sample, "+NNER")

    for toggle, suppressed in (
        ("NPER", "badge_PER"),
        ("NORG", "badge_ORG"),
        ("NLOC", "badge_LOC"),
        ("NPRD", "badge_PROD"),
    ):
        toggled_glyphs, _ = shape_glyphs(hb_font, sample, features={toggle: True})
        assert_no_leaked_marks(toggled_glyphs, gdef_mark_glyphs, f"{toggle}=1")
        found = set(extract_badges(toggled_glyphs))
        assert suppressed not in found
        assert (NER_BADGES - {suppressed}).issubset(found)
        assert_ot_matches_coretext(sample, f"+{toggle}")

    hrec_glyphs, _ = shape_glyphs(hb_font, sample, features={"HREC": True})
    assert_no_leaked_marks(hrec_glyphs, gdef_mark_glyphs, "HREC=1")
    assert len(extract_badges(hrec_glyphs)) >= len(default_badges)
    assert_ot_matches_coretext(sample, "+HREC")


def test_clean_prose_guardrails_and_stress_tokens(
    hb_font: hb.Font,
    gdef_mark_glyphs: Set[str],
) -> None:
    clean_sentences = [
        "Every morning the harbor stayed quiet while bright clouds drifted across the valley.",
        "We carried three wooden crates down the narrow staircase before noon in April.",
        "Careful notes keep long projects clear, steady, and easy to read on Tuesday.",
        "Sixteen small candles flickered gently inside the warm kitchen during dinner.",
        "Running local checks keeps the build quick and predictable.",
        "He painted the wooden fence white on a sunny afternoon.",
        "Please wait outside until the green light turns on.",
        "The wooden table held two ceramic bowls and a folded napkin.",
    ]
    for sentence in clean_sentences:
        glyphs_default, _ = shape_glyphs(hb_font, sentence)
        assert_no_leaked_marks(glyphs_default, gdef_mark_glyphs, sentence)
        assert not extract_badges(glyphs_default), (
            f"Unexpected badges on clean prose {sentence!r}: {extract_badges(glyphs_default)}"
        )
        glyphs_nner, _ = shape_glyphs(hb_font, sentence, features={"NNER": True})
        assert not extract_badges(glyphs_nner), (
            f"Unexpected badges in NNER=1 on {sentence!r}: {extract_badges(glyphs_nner)}"
        )

    stress_text = "Supercalifragilisticexpialidocious Antidisestablishmentarianism"
    stress_glyphs, _ = shape_glyphs(hb_font, stress_text)
    assert_no_leaked_marks(stress_glyphs, gdef_mark_glyphs, stress_text)
    assert_ot_matches_coretext(stress_text)


def test_sentence_emotion_classification_and_isolation(
    emotions_hb_font: hb.Font,
    emotions_gdef_mark_glyphs: Set[str],
) -> None:
    cases = [
        ("I am so happy and grateful we won!", ["badge_JOY"]),
        ("I am so angry and annoyed that they lied to us!", ["badge_ANGER"]),
        ("I feel so sad and heartbroken today.", ["badge_SAD"]),
        ("I\u2019m so sorry — I finally failed.", ["badge_SAD"]),
        ("Whoa, I am completely shocked by that news!", ["badge_SURPRISE"]),
        ("I am genuinely scared and terrified of missing this deadline.", ["badge_FEAR"]),
        ("That spoiled milk smells absolutely disgusting.", ["badge_DISGUST"]),
        (
            "I am so happy we won! I am so angry and annoyed that they lied to us!",
            ["badge_JOY", "badge_ANGER"],
        ),
        (
            "The meeting moved from room three to the main hall on Wednesday morning.",
            [],
        ),
        (
            "Two shipping crates sat beside the loading dock until noon.",
            [],
        ),
    ]
    for sentence, expected_badges in cases:
        glyphs, _ = shape_glyphs(emotions_hb_font, sentence)
        assert_no_leaked_marks(glyphs, emotions_gdef_mark_glyphs, sentence)
        found = extract_badges(glyphs)
        assert found == expected_badges, (
            f"Emotion mismatch on {sentence!r}: expected {expected_badges}, got {found}"
        )
        assert_ot_matches_coretext(sentence, font_path=EMOTIONS_TTF_PATH)

    emoji_sad = "I\u2019m so sorry \U0001f92a."
    emoji_glyphs, _ = shape_glyphs(emotions_hb_font, emoji_sad)
    assert_no_leaked_marks(emoji_glyphs, emotions_gdef_mark_glyphs, emoji_sad)
    assert extract_badges(emoji_glyphs) == ["badge_SAD"]


def test_sentence_emotion_feature_toggle(
    emotions_hb_font: hb.Font,
    emotions_gdef_mark_glyphs: Set[str],
) -> None:
    sample = "I am so happy we won! I am so angry and annoyed that they lied to us!"
    default_glyphs, _ = shape_glyphs(emotions_hb_font, sample)
    assert_no_leaked_marks(default_glyphs, emotions_gdef_mark_glyphs, sample)
    assert extract_badges(default_glyphs) == ["badge_JOY", "badge_ANGER"]
    assert_ot_matches_coretext(sample, font_path=EMOTIONS_TTF_PATH)

    suppressed_glyphs, _ = shape_glyphs(emotions_hb_font, sample, features={"NCLS": True})
    assert_no_leaked_marks(suppressed_glyphs, emotions_gdef_mark_glyphs, "NCLS=1")
    assert not (EMOTION_BADGES & set(extract_badges(suppressed_glyphs)))
    assert_ot_matches_coretext(sample, "+NCLS", font_path=EMOTIONS_TTF_PATH)


def test_ner_boundary_isolation_and_bio_split_regressions(
    hb_font: hb.Font,
    gdef_mark_glyphs: Set[str],
) -> None:
    forbidden_sep_glyphs = {
        f"{base}{suffix}"
        for base in ("period", "ampersand")
        for suffix in NER_UNDERLINE_SUFFIXES
    }
    boundary_cases = [
        ("Wait...Paris is lovely.", "period"),
        ("end.Tim Cook arrived.", "period"),
        ("www.apple.com", "period"),
        ("foo&Microsoft", "ampersand"),
    ]
    for sentence, sep_glyph in boundary_cases:
        glyphs, _ = shape_glyphs(hb_font, sentence)
        assert_no_leaked_marks(glyphs, gdef_mark_glyphs, sentence)
        bad_seps = [g for g in glyphs if g in forbidden_sep_glyphs]
        assert not bad_seps, (
            f"Underlined separator glyphs in {sentence!r}: {bad_seps}"
        )
        assert sep_glyph in glyphs, f"Missing {sep_glyph!r} in {sentence!r}: {glyphs}"
        sep_idx = glyphs.index(sep_glyph)
        leading_painted = [
            g for g in glyphs[:sep_idx] if g.endswith(NER_UNDERLINE_SUFFIXES)
        ]
        assert not leading_painted, (
            f"Preceding word painted before {sep_glyph!r} in {sentence!r}: {leading_painted}"
        )
        assert_ot_matches_coretext(sentence)

    split_cases = [
        ("New York/London flights.", ["badge_LOC", "badge_LOC"]),
        ("Tim Cook/Satya Nadella", ["badge_PER", "badge_PER"]),
        ("Apple Inc./Microsoft Corp.", ["badge_ORG", "badge_ORG"]),
    ]
    for sentence, expected_badges in split_cases:
        glyphs, _ = shape_glyphs(hb_font, sentence)
        assert_no_leaked_marks(glyphs, gdef_mark_glyphs, sentence)
        found = extract_badges(glyphs)
        assert found == expected_badges, (
            f"BIO split mismatch on {sentence!r}: expected {expected_badges}, got {found}"
        )
        assert_ot_matches_coretext(sentence)

    apostrophe_sentence = "Conan O'Brien visited Côte d'Ivoire."
    apostrophe_glyphs, _ = shape_glyphs(hb_font, apostrophe_sentence)
    assert_no_leaked_marks(apostrophe_glyphs, gdef_mark_glyphs, apostrophe_sentence)
    assert {"badge_PER", "badge_LOC"}.issubset(set(extract_badges(apostrophe_glyphs)))
    assert_ot_matches_coretext(apostrophe_sentence)

    long_prod = "MacBookProMaxUltra Pro"
    long_prod_glyphs, _ = shape_glyphs(hb_font, long_prod)
    assert_no_leaked_marks(long_prod_glyphs, gdef_mark_glyphs, long_prod)
    assert "badge_PROD" in extract_badges(long_prod_glyphs)
    assert_ot_matches_coretext(long_prod)

    alnum_token = "Python3"
    alnum_glyphs, _ = shape_glyphs(hb_font, alnum_token)
    assert_no_leaked_marks(alnum_glyphs, gdef_mark_glyphs, alnum_token)
    assert_ot_matches_coretext(alnum_token)


def test_classify_vote_overflow_regressions(
    emotions_hb_font: hb.Font,
    emotions_gdef_mark_glyphs: Set[str],
) -> None:
    cases = [
        ("cool " * 17).strip() + "!",
        ("cool " * 16) + "sweet angry angry!",
    ]
    for sentence in cases:
        glyphs, _ = shape_glyphs(emotions_hb_font, sentence)
        assert_no_leaked_marks(glyphs, emotions_gdef_mark_glyphs, sentence)
        assert extract_badges(glyphs) == ["badge_JOY"], (
            f"Unexpected vote-overflow badges on {sentence!r}: {extract_badges(glyphs)}"
        )
        assert_ot_matches_coretext(sentence, font_path=EMOTIONS_TTF_PATH)


def test_custom_badge_glyph_sanitization_and_duplicate_rejection() -> None:
    valid_model = {
        "task": "classify",
        "classes": ["how_to", "bug_fix"],
        "font": {
            "family_name": "Docs Sans",
            "classes": [
                {"key": "how_to", "label": "HOW TO"},
                {"key": "bug_fix", "label": "BUG-FIX"},
            ],
        },
    }
    vspec = spec.visual_spec_from_model(valid_model)
    assert [(b.glyph_name, b.label) for b in vspec.badges] == [
        ("badge_HOW_TO", "HOW TO"),
        ("badge_BUG_FIX", "BUG-FIX"),
    ]

    duplicate_cases = [
        [
            {"key": "alpha", "label": "ALPHA"},
            {"key": "alpha", "label": "BETA"},
        ],
        [
            {"key": "alpha", "label": "ALPHA"},
            {"key": "beta", "label": "ALPHA"},
        ],
        [
            {"key": "how_to", "label": "HOW TO"},
            {"key": "how_dash_to", "label": "HOW-TO"},
        ],
    ]
    for classes in duplicate_cases:
        invalid_model = {
            "task": "classify",
            "classes": [entry["key"] for entry in classes],
            "font": {
                "family_name": "Docs Sans",
                "classes": classes,
            },
        }
        with pytest.raises(ValueError):
            spec.visual_spec_from_model(invalid_model)
