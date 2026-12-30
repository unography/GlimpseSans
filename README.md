# Glimpse Sans

![Glimpse Sans](assets/preview.png)

**Glimpse Sans** compiles distilled [`GLiNER2.5`](https://huggingface.co/fastino/gliner2.5-base-v1) models directly into OpenType fonts (`GSUB`, `COLRv0`, `CPAL`)—annotating plain text inside any browser, `<textarea>`, or editor with zero JavaScript.

Live demo: [unography.github.io/GlimpseSans](https://unography.github.io/GlimpseSans/).

- **Named Entity Recognition** (`GlimpseSans.woff2`, `1.18 MB`): tags `PER`, `ORG`, `LOC`, and `PROD` spans inline across cased text, all-lowercase text, smart quotes, and 179 accented Latin characters.
- **Sentence Emotion Classification** (`GlimpseSansEmotions.woff2`, `52 KB`): tags `JOY`, `ANGER`, `SAD`, `SURPRISE`, `FEAR`, and `DISGUST` at sentence end (`.`, `!`, `?`), staying silent on neutral sentences.
- **PII, PHI & Secret Redaction** (`GlimpseSansRedact.woff2`, `590 KB`): tags `PERSON`, `CONTACT`, `GOV-ID`, `FIN-PAY`, `MEDICAL`, and `SECRET` inline with zero-reflow redaction bars (`RDCT=1`, `NBDG=1`).
- **Data-driven compiler**: reads labels, colors, and feature toggles from each model file, compiling custom tasks without editing compiler code.

## Use via CDN

Add a stylesheet and apply the font family to any text element:

```html
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/unography/GlimpseSans@main/dist/embed.css" />
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/unography/GlimpseSans@main/dist/embed-emotions.css" />
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/unography/GlimpseSans@main/dist/embed-redact.css" />
```

```css
.entities    { font-family: "Glimpse Sans", sans-serif; }
.emotions    { font-family: "Glimpse Sans Emotions", sans-serif; }
.redact      { font-family: "Glimpse Sans Redact", sans-serif; }
.redact-bars { font-feature-settings: "RDCT" 1, "NBDG" 1; font-palette: --glimpseredact-classified; }
```

Switch color palettes or toggle classes with CSS:

```css
.dark-ner    { font-palette: --glimpse-dark; }
.dark-emo    { font-palette: --glimpse-emotions-dark; }
.dark-redact { font-palette: --glimpseredact-dark; }
.no-prod     { font-feature-settings: "NPRD" 1; }
.high-recall { font-feature-settings: "HREC" 1; }
.ner-off     { font-feature-settings: "NNER" 1; }
.emo-off     { font-feature-settings: "NCLS" 1; }
.pii-off     { font-feature-settings: "NPII" 1; }
```

## Benchmarks

All scores run on held-out test splits (zero overlap with training) shaped directly through the compiled `.ttf` files with HarfBuzz, compared against the 194M-parameter (`783 MB`) `fastino/gliner2.5-base-v1` teacher.

### Named Entity Recognition (`GlimpseSans.woff2` · `1.18 MB` · `3.35 ms/sent`)

| Dataset | Test Sentences | Teacher F1 (`783 MB`) | Font F1 (`1.18 MB`) | Lowercase Font F1 |
| --- | ---: | ---: | ---: | ---: |
| **CoNLL-2003** | 3,453 | 0.653 | **0.708** | **0.604** |
| **WikiNeural** | 2,000 | 0.703 | **0.734** | **0.608** |
| **Few-NERD** | 2,000 | 0.624 | **0.538** | **0.444** |
| **WNUT-17** (noisy social) | 1,287 | 0.463 | **0.268** (`0.300` with `NPRD=1`) | **0.234** |

### Sentence Emotion Classification (`GlimpseSansEmotions.woff2` · `52 KB` · `0.11 ms/sent`)

| Dataset | Test Sentences | Teacher Accuracy (`783 MB`) | Font Accuracy (`52 KB`) | Font Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| **GoEmotions** (6 emotions + neutral) | 4,968 | 41.2% | **62.7%** | **51.3%** |

### PII, PHI & Secret Redaction (`GlimpseSansRedact.woff2` · `590 KB` · `3.19 ms/sent`)

Scored on matched 2,000-line test splits against the `fastino/gliner2-privacy-filter-PII-multi` teacher (`1.25 GB`).

| Dataset | Test Lines | Teacher F1 (`1.25 GB`) | Font F1 (`590 KB`) | Font Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| **Nemotron-PII** (held-out) | 2,000 | 0.815 | **0.939** | **0.920** |
| **Gretel-PII** (zero-shot OOD) | 2,000 | 0.736 | **0.600** (`0.671` overlap) | **0.611** (`0.676` overlap) |

## Custom Tasks

Distill any labeled JSONL dataset (`{"text": "...", "label": "..."}`) into a custom sentence-classifier font without modifying `src/` or `release/`:

```bash
uv run --extra train python3 training/classify/distill.py \
  --train-jsonl train.jsonl \
  --val-jsonl val.jsonl \
  --classes "BUG,FEATURE,QUESTION" \
  --neutral-label neutral \
  --font-name "Ticket Sans" \
  --out model/ticket_model.json.gz

uv run python3 release/build_font.py --model model/ticket_model.json.gz
uv run python3 release/package.py --model model/ticket_model.json.gz
```

## Build, Test, and Reproduce

Build and verify all shipped models in `model/`:

```bash
uv run python3 release/build_font.py
uv run python3 release/package.py
uv run --extra dev pytest -v
```

Reproduce the shipped models from scratch:

```bash
uv run --extra train python3 training/prepare_datasets.py
uv run --extra train python3 training/extract_teacher.py
uv run --extra train python3 training/distill.py
uv run --extra train python3 training/classify/distill.py
uv run --extra train python3 training/redact/prepare_datasets.py
uv run --extra train python3 training/redact/extract_teacher.py
uv run --extra train python3 training/redact/distill.py
uv run python3 release/build_font.py
uv run --extra train python3 training/benchmark.py --eval-lowercase
uv run --extra train python3 training/classify/benchmark.py
uv run --extra train python3 training/redact/benchmark.py
```

## Layout

- `src/glimpsesans/` — shared OpenType primitives (`ot_primitives.py`), XOR-Bloomier filters (`xor_filter.py`), structured-pattern FSTs (`struct_fst.py`), font spec & COLR/CPAL builder (`spec.py`, `glyphs.py`), and pluggable task compilers (`tasks/ner.py`, `tasks/classify.py`, `tasks/redact.py`).
- `training/` — dataset quarantine, teacher extraction, distillation, and compiled-font benchmarks for NER, `classify/`, and `redact/`.
- `model/` — distilled `ner_model.json.gz`, `emotions_model.json.gz`, and `redact_model.json.gz`.
- `release/` — model-driven font builder (`build_font.py`) and SFNT verifier / CDN packager (`package.py`).
- `dist/` — compiled `.ttf`/`.woff2` fonts, `embed.css`, `embed-emotions.css`, `embed-redact.css`, and `SHA256SUMS.txt`.
- `demo/` — interactive browser specimen (`index.html`).
- `tests/` — end-to-end integration tests running HarfBuzz and CoreText on the compiled binaries.

## License

Code ships under the [Apache License 2.0](LICENSE). Base letterforms derive from Geist Regular under the [SIL Open Font License 1.1](assets/OFL.txt).
