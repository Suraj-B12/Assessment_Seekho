# StepWiz test data

All curated samples are listed in `eval/samples/manifest.json` (58 entries). Raw downloads go to `data/datasets/`, which is gitignored. Rebuild the data with:

```
.venv/Scripts/python.exe -I eval/fetch_data.py   # real datasets: download + curate
.venv/Scripts/python.exe eval/make_pages.py      # synthetic S01–S12 notebook pages
```

| Set | What | In `eval/samples/` | Raw in `data/datasets/` | Source / licence |
|---|---|---|---|---|
| **FERMAT** | **Real handwritten full solutions** of NCERT-style Class 7–12 questions, photographed in notebooks, with planted errors (computational, conceptual, notation, presentation). Filtered to Class-10 topics (quadratics, AP, linear pairs, trig, probability, statistics, coordinate geometry, mensuration). | 22 pages in `fermat/`: 4 correct, 18 with errors | 100 pages in `fermat-split/images/` plus `subset.json` | AI4Bharat FERMAT ([arXiv 2501.07244](https://arxiv.org/abs/2501.07244)), **CC-BY-4.0**. `ai4bharat/FERMAT` is gated, so this uses the ungated CC-BY-4.0 mirror [`phuongnt/fermat-split`](https://huggingface.co/datasets/phuongnt/fermat-split), test split (674 rows). |
| **CROHME 2019** | Real handwritten maths expressions with LaTeX. Chosen for θ, α, π, √, ±, ≤, trig and fractions. | 12 in `expressions/` | 150 in `crohme2019/images/` | CROHME competition data via [`Neeze/CROHME-full`](https://huggingface.co/datasets/Neeze/CROHME-full). No licence on the mirror; CROHME data is for **research use**. |
| **MathWriting** | Human-written expressions rendered to images, with LaTeX. Symbol-heavy subset, deduplicated. | 10 in `expressions/` | 150 in `mathwriting/images/` | Google MathWriting (**CC BY-NC-SA 4.0**) via [`deepcopy/MathWriting-human`](https://huggingface.co/datasets/deepcopy/MathWriting-human), test split |
| **Synthetic S01–S12** | **Not real photos.** Notebook stand-ins for the 12 planted-error pages in the plan: handwriting fonts, ruled paper, blue ink, glyph jitter, tilted lines, perspective, shadow and noise. S02 includes Devanagari (माना, अतः), S05 has a struck-out line, S07 is messy. Also `S01_tilt` (about 15°) and `S01_dim` (low light). | 14 in `pages/` | fonts in `fonts/` | Rendered by `eval/make_pages.py`. Fonts: Kalam, Patrick Hand, Caveat, Indie Flower, Gochi Hand, Shadows Into Light, Architects Daughter, all **OFL** from [google/fonts](https://github.com/google/fonts). Fallback glyphs come from local Windows fonts (Segoe Print, Segoe UI Symbol), used only for rendering. |

## Manifest fields
- **Every entry:** `id`, `file`, `source`, `kind` (`page` or `expression`), `synthetic`, `question`, `gt_lines`, `gt_latex`, `has_error`, `first_error_line`, `notes`.
- **FERMAT entries also have:**
  - `topic`
  - `reference_latex`: the correct solution
  - `error_spans`: the student's text marked `\textcolor{red}` in the source, i.e. the perturbed span. On items labelled Correct these spans are superficial edits, not errors.
  - `gt_lines`: the LaTeX the student copied, split into rows. The handwritten line breaks can differ, so `first_error_line` is approximate. Use `error_spans` to judge error localisation.
- **Synthetic entries also have:** `root_cause_line`, `error_type`, `misconception_id` (IDs from `plan/misconceptions.md`), `expected_answer`, `final_answer_correct`, `gt_struck_out`, and `line_boxes` (`question` plus each written row in `all_written_rows`, struck-out included, as [ymin, xmin, ymax, xmax] on a 0–1000 scale).
- **Expression entries also have:** `symbols`, with tags drawn from greek, trig, sqrt, pm, ineq, frac, power and subscript.

## Caveats
- The synthetic pages are clean font renders, so OCR scores on them are an upper bound. FERMAT is the real-handwriting benchmark. Real photos written by the user should go in `eval/photos/` and take priority over the synthetic pages in any reported numbers.
- MathWriting is NC-licensed and CROHME is research-only. The repo commits about 22 small curated images from them for evaluation only. Remove `eval/samples/expressions/` if that is a concern.
- FERMAT questions span Classes 7–12. The keyword filter removes most non-Class-10 items, but a few borderline ones (Class 11 trig, rates) remain.
