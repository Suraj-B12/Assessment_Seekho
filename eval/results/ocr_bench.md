# StepWiz READ benchmark

Hardware: RTX 4050 Laptop (6 GB VRAM), Ollama 0.40.19. The GPU was **shared with other benchmarks** (qwen3:8b for SOLVE
was resident the whole time), so the VLM partly spilled to CPU. Latencies are therefore pessimistic. A dedicated GPU
should be roughly 2× faster.

Reproduce: `python -m eval.ocr_bench synth` once, then `bash eval/results/run_bench.sh <model> <tag>`. You can also
run single sets: `python -m eval.ocr_bench run --set synth|samples [--only fermat|pages/|expressions] --model M`.
Raw per-line results are in `eval/results/ocr_*.json`.

## Critical finding: use the `-instruct` Qwen3-VL tags

`qwen3-vl:4b` and `qwen3-vl:8b` in Ollama are the **thinking** variants (`renderer qwen3-vl-thinking`, thinking on
by default). They **ignore `think: false`**. In one measured call, all 800 of 800 generated tokens went to hidden
reasoning and the content came back empty. Under a structured-output schema, that meant pages taking more than 10
minutes and runaway generations (4,800+ tokens) that blocked the GPU for every other stage.

Fixes in `stepwiz/read.py`:
- `resolve_vl_model()` swaps `qwen3-vl:Nb` for `qwen3-vl:Nb-instruct` when that tag is installed.
- Generation is capped: `PAGE_MAX_TOKENS=3500`, `LINE_MAX_TOKENS=700`.
- If the page read fails, it is retried once on the CLAHE-enhanced image.

`read.py` now picks its own default with `default_read_model()`: the first installed of `qwen3-vl:4b-instruct`, then
`qwen3-vl:8b-instruct`; an env `STEPWIZ_MODEL_READ` always wins.

**Recommended defaults** (for llm.py): `read = qwen3-vl:4b-instruct`, `read_line = qwen3-vl:4b-instruct`,
`ocr2 = glm-ocr` (optional). Pull with `ollama pull qwen3-vl:4b-instruct` (3.3 GB).

## Results

### 1. Synthetic handwritten-font pages with planted errors (10 pages, 33 lines; `eval/synth`)

The ground truth is exactly what was rendered, *including the student's error*. "Autocorrect" counts planted-error
lines that the reader silently "fixed". That is the worst failure for StepWiz.

| model | line maths exact | raw char sim | symbol acc | autocorrect | planted error read verbatim | line count ok | s/page |
|---|---|---|---|---|---|---|---|
| qwen2.5vl:3b (baseline) | 0.00 | 0.54 | 0.33 | n/a | n/a | n/a | ~90 |
| **qwen3-vl:4b-instruct** (after glyph-slip fixes) | **0.939** (31/33) | 0.983 | 0.911 | **0.0** (0/8) | 0.875 | 1.0 | 39 |
| qwen3-vl:4b-instruct, first run | 0.879 | 0.983 | 0.889 | 0.0 | 0.875 | 1.0 | 39 |
| qwen3-vl:8b-instruct (pages 1-5, 17 lines) | 1.0 | 0.992 | 1.0 | 0.0 (0/4) | 1.0 | 1.0 | 146 |
| qwen3-vl:4b-instruct, same pages 1-5 | 1.0 | 0.99 | 1.0 | 0.0 (0/4) | 1.0 | 1.0 | 39 |

The remaining 2 misses are both on `syn10_sq` (`x²` read as `x2`). They are now flagged as uncertain with an `x**2`
alternative. The score counts only the primary reading, so they still show as misses. **No reading ever autocorrected
a planted error.** Box localisation (`box_ok` 0.67) is the weak metric: when the model's boxes disagree with the ink,
segmentation boxes are used, and they can be off by one row on dense pages.

The first 4b run had 4 misses: `D < O` (letter O), `11 _ 7` (underscore for minus), and `x2` for `x²` twice. The
first two are now repaired deterministically, and only in an unambiguous numeric context. The `x2`/`x²` ambiguity is
**flagged, not guessed**: the reading is kept, and `x**2` is attached as an `uncertain.alt_sympy` alternative so VERIFY
can test both readings, plus a zoom re-read.

### 2. Real handwriting: FERMAT Indian notebook pages (AI4Bharat, 6 of 22 pages)

FERMAT's labels are paraphrased prose paragraphs, not line-by-line transcriptions, so exact line matching is not
possible. Metrics:
- `math_sim`: character similarity of the maths only (LaTeX normalised, prose words stripped).
- `num_recall`: share of every number in the label that appears in our reading.

| model | math_sim | num_recall | sympy parse rate | s/page |
|---|---|---|---|---|
| qwen3-vl:4b-instruct | 0.920 | 1.00 | 1.00 | 121 |

Per page: 0533 0.961, 0505 0.973, 0340 0.956, 0583 0.792 (9 lines, the longest). Pages 0546 and 0344 crashed in
`_assign_from_segmentation` (IndexError when a bad question box covered every row). That is fixed and covered by a test,
and 0546 is re-run in the end-to-end check below.

### 3. Real handwritten expressions: CROHME 2019 (12 expressions, single-line read via `read_line.md`)

| model | LaTeX char sim | exact | symbol recall (greek/frac/sqrt/±/power/trig/ineq/subscript) | number recall | s/expr |
|---|---|---|---|---|---|
| qwen3-vl:4b-instruct | 0.891 | 0.25 | 0.898 | 0.878 | ~23 |

Real misreads seen:
- `q`→`9`
- `−g`→`~g`
- `r`→`y`
- `E`→`ε`
- `a`→`α`

The q/9 and a/α confusions are listed in the prompt's confusion table. When they still happen, the line-level
`uncertain` + VERIFY alternative mechanism is the safety net. Most "non-exact" results are only formatting differences
(`\frac{a}{b}` vs `a / b`, `\left(`), which the maths is unaffected by.

## Design (what makes READ robust)

1. **The VLM transcribes; code converts.** The page read returns verbatim `raw`, plus `sympy` and boxes. The
   deterministic `raw_to_sympy()` re-spells notation (subscripts, √, ±→two items, trig powers, degrees only inside trig,
   `/2a`→`/(2a)`, Greek, Devanagari connectives stripped) and **never changes numbers, signs or operators**. When the
   model's own SymPy agrees with it, the model's is kept. If it is malformed (token lists, unparseable), the
   deterministic one wins. The converter is 33/33 on the ground truth.
2. **Boxes are model-agnostic.** The box format (yxyx/xyxy, 0–1000 or pixels) is auto-detected by agreement with
   OpenCV projection-profile line segmentation, which ignores ruled lines. If the model's boxes are poor, the
   segmentation boxes are used.
3. **Zoom-and-confirm.** Lines that are uncertain, illegible, unparseable or ambiguous between power and coefficient
   are cropped and re-read on their own. Results:
   - If the two reads agree, the uncertainty is cleared.
   - If they disagree, the page reading is kept and the zoom reading is recorded as `uncertain.alt_sympy`. It is
     never a silent fix.
   - If the crop is misaligned (char similarity below 0.45), it is ignored.
4. Optional: second reader `glm-ocr` on crops (debug evidence only), and a CLAHE consensus read.

## Prose-heavy real pages

FERMAT pages are full sentences ("Therefore, the 35th term of the given AP is -81."). `raw_to_sympy` now keeps only
clean relations:
- Prose lines give `[]`, or just their embedded relations (`"... Therefore, d = -1."` → `["d = -1"]`).
- No junk items such as `['Next']` or `['the 35']` reach VERIFY.

This is covered by tests, and the converter is still 33/33.

## Known weaknesses

- Latency: 40–150 s per page on a shared 6 GB GPU. Mitigations:
  - Keep 4b-instruct, not 8b.
  - Keep SOLVE's model unloaded while reading (`keep_alive`).
- The `x2`/`x²` and `q`/`9` confusions still happen, but they are now surfaced as alternatives.
- A hypothetical relation inside prose ("is there any n for which a_n = 0") is still extracted as `a_n = 0`. VERIFY should treat `kind=statement` lines as non-claims.
- FERMAT has no line-level ground truth, so real-page line accuracy is estimated, not measured.
- The 14 rendered `eval/samples/pages` S-pages were not fully benchmarked (S01: 5/5) because of time and GPU sharing.
- 8b-instruct was only compared on 5 synth pages. It is equal to 4b there, so it is the escalation option (`STEPWIZ_MODEL_READ`), not the default.
- glm-ocr second reader: installed and wired up (debug evidence only). It is not separately scored.
