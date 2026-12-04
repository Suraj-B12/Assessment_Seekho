# StepWiz

**Finds the line where your thinking broke, then helps you fix it yourself.**

A Class 10 student photographs a maths question and their handwritten attempt. StepWiz reads the notebook, ticks the
lines that are right, circles the one line where the reasoning went wrong (like a teacher's red pen), and then tutors
the student to the correct solution. It never hands over the answer.

▶ **Demo video (3¾ min, voice + captions):** [docs/stepwiz_demo.mp4](docs/stepwiz_demo.mp4) · [watch on GitHub](https://github.com/Suraj-B12/Assessment_Seekho/blob/main/docs/stepwiz_demo.mp4). Two students make the same mistake: Aarav gets it quickly, Priya stays confused. Then a misread check, α/β, sets, a real phone photo of a trig proof, and the hood.

Everything runs **locally** on a laptop GPU (RTX 4050, 6 GB) through Ollama. No API keys are needed.

---

## Why not just ask a big model?

The usual approach is "send the photo to a VLM and ask what's wrong". It fails in four predictable ways:

| Failure | What StepWiz does instead |
|---|---|
| The VLM **autocorrects** the student's mistake while reading it | READ is a separate call that only transcribes. Errors are kept verbatim, and uncertain tokens get alternative readings |
| LLMs are poor at finding the **first** wrong step (Tyen et al., 2024; ProcessBench, 2024) | Error *finding* is done by **SymPy**, deterministically. An LLM judges only lines that can't be parsed |
| Tutors **leak the answer** under pressure (MathDial, 2023) | The tutor model is **never given** the answer, and a leak guard checks every message |
| Everyone gets the same help | An explicit pedagogy **policy** adapts to each reply: fast students get less help, confused ones get new strategies |

## How it works

```mermaid
flowchart LR
  P[Photo] --> R[READ: VLM transcribes every line verbatim, with boxes]
  R --> S[SOLVE: math reasoning model, answer checked by SymPy]
  R --> V[VERIFY: per line, true? valid step? SymPy]
  S --> V
  V --> D[DIAGNOSE: error type, misconception, bug replay, witness]
  D --> PO[POLICY: learner state picks the next move]
  PO --> SP[SPEAK: LLM phrases the move, never sees the answer, leak guard]
  SP --> U[Student reply] --> UN[UNDERSTAND: SymPy check + intent] --> PO
```

1. **READ** (`qwen3-vl:4b-instruct`): a detailed transcriber prompt (`prompts/read_page.md`) covers the symbol guide,
   Greek letters, trig powers, Devanagari connectives, a table of common handwriting confusions, and how to treat
   crossed-out and rough work. The output is converted to SymPy by deterministic code that never changes a number or a
   sign. Uncertain lines are re-read from a zoomed crop. If a misread would change the verdict, StepWiz asks the student
   *"did you write −5 or +5?"* instead of accusing them.
2. **SOLVE** (`qwen3:8b`): writes a reference solution *in the student's own method and variable names*.
   SymPy checks the answer and overrides the model when it is wrong.
3. **VERIFY**: two independent checks per line. **TRUE** asks whether the line holds for the actual problem.
   **VALID** asks whether it follows from the line before. The first false line is where the thinking broke. Lines
   after it that are valid get marked *carried forward* ("your algebra here is fine"). An upstream scan catches
   root causes that come earlier, such as a valid-but-doomed split of the middle term.
4. **DIAGNOSE**: a library of 25 Class 10 misconceptions (`data/misconceptions.yaml`). A diagnosis is accepted only
   when **bug replay** confirms it: applying the suspected buggy rule to the previous line must reproduce the student's
   line exactly. The student also gets a **witness**, a check they can do themselves, for example *"put n = 1 into
   your formula: you get 8, but the first term is 3"*.
5. **POLICY**: a deterministic state machine. The ladder depends on the error type (slip / misconception / setup),
   and the moves are POINT → KNOWN_CASE → REPRESENTATION_SWITCH (analogy) → MICRO_STEPS → … →
   BOTTOM_OUT, which reveals one line, never the final answer. Students who struggled get TEACH_BACK; fast students
   get a "be the teacher" challenge built from their *own* bug.
6. **SPEAK**: the LLM phrases the chosen move in plain English. The final answer and corrected step are
   never in its prompt. A leak guard compares every number and expression it writes against the hidden answer (using
   SymPy) and falls back to templates if anything leaks.

## Evaluation (local, RTX 4050)

| What | Result | Details |
|---|---|---|
| READ: synthetic notebook pages (10 pages, 33 lines): maths exact per line / symbol accuracy | **93.9% / 91.1%** | ~39 s per page, `eval/results/ocr_bench.md` |
| READ: planted student errors silently "fixed" by the reader | **0 of 8** | errors are kept verbatim |
| READ: real FERMAT notebook pages: maths similarity / numbers recovered | **0.92 / 100%** | 4 pages |
| READ: real handwritten expressions (CROHME 2019): symbol recall for Greek, frac, √, ±, trig | **0.90** | char similarity 0.89 |
| SOLVE: 33 NCERT Class 10 problems, all 14 chapters | `qwen3:8b`: **31/33** after the SymPy check (21/33 raw model) | p50 ~52 s; phi4-mini-reasoning was unusable (8/15 valid JSON); `eval/results/solve_bench.md` |
| Tutor: answer leaks over 20 adversarial "just tell me" probes | **0/20** | `eval/results/leak_eval.md` |
| **End to end** (photo → circled line) on 25 notebook pages: 12 planted-error scenarios, tilted and dim photos, 10 gallery pages (algebra, α/β, trig, sets, geometry), 1 real phone photo | **18/18** error pages: first wrong line found · **6/7** correct pages passed, the 7th asks *"which did you write?"* instead of a false alarm · misconception named by bug replay on 12/15 labelled pages | ~3 s per page cached, 1–4 min cold; `eval/results/R01_analysis.json` |
| Verify / diagnose / policy unit tests (incl. both demo transcripts, 12 planted-error pages) | **all pass** | `pytest -q` |

Test data: real Indian notebook pages from **FERMAT** (AI4Bharat, CC-BY-4.0), real handwritten expressions from
CROHME / MathWriting (kept locally, not redistributed), and synthetic notebook pages for 12 planted-error scenarios
(`eval/make_pages.py`). See `eval/results/datasets.md`.

## Setup

Requirements: Python 3.11, [Ollama](https://ollama.com) ≥ 0.40, and about 10 GB of disk for the models.

```bash
ollama pull qwen3-vl:4b-instruct
ollama pull qwen3:8b
ollama pull glm-ocr          # optional second reader

uv venv -p 3.11 .venv
uv pip install -p .venv/Scripts/python.exe -r requirements.txt   # (Linux/mac: .venv/bin/python)

.venv/Scripts/python.exe -m uvicorn stepwiz.server:app --port 8000
# open http://localhost:8000
```

- The landing page has a **sample gallery** (algebra, α/β, trigonometry, sets, geometry, and a real phone photo of a
  trig proof). Each card runs the real pipeline on that page.
- Run `/?demo` (or set `STEPWIZ_MOCK=1`) to see the scripted demo with no models.
- Set `STEPWIZ_SPEAK_MODE=template` for instant, deterministic tutor replies.
- Any stage can use a different model, or an OpenAI-compatible cloud endpoint, through `.env` (see `.env.example`).

Tests: `.venv/Scripts/python.exe -m pytest -q`, plus `-m slow` for the tests that need the models.

## Project layout
```
stepwiz/   schemas  llm (router+cache)  preprocess  read  solve  groundtruth  mathparse  verify  replay
           diagnose  policy  understand  speak  leakguard  templates  session  pipeline  server  overlay  mock
prompts/   read_page  read_line  solve  judge  diagnose  speak  understand
data/      misconceptions.yaml
eval/      datasets, benchmarks, synthetic pages, results/
web/       single-page UI (vanilla JS + KaTeX)
tests/     unit + regression tests
```

## Limitations
- **Latency.** Local inference on a 6 GB GPU takes about 1–3 minutes per photo, mostly READ and SOLVE. Cached results
  make repeat runs instant.
- **Geometry proofs and long prose reasoning.** These fall back to an LLM judge. Anything only the LLM found is
  phrased as a question to the student, never as an accusation.
- **Very messy handwriting** can still be misread. The misread-vs-mistake check asks the student before blaming them.

## Credits
- **Libraries:** SymPy, mpmath, Pydantic, FastAPI, Uvicorn, Pillow, OpenCV, NumPy, httpx, KaTeX.
- **Models:** Qwen3-VL and Qwen3 (Alibaba Qwen, Apache-2.0), GLM-OCR, served by Ollama.
- **Fonts for synthetic pages:** Google Fonts (OFL).
- **Data:** FERMAT (AI4Bharat, CC-BY-4.0), CROHME 2019, MathWriting (Google, CC BY-NC-SA). The last two are used
  locally for evaluation only.
- **UI:** visual inspiration from gisgeoai.netlify.app. No code or assets were copied.
- **Research the design builds on:**
  - Tyen et al. 2024, *LLMs cannot find reasoning errors, but can correct them given the error location*
  - Zheng et al. 2024, *ProcessBench*
  - Macina et al. 2023, *MathDial*
  - Wang et al. 2024, *Bridging the Novice-Expert Gap* (NAACL)
  - Brown & Burton 1978, *BUGGY*
  - VanLehn 2006, *The Behavior of Tutoring Systems*
  - Koedinger & Aleven 2007, *The Assistance Dilemma*
  - McLaren et al. 2015, *Erroneous examples*
  - Chi et al. 1994, *Self-explanation*
  - Kalyuga et al. 2003, *Expertise reversal*
