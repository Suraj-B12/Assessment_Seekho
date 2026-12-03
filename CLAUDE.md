# StepWiz

StepWiz is an AI maths tutor for Class 10 (CBSE/NCERT) students, built for the Seekho AI Intern Stage-1 assignment.
A student uploads a photo of a maths question and their handwritten attempt. StepWiz reads it, finds the exact
line where their thinking broke, and guides them to fix it themselves. It never hands over the answer.

## Golden rules
- **Project name is StepWiz** (package `stepwiz/`). Don't use the old working name "LaalPen" anywhere in code or docs.
- **Local-first.** Every model runs on Ollama on this machine (RTX 4050, 6 GB VRAM). Cloud providers are optional and come only from `.env`.
- **SymPy has the final say on maths.** LLMs read, propose and phrase. Deterministic code verifies, decides and checks for leaks.
- **The tutor never sees the answer.** The final answer and the corrected step are never put in a SPEAK prompt (BOTTOM_OUT reveals only the one corrected line), and every message passes the leak guard.
- **Transcribe verbatim.** The READ stage must never "fix" the student's maths.
- **No secrets in git.** Keys go in `.env` only, and `.env.example` documents them.
- **Commits** are authored by the repo owner, with no `Co-Authored-By` trailers.
- Planning docs (`../PLAN.md`, `../plan/`) stay out of this public repo, because the brief is confidential.

## Pipeline (stepwiz/)
| Stage | File | Job |
|---|---|---|
| Preprocess | `preprocess.py` | EXIF fix, resize, line crops |
| READ | `read.py` + `prompts/read_*.md` | VLM transcribes the question and each line verbatim with boxes; zoom-and-confirm on uncertain lines; second reader |
| SOLVE | `solve.py` + `prompts/solve.md` | Math reasoning model writes a reference in the student's method; SymPy checks the answer |
| VERIFY | `mathparse.py`, `verify.py` | Per line: TRUE vs ground truth, VALID vs the previous line (SymPy/numeric); LLM judge only for unparseable lines |
| DIAGNOSE | `diagnose.py`, `replay.py`, `data/misconceptions.yaml` | Error type, root cause, misconception confirmed by bug replay, student-checkable witness |
| POLICY | `policy.py` | Deterministic pedagogy state machine: learner state → next move |
| SPEAK | `speak.py` | LLM renders the move (EN / Hindi / Hinglish); leak guard; template fallback |
| UNDERSTAND | `understand.py` | Classifies the student's reply: SymPy check + intent/affect |
| Orchestration | `pipeline.py`, `session.py` | Wires the stages together; session state |
| API / UI | `server.py`, `web/` | FastAPI + static frontend |

Shared contracts live in `stepwiz/schemas.py`. All model calls go through `stepwiz/llm.py`, using `call(stage, ...)`, which is cached on disk.

## Commands
```
uv venv -p 3.11 .venv && uv pip install -p .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m uvicorn stepwiz.server:app --port 8000
```
Models: `ollama pull qwen3-vl:8b qwen3-vl:4b qwen3:8b phi4-mini-reasoning glm-ocr`
