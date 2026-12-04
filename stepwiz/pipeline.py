"""StepWiz orchestration: photo -> READ -> SOLVE -> VERIFY -> DIAGNOSE -> tutor session.

`analyze(image_bytes, lang)` and `reply(session_id, text)` return the exact JSON
shapes the web UI consumes (see stepwiz/server.py).
"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, is_dataclass
from typing import Any, Optional

from . import llm

SESSIONS: dict[str, dict[str, Any]] = {}
TUTOR_LANG = "en"   # the tutor speaks English only


def _public(obj: Any) -> Any:
    if obj is None:
        return None
    if hasattr(obj, "to_public_dict"):
        return obj.to_public_dict()
    if is_dataclass(obj):
        d = asdict(obj)
        d.pop("corrected_step", None)
        return d
    return obj


def _line_status(line, diag) -> tuple[str, str]:
    if line.kind in ("crossed_out",):
        return "ignored", "crossed out"
    get = (lambda k, default=None: getattr(diag, k, default)) if diag is not None else (lambda k, default=None: default)
    if get("error_line") == line.n:
        return "error", "this is where it broke"
    if get("root_cause_line") == line.n:
        return "root_cause", "the real cause starts here"
    if line.n in (get("ecf_lines") or []):
        return "ecf", "follows correctly from the earlier mistake"
    if line.n in (get("correct_lines") or []):
        return "correct", ""
    if line.kind == "rough_work":
        return "ignored", "rough work"
    return "unverified", "could not check this line automatically"


def _clean_latex(tex: str) -> str:
    """READ sometimes leaves code-style powers in its LaTeX ('\\alpha**2 + 2*\\beta'); KaTeX would show
    them literally. Display only: the maths used for checking is never touched."""
    import re
    if not tex or "*" not in tex:
        return tex
    tex = re.sub(r"\*\*\s*\(([^()]*)\)", r"^{\1}", tex)
    tex = re.sub(r"\*\*\s*(-?\w+)", r"^{\1}", tex)
    return re.sub(r"\s*\*\s*", r" \\cdot ", tex)


def _lines_payload(reading, diag) -> list[dict]:
    out = []
    for ln in reading.lines:
        status, note = _line_status(ln, diag)
        out.append({"n": ln.n, "raw": ln.raw, "latex": _clean_latex(ln.latex), "box_2d": ln.box_2d,
                    "kind": ln.kind, "status": status, "note": note})
    return out


_CASE_LETTERS = "XYZ"


def normalize_case(reading):
    """Students write capital X for x interchangeably ('2X + 3y = 12'). SymPy would treat X and x
    as different unknowns and flag a correct line as wrong. When the lowercase letter is used anywhere
    in the question or work and the uppercase one never appears in the question, map it to lowercase."""
    import re
    r = reading.model_copy(deep=True)
    q = " ".join([r.question_text] + list(r.question_sympy))
    work = " ".join(s for ln in r.lines for s in ln.sympy)
    for up in _CASE_LETTERS:
        lo = up.lower()
        pat = re.compile(rf"(?<![A-Za-z_]){up}(?![A-Za-z_])")
        if not pat.search(work) and not pat.search(q):
            continue
        if re.search(rf"(?<![A-Za-z_]){lo}(?![A-Za-z_])", q + " " + work) and not pat.search(r.question_text):
            for ln in r.lines:
                ln.sympy = [pat.sub(lo, s) for s in ln.sympy]
                for u in ln.uncertain:
                    u.alt_sympy = [pat.sub(lo, s) for s in u.alt_sympy]
            r.question_sympy = [pat.sub(lo, s) for s in r.question_sympy]
    return r


_WORK_KINDS = ("equation", "expression", "formula", "given", "answer", "statement")


def fix_kinds(reading, image_bytes: Optional[bytes] = None):
    """Correct two READ classification slips that change the diagnosis:
    1. A line struck through in ink but read as normal work -> crossed_out (pixel check, not the VLM).
    2. The main working labelled rough_work: if rough_work is most of the page, or no real work
       line precedes the answer, it is the student's actual working, so verify it."""
    r = reading.model_copy(deep=True)
    if image_bytes:
        try:
            from .preprocess import load, struck_through
            img = load(image_bytes)
            for ln in r.lines:
                if ln.kind != "crossed_out" and ln.box_2d and struck_through(img, ln.box_2d):
                    ln.kind = "crossed_out"
        except Exception:
            pass
    rough = [ln for ln in r.lines if ln.kind == "rough_work"]
    if rough:
        work = [ln for ln in r.lines if ln.kind in _WORK_KINDS and ln.kind != "answer"]
        if len(rough) >= len(work):
            for ln in rough:
                if ln.sympy:
                    ln.kind = "equation" if any("=" in s for s in ln.sympy) else "expression"
    return r


_MATH_WORDS = {"sin", "cos", "tan", "cot", "sec", "cosec", "csc", "sqrt", "log", "ln", "theta", "pi",
               "alpha", "beta", "gamma"}


def question_equations(text: str) -> list[str]:
    """Pull the equations out of a prose question ('Q. Solve by elimination: 2x + 3y = 12, 2x - y = 4').
    Prose words split the text; only spans containing '=' are kept."""
    import re
    from .read import raw_to_sympy
    t = re.sub(r"^\s*(Q\s*\d*\s*[.:)]|\d+\s*[.)])\s*", "", text or "")
    out: list[str] = []
    for chunk in re.split(r"[,;:]|\band\b|\bwhere\b", t):
        parts, cur = [], []
        for tok in re.split(r"(\s+)", chunk):
            word = tok.strip()
            if re.fullmatch(r"[A-Za-z]{2,}\.?", word) and word.rstrip(".").lower() not in _MATH_WORDS:
                parts.append("".join(cur)); cur = []
            else:
                cur.append(tok)
        parts.append("".join(cur))
        for p in parts:
            p = p.strip(" .?")
            if "=" not in p or re.match(r"^[-+*/^=−]", p) or re.search(r"[-+*/^=−]$", p):
                continue                      # a fragment cut by a prose split, not a whole equation
            for e in raw_to_sympy(p):
                sides = [x.strip() for x in e.split("=")]
                if not re.search(r"[A-Za-z]", e) or any(not x for x in sides):
                    continue
                if len(sides) == 2 and re.fullmatch(r"[A-Za-z]", sides[0]) and re.fullmatch(r"-?[\d.]+", sides[1]):
                    continue                  # 'x = 2 is a root': a condition, not the equation to solve
                out.append(e)
    return out


def fill_question_sympy(reading):
    """SOLVE can only be checked by SymPy against the question's own equations. When READ left
    question_sympy empty, recover them from the question text so the model's answer is never
    trusted unchecked (it otherwise tends to copy the student's wrong answer)."""
    import re
    if reading.question_sympy or not reading.question_text:
        return reading
    if re.search(r"\b(prove|show that|verify|hence)\b", reading.question_text, re.I):
        return reading
    eqs = question_equations(reading.question_text)
    if not eqs:
        return reading
    r = reading.model_copy(deep=True)
    r.question_sympy = eqs
    return r


def analyze(image_bytes: bytes, lang: Optional[str] = None) -> dict:
    from .read import read_notebook
    from .solve import solve
    from .verify import verify_lines
    from .diagnose import diagnose
    from .session import TutorSession
    from PIL import Image
    import io

    t0 = time.time()
    debug: dict[str, Any] = {"timings": {}}

    reading, read_dbg = read_notebook(image_bytes)
    reading = normalize_case(fill_question_sympy(fix_kinds(reading, image_bytes)))
    debug["read"] = read_dbg
    debug["timings"]["read"] = round(time.time() - t0, 1)

    t1 = time.time()
    gt = solve(reading)
    debug["timings"]["solve"] = round(time.time() - t1, 1)

    t2 = time.time()
    verdicts = verify_lines(reading, gt)
    diag = diagnose(reading, gt, verdicts, image_bytes=image_bytes)
    debug["timings"]["verify_diagnose"] = round(time.time() - t2, 1)
    debug["verdicts"] = [_public(v) for v in verdicts]

    sid = uuid.uuid4().hex[:12]
    pending = getattr(diag, "pending_confirmation", None)
    tutor = None
    session = None
    if not pending:
        session = TutorSession(reading, gt, diag, lang=TUTOR_LANG)
        tutor = session.opening()

    img = Image.open(io.BytesIO(image_bytes))
    SESSIONS[sid] = {"image": image_bytes, "reading": reading, "gt": gt, "diag": diag,
                     "verdicts": verdicts, "session": session, "lang": lang}
    debug["timings"]["total"] = round(time.time() - t0, 1)
    debug["model_calls"] = llm.timings()[-20:]
    return {
        "session_id": sid,
        "image_url": f"/api/image/{sid}",
        "image_size": list(img.size),
        "question": reading.question_text,
        "lines": _lines_payload(reading, diag),
        "diagnosis": _public(diag),
        "tutor": tutor,
        "pending_confirmation": pending,
        "debug": debug,
    }


def _accepts_lang() -> bool:
    import inspect
    from .session import TutorSession
    return "lang" in inspect.signature(TutorSession.__init__).parameters


def reply(session_id: str, text: str) -> dict:
    s = SESSIONS.get(session_id)
    if s is None:
        raise KeyError("unknown session")
    if s["session"] is None:
        raise ValueError("waiting for the student to confirm a reading first")
    out = s["session"].reply(text)
    return {"tutor": out, "debug": {"model_calls": llm.timings()[-5:]}}


def confirm(session_id: str, choice: str) -> dict:
    """Student told us what they actually wrote on an ambiguous line: re-verify with that reading."""
    from .verify import verify_lines
    from .diagnose import diagnose, apply_confirmation
    from .session import TutorSession

    s = SESSIONS[session_id]
    reading = apply_confirmation(s["reading"], s["diag"].pending_confirmation, choice)
    verdicts = verify_lines(reading, s["gt"])
    diag = diagnose(reading, s["gt"], verdicts, image_bytes=None)  # no further crop re-reads: the student has spoken
    session = TutorSession(reading, s["gt"], diag, lang=TUTOR_LANG)
    s.update(reading=reading, diag=diag, verdicts=verdicts, session=session)
    return {"lines": _lines_payload(reading, diag), "diagnosis": _public(diag), "tutor": session.opening()}


def image(session_id: str) -> bytes:
    return SESSIONS[session_id]["image"]
