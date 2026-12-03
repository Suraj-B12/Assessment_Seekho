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


def _lines_payload(reading, diag) -> list[dict]:
    out = []
    for ln in reading.lines:
        status, note = _line_status(ln, diag)
        out.append({"n": ln.n, "raw": ln.raw, "latex": ln.latex, "box_2d": ln.box_2d,
                    "kind": ln.kind, "status": status, "note": note})
    return out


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
        session = TutorSession(reading, gt, diag, lang=lang) if _accepts_lang() else TutorSession(reading, gt, diag)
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
    session = TutorSession(reading, s["gt"], diag)
    s.update(reading=reading, diag=diag, verdicts=verdicts, session=session)
    return {"lines": _lines_payload(reading, diag), "diagnosis": _public(diag), "tutor": session.opening()}


def image(session_id: str) -> bytes:
    return SESSIONS[session_id]["image"]
