"""SPEAK: render a policy Move as a short, kind message, without ever leaking the answer.

Flow per move:
  1. templates.py builds the CONTENT TO CONVEY for this move (deterministic, leak-free).
  2. The local LLM rephrases it naturally in the student's language (prompts/speak.md).
     It is NEVER given the final answer or the corrected step (only BOTTOM_OUT_STEP gets
     the corrected line, because that move is allowed to show it).
  3. leakguard.check() scans the draft. On a leak: regenerate once with a warning; if it
     leaks again (or the model is down) the template text is used verbatim.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from . import leakguard
from .policy import MOVES

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"


@dataclass
class Spoken:
    text: str
    source: str                     # "llm" | "llm_retry" | "template"
    leak_checks: list[dict] = field(default_factory=list)
    draft_leaked: bool = False


def _mode() -> str:
    return os.getenv("STEPWIZ_SPEAK_MODE", "llm")   # "llm" | "template"


def build_user_prompt(move_label: str, move_names: list[str], content: str, lang: str,
                      lines: list[str], history: list[dict], warning: str = "") -> str:
    goals = " / ".join(MOVES.get(m, {}).get("goal", "") for m in move_names)
    must_not = sorted({x for m in move_names for x in MOVES.get(m, {}).get("must_not", [])})
    hist = "\n".join(f"{h['role'].upper()}: {h['text']}" for h in history[-6:]) or "(start of conversation)"
    numbered = "\n".join(lines) or "(none)"
    return (
        f"MOVE: {move_label}\nGOAL: {goals}\nLANGUAGE: {lang}\n"
        f"MUST NOT REVEAL: {', '.join(must_not) or 'nothing extra'}\n\n"
        f"STUDENT'S NOTEBOOK (numbered as on their page):\n{numbered}\n\n"
        f"CONVERSATION SO FAR:\n{hist}\n\n"
        f"CONTENT TO CONVEY (say this, naturally, in LANGUAGE; add nothing new):\n{content}\n"
        + (f"\nWARNING: {warning}\n" if warning else "")
        + "\nWrite the message now."
    )


def say(move_label: str, move_names: list[str], content: str, lang: str, lines: list[str],
        history: list[dict], forbidden: leakguard.Forbidden, use_llm: Optional[bool] = None) -> Spoken:
    """Return the final message text for a move (guarded)."""
    template_report = leakguard.check(content, forbidden)
    checks = [{"stage": "template", "leaked": template_report.leaked, "hits": template_report.hits}]
    use_llm = (_mode() == "llm") if use_llm is None else use_llm
    if not use_llm:
        return Spoken(text=content, source="template", leak_checks=checks)

    from . import llm

    system = (PROMPTS / "speak.md").read_text(encoding="utf-8")
    warning = ""
    leaked_once = False
    for attempt in range(2):
        try:
            draft = llm.call("speak", system,
                             build_user_prompt(move_label, move_names, content, lang, lines, history, warning),
                             temperature=0.5 if attempt == 0 else 0.2, think=False, num_predict=220,
                             use_cache=False)
        except Exception as e:  # model down / timeout -> template
            checks.append({"stage": f"llm_error_{attempt}", "error": str(e)[:200]})
            break
        draft = str(draft).strip().strip('"').strip()
        rep = leakguard.check(draft, forbidden)
        checks.append({"stage": f"draft_{attempt}", "leaked": rep.leaked, "hits": rep.hits})
        if draft and not rep.leaked and len(draft) < 900:
            return Spoken(text=draft, source="llm" if attempt == 0 else "llm_retry", leak_checks=checks,
                          draft_leaked=leaked_once)
        leaked_once = leaked_once or rep.leaked
        warning = ("Your previous draft revealed something it must not "
                   f"({'; '.join(rep.hits) or 'too long'}). Say ONLY the content, add nothing.")
    return Spoken(text=content, source="template", leak_checks=checks, draft_leaked=leaked_once)
