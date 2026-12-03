"""TutorSession: one student's conversation about one notebook photo.

    s = TutorSession(reading, gt, diagnosis, lang=None)
    out = s.opening()          # first message (identical for every student with this photo)
    out = s.reply("n baar?")   # each student turn

Every call returns:
    {message, move, move_parts, why, signal, state, done, card, highlight_line, expect,
     action (optional: 'reverify' after a misread confirmation), leak_checks, source}

The session is plain data: to_dict() / TutorSession.from_dict() so the server can keep it
in memory or on disk between requests.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Optional

from . import leakguard, speak
from .policy import LearnerState, Move, next_move, opening_move
from .templates import T, be_the_teacher, fill, lang_key, pack_for, transfer_problem
from .understand import Signal, detect_lang, get, understand


def _plain(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if dataclasses.is_dataclass(obj):
        return {k: _plain(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_plain(v) for v in obj]
    return str(obj)


def _ranges(nums: list[int]) -> str:
    nums = sorted(set(int(n) for n in nums))
    if not nums:
        return ""
    parts, start, prev = [], nums[0], nums[0]
    for n in nums[1:] + [None]:  # type: ignore[list-item]
        if n is not None and n == prev + 1:
            prev = n
            continue
        parts.append(f"{start}" if start == prev else f"{start}–{prev}")
        if n is not None:
            start = prev = n
    return ", ".join(parts)


class TutorSession:
    def __init__(self, reading: Any, gt: Any, diagnosis: Any, lang: Optional[str] = None, *,
                 use_llm: Optional[bool] = None, _restore: Optional[dict] = None):
        self.reading = _plain(reading) or {}
        self.gt = _plain(gt) or {}
        self.diagnosis = _plain(diagnosis) or {}
        self.use_llm = use_llm
        self.mid = get(self.diagnosis, "misconception_id")
        self.pack = pack_for(self.mid, self.diagnosis)
        if _restore:
            self.state = LearnerState.from_dict(_restore["state"])
            self.history: list[dict] = _restore["history"]
            self.expect: list[str] = _restore["expect"]
            self.expect_bug: list[str] = _restore["expect_bug"]
            self.challenge: Optional[dict] = _restore["challenge"]
            self.transfer: Optional[dict] = _restore["transfer"]
            self.last_question: str = _restore.get("last_question", "")
            self.events: list[dict] = _restore.get("events", [])
        else:
            self.state = LearnerState()
            self.state.lang = lang or self._guess_lang()
            self.history = []
            self.expect, self.expect_bug = [], []
            self.challenge = be_the_teacher(self.mid, self.gt)
            self.transfer = transfer_problem(self.mid, self.gt)
            self.last_question = ""
            self.events = []
        self.lang_fixed = lang is not None

    # ---------------------------------------------------------------- serialisation
    def to_dict(self) -> dict:
        return {"reading": self.reading, "gt": self.gt, "diagnosis": self.diagnosis,
                "state": self.state.to_dict(), "history": self.history, "expect": self.expect,
                "expect_bug": self.expect_bug, "challenge": self.challenge, "transfer": self.transfer,
                "last_question": self.last_question, "events": self.events, "use_llm": self.use_llm}

    @classmethod
    def from_dict(cls, d: dict) -> "TutorSession":
        return cls(d["reading"], d["gt"], d["diagnosis"], d["state"].get("lang"), use_llm=d.get("use_llm"),
                   _restore=d)

    # ---------------------------------------------------------------- public API
    def opening(self) -> dict:
        move = self._adapt(opening_move(self.state, self.diagnosis))
        return self._render(move, None)

    def reply(self, text: str) -> dict:
        self.history.append({"role": "student", "text": text})
        ctx = {
            "phase": self.state.phase, "gt": self.gt, "diagnosis": self.diagnosis, "reading": self.reading,
            "expect": self.expect, "expect_bug": self.expect_bug, "lang": self.state.lang,
            "challenge_expect": (self.challenge or {}).get("expect", []),
            "transfer_gt": (self.transfer or {}).get("gt"),
            "options": (get(self.diagnosis, "pending_confirmation") or {}).get("options", []),
            "insight_keywords": [], "target_insight": self.pack.get("insight", ""),
            "last_question": self.last_question, "use_llm": self.use_llm is not False,
        }
        sig = understand(text, ctx)
        if self.lang_fixed:
            sig.lang = self.state.lang
        if sig.kind == "CONFIRM_CHOICE":
            choice = sig.detail.get("choice")
            msg = ("Thanks! Let me check line {l} again with that." if lang_key(self.state.lang) == "en"
                   else "Shukriya! Line {l} ko ab dobara check karta hoon.").format(
                l=(get(self.diagnosis, "pending_confirmation") or {}).get("line", ""))
            self.history.append({"role": "tutor", "text": msg})
            return {"message": msg, "move": "REVERIFY", "move_parts": ["REVERIFY"], "why": "Student confirmed the reading.",
                    "signal": sig.to_dict(), "state": self.state.to_dict(), "done": False, "card": None,
                    "highlight_line": None, "expect": [], "action": "reverify", "choice": choice,
                    "leak_checks": [], "source": "template"}
        move = self._adapt(next_move(self.state, sig, self.diagnosis))
        return self._render(move, sig)

    def _adapt(self, move: Move) -> Move:
        """Fall back gracefully when this topic has no challenge / transfer generator."""
        parts = list(move.parts)
        changed = False
        if "BE_THE_TEACHER" in parts and not self.challenge:
            parts = [p for p in parts if p != "BE_THE_TEACHER"] + (["TRANSFER"] if self.transfer else ["WRAP"])
            changed = True
        if "TRANSFER" in parts and not self.transfer:
            parts = [p for p in parts if p != "TRANSFER"] + ([] if "WRAP" in parts else ["WRAP"])
            changed = True
        if not changed:
            return move
        name = "TRANSFER" if "TRANSFER" in parts else ("WRAP" if "WRAP" in parts else parts[-1])
        phase = "TRANSFER" if name == "TRANSFER" else "DONE"
        self.state.phase = phase
        if self.state.history:
            self.state.history[-1] = " + ".join(parts)
        return Move(name, parts, move.why + " (no generator for this topic, adapted)", phase, move.counts_as_hint)

    # ---------------------------------------------------------------- internals
    def _guess_lang(self) -> str:
        scripts = get(self.reading, "scripts_seen") or []
        if "devanagari" in [str(s).lower() for s in scripts]:
            return "hinglish"
        return "en"

    def _lines(self) -> list[str]:
        out = []
        for ln in get(self.reading, "lines") or []:
            if get(ln, "kind") == "crossed_out":
                continue
            out.append(f"line {get(ln, 'n')}: {get(ln, 'raw', '')}")
        return out

    def _line_kind(self, n: Optional[int]) -> Optional[str]:
        for ln in get(self.reading, "lines") or []:
            if get(ln, "n") == n:
                return get(ln, "kind")
        return None

    def _facts(self, move: Move, sig: Optional[Signal]) -> dict:
        d, p, st = self.diagnosis, self.pack, self.state
        line = st.target_line or get(d, "error_line")
        correct = [n for n in (get(d, "correct_lines") or []) if n != line]
        ecf = get(d, "ecf_lines") or []
        praise, praise_hi = [], []
        if correct:
            r = _ranges(correct)
            praise.append(f"Line{'s' if len(correct) > 1 else ''} {r} {'are' if len(correct) > 1 else 'is'} spot on ✓")
            praise_hi.append(f"Line {r} bilkul sahi hai ✓")
        if ecf:
            r = _ranges(ecf)
            praise.append(f"your algebra in line{'s' if len(ecf) > 1 else ''} {r} is clean: each step follows from the one before")
            praise_hi.append(f"line {r} ki algebra bhi saaf hai: har step pichhle se theek follow karta hai")
        kind = self._line_kind(line)
        line_desc = (p.get("line_desc") or ("the formula in line {line}" if kind == "formula" else "line {line}"))
        line_desc_hi = (p.get("line_desc_hi") or ("line {line} ka formula" if kind == "formula" else "line {line}"))
        w = get(d, "witness") or {}
        culprit = get(get(w, "data") or {}, "expr") or ""
        pc = get(d, "pending_confirmation") or {}
        opts = pc.get("options") or ["", ""]
        lk = lang_key(st.lang)
        facts = {
            "line": line,
            "praise": (", and ".join(praise) + ".") if praise else "",
            "praise_hi": (", aur ".join(praise_hi) + ".") if praise_hi else "",
            "line_desc": line_desc.format(line=line), "line_desc_hi": line_desc_hi.format(line=line),
            "witness": p.get("witness", ""), "witness_hi": p.get("witness_hi", p.get("witness", "")),
            "analogy": p.get("analogy", ""), "analogy_hi": p.get("analogy_hi", p.get("analogy", "")),
            "culprit": culprit or "that part",
            "analogous": p.get("analogous", ""),
            "question": get(self.reading, "question_text", ""),
            "corrected_step": get(d, "corrected_step", "") if move.name == "BOTTOM_OUT_STEP" else "",
            "teach_q": p.get("teach_q", ""), "teach_q_hi": p.get("teach_q_hi", p.get("teach_q", "")),
            "rule_en": p.get("rule_en", ""), "rule_hi": p.get("rule_hi", p.get("rule_en", "")),
            "challenge": (self.challenge or {}).get("en", ""), "challenge_hi": (self.challenge or {}).get("hi", ""),
            "transfer_q": (self.transfer or {}).get("en", ""), "transfer_q_hi": (self.transfer or {}).get("hi", ""),
            "opt_a": opts[0] if opts else "", "opt_b": opts[1] if len(opts) > 1 else "",
            "last_question": self.last_question,
        }
        # micro-step / focus content and what we expect back
        expect, expect_bug = [], []
        micro_txt = micro_hi = ""
        if "MICRO_STEPS" in move.parts:
            use_smallest = "REASSURE" in move.parts or "REFUSE_ANSWER" in move.parts
            micro = p.get("micro") or []
            if use_smallest and p.get("smallest"):
                item = p["smallest"]
            elif st.micro_idx < len(micro):
                item = micro[st.micro_idx]
                st.micro_idx += 1
            else:
                item = p.get("smallest") or {"en": "", "hi": ""}
            micro_txt, micro_hi = item.get("en", ""), item.get("hi", item.get("en", ""))
            expect, expect_bug = item.get("expect", []), item.get("bug", [])
        facts["micro"], facts["micro_hi"] = micro_txt, micro_hi
        focus_en = focus_hi = ""
        if "FOCUS" in move.parts:
            if st.phase == "CHALLENGE":
                focus_en = "Compare Rohan's working with the rule you just fixed. How many d's should the 10th term have?"
                focus_hi = "Rohan ki working ko apne rule se milao. 10th term mein kitni baar d judna chahiye?"
                if not self.challenge or self.mid != "AP_NTH_TERM":
                    focus_en = "Check Rohan's working against your rule card, step by step. Where does it differ?"
                    focus_hi = "Rohan ki working ko rule card se step-by-step milao. Kahan alag hai?"
            elif st.phase == "TRANSFER":
                focus_en = "Write the general formula first, then put in the numbers from the question, one line at a time. What is your first line?"
                focus_hi = "Pehle general formula likho, phir question ke numbers ek-ek line mein daalo. Pehli line kya hogi?"
            elif st.phase == "CONTINUE":
                bad = next((c["text"] for c in (sig.detail.get("claims", []) if sig else []) if c.get("truth") is False), "")
                focus_en = f"Almost! Check this step again: {bad}. Does it follow from the line before it?" if bad else \
                    "Almost! Check each new line against the one before it. Which step changes the value?"
                focus_hi = f"Kareeb ho! Yeh step dobara check karo: {bad}. Kya yeh pichhli line se aata hai?" if bad else \
                    "Kareeb ho! Har nayi line ko pichhli line se milao. Kaunsa step value badal raha hai?"
            elif st.phase == "TEACH_BACK":
                focus_en = f"Hint: think about {p.get('insight', 'what changed')}."
                focus_hi = f"Hint: socho, {p.get('insight', 'kya badla')}."
            else:
                f = p.get("focus") or {}
                if culprit and not f.get("expect"):
                    focus_en = f"Look closely at this part of line {line}: {culprit}. Work it out on its own. What do you get?"
                    focus_hi = f"Line {line} ka yeh hissa dhyaan se dekho: {culprit}. Alag se nikaalo, kya aata hai?"
                else:
                    focus_en, focus_hi = f.get("en", ""), f.get("hi", f.get("en", ""))
                    expect, expect_bug = f.get("expect", []), f.get("bug", [])
        facts["focus"], facts["focus_hi"] = focus_en, focus_hi
        if move.name in ("KNOWN_CASE", "CONTRAST"):
            expect, expect_bug = p.get("witness_expect", []), p.get("witness_bug", [])
        facts["_expect"], facts["_expect_bug"] = expect, expect_bug
        # wrap text
        if move.name == "WRAP":
            prev_phase = self.state.history[-2] if len(self.state.history) > 1 else ""
            ok = sig is not None and sig.kind in ("CHALLENGE_OK", "TRANSFER_OK")
            if sig is not None and sig.kind == "CHALLENGE_OK":
                facts["wrap_en"] = "Exactly. Rohan made the same mistake you just fixed ✅"
                facts["wrap_hi"] = "Bilkul. Rohan ne wahi galti ki jo tumne abhi theek ki ✅"
            elif sig is not None and sig.kind == "TRANSFER_OK":
                ans = (self.transfer or {}).get("answer", "")
                facts["wrap_en"] = f"{ans} ✓, and this time with no hint! 🌟"
                facts["wrap_hi"] = f"{ans} ✓, aur is baar bina kisi hint ke! 🌟"
            elif sig is not None and sig.kind == "CHALLENGE_WRONG":
                ans = (self.challenge or {}).get("answer", "")
                facts["wrap_en"] = f"Good try! Rohan should have got {ans}: he added d one time too many, exactly the slip you fixed."
                facts["wrap_hi"] = f"Achha try! Rohan ka answer {ans} hona chahiye tha: usne d ek baar zyada joda, wahi galti jo tumne theek ki."
            elif sig is not None and sig.kind == "TRANSFER_WRONG":
                ans = (self.transfer or {}).get("answer", "")
                facts["wrap_en"] = f"Nice effort. The answer to that one is {ans}. Try it once more later using your rule card."
                facts["wrap_hi"] = f"Achhi koshish. Uska answer {ans} hai. Baad mein rule card dekh kar ek baar phir try karna."
            else:
                facts["wrap_en"] = "Great session! See you next time 🙂"
                facts["wrap_hi"] = "Badhiya session! Phir milte hain 🙂"
            del prev_phase, ok
        return facts

    def _content(self, move: Move, facts: dict) -> str:
        lk = lang_key(self.state.lang)
        parts = list(move.parts)
        if move.name == "PRAISE_CORRECT" and not self.transfer:
            parts = ["PRAISE_CORRECT"]
        texts = [fill(T[p][lk], facts) for p in parts if p in T]
        return " ".join(t for t in texts if t)

    def _card(self, move: Move) -> Optional[dict]:
        p, st = self.pack, self.state
        if "RULE_CARD" in move.parts:
            return {"type": "rule", "en": p.get("rule_en", ""), "hi": p.get("rule_hi", "")}
        if move.name == "WRAP":
            return {
                "type": "summary",
                "misconception": self.mid,
                "error_type": get(self.diagnosis, "error_type"),
                "hints_before_fix": st.hints,
                "bottom_outs": int(st.bottomed_out),
                "answer_requests": st.answer_requests,
                "fast": bool(st.first_try_fix),
                "path": " → ".join(st.history),
                "next": (f"Seekho 2-min lesson: \"{p.get('seekho')}\"" if p.get("seekho") else "")
                        + ("" if st.first_try_fix else "; one practice question in 2 days"),
            }
        return None

    def _render(self, move: Move, sig: Optional[Signal]) -> dict:
        facts = self._facts(move, sig)
        content = self._content(move, facts)
        extra = []
        if self.state.phase == "CHALLENGE" and move.name != "WRAP" and self.challenge:
            extra.append(self.challenge.get("answer"))
        if self.state.phase == "TRANSFER" and move.name != "WRAP" and self.transfer:
            for s in self.transfer["gt"]["solutions"]:
                extra.extend(s.values())
        allowed = [get(self.reading, "question_text", "")] + [get(ln, "raw", "") for ln in get(self.reading, "lines") or []] \
            + [content]
        # NOTE: the student's own text never whitelists a number: echoing a guessed "16?" would confirm it.
        fb = leakguard.forbidden_for(self.state.phase, move.name, self.gt, self.diagnosis, allowed, extra)
        spoken = speak.say(move.label, move.parts, content, self.state.lang, self._lines(), self.history, fb,
                           use_llm=self.use_llm)
        self.expect, self.expect_bug = facts["_expect"], facts["_expect_bug"]
        self.last_question = content.split(". ")[-1] if content else ""
        self.history.append({"role": "tutor", "text": spoken.text})
        repair = self.state.phase in ("REPAIR", "CONFIRM") or move.name == "BOTTOM_OUT_STEP"
        out = {
            "message": spoken.text,
            "move": move.name,
            "move_parts": move.parts,
            "why": move.why,
            "signal": sig.to_dict() if sig else None,
            "state": {k: v for k, v in self.state.to_dict().items()},
            "done": self.state.phase == "DONE",
            "card": self._card(move),
            "highlight_line": self.state.target_line if repair else None,
            "expect": self.expect,
            "leak_checks": spoken.leak_checks,
            "source": spoken.source,
        }
        self.events.append({"move": move.label, "signal": sig.kind if sig else None, "source": spoken.source})
        return out
