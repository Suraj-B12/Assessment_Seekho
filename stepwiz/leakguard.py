"""Leak guard: no tutor message may give away what the student has to find.

Checked on every draft from SPEAK (and on templates in tests):
  1. Numbers: any number in the draft (digits, fractions, decimals, subscripts like a₁₆,
     ordinals like 16th, number words like 'sixteen' / 'solah') that equals a forbidden
     value (the final answer) and was NOT already present in the allowed context
     (question, student's own lines, the move's content).
  2. Expressions: every maths chunk in the draft is parsed and compared with SymPy against
     the forbidden expressions (corrected step, general and instantiated), so disguises such
     as 'a + nd - d' or '3 + (n-1)*5' are caught too.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

import sympy as sp

from .understand import (
    _equal_any,
    build_math_context,
    extract_math,
    get,
    normalise,
    sym_map,
    to_sympy,
)

_EN_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
             "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_EN_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_EN_ORD = {"first": 1, "second": 2, "third": 3, "fifth": 5, "eighth": 8, "ninth": 9, "twelfth": 12}
_HI = {"ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "chhe": 6, "che": 6, "saat": 7,
       "aath": 8, "nau": 9, "das": 10, "gyarah": 11, "barah": 12, "baarah": 12, "terah": 13, "chaudah": 14,
       "pandrah": 15, "solah": 16, "satrah": 17, "atharah": 18, "unnis": 19, "bees": 20, "ikkis": 21, "bais": 22,
       "teis": 23, "chaubis": 24, "pachchis": 25, "chhabbis": 26, "sattais": 27, "atthais": 28, "untis": 29,
       "tees": 30, "chalis": 40, "pachas": 50, "sau": 100}


def number_words(text: str) -> list[sp.Number]:
    low = text.lower()
    out: list[sp.Number] = []
    words = re.findall(r"[a-z]+", low)
    for i, w in enumerate(words):
        base = re.sub(r"(th|vaan|van|va|wan|wa|vi|ve|ieth)$", "", w)
        for cand in (w, base, base + "e" if base.endswith("t") else base):
            if cand in _EN_UNITS:
                val = _EN_UNITS.index(cand)
                if i > 0 and words[i - 1] in _EN_TENS:
                    val += _EN_TENS[words[i - 1]]
                out.append(sp.Integer(val))
                break
            if cand in _EN_TENS:
                out.append(sp.Integer(_EN_TENS[cand]))
                break
        if w in _EN_ORD:
            out.append(sp.Integer(_EN_ORD[w]))
        if base in _HI and w not in {"do", "das", "sau", "ek"}:       # common words that collide with Hinglish
            out.append(sp.Integer(_HI[base]))
    return out


_NUM = re.compile(r"(?<![\d.])-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?")


def numbers_in(text: str) -> list[sp.Number]:
    t = normalise(text)
    out = []
    for m in _NUM.finditer(t):
        try:
            out.append(sp.nsimplify(m.group(0).replace(" ", "")))
        except Exception:
            continue
    return out + number_words(t)


@dataclass
class Forbidden:
    values: list[sp.Basic] = field(default_factory=list)        # e.g. [16]
    exprs: list[str] = field(default_factory=list)              # e.g. ['a_n = a + (n-1)*d', '78 = 3 + 5*(n-1)']
    allowed_numbers: list[sp.Basic] = field(default_factory=list)
    gt: Any = None

    def describe(self) -> dict:
        return {"values": [str(v) for v in self.values], "exprs": self.exprs}


@dataclass
class LeakReport:
    leaked: bool
    hits: list[str]


def _eq_num(a: sp.Basic, b: sp.Basic) -> bool:
    try:
        return abs(float(sp.N(a)) - float(sp.N(b))) < 1e-9
    except Exception:
        return False


def check(text: str, fb: Forbidden) -> LeakReport:
    hits: list[str] = []
    nums = numbers_in(text)
    for v in fb.values:
        if any(_eq_num(v, a) for a in fb.allowed_numbers):
            continue          # the value is already on the page (question / student's lines): can't leak by number
        if any(_eq_num(v, n) for n in nums):
            hits.append(f"value {v}")
    if fb.exprs:
        ctx = build_math_context(fb.gt or {}, None, None)
        targets = [o for o in (to_sympy(e) for e in fb.exprs) if o is not None]
        for chunk in extract_math(text):
            o = to_sympy(chunk)
            if o is None:
                continue
            if isinstance(o, sp.Tuple):
                o = sp.Equality(o[0], o[-1], evaluate=False)
            if isinstance(o, sp.Symbol) or (not isinstance(o, sp.Equality) and not o.free_symbols):
                continue          # a lone symbol or a plain number is handled by the value check
            if _equal_any(o, targets, ctx):
                hits.append(f"expr {chunk}")
    return LeakReport(leaked=bool(hits), hits=hits)


def instantiate(expr: str, gt: Any) -> Optional[str]:
    """Substitute the problem's knowns into a general step: a_n = a + (n-1)d -> 78 = 3 + 5*(n-1)."""
    o = to_sympy(expr)
    if o is None:
        return None
    unknowns = {sp.Symbol(str(u)) for u in (get(gt, "unknowns") or [])}
    knowns = {k: v for k, v in sym_map(get(gt, "knowns")).items() if k not in unknowns}
    if isinstance(o, sp.Tuple):
        o = sp.Equality(o[0], o[-1], evaluate=False)
    try:
        if isinstance(o, sp.Equality):
            s = sp.Equality(o.lhs.subs(knowns), o.rhs.subs(knowns), evaluate=False)
            if s.lhs == o.lhs and s.rhs == o.rhs:
                return None
            if sp.simplify(s.lhs - s.rhs) == 0:
                return None
            return f"{s.lhs} = {s.rhs}"
        s2 = o.subs(knowns)
        return None if s2 == o else str(s2)
    except Exception:
        return None


def forbidden_for(phase: str, move_name: str, gt: Any, diagnosis: Any, allowed_text: Iterable[str] = (),
                  extra_values: Iterable[Any] = ()) -> Forbidden:
    """What a message must not contain, given where we are in the session."""
    extra = []
    for v in extra_values:
        try:
            extra.append(sp.nsimplify(v))
        except Exception:
            pass
    values: list[sp.Basic] = []
    for s in get(gt, "solutions") or []:
        for v in sym_map(s).values():
            values.append(v)
    values.extend(extra)
    exprs: list[str] = []
    cs = get(diagnosis, "corrected_step")
    if cs:
        inst = instantiate(cs, gt)
        general_ok = move_name in ("ANALOGOUS_EXAMPLE", "BOTTOM_OUT_STEP")
        fixed = phase in ("CONTINUE", "TEACH_BACK", "CHALLENGE", "TRANSFER", "DONE")
        if not fixed and not general_ok:
            exprs.append(cs)
        if not fixed and inst and move_name != "BOTTOM_OUT_STEP":
            exprs.append(inst)
    solved = phase in ("TEACH_BACK", "CHALLENGE", "TRANSFER", "DONE") or move_name in ("TEACH_BACK", "RULE_CARD", "WRAP", "PRAISE_CORRECT")
    if solved:
        values = list(extra)
        exprs = []
    allowed: list[sp.Basic] = []
    for t in allowed_text:
        allowed.extend(numbers_in(t or ""))
    return Forbidden(values=values, exprs=exprs, allowed_numbers=allowed, gt=gt)
