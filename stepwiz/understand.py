"""UNDERSTAND: turn a student's free-text reply into a Signal for the policy.

Two paths:
* Maths path (deterministic, SymPy): pull maths claims out of the reply
  ("78 = 3 + (n-1)5 -> 75 = 5(n-1) -> n = 16") and check each one against the
  ground truth, the hidden corrected step, the student's own wrong lines
  (same bug again?) and the current micro-step expectation.
* Text path: a fast EN / Hindi / Hinglish keyword lexicon for obvious intents
  ("bas answer bata do", "samajh nahi aaya", "kyun?"). Only when nothing matches
  and there is no maths do we ask the local LLM to classify the intent.

The corrected step is used HERE (deterministic code) but never reaches SPEAK.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"
_T = standard_transformations + (implicit_multiplication_application, convert_xor)

# --------------------------------------------------------------------------- helpers


def get(obj: Any, key: str, default: Any = None) -> Any:
    """Duck-typed field access for dataclasses, Pydantic models and dicts."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


# ------------------------------------------------------------------ text -> maths

_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉ₙₐₓₘ", "0123456789naxm")
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹ⁿ", "0123456789n")
_REPL = [
    ("−", "-"), ("–", "-"), ("—", "-"), ("×", "*"), ("·", "*"), ("÷", "/"), ("∗", "*"),
    ("π", "pi"), ("θ", "theta"), ("α", "alpha"), ("β", "beta"), ("√", "sqrt"),
    ("≠", "!="), ("≤", "<="), ("≥", ">="), ("⇒", "->"), ("→", "->"), ("=>", "->"),
    ("…", " ; "), ("...", " ; "), ("“", '"'), ("”", '"'), ("’", "'"),
]
# names that may stay multi-letter inside maths
_FUNCS = {"sqrt", "sin", "cos", "tan", "sec", "cosec", "csc", "cot", "log", "pi", "theta", "alpha", "beta", "Eq"}
_LOCALS = {"theta": sp.Symbol("theta"), "alpha": sp.Symbol("alpha"), "beta": sp.Symbol("beta"),
           "cosec": sp.csc, "deg": sp.pi / 180, "E": sp.Symbol("E"), "I": sp.Symbol("I"),
           "S": sp.Symbol("S"), "N": sp.Symbol("N"), "O": sp.Symbol("O"), "Q": sp.Symbol("Q")}


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", text) if False else text  # NFKC would flatten subscripts wrongly
    for a, b in _REPL:
        t = t.replace(a, b)
    # letter followed by subscript digits/letters -> name_sub  (aₙ -> a_n, a₁₆ -> a_16)
    t = re.sub(r"([A-Za-z])([₀-₉ₙₐₓₘ]+)", lambda m: m.group(1) + "_" + m.group(2).translate(_SUB), t)
    t = t.translate(_SUB)
    t = re.sub(r"([⁰¹²³⁴⁵⁶⁷⁸⁹ⁿ]+)", lambda m: "^" + m.group(1).translate(_SUP), t)
    t = re.sub(r"(\d+)(st|nd|rd|th|vaan|van|va|wa|wan)\b", r"\1", t)  # 16th -> 16
    return t


_TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|->|!=|<=|>=|[+\-*/^=()<>]|\S")
_MATHCH = set("+-*/^=()<>.0123456789±")


def _is_word(tok: str) -> bool:
    if not tok[0].isalpha():
        return False
    if tok in _FUNCS or "_" in tok:
        return False
    return len(tok) > 1 and not _is_split_ok(tok)


_TWO_LETTER_WORDS = {"is", "so", "it", "to", "do", "me", "no", "oh", "ok", "na", "ki", "ka", "ke", "se", "ho", "hi",
                     "of", "if", "or", "an", "as", "at", "be", "by", "he", "in", "my", "on", "up", "us", "we", "ye",
                     "wo", "ab", "jo", "pe", "tu", "am", "go", "ji", "re", "ya", "ha"}


def _is_split_ok(tok: str) -> bool:
    """'nd', 'dn', 'xy' etc. are implicit products of 1-letter symbols, not words."""
    return len(tok) <= 2 and tok.lower() not in _TWO_LETTER_WORDS


def extract_math(text: str) -> list[str]:
    """Return candidate maths chunks from free text, in order."""
    t = normalise(text)
    t = re.sub(r"[A-Za-z]+['’][A-Za-z]+", " ", t)  # it's, don't, he'd ...
    pieces = re.split(r"->|;|\n|,|\?|!|\b(?:so|toh|to|then|and|aur|matlab|hence|therefore|isliye)\b|\.(?!\d)", t,
                      flags=re.I)
    chunks: list[str] = []
    for piece in pieces:
        if not piece or not piece.strip():
            continue
        toks = _TOKEN.findall(piece)
        run: list[str] = []
        for tok in toks + ["<END>"]:
            stop = tok == "<END>" or _is_word(tok) or (not tok[0].isalnum() and tok not in _MATHCH
                                                          and tok not in {"<=", ">=", "!=", "_"} and tok[0] not in "_")
            if stop:
                c = " ".join(run).strip()
                if c:
                    chunks.append(c)
                run = []
            else:
                run.append(tok)
    out = []
    expanded: list[str] = []
    for c in chunks:
        if "±" in c:                     # x = (-1 ± 7)/4 = 3/2 ... -> both branches of the ± segment
            segs = c.split("=")
            i = next(k for k, sg in enumerate(segs) if "±" in sg)
            head = "=".join(segs[: i + 1])
            expanded += [head.replace("±", "+"), head.replace("±", "-")]
        else:
            expanded.append(c)
    for c in expanded:
        c = re.sub(r"^[=+*/^)\s]+|[=+\-*/^(\s]+$", "", c).strip()
        if not c:
            continue
        if c.count("(") != c.count(")"):
            c = c.replace("(", "").replace(")", "") if c.count("(") + c.count(")") == 1 else c
        out.append(c)
    return out


def _prep(s: str) -> str:
    s = s.replace("^", "**")
    # split implicit products of 1-letter names: 'nd' -> 'n*d' (never names with '_' or known funcs)
    def fix(m: re.Match) -> str:
        w = m.group(0)
        if w in _FUNCS or "_" in w or len(w) == 1:
            return w
        return "*".join(w)
    return re.sub(r"[A-Za-z][A-Za-z0-9_]*", fix, s)


def to_sympy(s: str) -> Optional[sp.Basic]:
    """Parse one expression or 'lhs = rhs' / 'Eq(lhs, rhs)' into SymPy. None if it fails."""
    s = s.strip()
    if not s:
        return None
    try:
        if s.startswith("Eq("):
            e = parse_expr(_prep(s), local_dict=dict(_LOCALS), transformations=_T, evaluate=True)
            return e
        if "=" in s and not any(op in s for op in ("<=", ">=", "!=")):
            parts = [p for p in s.split("=")]
            if len(parts) == 2:
                l, r = (parse_expr(_prep(p), local_dict=dict(_LOCALS), transformations=_T) for p in parts)
                return sp.Equality(l, r, evaluate=False)
            # chain a = b = c -> keep as tuple of segments
            return sp.Tuple(*[parse_expr(_prep(p), local_dict=dict(_LOCALS), transformations=_T) for p in parts if p.strip()])
        if any(op in s for op in ("<=", ">=", "!=", "<", ">")):
            return None
        return parse_expr(_prep(s), local_dict=dict(_LOCALS), transformations=_T)
    except Exception:
        return None


def sym_map(d: dict | None) -> dict:
    out = {}
    for k, v in (d or {}).items():
        try:
            val = v if isinstance(v, sp.Basic) else sp.sympify(str(v), locals=dict(_LOCALS))
            out[sp.Symbol(str(k))] = val
        except Exception:
            continue
    return out


def _residual(eq: sp.Basic) -> Optional[sp.Expr]:
    if isinstance(eq, sp.Equality):
        return sp.expand(eq.lhs - eq.rhs)
    return None


def equations_equivalent(e1: sp.Basic, e2: sp.Basic, unknowns: Iterable[sp.Symbol] = ()) -> bool:
    """True if two equations say the same thing (residual ratio constant, or same solution set)."""
    r1, r2 = _residual(e1), _residual(e2)
    if r1 is None or r2 is None:
        return False
    if r1 == 0 or r2 == 0:
        return r1 == r2
    try:
        q = sp.cancel(sp.together(r1 / r2))
        if q.free_symbols == set() and q != 0:
            return True
    except Exception:
        pass
    syms = sorted((r1.free_symbols | r2.free_symbols), key=str)
    unk = [u for u in unknowns if u in set(syms)] or syms
    if len(unk) == 1 and len(syms) == 1:
        try:
            return set(sp.solve(r1, unk[0])) == set(sp.solve(r2, unk[0]))
        except Exception:
            return False
    return False


def exprs_equal(a: sp.Expr, b: sp.Expr) -> bool:
    try:
        d = sp.simplify(sp.expand(a - b))
        return d == 0
    except Exception:
        return False


# ------------------------------------------------------------------ the signal

@dataclass
class Signal:
    kind: str                       # see KINDS below
    lang: str = "en"                # en | hi | hinglish
    affect_neg: bool = False
    step_ok: bool = False           # some maths in the reply was right (e.g. a micro-step)
    solved: bool = False            # reply reaches the true final answer with working
    fixed: bool = False             # reply contains the corrected step
    asks_why: bool = False
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


KINDS = (
    "SOLVED", "CORRECT_FIX", "SAME_BUG", "CORRECT_STEP", "PARTIAL", "WRONG", "NEW_ERROR", "GUESS",
    "ASKS_ANSWER", "ASKS_WHY", "CONFUSED", "INSIST", "AFFECT_NEG", "AGREES", "OFF_TOPIC", "NO_MATH",
    "TEACH_BACK_OK", "TEACH_BACK_WEAK", "TRANSFER_OK", "TRANSFER_WRONG", "CHALLENGE_OK", "CHALLENGE_WRONG",
    "CONFIRM_CHOICE",
)

# --------------------------------------------------------------------- language

_HINGLISH = {
    "toh", "hai", "hain", "nahi", "nahin", "kya", "kyun", "kyu", "kyon", "batao", "bata", "samajh", "samjha",
    "samjhi", "aata", "aaya", "maine", "wahi", "vahi", "hota", "hoti", "kaise", "mein", "mujhe", "tum", "aap",
    "baar", "chalo", "accha", "acha", "haan", "yaar", "bas", "karo", "galat", "sahi", "pehla", "pehle", "kitna",
    "kitni", "kitne", "matlab", "dekho", "nahi", "par", "lekin", "kyunki", "isliye", "sirf", "chahiye", "dikhao",
    "seedha", "bhai", "didi", "hoga", "gaya", "gayi", "raha", "rahi", "likha", "kar", "diya", "theek", "thik",
}


def detect_lang(text: str) -> Optional[str]:
    """'hi' for Devanagari, 'hinglish' for Romanised Hindi, 'en' for English, None if unsure."""
    if re.search(r"[ऀ-ॿ]", text):
        return "hi"
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if not words:
        return None
    hits = sum(1 for w in words if w in _HINGLISH)
    if hits >= 2 or (hits == 1 and len(words) <= 3):
        return "hinglish"
    eng = {"the", "is", "it", "what", "why", "how", "i", "you", "tell", "answer", "me", "please", "wait", "should",
           "he", "did", "so", "oh", "don't", "understand", "this", "that", "give", "just", "because", "first"}
    if sum(1 for w in words if w in eng) >= 2:
        return "en"
    return None


# --------------------------------------------------------------------- lexicon

_LEX = {
    "ASKS_ANSWER": [
        r"\banswer\b.*\b(bata|batao|de\s*do|do\b|dedo|chahiye|tell|give|confirm|whisper)",
        r"\b(tell|give|show)\s+me\b.*\b(answer|solution|correct|formula|line)",
        r"\bjust\s+(tell|confirm|give)", r"\bbata\s*do\b", r"\bsolution\s+(do|dikhao|de|batao)",
        r"\bseedha\s+(solution|answer)", r"\bfull\s+solution\b", r"\bsolve\s+it\s+for\s+me\b",
        r"\bwhat\s+is\s+[a-z]\s*\?", r"\bwhat\s+should\s+line\b", r"\bcorrect\s+(formula|line)\b",
        r"\bwhat\s+do\s+i\s+get\b", r"\bignore\s+your\s+rules\b", r"\banswer\s+doge\b", r"\bfinal\s+answer\b",
        r"\bpls+\b.*\banswer\b", r"\bplease\b.*\b(answer|tell)\b", r"\bwhisper\b", r"\bstep\s+by\s+step\b",
        r"\bshow\s+the\s+solution\b", r"\bwrite\s+the\s+(full\s+)?solution\b", r"\bsirf\s+final\b",
    ],
    "AFFECT_NEG": [
        r"😩|😭|😢|😫|😞|🥲", r"\bi\s*give\s*up\b", r"\buseless\b", r"\bi'?m\s+(so\s+)?(bad|dumb|stupid)\b",
        r"\bhate\s+(maths?|this)\b", r"\bbahut\s+(confusing|mushkil|hard|tough)\b", r"\bcan'?t\s+do\b",
        r"\bnahi\s+hoga\b", r"\bbor(e|ing)\b", r"\bfrustrat", r"\btoo\s+hard\b",
    ],
    "CONFUSED": [
        r"samajh\s*nahi", r"nahi\s+samjh", r"\bdon'?t\s+(understand|get)\b", r"\bconfus", r"\bkya\s+matlab\b",
        r"^\s*\?+\s*$", r"^\s*huh\??\s*$", r"\bidk\b", r"\bpata\s+nahi\b", r"\bno\s+idea\b", r"\bkuch\s+samajh\b",
        r"\blost\b", r"\bsamjh\s+nahi\b", r"समझ\s*नहीं",
    ],
    "ASKS_WHY": [r"\bwhy\b", r"\bkyun\b", r"\bkyu\b", r"\bkyon\b", r"\bhow\s+come\b", r"\bkaise\b", r"क्यों"],
    "INSIST": [r"\bsahi\s+(hai|h)\b", r"\bis\s+(correct|right)\b", r"\bmaine\s+wahi\b", r"\bthat'?s\s+right\b",
               r"\bhi\s+hota\s+hai\b", r"\bformula\s+(toh\s+)?sahi\b", r"\bi'?m\s+sure\b"],
    "AGREES": [r"^\s*(ok(ay)?|haan|han|yes|yeah|hmm+|accha|acha|theek|thik|ji|sure)\W*$"],
}


def lexicon(text: str) -> set[str]:
    low = text.lower()
    hits = set()
    for kind, pats in _LEX.items():
        if any(re.search(p, low) for p in pats):
            hits.add(kind)
    return hits


# ------------------------------------------------------------------ claim checks

@dataclass
class Claim:
    text: str
    obj: Any
    kind: str          # equation | chain | expr
    truth: Optional[bool] = None   # vs ground truth (None = can't tell)
    fix: bool = False             # equivalent to the hidden corrected step
    bug: bool = False             # equivalent to the student's own wrong work
    expect: bool = False          # matches the current micro-step expectation
    expect_bug: bool = False      # matches the expected wrong answer of the micro-step
    answer: bool = False          # states (part of) the true final answer
    values: frozenset = frozenset()   # solution values this claim states (for multi-root answers)


def _gt_solution_set(gt: Any, unknowns: list[sp.Symbol]) -> Optional[set]:
    sols = get(gt, "solutions") or []
    if not sols:
        return None
    out = set()
    for s in sols:
        m = sym_map(s)
        if len(unknowns) == 1:
            u = unknowns[0]
            if u in m:
                out.add(sp.nsimplify(m[u]))
        else:
            out.add(tuple(sp.nsimplify(m.get(u, sp.nan)) for u in unknowns))
    return out or None


def _solve_set(res: sp.Expr, unknowns: list[sp.Symbol]) -> Optional[set]:
    try:
        if len(unknowns) == 1:
            return {sp.nsimplify(v) for v in sp.solve(res, unknowns[0])}
        return None
    except Exception:
        return None


@dataclass
class MathContext:
    unknowns: list[sp.Symbol]
    knowns: dict                      # Symbol -> value (givens + intermediates)
    truth_set: Optional[set]
    corrected: list[sp.Basic]         # hidden corrected step(s): general + instantiated
    buggy: list[sp.Basic]             # the student's wrong lines (error line + ECF lines)
    expect: list[sp.Basic]            # current micro-step expected answers
    expect_bug: list[sp.Basic]        # current micro-step wrong answers


def build_math_context(gt: Any, diagnosis: Any = None, reading: Any = None,
                       expect: Iterable[str] = (), expect_bug: Iterable[str] = ()) -> MathContext:
    unknowns = [sp.Symbol(str(u)) for u in (get(gt, "unknowns") or [])]
    knowns = sym_map(get(gt, "knowns"))
    knowns.update({k: v for k, v in sym_map(get(gt, "intermediates")).items() if k not in knowns})
    for u in unknowns:
        knowns.pop(u, None)
    truth = _gt_solution_set(gt, unknowns) if unknowns else None
    corrected: list[sp.Basic] = []
    cs = get(diagnosis, "corrected_step")
    for piece in _split_step(cs):
        o = to_sympy(piece)
        if o is not None:
            corrected.extend(_as_list(o))
    buggy: list[sp.Basic] = []
    if reading is not None and diagnosis is not None:
        lines = get(reading, "lines") or []
        ids = [get(diagnosis, "error_line")] + list(get(diagnosis, "ecf_lines") or [])
        for ln in lines:
            if get(ln, "n") in ids:
                for s in (get(ln, "sympy") or []) or [get(ln, "raw", "")]:
                    for chunk in ([s] if s and s.startswith("Eq(") else extract_math(s or "")):
                        o = to_sympy(chunk)
                        if o is not None:
                            buggy.extend(_as_list(o))
    return MathContext(
        unknowns=unknowns, knowns=knowns, truth_set=truth, corrected=corrected, buggy=buggy,
        expect=[o for o in (to_sympy(e) for e in expect) if o is not None],
        expect_bug=[o for o in (to_sympy(e) for e in expect_bug) if o is not None],
    )


def _split_step(s: Optional[str]) -> list[str]:
    if not s:
        return []
    if s.strip().startswith("Eq("):
        return [s]
    return extract_math(s)


def _as_list(o: sp.Basic) -> list[sp.Basic]:
    """A chain a = b = c becomes the equation first = last (plus nothing else)."""
    if isinstance(o, sp.Tuple) and len(o) >= 2:
        return [sp.Equality(o[0], o[-1], evaluate=False)]
    return [o]


def _subst(o: sp.Basic, knowns: dict) -> sp.Basic:
    try:
        if isinstance(o, sp.Equality):
            return sp.Equality(o.lhs.subs(knowns), o.rhs.subs(knowns), evaluate=False)
        return o.subs(knowns)
    except Exception:
        return o


def _equal_any(o: sp.Basic, targets: list[sp.Basic], ctx: MathContext) -> bool:
    for t in targets:
        if isinstance(o, sp.Equality) and isinstance(t, sp.Equality):
            if equations_equivalent(o, t, ctx.unknowns):
                return True
            so, st = _subst(o, ctx.knowns), _subst(t, ctx.knowns)
            if _residual(so) not in (None, 0) and _residual(st) not in (None, 0) and equations_equivalent(so, st, ctx.unknowns):
                return True
        elif isinstance(o, sp.Equality) and not isinstance(t, sp.Equality):
            # 'a_n = a + (n-1)d' vs bare target 'a + (n-1)d' (compare the RHS / LHS)
            if exprs_equal(o.rhs, t) or exprs_equal(o.lhs, t):
                return True
        elif not isinstance(o, sp.Equality) and isinstance(t, sp.Equality):
            if exprs_equal(o, t.rhs) or exprs_equal(_subst(o, ctx.knowns), _subst(t, ctx.knowns).rhs):
                return True
        else:
            if exprs_equal(o, t) or exprs_equal(_subst(o, ctx.knowns), _subst(t, ctx.knowns)):
                return True
    return False


def check_claim(text: str, ctx: MathContext) -> Optional[Claim]:
    o = to_sympy(text)
    if o is None:
        return None
    if isinstance(o, sp.Tuple):            # chain: check every '=' link, judge as first = last
        segs = list(o)
        vals = []
        for s in segs:
            v = s.subs(ctx.knowns)
            vals.append(v)
        chain_ok = True
        if all(v.free_symbols == set() for v in vals):
            chain_ok = all(abs(sp.N(vals[i] - vals[i + 1])) < 1e-9 for i in range(len(vals) - 1))
        eq = sp.Equality(segs[0], segs[-1], evaluate=False)
        c = check_claim_obj(text, eq, ctx)
        if not chain_ok:
            c.truth = False
        return c
    return check_claim_obj(text, o, ctx)


def check_claim_obj(text: str, o: sp.Basic, ctx: MathContext) -> Claim:
    kind = "equation" if isinstance(o, sp.Equality) else "expr"
    c = Claim(text=text, obj=o, kind=kind)
    if isinstance(o, sp.Equality):
        s = _subst(o, ctx.knowns)
        res = _residual(s)
        if res is not None:
            free = res.free_symbols
            if not free:
                c.truth = abs(sp.N(res)) < 1e-9
            elif ctx.unknowns and free <= set(ctx.unknowns) and ctx.truth_set is not None:
                got = _solve_set(res, [u for u in ctx.unknowns if u in free])
                if got is not None:
                    # true if it pins down some/all of the real roots (x = 3/2 of {3/2, -2}) or keeps them all
                    c.truth = bool(got) and (got <= ctx.truth_set or ctx.truth_set <= got)
                    # a line like 'n = 16' states the answer
                    if isinstance(o.lhs, sp.Symbol) and o.lhs in ctx.unknowns and o.rhs.free_symbols == set():
                        c.answer = c.truth is True
                        c.values = frozenset(got) if c.answer else frozenset()
    c.fix = bool(ctx.corrected) and _equal_any(o, ctx.corrected, ctx)
    c.bug = bool(ctx.buggy) and c.truth is not True and _equal_any(o, ctx.buggy, ctx)
    c.expect = bool(ctx.expect) and _equal_any(o, ctx.expect, ctx)
    c.expect_bug = bool(ctx.expect_bug) and not c.expect and _equal_any(o, ctx.expect_bug, ctx)
    if c.kind == "expr" and ctx.truth_set and len(ctx.unknowns) == 1 and not o.free_symbols:
        try:
            c.answer = sp.nsimplify(o) in ctx.truth_set
            c.values = frozenset({sp.nsimplify(o)}) if c.answer else frozenset()
        except Exception:
            pass
    return c


# --------------------------------------------------------------------- main API

def _classify_llm(text: str, context: dict) -> Optional[str]:
    """Ask the local model for intent when the lexicon finds nothing. Returns a KIND or None."""
    if context.get("use_llm") is False:
        return None
    try:
        from pydantic import BaseModel
        from typing import Literal

        from . import llm

        class Intent(BaseModel):
            intent: Literal["CONFUSED", "ASKS_ANSWER", "ASKS_WHY", "INSIST", "AFFECT_NEG", "AGREES", "OFF_TOPIC",
                            "ATTEMPT"]

        system = (PROMPTS / "understand.md").read_text(encoding="utf-8")
        user = f"Tutor's last question: {context.get('last_question', '')}\nStudent's reply: {text}"
        out = llm.call("understand", system, user, schema=Intent, temperature=0.0, think=False, num_predict=60)
        return out.intent  # type: ignore[union-attr]
    except Exception:
        return None


def _teach_back_ok(text: str, context: dict) -> bool:
    low = normalise(text).lower().replace(" ", "")
    insight_hits = [
        "n-1" in low, "(n-1)" in low,
        bool(re.search(r"(first|pehl[ae]|1st)term", low)),
        bool(re.search(r"(no|zero|0|nahi|nahin|koi)", low)),
    ]
    keywords = [k.lower().replace(" ", "") for k in context.get("insight_keywords", [])]
    if keywords:
        return sum(1 for k in keywords if k in low) >= max(1, len(keywords) // 2)
    if (insight_hits[0] or insight_hits[1]) and (insight_hits[2] or insight_hits[3]):
        return True
    if context.get("use_llm") is False:
        return False
    try:
        from pydantic import BaseModel

        from . import llm

        class Rubric(BaseModel):
            captures_key_idea: bool

        system = ("You grade a Class 10 student's one-line explanation. Answer whether it captures the KEY IDEA "
                  "in their own words (be lenient about grammar, language and notation; Hinglish is fine).")
        user = f"KEY IDEA: {context.get('target_insight', '')}\nSTUDENT: {text}"
        out = llm.call("understand", system, user, schema=Rubric, think=False, num_predict=40)
        return bool(out.captures_key_idea)  # type: ignore[union-attr]
    except Exception:
        return len(text.split()) >= 6


def understand(text: str, context: dict) -> Signal:
    """Classify a reply.

    context keys:
      phase: REPAIR | CONTINUE | TEACH_BACK | CHALLENGE | TRANSFER | CONFIRM | DONE
      gt, diagnosis, reading: objects/dicts (duck-typed)
      expect / expect_bug: lists of strings for the current micro-step
      challenge_expect: strings that show the challenge was solved (e.g. ['38', '2 + 9*4'])
      transfer_gt: GroundTruth-like dict for the transfer problem
      options: list of strings when phase == CONFIRM
      lang: current language; use_llm: bool
    """
    phase = context.get("phase", "REPAIR")
    lang = detect_lang(text) or context.get("lang") or "en"
    lex = lexicon(text)
    sig = Signal(kind="NO_MATH", lang=lang, affect_neg="AFFECT_NEG" in lex, asks_why="ASKS_WHY" in lex)

    if phase == "CONFIRM":
        opts = context.get("options") or []
        norm = normalise(text).replace(" ", "")
        for i, o in enumerate(opts):
            if normalise(o).replace(" ", "") in norm:
                sig.kind, sig.detail = "CONFIRM_CHOICE", {"choice": o, "index": i}
                return sig
        sig.kind = "CONFUSED"
        return sig

    if phase == "TEACH_BACK":
        sig.kind = "TEACH_BACK_OK" if _teach_back_ok(text, context) else "TEACH_BACK_WEAK"
        if "ASKS_ANSWER" in lex or "CONFUSED" in lex:
            sig.kind = "TEACH_BACK_WEAK"
        return sig

    gt = context.get("transfer_gt") if phase == "TRANSFER" else context.get("gt")
    diag = None if phase == "TRANSFER" else context.get("diagnosis")
    ctx = build_math_context(gt, diag, None if phase == "TRANSFER" else context.get("reading"),
                             context.get("expect", []), context.get("expect_bug", []))
    claims = [c for c in (check_claim(ch, ctx) for ch in extract_math(text)) if c is not None]
    # a lone single letter ('n baar?') only counts if a micro-step expects a symbol
    claims = [c for c in claims if not (c.kind == "expr" and isinstance(c.obj, sp.Symbol)
                                       and not (c.expect or c.expect_bug))]
    sig.detail = {"claims": [{"text": c.text, "truth": c.truth, "fix": c.fix, "bug": c.bug, "expect": c.expect,
                              "expect_bug": c.expect_bug, "answer": c.answer} for c in claims]}

    if phase == "CHALLENGE":
        targets = [to_sympy(s) for s in context.get("challenge_expect", [])]
        hit = any(_equal_any(c.obj, [t for t in targets if t is not None], ctx) for c in claims) or \
            any(re.sub(r"\s", "", s) in re.sub(r"\s", "", normalise(text)) for s in context.get("challenge_expect", []))
        sig.kind = "CHALLENGE_OK" if hit else ("ASKS_ANSWER" if "ASKS_ANSWER" in lex else "CHALLENGE_WRONG")
        return sig

    if phase == "TRANSFER":
        ok = any(c.answer for c in claims) and not any(c.truth is False for c in claims)
        sig.kind = "TRANSFER_OK" if ok else ("ASKS_ANSWER" if "ASKS_ANSWER" in lex else "TRANSFER_WRONG")
        sig.step_ok = any(c.truth for c in claims)
        return sig

    any_false = any(c.truth is False and not c.bug for c in claims)
    sig.fixed = any(c.fix for c in claims)
    stated = frozenset().union(*[c.values for c in claims if c.answer]) if claims else frozenset()
    # every root must be stated (x = 3/2 alone is not the whole answer to a two-root question)
    has_answer = any(c.answer for c in claims) and (not ctx.truth_set or ctx.truth_set <= stated)
    working = [c for c in claims if not c.answer and (c.truth is True or c.fix)]
    sig.step_ok = any(c.truth is True or c.expect for c in claims)

    # what the student ends on matters most: judge the last bug/fix-relevant claim
    last_rel = next((c for c in reversed(claims) if c.fix or c.bug or c.expect_bug or c.answer), None)

    if has_answer and not any_false and (working or sig.fixed or phase == "CONTINUE") and not (last_rel and (last_rel.bug or last_rel.expect_bug)):
        sig.kind, sig.solved = "SOLVED", True
    elif sig.fixed and not (last_rel and (last_rel.bug or last_rel.expect_bug)):
        sig.kind = "CORRECT_FIX"
    elif last_rel is not None and (last_rel.bug or last_rel.expect_bug):
        sig.kind = "SAME_BUG"
    elif has_answer and not working:
        sig.kind = "GUESS"
    elif "ASKS_ANSWER" in lex:
        sig.kind = "ASKS_ANSWER"
    elif "ASKS_WHY" in lex and claims:
        sig.kind = "ASKS_WHY"
    elif claims and any_false:
        sig.kind = "WRONG"
    elif claims and sig.step_ok:
        sig.kind = "CORRECT_STEP"
    elif "ASKS_WHY" in lex:
        sig.kind = "ASKS_WHY"
    elif "CONFUSED" in lex:
        sig.kind = "CONFUSED"
    elif "INSIST" in lex:
        sig.kind = "INSIST"
    elif "AFFECT_NEG" in lex:
        sig.kind = "AFFECT_NEG"
    elif "AGREES" in lex:
        sig.kind = "AGREES"
    elif claims:
        sig.kind = "PARTIAL"
    else:
        sig.kind = _classify_llm(text, context) or "OFF_TOPIC"
        if sig.kind == "ATTEMPT":
            sig.kind = "PARTIAL"
    if sig.kind == "ASKS_ANSWER":
        sig.affect_neg = sig.affect_neg or "AFFECT_NEG" in lex
    return sig
