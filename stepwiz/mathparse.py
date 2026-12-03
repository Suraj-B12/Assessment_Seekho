"""Turn a transcribed notebook line into SymPy claims.

The VLM gives us `Line.sympy` (plain text, '=' kept, e.g. "D = 1 - 4*(2)*(-6) = 1 - 48 = -47")
and `Line.raw` (unicode as written). We never trust either blindly:

* unicode maths is normalised (− × ÷ ² ³ √ π θ ° ≤ ≥ ± sin²θ cosec aₙ ...)
* we split on top-level '=' ourselves (SymPy collapses Eq(49, -47) to False)
* a line can hold several claims ("a = 3, d = 8 - 3 = 5"), an 'or' / '±' disjunction
  ("x = 3 or x = -2", "x = (-1 ± 7)/4"), or be a continuation ("= 7 + 76")
* every SymPy operation that can blow up runs in a worker thread with a timeout
  (Windows has no signal.alarm), and we never call unbounded simplify().
"""
from __future__ import annotations

import concurrent.futures as cf
import random
import re
import string
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import mpmath
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    rationalize,
    standard_transformations,
)

TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor, rationalize)
_EXEC = cf.ThreadPoolExecutor(max_workers=16, thread_name_prefix="sympy")


def with_timeout(fn: Callable, *args: Any, timeout: float = 2.0, default: Any = None, **kw: Any) -> Any:
    """Run fn in a worker thread; return `default` on timeout or on any exception."""
    fut = _EXEC.submit(fn, *args, **kw)
    try:
        return fut.result(timeout=timeout)
    except Exception:
        return default


# --------------------------------------------------------------------------- symbols
DEG = sp.pi / 180
GREEK = ["alpha", "beta", "gamma", "delta", "theta", "phi", "lamda", "mu", "sigma", "omega", "epsilon", "psi", "rho", "tau"]
TRIG = ("sin", "cos", "tan", "cot", "sec", "csc")
LHS, RHS = sp.Symbol("LHS"), sp.Symbol("RHS")


def _build_locals() -> dict:
    d: dict[str, Any] = {
        "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "cot": sp.cot, "sec": sp.sec, "csc": sp.csc,
        "cosec": sp.csc, "sqrt": sp.sqrt, "log": sp.log, "Abs": sp.Abs, "pi": sp.pi, "deg": DEG,
        "Rational": sp.Rational, "Integer": sp.Integer, "Float": sp.Float,
        "LHS": LHS, "RHS": RHS,
    }
    for ch in string.ascii_letters:
        d[ch] = sp.Symbol(ch)
    for g in GREEK:
        d[g] = sp.Symbol(g)
    return d


LOCALS = _build_locals()
ANGLE_NAMES = {"A", "B", "C", "P", "Q", "theta", "alpha", "beta", "phi"}


def sym(name: str) -> sp.Symbol:
    return LOCALS[name] if isinstance(LOCALS.get(name), sp.Symbol) else sp.Symbol(name)


# --------------------------------------------------------------------------- normalisation
_SUP = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9", "⁻": "-", "ⁿ": "n"}
_SUB = {"₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
        "ₙ": "n", "ₖ": "k", "ₘ": "m", "ᵣ": "r", "ₐ": "a"}
_GREEK_UNI = {"θ": "theta", "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "φ": "phi", "ϕ": "phi",
              "λ": "lamda", "μ": "mu", "σ": "sigma", "ω": "omega", "ε": "epsilon", "ψ": "psi", "ρ": "rho", "τ": "tau",
              "π": "pi", "Π": "pi"}
_KEEP_WORDS = {"sin", "cos", "tan", "cot", "sec", "csc", "cosec", "sqrt", "log", "deg", "pi", "Abs",
               "LHS", "RHS", "Rational"} | set(GREEK)
_UNITS = r"(?:sq\.?\s*units?|units?|cm\^?\*?\*?[23]?|cm²|cm³|m²|m³|km|kg|metres?|meters?|m|rs\.?|₹|°c)"


def _replace_sup(s: str) -> str:
    out, i = [], 0
    while i < len(s):
        if s[i] in _SUP:
            j = i
            while j < len(s) and s[j] in _SUP:
                j += 1
            out.append("**(" + "".join(_SUP[c] for c in s[i:j]) + ")" if j - i > 1 else "**" + _SUP[s[i]])
            i = j
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _replace_sub(s: str) -> str:
    out, i = [], 0
    while i < len(s):
        if s[i] in _SUB:
            j = i
            while j < len(s) and s[j] in _SUB:
                j += 1
            out.append("_" + "".join(_SUB[c] for c in s[i:j]))
            i = j
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _balanced(s: str, i: int) -> int:
    """s[i] == '('; return index just past the matching ')'."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "(":
            depth += 1
        elif s[j] == ")":
            depth -= 1
            if depth == 0:
                return j + 1
    return len(s)


_FN_RE = re.compile(r"(?<![A-Za-z_])(sin|cos|tan|cot|sec|cosec|csc)(?![a-z])")


def _fix_trig(s: str) -> str:
    """sin²θ -> sin(theta)**2, sin^2 A -> sin(A)**2, sin 30*deg -> sin(30*deg), sinA -> sin(A)."""
    out, pos = [], 0
    for m in _FN_RE.finditer(s):
        if m.start() < pos:
            continue
        out.append(s[pos:m.start()])
        fn = "csc" if m.group(1) == "cosec" else m.group(1)
        i = m.end()
        power = ""
        pm = re.match(r"\s*(?:\*\*|\^)\s*\(?(\d+)\)?", s[i:])
        if pm:
            power, i = pm.group(1), i + pm.end()
        while i < len(s) and s[i] == " ":
            i += 1
        if i < len(s) and s[i] == "(":
            j = _balanced(s, i)
            arg = s[i + 1:j - 1]
        else:
            am = re.match(r"(\(?\d+(?:\.\d+)?\*deg\)?|\d+(?:\.\d+)?|[A-Za-z]+(?:_\w+)?)", s[i:])
            if not am:
                out.append(s[m.start():i])
                pos = i
                continue
            arg = am.group(1)
            j = i + am.end()
            # 'sinA' style: only take a greek word or a single letter (+subscript)
            if re.fullmatch(r"[A-Za-z]+", arg) and arg not in GREEK and len(arg) > 1:
                arg, j = arg[0], i + 1
        out.append(f"{fn}({_fix_trig(arg)})" + (f"**{power}" if power else ""))
        pos = j
    out.append(s[pos:])
    return "".join(out)


def _fix_sqrt(s: str) -> str:
    s = s.replace("√(", "sqrt(")
    s = re.sub(r"√\s*(\d+(?:\.\d+)?|[A-Za-z](?:_\w+)?)", r"sqrt(\1)", s)
    return s.replace("√", "sqrt")


def _ordinal(m: re.Match) -> str:
    num, suf = m.group(1), m.group(2).lower()
    last2, last = int(num) % 100, int(num) % 10
    want = "th" if 11 <= last2 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(last, "th")
    return num if suf == want else m.group(0)


def normalize(text: str) -> str:
    """Unicode notebook maths -> SymPy-parseable text (one line, claims still joined)."""
    s = text.strip()
    s = s.replace("या", " or ").replace("तथा", " , ").replace("और", " , ")
    s = re.sub(r"[ऀ-ॿ]+", " ", s)                       # Devanagari words (माना, अतः)
    for a, b in {"−": "-", "–": "-", "—": "-", "×": "*", "·": "*", "∙": "*", "⋅": "*", "÷": "/",
                 "≤": "<=", "≥": ">=", "≠": "!=", "⩽": "<=", "⩾": ">=", "∴": " ", "∵": " ",
                 "⇒": " ; ", "=>": " ; ", "→": " ; ", "⟹": " ; ", "∓": "-+", "′": "'", "：": ":",
                 "[": "(", "]": ")", "{": "(", "}": ")", " ": " ", "…": "...", "⋯": "..."}.items():
        s = s.replace(a, b)
    for a, b in _GREEK_UNI.items():
        s = s.replace(a, f" {b} ")
    s = _replace_sup(s)
    s = _replace_sub(s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*°", r"(\1*deg)", s)
    s = s.replace("°", "*deg")
    s = _fix_sqrt(s)
    s = re.sub(r"(?i)\b(\d+)\s*(?:st|nd|rd|th)\s+term\b", r"\1", s)
    s = re.sub(r"\b(\d+)(st|nd|rd|th)\b", _ordinal, s)
    s = re.sub(r"(?i)\bans(?:wer)?\b\s*:?", " ; ", s)
    s = re.sub(r"\bP\s*\(\s*(not\s+)?([A-Z])\s*'?\s*\)", lambda m: "P_" + ("not" if m.group(1) else "") + m.group(2), s)
    # labels: "(1)", "1.", "...(i)", "(i) - (ii):"
    s = re.sub(r"\.{2,}\s*\(\s*[ivx]+\s*\)", " ", s)
    s = re.sub(r"^[^=:]*\(\s*[ivx]+\s*\)[^=:]*:", " ", s)
    s = re.sub(r"^\s*\(\s*\d+\s*\)\s*", "", s)
    s = re.sub(r"(?i)\b(ans(?:wer)?|therefore|hence|thus|so|now|let|given|we\s+get|then)\b\s*:?", " ", s)
    s = re.sub(r"(\d)\s*" + _UNITS + r"\s*$", r"\1", s, flags=re.I)
    # x2 / a20 written without subscript  ->  x_2 / a_20   (single letter followed by digits)
    s = re.sub(r"(?<![A-Za-z0-9_.])([A-Za-z])(\d+)(?![\d.(])", r"\1_\2", s)
    s = _fix_trig(s)
    # drop leftover English words (no real roots, term, ...), keep maths names
    def _word(m: re.Match) -> str:
        w = m.group(0)
        return w if (w in _KEEP_WORDS or w.lower() in ("or", "and")) else " "
    s = re.sub(r"(?<![A-Za-z_])[A-Za-z]{3,}(?![A-Za-z_(])", _word, s)
    s = re.sub(r"(?<![A-Za-z_])[A-Za-z]{3,}(?=\()", lambda m: m.group(0) if m.group(0) in _KEEP_WORDS else " ", s)
    s = re.sub(r"(?<![A-Za-z_])(?:no|is|of|to|as|by|be|if|it|on|at|we|an|are)(?![A-Za-z_(])", " ", s)
    s = s.replace(":", " ")
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------------------- claims
REL_OPS = ["<=", ">=", "!=", "<", ">", "="]


@dataclass
class Claim:
    text: str
    op: str = "="                      # '=', '<', '>', '<=', '>=', '!=', '' (bare expression)
    segs: list = field(default_factory=list)    # evaluated SymPy exprs (chain segments)
    usegs: list = field(default_factory=list)   # unevaluated versions (structure for culprit / replay)
    seg_texts: list = field(default_factory=list)
    cont: bool = False                 # line starts with '=' (continues previous line)
    alts: list = field(default_factory=list)   # disjunction: ± branches / 'or' / answer list
    alt_kind: str = ""                 # 'pm' | 'or'

    @property
    def is_disjunction(self) -> bool:
        return bool(self.alts)

    def free(self) -> set:
        out: set = set()
        for c in (self.alts or [self]):
            for e in c.segs:
                out |= getattr(e, "free_symbols", set())
        return out


def _split_top(s: str, seps: list[str]) -> list[str]:
    parts, depth, cur, i = [], 0, [], 0
    while i < len(s):
        ch = s[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if depth == 0:
            hit = next((sep for sep in seps if s.startswith(sep, i)), None)
            if hit:
                parts.append("".join(cur))
                cur = []
                i += len(hit)
                continue
        cur.append(ch)
        i += 1
    parts.append("".join(cur))
    return parts


def _split_rel(s: str) -> tuple[str, list[str]]:
    """Split on top-level relation operators. Returns (op, segments)."""
    depth, i, cuts, ops = 0, 0, [], []
    while i < len(s):
        ch = s[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0:
            for op in REL_OPS:
                if s.startswith(op, i):
                    if op == "=" and i + 1 < len(s) and s[i + 1] == "=":   # '==' -> '='
                        cuts.append((i, i + 2)); ops.append("="); i += 2; break
                    cuts.append((i, i + len(op))); ops.append(op); i += len(op); break
            else:
                i += 1
            continue
        i += 1
    if not cuts:
        return "", [s]
    segs, prev = [], 0
    for a, b in cuts:
        segs.append(s[prev:a]); prev = b
    segs.append(s[prev:])
    op = "=" if all(o == "=" for o in ops) else next(o for o in ops if o != "=")
    return op, segs


def parse_math(text: str, evaluate: bool = True) -> Optional[sp.Expr]:
    text = (text or "").strip()
    if not text:
        return None
    if not text.isascii() or "°" in text:
        text = normalize(text).strip(" ;,")
        if not text:
            return None

    loc = dict(LOCALS)
    # segment / point names like AB, PQ, ABC stay single symbols (not A*B)
    for tok in re.findall(r"(?<![A-Za-z_])([A-Z]{2,3})(?![A-Za-z_(])", text):
        if tok not in ("LHS", "RHS"):
            loc[tok] = sp.Symbol(tok)

    def _p():
        return parse_expr(text, local_dict=loc, transformations=TRANSFORMS, evaluate=evaluate)

    e = with_timeout(_p, timeout=2.0)
    if e is None or isinstance(e, (bool, sp.logic.boolalg.BooleanAtom)):
        return None
    if isinstance(e, (tuple, list)):
        e = sp.Tuple(*e)
    return e if isinstance(e, sp.Basic) else None


def _pm_variants(s: str) -> list[str]:
    if "±" in s or "+-" in s or "-+" in s:
        plus = s.replace("±", "+").replace("+-", "+").replace("-+", "-")
        minus = s.replace("±", "-").replace("+-", "-").replace("-+", "+")
        return [plus, minus]
    return [s]


def parse_claim_text(t: str) -> Optional[Claim]:
    t = t.strip()
    if not t:
        return None
    variants = _pm_variants(t)
    if len(variants) == 2:
        alts = [parse_claim_text(v) for v in variants]
        if all(alts):
            return Claim(text=t, op="=", alts=alts, alt_kind="pm")  # type: ignore[arg-type]
        return None
    op, raw_segs = _split_rel(t)
    cont = False
    if op and raw_segs and raw_segs[0].strip() == "":
        cont = True
        raw_segs = raw_segs[1:]
    segs, usegs, texts = [], [], []
    for rs in raw_segs:
        rs = rs.strip()
        if not rs:
            return None
        e = parse_math(rs)
        if e is None:
            return None
        u = parse_math(rs, evaluate=False)
        segs.append(e); usegs.append(u if u is not None else e); texts.append(rs)
    return Claim(text=t, op=op or "", segs=segs, usegs=usegs, seg_texts=texts, cont=cont)


def parse_text(text: str) -> list[Claim]:
    """Parse one transcription string into a list of claims (sequential, 'and')."""
    s = normalize(text)
    if not s:
        return []
    claims: list[Claim] = []
    for part in _split_top(s, [";", ","]):
        part = part.strip()
        if not part:
            continue
        ors = [p for p in _split_top(part, [" or ", " OR "]) if p.strip()]
        if len(ors) > 1:
            alts = [parse_claim_text(o) for o in ors]
            if not all(alts):
                return []
            alts = _fill_heads(alts)  # type: ignore[arg-type]
            claims.append(Claim(text=part, op="=", alts=alts, alt_kind="or"))  # type: ignore[arg-type]
            continue
        c = parse_claim_text(part.replace(" and ", " "))
        if c is None:
            return []
        claims.append(c)
    return _merge_answer_lists(_fill_heads(claims))


def _is_assign(c: Claim) -> Optional[sp.Symbol]:
    """'x = 3' or 'x = 6/4 = 3/2' (symbol = numbers)."""
    if c.alts or c.op != "=" or len(c.segs) < 2 or c.cont:
        return None
    h = c.segs[0]
    if isinstance(h, sp.Symbol) and all(not getattr(r, "free_symbols", {1}) for r in c.segs[1:]):
        return h
    return None


def _bare_number(c: Claim) -> bool:
    return not c.alts and c.op == "" and len(c.segs) == 1 and not getattr(c.segs[0], "free_symbols", {1})


def _as_assign(c: Claim, s: sp.Symbol) -> Claim:
    """'-2' after 'x = 3/2' means 'x = -2'."""
    return Claim(text=f"{s} = {c.text}", op="=", segs=[s] + list(c.segs), usegs=[s] + list(c.usegs or c.segs),
                 seg_texts=[str(s)] + list(c.seg_texts or [c.text]))


def _fill_heads(claims: list[Claim]) -> list[Claim]:
    out: list[Claim] = []
    last: Optional[sp.Symbol] = None
    for c in claims:
        if last is not None and _bare_number(c):
            c = _as_assign(c, last)
        last = _is_assign(c)
        out.append(c)
    return out


def _merge_answer_lists(claims: list[Claim]) -> list[Claim]:
    """'x = 3, x = -2' (same symbol, numeric values) -> one 'or' claim (an answer set)."""
    out: list[Claim] = []
    i = 0
    while i < len(claims):
        s = _is_assign(claims[i])
        if s is not None:
            j = i + 1
            while j < len(claims) and _is_assign(claims[j]) == s:
                j += 1
            if j - i > 1:
                out.append(Claim(text=", ".join(c.text for c in claims[i:j]), op="=", alts=claims[i:j], alt_kind="or"))
                i = j
                continue
        out.append(claims[i])
        i += 1
    return out


def parse_line_texts(sympy_forms: list[str], raw: str) -> list[Claim]:
    """Try the VLM's SymPy forms first, then the raw transcription."""
    forms = [f for f in (sympy_forms or []) if f and f.strip()]
    if forms:
        if len(forms) == 2 and ("±" in raw or "∓" in raw or "+-" in raw):
            a, b = parse_text(forms[0]), parse_text(forms[1])
            if len(a) == 1 and len(b) == 1:
                return [Claim(text=raw, op="=", alts=[a[0], b[0]], alt_kind="pm")]
        out: list[Claim] = []
        ok = True
        for f in forms:
            cs = parse_text(f)
            if not cs:
                ok = False
                break
            out.extend(cs)
        if ok and out:
            return out
    return parse_text(raw) if raw else []


# --------------------------------------------------------------------------- numerics
def to_number(e: Any) -> Optional[sp.Expr]:
    if e is None:
        return None
    e = sp.sympify(e)
    if e.free_symbols:
        return None
    return e


def num(e: Any, prec: int = 30) -> Optional[complex]:
    try:
        v = complex(sp.N(e, prec))
    except Exception:
        return None
    if v != v or abs(v) > 1e12:
        return None
    return v


# Set by VERIFY while checking a line that contains decimals (1.732 for sqrt(3), 3.14 for pi):
# comparisons then use a relative tolerance of 2e-3 instead of exactness.
import contextvars as _cv

LOOSE: "_cv.ContextVar[bool]" = _cv.ContextVar("stepwiz_loose", default=False)


def values_equal(a: Any, b: Any, rel: float = 1e-9) -> Optional[bool]:
    """Exact when both rational; numeric otherwise. None if not comparable."""
    a, b = to_number(a), to_number(b)
    if a is None or b is None:
        return None
    loose = LOOSE.get()
    if loose:
        rel = max(rel, 2e-3)
    if a.is_Rational and b.is_Rational and (not loose or a == b):
        return bool(a == b)
    va, vb = num(a), num(b)
    if va is None or vb is None:
        return None
    scale = max(1.0, abs(va), abs(vb))
    return abs(va - vb) <= rel * scale


def _is_angle(s: sp.Symbol, exprs: list) -> bool:
    if s.name in ANGLE_NAMES:
        for e in exprs:
            for f in e.atoms(sp.Function):
                if f.func in (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc):
                    if s in f.free_symbols:
                        return True
    return False


def numeric_equiv(e1: Any, e2: Any, symbols: Optional[set] = None, n: int = 8, seed: int = 42,
                  rel_eq: float = 1e-12, rel_ne: float = 1e-6, loose: bool = False) -> Optional[bool]:
    """Random-point test of e1 ≡ e2. True / False / None (undecided)."""
    e1, e2 = sp.sympify(e1), sp.sympify(e2)
    syms = sorted((symbols or (e1.free_symbols | e2.free_symbols)), key=lambda s: s.name)
    if not syms:
        return values_equal(e1, e2)
    if loose:
        rel_eq, rel_ne = 1e-3, 1e-3
    rng = random.Random(seed)
    angles = {s for s in syms if _is_angle(s, [e1, e2])}

    def _run() -> Optional[bool]:
        f1 = sp.lambdify(syms, e1, "mpmath")
        f2 = sp.lambdify(syms, e2, "mpmath")
        good, worst = 0, 0.0
        mpmath.mp.dps = 30
        for _ in range(n * 3):
            if good >= n:
                break
            pt = [rng.uniform(0.15, 1.40) if s in angles else rng.uniform(0.5, 3.5) for s in syms]
            try:
                v1, v2 = complex(f1(*pt)), complex(f2(*pt))
            except Exception:
                continue
            if any(v != v or abs(v) > 1e8 or abs(v.imag) > 1e-9 for v in (v1, v2)):
                continue
            good += 1
            d = abs(v1 - v2) / max(1.0, abs(v1), abs(v2))
            worst = max(worst, d)
            if d > rel_ne:
                return False
        if good < min(5, n):
            return None
        return True if worst <= rel_eq else None

    return with_timeout(_run, timeout=3.0)


def residual(c: Claim) -> Optional[sp.Expr]:
    """For a 2-sided equation 'L = R' -> L - R. For an 'or' claim -> product of residuals."""
    if c.alts:
        rs = [residual(a) for a in c.alts]
        if any(r is None for r in rs):
            return None
        return sp.Mul(*rs)
    if c.op != "=" or len(c.segs) < 2:
        return None
    return c.segs[0] - c.segs[-1]


def safe_solve(expr: sp.Expr, var: sp.Symbol, timeout: float = 3.0) -> Optional[set]:
    """Real solution set of expr == 0 for `var` (finite sets only)."""
    def _s():
        sols = sp.solve(sp.together(expr), var, dict=False)
        out = set()
        for s in sols:
            s = sp.nsimplify(s) if s.is_Float else s
            if s.free_symbols:
                return None
            v = num(s)
            if v is not None and abs(v.imag) < 1e-12:
                out.add(sp.radsimp(s))
        return out
    return with_timeout(_s, timeout=timeout)


def set_equal(a: set, b: set) -> bool:
    if len(a) != len(b):
        # duplicates up to numeric equality
        pass
    def contains(S, x):
        return any(values_equal(x, y) for y in S)
    return all(contains(b, x) for x in a) and all(contains(a, y) for y in b)


def set_subset(a: set, b: set) -> bool:
    return all(any(values_equal(x, y) for y in b) for x in a)


def pretty(e: Any) -> str:
    """Student-facing text for an expression: x**2 -> x², * -> ×."""
    s = sp.sstr(e)
    s = re.sub(r"\*\*2\b", "²", s)
    s = re.sub(r"\*\*3\b", "³", s)
    s = s.replace("**", "^").replace("*", "×").replace("sqrt", "√")
    s = re.sub(r"(?<![\w.])(\d+)×(?=[A-Za-z(√])", r"\1", s)     # 3×y -> 3y, 2×(x + 1) -> 2(x + 1)
    s = re.sub(r"\)×\(", ")(", s)                                 # (x + 3)×(x + 4) -> (x + 3)(x + 4)
    s = re.sub(r"√\((\d+)\)", r"√\1", s)                        # √(3) -> √3
    return s
