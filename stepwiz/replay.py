"""Bug replay: explain WHY a student wrote a wrong line.

A replay applies a known buggy rule (from data/misconceptions.yaml) to the student's
previous line and checks with SymPy whether it reproduces the student's line exactly.
If it does, we know not just where the thinking broke but which belief broke it.

If no library rule matches, an LLM may propose free-form hypotheses together with the
line each hypothesis predicts; only hypotheses whose prediction SymPy confirms survive.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import sympy as sp
import yaml

from .mathparse import (
    Claim,
    numeric_equiv,
    residual,
    safe_solve,
    set_equal,
    to_number,
    values_equal,
    with_timeout,
)

LIB_PATH = Path(__file__).resolve().parent.parent / "data" / "misconceptions.yaml"


@functools.lru_cache(maxsize=1)
def load_library() -> dict[str, dict]:
    entries = yaml.safe_load(LIB_PATH.read_text(encoding="utf-8")) or []
    return {e["id"]: e for e in entries}


def entry(mid: Optional[str]) -> Optional[dict]:
    return load_library().get(mid) if mid else None


@dataclass
class ReplayResult:
    source: str                     # 'library' | 'llm'
    rule_id: Optional[str]
    hypothesis: str
    predicted: str                  # what the bug predicts (sympy text)
    match: bool
    lines_explained: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"source": self.source, "rule_id": self.rule_id, "hypothesis": self.hypothesis,
                "predicted": self.predicted, "match": self.match, "lines_explained": list(self.lines_explained)}


@dataclass
class Transition:
    """Everything a replay needs about one (failing) step."""
    line_id: int
    cur: Claim
    cur_res: Optional[sp.Expr]            # residual of cur with the student's values substituted
    ref: Optional[Claim] = None           # reference claim (previous equation / prev chain)
    ref_res: Optional[sp.Expr] = None
    ref_sides: Optional[tuple] = None     # (L, R) of the reference, values substituted, unevaluated
    basis: list = field(default_factory=list)   # system residuals before this step
    unknowns: list = field(default_factory=list)
    values: dict = field(default_factory=dict)   # student's numeric context
    gt_env: dict = field(default_factory=dict)   # ground-truth numeric env (knowns + intermediates)
    quad: Optional[tuple] = None          # (a, b, c, var) of the question's quadratic, if any
    head: Optional[sp.Symbol] = None      # head symbol of cur (formula / value lines)
    formula_rhs: Optional[sp.Expr] = None
    prev_expr: Optional[sp.Expr] = None   # previous chain segment (unevaluated) for expression chains
    cur_expr: Optional[sp.Expr] = None    # first segment of cur (for expression chains)
    answer_set: Optional[set] = None      # cur's answer values, if an answer line
    ref_roots: Optional[set] = None       # Sol(ref)
    lost_roots: Optional[list] = None
    seg_values: list = field(default_factory=list)


# --------------------------------------------------------------------------- helpers
def proportional(r1: Any, r2: Any, unknowns: list) -> bool:
    """r1 = c * r2 for a nonzero constant c (free of the unknowns)."""
    if r1 is None or r2 is None:
        return False

    def _p() -> bool:
        a, b = sp.expand(r1), sp.expand(r2)
        if a == 0 or b == 0:
            return a == 0 and b == 0
        q = sp.cancel(a / b)
        if q.free_symbols & set(unknowns):
            return False
        return q != 0 and q.is_finite is not False

    res = with_timeout(_p, timeout=2.0, default=None)
    if res is None:
        syms = (getattr(r1, "free_symbols", set()) | getattr(r2, "free_symbols", set()))
        res = bool(numeric_equiv(r1, r2, syms)) or bool(numeric_equiv(r1, -r2, syms))
    return bool(res)


def _terms(e: Any) -> list:
    return list(sp.Add.make_args(sp.expand(e)))


def _fmt(e: Any) -> str:
    return sp.sstr(e)


# --------------------------------------------------------------------------- library replays
def r_transpose(t: Transition) -> Optional[ReplayResult]:
    if t.ref_sides is None or t.cur_res is None:
        return None
    L, R = t.ref_sides
    base = sp.expand(L - R)
    cl = list(sp.Add.make_args(t.cur.usegs[0])) if (t.cur is not None and not t.cur.alts and t.cur.usegs) else []
    cr = list(sp.Add.make_args(t.cur.usegs[-1])) if (t.cur is not None and not t.cur.alts and t.cur.usegs) else []

    def flipped_in_place(term: Any, side: list) -> bool:
        # the term's sign was flipped but it stayed on its own side: a sign/copy slip, not a transposition
        return any(sp.expand(u + term) == 0 for u in side)

    for term in _terms(L):
        cand = base - 2 * term
        if term != 0 and not flipped_in_place(term, cl) and proportional(t.cur_res, cand, t.unknowns):
            return ReplayResult("library", "ALG_TRANSPOSE_SIGN",
                                f"moved {_fmt(term)} across '=' without changing its sign",
                                f"{_fmt(cand)} = 0", True)
    for term in _terms(R):
        cand = base + 2 * term
        if term != 0 and not flipped_in_place(term, cr) and proportional(t.cur_res, cand, t.unknowns):
            return ReplayResult("library", "ALG_TRANSPOSE_SIGN",
                                f"moved {_fmt(term)} across '=' without changing its sign",
                                f"{_fmt(cand)} = 0", True)
    return None


def r_elim_sign(t: Transition) -> Optional[ReplayResult]:
    if t.cur_res is None or len(t.basis) < 2:
        return None
    B = [sp.expand(b) for b in t.basis[-3:]]
    for i, ri in enumerate(B):
        for j, rj in enumerate(B):
            if i == j:
                continue
            for term in _terms(rj):
                for cand in (ri - rj + 2 * term, ri + rj - 2 * term):
                    if proportional(t.cur_res, cand, t.unknowns):
                        return ReplayResult("library", "LE_ELIM_SIGN",
                                            f"combined the equations but did not flip the sign of {_fmt(term)}",
                                            f"{_fmt(sp.expand(cand))} = 0", True)
    return None


def _square_sum(e: Any) -> Any:
    return e.replace(lambda x: x.is_Pow and x.exp == 2 and x.base.is_Add,
                     lambda x: sp.Add(*[a ** 2 for a in x.base.args]))


def _sqrt_sum(e: Any) -> Any:
    return e.replace(lambda x: x.is_Pow and x.exp == sp.Rational(1, 2) and x.base.is_Add,
                     lambda x: sp.Add(*[sp.sqrt(a) for a in x.base.args]))


def r_fake_linearity(t: Transition) -> Optional[ReplayResult]:
    if t.ref_sides is not None and t.cur_res is not None:
        L, R = t.ref_sides
        for fn, name in ((_square_sum, "(a + b)² = a² + b²"), (_sqrt_sum, "√(a + b) = √a + √b")):
            L2, R2 = fn(L), fn(R)
            if (L2, R2) != (L, R):
                cand = sp.expand(L2 - R2)
                if proportional(t.cur_res, cand, t.unknowns):
                    return ReplayResult("library", "ALG_FAKE_LINEARITY", f"used {name}", f"{_fmt(L2)} = {_fmt(R2)}", True)
    if t.prev_expr is not None and t.cur_expr is not None:
        for fn, name in ((_square_sum, "(a + b)² = a² + b²"), (_sqrt_sum, "√(a + b) = √a + √b")):
            p2 = fn(t.prev_expr)
            if p2 != t.prev_expr and numeric_equiv(p2, t.cur_expr):
                return ReplayResult("library", "ALG_FAKE_LINEARITY", f"used {name}", _fmt(p2), True)
    return None


def _neg_distribute_bug(e: Any) -> Any:
    def is_neg_add(x: Any) -> bool:
        return x.is_Mul and len(x.args) == 2 and x.args[0] == -1 and x.args[1].is_Add

    def bug(x: Any) -> Any:
        add = x.args[1]
        first, *rest = add.args
        return sp.Add(-first, *rest, evaluate=False)

    return e.replace(is_neg_add, bug)


def r_neg_distribute(t: Transition) -> Optional[ReplayResult]:
    if t.ref is None or t.cur_res is None or not t.ref.usegs or len(t.ref.usegs) < 2:
        return None
    L, R = t.ref.usegs[0], t.ref.usegs[-1]
    L2, R2 = _neg_distribute_bug(L), _neg_distribute_bug(R)
    if (L2, R2) == (L, R):
        return None
    cand = (sp.sympify(L2) - sp.sympify(R2)).subs(t.values)
    if proportional(t.cur_res, sp.expand(cand), t.unknowns):
        return ReplayResult("library", "ALG_NEG_DISTRIBUTE", "a minus outside a bracket changed only the first sign",
                            f"{_fmt(L2)} = {_fmt(R2)}", True)
    return None


def _linear_factor_roots(r: Any, var: sp.Symbol) -> list:
    out = []
    try:
        _, facs = sp.factor_list(sp.expand(r), var)
    except Exception:
        return out
    for f, _m in facs:
        if sp.degree(f, var) == 1:
            out.append(f)
    return out


def r_zero_product(t: Transition) -> Optional[ReplayResult]:
    if not t.answer_set or t.ref_res is None or len(t.unknowns) != 1:
        return None
    x = t.unknowns[0]
    roots = t.ref_roots if t.ref_roots is not None else safe_solve(t.ref_res, x)
    if not roots:
        return None
    flipped = {-r for r in roots}
    if set_equal(t.answer_set, flipped):
        return ReplayResult("library", "QE_ZERO_PRODUCT_SIGN", "read each root off its bracket with the sign flipped",
                            " or ".join(f"x = {_fmt(v)}" for v in flipped), True)
    lin = _linear_factor_roots(t.ref_res, x)
    if lin:
        cand = {-f.subs(x, 0) for f in lin}            # (ax + b) = 0  ->  x = -b
        cand2 = {f.subs(x, 0) for f in lin}            # (ax + b) = 0  ->  x = b
        for c in (cand, cand2):
            if set_equal(t.answer_set, c) and not set_equal(c, roots):
                return ReplayResult("library", "QE_ZERO_PRODUCT_SIGN", "set a bracket to zero but did not finish solving it",
                                    " or ".join(f"{x} = {_fmt(v)}" for v in c), True)
        # mixed: one root right, one flipped / undivided
        for v in t.answer_set:
            pass
    return None


def r_factor_sign(t: Transition) -> Optional[ReplayResult]:
    if t.cur_res is None or t.ref_res is None or len(t.unknowns) != 1:
        return None
    x = t.unknowns[0]
    roots = t.ref_roots if t.ref_roots is not None else safe_solve(t.ref_res, x)
    cur_roots = safe_solve(t.cur_res, x)
    if not roots or not cur_roots or len(roots) < 2:
        return None
    lhs = t.cur.usegs[0] if (t.cur is not None and not t.cur.alts and t.cur.usegs) else None
    if not (isinstance(lhs, sp.Mul) and sum(1 for f in lhs.args if getattr(f, "free_symbols", None)) >= 2):
        return None                          # only a factorised line can have its factor signs flipped
    if set_equal(cur_roots, {-r for r in roots}) and not set_equal(cur_roots, roots):
        return ReplayResult("library", "QE_FACTOR_SIGN", "factorised with the signs of both numbers flipped",
                            f"roots {sorted(map(_fmt, cur_roots))}", True)
    return None


def disc_candidates(a: Any, b: Any, c: Any) -> set:
    true = b ** 2 - 4 * a * c
    cands = {b ** 2 + 4 * a * c, b ** 2 - 4 * abs(a) * abs(c), -b ** 2 - 4 * a * c, b - 4 * a * c, b ** 2 - 2 * a * c}
    return {v for v in cands if v != true}


def r_discriminant(t: Transition) -> Optional[ReplayResult]:
    a = t.values.get(sp.Symbol("a"), t.gt_env.get(sp.Symbol("a")))
    b = t.values.get(sp.Symbol("b"), t.gt_env.get(sp.Symbol("b")))
    c = t.values.get(sp.Symbol("c"), t.gt_env.get(sp.Symbol("c")))
    if None in (a, b, c) and t.quad:
        a, b, c = t.quad[:3]
    if None in (a, b, c):
        return None
    if any(to_number(v) is None for v in (a, b, c)):
        return None
    cands = disc_candidates(a, b, c)
    if t.head is not None and t.head.name == "D" and t.formula_rhs is not None:
        A, B, C = sp.symbols("a b c")
        if numeric_equiv(t.formula_rhs, B ** 2 + 4 * A * C) is True:
            return ReplayResult("library", "QE_DISCRIMINANT_SIGN", "wrote D = b² + 4ac", "D = b**2 + 4*a*c", True)
    for v in t.seg_values:
        if v is not None and any(values_equal(v, cnd) for cnd in cands):
            return ReplayResult("library", "QE_DISCRIMINANT_SIGN", "lost a minus sign inside −4ac (c is negative)",
                                f"D = {_fmt(v)}", True)
    return None


def r_formula_denom(t: Transition) -> Optional[ReplayResult]:
    if not t.answer_set or len(t.unknowns) != 1 or not t.quad:
        return None
    a, b, c, _ = t.quad
    D = b ** 2 - 4 * a * c
    if to_number(D) is None or D < 0:
        return None
    s = sp.sqrt(D)
    for cand, why in (({-b + s / (2 * a), -b - s / (2 * a)}, "divided only √D by 2a"),
                      ({(-b + s) / 2, (-b - s) / 2}, "divided by 2 instead of 2a"),
                      ({(b + s) / (2 * a), (b - s) / (2 * a)}, "used +b instead of −b")):
        if set_equal(t.answer_set, cand):
            return ReplayResult("library", "QE_FORMULA_DENOM", why, str(sorted(map(_fmt, cand))), True)
    return None


def r_lost_root(t: Transition) -> Optional[ReplayResult]:
    if not t.lost_roots:
        return None
    if any(values_equal(r, 0) for r in t.lost_roots):
        return ReplayResult("library", "QE_LOST_ROOT", "divided both sides by the variable, losing the root 0", "", True)
    return ReplayResult("library", "QE_LOST_ROOT", "took only the positive square root", "", True)


# formula-line bugs:  id -> [(head, buggy rhs)]
_S = sp.Symbol
FORMULA_BUGS: dict[str, list] = {
    "AP_NTH_TERM": [(_S("a_n"), _S("a") + _S("n") * _S("d"))],
    "AP_SUM": [(_S("S_n"), _S("n") / 2 * (_S("a") + (_S("n") - 1) * _S("d"))),
               (_S("S_n"), _S("n") * (2 * _S("a") + (_S("n") - 1) * _S("d")))],
    "AP_D_REVERSED": [(_S("d"), _S("a_1") - _S("a_2"))],
    "CG_DISTANCE": [(_S("d"), (_S("x_2") - _S("x_1")) ** 2 + (_S("y_2") - _S("y_1")) ** 2),
                    (_S("d"), sp.sqrt((_S("x_2") + _S("x_1")) ** 2 + (_S("y_2") + _S("y_1")) ** 2))],
    "QE_DISCRIMINANT_SIGN": [(_S("D"), _S("b") ** 2 + 4 * _S("a") * _S("c"))],
    "POLY_ZERO_RELATIONS": [(_S("alpha") + _S("beta"), _S("b") / _S("a")), (_S("alpha") * _S("beta"), -_S("c") / _S("a"))],
}
FORMULA_HYP = {
    "AP_NTH_TERM": "uses aₙ = a + n·d (adds d one time too many)",
    "AP_SUM": "uses a wrong Sₙ formula",
    "AP_D_REVERSED": "takes d = earlier term − later term",
    "CG_DISTANCE": "distance formula without the square root (or with x₂ + x₁)",
    "QE_DISCRIMINANT_SIGN": "uses D = b² + 4ac",
    "POLY_ZERO_RELATIONS": "sign error in the sum/product of zeros",
}


def r_formula(t: Transition) -> Optional[ReplayResult]:
    # (a) the line IS a formula statement
    if t.formula_rhs is not None:
        for mid, variants in FORMULA_BUGS.items():
            for head, rhs in variants:
                if rhs.free_symbols <= (t.formula_rhs.free_symbols | {head} if isinstance(head, sp.Symbol) else t.formula_rhs.free_symbols) \
                        and rhs.free_symbols == t.formula_rhs.free_symbols and numeric_equiv(rhs, t.formula_rhs) is True:
                    return ReplayResult("library", mid, FORMULA_HYP[mid], f"{_fmt(head)} = {_fmt(rhs)}", True)
    # (b) an equation obtained by substituting into a buggy formula (student skipped the formula line)
    if t.cur_res is not None and t.gt_env:
        for mid, variants in FORMULA_BUGS.items():
            for head, rhs in variants:
                if not isinstance(head, sp.Symbol) or head not in t.gt_env:
                    continue
                cand = sp.expand(t.gt_env[head] - rhs.subs({k: v for k, v in t.gt_env.items() if k != head}))
                if cand.free_symbols and cand.free_symbols <= set(t.unknowns) and proportional(t.cur_res, cand, t.unknowns):
                    return ReplayResult("library", mid, FORMULA_HYP[mid], f"{_fmt(cand)} = 0", True)
    return None


_X = sp.Wild("X")


def _trig_fakes(e: Any) -> list:
    reps = [
        (lambda x: x.is_Add and len(x.args) == 2 and 1 in x.args and any(a.is_Pow and a.exp == 2 and a.base.func == sp.tan for a in x.args),
         lambda x: sp.sec([a for a in x.args if a != 1][0].base.args[0])),
        (lambda x: x.is_Add and len(x.args) == 2 and 1 in x.args and any(a.is_Pow and a.exp == 2 and a.base.func == sp.cot for a in x.args),
         lambda x: sp.csc([a for a in x.args if a != 1][0].base.args[0])),
        (lambda x: x.func in (sp.sin, sp.cos, sp.tan) and x.args[0].is_Add,
         lambda x: sp.Add(*[x.func(a) for a in x.args[0].args])),
    ]
    out = []
    acc = e
    for pred, fn in reps:
        try:
            e2 = e.replace(pred, fn)
            acc2 = acc.replace(pred, fn)
        except Exception:
            continue
        if e2 != e:
            out.append(e2)
        acc = acc2
    if acc != e and all(acc != o for o in out):
        out.append(acc)                      # several fake identities used at once
    return out


def r_trig_fake(t: Transition) -> Optional[ReplayResult]:
    if t.prev_expr is None or t.cur_expr is None:
        return None
    for cand in _trig_fakes(t.prev_expr):
        if numeric_equiv(cand, t.cur_expr) is True:
            return ReplayResult("library", "TRIG_FAKE_IDENTITY", "used an identity without the squares (e.g. 1 + tan²A = sec A)",
                                _fmt(cand), True)
    return None


REPLAYS: list[Callable[[Transition], Optional[ReplayResult]]] = [
    r_formula, r_lost_root, r_zero_product, r_factor_sign, r_formula_denom, r_discriminant,
    r_transpose, r_elim_sign, r_fake_linearity, r_neg_distribute, r_trig_fake,
]


def library_replay(t: Transition) -> Optional[ReplayResult]:
    for fn in REPLAYS:
        try:
            res = with_timeout(fn, t, timeout=6.0)
        except Exception:
            res = None
        if res is not None and res.match:
            res.lines_explained = [t.line_id]
            return res
    return None


# --------------------------------------------------------------------------- root-cause detectors
def detect_split_using_c(claim: Claim, quad: Optional[tuple]) -> bool:
    """Split-the-middle-term with p*q = c instead of a*c (a != 1). The split line itself is valid algebra."""
    if not quad or claim.alts or not claim.usegs:
        return False
    a, b, c, x = quad
    if a == 1 or to_number(a) is None:
        return False
    lhs = claim.usegs[0]
    if not lhs.is_Add:
        return False
    lin = []
    for term in lhs.args:
        tt = sp.sympify(term)
        try:
            if sp.degree(sp.expand(tt), x) == 1 and sp.expand(tt).free_symbols == {x}:
                lin.append(sp.expand(tt).coeff(x))
        except Exception:
            continue
    if len(lin) != 2:
        return False
    p, q = lin
    return bool(values_equal(p + q, b) and values_equal(p * q, c) and not values_equal(c, a * c))


# --------------------------------------------------------------------------- LLM hypotheses (fallback)
def llm_hypotheses(question: str, prev_text: str, cur_text: str, topic: str = "") -> list[dict]:
    from pydantic import BaseModel, Field

    from . import llm

    class Hyp(BaseModel):
        hypothesis: str = Field(description="the wrong rule or belief the student applied, <= 20 words")
        predicted_line_sympy: str = Field(description="the line that rule produces from the previous line, SymPy syntax with '='")

    class Hyps(BaseModel):
        hypotheses: list[Hyp] = Field(default_factory=list)

    system = (Path(__file__).resolve().parent.parent / "prompts" / "diagnose.md").read_text(encoding="utf-8")
    user = (f"Topic: {topic}\nQuestion: {question}\nPrevious line (correct): {prev_text}\n"
            f"Student's next line (wrong): {cur_text}\nReturn up to 3 hypotheses as JSON.")
    try:
        out = llm.call("diagnose", system, user, schema=Hyps, temperature=0.2, think=False, timeout=180)
    except Exception:
        return []
    return [h.model_dump() for h in out.hypotheses[:3]]  # type: ignore[union-attr]
