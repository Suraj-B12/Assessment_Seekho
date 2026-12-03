"""GroundTruth: the verified reference that every student line is checked against.

Built from the math model's SolveOut (strings) and then re-checked with SymPy
(see solve.py). All symbols use the STUDENT's names (a_n, S_n, x, ...).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

import sympy as sp

from .mathparse import Claim, parse_math, parse_text, sym, to_number


@dataclass
class GroundTruth:
    unknowns: list = field(default_factory=list)          # [Symbol]
    solutions: list = field(default_factory=list)         # [{Symbol: value}] (domain applied)
    all_roots: list = field(default_factory=list)         # before the domain filter
    knowns: dict = field(default_factory=dict)            # {Symbol: value} givens + derived
    intermediates: dict = field(default_factory=dict)     # {Symbol: value}  e.g. D: 49, a_20: 98
    canonical: dict = field(default_factory=dict)         # {Symbol: Expr}   a_n: a + (n-1)*d
    known_cases: list = field(default_factory=list)       # [{Symbol: value}]
    domain: dict = field(default_factory=dict)            # {Symbol: 'positive'|'natural'|...}
    goal: str = ""
    question_claims: list = field(default_factory=list)   # [Claim] — the question's own equations, "line 0"
    start_expr: Any = None                                 # identity proofs: LHS
    target_expr: Any = None                                # identity proofs: RHS
    topic: str = ""
    chapter: Optional[int] = None
    method: str = ""
    reference_steps: list = field(default_factory=list)
    final_answer_text: str = ""
    verified: str = "unverified"                          # sympy | canonical | self_consistency | unverified
    candidate_solutions: Optional[list] = None            # formula-derived answer that disagreed with the model
    notes: list = field(default_factory=list)

    # ---------------------------------------------------------------- helpers
    @property
    def is_proof(self) -> bool:
        return self.start_expr is not None and not self.solutions

    def env(self) -> dict:
        """Everything known as numbers: knowns + intermediates."""
        out = {k: v for k, v in self.knowns.items() if to_number(v) is not None}
        out.update({k: v for k, v in self.intermediates.items() if to_number(v) is not None})
        return out

    def instances(self) -> list[dict]:
        base = self.env()
        if not self.solutions:
            return [base]
        return [{**base, **s} for s in self.solutions]

    def truth_set(self, var: Optional[sp.Symbol] = None) -> set:
        """Set of true values of one unknown (or tuples for systems)."""
        if not self.solutions:
            return set()
        if var is not None:
            return {s[var] for s in self.solutions if var in s}
        if len(self.unknowns) == 1:
            u = self.unknowns[0]
            return {s[u] for s in self.solutions if u in s}
        return {tuple(s.get(u) for u in self.unknowns) for s in self.solutions}

    def value_of(self, s: sp.Symbol) -> Any:
        if s in self.knowns and to_number(self.knowns[s]) is not None:
            return self.knowns[s]
        if s in self.intermediates:
            return self.intermediates[s]
        if len(self.solutions) == 1 and s in self.solutions[0]:
            return self.solutions[0][s]
        return None

    def secret_values(self) -> list:
        """Values the tutor must never reveal (answers)."""
        out = []
        for s in self.solutions:
            out.extend(v for v in s.values())
        return out

    def parameters(self) -> set:
        """Symbols that are known quantities (not unknowns): a, d, b, c, a_n ..."""
        ps = set(self.knowns) | set(self.intermediates) | set(self.canonical)
        for e in self.canonical.values():
            ps |= getattr(e, "free_symbols", set())
        return ps - set(self.unknowns)


# --------------------------------------------------------------------------- building
def _name(n: str) -> sp.Symbol:
    n = n.strip()
    from .mathparse import normalize
    t = normalize(n).strip()
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", t):        # x1 -> x_1, aₙ -> a_n, S_20 (never x*1)
        return sym(t)
    parsed = parse_math(n)
    if isinstance(parsed, sp.Symbol):
        return parsed
    return sym(n.replace(" ", "").replace("(", "_").replace(")", ""))


def _val(v: Any) -> Any:
    if isinstance(v, (int, float)):
        return sp.nsimplify(v)
    cs = parse_text(str(v))
    if cs and not cs[0].alts and cs[0].segs:
        return cs[0].segs[-1]
    return parse_math(str(v))


def _dict(d: dict) -> dict:
    out = {}
    for k, v in (d or {}).items():
        val = _val(v)
        if val is not None:
            out[_name(k)] = val
    return out


def apply_domain(sols: list[dict], domain: dict) -> list[dict]:
    def ok(s: dict) -> bool:
        for var, kind in domain.items():
            if var not in s:
                continue
            v = to_number(s[var])
            if v is None:
                continue
            try:
                if kind in ("positive", "length", "speed", "time", "count") and not (v > 0):
                    return False
                if kind == "nonnegative" and v < 0:
                    return False
                if kind in ("natural", "term_number", "positive_integer") and not (v.is_integer and v > 0):
                    return False
                if kind == "integer" and not v.is_integer:
                    return False
            except TypeError:
                continue
        return True

    return [s for s in sols if ok(s)]


def from_solveout(so: Any, question_sympy: Optional[list[str]] = None) -> GroundTruth:
    gt = GroundTruth()
    gt.topic, gt.chapter, gt.goal, gt.method = so.topic, so.chapter, so.goal, so.method
    gt.unknowns = [_name(u) for u in so.unknowns]
    gt.knowns = _dict(so.knowns)
    gt.intermediates = _dict(so.intermediates)
    gt.canonical = {}
    for k, v in (so.canonical or {}).items():
        from .mathparse import normalize
        txt = str(v).split("=")[-1] if "=" in str(v) else str(v)
        e = parse_math(normalize(txt)) or parse_math(txt)      # normalize: x1 -> x_1 (not x*1)
        if e is not None:
            gt.canonical[_name(k)] = e
    gt.known_cases = [c for c in (_dict(kc) for kc in so.known_cases) if c]
    gt.domain = {_name(k): str(v).lower() for k, v in (so.domain or {}).items()}
    sols = [s for s in (_dict(sd) for sd in so.solutions) if s]
    gt.all_roots = sols
    gt.solutions = apply_domain(sols, gt.domain)
    gt.start_expr = parse_math(so.start_expr) if so.start_expr else None
    gt.target_expr = parse_math(so.target_expr) if so.target_expr else None
    gt.reference_steps = list(so.reference_steps or [])
    gt.final_answer_text = so.final_answer_text
    gt.question_claims = question_claims(question_sympy or [])
    return gt


def question_claims(forms: list[str]) -> list[Claim]:
    out: list[Claim] = []
    for f in forms:
        out.extend(c for c in parse_text(f) if c.op == "=" and (c.segs or c.alts))
    return out
