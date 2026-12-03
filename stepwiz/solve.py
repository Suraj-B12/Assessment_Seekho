"""SOLVE: a maths reasoning model writes the reference solution; SymPy checks it.

1. The model (stage "solve") returns a SolveOut in the student's own symbols and method.
2. SymPy re-derives whatever it can and has the final say:
   - question equation(s) with the unknowns  -> solve them directly; override the model if it disagrees
   - a canonical formula + knowns            -> recompute intermediates (D, a_20, ...) and the unknown
   - an identity proof                       -> check start_expr == target_expr numerically
3. If nothing can be checked symbolically, a second sample at higher temperature must agree
   (self-consistency); otherwise the ground truth is marked "unverified" and VERIFY treats it cautiously.
If the model fails completely, a pure-SymPy ground truth is built from the question equations.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

import sympy as sp

from .groundtruth import GroundTruth, apply_domain, from_solveout, question_claims
from .mathparse import numeric_equiv, residual, safe_solve, set_equal, to_number, values_equal, with_timeout
from .schemas import Reading, SolveOut

PROMPT = Path(__file__).resolve().parent.parent / "prompts" / "solve.md"


def _user_message(reading: Reading) -> str:
    lines = "\n".join(f"  {l.n}. {l.raw}" + (f"    [sympy: {' ; '.join(l.sympy)}]" if l.sympy else "")
                      for l in reading.lines if l.kind != "crossed_out")
    qs = "; ".join(reading.question_sympy) if reading.question_sympy else "(none given)"
    return (f"QUESTION:\n{reading.question_text}\n\nQuestion in SymPy form (may be incomplete): {qs}\n\n"
            f"STUDENT'S LINES (may contain mistakes; use them only for variable names and method):\n"
            f"{lines or '  (no lines)'}\n\nWrite the correct reference solution as JSON.")


def ask_model(reading: Reading, *, model: Optional[str] = None, think: Optional[bool] = None,
              temperature: float = 0.0, use_cache: bool = True, timeout: float = 300.0) -> SolveOut:
    from . import llm
    return llm.call("solve", PROMPT.read_text(encoding="utf-8"), _user_message(reading), schema=SolveOut,
                    temperature=temperature, think=think, num_ctx=8192, timeout=timeout, use_cache=use_cache,
                    model=model)  # type: ignore[return-value]


# --------------------------------------------------------------------------- SymPy checks
def _solve_question(gt: GroundTruth) -> Optional[list[dict]]:
    """Solve the question's own equations for the unknowns. None if not possible."""
    eqs = [residual(c) for c in gt.question_claims]
    eqs = [e for e in eqs if e is not None]
    unk = [u for u in gt.unknowns if any(u in e.free_symbols for e in eqs)]
    if not eqs or not unk or len(unk) != len(gt.unknowns):
        return None
    env = gt.env()
    eqs = [sp.sympify(e).subs({k: v for k, v in env.items() if k not in unk}) for e in eqs]
    if any(e.free_symbols - set(unk) for e in eqs):
        return None
    if len(unk) == 1:
        S = safe_solve(eqs[0], unk[0]) if len(eqs) == 1 else None
        if S is None and len(eqs) > 1:
            sets = [safe_solve(e, unk[0]) for e in eqs]
            if any(s is None for s in sets):
                return None
            S = set.intersection(*[set(s) for s in sets])
        if S is None:
            return None
        return [{unk[0]: s} for s in sorted(S, key=lambda z: float(z))]

    def _sys():
        return sp.solve(eqs, unk, dict=True)

    sols = with_timeout(_sys, timeout=5.0)
    if sols is None:
        return None
    out = []
    for s in sols:
        if all(u in s and to_number(s[u]) is not None and sp.im(to_number(s[u])) == 0 for u in unk):
            out.append({u: sp.nsimplify(s[u]) for u in unk})
    return out


def _same_solutions(a: list[dict], b: list[dict]) -> bool:
    if len(a) != len(b):
        return False
    for s in a:
        if not any(all(k in t and values_equal(s[k], t[k]) for k in s) for t in b):
            return False
    return True


def _instance(sym: sp.Symbol, canonical: dict) -> Optional[tuple]:
    """a_20 -> (a_n, n, 20) when a_n is a canonical formula."""
    m = re.fullmatch(r"([A-Za-z]+)_(\d+)", sym.name)
    if not m:
        return None
    for h in canonical:
        hm = re.fullmatch(rf"{m.group(1)}_([A-Za-z])", h.name)
        if hm:
            return h, sp.Symbol(hm.group(1)), int(m.group(2))
    return None


def heal_with_formulas(gt: GroundTruth) -> list[str]:
    """Recompute intermediates and the unknown from canonical formulas + knowns. Returns notes on overrides."""
    notes: list[str] = []
    env = {k: v for k, v in gt.knowns.items() if to_number(v) is not None}
    # 1. canonical formulas whose inputs are all known -> intermediates
    for _ in range(2):
        for h, rhs in gt.canonical.items():
            if h in gt.unknowns:
                continue
            v = to_number(sp.sympify(rhs).subs(env))
            if v is None:
                continue
            if h in gt.knowns and to_number(gt.knowns[h]) is not None:
                continue
            old = gt.intermediates.get(h)
            if old is None or not values_equal(old, v):
                if old is not None:
                    notes.append(f"intermediate {h}: model {old} -> sympy {v}")
                gt.intermediates[h] = v
            env[h] = v
    # 2. instances like a_20 from a_n
    for h in list(gt.intermediates) + list(gt.knowns):
        inst = _instance(h, gt.canonical)
        if inst is None:
            continue
        base, var, idx = inst
        v = to_number(sp.sympify(gt.canonical[base]).subs(var, idx).subs(env))
        if v is None:
            continue
        if h in gt.intermediates and not values_equal(gt.intermediates[h], v):
            notes.append(f"intermediate {h}: model {gt.intermediates[h]} -> sympy {v}")
            gt.intermediates[h] = v
    return notes


def _solve_from_formulas(gt: GroundTruth) -> Optional[list[dict]]:
    """Unknown via a canonical formula: a_n known & unknown n; or the unknown IS an instance (S_20, a_20, d)."""
    if len(gt.unknowns) != 1:
        return None
    u = gt.unknowns[0]
    env = {**{k: v for k, v in gt.knowns.items() if to_number(v) is not None},
           **{k: v for k, v in gt.intermediates.items() if to_number(v) is not None and k != u}}
    # the unknown is itself a formula value
    if u in gt.canonical:
        v = to_number(sp.sympify(gt.canonical[u]).subs(env))
        if v is not None:
            return [{u: v}]
    inst = _instance(u, gt.canonical)
    if inst is not None:
        base, var, idx = inst
        v = to_number(sp.sympify(gt.canonical[base]).subs(var, idx).subs(env))
        if v is not None:
            return [{u: v}]
    # a known head value with the unknown inside the formula
    for h, rhs in gt.canonical.items():
        if h in env and u in sp.sympify(rhs).free_symbols:
            e = sp.sympify(rhs).subs({k: v for k, v in env.items() if k != u}) - env[h]
            if e.free_symbols == {u}:
                S = safe_solve(e, u)
                if S is not None:
                    return [{u: s} for s in sorted(S, key=lambda z: float(z))]
    return None


def check_ground_truth(gt: GroundTruth) -> GroundTruth:
    """SymPy pass over a model-built GroundTruth. Mutates and returns it."""
    gt.notes.extend(heal_with_formulas(gt))
    # identity proofs
    if gt.start_expr is not None and gt.target_expr is not None and not gt.solutions:
        eq = numeric_equiv(gt.start_expr, gt.target_expr)
        if eq is True:
            gt.verified = "sympy"
            return gt
        if len(gt.question_claims) == 1 and not gt.question_claims[0].alts:
            c = gt.question_claims[0]
            if numeric_equiv(c.segs[0], c.segs[-1]) is True:
                gt.start_expr, gt.target_expr = c.segs[0], c.segs[-1]
                gt.verified = "sympy"
                gt.notes.append("proof sides taken from the question")
                return gt
        gt.notes.append("identity could not be confirmed")
        return gt
    sols = _solve_question(gt)
    src = "question"
    if sols is None:
        sols = _solve_from_formulas(gt)
        src = "formula"
    if sols is not None:
        if not _same_solutions(sols, gt.all_roots) and not _same_solutions(apply_domain(sols, gt.domain), gt.solutions):
            gt.notes.append(f"solutions overridden by sympy ({src}): model {gt.all_roots} -> {sols}")
        gt.all_roots = sols
        gt.solutions = apply_domain(sols, gt.domain)
        gt.verified = "sympy" if src == "question" else "canonical"
        return gt
    # last resort: does the model's own answer satisfy its own question equations?
    if gt.solutions and gt.question_claims:
        ok = []
        for inst in gt.instances():
            for c in gt.question_claims:
                r = residual(c)
                if r is None:
                    continue
                v = to_number(sp.sympify(r).subs(inst))
                ok.append(v is not None and values_equal(v, 0))
        if ok and all(ok):
            gt.verified = "sympy"
    return gt


def _pure_sympy(reading: Reading) -> GroundTruth:
    gt = GroundTruth()
    gt.question_claims = question_claims(reading.question_sympy)
    free: set = set()
    for c in gt.question_claims:
        r = residual(c)
        if r is not None:
            free |= r.free_symbols
    gt.unknowns = sorted(free, key=lambda s: s.name)
    gt.goal = "solve"
    sols = _solve_question(gt) if gt.unknowns else None
    if sols is not None:
        gt.solutions = gt.all_roots = sols
        gt.verified = "sympy"
    gt.notes.append("model unavailable: ground truth from SymPy only")
    return gt


# --------------------------------------------------------------------------- public API
def solve(reading: Reading, *, model: Optional[str] = None, think: Optional[bool] = None,
          samples: int = 2, use_cache: bool = True) -> GroundTruth:
    try:
        so = ask_model(reading, model=model, think=think, use_cache=use_cache)
    except Exception as e:  # model down / invalid JSON twice
        gt = _pure_sympy(reading)
        gt.notes.append(f"solve model failed: {str(e)[:120]}")
        return gt
    gt = check_ground_truth(from_solveout(so, reading.question_sympy))
    if gt.verified in ("sympy", "canonical") or samples < 2:
        return gt
    # self-consistency: an independent sample must agree on the answer
    try:
        so2 = ask_model(reading, model=model, think=think, temperature=0.6, use_cache=use_cache)
        gt2 = check_ground_truth(from_solveout(so2, reading.question_sympy))
    except Exception:
        gt.notes.append("self-consistency sample failed")
        return gt
    if gt2.verified in ("sympy", "canonical"):
        return gt2
    if gt.solutions and _same_solutions(gt.solutions, gt2.solutions):
        gt.verified = "self_consistency"
    elif gt.is_proof and gt2.is_proof:
        gt.verified = "self_consistency"
    else:
        gt.notes.append(f"samples disagree: {gt.solutions} vs {gt2.solutions}")
    return gt


def solveout_correct(so: SolveOut, expected: list[dict], question_sympy: Optional[list[str]] = None) -> bool:
    """Benchmark helper: are the model's solutions the expected ones (SymPy comparison, domain applied)?"""
    gt = from_solveout(so, question_sympy or [])
    exp = [{sp.Symbol(k) if isinstance(k, str) else k: sp.sympify(v) for k, v in e.items()} for e in expected]
    got = gt.solutions
    if len(got) != len(exp):
        return False
    for e in exp:
        if not any(all(any(values_equal(v, gv) for gk, gv in g.items() if gk.name == k.name) for k, v in e.items())
                   for g in got):
            return False
    return True
