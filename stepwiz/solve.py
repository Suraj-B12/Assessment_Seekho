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


# Standard results a small local model sometimes misremembers. Only the sheet that matches the question is
# added, so a page on another topic sends exactly the same prompt as before.
_FORMULA_SHEETS = [
    (re.compile(r"[∪∩]|\bunion\b|\bintersection\b|n\s*\(\s*A", re.I),
     "n(A ∪ B) = n(A) + n(B) − n(A ∩ B)   (inclusion–exclusion: the overlap is SUBTRACTED once)"),
    (re.compile(r"[αβ]|\balpha\b|\bbeta\b|\bzeroe?s\b", re.I),
     "For ax² + bx + c with zeroes α, β:  α + β = −b/a,  αβ = c/a,  α² + β² = (α + β)² − 2αβ,  "
     "(α − β)² = (α + β)² − 4αβ,  1/α + 1/β = (α + β)/(αβ)"),
    (re.compile(r"\bcircle\b|\bradius\b|\bdiameter\b", re.I),
     "Circle of radius r: area = πr², circumference = 2πr, area of sector = (θ/360)·πr²"),
]


def _formula_sheet(question: str) -> str:
    hits = [sheet for pat, sheet in _FORMULA_SHEETS if pat.search(question or "")]
    return ("\n\nSTANDARD RESULTS (exact, use them):\n" + "\n".join(f"- {h}" for h in hits)) if hits else ""


def _user_message(reading: Reading) -> str:
    lines = "\n".join(f"  {l.n}. {l.raw}" + (f"    [sympy: {' ; '.join(l.sympy)}]" if l.sympy else "")
                      for l in reading.lines if l.kind != "crossed_out")
    qs = "; ".join(reading.question_sympy) if reading.question_sympy else "(none given)"
    return (f"QUESTION:\n{reading.question_text}\n\nQuestion in SymPy form (may be incomplete): {qs}"
            f"{_formula_sheet(reading.question_text)}\n\n"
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
    if len(gt.unknowns) > 1:              # e.g. section formula: x and y each have their own formula
        env = {**{k: v for k, v in gt.knowns.items() if to_number(v) is not None},
               **{k: v for k, v in gt.intermediates.items() if to_number(v) is not None and k not in gt.unknowns}}
        sol = {}
        for u in gt.unknowns:
            v = to_number(sp.sympify(gt.canonical[u]).subs(env)) if u in gt.canonical else None
            if v is None:
                return None
            sol[u] = v
        return [sol]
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


# Standard Class 10 formulas. A model formula that matches one of these (up to renaming of symbols) is trusted
# enough for SymPy to recompute the answer from it and override the model.
_a, _b, _c, _d, _n, _l, _h, _r, _m, _f0, _f1, _f2, _x1, _x2, _y1, _y2, _t, _p = sp.symbols(
    "a b c d n l h r m f0 f1 f2 x1 x2 y1 y2 t p", positive=True)
STD_FORMULAS = [
    _a + (_n - 1) * _d, _n / 2 * (2 * _a + (_n - 1) * _d), _n / 2 * (_a + _l), _l - (_n - 1) * _d,
    sp.sqrt((_x2 - _x1) ** 2 + (_y2 - _y1) ** 2), sp.sqrt(_x1 ** 2 + _y1 ** 2),
    (_m * _x2 + _n * _x1) / (_m + _n), (_x1 + _x2) / 2,
    _b ** 2 - 4 * _a * _c, (-_b + sp.sqrt(_b ** 2 - 4 * _a * _c)) / (2 * _a), (-_b - sp.sqrt(_b ** 2 - 4 * _a * _c)) / (2 * _a),
    -_b / _a, _c / _a,
    _t / 360 * sp.pi * _r ** 2, _t / 360 * 2 * sp.pi * _r, sp.pi * _r ** 2, 2 * sp.pi * _r,
    sp.pi * _r ** 2 * _h, sp.pi * _r ** 2 * _h / 3, sp.Rational(4, 3) * sp.pi * _r ** 3, sp.Rational(2, 3) * sp.pi * _r ** 3,
    2 * sp.pi * _r * _h, 2 * sp.pi * _r * (_r + _h), 4 * sp.pi * _r ** 2, 3 * sp.pi * _r ** 2, sp.pi * _r * _l,
    sp.pi * _r * (_r + _l), sp.sqrt(_r ** 2 + _h ** 2), _l * _b * _h, 2 * (_l * _b + _b * _h + _h * _l),
    _l + (_f1 - _f0) / (2 * _f1 - _f0 - _f2) * _h, _l + (_n / 2 - _c) / _f0 * _h, 1 - _p, sp.sqrt(1 - _p ** 2),
]


def _same_up_to_renaming(e: Any, f: Any) -> bool:
    import itertools
    import random
    es, fs = sorted(e.free_symbols, key=str), sorted(f.free_symbols, key=str)
    if len(es) != len(fs) or not es or len(es) > 6:
        return False
    try:
        fe = sp.lambdify(es, e, "mpmath")
    except Exception:
        return False
    rng = random.Random(7)
    pts = [[rng.uniform(1.1, 3.9) for _ in es] for _ in range(2)]
    for perm in itertools.permutations(fs):
        try:
            ff = sp.lambdify(perm, f, "mpmath")
            if all(abs(complex(fe(*pt)) - complex(ff(*pt))) <= 1e-9 * max(1.0, abs(complex(ff(*pt)))) for pt in pts):
                return True
        except Exception:
            continue
    return False


def is_standard_formula(e: Any) -> bool:
    e = sp.sympify(e)
    return any(_same_up_to_renaming(e, f) for f in STD_FORMULAS)


def formulas_trusted(gt: GroundTruth) -> bool:
    used = [rhs for h, rhs in gt.canonical.items()]
    if used and all(is_standard_formula(r) for r in used):
        return True
    return formulas_pass_known_cases(gt)


def formulas_pass_known_cases(gt: GroundTruth) -> bool:
    """The model's canonical formulas reproduce its own small known cases (at least one checked, none failing)."""
    env = {k: v for k, v in gt.knowns.items() if to_number(v) is not None}
    checked = 0
    for case in gt.known_cases:
        for h, rhs in gt.canonical.items():
            if h not in case:
                continue
            sub = {**{k: v for k, v in env.items() if k not in case}, **{k: v for k, v in case.items() if k != h}}
            v = to_number(sp.sympify(rhs).subs(sub))
            if v is None:
                continue
            if not values_equal(v, case[h]):
                return False
            checked += 1
    return checked > 0


def _square_consistency(gt: GroundTruth) -> None:
    """The reference states x² (as 'x_squared', recomputed by SymPy from its own formula) but its x
    disagrees, e.g. x² = 169 − 144 = 25 alongside x = √313 copied from the student. Trust the
    SymPy-computed square and re-derive x from it."""
    if len(gt.unknowns) != 1 or not gt.solutions:
        return
    u = gt.unknowns[0]
    for h, val in gt.intermediates.items():
        if not re.fullmatch(rf"{re.escape(str(u))}_?(squared|sq|2)", str(h)):
            continue
        v = to_number(val)
        if v is None or v < 0:
            continue
        if all(to_number(s.get(u)) is not None and values_equal(to_number(s[u]) ** 2, v) for s in gt.solutions):
            return
        roots = [{u: sp.sqrt(v)}] if v == 0 else [{u: -sp.sqrt(v)}, {u: sp.sqrt(v)}]
        gt.all_roots = roots
        dom = apply_domain(roots, gt.domain)
        gt.solutions = dom if gt.domain else [{u: sp.sqrt(v)}]   # a length/distance: the positive root
        gt.notes.append(f"solution re-derived from {h} = {v}")
        return


def check_ground_truth(gt: GroundTruth) -> GroundTruth:
    """SymPy pass over a model-built GroundTruth. Mutates and returns it."""
    # a formula's value that the question GIVES (a_n = 78 while n is unknown) is a known, not an intermediate
    for h, rhs in list(gt.canonical.items()):
        if h in gt.intermediates and set(gt.unknowns) & sp.sympify(rhs).free_symbols:
            gt.knowns[h] = gt.intermediates.pop(h)
    gt.notes.extend(heal_with_formulas(gt))
    _square_consistency(gt)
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
        if sols is not None and not _same_solutions(apply_domain(sols, gt.domain), gt.solutions)                 and not formulas_trusted(gt):
            # the model's formula/knowns may be the thing that's wrong (units, names): don't override blindly;
            # solve() lets a second sample decide between the two
            gt.candidate_solutions = apply_domain(sols, gt.domain)
            gt.notes.append(f"formula gives {sols}, model says {gt.solutions}: needs a second opinion")
            return gt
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
def _greek_expr(name: str) -> Optional[sp.Expr]:
    """'α²+β²' / 'αβ' / '1/α + 1/β' (a symbol name the model invented) -> expression in alpha, beta."""
    s = str(name).replace("α", "(alpha)").replace("β", "(beta)").replace("²", "**2").replace("³", "**3")
    s = re.sub(r"\b(alpha|beta)\b", r"(\1)", s) if "(alpha)" not in s and "(beta)" not in s else s
    if "alpha" not in s and "beta" not in s:
        return None
    s = re.sub(r"\)\s*(?=[(\w])", ")*", s)
    s = re.sub(r"(\d)\s*(?=\()", r"\1*", s)
    try:
        return sp.sympify(s, locals={"alpha": sp.Symbol("alpha"), "beta": sp.Symbol("beta")})
    except Exception:
        return None


def _zeroes_truth(gt: GroundTruth, reading: Reading) -> bool:
    """α, β are the zeroes of a quadratic in the question: any symmetric expression in them is fixed.
    Evaluate it from the exact roots instead of trusting the model's arithmetic."""
    if not re.search(r"[αβ]|\balpha\b|\bbeta\b|\bzeroe?s\b", reading.question_text or "", re.I):
        return False
    poly = None
    for s in reading.question_sympy:
        e = None
        try:
            parts = s.split("=")
            e = sp.sympify(parts[0]) - (sp.sympify(parts[1]) if len(parts) == 2 else 0)
        except Exception:
            continue
        syms = e.free_symbols
        if len(syms) == 1 and sp.degree(e, next(iter(syms))) == 2:
            poly = (e, next(iter(syms)))
            break
    if poly is None or not gt.unknowns:
        return False
    r = sp.roots(sp.Poly(poly[0], poly[1]))
    rs = [k for k, m in r.items() for _ in range(m)]
    if len(rs) != 2:
        return False
    al, be = sp.Symbol("alpha"), sp.Symbol("beta")
    sol = {}
    for u in gt.unknowns:
        ex = _greek_expr(u)
        if ex is None or ex.free_symbols - {al, be}:
            return False
        v1 = sp.nsimplify(sp.simplify(ex.subs({al: rs[0], be: rs[1]})))
        v2 = sp.nsimplify(sp.simplify(ex.subs({al: rs[1], be: rs[0]})))
        if sp.simplify(v1 - v2) != 0:
            return False                        # not symmetric: depends on which zero is α
        sol[u] = v1
    if gt.solutions and _same_solutions(gt.solutions, [sol]):
        gt.verified = "sympy"
        return True
    gt.notes.append(f"zeroes of {poly[0]}: SymPy gives {sol}, model said {gt.solutions}")
    gt.solutions = gt.all_roots = [sol]
    gt.verified = "sympy"
    return True


def _sets_truth(gt: GroundTruth) -> bool:
    """n(A ∪ B) = n(A) + n(B) − n(A ∩ B): solve it for whichever of the four the question asks."""
    key = lambda s: re.sub(r"[^A-Za-z0-9∪∩]", "", str(s))
    vals = {key(k): to_number(v) for k, v in gt.knowns.items() if to_number(v) is not None}
    if len(gt.unknowns) != 1:
        return False
    u = gt.unknowns[0]
    m = re.fullmatch(r"n([A-Z])([∪∩])([A-Z])", key(u))
    if not m:
        return False
    A, op, B = m.groups()
    nA, nB = vals.get(f"n{A}"), vals.get(f"n{B}")
    other = vals.get(f"n{A}{'∩' if op == '∪' else '∪'}{B}") or vals.get(f"n{B}{'∩' if op == '∪' else '∪'}{A}")
    if nA is None or nB is None or other is None:
        return False
    v = nA + nB - other                         # union = A + B − inter  and  inter = A + B − union
    if gt.solutions and _same_solutions(gt.solutions, [{u: v}]):
        gt.verified = "sympy"
        return True
    gt.notes.append(f"inclusion–exclusion gives {u} = {v}, model said {gt.solutions}")
    gt.solutions = gt.all_roots = [{u: v}]
    gt.intermediates[u] = v
    gt.verified = "sympy"
    return True


def solve(reading: Reading, *, model: Optional[str] = None, think: Optional[bool] = False,
          samples: int = 2, use_cache: bool = True) -> GroundTruth:
    gt = _solve_model(reading, model=model, think=think, samples=samples, use_cache=use_cache)
    try:
        _zeroes_truth(gt, reading) or _sets_truth(gt)
    except Exception as e:  # pragma: no cover - a structural check must never break solving
        gt.notes.append(f"structural check skipped: {str(e)[:80]}")
    return gt


def _solve_model(reading: Reading, *, model: Optional[str] = None, think: Optional[bool] = False,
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
    cand = gt.candidate_solutions or gt2.candidate_solutions
    if cand and (_same_solutions(gt2.solutions, cand) or _same_solutions(gt.solutions, cand)):
        gt.solutions = cand                       # one model sample agrees with the formula computation
        gt.verified = "self_consistency"
        gt.notes.append("formula answer confirmed by a second sample")
    elif gt.solutions and _same_solutions(gt.solutions, gt2.solutions):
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
