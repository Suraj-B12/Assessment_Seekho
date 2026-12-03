"""VERIFY: check every student line twice, deterministically.

TRUTH    - is the line consistent with the problem's ground truth?
VALIDITY - does it follow from the student's OWN previous line / values (even wrong ones)?

Keeping the two apart is what lets us say "your algebra after line 2 is fine, only line 2
is off" (false but valid = error carried forward), or "right answer, wrong reasoning"
(true but invalid). SymPy decides wherever a line parses; the LLM judge is only a fallback
for lines that don't (proof reasons, words), and its accusations need 2 of 3 votes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import sympy as sp

from .groundtruth import GroundTruth
from .mathparse import (
    LOOSE,
    LHS,
    RHS,
    Claim,
    num,
    numeric_equiv,
    parse_line_texts,
    pretty,
    residual,
    safe_solve,
    set_equal,
    set_subset,
    to_number,
    values_equal,
    with_timeout,
)
from .replay import Transition, detect_split_using_c, proportional
from .schemas import Line, Reading

TRUTHS = ("true", "false", "unknown")
VALIDITIES = ("valid", "valid_extraneous", "invalid", "new_premise", "unknown")


@dataclass
class LineVerdict:
    line_id: int
    kind: str
    truth: str = "unknown"
    validity: str = "unknown"
    checker: str = ""
    bad_segment: Optional[int] = None
    culprit: Optional[str] = None            # sub-expression whose value changed, e.g. "-4*2*(-6)"
    culprit_value: Optional[str] = None      # its true value (from the student's own previous step)
    culprit_written: Optional[str] = None    # what the student turned it into
    lost_roots: Optional[list] = None
    extraneous: Optional[list] = None
    ecf: bool = False
    confidence: str = "high"
    detector_hits: list = field(default_factory=list)
    note: str = ""
    culprit_text: Optional[str] = None       # the culprit as the student wrote it, e.g. "− 4 × (2) × (−6)"
    # internal (not exported)
    good_value: Any = None
    transition: Any = None
    answer_values: Any = None
    answer_var: Any = None
    claims: list = field(default_factory=list)
    branch_parent: bool = False

    @property
    def is_error(self) -> bool:
        return self.truth == "false" or self.validity == "invalid"

    def to_public_dict(self) -> dict:
        return {
            "line_id": self.line_id, "kind": self.kind, "truth": self.truth, "validity": self.validity,
            "checker": self.checker, "bad_segment": self.bad_segment, "culprit": self.culprit_text or self.culprit,
            "ecf": self.ecf, "confidence": self.confidence, "detector_hits": list(self.detector_hits),
            "note": self.note,
        }


@dataclass
class _CV:                                     # one claim's verdict
    kind: str
    truth: str = "unknown"
    validity: str = "unknown"
    checker: str = ""
    bad: Optional[int] = None
    culprit: Optional[tuple] = None
    lost: Optional[list] = None
    extra: Optional[list] = None
    transition: Any = None
    answer: Any = None
    answer_var: Any = None
    confidence: str = "high"
    good: Any = None                       # true value of the bad segment (= value of the segment before it)
    culprit_text: Optional[str] = None


# --------------------------------------------------------------------------- student context
class Ctx:
    def __init__(self, gt: GroundTruth):
        self.gt = gt
        self.unknowns: list = list(gt.unknowns)
        self.values: dict = {k: v for k, v in gt.knowns.items() if to_number(v) is not None and k not in gt.unknowns}
        self.value_t: dict = {k: 0 for k in self.values}
        self.useg_of: dict = {}
        self.formulas: dict = {}                # sym -> (rhs, t)
        self.eqs: list = []                     # (t, claim, residual_raw)
        self.basis: list = []                   # independent residuals (systems)
        self.t = 0
        self.branch_parent: Optional[sp.Expr] = None
        self.chain_head: Any = None
        self.chain_last: Any = None
        self.chain_last_u: Any = None
        self.chain_last_text: Optional[str] = None
        self.text_of: dict = {}
        self.quad = _question_quadratic(gt)
        for c in gt.question_claims:
            r = residual(c)
            if r is not None:
                self.eqs.append((0, c, r))
                self._add_basis(self.sub(r))

    # --- substitution
    def sub(self, e: Any) -> Any:
        if e is None:
            return None
        vals = {k: v for k, v in self.values.items() if k not in self.unknowns}
        try:
            return sp.sympify(e).subs(vals)
        except Exception:
            return e

    def student_eval(self, e: Any) -> Any:
        """Evaluate with student's values and formulas (formulas first expanded)."""
        e = sp.sympify(e)
        for _ in range(3):
            fs = {h: rhs for h, (rhs, _t) in self.formulas.items() if h in e.free_symbols and self._formula_newer(h)}
            if not fs:
                break
            e = e.subs(fs)
        return self.sub(e)

    def _formula_newer(self, h: sp.Symbol) -> bool:
        return h in self.formulas and self.formulas[h][1] > self.value_t.get(h, -1)

    def head_value(self, h: sp.Symbol) -> tuple[Any, Any]:
        """Student's own value for h (only if the STUDENT defined it). Returns (value, unevaluated source)."""
        if self._formula_newer(h):
            v = self.student_eval(self.formulas[h][0])
            if to_number(v) is not None:
                return v, None
        if h in self.value_t and self.value_t[h] > 0:
            return self.values[h], self.useg_of.get(h)
        iv = self.instance_value(h)
        if iv is not None:
            return iv, None
        return None, None

    def instance_value(self, h: sp.Symbol) -> Any:
        """a_20 when the student stated a formula for a_n:  a_n.subs(n, 20)."""
        m = re.fullmatch(r"([A-Za-z]+)_(\d+)", h.name)
        if not m:
            return None
        base, idx = m.group(1), int(m.group(2))
        for fh, (rhs, _t) in self.formulas.items():
            fm = re.fullmatch(rf"{base}_([A-Za-z])", fh.name)
            if fm:
                var = sp.Symbol(fm.group(1))
                v = self.sub(rhs.subs(var, idx))
                if to_number(v) is not None:
                    return v
        return None

    # --- equations
    def reference(self) -> Optional[tuple]:
        """Most recent equation (or substituted formula) that involves the unknowns."""
        cands = []
        for t, c, r in self.eqs:
            rs = self.sub(r)
            if rs is not None and rs.free_symbols & set(self.unknowns):
                cands.append((t, c, rs))
        for h, (rhs, t) in self.formulas.items():
            rs = self.sub(h - rhs)
            if rs is not None and rs.free_symbols & set(self.unknowns) and not (rs.free_symbols - set(self.unknowns)):
                cands.append((t, None, rs))
        if not cands:
            return None
        return max(cands, key=lambda x: x[0])

    def _add_basis(self, r: Any) -> str:
        """Maintain independent linear residuals for systems. Returns 'dependent'|'added'|'replaced'|'nonlinear'."""
        if r is None or not (r.free_symbols & set(self.unknowns)):
            return "nonlinear"
        vec = _lin_vec(r, self.unknowns)
        if vec is None:
            return "nonlinear"
        if self.basis and _in_span(vec, [_lin_vec(b, self.unknowns) for b in self.basis]):
            return "dependent"
        if len(self.basis) >= max(1, len(self.unknowns)):
            self.basis.pop(0)
            self.basis.append(r)
            return "replaced"
        self.basis.append(r)
        return "added"


def _lin_vec(r: Any, unknowns: list) -> Optional[list]:
    try:
        p = sp.Poly(sp.expand(r), *unknowns)
    except Exception:
        return None
    if p.total_degree() > 1:
        return None
    coeffs = [p.coeff_monomial(u) for u in unknowns] + [p.coeff_monomial(1)]
    if any(to_number(c) is None for c in coeffs):
        return None
    return coeffs


def _in_span(v: list, basis: list) -> bool:
    basis = [b for b in basis if b is not None]
    if not basis:
        return False
    M = sp.Matrix(basis)
    return M.rank() == M.col_join(sp.Matrix([v])).rank()


def _question_quadratic(gt: GroundTruth) -> Optional[tuple]:
    if len(gt.unknowns) != 1:
        return None
    x = gt.unknowns[0]
    for c in gt.question_claims:
        r = residual(c)
        if r is None:
            continue
        try:
            p = sp.Poly(sp.expand(r), x)
        except Exception:
            continue
        if p.degree() == 2 and all(to_number(cf) is not None for cf in p.all_coeffs()):
            a, b, cc = p.all_coeffs()
            return (a, b, cc, x)
    return None


def _is_product_form(c: Claim, unknowns: list) -> bool:
    if c.alts:
        return all(not a.alts and len(a.segs) >= 2 for a in c.alts)
    if len(c.usegs) < 2:
        return False
    lhs, rhs = c.usegs[0], c.segs[-1]
    if not values_equal(rhs, 0):
        return False
    if not lhs.is_Mul:
        return False
    nonconst = [f for f in lhs.args if getattr(f, "free_symbols", set()) & set(unknowns)]
    return len(nonconst) >= 2


def _culprit(u_prev: Any, u_cur: Any) -> Optional[tuple]:
    """Which top-level term changed value between two chain segments."""
    if u_prev is None or u_cur is None:
        return None
    try:
        tp = list(sp.Add.make_args(u_prev))
        tc = list(sp.Add.make_args(u_cur))
        vp = [sp.sympify(t).doit() for t in tp]
        vc = [sp.sympify(t).doit() for t in tc]
    except Exception:
        return None
    used = [False] * len(tc)
    unmatched_p = []
    for t, v in zip(tp, vp):
        for j, w in enumerate(vc):
            if not used[j] and values_equal(v, w):
                used[j] = True
                break
        else:
            unmatched_p.append((t, v))
    unmatched_c = [(tc[j], vc[j]) for j in range(len(tc)) if not used[j]]
    if len(unmatched_p) == 1 and len(unmatched_c) == 1:
        (t, v), (_t2, w) = unmatched_p[0], unmatched_c[0]
        return (sp.sstr(t), v, w)
    try:
        return (sp.sstr(u_prev), sp.sympify(u_prev).doit(), sp.sympify(u_cur).doit())
    except Exception:
        return None


def _additive_chunks(text: str) -> list[str]:
    """Split '1 - 4*(2)*(-6)' into top-level signed terms ['1', '- 4*(2)*(-6)']."""
    out, depth, cur, prev = [], 0, "", ""
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch in "+-" and depth == 0 and cur.strip() and prev not in "*/^(":
            out.append(cur.strip())
            cur = ch
        else:
            cur += ch
        if not ch.isspace():
            prev = ch
    if cur.strip():
        out.append(cur.strip())
    return out


def culprit_text(seg_text: Optional[str], value: Any) -> Optional[str]:
    """The student's own sub-expression (as written) whose value is `value`."""
    from .mathparse import parse_math
    if not seg_text:
        return None
    for ch in _additive_chunks(seg_text):
        try:
            v = to_number(parse_math(ch))
        except Exception:
            v = None
        if v is not None and values_equal(v, value):
            t = ch[1:].strip() if ch.startswith("+") else ch
            return t.replace("**", "^").replace("*", " × ").replace("-", "−").replace("  ", " ").strip()
    return None


def _has_decimal(text: str) -> bool:
    return bool(re.search(r"\d\.\d", text or ""))


# --------------------------------------------------------------------------- claim classification
def _classify(c: Claim, ctx: Ctx) -> str:
    gt = ctx.gt
    unk = set(ctx.unknowns)
    if c.alts:
        if all(_answer_head(a, ctx) is not None for a in c.alts) and len({_answer_head(a, ctx) for a in c.alts}) == 1:
            return "answer"
        return "disjunction"
    if c.op in ("<", ">", "<=", ">=", "!="):
        return "relation"
    if c.op == "":
        return "bare"
    if c.cont:
        return "cont"
    if any(s in (LHS, RHS) for seg in c.segs for s in seg.free_symbols) or (gt.start_expr is not None and not (c.free() & unk) and c.free()):
        return "proof"
    head = c.segs[0]
    rest_free = set().union(*[s.free_symbols for s in c.segs[1:]]) if len(c.segs) > 1 else set()
    params = gt.parameters() | set(ctx.values) | set(ctx.formulas)
    if isinstance(head, sp.Symbol):
        if head in unk:
            if not rest_free:
                return "answer"
            if rest_free - unk and (rest_free - unk) & params:
                return "formula"
            return "equation"
        if not rest_free:
            return "value"
        if rest_free - unk:
            return "formula"
        return "equation"
    free = c.free()
    if not free:
        return "arith"
    if free & unk:
        return "equation"
    return "statement"


def _answer_head(c: Claim, ctx: Ctx) -> Optional[sp.Symbol]:
    if c.alts or c.op != "=" or len(c.segs) < 2 or c.cont:
        return None
    h = c.segs[0]
    if isinstance(h, sp.Symbol) and h in ctx.unknowns and all(not s.free_symbols for s in c.segs[1:]):
        return h
    return None


# --------------------------------------------------------------------------- checks
def _chain_check(seq: list, useq: list, loose: bool) -> tuple[Optional[int], Optional[tuple]]:
    """First index k where seq[k] != seq[k-1]; and the culprit term."""
    rel = 2e-3 if loose else 1e-9
    for k in range(1, len(seq)):
        a, b = seq[k - 1], seq[k]
        if a is None or b is None:
            continue
        eq = values_equal(a, b, rel=rel)
        if eq is None:
            eq = numeric_equiv(a, b, loose=loose)
        if eq is False:
            return k, _culprit(useq[k - 1], useq[k])
    return None, None


def _eq_truth(r: Any, ctx: Ctx, cv: _CV) -> None:
    gt = ctx.gt
    unk = [u for u in ctx.unknowns if u in r.free_symbols]
    if not unk:
        v = to_number(r)
        if v is not None:
            cv.truth = "true" if values_equal(v, 0) else "false"
        return
    if len(unk) == 1 and len(ctx.unknowns) == 1:
        x = unk[0]
        T = gt.truth_set(x)
        if not T:
            return
        S = safe_solve(r, x)
        if S is not None:
            if set_subset(T, S):
                cv.truth = "true"
                extra = [s for s in S if not any(values_equal(s, t) for t in T)]
                cv.extra = extra or None
            elif S and set_subset(S, T) and ctx.branch_parent is not None:
                cv.truth = "true"
            else:
                cv.truth = "false"
                if S and set_subset(S, T):       # strictly fewer roots than the truth
                    cv.lost = [t for t in T if not any(values_equal(t, s) for s in S)] or None
            return
    # instance test (systems, or unsolvable)
    res = []
    for inst in gt.instances():
        v = to_number(sp.sympify(r).subs(inst))
        res.append(None if v is None else values_equal(v, 0))
    if res and all(x is True for x in res):
        cv.truth = "true"
    elif any(x is False for x in res):
        cv.truth = "false"


def _eq_validity(r: Any, ctx: Ctx, cv: _CV, claim: Claim, line_id: int) -> None:
    unk_in = [u for u in ctx.unknowns if u in r.free_symbols]
    if len(ctx.unknowns) >= 2 and ctx.basis:
        vec = _lin_vec(r, ctx.unknowns)
        bvecs = [_lin_vec(b, ctx.unknowns) for b in ctx.basis]
        if vec is not None and all(b is not None for b in bvecs):
            cv.validity = "valid" if _in_span(vec, bvecs) else "invalid"
            cv.checker = "span"
            cv.transition = Transition(line_id, claim, r, basis=list(ctx.basis), unknowns=ctx.unknowns,
                                       values=dict(ctx.values), gt_env=ctx.gt.env(), quad=ctx.quad)
            return
    ref = ctx.reference()
    if ref is None:
        cv.validity = "new_premise"
        cv.checker = cv.checker or "new_premise"
        return
    _t, ref_claim, ref_r = ref
    sides = None
    if ref_claim is not None and not ref_claim.alts and len(ref_claim.segs) >= 2:
        sides = (ctx.sub(ref_claim.segs[0]), ctx.sub(ref_claim.segs[-1]))
    tr = Transition(line_id, claim, r, ref=ref_claim, ref_res=ref_r, ref_sides=sides, basis=list(ctx.basis),
                    unknowns=ctx.unknowns, values=dict(ctx.values), gt_env=ctx.gt.env(), quad=ctx.quad)
    cv.transition = tr
    if proportional(r, ref_r, ctx.unknowns):
        cv.validity, cv.checker = "valid", "residual_ratio"
        return
    if len(unk_in) == 1:
        x = unk_in[0]
        S, R = safe_solve(r, x), safe_solve(ref_r, x)
        tr.ref_roots = R
        if ctx.branch_parent is not None and S:
            P = safe_solve(ctx.branch_parent, x)
            if P and set_subset(S, P) and not set_equal(S, P):
                cv.validity, cv.checker = "valid", "branch"
                return
        if S is not None and R is not None:
            cv.checker = "solution_set"
            if set_equal(S, R):
                cv.validity = "valid"
            elif set_subset(R, S):
                cv.validity = "valid_extraneous"
                cv.extra = [s for s in S if not any(values_equal(s, t) for t in R)] or cv.extra
            elif S and set_subset(S, R):
                cv.validity = "invalid"
                cv.lost = [t for t in R if not any(values_equal(t, s) for s in S)]
                tr.lost_roots = cv.lost
            else:
                cv.validity = "invalid"
            return
    eq = numeric_equiv(r, ref_r)
    cv.validity = "unknown" if eq is None else ("valid" if eq else "invalid")
    cv.checker = "numeric_equiv"


def _check_claim(c: Claim, ctx: Ctx, line: Line, rough: bool) -> _CV:
    gt = ctx.gt
    kind = _classify(c, ctx)
    cv = _CV(kind=kind)
    loose = _has_decimal(c.text) or _has_decimal(line.raw)

    if kind in ("answer", "disjunction", "equation"):
        if kind == "answer":
            alts = c.alts or [c]
            var = _answer_head(alts[0], ctx)
            vals = set()
            for a in alts:
                bad, cul = _chain_check(a.segs[1:], a.usegs[1:], loose)
                if bad is not None:
                    cv.validity, cv.bad, cv.culprit, cv.checker = "invalid", bad + 1, cul, "arith_exact"
                    cv.good = to_number(a.segs[bad])
                    if cul is not None and len(a.seg_texts) == len(a.segs):
                        cv.culprit_text = culprit_text(a.seg_texts[bad], cul[1])
                vals.add(a.segs[-1])
            cv.answer, cv.answer_var = vals, var
            r = sp.Mul(*[var - v for v in vals])
            # truth: set comparison
            T = gt.truth_set(var)
            if T:
                if set_equal(vals, T):
                    cv.truth = "true"
                elif set_subset(vals, T) and (ctx.branch_parent is not None or len(ctx.unknowns) > 1):
                    cv.truth = "true"
                else:
                    cv.truth = "false"
                    if set_subset(vals, T):
                        cv.lost = [t for t in T if not any(values_equal(t, s) for s in vals)] or None
                    cv.extra = [s for s in vals if not any(values_equal(s, t) for t in T)] or None
            if cv.validity != "invalid":
                iv = ctx.instance_value(var) if len(alts) == 1 else None
                if iv is not None and ctx.reference() is None:
                    ok = values_equal(iv, alts[0].segs[1])
                    cv.validity, cv.checker = ("valid" if ok else "invalid"), "instance"
                else:
                    _eq_validity(r, ctx, cv, c, line.n)
                    if cv.transition is not None:
                        cv.transition.answer_set = vals
            if not rough:
                _absorb_eq(ctx, c, r)
                if len(alts) == 1:
                    ctx.chain_head, ctx.chain_last, ctx.chain_last_u = var, alts[0].segs[-1], alts[0].usegs[-1]
            return cv
        r = residual(c)
        if r is None:
            return cv
        r = ctx.sub(r)
        # internal identity chain (a = b = 0)
        if len(c.segs) > 2:
            for k in range(1, len(c.segs) - 1):
                a, b = ctx.sub(c.segs[k - 1]), ctx.sub(c.segs[k])
                if a.free_symbols and b.free_symbols and numeric_equiv(a, b) is False:
                    cv.validity, cv.bad, cv.checker = "invalid", k, "numeric_equiv"
        _eq_truth(r, ctx, cv)
        if cv.validity != "invalid":
            _eq_validity(r, ctx, cv, c, line.n)
        if not cv.checker:
            cv.checker = "solution_set"
        if not rough:
            _absorb_eq(ctx, c, r)
        return cv

    if kind == "formula":
        head, rhs = c.segs[0], c.segs[-1]
        cv.validity, cv.checker = "new_premise", "formula"
        verdict = None
        if head in gt.canonical:
            verdict = numeric_equiv(rhs, gt.canonical[head])
            cv.checker = "formula_canonical"
        if verdict is None:
            for case in gt.known_cases:
                if head not in case:
                    continue
                env = {**gt.env(), **case}
                lv, rv = to_number(sp.sympify(rhs).subs(env)), to_number(case[head])
                if lv is not None and rv is not None:
                    verdict = values_equal(lv, rv)
                    cv.checker = "known_case"
                    if verdict is False:
                        break
        if verdict is None:
            res = []
            for inst in gt.instances():
                lv, rv = to_number(sp.sympify(head).subs(inst)), to_number(sp.sympify(rhs).subs(inst))
                if lv is not None and rv is not None:
                    res.append(values_equal(lv, rv))
            if res:
                verdict = all(res)
                cv.checker = "instance"
        cv.truth = "unknown" if verdict is None else ("true" if verdict else "false")
        cv.transition = Transition(line.n, c, None, unknowns=ctx.unknowns, values=dict(ctx.values),
                                   gt_env=gt.env(), quad=ctx.quad, head=head, formula_rhs=rhs)
        if not rough:
            ctx.t += 1
            ctx.formulas[head] = (rhs, ctx.t)
            r = ctx.sub(head - rhs)
            if r is not None and r.free_symbols & set(ctx.unknowns) and not (r.free_symbols - set(ctx.unknowns)):
                ctx.eqs.append((ctx.t, c, head - rhs))
            ctx.chain_head, ctx.chain_last, ctx.chain_last_u = head, rhs, c.usegs[-1]
        return cv

    if kind in ("value", "arith", "cont", "proof", "bare"):
        if kind == "bare" and not (gt.start_expr is not None or ctx.chain_last is not None):
            return cv
        segs, usegs = list(c.segs), list(c.usegs)
        if gt.start_expr is not None:
            pr = {LHS: gt.start_expr, RHS: gt.target_expr if gt.target_expr is not None else RHS}
            segs = [s.subs(pr) if isinstance(s, sp.Basic) else s for s in segs]
        head = None
        seq, useq = [], []
        if kind == "value":
            head = segs[0]
            hv, hsrc = ctx.head_value(head)
            seq = [hv] + segs[1:]
            useq = [hsrc] + usegs[1:]
            offset = 0
        elif kind in ("cont", "bare"):
            head = ctx.chain_head
            seq = [ctx.chain_last] + segs
            useq = [ctx.chain_last_u] + usegs
            offset = -1
        elif kind == "proof":
            seq, useq = list(segs), list(usegs)
            offset = 0
        else:  # arith
            seq, useq = list(segs), list(usegs)
            offset = 0
        seq_eval = [ctx.sub(s) if s is not None else None for s in seq]
        texts = list(c.seg_texts) if len(c.seg_texts) == len(c.segs) else [None] * len(c.segs)
        if kind == "value":
            ttexts = [ctx.text_of.get(head)] + texts[1:]
        elif kind in ("cont", "bare"):
            ttexts = [ctx.chain_last_text] + texts
        else:
            ttexts = texts
        bad, cul = _chain_check(seq_eval, useq, loose)
        if bad is not None:
            cv.validity, cv.bad, cv.culprit = "invalid", bad + offset, cul
            cv.good = to_number(seq_eval[bad - 1])
            if cul is not None:
                cv.culprit_text = culprit_text(ttexts[bad - 1] if bad - 1 < len(ttexts) else None, cul[1])
            cv.checker = "arith_exact" if all(to_number(s) is not None for s in seq_eval if s is not None) else "numeric_equiv"
        elif kind == "value" and seq[0] is None:
            cv.validity, cv.checker = "new_premise", "given"
        elif kind == "proof" and not c.cont and ctx.chain_last is None:
            cv.validity, cv.checker = "new_premise", "numeric_equiv"
        else:
            cv.validity = "valid"
            cv.checker = cv.checker or ("arith_exact" if all(to_number(s) is not None for s in seq_eval if s is not None) else "numeric_equiv")
        # truth
        ref_val = None
        if kind in ("value",) or (kind in ("cont", "bare") and head is not None and not isinstance(head, str)):
            if head is not None and isinstance(head, sp.Basic):
                ref_val = gt.value_of(head) if isinstance(head, sp.Symbol) else None
                if ref_val is None and isinstance(head, sp.Symbol):
                    ref_val = _gt_instance_value(gt, head)
        target_expr = None
        if gt.start_expr is not None and (kind == "proof" or (kind in ("cont", "bare") and ctx.chain_head == "proof")):
            target_expr = gt.start_expr
        check_segs = segs[1:] if kind == "value" else segs
        if ref_val is not None:
            res = [values_equal(ctx.sub(s), ref_val, rel=2e-3 if loose else 1e-9) for s in check_segs]
            cv.truth = "false" if any(r is False for r in res) else ("true" if res and all(r is True for r in res) else "unknown")
        elif target_expr is not None:
            res = [numeric_equiv(s, target_expr, loose=loose) for s in check_segs]
            cv.truth = "false" if any(r is False for r in res) else ("true" if res and all(r is True for r in res) else "unknown")
        elif kind == "arith":
            cv.truth = "true" if bad is None else "false"
        elif kind in ("cont", "bare") and ctx.chain_last is not None and to_number(ctx.chain_last) is not None:
            cv.truth = "unknown"
        cv.transition = Transition(line.n, c, None, unknowns=ctx.unknowns, values=dict(ctx.values), gt_env=gt.env(),
                                   quad=ctx.quad, head=head if isinstance(head, sp.Symbol) else None,
                                   prev_expr=useq[0] if kind in ("cont", "bare") else None,
                                   cur_expr=segs[0] if kind in ("cont", "bare") else None,
                                   seg_values=[to_number(ctx.sub(s)) for s in segs])
        hh = head if kind == "value" else ctx.chain_head
        if isinstance(hh, sp.Symbol) and hh in ctx.unknowns and to_number(ctx.sub(segs[-1])) is not None:
            cv.answer, cv.answer_var = {to_number(ctx.sub(segs[-1]))}, hh
        if not rough:
            last, last_u = segs[-1], usegs[-1]
            if kind == "value":
                ctx.t += 1
                ctx.values[head] = to_number(last) if to_number(last) is not None else last
                ctx.value_t[head] = ctx.t
                ctx.useg_of[head] = last_u
                ctx.chain_head = head
            elif kind == "proof":
                ctx.chain_head = "proof"
            elif kind == "arith":
                ctx.chain_head = None
            ctx.chain_last, ctx.chain_last_u = last, last_u
            ctx.chain_last_text = texts[-1] if texts else None
            if kind == "value":
                ctx.text_of[head] = texts[-1]
            if kind in ("cont", "bare") and isinstance(ctx.chain_head, sp.Symbol):
                ctx.text_of[ctx.chain_head] = texts[-1]
                h = ctx.chain_head
                ctx.t += 1
                ctx.values[h] = to_number(last) if to_number(last) is not None else last
                ctx.value_t[h] = ctx.t
                ctx.useg_of[h] = last_u
        return cv

    if kind == "relation":
        lhs, rhs = c.segs[0], c.segs[-1]
        op = {"<": sp.Lt, ">": sp.Gt, "<=": sp.Le, ">=": sp.Ge, "!=": sp.Ne}[c.op]

        def _rel(env_eval):
            try:
                a, b = to_number(env_eval(lhs)), to_number(env_eval(rhs))
                if a is None or b is None:
                    return None
                return bool(op(a, b))
            except Exception:
                return None

        inst = gt.instances()[0] if gt.instances() else {}
        tv = _rel(lambda e: sp.sympify(e).subs(inst))
        sv = _rel(ctx.student_eval)
        cv.truth = "unknown" if tv is None else ("true" if tv else "false")
        cv.validity = "unknown" if sv is None else ("valid" if sv else "invalid")
        cv.checker = "rule"
        return cv

    return cv   # statement / unverifiable


def _gt_instance_value(gt: GroundTruth, h: sp.Symbol) -> Any:
    m = re.fullmatch(r"([A-Za-z]+)_(\d+)", h.name)
    if not m:
        return None
    base, idx = m.group(1), int(m.group(2))
    for fh, rhs in gt.canonical.items():
        fm = re.fullmatch(rf"{base}_([A-Za-z])", fh.name)
        if fm:
            v = to_number(rhs.subs(sp.Symbol(fm.group(1)), idx).subs(gt.env()))
            if v is not None:
                return v
    return None


def _absorb_eq(ctx: Ctx, c: Claim, r: Any) -> None:
    ctx.t += 1
    ctx.eqs.append((ctx.t, c, r))
    if len(ctx.unknowns) >= 2:
        ctx._add_basis(r)
    if _is_product_form(c, ctx.unknowns) and not (c.alts and all(_answer_head(a, ctx) for a in c.alts)):
        ctx.branch_parent = r
    elif ctx.branch_parent is not None and len(ctx.unknowns) == 1:
        x = ctx.unknowns[0]
        S, P = safe_solve(r, x), safe_solve(ctx.branch_parent, x)
        if not (S and P and set_subset(S, P)):
            ctx.branch_parent = None
    ctx.chain_head, ctx.chain_last, ctx.chain_last_u = None, None, None


_ORDER_T = {"false": 0, "unknown": 1, "true": 2}


def _aggregate(cvs: list[_CV], line: Line) -> LineVerdict:
    v = LineVerdict(line_id=line.n, kind=line.kind)
    if not cvs:
        v.truth, v.validity, v.checker, v.kind = "unknown", "unknown", "", "unverifiable"
        return v
    truths = [c.truth for c in cvs]
    v.truth = "false" if "false" in truths else ("true" if all(t == "true" for t in truths) else "unknown")
    vals = [c.validity for c in cvs]
    if "invalid" in vals:
        v.validity = "invalid"
    elif "unknown" in vals and all(x in ("unknown", "new_premise") for x in vals) and "new_premise" not in vals:
        v.validity = "unknown"
    elif "valid_extraneous" in vals:
        v.validity = "valid_extraneous"
    elif "valid" in vals:
        v.validity = "valid"
    elif "new_premise" in vals:
        v.validity = "new_premise"
    else:
        v.validity = "unknown"
    first = next((c for c in cvs if c.validity == "invalid"), None) or next((c for c in cvs if c.truth == "false"), None) or cvs[-1]
    v.checker = first.checker
    v.bad_segment = first.bad
    if first.culprit:
        v.culprit = first.culprit[0]
        v.culprit_value = sp.sstr(first.culprit[1])
        v.culprit_written = sp.sstr(first.culprit[2])
    v.culprit_text = first.culprit_text
    v.good_value = first.good
    v.lost_roots = first.lost
    v.extraneous = first.extra
    v.transition = first.transition
    ans = [c for c in cvs if c.answer is not None]
    if ans:
        v.answer_values, v.answer_var = ans[-1].answer, ans[-1].answer_var
    v.kind = line.kind if line.kind in ("rough_work", "crossed_out", "statement") else first.kind
    return v


def last_value(v: "LineVerdict") -> Any:
    """The last numeric value written on a line (for goal-error / answer checks)."""
    for c in reversed(v.claims or []):
        if c.alts:
            continue
        for seg in reversed(c.segs):
            n = to_number(seg)
            if n is not None:
                return n
    return None


# --------------------------------------------------------------------------- public API
def verify_lines(reading: Reading, gt: GroundTruth, use_llm: bool = True) -> list[LineVerdict]:
    ctx = Ctx(gt)
    out: list[LineVerdict] = []
    for line in reading.lines:
        if line.kind == "crossed_out":
            out.append(LineVerdict(line_id=line.n, kind="crossed_out", note="crossed out by the student"))
            continue
        claims = parse_line_texts(line.sympy, line.raw)
        rough = line.kind == "rough_work"
        cvs = []
        tok = LOOSE.set(_has_decimal(line.raw) or any(_has_decimal(f) for f in line.sympy))
        try:
            for c in claims:
                cvs.append(_check_claim(c, ctx, line, rough))
        finally:
            LOOSE.reset(tok)
        v = _aggregate([cv for cv in cvs if not (cv.kind == "bare" and cv.truth == "unknown" and cv.validity == "unknown")], line)
        v.claims = claims
        if rough:
            v.kind = "rough_work"
            if v.validity not in ("invalid",):
                v.validity = "new_premise"
        if ctx.branch_parent is not None and claims and any(_is_product_form(c, ctx.unknowns) for c in claims):
            v.branch_parent = True
        if ctx.quad and v.truth == "true" and any(detect_split_using_c(c, ctx.quad) for c in claims):
            v.detector_hits.append("QE_SPLIT_USING_C")
        out.append(v)
    if use_llm:
        judge_unknowns(out, reading, gt)
    return out


# --------------------------------------------------------------------------- LLM judge (fallback only)
def judge_unknowns(verdicts: list[LineVerdict], reading: Reading, gt: GroundTruth, votes: int = 3) -> None:
    """Judge only the lines SymPy could not decide. Acceptance needs 1 vote, an accusation 2 of 3."""
    todo = [v for v in verdicts if v.kind not in ("crossed_out", "rough_work") and
            (v.kind == "unverifiable" or (v.truth == "unknown" and v.validity == "unknown"))]
    if not todo:
        return
    from pydantic import BaseModel, Field

    from . import llm

    class J(BaseModel):
        line: int
        verdict: str = Field(description="valid | invalid | uncertain")
        part: str | None = None
        reason: str = ""

    class JOut(BaseModel):
        judgements: list[J] = Field(default_factory=list)

    system = (Path(__file__).resolve().parent.parent / "prompts" / "judge.md").read_text(encoding="utf-8")
    lines_txt = "\n".join(f"{l.n}: {l.raw}" for l in reading.lines if l.kind != "crossed_out")
    user = (f"Question: {reading.question_text}\nGivens: {{{', '.join(f'{k}={v}' for k, v in gt.knowns.items())}}}\n"
            f"Student lines (verbatim, numbered):\n{lines_txt}\n\nCheck lines: {[v.line_id for v in todo]}\n"
            f"Reference (context only; other valid methods are fine): {' ; '.join(gt.reference_steps)}")

    def run(temp: float) -> dict:
        try:
            out = llm.call("judge", system, user, schema=JOut, temperature=temp, think=False, timeout=240,
                           use_cache=temp == 0.0)
            return {j.line: j for j in out.judgements}  # type: ignore[union-attr]
        except Exception:
            return {}

    first = run(0.0)
    extra: list[dict] = []
    if any(j.verdict == "invalid" for j in first.values()):
        extra = [run(0.7) for _ in range(votes - 1)]
    for v in todo:
        j = first.get(v.line_id)
        if j is None:
            continue
        if j.verdict == "valid":
            v.validity, v.checker, v.confidence = "valid", "llm_judge", "medium"
        elif j.verdict == "invalid":
            n_inv = 1 + sum(1 for e in extra if e.get(v.line_id) is not None and e[v.line_id].verdict == "invalid")
            if n_inv >= 2:
                v.validity, v.checker, v.confidence = "invalid", "llm_judge", "medium"
                v.note = j.reason
                v.culprit = j.part
            else:
                v.checker, v.confidence = "llm_judge", "low"
