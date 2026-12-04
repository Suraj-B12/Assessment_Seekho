"""DIAGNOSE: from per-line verdicts to one explainable diagnosis.

  error_line       first line that is false or invalid (red circle)
  root_cause_line  may lie upstream (e.g. the split-the-middle-term pair chosen with c instead of a*c)
  ecf_lines        later lines that are false but validly derived (amber: right method, inherited value)
  outcome          correct | incomplete | wrong | right_answer_wrong_reasoning | goal_error |
                   copied_question_wrong | needs_confirmation
  error_type       copy_error | false_formula | setup_error | lost_root | domain_not_applied |
                   sign_slip | arith_slip | misconception | invalid_transformation | goal_error
  misconception_id only when a bug REPLAY reproduces the student's line (or a library detector fires)
  witness          evidence the student can check themselves; never contains the answer
  corrected_step   HIDDEN: only for BOTTOM_OUT; stripped by to_public_dict()
"""
from __future__ import annotations

import itertools
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

import sympy as sp

from .groundtruth import GroundTruth
from .mathparse import (
    DEG,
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
from .replay import ReplayResult, entry, library_replay, llm_hypotheses, proportional
from .schemas import Line, Reading
from .verify import LineVerdict, last_value, verify_lines

LADDER = {"sign_slip": "slip", "arith_slip": "slip", "misconception": "misconception", "false_formula": "misconception",
          "lost_root": "misconception", "domain_not_applied": "misconception", "setup_error": "setup",
          "goal_error": "setup", "copy_error": "setup", "invalid_transformation": "slip"}

GENERIC_INSIGHT = {
    "sign_slip": "Check the sign of each product: minus times minus is plus.",
    "arith_slip": "Recalculate that one part slowly before moving on.",
    "copy_error": "Copy the question exactly, sign by sign, before solving.",
    "setup_error": "Write down exactly what the question gives before using it.",
    "goal_error": "Re-read the question: answer exactly what it asks for.",
    "lost_root": "Never divide by something that could be zero; factorise instead.",
    "domain_not_applied": "Check every answer against what the question allows.",
    "invalid_transformation": "Each step must keep both sides equal; check it with a number.",
    "false_formula": "Test a formula on a case you already know before using it.",
}


@dataclass
class Witness:
    kind: str                         # recompute|answer_backsub|small_counterexample|known_case|probe_divisor|
                                      # compare_with_question|quote_question|none
    data: dict = field(default_factory=dict)
    student_facing: str = ""

    def to_dict(self) -> dict:
        return {"kind": self.kind, "data": {k: str(v) for k, v in self.data.items()}, "student_facing": self.student_facing}


@dataclass
class Diagnosis:
    outcome: str
    error_line: Optional[int] = None
    bad_segment: Optional[int] = None
    root_cause_line: Optional[int] = None
    error_type: Optional[str] = None
    misconception_id: Optional[str] = None
    hypothesis: Optional[str] = None
    replay_match: bool = False
    replay: Optional[ReplayResult] = None
    witness: Optional[Witness] = None
    target_insight: Optional[str] = None
    corrected_step: Optional[str] = None          # HIDDEN
    ecf_lines: list = field(default_factory=list)
    correct_lines: list = field(default_factory=list)
    other_errors: list = field(default_factory=list)
    confidence: str = "high"
    evidence: str = "symbolic"
    pending_confirmation: Optional[dict] = None
    ladder: Optional[str] = None
    culprit: Optional[str] = None
    student_answer: Optional[str] = None          # the student's own final answer (their words), safe to show
    notes: list = field(default_factory=list)

    def to_public_dict(self) -> dict:
        """For the UI / tutor: no corrected step, no true answer values."""
        return {
            "outcome": self.outcome, "error_line": self.error_line, "bad_segment": self.bad_segment,
            "root_cause_line": self.root_cause_line, "error_type": self.error_type,
            "misconception_id": self.misconception_id, "hypothesis": self.hypothesis,
            "replay_match": self.replay_match,
            "replay": ({"source": self.replay.source, "rule_id": self.replay.rule_id, "hypothesis": self.replay.hypothesis,
                        "match": self.replay.match, "lines_explained": list(self.replay.lines_explained)}
                       if self.replay else None),
            "witness": self.witness.to_dict() if self.witness else None,
            "target_insight": self.target_insight, "ecf_lines": list(self.ecf_lines),
            "correct_lines": list(self.correct_lines), "other_errors": list(self.other_errors),
            "confidence": self.confidence, "evidence": self.evidence,
            "pending_confirmation": _public_pending(self.pending_confirmation), "ladder": self.ladder,
            "culprit": self.culprit,
        }


def _public_pending(p: Optional[dict]) -> Optional[dict]:
    if not p:
        return None
    return {k: v for k, v in p.items() if k not in ("alt_map",)}


# --------------------------------------------------------------------------- helpers
def _context_numbers(reading: Reading) -> list:
    from .leakguard import numbers_in
    out = list(numbers_in(reading.question_text or ""))
    for ln in reading.lines:
        out.extend(numbers_in(ln.raw or ""))
    return out


def leaks(text: str, gt: GroundTruth, reading: Reading) -> bool:
    """True if `text` states a secret value (answer) that is not already in the question or the student's lines."""
    from .leakguard import numbers_in
    secrets = [to_number(v) for v in gt.secret_values()]
    secrets = [s for s in secrets if s is not None]
    if not secrets:
        return False
    ctx = _context_numbers(reading)
    for n in numbers_in(text or ""):
        for s in secrets:
            if values_equal(n, s, rel=1e-6) and not any(values_equal(n, c, rel=1e-6) for c in ctx):
                return True
    return False


def _fmt(v: Any) -> str:
    try:
        return pretty(sp.nsimplify(v) if isinstance(v, float) else v)
    except Exception:
        return str(v)


def _line(reading: Reading, n: Optional[int]) -> Optional[Line]:
    return next((l for l in reading.lines if l.n == n), None)


def _final_answer(verdicts: list[LineVerdict]) -> tuple[Optional[set], Any, Optional[LineVerdict]]:
    for v in reversed(verdicts):
        if v.kind in ("crossed_out", "rough_work"):
            continue
        if v.answer_values is not None:
            return set(v.answer_values), v.answer_var, v
    for v in reversed(verdicts):
        if v.kind in ("crossed_out", "rough_work"):
            continue
        lv = last_value(v)
        if lv is not None:
            return {lv}, None, v
        break
    return None, None, None


def _matches_truth(ans: Optional[set], var: Any, gt: GroundTruth) -> bool:
    if not ans:
        return False
    T = gt.truth_set(var) if var is not None else (gt.truth_set() if len(gt.unknowns) == 1 else set())
    if not T and var is None and not gt.unknowns and gt.solutions and all(len(s) == 1 for s in gt.solutions):
        # 'Evaluate …': the reference names its value freely ({result: 3/2}); compare the values
        T = {to_number(next(iter(s.values()))) for s in gt.solutions} - {None}
    if not T and var is None and gt.intermediates and not gt.solutions:
        return False
    return bool(T) and set_equal(ans, T)


def _in_intermediates(ans: Optional[set], gt: GroundTruth) -> bool:
    if not ans or len(ans) != 1:
        return False
    v = next(iter(ans))
    secret = [to_number(x) for x in gt.secret_values()]
    if any(s is not None and values_equal(v, s) for s in secret):
        return False
    return any(to_number(iv) is not None and values_equal(v, to_number(iv)) for iv in gt.intermediates.values())


def _first_math_line(verdicts: list[LineVerdict]) -> Optional[int]:
    for v in verdicts:
        if v.kind in ("crossed_out", "rough_work", "statement", "unverifiable"):
            continue
        if any(c.op == "=" for c in v.claims):
            return v.line_id
    return None


def _small_edit(question_claims: list, claims: list, unknowns: list) -> bool:
    """Line is the question with ONE coefficient changed (typically a sign): a copying error."""
    if not unknowns:
        return False
    for qc in question_claims:
        rq = residual(qc)
        if rq is None:
            continue
        for c in claims:
            rc = residual(c)
            if rc is None:
                continue
            try:
                pq, pc = sp.Poly(sp.expand(rq), *unknowns), sp.Poly(sp.expand(rc), *unknowns)
            except Exception:
                continue
            if pq.total_degree() != pc.total_degree():
                continue
            for sgn in (1, -1):
                d = (pq - sgn * pc)
                if d.is_zero:
                    return False          # same equation (rearranged): not a copy error
                if len(d.terms()) == 1:
                    return True
    return False


# --------------------------------------------------------------------------- §7 misread vs mistake
def _err_after(reading: Reading, gt: GroundTruth, line_n: int) -> bool:
    vs = verify_lines(reading, gt, use_llm=False)
    v = next((x for x in vs if x.line_id == line_n), None)
    return v is None or not v.is_error


def _with_line(reading: Reading, line_n: int, sympy_forms: list[str], raw: Optional[str] = None) -> Reading:
    r = reading.model_copy(deep=True)
    for ln in r.lines:
        if ln.n == line_n:
            ln.sympy = list(sympy_forms)
            if raw is not None:
                ln.raw = raw
            ln.uncertain = []
            ln.legibility = "clear"
    return r


def decision_relevant_ambiguity(err: LineVerdict, reading: Reading, gt: GroundTruth, image_bytes: Optional[bytes],
                                reread: Optional[Callable] = None) -> Optional[dict]:
    line = _line(reading, err.line_id)
    if line is None:
        return None
    if not line.uncertain and line.legibility == "clear":
        return _confirm_by_zoom(line, reading, gt, image_bytes, reread)
    flips = []
    for u in line.uncertain:
        for i, alt in enumerate(u.alt_sympy or []):
            alt_forms = [alt] if isinstance(alt, str) else list(alt)
            if _err_after(_with_line(reading, line.n, alt_forms), gt, line.n):
                tok = u.alternatives[i] if i < len(u.alternatives) else alt
                flips.append((u, tok, alt_forms))
    if not flips:
        return None                                   # wrong under every reading -> it's a real mistake
    # one zoomed re-read decides when it can
    if image_bytes is not None:
        lr = None
        try:
            if reread is not None:
                lr = reread(image_bytes, line)
            else:
                from .preprocess import prepare
                from .read import reread_line
                prev = _line(reading, line.n - 1)
                lr = reread_line(prepare(image_bytes).image, line, prev_raw=prev.raw if prev else "")
        except Exception:
            lr = None
        if lr is not None and lr.sympy:
            if _err_after(_with_line(reading, line.n, lr.sympy), gt, line.n) and not lr.uncertain:
                return {"rerun": True, "line": line.n, "sympy": list(lr.sympy), "raw": lr.raw}
            if not lr.uncertain and _same_forms(lr.sympy, line.sympy):
                return None                           # confident re-read agrees with the first reading
    u, tok, forms = flips[0]
    options = [u.text, tok]
    return {
        "line": line.n,
        "box_2d": list(line.box_2d),
        "ask": f"In line {line.n}, did you write {u.text} or {tok}?",
        "ask_hinglish": f"Line {line.n} mein aapne {u.text} likha hai ya {tok}?",
        "options": options,
        "alt_map": {u.text: {"sympy": list(line.sympy), "raw": line.raw},
                    tok: {"sympy": forms, "raw": (line.raw.replace(u.text, tok, 1) if u.text in line.raw else line.raw)}},
    }


def _confirm_by_zoom(line, reading: Reading, gt: GroundTruth, image_bytes: Optional[bytes],
                     reread: Optional[Callable]) -> Optional[dict]:
    """Never accuse on a single read. Even a 'clear' error line gets one zoomed re-read. If the
    closer look gives a reading under which the line is NOT an error (e.g. the full-page read dropped
    a denominator), we don't guess which read is right: we ask the student which one they wrote."""
    if image_bytes is None or not line.box_2d:
        return None
    try:
        if reread is not None:
            lr = reread(image_bytes, line)
        else:
            from .preprocess import prepare
            from .read import reread_line
            prev = _line(reading, line.n - 1)
            lr = reread_line(prepare(image_bytes).image, line, prev_raw=prev.raw if prev else "")
    except Exception:
        return None
    if lr is None or not lr.sympy or _same_forms(lr.sympy, line.sympy):
        return None
    if _reads_neighbour(lr, line, reading):
        return None                                   # the crop caught an adjacent line, not a better read
    if _sign_or_digit_flip(line.raw, lr.raw or ""):
        return None                                   # VLMs 'fix' exactly these: trust the clear first read
    if not _err_after(_with_line(reading, line.n, list(lr.sympy)), gt, line.n):
        return None                                   # still wrong under the closer read -> real mistake
    first, second = line.raw.strip(), (lr.raw or "").strip()
    if not second or second == first:                 # the re-read's text didn't capture the difference
        second = _pretty_forms(list(lr.sympy))
    if second == first:
        return None
    return {
        "line": line.n,
        "box_2d": list(line.box_2d),
        "ask": f"Quick check before I say anything: in line {line.n}, which of these did you write?",
        "ask_hinglish": f"Ek second: line {line.n} mein aapne inme se kya likha hai?",
        "options": [first, second],
        "alt_map": {first: {"sympy": list(line.sympy), "raw": line.raw},
                    second: {"sympy": list(lr.sympy), "raw": lr.raw or line.raw}},
    }


_FLIP_CHARS = set("+-−±0123456789")


def _sign_or_digit_flip(first: str, second: str) -> bool:
    """True when two readings differ only by one or two swapped signs/digits ('+ 2αβ' vs '− 2αβ').
    That is the signature of a vision model silently correcting the student's mistake, not of a
    misread: on a line the first read saw clearly, such a difference never becomes a question."""
    from difflib import SequenceMatcher
    a, b = "".join(first.split()), "".join(second.split())
    if not a or not b:
        return False
    ops = [op for op in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"]
    if not ops or any(tag != "replace" for tag, *_ in ops):
        return False
    changed = [a[i1:i2] + b[j1:j2] for _, i1, i2, j1, j2 in ops]
    return sum(len(c) for c in changed) <= 4 and all(set(c) <= _FLIP_CHARS for c in changed)


def _reads_neighbour(lr, line, reading: Reading) -> bool:
    """A zoomed crop of a tightly spaced page often returns the line above or below. Such a re-read
    must never become a 'did you write X or Y?' question: reject it when it matches another line
    on the page at least as well as the line we meant to re-read."""
    from difflib import SequenceMatcher

    def sim(a: str, b: str) -> float:
        a, b = "".join((a or "").split()), "".join((b or "").split())
        return SequenceMatcher(None, a, b).ratio() if a and b else 0.0

    own = sim(lr.raw, line.raw)
    for other in reading.lines:
        if other.n == line.n:
            continue
        if other.sympy and _same_forms(list(lr.sympy), list(other.sympy)):
            return True
        if sim(lr.raw, other.raw) >= max(own, 0.7):
            return True
    return False


def _pretty_forms(forms: list[str]) -> str:
    """'x = (7 + sqrt(25))/4', 'x = (7 - sqrt(25))/4' -> 'x = (7 ± √25)/4' for showing to a student."""
    def one(f: str) -> str:
        f = re.sub(r"sqrt\(([^()]*)\)", lambda m: "√" + (m.group(1) if re.fullmatch(r"\w+", m.group(1)) else f"({m.group(1)})"), f)
        f = f.replace("**2", "²").replace("**3", "³").replace("**", "^")
        f = re.sub(r"(\d)\*(?=[A-Za-z(√])", lambda m: m.group(1), f)
        return f.replace("*", "×")
    out = [one(f) for f in forms]
    if len(out) == 2:
        a, b = out
        i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), None)
        if i is not None and a[i] == "+" and b[i] == "-" and a[:i] == b[:i] and a[i + 1:] == b[i + 1:]:
            return a[:i] + "±" + a[i + 1:]
    return " ; ".join(out)



def _states_what_was_asked(reading: Reading, active: list) -> bool:
    """'Find A ∩ B and A ∪ B' / 'find α + β and αβ': every quantity after 'find' has a line that
    states it ('A ∪ B = {1, 2, 3, 4, 5}'). Those lines already checked out, so the work is complete."""
    q = reading.question_text or ""
    m = re.search(r"\bfind\b(.*)$", q, re.I | re.S)
    if not m:
        return False
    squash = lambda t: re.sub(r"[\s.?]+", "", t)
    wanted = [squash(w) for w in re.split(r",|\band\b", m.group(1)) if squash(w)]
    if not wanted:
        return False
    stated = {squash(ln.raw.split("=")[0]) for v in active for ln in [_line(reading, v.line_id)]
              if ln is not None and "=" in ln.raw}
    return all(w in stated for w in wanted)


_PROOF_END = re.compile(r"(=\s*R\.?\s*H\.?\s*S\.?|\bhence\s+proved\b|\bproved\b|∎|Q\.?E\.?D)", re.I)


def _ends_like_proof(reading: Reading, active: list) -> bool:
    """An identity page often has no 'Prove' in the question ('(cosec θ − cot θ)² = …'); the student's
    last line '… = RHS' says the chain is a proof. Each step has already been checked."""
    if not active:
        return False
    last = _line(reading, active[-1].line_id)
    return bool(last is not None and _PROOF_END.search(last.raw or ""))


def _stated_values_match(reading: Reading, active: list, gt: GroundTruth) -> bool:
    """The numbers the student finally states equal the reference's values (when it has numeric ones)."""
    from .mathparse import parse_math
    if not gt.solutions or len(gt.solutions) != 1:
        return True
    want = [to_number(v) for v in gt.solutions[0].values()]
    if any(w is None for w in want):
        return True
    got = []
    for v in active:
        ln = _line(reading, v.line_id)
        if ln is None or not ln.sympy or "=" not in ln.raw:
            continue
        e = parse_math(ln.sympy[-1].split("=")[-1].strip())
        n = to_number(e) if e is not None else None
        if n is not None:
            got.append(n)
    return all(any(values_equal(w, g) for g in got) for w in want)


_FORM_GOALS = re.compile(r"\b(factori[sz]e|simplify|expand|evaluate|find the value)\b", re.I)


def _finished_form(reading: Reading, active: list) -> bool:
    """Questions with no equation to solve ('Factorise x^2 + 9x + 20', 'Evaluate 2 sin 30 cos 60')
    end in a FORM, not an 'x = ...' answer. Every line already checked out (no error); here we only
    decide whether the last line is the finished form the question asks for."""
    q = reading.question_text or ""
    if not active:
        return False
    if _states_what_was_asked(reading, active):
        return True
    m = _FORM_GOALS.search(q)
    if not m:
        return False
    last = _line(reading, active[-1].line_id)
    if last is None or not last.sympy:
        return False
    from .mathparse import parse_math
    e = parse_math(last.sympy[-1].split("=")[-1].strip())
    if e is None:
        return False
    goal = m.group(1).lower()
    if goal.startswith("factori"):
        factors = [f for f in sp.Mul.make_args(sp.factor_terms(e)) if f.free_symbols]
        return len(factors) >= 2 or (len(factors) == 1 and isinstance(factors[0], sp.Pow) and factors[0].exp > 1)
    if goal in ("evaluate", "find the value"):
        return not e.free_symbols
    return True


def _same_forms(a: list[str], b: list[str]) -> bool:
    try:
        ca, cb = parse_line_texts(a, ""), parse_line_texts(b, "")
        ra = [residual(c) for c in ca]
        rb = [residual(c) for c in cb]
        if len(ra) != len(rb):
            return False
        return all(x is not None and y is not None and numeric_equiv(x, y) is True for x, y in zip(ra, rb))
    except Exception:
        return False


def apply_confirmation(reading: Reading, pending_confirmation: Optional[dict], choice: str) -> Reading:
    """The student told us what they wrote on the ambiguous line: return a Reading using that alternative."""
    if not pending_confirmation:
        return reading
    n = pending_confirmation.get("line")
    amap = pending_confirmation.get("alt_map") or {}
    opts = pending_confirmation.get("options") or list(amap)
    ch = (choice or "").strip()
    pick = None
    norm = lambda s: re.sub(r"\s+", "", str(s)).replace("−", "-").lower()
    for o in opts:
        if norm(o) == norm(ch):
            pick = o
    if pick is None and ch.isdigit() and 1 <= int(ch) <= len(opts):
        pick = opts[int(ch) - 1]
    if pick is None:
        for o in opts:
            if norm(o) and norm(o) in norm(ch):
                pick = o
    if pick is None or pick not in amap:
        r = reading.model_copy(deep=True)
        for ln in r.lines:
            if ln.n == n:
                ln.uncertain = []
        return r
    alt = amap[pick]
    return _with_line(reading, n, alt.get("sympy") or [], alt.get("raw"))


# --------------------------------------------------------------------------- replay
def _replay(err: LineVerdict, reading: Reading, gt: GroundTruth, use_llm: bool) -> Optional[ReplayResult]:
    t = err.transition
    if t is not None:
        try:
            rr = with_timeout(library_replay, t, timeout=6.0)
        except Exception:
            rr = None
        if rr is not None and rr.match:
            return rr
    if not use_llm:
        return None
    line = _line(reading, err.line_id)
    prev = next((l for l in reversed(reading.lines) if l.n < err.line_id and l.kind != "crossed_out"), None)
    try:
        hyps = llm_hypotheses(reading.question_text, prev.raw if prev else reading.question_text,
                              line.raw if line else "", gt.topic)
    except Exception:
        hyps = []
    for h in hyps[:3]:
        pred = h.get("predicted_line_sympy") or ""
        if pred and _same_line(pred, err, gt):
            return ReplayResult("llm", None, h.get("hypothesis", ""), pred, True, [err.line_id])
    return None


def _same_line(pred: str, err: LineVerdict, gt: GroundTruth) -> bool:
    cs = parse_line_texts([pred], pred)
    if not cs or not err.claims:
        return False
    for c in cs:
        for d in err.claims:
            r1, r2 = residual(c), residual(d)
            if r1 is not None and r2 is not None and (proportional(r1, r2, gt.unknowns) or numeric_equiv(r1, r2) is True):
                return True
            if c.segs and d.segs and numeric_equiv(c.segs[-1], d.segs[-1]) is True:
                return True
    return False


def _ecf_explained(rr: ReplayResult, err: LineVerdict, verdicts: list[LineVerdict]) -> list[int]:
    out = [err.line_id]
    for v in verdicts:
        if v.line_id > err.line_id and v.ecf:
            out.append(v.line_id)
    return out


# --------------------------------------------------------------------------- witnesses
def _known_case_witness(err: LineVerdict, gt: GroundTruth, reading: Reading) -> Optional[Witness]:
    t = err.transition
    if t is None or t.head is None or t.formula_rhs is None:
        return None
    head, rhs = t.head, t.formula_rhs
    student_env = {k: v for k, v in (t.values or {}).items() if to_number(v) is not None}
    for case in gt.known_cases:
        if head not in case:
            continue
        env = {**gt.env(), **student_env, **case}
        sv, kv = to_number(sp.sympify(rhs).subs(env)), to_number(case[head])
        if sv is None or kv is None or values_equal(sv, kv):
            continue
        assign = {k: v for k, v in case.items() if k != head}
        a_txt = ", ".join(f"{_fmt(k)} = {_fmt(v)}" for k, v in assign.items())
        txt = (f"Test your formula on a case you already know: put {a_txt} into {_fmt(head)} = {_fmt(rhs)}. "
               f"It gives {_fmt(sv)}, but we know {_fmt(head)} is {_fmt(kv)} there. Does your formula work?")
        w = Witness("known_case", {"assign": a_txt, "student_value": sv, "known": kv, "formula": _fmt(rhs)}, txt)
        if not leaks(txt, gt, reading):
            return w
    # build a small case from the canonical formula
    canon = gt.canonical.get(head)
    if canon is None:
        return None
    free = sorted((rhs.free_symbols | canon.free_symbols) - {head}, key=lambda s: s.name)
    fixed: dict = {}
    secrets = [to_number(s) for s in gt.secret_values()]
    if len(free) > 4:
        return None
    pool = [0, 1, 2, 3, -1] if any(re.fullmatch(r"[xy]_\d", f.name) for f in free) else [1, 2, 3, -1, -2]
    for combo in itertools.islice(itertools.product(pool, repeat=len(free)), 0, 700):
        env = {**fixed, **dict(zip(free, combo))}
        sv, kv = to_number(rhs.subs(env)), to_number(canon.subs(env))
        if sv is None or kv is None or values_equal(sv, kv):
            continue
        if not (kv.is_rational and sv.is_rational and abs(kv) <= 50 and abs(sv) <= 50):
            continue
        if any(s is not None and (values_equal(kv, s) or values_equal(sv, s)) for s in secrets):
            continue
        a_txt = ", ".join(f"{_fmt(k)} = {_fmt(v)}" for k, v in zip(free, combo))
        txt = (f"Try your formula on an easy case you can check by hand: {a_txt}. "
               f"Your formula gives {_fmt(sv)}, but the true value there is {_fmt(kv)}.")
        if not leaks(txt, gt, reading):
            return Witness("known_case", {"assign": a_txt, "student_value": sv, "known": kv, "formula": _fmt(rhs)}, txt)
    return None


def _counterexample_witness(err: LineVerdict, gt: GroundTruth, reading: Reading) -> Optional[Witness]:
    t = err.transition
    if t is None:
        return None
    prev, cur = t.prev_expr, t.cur_expr
    if prev is None or cur is None:
        return None
    prev, cur = sp.sympify(prev), sp.sympify(cur)
    free = sorted(prev.free_symbols | cur.free_symbols, key=lambda s: s.name)
    trig = prev.has(sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc) or cur.has(sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)
    pool = [30, 60, 45] if trig else [1, 2, 3, -1, -2]
    for combo in itertools.islice(itertools.product(pool, repeat=len(free)), 0, 300):
        env = {f: (v * sp.pi / 180 if trig else v) for f, v in zip(free, combo)}
        try:
            a, b = sp.nsimplify(sp.simplify(prev.subs(env))), sp.nsimplify(sp.simplify(cur.subs(env)))
        except Exception:
            continue
        na, nb = to_number(a), to_number(b)
        if na is None or nb is None or values_equal(na, nb):
            continue
        unit = "°" if trig else ""
        a_txt = ", ".join(f"{_fmt(f)} = {v}{unit}" for f, v in zip(free, combo))
        txt = (f"Check with a number: at {a_txt}, the previous line gives {_fmt(a)} but your line {err.line_id} gives "
               f"{_fmt(b)}. A correct step never changes the value.")
        if not leaks(txt, gt, reading):
            return Witness("small_counterexample", {"assign": a_txt, "before": a, "after": b, "expr": _fmt(cur)}, txt)
    return None


def _elim_witness(err: LineVerdict, gt: GroundTruth) -> Optional[Witness]:
    b1, b2 = [sp.expand(b) for b in err.transition.basis[-2:]]
    for u in gt.unknowns:
        c1, c2 = b1.coeff(u), b2.coeff(u)
        if c1 != 0 and c2 != 0 and to_number(c1) is not None and to_number(c2) is not None and c2 < 0:
            t1, t2 = _fmt(c1 * u), _fmt(c2 * u)
            return Witness("recompute", {"expr": f"{t1} - ({t2})"},
                           f"When you subtract the equations, do it term by term: what is {t1} − ({t2})? "
                           f"Check that against line {err.line_id}.")
    return None


def _fake_linearity_witness(err: LineVerdict) -> Witness:
    return Witness("small_counterexample", {"expr": "(1+2)^2"},
                   "Is (1 + 2)² equal to 1² + 2²? Work out both: 9 vs 5.")


def _backsub_witness(err: LineVerdict, verdicts: list[LineVerdict], gt: GroundTruth, reading: Reading,
                     ans: Optional[set], var: Any) -> tuple[Optional[Witness], bool]:
    """Put the student's own answer into the question, then into each line: the first line it fits follows the break."""
    if not ans or not gt.question_claims or var is None:
        return None, True
    qc = gt.question_claims[0]
    if qc.alts or len(qc.segs) < 2:
        return None, True
    pattern_ok = True
    for v in sorted(ans, key=lambda z: abs(float(z)) if to_number(z) is not None else 0):
        try:
            lv, rv = to_number(qc.segs[0].subs(var, v)), to_number(qc.segs[-1].subs(var, v))
        except Exception:
            continue
        if lv is None or rv is None or values_equal(lv, rv):
            continue
        flags = []
        for x in verdicts:
            if x.kind in ("crossed_out", "rough_work"):
                continue
            rs = [residual(c) for c in x.claims if residual(c) is not None and var in residual(c).free_symbols]
            if not rs:
                continue
            ok = all(to_number(r.subs(var, v)) is not None and values_equal(to_number(r.subs(var, v)), 0) for r in rs)
            flags.append((x.line_id, ok))
        first_t = next((n for n, ok in flags if ok), None)
        seen_t = False
        for _n, ok in flags:
            if ok:
                seen_t = True
            elif seen_t:
                pattern_ok = False
        if first_t is not None and first_t != err.line_id:
            pattern_ok = False
        txt = (f"Put your {_fmt(var)} = {_fmt(v)} into the question: the left side gives {_fmt(lv)} but the right side "
               f"gives {_fmt(rv)}. Now try {_fmt(var)} = {_fmt(v)} in each of your lines. Where does it start fitting?")
        if not leaks(txt, gt, reading):
            return Witness("answer_backsub", {"var": var, "value": v, "lhs": lv, "rhs": rv, "first_fit": first_t}, txt), pattern_ok
    return None, True


def _expand_witness(err: LineVerdict, gt: GroundTruth, reading: Reading) -> Optional[Witness]:
    c = next((c for c in err.claims if not c.alts and len(c.usegs) >= 2), None)
    if c is None:
        return None
    lhs = c.usegs[0]
    if not (isinstance(lhs, sp.Mul) and sum(1 for f in lhs.args if f.free_symbols) >= 2):
        return None
    txt = (f"Multiply out your brackets {_fmt(lhs)} = 0 again. Do you get back the line before it?")
    if leaks(txt, gt, reading):
        txt = f"Multiply out your brackets in line {err.line_id} again. Do you get back the line before it?"
    return Witness("recompute", {"expr": _fmt(lhs)}, txt)


def make_witness(etype: str, err: LineVerdict, rr: Optional[ReplayResult], verdicts: list[LineVerdict],
                 gt: GroundTruth, reading: Reading, ans: Optional[set], var: Any) -> tuple[Witness, bool]:
    n = err.line_id
    if etype in ("sign_slip", "arith_slip") and err.culprit:
        expr = err.culprit_text or err.culprit
        if not err.culprit_text:
            try:
                expr = _fmt(sp.parse_expr(err.culprit, evaluate=False))
            except Exception:
                pass
        txt = f"Work out {expr} on its own first. Does it match what you wrote in line {n}?"
        return Witness("recompute", {"expr": expr, "written": err.culprit_written}, txt), True
    if etype == "copy_error":
        return Witness("compare_with_question", {"line": n},
                       f"Compare your line {n} with the question, sign by sign. Are they exactly the same?"), True
    if etype == "lost_root":
        return Witness("probe_divisor", {"line": n},
                       f"In line {n} you divided (or took a square root). What if the thing you divided by is 0? "
                       f"Could that also be an answer?"), True
    if etype == "domain_not_applied":
        vals = ", ".join(_fmt(v) for v in sorted(ans or [], key=lambda z: float(z)))
        return Witness("quote_question", {"values": vals},
                       f"Your answers are {vals}. Read the question again: can every one of them make sense here?"), True
    if etype in ("setup_error", "goal_error"):
        return Witness("quote_question", {"goal": gt.goal},
                       "Read the question again slowly: what exactly does it give, and what exactly must you find?"), True
    if etype == "false_formula":
        w = _known_case_witness(err, gt, reading)
        if w:
            return w, True
    mid = rr.rule_id if rr else None
    if mid == "LE_ELIM_SIGN" and err.transition is not None and len(err.transition.basis) >= 2:
        w = _elim_witness(err, gt)
        if w:
            return w, True
    if mid == "ALG_FAKE_LINEARITY":
        return _fake_linearity_witness(err), True
    if mid and entry(mid) and mid in ("AP_NTH_TERM", "AP_SUM", "CG_DISTANCE", "AP_D_REVERSED", "POLY_ZERO_RELATIONS"):
        w = _known_case_witness(err, gt, reading)
        if w:
            return w, True
    w = _counterexample_witness(err, gt, reading)
    if w:
        return w, True
    w = _expand_witness(err, gt, reading)
    if w and mid in ("QE_FACTOR_SIGN", "QE_SPLIT_USING_C", None):
        if mid == "QE_FACTOR_SIGN" or not ans or _matches_truth(ans, var, gt):
            return w, True
    w2, ok = _backsub_witness(err, verdicts, gt, reading, ans, var)
    if w2:
        return w2, ok
    if w:
        return w, True
    if err.checker == "llm_judge":
        return Witness("none", {}, f"Can you explain how you got from the line before to line {n}?"), True
    return Witness("none", {}, f"Take an easy number and check line {n} against the line before it: do they still agree?"), True


# --------------------------------------------------------------------------- corrected step (hidden)
def _corrected_step(etype: str, err: LineVerdict, gt: GroundTruth) -> Optional[str]:
    t = err.transition
    try:
        if etype in ("sign_slip", "arith_slip"):
            c = next((c for c in err.claims if not c.alts), None)
            if c is not None and err.good_value is not None:
                head = c.segs[0] if c.op == "=" and isinstance(c.segs[0], sp.Symbol) and not c.cont else None
                return f"{_fmt(head)} = {_fmt(err.good_value)}" if head is not None else f"= {_fmt(err.good_value)}"
        if t is not None and t.head is not None and t.head in gt.canonical and etype in ("false_formula", "misconception"):
            if t.formula_rhs is not None:
                return f"{_fmt(t.head)} = {_fmt(gt.canonical[t.head])}"
        if t is not None and t.ref_res is not None and gt.unknowns:
            unk = [u for u in gt.unknowns if u in sp.sympify(t.ref_res).free_symbols]
            c0 = next((c for c in err.claims if not c.alts and c.usegs), None)
            bare_lhs = c0 is None or isinstance(c0.usegs[0], sp.Symbol)
            if err.answer_values is not None and len(unk) == 1 and bare_lhs:
                S = safe_solve(t.ref_res, unk[0])
                if S:
                    return " or ".join(f"{_fmt(unk[0])} = {_fmt(s)}" for s in sorted(S, key=float))
            if len(unk) == 1:
                x = unk[0]
                p = sp.Poly(sp.expand(t.ref_res), x)
                c = next((c for c in err.claims if not c.alts and len(c.usegs) >= 2), None)
                if p.degree() == 2 and c is not None and isinstance(c.usegs[0], sp.Mul):
                    return f"{_fmt(sp.factor(t.ref_res))} = 0"
                if p.degree() == 1 and c is not None:
                    L = sp.sympify(c.segs[0])
                    cl = sp.Poly(sp.expand(L), x).coeff_monomial(x) if L.free_symbols else 0
                    cr = p.coeff_monomial(x)
                    if cl and cr:
                        R = sp.expand(L - (cl / cr) * t.ref_res)
                        return f"{_fmt(c.usegs[0])} = {_fmt(R)}"
        if t is not None and t.basis and len(gt.unknowns) >= 2:
            c = next((c for c in err.claims if not c.alts and len(c.usegs) >= 2), None)
            if c is not None:
                res = sp.expand(sp.sympify(c.segs[0]) - sp.sympify(c.segs[-1]))
                gone = [u for u in gt.unknowns if u not in res.free_symbols]
                lam = sp.symbols(f"l0:{len(t.basis)}")
                comb = sp.expand(sum(l * b for l, b in zip(lam, t.basis)))
                eqs = [sp.Eq(comb.coeff(u), 0) for u in gone] + [sp.Eq(lam[0], 1)]
                sol = sp.solve(eqs, lam, dict=True)
                if sol and gone:
                    e = sp.expand(comb.subs(sol[0]))
                    if not (e.free_symbols & set(lam)):
                        const = e.subs({u: 0 for u in gt.unknowns})
                        return f"{_fmt(e - const)} = {_fmt(-const)}"
    except Exception:
        pass
    if etype == "copy_error" and gt.question_claims:
        return gt.question_claims[0].text
    if gt.reference_steps:
        idx = min(len(gt.reference_steps) - 1, max(0, err.line_id - 1))
        return gt.reference_steps[idx]
    return None


# --------------------------------------------------------------------------- main
def diagnose(reading: Reading, gt: GroundTruth, verdicts: list[LineVerdict], image_bytes: Optional[bytes] = None, *,
             use_llm: bool = True, reread_line: Optional[Callable] = None, _depth: int = 0) -> Diagnosis:
    active = [v for v in verdicts if v.kind not in ("crossed_out", "rough_work")]
    err = next((v for v in active if v.is_error), None)
    ans, var, ans_v = _final_answer(verdicts)
    correct_lines = [v.line_id for v in active if not v.is_error and
                     (v.truth == "true" or (v.truth == "unknown" and v.validity in ("valid", "new_premise")))]
    student_answer = None
    if ans_v is not None:
        ln = _line(reading, ans_v.line_id)
        student_answer = ln.raw if ln else None

    # §7: misread or mistake?
    if err is not None and _depth == 0:
        amb = decision_relevant_ambiguity(err, reading, gt, image_bytes, reread_line)
        if amb and amb.get("rerun"):
            fixed = _with_line(reading, amb["line"], amb["sympy"], amb.get("raw"))
            d = diagnose(fixed, gt, verify_lines(fixed, gt, use_llm=use_llm), None, use_llm=use_llm, _depth=1)
            d.notes.append(f"line {amb['line']} re-read from a zoomed crop")
            return d
        if amb:
            # no red circle yet: we don't accuse until the student confirms what they wrote
            return Diagnosis(outcome="needs_confirmation", error_line=None, pending_confirmation=amb,
                             correct_lines=[c for c in correct_lines if c < err.line_id], confidence="low",
                             student_answer=student_answer)

    if err is None:
        if gt.is_proof or _ends_like_proof(reading, active):
            last = active[-1] if active else None
            outcome = "correct" if last is not None and last.truth == "true" and last.validity != "invalid" else "incomplete"
        elif _states_what_was_asked(reading, active) and _stated_values_match(reading, active, gt):
            outcome = "correct"
        elif ans is None:
            outcome = "correct" if _finished_form(reading, active) else "incomplete"
        elif _matches_truth(ans, var, gt):
            outcome = "correct"
        elif _in_intermediates(ans, gt):
            outcome = "goal_error"
        elif not gt.solutions:
            outcome = "correct" if active and active[-1].truth == "true" else "incomplete"
        elif ans_v is not None and ans_v.truth == "true" and ans_v.validity != "invalid":
            # the answer line itself checks out against the problem: the mismatch is in how the reference
            # framed the goal (zeroes vs α+β, an expression's value), not in the student's work
            outcome = "correct"
        else:
            outcome = "wrong"
        if outcome == "wrong":
            # never "wrong" without a line to point at: the answer line is where it fails to match
            gl = ans_v.line_id if ans_v else (active[-1].line_id if active else None)
            if gl is not None:
                return Diagnosis(outcome="wrong", error_line=gl, root_cause_line=gl, error_type="wrong_answer",
                                 correct_lines=[c for c in correct_lines if c != gl], confidence="low",
                                 student_answer=student_answer, corrected_step=gt.final_answer_text or None)
        if outcome == "goal_error":
            gl = ans_v.line_id if ans_v else None
            return Diagnosis(outcome="goal_error", error_line=gl, root_cause_line=gl, error_type="goal_error",
                             misconception_id="GOAL", target_insight=_insight("GOAL", "goal_error"),
                             witness=Witness("quote_question", {"goal": gt.goal},
                                             "Read the question again slowly: what exactly must you find? Is that what your last line gives?"),
                             correct_lines=correct_lines, ladder="setup", student_answer=student_answer,
                             corrected_step=gt.final_answer_text or None)
        conf = "high" if outcome == "correct" else "low"
        return Diagnosis(outcome=outcome, correct_lines=correct_lines, confidence=conf, student_answer=student_answer)

    # ECF and later independent errors
    after = [v for v in active if v.line_id > err.line_id]
    wrong_answer = not _matches_truth(ans, var, gt)
    for v in after:
        # 'unknown' truth (e.g. '= 25 + 12' with no symbol to test) still inherits the error when it is a
        # valid step from it and the student's answer is wrong: never tick such a line as correct
        v.ecf = (v.truth == "false" or (v.truth == "unknown" and wrong_answer)) and \
            v.validity in ("valid", "valid_extraneous")
    ecf = [v.line_id for v in after if v.ecf]
    others = [v.line_id for v in after if v.validity == "invalid"]
    correct_lines = [c for c in correct_lines if c not in ecf]

    replay = _replay(err, reading, gt, use_llm)

    # outcome
    first_math = _first_math_line(verdicts)
    is_copy = (err.line_id == first_math and err.validity == "invalid" and gt.question_claims and
               not (replay and replay.match) and _small_edit(gt.question_claims, err.claims, gt.unknowns))
    if is_copy:
        outcome = "copied_question_wrong"
    elif _matches_truth(ans, var, gt):
        outcome = "right_answer_wrong_reasoning"
    elif _in_intermediates(ans, gt) and err.validity != "invalid" and err.truth != "false":
        outcome = "goal_error"
    else:
        outcome = "wrong"

    # root cause (§3 root_cause_scan)
    root, root_hit = err.line_id, None
    errline = _line(reading, err.line_id)
    for v in verdicts:
        if v.line_id >= err.line_id:
            break
        if v.kind == "rough_work" and v.truth == "false":
            lv = last_value(v)
            if lv is not None and errline is not None and _fmt(lv) in (errline.raw or ""):
                root = v.line_id
                break
    else:
        pass
    if root == err.line_id:
        for v in verdicts:
            if v.line_id >= err.line_id:
                break
            if v.detector_hits and v.truth == "true":
                root, root_hit = v.line_id, v.detector_hits[0]
                break

    # classification (first match wins)
    t = err.transition
    extra = err.extraneous or []
    if is_copy:
        etype = "copy_error"
    elif err.validity == "new_premise" and err.kind == "formula":
        etype = "false_formula"
    elif err.validity == "new_premise":
        etype = "setup_error"
    elif (t is not None and t.lost_roots) or (err.lost_roots and err.validity == "invalid"):
        etype = "lost_root"
    elif (err.answer_values is not None and extra and gt.all_roots and
          all(any(values_equal(e, r.get(err.answer_var)) for r in gt.all_roots if err.answer_var in r) for e in extra)):
        etype = "domain_not_applied"
    elif err.checker == "arith_exact" and err.culprit_value is not None and err.culprit_written is not None:
        cv, cw = to_number(sp.sympify(err.culprit_value)), to_number(sp.sympify(err.culprit_written))
        etype = "sign_slip" if (cv is not None and cw is not None and values_equal(cw, -cv) and cv != 0) else "arith_slip"
    elif replay is not None and replay.match and replay.source == "library":
        etype = "misconception"
    elif outcome == "goal_error":
        etype = "goal_error"
    else:
        etype = "invalid_transformation"

    if replay is not None and replay.match:
        replay.lines_explained = _ecf_explained(replay, err, verdicts)

    # misconception id
    mid = None
    if etype == "copy_error":
        mid = "COPY"
    elif root_hit:
        mid = root_hit
    elif replay is not None and replay.match and replay.rule_id:
        mid = replay.rule_id
    elif etype == "goal_error":
        mid = "GOAL"
    elif etype == "lost_root":
        mid = "QE_LOST_ROOT"
    elif etype in ("sign_slip", "arith_slip"):
        mid = "ARITH_SLIP"

    witness, pattern_ok = make_witness(etype, err, replay, verdicts, gt, reading, ans, var)
    # fixed-wording witnesses carry no computed numbers (probe_divisor deliberately mentions 0 as a question)
    if witness.kind not in ("probe_divisor", "compare_with_question", "quote_question") and             leaks(witness.student_facing, gt, reading):
        witness = Witness("none", {}, f"Check line {err.line_id} carefully against the line before it.")

    conf = err.confidence
    if not pattern_ok and conf == "high":
        conf = "medium"
    if err.validity == "unknown" and err.truth == "false" and conf == "high":
        conf = "medium"
    evidence = "llm" if err.checker == "llm_judge" else ("symbolic+replay" if replay and replay.match else "symbolic")
    if evidence == "llm":
        witness = Witness("none", {}, f"How did you get from the line before to line {err.line_id}? Explain that step to me.")

    hyp = replay.hypothesis if replay and replay.match else None
    if hyp is None and root_hit:
        e = entry(root_hit)
        hyp = e.get("name") if e else None
    return Diagnosis(
        outcome=outcome, error_line=err.line_id, bad_segment=err.bad_segment, root_cause_line=root,
        error_type=etype, misconception_id=mid, hypothesis=hyp,
        replay_match=bool(replay and replay.match), replay=replay, witness=witness,
        target_insight=_insight(mid, etype), corrected_step=_corrected_step(etype, err, gt),
        ecf_lines=ecf, correct_lines=correct_lines, other_errors=others, confidence=conf, evidence=evidence,
        ladder=LADDER.get(etype, "slip"),
        culprit=err.culprit, student_answer=student_answer,
    )


def _insight(mid: Optional[str], etype: Optional[str]) -> Optional[str]:
    e = entry(mid) if mid else None
    if e and e.get("target_insight"):
        return e["target_insight"]
    return GENERIC_INSIGHT.get(etype or "")
