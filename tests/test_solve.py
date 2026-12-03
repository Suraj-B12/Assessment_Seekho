"""SOLVE: SymPy has the final say over the model's reference solution. Model calls are faked except in the slow test."""
import json
from pathlib import Path

import pytest
import sympy as sp

from stepwiz import solve as S
from stepwiz.schemas import SolveOut
from tests.cases import L, R

x, y, n = sp.symbols("x y n")


def fake(monkeypatch, *outs):
    seq = list(outs)
    calls = []

    def _ask(reading, **kw):
        calls.append(kw)
        o = seq.pop(0) if len(seq) > 1 else seq[0]
        if isinstance(o, Exception):
            raise o
        return o
    monkeypatch.setattr(S, "ask_model", _ask)
    return calls


def test_wrong_model_roots_are_overridden(monkeypatch):
    fake(monkeypatch, SolveOut(topic="Quadratic Equations", goal="find roots", unknowns=["x"],
                               solutions=[{"x": "2"}, {"x": "-3/2"}], knowns={"a": "2", "b": "1", "c": "-6"},
                               intermediates={"D": "47"}, canonical={"D": "b**2 - 4*a*c"}))
    gt = S.solve(R("Solve 2x² + x − 6 = 0", ["2*x**2 + x - 6 = 0"], []))
    assert gt.verified == "sympy"
    assert {s[x] for s in gt.solutions} == {sp.Rational(3, 2), -2}
    assert gt.intermediates[sp.Symbol("D")] == 49
    assert any("overridden" in note for note in gt.notes)


def test_ap_unknown_from_canonical_formula(monkeypatch):
    fake(monkeypatch, SolveOut(topic="Arithmetic Progressions", goal="find n", unknowns=["n"],
                               knowns={"a": "3", "d": "5", "a_n": "78"}, solutions=[{"n": "15"}],
                               canonical={"a_n": "a + (n-1)*d"}, domain={"n": "natural"},
                               known_cases=[{"n": "1", "a_n": "3"}, {"n": "2", "a_n": "8"}]))
    gt = S.solve(R("Which term of the AP 3, 8, 13, 18, … is 78?", [], []))
    assert gt.verified == "canonical" and gt.solutions == [{n: 16}]


def test_untrusted_formula_needs_second_sample(monkeypatch):
    # radian formula with a degree angle: the formula is wrong, the model's answer 6*pi is right
    a = SolveOut(topic="Areas Related to Circles", goal="find A", unknowns=["A"], knowns={"r": "6", "theta": "60"},
                 canonical={"A": "1/2 * r**2 * theta"}, solutions=[{"A": "6*pi"}])
    fake(monkeypatch, a, a)
    gt = S.solve(R("Find the area of a sector of radius 6 cm and angle 60°", [], []))
    assert gt.solutions == [{sp.Symbol("A"): 6 * sp.pi}] and gt.verified == "self_consistency"
    # ...but when the second sample agrees with the formula, the formula wins
    b = SolveOut(topic="AP", goal="find n", unknowns=["n"], knowns={"a": "3", "d": "5", "a_n": "78"},
                 canonical={"a_n": "a + (n-1)*d"}, solutions=[{"n": "15"}])
    c = SolveOut(**{**b.model_dump(), "solutions": [{"n": "16"}]})
    fake(monkeypatch, b, c)
    gt = S.solve(R("Which term of the AP 3, 8, 13, 18, … is 78?", [], []))
    assert gt.solutions == [{n: 16}]


def test_names_like_x1_are_subscripts(monkeypatch):
    fake(monkeypatch, SolveOut(topic="Coordinate Geometry", goal="section point", unknowns=["x", "y"],
                               knowns={"x1": "-1", "y1": "7", "x2": "4", "y2": "-3", "m": "2", "n": "3"},
                               canonical={"x": "(m*x2 + n*x1)/(m + n)", "y": "(m*y2 + n*y1)/(m + n)"},
                               solutions=[{"x": "1", "y": "3"}]))
    gt = S.solve(R("Point dividing (−1, 7) and (4, −3) in the ratio 2 : 3", [], []))
    assert gt.solutions == [{x: 1, y: 3}] and gt.verified == "canonical"


def test_instance_unknown_and_intermediate_heal(monkeypatch):
    fake(monkeypatch, SolveOut(topic="Arithmetic Progressions", goal="find S_20", unknowns=["S_20"],
                               knowns={"a": "3", "d": "5"}, intermediates={"a_20": "100"}, solutions=[{"S_20": "1000"}],
                               canonical={"a_n": "a + (n-1)*d", "S_n": "n/2*(2*a + (n-1)*d)"}))
    gt = S.solve(R("Find the sum of the first 20 terms of the AP 3, 8, 13, …", [], []))
    assert gt.solutions == [{sp.Symbol("S_20"): 1010}]
    assert gt.intermediates[sp.Symbol("a_20")] == 98


def test_system_solved_by_sympy(monkeypatch):
    fake(monkeypatch, SolveOut(topic="Pair of Linear Equations", goal="find x and y", unknowns=["x", "y"],
                               solutions=[{"x": "4", "y": "4"}]))
    gt = S.solve(R("Solve 2x + 3y = 12, 2x − y = 4", ["2*x + 3*y = 12", "2*x - y = 4"], []))
    assert gt.solutions == [{x: 3, y: 2}] and gt.verified == "sympy"


def test_domain_applied(monkeypatch):
    fake(monkeypatch, SolveOut(topic="Quadratic Equations", goal="find x", unknowns=["x"],
                               solutions=[{"x": "5"}], domain={"x": "positive"}))
    gt = S.solve(R("A positive number x satisfies x(x + 3) = 40", ["x*(x + 3) = 40"], []))
    assert gt.solutions == [{x: 5}] and {s[x] for s in gt.all_roots} == {5, -8}


def test_identity_proof_checked(monkeypatch):
    fake(monkeypatch, SolveOut(topic="Introduction to Trigonometry", goal="prove identity",
                               start_expr="(1 + tan(A)**2)/(1 + cot(A)**2)", target_expr="tan(A)**2"))
    gt = S.solve(R("Prove (1 + tan²A)/(1 + cot²A) = tan²A", ["(1 + tan(A)**2)/(1 + cot(A)**2) = tan(A)**2"], []))
    assert gt.verified == "sympy" and gt.is_proof


def test_distance_formula(monkeypatch):
    fake(monkeypatch, SolveOut(topic="Coordinate Geometry", goal="find d", unknowns=["d"],
                               knowns={"x_1": "2", "y_1": "3", "x_2": "5", "y_2": "7"}, solutions=[{"d": "25"}],
                               canonical={"d": "sqrt((x_2 - x_1)**2 + (y_2 - y_1)**2)"}))
    gt = S.solve(R("Find the distance between (2, 3) and (5, 7)", [], []))
    assert gt.solutions == [{sp.Symbol("d"): 5}]


def test_model_failure_falls_back_to_pure_sympy(monkeypatch):
    fake(monkeypatch, RuntimeError("ollama down"))
    gt = S.solve(R("Solve x² − 5x + 6 = 0", ["x**2 - 5*x + 6 = 0"], []))
    assert {s[x] for s in gt.solutions} == {2, 3} and gt.verified == "sympy"


def test_self_consistency_when_uncheckable(monkeypatch):
    a = SolveOut(topic="Statistics", goal="find the mean", unknowns=["m"], solutions=[{"m": "12"}])
    calls = fake(monkeypatch, a, a)
    gt = S.solve(R("Find the mean of the data in the table.", [], []))
    assert gt.verified == "self_consistency" and len(calls) == 2 and calls[1]["temperature"] == 0.6
    b = SolveOut(topic="Statistics", goal="find the mean", unknowns=["m"], solutions=[{"m": "13"}])
    fake(monkeypatch, a, b)
    gt = S.solve(R("Find the mean of the data in the table.", [], []))
    assert gt.verified == "unverified" and any("disagree" in s for s in gt.notes)


def test_problem_set_answers_verified_by_sympy():
    """Every benchmark problem's expected answer satisfies its own question equation(s), where it has one."""
    probs = json.loads((Path(__file__).resolve().parent.parent / "eval/problems_class10.json").read_text(encoding="utf-8"))
    assert len(probs) >= 30
    from stepwiz.groundtruth import question_claims
    from stepwiz.mathparse import residual, to_number, values_equal
    for p in probs:
        for e in p["answers"]:
            env = {sp.Symbol(k): sp.sympify(v) for k, v in e.items()}
            for c in question_claims(p.get("question_sympy", [])):
                v = to_number(sp.sympify(residual(c)).subs(env))
                assert v is not None and values_equal(v, 0), (p["id"], e)


@pytest.mark.slow
@pytest.mark.skipif(not __import__("os").environ.get("STEPWIZ_RUN_SLOW"), reason="set STEPWIZ_RUN_SLOW=1 (needs Ollama)")
def test_real_model_end_to_end():
    """Real SOLVE model on three problems (needs Ollama + the solve model)."""
    from stepwiz.verify import verify_lines
    from stepwiz.diagnose import diagnose
    from tests.cases import build
    for cid in ("S01", "S03", "S10"):
        reading, gt_hand, exp = build(cid)
        gt = S.solve(reading)
        assert gt.verified in ("sympy", "canonical", "self_consistency"), gt.notes
        d = diagnose(reading, gt, verify_lines(reading, gt, use_llm=False), use_llm=False)
        assert d.error_line == exp["error_line"], (cid, gt.notes)
