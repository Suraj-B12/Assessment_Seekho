"""Hand-labelled demo pages S01-S12 (ground-truth lines) used by tests. No GPU needed."""
from __future__ import annotations

from stepwiz.groundtruth import from_solveout
from stepwiz.schemas import Line, Reading, SolveOut, Uncertain


def L(n, raw, sympy=None, kind="equation", uncertain=None):
    return Line(n=n, raw=raw, sympy=[sympy] if isinstance(sympy, str) else (sympy or []), kind=kind,
                uncertain=uncertain or [])


def R(q, qs, lines):
    return Reading(question_text=q, question_sympy=qs, lines=lines)


def GT(qs, **kw):
    kw.setdefault("topic", "")
    kw.setdefault("goal", "")
    return from_solveout(SolveOut(**kw), qs)



# Each case: (question, question_sympy, [(raw, sympy|None, kind)], solveout kwargs, expected labels in MANIFEST
# numbering, i.e. counting only non-struck lines).  raw strings are verbatim from eval/samples/manifest.json.
CASES = {
 "S01": ("Which term of the AP 3, 8, 13, 18, … is 78?", [], [
     ("a = 3, d = 8 − 3 = 5", "a = 3, d = 8 - 3 = 5", "given"),
     ("aₙ = a + nd", "a_n = a + n*d", "formula"),
     ("78 = 3 + 5n", "78 = 3 + 5*n", "equation"),
     ("5n = 75", "5*n = 75", "equation"),
     ("n = 15      Ans: 15th term", "n = 15", "answer")],
   dict(topic="Arithmetic Progressions", goal="find n", unknowns=["n"], knowns={"a": "3", "d": "5", "a_n": "78"},
        solutions=[{"n": "16"}], canonical={"a_n": "a + (n-1)*d"}, known_cases=[{"n": "1", "a_n": "3"}],
        domain={"n": "natural"}),
   dict(error_line=2, root_cause_line=2, ecf_lines=[3, 4, 5], misconception_id="AP_NTH_TERM",
        error_type="false_formula", outcome="wrong")),
 "S02": ("Find the 20th term of the AP 7, 11, 15, …", [], [
     ("माना a = 7, d = 11 − 7 = 4", "a = 7, d = 11 - 7 = 4", "given"),
     ("aₙ = a + (n − 1)d", "a_n = a + (n - 1)*d", "formula"),
     ("a₂₀ = 7 + (20 − 1) × 4", "a_20 = 7 + (20 - 1)*4", "expression"),
     ("= 7 + 76", "= 7 + 76", "expression"),
     ("अतः a₂₀ = 83", "a_20 = 83", "answer")],
   dict(topic="Arithmetic Progressions", goal="find a_20", unknowns=["a_20"], knowns={"a": "7", "d": "4"},
        solutions=[{"a_20": "83"}], canonical={"a_n": "a + (n-1)*d"}),
   dict(error_line=None, outcome="correct", ecf_lines=[], misconception_id=None)),
 "S03": ("Solve 2x² + x − 6 = 0 using the quadratic formula", ["2*x**2 + x - 6 = 0"], [
     ("a = 2, b = 1, c = −6", "a = 2, b = 1, c = -6", "given"),
     ("D = b² − 4ac", "D = b**2 - 4*a*c", "formula"),
     ("D = 1 − 4(2)(−6)", "D = 1 - 4*(2)*(-6)", "expression"),
     ("D = 1 − 48 = −47", "D = 1 - 48 = -47", "expression"),
     ("D < 0, ∴ no real roots", "D < 0", "statement")],
   dict(topic="Quadratic Equations", goal="find roots", unknowns=["x"], knowns={"a": "2", "b": "1", "c": "-6"},
        intermediates={"D": "49"}, solutions=[{"x": "3/2"}, {"x": "-2"}], canonical={"D": "b**2 - 4*a*c"}),
   dict(error_line=4, root_cause_line=4, ecf_lines=[5], misconception_id="QE_DISCRIMINANT_SIGN",
        error_type="sign_slip", outcome="wrong")),
 "S04": ("Solve by factorisation: 6x² − x − 2 = 0", ["6*x**2 - x - 2 = 0"], [
     ("6x² − x − 2 = 0", "6*x**2 - x - 2 = 0", "equation"),
     ("6x² − 2x + x − 2 = 0", "6*x**2 - 2*x + x - 2 = 0", "equation"),
     ("2x(3x − 1) + 1(x − 2) = 0", "2*x*(3*x - 1) + 1*(x - 2) = 0", "equation"),
     ("(2x + 1)(3x − 1) = 0", "(2*x + 1)*(3*x - 1) = 0", "equation"),
     ("x = −1/2,  x = 1/3", "x = -1/2, x = 1/3", "answer")],
   dict(topic="Quadratic Equations", goal="find roots", unknowns=["x"], solutions=[{"x": "-1/2"}, {"x": "2/3"}]),
   dict(error_line=4, root_cause_line=2, misconception_id="QE_SPLIT_USING_C", outcome="wrong")),
 "S05": ("Solve x² − x − 12 = 0", ["x**2 - x - 12 = 0"], [
     ("x² − x − 12 = 0", "x**2 - x - 12 = 0", "equation"),
     ("x² − 4x + 3x − 12 = 0", "x**2 - 4*x + 3*x - 12 = 0", "equation"),
     ("x(x − 4) − 3(x − 4) = 0", "x*(x - 4) - 3*(x - 4) = 0", "crossed_out"),
     ("x(x − 4) + 3(x − 4) = 0", "x*(x - 4) + 3*(x - 4) = 0", "equation"),
     ("(x − 4)(x + 3) = 0", "(x - 4)*(x + 3) = 0", "equation"),
     ("x = −4  or  x = 3", "x = -4 or x = 3", "answer")],
   dict(topic="Quadratic Equations", goal="find roots", unknowns=["x"], solutions=[{"x": "4"}, {"x": "-3"}]),
   dict(error_line=5, root_cause_line=5, ecf_lines=[], misconception_id="QE_ZERO_PRODUCT_SIGN", outcome="wrong")),
 "S06": ("Solve 2x² − 7x + 3 = 0 using the quadratic formula", ["2*x**2 - 7*x + 3 = 0"], [
     ("a = 2, b = −7, c = 3", "a = 2, b = -7, c = 3", "given"),
     ("D = (−7)² − 4(2)(3) = 49 − 24 = 25", "D = (-7)**2 - 4*(2)*(3) = 49 - 24 = 25", "expression"),
     ("x = (7 ± √25)/(2 × 2) = (7 ± 5)/4", ["x = (7 + sqrt(25))/(2*2) = (7 + 5)/4", "x = (7 - sqrt(25))/(2*2) = (7 - 5)/4"], "equation"),
     ("x = 3  or  x = 1/2", "x = 3 or x = 1/2", "answer")],
   dict(topic="Quadratic Equations", goal="find roots", unknowns=["x"], knowns={"a": "2", "b": "-7", "c": "3"},
        intermediates={"D": "25"}, solutions=[{"x": "3"}, {"x": "1/2"}], canonical={"D": "b**2 - 4*a*c"}),
   dict(error_line=None, outcome="correct", ecf_lines=[], misconception_id=None)),
 "S07": ("Solve by elimination: 2x + 3y = 12, 2x − y = 4", ["2*x + 3*y = 12", "2*x - y = 4"], [
     ("2x + 3y = 12  …(i)", "2*x + 3*y = 12", "given"),
     ("2x − y = 4  …(ii)", "2*x - y = 4", "given"),
     ("(i) − (ii):  3y − y = 12 − 4", "3*y - y = 12 - 4", "equation"),
     ("2y = 8,  y = 4", "2*y = 8, y = 4", "equation"),
     ("2x − 4 = 4,  x = 4", "2*x - 4 = 4, x = 4", "answer")],
   dict(topic="Pair of Linear Equations", goal="find x and y", unknowns=["x", "y"], solutions=[{"x": "3", "y": "2"}]),
   dict(error_line=3, root_cause_line=3, ecf_lines=[4, 5], misconception_id="LE_ELIM_SIGN", outcome="wrong")),
 "S08": ("Prove  (1 + tan²A)/(1 + cot²A) = tan²A", ["(1 + tan(A)**2)/(1 + cot(A)**2) = tan(A)**2"], [
     ("LHS = (1 + tan²A)/(1 + cot²A)", "LHS = (1 + tan(A)**2)/(1 + cot(A)**2)", "expression"),
     ("= (sec A)/(cosec A)", "= sec(A)/csc(A)", "expression"),
     ("= (1/cos A)/(1/sin A)", "= (1/cos(A))/(1/sin(A))", "expression"),
     ("= (sin A)/(cos A) = tan A", "= sin(A)/cos(A) = tan(A)", "expression"),
     ("= tan²A = RHS", "= tan(A)**2 = RHS", "expression")],
   dict(topic="Introduction to Trigonometry", goal="prove identity", unknowns=[],
        start_expr="(1 + tan(A)**2)/(1 + cot(A)**2)", target_expr="tan(A)**2"),
   dict(error_line=2, root_cause_line=2, misconception_id="TRIG_FAKE_IDENTITY", outcome="wrong")),
 "S09": ("Find the distance between (2, 3) and (5, 7)", [], [
     ("d = (x₂ − x₁)² + (y₂ − y₁)²", "d = (x_2 - x_1)**2 + (y_2 - y_1)**2", "formula"),
     ("= (5 − 2)² + (7 − 3)²", "= (5 - 2)**2 + (7 - 3)**2", "expression"),
     ("= 9 + 16", "= 9 + 16", "expression"),
     ("= 25 units", "= 25", "answer")],
   dict(topic="Coordinate Geometry", goal="find d", unknowns=["d"],
        knowns={"x_1": "2", "y_1": "3", "x_2": "5", "y_2": "7"}, solutions=[{"d": "5"}],
        canonical={"d": "sqrt((x_2 - x_1)**2 + (y_2 - y_1)**2)"}, domain={"d": "length"}),
   dict(error_line=1, root_cause_line=1, ecf_lines=[2, 3, 4], misconception_id="CG_DISTANCE",
        error_type="false_formula", outcome="wrong")),
 "S10": ("Solve 3x + 5 = 2x − 7", ["3*x + 5 = 2*x - 7"], [
     ("3x + 5 = 2x − 7", "3*x + 5 = 2*x - 7", "equation"),
     ("3x − 2x = −7 + 5", "3*x - 2*x = -7 + 5", "equation"),
     ("x = −2", "x = -2", "answer")],
   dict(topic="Linear Equations", goal="find x", unknowns=["x"], solutions=[{"x": "-12"}]),
   dict(error_line=2, root_cause_line=2, ecf_lines=[3], misconception_id="ALG_TRANSPOSE_SIGN", outcome="wrong")),
 "S11": ("Find the roots of x² − 7x + 12 = 0", ["x**2 - 7*x + 12 = 0"], [
     ("x² − 7x + 12 = 0", "x**2 - 7*x + 12 = 0", "equation"),
     ("(x + 3)(x + 4) = 0", "(x + 3)*(x + 4) = 0", "equation"),
     ("x = 3  or  x = 4", "x = 3 or x = 4", "answer")],
   dict(topic="Quadratic Equations", goal="find roots", unknowns=["x"], solutions=[{"x": "3"}, {"x": "4"}]),
   dict(error_line=2, root_cause_line=2, misconception_id="QE_FACTOR_SIGN", outcome="right_answer_wrong_reasoning")),
 "S12": ("Solve x² − 5x + 6 = 0", ["x**2 - 5*x + 6 = 0"], [
     ("x² + 5x + 6 = 0", "x**2 + 5*x + 6 = 0", "equation"),
     ("x² + 2x + 3x + 6 = 0", "x**2 + 2*x + 3*x + 6 = 0", "equation"),
     ("x(x + 2) + 3(x + 2) = 0", "x*(x + 2) + 3*(x + 2) = 0", "equation"),
     ("(x + 2)(x + 3) = 0", "(x + 2)*(x + 3) = 0", "equation"),
     ("x = −2,  x = −3", "x = -2, x = -3", "answer")],
   dict(topic="Quadratic Equations", goal="find roots", unknowns=["x"], solutions=[{"x": "2"}, {"x": "3"}]),
   dict(error_line=1, root_cause_line=1, ecf_lines=[2, 3, 4, 5], misconception_id="COPY", error_type="copy_error",
        outcome="copied_question_wrong")),
}


def build(cid: str, raw_only: bool = False):
    """Returns (reading, gt, expected) with expected line numbers mapped to Line.n (struck lines are numbered too)."""
    q, qs, rows, so, exp = CASES[cid]
    lines, mp, k = [], {}, 0
    for i, (raw, sy, kind) in enumerate(rows, start=1):
        lines.append(L(i, raw, None if raw_only else sy, kind))
        if kind != "crossed_out":
            k += 1
            mp[k] = i
    exp = dict(exp)
    for key in ("error_line", "root_cause_line"):
        if exp.get(key) is not None:
            exp[key] = mp[exp[key]]
    if "ecf_lines" in exp:
        exp["ecf_lines"] = [mp[x] for x in exp["ecf_lines"]]
    return R(q, qs, lines), GT(qs, **so), exp


ALL = sorted(CASES)
