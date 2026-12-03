"""Spec §10 unit tests T1-T10 for VERIFY + DIAGNOSE (no GPU: use_llm=False, hand-built ground truth)."""
import sympy as sp

from stepwiz.diagnose import diagnose
from stepwiz.verify import verify_lines
from tests.cases import GT, L, R

x = sp.Symbol("x")


def run(q, qs, lines, **so):
    so.setdefault("topic", "")
    so.setdefault("goal", "")
    r = R(q, qs, lines)
    g = GT(qs, **so)
    vs = verify_lines(r, g, use_llm=False)
    return vs, diagnose(r, g, vs, use_llm=False)


def test_t1_plus_minus_branches():
    vs, d = run("Solve 2x² + x − 6 = 0", ["2*x**2 + x - 6 = 0"], [
        L(1, "x = (−1 ± 7)/4", ["x = (-1 + 7)/4", "x = (-1 - 7)/4"]),
        L(2, "x = 3/2, x = −2", "x = 3/2, x = -2", "answer")],
        unknowns=["x"], solutions=[{"x": "3/2"}, {"x": "-2"}])
    assert vs[0].truth == "true" and vs[0].validity == "valid"
    assert vs[1].truth == "true" and vs[1].validity == "valid"
    assert vs[1].answer_values == {sp.Rational(3, 2), -2}
    assert d.outcome == "correct" and d.error_line is None


def test_t1b_plus_minus_from_raw_only():
    vs, d = run("Solve 2x² + x − 6 = 0", ["2*x**2 + x - 6 = 0"], [
        L(1, "x = (−1 ± 7)/4", None),
        L(2, "x = 3/2 or x = −2", None, "answer")],
        unknowns=["x"], solutions=[{"x": "3/2"}, {"x": "-2"}])
    assert [v.truth for v in vs] == ["true", "true"] and d.outcome == "correct"


def test_t2_discriminant_chain_sign_slip():
    vs, d = run("Solve 2x² + x − 6 = 0 using the quadratic formula", ["2*x**2 + x - 6 = 0"], [
        L(1, "a = 2, b = 1, c = −6", "a = 2, b = 1, c = -6", "given"),
        L(2, "1 − 4(2)(−6) = 1 − 48 = −47", "1 - 4*(2)*(-6) = 1 - 48 = -47", "expression")],
        unknowns=["x"], knowns={"a": "2", "b": "1", "c": "-6"}, intermediates={"D": "49"},
        solutions=[{"x": "3/2"}, {"x": "-2"}], canonical={"D": "b**2 - 4*a*c"})
    v = vs[1]
    assert v.validity == "invalid" and v.bad_segment == 1
    assert sp.sympify(v.culprit_value) == 48 and sp.sympify(v.culprit_written) == -48
    assert v.culprit_text.replace(" ", "") == "−4×(2)×(−6)"
    assert d.error_line == 2 and d.error_type == "sign_slip"
    assert d.misconception_id == "QE_DISCRIMINANT_SIGN" and d.replay_match
    assert d.witness.kind == "recompute"


def test_trace_b_bad_segment_with_head():
    vs, d = run("Solve 2x² + x − 6 = 0 using the quadratic formula", ["2*x**2 + x - 6 = 0"], [
        L(1, "a = 2, b = 1, c = −6", "a = 2, b = 1, c = -6", "given"),
        L(2, "D = b² − 4ac", "D = b**2 - 4*a*c", "formula"),
        L(3, "D = 1 − 4(2)(−6) = 1 − 48 = −47", "D = 1 - 4*(2)*(-6) = 1 - 48 = -47", "expression"),
        L(4, "D < 0, so no real roots", "D < 0", "statement")],
        unknowns=["x"], knowns={"a": "2", "b": "1", "c": "-6"}, intermediates={"D": "49"},
        solutions=[{"x": "3/2"}, {"x": "-2"}], canonical={"D": "b**2 - 4*a*c"})
    assert [(v.truth, v.validity) for v in vs] == [("true", "new_premise"), ("true", "new_premise"),
                                                   ("false", "invalid"), ("false", "valid")]
    assert vs[2].bad_segment == 2
    assert d.error_line == 3 and d.bad_segment == 2 and d.root_cause_line == 3 and d.ecf_lines == [4]
    assert d.correct_lines == [1, 2] and d.error_type == "sign_slip"
    assert d.corrected_step == "D = 49"
    assert "49" not in d.witness.student_facing


def test_t3_transpose():
    vs, d = run("Solve 3x + 5 = 2x − 7", ["3*x + 5 = 2*x - 7"], [
        L(1, "3x − 2x = −7 + 5", "3*x - 2*x = -7 + 5")],
        unknowns=["x"], solutions=[{"x": "-12"}])
    assert vs[0].validity == "invalid" and vs[0].truth == "false"
    assert d.misconception_id == "ALG_TRANSPOSE_SIGN" and d.replay.match
    assert "5" in d.replay.hypothesis


def test_t4_lost_root():
    vs, d = run("Solve x² = 5x", ["x**2 = 5*x"], [
        L(1, "x = 5", "x = 5", "answer")],
        unknowns=["x"], solutions=[{"x": "0"}, {"x": "5"}])
    v = vs[0]
    assert v.validity == "invalid" and v.truth == "false" and v.lost_roots == [0]
    assert d.error_type == "lost_root" and d.misconception_id == "QE_LOST_ROOT"
    assert d.witness.kind == "probe_divisor"


def test_t5_domain_not_applied():
    vs, d = run("The product of a positive number and 3 more than it is 40. Find the number.", ["x*(x + 3) = 40"], [
        L(1, "x² + 3x − 40 = 0", "x**2 + 3*x - 40 = 0"),
        L(2, "(x + 8)(x − 5) = 0", "(x + 8)*(x - 5) = 0"),
        L(3, "x = 5 or x = −8", "x = 5 or x = -8", "answer")],
        unknowns=["x"], solutions=[{"x": "5"}, {"x": "-8"}], domain={"x": "positive"})
    assert vs[2].truth == "false" and vs[2].validity == "valid"
    assert d.error_line == 3 and d.error_type == "domain_not_applied"


def test_t6_fake_linearity():
    vs, d = run("Solve (x + 3)² = 25", ["(x + 3)**2 = 25"], [
        L(1, "x² + 9 = 25", "x**2 + 9 = 25")],
        unknowns=["x"], solutions=[{"x": "2"}, {"x": "-8"}])
    assert vs[0].validity == "invalid"
    assert d.misconception_id == "ALG_FAKE_LINEARITY"
    assert "9" in d.witness.student_facing and "5" in d.witness.student_facing


def test_t7_demo_ap_trace_a():
    vs, d = run("Which term of the AP 3, 8, 13, 18, … is 78?", [], [
        L(1, "a = 3, d = 8 − 3 = 5", "a = 3, d = 8 - 3 = 5", "given"),
        L(2, "aₙ = a + nd", "a_n = a + n*d", "formula"),
        L(3, "78 = 3 + 5n", "78 = 3 + 5*n"),
        L(4, "5n = 75", "5*n = 75"),
        L(5, "n = 15", "n = 15", "answer")],
        unknowns=["n"], knowns={"a": "3", "d": "5", "a_n": "78"}, solutions=[{"n": "16"}],
        canonical={"a_n": "a + (n-1)*d"}, known_cases=[{"n": "1", "a_n": "3"}, {"n": "2", "a_n": "8"}])
    assert [(v.truth, v.validity) for v in vs] == [("true", "new_premise"), ("false", "new_premise"),
                                                   ("false", "valid"), ("false", "valid"), ("false", "valid")]
    assert d.outcome == "wrong" and d.error_line == 2 and d.root_cause_line == 2
    assert d.error_type == "false_formula" and d.misconception_id == "AP_NTH_TERM" and d.replay_match
    assert d.ecf_lines == [3, 4, 5] and d.correct_lines == [1]
    assert d.witness.kind == "known_case"
    assert d.witness.data["student_value"] == 8 and d.witness.data["known"] == 3
    assert "16" not in d.witness.student_facing
    assert d.corrected_step.replace(" ", "").replace("×", "*") in ("a_n=a+d*(n-1)", "a_n=a+(n-1)*d")
    pub = d.to_public_dict()
    assert "corrected_step" not in pub and "16" not in str(pub)


def test_t8_copy_error():
    vs, d = run("Solve 2x² − 5x + 3 = 0", ["2*x**2 - 5*x + 3 = 0"], [
        L(1, "2x² + 5x + 3 = 0", "2*x**2 + 5*x + 3 = 0"),
        L(2, "(2x + 3)(x + 1) = 0", "(2*x + 3)*(x + 1) = 0"),
        L(3, "x = −3/2, x = −1", "x = -3/2, x = -1", "answer")],
        unknowns=["x"], solutions=[{"x": "1"}, {"x": "3/2"}])
    assert d.outcome == "copied_question_wrong" and d.error_type == "copy_error" and d.error_line == 1
    assert d.ecf_lines == [2, 3] and d.witness.kind == "compare_with_question"


def test_t9_goal_error():
    vs, d = run("Find the sum of the first 20 terms of the AP 3, 8, 13, …", [], [
        L(1, "a = 3, d = 5", "a = 3, d = 5", "given"),
        L(2, "a₂₀ = 3 + 19 × 5 = 98", "a_20 = 3 + 19*5 = 98", "answer")],
        unknowns=["S_20"], knowns={"a": "3", "d": "5"}, intermediates={"a_20": "98"},
        solutions=[{"S_20": "1010"}], canonical={"a_n": "a + (n-1)*d", "S_n": "n/2*(2*a + (n-1)*d)"})
    assert all(v.truth == "true" for v in vs)
    assert d.outcome == "goal_error" and d.error_type == "goal_error"
    assert "1010" not in str(d.to_public_dict())


def test_t10_right_answer_wrong_reasoning_not_copy():
    vs, d = run("Solve x − 4 = 2", ["x - 4 = 2"], [
        L(1, "x = 2 − 4", "x = 2 - 4"),
        L(2, "x = 6", "x = 6", "answer")],
        unknowns=["x"], solutions=[{"x": "6"}])
    assert vs[0].truth == "false" and vs[0].validity == "invalid"
    assert vs[1].truth == "true" and vs[1].validity == "invalid"
    assert d.outcome == "right_answer_wrong_reasoning" and d.error_line == 1
    assert d.misconception_id == "ALG_TRANSPOSE_SIGN" and d.error_type != "copy_error"


def test_identity_proof_correct():
    vs, d = run("Prove (1 + tan²A)/(1 + cot²A) = tan²A", ["(1 + tan(A)**2)/(1 + cot(A)**2) = tan(A)**2"], [
        L(1, "LHS = (1 + tan²A)/(1 + cot²A)", None, "expression"),
        L(2, "= sec²A/cosec²A", None, "expression"),
        L(3, "= (1/cos²A)/(1/sin²A)", None, "expression"),
        L(4, "= sin²A/cos²A = tan²A = RHS", None, "expression")],
        unknowns=[], start_expr="(1 + tan(A)**2)/(1 + cot(A)**2)", target_expr="tan(A)**2")
    assert all(not v.is_error for v in vs), [(v.truth, v.validity) for v in vs]
    assert d.outcome == "correct"


def test_decimal_tolerance():
    vs, d = run("Find the height: tan 60° = h/10", ["tan(60*deg) = h/10"], [
        L(1, "h = 10 tan 60°", "h = 10*tan(60*deg)"),
        L(2, "h = 10 × 1.732 = 17.32 m", "h = 10*1.732 = 17.32", "answer")],
        unknowns=["h"], solutions=[{"h": "10*sqrt(3)"}])
    assert not vs[1].is_error, (vs[1].truth, vs[1].validity)
