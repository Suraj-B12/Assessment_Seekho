"""Every labelled demo page S01-S12 (eval/samples/manifest.json) through VERIFY + DIAGNOSE.

Line texts are the manifest's ground-truth transcriptions. Each page runs twice: with the VLM-style SymPy forms,
and with `sympy=[]` so the parser must work from the raw unicode text alone. No GPU: use_llm=False.
"""
import json
from pathlib import Path

import pytest
import sympy as sp

from stepwiz.diagnose import apply_confirmation, diagnose
from stepwiz.groundtruth import from_solveout
from stepwiz.schemas import SolveOut, Uncertain
from stepwiz.verify import verify_lines
from tests.cases import ALL, CASES, GT, L, R, build

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("raw_only", [False, True], ids=["sympy", "raw"])
@pytest.mark.parametrize("cid", ALL)
def test_demo_page(cid, raw_only):
    reading, gt, exp = build(cid, raw_only)
    vs = verify_lines(reading, gt, use_llm=False)
    d = diagnose(reading, gt, vs, use_llm=False)
    got = {k: getattr(d, k) for k in exp}
    assert got == exp, [(v.line_id, v.truth, v.validity, v.checker) for v in vs]
    # the public view never carries the answer or the corrected step
    pub = json.dumps(d.to_public_dict(), default=str)
    assert "corrected_step" not in pub
    if d.witness is not None:
        assert d.witness.student_facing
    if exp.get("error_line"):
        assert d.target_insight


def test_cases_match_manifest():
    """The labels in tests/cases.py are the manifest's labels."""
    man = {m["id"]: m for m in json.loads((ROOT / "eval/samples/manifest.json").read_text(encoding="utf-8"))}
    for cid, (q, _qs, rows, _so, exp) in CASES.items():
        m = man[cid]
        assert m["question"] == q
        assert [r[0] for r in rows if r[2] != "crossed_out"] == m["gt_lines"]
        assert exp.get("error_line") == m["first_error_line"]
        assert exp.get("misconception_id") == m["misconception_id"]
        if "root_cause_line" in exp:
            assert exp["root_cause_line"] == m["root_cause_line"]


def test_ground_truths_are_right():
    """Double-check every hand-built ground truth with SymPy."""
    x, y, n = sp.symbols("x y n")
    assert sp.solve(3 + (n - 1) * 5 - 78, n) == [16]
    assert 7 + 19 * 4 == 83
    assert sp.solve(2 * x**2 + x - 6, x) == [-2, sp.Rational(3, 2)] and 1 - 4 * 2 * (-6) == 49
    assert set(sp.solve(6 * x**2 - x - 2, x)) == {sp.Rational(-1, 2), sp.Rational(2, 3)}
    assert set(sp.solve(x**2 - x - 12, x)) == {4, -3}
    assert set(sp.solve(2 * x**2 - 7 * x + 3, x)) == {3, sp.Rational(1, 2)}
    assert sp.solve([2 * x + 3 * y - 12, 2 * x - y - 4], [x, y]) == {x: 3, y: 2}
    A = sp.Symbol("A")
    assert sp.simplify((1 + sp.tan(A)**2) / (1 + sp.cot(A)**2) - sp.tan(A)**2) == 0
    assert sp.sqrt((5 - 2)**2 + (7 - 3)**2) == 5
    assert sp.solve(3 * x + 5 - (2 * x - 7), x) == [-12]
    assert set(sp.solve(x**2 - 7 * x + 12, x)) == {3, 4}
    assert set(sp.solve(x**2 - 5 * x + 6, x)) == {2, 3}


def test_s04_root_cause_is_split_line():
    reading, gt, _ = build("S04")
    vs = verify_lines(reading, gt, use_llm=False)
    assert "QE_SPLIT_USING_C" in vs[1].detector_hits
    d = diagnose(reading, gt, vs, use_llm=False)
    assert d.error_line == 4 and d.root_cause_line == 2


def test_s11_both_errors_flagged():
    reading, gt, _ = build("S11")
    d = diagnose(reading, gt, verify_lines(reading, gt, use_llm=False), use_llm=False)
    assert d.error_line == 2 and d.other_errors == [3]


def test_s08_forced_last_line_is_other_error():
    reading, gt, _ = build("S08")
    vs = verify_lines(reading, gt, use_llm=False)
    assert (vs[4].truth, vs[4].validity) == ("true", "invalid")
    d = diagnose(reading, gt, vs, use_llm=False)
    assert 5 in d.other_errors
    assert d.witness.kind == "small_counterexample"


# ----------------------------------------------------------------- §7 misread vs mistake
def _ambiguous_s10():
    q, qs = "Solve 3x + 5 = 2x − 7", ["3*x + 5 = 2*x - 7"]
    r = R(q, qs, [
        L(1, "3x + 5 = 2x − 7", "3*x + 5 = 2*x - 7"),
        L(2, "3x − 2x = −7 + 5", "3*x - 2*x = -7 + 5", uncertain=[
            Uncertain(text="+5", alternatives=["−5"], why="sign smudged", alt_sympy=["3*x - 2*x = -7 - 5"])]),
        L(3, "x = −12", "x = -12", "answer")])
    g = GT(qs, topic="Linear", goal="find x", unknowns=["x"], solutions=[{"x": "-12"}])
    return r, g


def test_needs_confirmation_when_reading_flips_verdict():
    r, g = _ambiguous_s10()
    d = diagnose(r, g, verify_lines(r, g, use_llm=False), use_llm=False)
    assert d.outcome == "needs_confirmation" and d.pending_confirmation["line"] == 2
    assert d.pending_confirmation["options"] == ["+5", "−5"]
    assert "alt_map" not in d.to_public_dict()["pending_confirmation"]
    # student says they wrote −5: the page is then correct
    r2 = apply_confirmation(r, d.pending_confirmation, "−5")
    d2 = diagnose(r2, g, verify_lines(r2, g, use_llm=False), use_llm=False)
    assert d2.outcome == "correct"
    # student says +5: a real transpose error, no second question
    r3 = apply_confirmation(r, d.pending_confirmation, "+5")
    d3 = diagnose(r3, g, verify_lines(r3, g, use_llm=False), use_llm=False)
    assert d3.error_line == 2 and d3.misconception_id == "ALG_TRANSPOSE_SIGN"


def test_zoomed_reread_resolves_without_asking():
    r, g = _ambiguous_s10()

    class LR:
        raw, sympy, uncertain = "3x − 2x = −7 − 5", ["3*x - 2*x = -7 - 5"], []

    d = diagnose(r, g, verify_lines(r, g, use_llm=False), image_bytes=b"img", use_llm=False,
                 reread_line=lambda img, line: LR())
    assert d.outcome == "correct" and d.pending_confirmation is None


def test_no_question_when_every_reading_is_wrong():
    reading, gt, _ = build("S10")
    reading.lines[1].uncertain = [Uncertain(text="−7", alternatives=["7"], alt_sympy=["3*x - 2*x = 7 + 5"])]
    d = diagnose(reading, gt, verify_lines(reading, gt, use_llm=False), use_llm=False)
    assert d.outcome == "wrong" and d.error_line == 2


def test_rough_work_is_not_the_error_line():
    reading, gt, exp = build("S01")
    reading.lines.insert(1, L(9, "8 − 3 = 6", "8 - 3 = 6", "rough_work"))
    d = diagnose(reading, gt, verify_lines(reading, gt, use_llm=False), use_llm=False)
    assert d.error_line == 2


def test_witnesses_never_leak_answers():
    for cid in ALL:
        reading, gt, _ = build(cid)
        d = diagnose(reading, gt, verify_lines(reading, gt, use_llm=False), use_llm=False)
        if d.witness is None:
            continue
        from stepwiz.diagnose import leaks
        assert not leaks(d.witness.student_facing, gt, reading), (cid, d.witness.student_facing)


def test_misconception_library_complete():
    from stepwiz.replay import load_library
    lib = load_library()
    need = {"AP_NTH_TERM", "ALG_TRANSPOSE_SIGN", "QE_DISCRIMINANT_SIGN", "QE_ZERO_PRODUCT_SIGN", "ALG_FAKE_LINEARITY",
            "QE_SPLIT_USING_C", "QE_FORMULA_DENOM", "QE_FACTOR_SIGN", "QE_LOST_ROOT", "ALG_NEG_DISTRIBUTE",
            "RN_HCF_LCM_THREE", "POLY_ZERO_RELATIONS", "LE_ELIM_SIGN", "AP_SUM", "AP_D_REVERSED", "CG_DISTANCE",
            "CG_SECTION_SWAP", "TRIG_RECALL", "TRIG_FAKE_IDENTITY", "MENS_FRACTION_FACTOR", "MENS_DIAMETER_AS_RADIUS",
            "STAT_CLASS_LIMIT", "STAT_MODE_F", "PROB_COMPLEMENT", "PROB_TWO_DICE", "COPY", "GOAL", "ARITH_SLIP"}
    assert need <= set(lib)
    for mid, e in lib.items():
        assert e.get("target_insight") and e.get("rule_card_en"), mid
