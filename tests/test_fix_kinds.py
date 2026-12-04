"""READ post-processing: strike-through detection, rough_work recovery, X/x case folding."""
from PIL import Image, ImageDraw

from stepwiz.pipeline import fix_kinds, normalize_case
from stepwiz.preprocess import struck_through
from stepwiz.schemas import Line, Reading


def _page(strike: bool) -> Image.Image:
    img = Image.new("RGB", (1000, 400), (235, 235, 230))
    d = ImageDraw.Draw(img)
    d.line((0, 140, 1000, 140), fill=(150, 180, 230), width=2)   # pale ruled line
    for i in range(12):                                          # "characters" with gaps
        x = 120 + i * 50
        d.rectangle((x, 110, x + 28, 135), outline=(30, 30, 30), width=3)
    if strike:
        d.line((110, 124, 720, 121), fill=(40, 40, 40), width=3)
    return img


BOX = [270, 100, 340, 740]   # [ymin, xmin, ymax, xmax] on 0-1000


def test_strike_detected():
    assert struck_through(_page(True), BOX)


def test_plain_line_not_struck():
    assert not struck_through(_page(False), BOX)


def test_tall_box_ignored():
    assert not struck_through(_page(True), [100, 300, 900, 400])


def _line(n, sympy, kind):
    return Line(n=n, raw=sympy, latex=sympy, sympy=[sympy], kind=kind)


def test_rough_work_majority_becomes_work():
    r = Reading(question_text="Solve x^2 - 5x + 6 = 0", lines=[
        _line(1, "x**2 + 5*x + 6 = 0", "rough_work"),
        _line(2, "(x + 2)*(x + 3) = 0", "rough_work"),
        _line(3, "x = -2", "answer")])
    out = fix_kinds(r)
    assert [l.kind for l in out.lines] == ["equation", "equation", "answer"]


def test_side_rough_work_kept():
    r = Reading(question_text="q", lines=[
        _line(1, "x + 1 = 2", "equation"), _line(2, "x = 1", "equation"),
        _line(3, "3*4", "rough_work"), _line(4, "x = 1", "answer")])
    assert fix_kinds(r).lines[2].kind == "rough_work"


def test_capital_x_folded():
    r = Reading(question_text="Solve 2x + 3 = 7", question_sympy=["2*x + 3 = 7"],
                lines=[_line(1, "2*X = 4", "equation")])
    assert normalize_case(r).lines[0].sympy == ["2*x = 4"]


def test_question_equations_from_prose():
    from stepwiz.pipeline import question_equations
    assert question_equations("Q. Solve by elimination: 2x + 3y = 12, 2x - y = 4") == ["2x + 3y = 12", "2x - y = 4"]
    assert question_equations("Solve 2x² - 7x + 3 = 0 using the quadratic formula") == ["2x**2 - 7x + 3 = 0"]
    assert question_equations("If x = 2 is a root of x² + kx - 6 = 0, find k") == []   # never a broken fragment


def test_fill_question_sympy_skips_proofs():
    from stepwiz.pipeline import fill_question_sympy
    r = Reading(question_text="Prove that sin²θ + cos²θ = 1", lines=[])
    assert fill_question_sympy(r).question_sympy == []
    r2 = Reading(question_text="Solve 3x + 5 = 2x - 7", lines=[])
    assert fill_question_sympy(r2).question_sympy == ["3x + 5 = 2x - 7"]


def test_pretty_forms_for_confirmation():
    from stepwiz.diagnose import _pretty_forms
    assert _pretty_forms(["x = (7 + sqrt(25))/4", "x = (7 - sqrt(25))/4"]) == "x = (7 ± √25)/4"
    assert _pretty_forms(["3*x - 2*x = -7 - 5"]) == "3x - 2x = -7 - 5"


def test_finished_form_for_factorise_and_evaluate():
    from types import SimpleNamespace as NS
    from stepwiz.diagnose import _finished_form
    r = Reading(question_text="Q. Factorise x^2 + 9x + 20", lines=[
        _line(1, "x**2 + 5*x + 4*x + 20", "expression"), _line(2, "= (x + 5)*(x + 4)", "expression")])
    assert _finished_form(r, [NS(line_id=1), NS(line_id=2)])
    assert not _finished_form(r, [NS(line_id=1)])            # stopped before factorising
    e = Reading(question_text="Evaluate 2 sin 30° cos 60° + tan 45°", lines=[_line(1, "= 3/2", "expression")])
    assert _finished_form(e, [NS(line_id=1)])


def test_zeroes_truth_overrides_model_arithmetic():
    import sympy as sp
    from stepwiz.groundtruth import GroundTruth
    from stepwiz.solve import _zeroes_truth
    u = sp.Symbol("α²+β²")
    gt = GroundTruth()
    gt.unknowns, gt.solutions = [u], [{u: sp.Integer(37)}]
    r = Reading(question_text="If α and β are the zeroes of x² − 5x + 6, find α² + β²",
                question_sympy=["x**2 - 5*x + 6"], lines=[])
    assert _zeroes_truth(gt, r)
    assert gt.solutions == [{u: 13}] and gt.verified == "sympy"


def test_sets_inclusion_exclusion():
    import sympy as sp
    from stepwiz.groundtruth import GroundTruth
    from stepwiz.solve import _sets_truth
    u = sp.Symbol("n_A∪B")
    gt = GroundTruth()
    gt.unknowns, gt.solutions = [u], [{u: sp.Integer(50)}]
    gt.knowns = {sp.Symbol("n_A"): 25, sp.Symbol("n_B"): 18, sp.Symbol("n_A∩B"): 7}
    assert _sets_truth(gt)
    assert gt.solutions == [{u: 36}]
