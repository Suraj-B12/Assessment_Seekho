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


BOX = [270, 100, 345, 740]   # [ymin, xmin, ymax, xmax] on 0-1000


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
