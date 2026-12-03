"""Unit tests for StepWiz READ (no GPU needed except tests marked slow)."""
import io
import json
from pathlib import Path

import pytest

pytestmark = []
from PIL import Image, ImageDraw

from stepwiz import llm
from stepwiz.preprocess import boxes_sane, clamp_box, crop_box, normalise_box, prepare, segment_lines
from stepwiz.read import (LineRead, _assign_from_segmentation, fit_boxes, reconcile, same_math, sympy_parses)
from stepwiz.schemas import Line, Reading, Uncertain

ROOT = Path(__file__).resolve().parent.parent


def _jpeg(img):
    b = io.BytesIO()
    img.save(b, "JPEG")
    return b.getvalue()


def _lines_image(n=4, W=1000, H=800):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    for yy in range(40, H, 50):  # ruled lines must not be detected as text
        d.line([(0, yy), (W, yy)], fill=(160, 190, 230), width=2)
    rows = []
    for i in range(n):
        y = 100 + i * 150
        for x in range(100, 700, 14):  # a "line of ink": glyph-like vertical strokes
            d.rectangle([x, y, x + 5, y + 40], fill="black")
        rows.append((y, y + 40))
    return img, rows


# ---------------------------------------------------------------- boxes

def test_normalise_formats():
    W, H = 1000, 500
    # the same box in three formats -> identical normalised result
    assert normalise_box([100, 200, 300, 600], "yxyx1000", W, H) == [100, 200, 300, 600]
    assert normalise_box([200, 100, 600, 300], "xyxy1000", W, H) == [100, 200, 300, 600]
    assert normalise_box([200, 50, 600, 150], "xyxy_px", W, H) == [100, 200, 300, 600]


def test_clamp_rejects_degenerate_and_full_page():
    assert clamp_box([10, 10, 12, 500]) is None          # too thin
    assert clamp_box([0, 0, 1000, 1000]) is None          # whole page
    assert clamp_box([300, 900, 200, 100]) == [200, 100, 300, 900]  # swapped corners fixed
    assert clamp_box([-5, -5, 50, 1200]) == [0, 0, 50, 1000]


def test_segmentation_ignores_ruled_lines():
    img, rows = _lines_image()
    boxes = segment_lines(img)
    assert len(boxes) == 4
    for b, (y0, y1) in zip(boxes, rows):
        assert abs(b[0] - y0 / 800 * 1000) < 15 and abs(b[2] - y1 / 800 * 1000) < 15


def test_fit_boxes_detects_pixel_xy_format():
    img, rows = _lines_image()
    W, H = img.size
    seg = segment_lines(img)
    raw = [[100, y0, 700, y1] for (y0, y1) in rows]       # Qwen2.5-VL style absolute xyxy
    normed, fmt, score = fit_boxes(raw, seg, W, H)
    assert fmt == "xyxy_px" and score > 0.8
    assert boxes_sane(normed)


def test_assign_from_segmentation_skips_question_row():
    img, _ = _lines_image(n=4)
    seg = segment_lines(img)
    r = Reading(question_text="Q", lines=[Line(n=i, raw=str(i), kind="equation") for i in range(1, 4)])
    _assign_from_segmentation(r, seg)
    assert r.question_box_2d == seg[0]
    assert [l.box_2d for l in r.lines] == seg[1:]


def test_crop_box_upscales_and_pads():
    img, rows = _lines_image()
    c = crop_box(img, [125, 100, 175, 700])
    assert c.size[0] >= 1100 and c.size[1] >= 96


def test_prepare_applies_exif_rotation():
    img = Image.new("RGB", (400, 200), "white")
    exif = img.getexif()
    exif[0x0112] = 6  # rotate 90 CW on display
    b = io.BytesIO()
    img.save(b, "JPEG", exif=exif)
    p = prepare(b.getvalue(), long_edge=1600, min_long_edge=10)
    assert p.width < p.height  # portrait after transpose


# ---------------------------------------------------------------- maths helpers

@pytest.mark.parametrize("s", ["78 = 3 + 5*n", "a_n = a + n*d", "D = 1 - 4*(2)*(-6) = 1 - 48 = -47",
                               "= sec(A)/cosec(A)", "sin(theta)**2 + cos(theta)**2 = 1", "x = (-1 + 7)/4",
                               "a = 3, d = 8 - 3 = 5", "D < 0", "x = 3/2, x = -2", "d = sqrt((5 - 2)**2 + (7 - 3)**2)",
                               "Area = (theta/360)*pi*r**2", "sin(30*deg) = 1/2"])
def test_parses(s):
    assert sympy_parses(s)


def test_same_math_is_semantic_not_cosmetic():
    assert same_math("5*n = 75", "5n=75")
    assert same_math("x = (-1+7)/4", "x = (-1 + 7) / 4")
    assert same_math("x**2 + 9 = 25", "x^2+9=25")
    assert not same_math("78 = 3 + 5*n", "78 = 3 + 5*(n - 1)")   # the planted error must NOT match the fix
    assert not same_math("3*x - 2*x = -7 + 5", "3*x - 2*x = -7 - 5")
    assert not same_math("D = 1 - 48", "D = 1 + 48")


def test_reconcile_conflict_keeps_page_reading_and_records_alternative():
    line = Line(n=2, raw="3x − 2x = −7 + 5", sympy=["3*x - 2*x = -7 + 5"], kind="equation")
    z = LineRead(raw="3x − 2x = −7 − 5", sympy=["3*x - 2*x = -7 - 5"])
    assert reconcile(line, z) == "conflict"
    assert line.sympy == ["3*x - 2*x = -7 + 5"]                       # never silently "fixed"
    assert line.uncertain and line.uncertain[0].alt_sympy == ["3*x - 2*x = -7 - 5"]


def test_reconcile_agreement_clears_uncertainty():
    line = Line(n=1, raw="5n = 75", sympy=["5*n = 75"], kind="equation", legibility="partly_unclear",
                uncertain=[Uncertain(text="75", alternatives=["15"])])
    assert reconcile(line, LineRead(raw="5n = 75", sympy=["5n = 75"])) == "agree"
    assert line.uncertain == [] and line.legibility == "clear"


def test_reconcile_replaces_unparseable_page_reading():
    line = Line(n=1, raw="x = ((3", sympy=["x = ((3"], kind="equation")
    assert reconcile(line, LineRead(raw="x = 3", sympy=["x = 3"])) == "replaced"
    assert line.sympy == ["x = 3"]


def test_llm_json_extraction_handles_fences_and_think():
    txt = '<think>hmm</think>\n```json\n{"a": 1}\n```'
    assert llm._extract_json(txt) == {"a": 1}


# ---------------------------------------------------------------- slow (needs Ollama + a VLM)

@pytest.mark.slow
def test_read_synthetic_ap_page():
    from stepwiz.read import read_notebook
    man = json.loads((ROOT / "eval/synth/manifest.json").read_text(encoding="utf-8"))
    gt = man[0]
    reading, dbg = read_notebook((ROOT / "eval/synth" / gt["file"]).read_bytes())
    # The planted error line must be read verbatim (a + n*d), never autocorrected to a + (n-1)*d
    assert any(same_math("a_n = a + n*d", s) for l in reading.lines for s in l.sympy)
