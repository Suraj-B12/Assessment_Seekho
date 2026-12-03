"""Parser asserts: unicode handwriting transcriptions -> SymPy claims."""
import sympy as sp

from stepwiz.mathparse import (normalize, numeric_equiv, parse_line_texts, parse_math, parse_text, safe_solve,
                               values_equal, with_timeout)

x, n, A, theta = sp.symbols("x n A theta")


def segs(text):
    cs = parse_text(text)
    assert cs, text
    return cs


def test_unicode_minus_times_superscripts():
    c = segs("6x² − 2x + x − 2 = 0")[0]
    assert sp.expand(c.segs[0] - (6 * x**2 - x - 2)) == 0 and c.segs[-1] == 0
    assert parse_math("2×3÷4") == sp.Rational(3, 2)
    assert parse_math("x³") == x**3


def test_chain_segments_and_culprit_kept_unevaluated():
    c = segs("D = 1 − 4(2)(−6) = 1 − 48 = −47")[0]
    assert [sp.sympify(s) for s in c.segs[1:]] == [49, -47, -47]
    assert str(c.segs[0]) == "D"


def test_plus_minus_gives_two_branches():
    c = segs("x = (7 ± √25)/(2×2) = (7 ± 5)/4")[0]
    vals = sorted(sp.sympify(a.segs[-1]) for a in c.alts)
    assert vals == [sp.Rational(1, 2), 3]


def test_or_and_comma_answers():
    c = segs("x = −4  or  x = 3")[0]
    assert sorted(a.segs[-1] for a in c.alts) == [-4, 3]
    c = segs("x = −1/2,  x = 1/3")[0]
    assert sorted(a.segs[-1] for a in c.alts) == [sp.Rational(-1, 2), sp.Rational(1, 3)]


def test_subscripts_and_ordinals():
    c = segs("aₙ = a + (n − 1)d")[0]
    assert c.segs[0] == sp.Symbol("a_n")
    c = segs("a₂₀ = 7 + (20 − 1) × 4")[0]
    assert c.segs[0] == sp.Symbol("a_20") and c.segs[-1] == 83
    cs = segs("n = 15      Ans: 15th term")
    assigns = [a.segs for c in cs for a in (c.alts or [c])]
    assert assigns and all(a == [n, 15] for a in assigns)


def test_trig_greek_degrees():
    assert numeric_equiv(parse_math("sin²θ + cos²θ"), 1) is True
    assert values_equal(parse_math("sin 30°"), sp.Rational(1, 2))
    assert numeric_equiv(parse_math("cosec A"), 1 / sp.sin(A)) is True
    assert numeric_equiv(parse_math("tan²A"), sp.tan(A)**2) is True
    assert values_equal(parse_math("2πr").subs(sp.Symbol("r"), 1), 2 * sp.pi)
    assert values_equal(parse_math("√3/2"), sp.sqrt(3) / 2)


def test_relations():
    c = segs("D < 0, ∴ no real roots")[0]
    assert c.op == "<"
    c = segs("x ≥ 2")[0]
    assert c.op == ">="


def test_devanagari_words_removed():
    c = segs("अतः a₂₀ = 83")[0]
    assert c.segs == [sp.Symbol("a_20"), 83]
    c = segs("माना a = 7, d = 11 − 7 = 4")
    assert [cc.segs[0] for cc in c] == [sp.Symbol("a"), sp.Symbol("d")]


def test_labels_and_units_stripped():
    c = segs("2x + 3y = 12  …(i)")[0]
    assert c.segs[-1] == 12
    c = segs("(i) − (ii):  3y − y = 12 − 4")[0]
    assert sp.expand(c.segs[0]) == 2 * sp.Symbol("y")
    c = segs("= 25 units")[0]
    assert c.cont and c.segs == [25]


def test_raw_fallback_when_sympy_missing_or_broken():
    cs = parse_line_texts([], "78 = 3 + 5n")
    assert cs and sp.expand(cs[0].segs[-1] - (3 + 5 * n)) == 0
    cs = parse_line_texts(["78 = 3 + 5n )("], "78 = 3 + 5n")
    assert cs and cs[0].segs[0] == 78


def test_probability_notation():
    c = segs("P(not E) = 1 − 0.3")[0]
    assert c.segs[-1] == sp.Rational(7, 10)


def test_solve_and_timeout_helpers():
    assert safe_solve(x**2 - 5 * x, x) == {0, 5}
    assert with_timeout(lambda: 1 + 1, timeout=1.0) == 2
    import time
    assert with_timeout(lambda: time.sleep(3), timeout=0.2, default="t/o") == "t/o"
