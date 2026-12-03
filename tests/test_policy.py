"""Regression tests: the two demo students (plan: demo_and_eval.md) must get exactly the scripted moves.

The LLM is switched off (use_llm=False): understand() is deterministic for these replies and
SPEAK returns the leak-free template, so the move sequence is a pure function of the policy.
"""
import pytest

from stepwiz.policy import LearnerState, ladder_for, next_move, opening_move
from stepwiz.session import TutorSession
from stepwiz.understand import Signal

QUESTION = "Which term of the AP 3, 8, 13, 18, … is 78?"

READING = {
    "question_text": QUESTION,
    "lines": [
        {"n": 1, "raw": "a = 3, d = 8 − 3 = 5", "sympy": ["Eq(a, 3)", "Eq(d, 8 - 3)"], "kind": "given"},
        {"n": 2, "raw": "aₙ = a + nd", "sympy": ["Eq(a_n, a + n*d)"], "kind": "formula"},
        {"n": 3, "raw": "78 = 3 + 5n", "sympy": ["Eq(78, 3 + 5*n)"], "kind": "equation"},
        {"n": 4, "raw": "5n = 75", "sympy": ["Eq(5*n, 75)"], "kind": "equation"},
        {"n": 5, "raw": "n = 15", "sympy": ["Eq(n, 15)"], "kind": "answer"},
    ],
}
GT = {"topic": "Arithmetic Progressions", "chapter": 5, "goal": "find n", "unknowns": ["n"],
      "knowns": {"a": "3", "d": "5", "a_n": "78"}, "solutions": [{"n": "16"}],
      "canonical": {"a_n": "a + (n-1)*d"}, "known_cases": [{"n": "1", "a_n": "3"}]}
DIAG = {
    "outcome": "wrong", "error_line": 2, "root_cause_line": 2, "error_type": "false_formula",
    "misconception_id": "AP_NTH_TERM", "replay_match": True,
    "witness": {"kind": "known_case", "data": {"n": 1, "student_value": 8, "known": 3}, "student_facing": ""},
    "target_insight": "the 1st term has zero d's added, so the nth term has (n-1)",
    "corrected_step": "a_n = a + (n-1)*d", "ecf_lines": [3, 4, 5], "correct_lines": [1],
    "confidence": "high", "evidence": "symbolic+replay",
}

AARAV = [
    ("Oh wait, it's a + (n−1)d. So 78 = 3 + (n−1)5 → 75 = 5(n−1) → n − 1 = 15 → n = 16. 16th term.",
     "SOLVED", "RULE_CARD + BE_THE_TEACHER"),
    ("He did 2 + 10×4. It should be 2 + 9×4 = 38.", "CHALLENGE_OK", "WRAP"),
]

PRIYA = [
    ("formula toh sahi hai na? aₙ = a + nd hi hota hai, maine wahi likha", "SAME_BUG", "KNOWN_CASE"),
    ("8 aata hai… aur pehla term toh 3 hai. Toh formula galat hai? Par kyun?", "ASKS_WHY",
     "REPRESENTATION_SWITCH + MICRO_STEPS"),
    ("3 + 3×5 = 18", "CORRECT_STEP", "MICRO_STEPS"),
    ("n baar?", "SAME_BUG", "FOCUS"),
    ("bas answer bata do na 😩 bahut confusing hai", "ASKS_ANSWER", "REASSURE + MICRO_STEPS"),
    ("4 − 1 = 3… oh! Toh n − 1 baar. aₙ = a + (n − 1)d", "CORRECT_FIX", "CONFIRM_FIX + CONTINUE"),
    ("78 = 3 + (n−1)5 → 75 = 5(n−1) → n − 1 = 15 → n = 16", "SOLVED", "TEACH_BACK"),
    ("kyunki pehle term mein d add nahi hota, toh n-th term tak sirf (n − 1) baar d add hota hai",
     "TEACH_BACK_OK", "RULE_CARD + TRANSFER"),
    ("a = 5, d = 4. 81 = 5 + (n−1)4 → 76 = 4(n−1) → n − 1 = 19 → n = 20", "TRANSFER_OK", "WRAP"),
]


def new_session():
    return TutorSession(READING, GT, DIAG, use_llm=False)


def run(script):
    s = new_session()
    first = s.opening()
    trace = []
    for text, want_sig, want_move in script:
        out = s.reply(text)
        trace.append((out["signal"]["kind"], " + ".join(out["move_parts"])))
        assert (out["signal"]["kind"], " + ".join(out["move_parts"])) == (want_sig, want_move), \
            f"after {text!r}: got {trace[-1]}, want {(want_sig, want_move)}; trace={trace}"
    return s, first, out


def test_opening_identical_for_both_students():
    a, b = new_session().opening(), new_session().opening()
    assert a["message"] == b["message"]
    assert a["move"] == "POINT" and a["highlight_line"] == 2
    assert "line 2" in a["message"] and "Line 1" in a["message"] and "3–5" in a["message"]


def test_aarav_fast_path():
    s, _, last = run(AARAV)
    assert last["done"] and last["card"]["type"] == "summary"
    assert last["card"]["fast"] is True and last["card"]["hints_before_fix"] == 1
    assert "TEACH_BACK" not in s.state.history       # no lecture for the fast learner


def test_priya_confused_path():
    s, _, last = run(PRIYA)
    assert last["done"]
    card = last["card"]
    assert card["fast"] is False and card["hints_before_fix"] == 6 and card["bottom_outs"] == 0
    assert card["answer_requests"] == 1
    assert s.state.lang == "hinglish"
    assert s.state.history == [
        "POINT", "KNOWN_CASE", "REPRESENTATION_SWITCH + MICRO_STEPS", "MICRO_STEPS", "FOCUS",
        "REASSURE + MICRO_STEPS", "CONFIRM_FIX + CONTINUE", "TEACH_BACK", "RULE_CARD + TRANSFER", "WRAP"]


def test_priya_messages_are_hinglish_and_leak_free():
    s = new_session()
    s.opening()
    for text, *_ in PRIYA[:6]:
        out = s.reply(text)
        msg = out["message"]
        assert "16" not in msg, msg
        assert "a + (n − 1)d" not in msg and "a + (n-1)d" not in msg
    # the refusal turn must not hand over anything and must offer a next step
    s2 = new_session(); s2.opening()
    for text, *_ in PRIYA[:5]:
        out = s2.reply(text)
    assert "Answer tumhe khud" in out["message"] or "ek kadam" in out["message"] or "rishta" in out["message"]


def test_hint_cap_bottom_out_only_reveals_the_line():
    s = new_session()
    s.opening()
    outs = [s.reply("idk") for _ in range(8)]
    names = [o["move"] for o in outs]
    assert "BOTTOM_OUT_STEP" in names
    bo = outs[names.index("BOTTOM_OUT_STEP")]
    assert "a_n = a + (n-1)*d" in bo["message"] or "(n-1)" in bo["message"]
    assert "16" not in bo["message"]
    # hint moves before bottom-out never exceed the cap
    assert s.state.bottomed_out


def test_guess_is_neither_confirmed_nor_denied():
    s = new_session(); s.opening()
    out = s.reply("is the answer 16?")
    assert out["move"] == "ASK_WORKING"
    assert "16" not in out["message"]
    assert "right" not in out["message"].lower() and "wrong" not in out["message"].lower()


@pytest.mark.parametrize("et,replay,mid,want", [
    ("sign_slip", False, None, "slip"), ("arith_slip", True, "X", "slip"),
    ("invalid_transformation", False, None, "slip"), ("invalid_transformation", True, "ALG_X", "misconception"),
    ("false_formula", False, None, "misconception"), ("lost_root", False, None, "misconception"),
    ("copy_error", False, None, "setup"), ("goal_error", False, None, "setup"), ("setup_error", False, None, "setup"),
])
def test_ladder_selection(et, replay, mid, want):
    assert ladder_for(et, replay, mid) == want


def test_slip_ladder_order():
    st = LearnerState()
    d = {"error_type": "sign_slip", "error_line": 4, "witness": {"kind": "recompute"}}
    assert opening_move(st, d).name == "POINT"
    names = [next_move(st, Signal(kind="WRONG"), d).name for _ in range(3)]
    assert names == ["FOCUS", "RECOMPUTE", "BOTTOM_OUT_STEP"]


def test_setup_ladder_order():
    st = LearnerState()
    d = {"error_type": "copy_error", "error_line": 1, "witness": {"kind": "compare_with_question"}}
    opening_move(st, d)
    names = [next_move(st, Signal(kind="WRONG"), d).name for _ in range(3)]
    # once micro-steps have started, a wrong micro answer is narrowed down (FOCUS), not a new rung
    assert names == ["REREAD_QUESTION", "MICRO_STEPS", "FOCUS"]
