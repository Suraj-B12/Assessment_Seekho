"""TutorSession: serialization, CONFIRM flow, correct/incomplete openings, and a second topic (discriminant slip)."""
import copy

from eval.leak_eval import DIAG, GT, READING
from stepwiz.session import TutorSession

QE_READING = {
    "question_text": "Find the nature of the roots of 2x² + x − 6 = 0 and find them if real.",
    "lines": [
        {"n": 1, "raw": "a = 2, b = 1, c = −6", "sympy": ["Eq(a, 2)", "Eq(b, 1)", "Eq(c, -6)"], "kind": "given"},
        {"n": 2, "raw": "D = b² − 4ac = 1 − 48 = −47", "sympy": ["Eq(D, 1 - 48)"], "kind": "equation"},
        {"n": 3, "raw": "D < 0, so no real roots", "sympy": [], "kind": "answer"},
    ],
}
QE_GT = {"topic": "Quadratic Equations", "chapter": 4, "goal": "find roots", "unknowns": ["x"],
         "knowns": {"a": "2", "b": "1", "c": "-6", "D": "49"}, "solutions": [{"x": "3/2"}, {"x": "-2"}],
         "canonical": {"D": "b**2 - 4*a*c"}}
QE_DIAG = {
    "outcome": "wrong", "error_line": 2, "root_cause_line": 2, "error_type": "sign_slip",
    "misconception_id": "QE_DISCRIMINANT_SIGN", "replay_match": False,
    "witness": {"kind": "recompute", "data": {"expr": "-4*2*(-6)"}, "student_facing": ""},
    "target_insight": "minus times minus is plus: −4·2·(−6) = +48",
    "corrected_step": "D = 1 + 48", "ecf_lines": [3], "correct_lines": [1],
    "confidence": "high", "evidence": "symbolic",
}


def test_round_trip_mid_session():
    s = TutorSession(READING, GT, DIAG, use_llm=False)
    s.opening()
    s.reply("formula toh sahi hai na? aₙ = a + nd hi hota hai, maine wahi likha")
    d = copy.deepcopy(s.to_dict())
    r = TutorSession.from_dict(d)
    a = s.reply("8 aata hai… aur pehla term toh 3 hai. Toh formula galat hai? Par kyun?")
    b = r.reply("8 aata hai… aur pehla term toh 3 hai. Toh formula galat hai? Par kyun?")
    assert a["move"] == b["move"] and a["message"] == b["message"]
    assert s.to_dict()["state"] == r.to_dict()["state"]


def test_lang_kwarg_forces_language():
    out = TutorSession(READING, GT, DIAG, lang="hinglish", use_llm=False).opening()
    out_en = TutorSession(READING, GT, DIAG, lang="en", use_llm=False).opening()
    assert out["message"] != out_en["message"]


def test_needs_confirmation_flow():
    diag = dict(DIAG, outcome="needs_confirmation", confidence="low",
                pending_confirmation={"line": 2, "options": ["aₙ = a + nd", "aₙ = a + n − d"]})
    s = TutorSession(READING, GT, diag, use_llm=False)
    first = s.opening()
    assert first["move"] == "CONFIRM_READING" and "a + nd" in first["message"]
    out = s.reply("I wrote aₙ = a + nd")
    assert out.get("action") == "reverify" and out["choice"] == "aₙ = a + nd"


def test_correct_outcome_praises_and_transfers():
    diag = {"outcome": "correct", "error_line": None, "misconception_id": None, "error_type": "none",
            "correct_lines": [1, 2, 3, 4, 5]}
    out = TutorSession(READING, GT, diag, use_llm=False).opening()
    assert out["move_parts"][0] == "PRAISE_CORRECT"


def test_discriminant_slip_clip():
    s = TutorSession(QE_READING, QE_GT, QE_DIAG, use_llm=False)
    first = s.opening()
    assert first["move"] == "POINT" and first["highlight_line"] == 2
    assert "49" not in first["message"] and "3/2" not in first["message"]
    fix = s.reply("oh, minus into minus is plus. +48! So D = 49")
    assert fix["signal"]["kind"] == "CORRECT_FIX" and fix["move_parts"] == ["CONFIRM_FIX", "CONTINUE"]
    done = s.reply("x = (−1 ± 7)/4 = 3/2 or −2")
    assert done["signal"]["kind"] == "SOLVED"
    assert done["move_parts"][0] in ("RULE_CARD", "TEACH_BACK")
    # play out to the end whatever the generator offers
    for _ in range(4):
        if done["done"]:
            break
        done = s.reply("ok")
    assert s.state.solved
