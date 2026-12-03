"""Mock pipeline for UI development and offline demos (STEPWIZ_MOCK=1).

It reproduces the AP demo from the plan: "Which term of the AP 3, 8, 13, 18, ... is 78?"
The student writes a_n = a + nd (line 2), so lines 3-5 carry the error forward.
The tutor replies follow the two scripted students (fast Aarav, confused Priya),
using simple keyword rules. The real logic lives in stepwiz.pipeline.

The response shapes here are the contract the frontend relies on.
"""
from __future__ import annotations

import io
import re
import uuid
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent

QUESTION = "Q. Which term of the AP 3, 8, 13, 18, … is 78?"
LINES = [
    ("a = 3, d = 8 − 3 = 5", r"a = 3,\ d = 8 - 3 = 5"),
    ("aₙ = a + nd", r"a_n = a + nd"),
    ("78 = 3 + 5n", r"78 = 3 + 5n"),
    ("5n = 75", r"5n = 75"),
    ("n = 15        Ans: 15th term", r"n = 15 \quad \text{Ans: 15th term}"),
]
STATUS = ["correct", "error", "ecf", "ecf", "ecf"]
NOTES = [
    "a and d are right",
    "first false line: formula; n = 1 gives 8, not 3",
    "follows correctly from line 2",
    "follows correctly from line 3",
    "follows correctly from line 4",
]


def _font(size: int, hand: bool = True):
    cands = (["segoepr.ttf", "segoesc.ttf", "comic.ttf"] if hand else []) + ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    for name in cands:
        for base in (Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu")):
            p = base / name
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


@lru_cache(maxsize=1)
def demo_page() -> tuple[bytes, list[list[int]], list[int], tuple[int, int]]:
    """Return (png_bytes, line_boxes_0_1000, question_box, (w, h))."""
    W, H = 1100, 1300
    img = Image.new("RGB", (W, H), (250, 248, 240))
    d = ImageDraw.Draw(img)
    # ruled notebook lines and margin
    for y in range(150, H, 64):
        d.line([(0, y), (W, y)], fill=(178, 205, 230), width=2)
    d.line([(110, 0), (110, H)], fill=(230, 150, 150), width=3)
    ink = (28, 44, 120)
    f = _font(46)
    fq = _font(42)

    def put(y: int, text: str, font, x: int = 140) -> list[int]:
        bb = d.textbbox((x, y), text, font=font)
        d.text((x, y), text, font=font, fill=ink)
        x0, y0, x1, y1 = bb
        pad = 14
        return [int(1000 * (y0 - pad) / H), int(1000 * (x0 - pad) / W), int(1000 * (y1 + pad) / H), int(1000 * (x1 + pad) / W)]

    fsub = _font(30)

    def put_rich(y: int, parts: list[tuple[str, bool]], x: int = 170) -> list[int]:
        """Draw text with manual subscripts (handwriting fonts lack ₙ). Returns the 0-1000 box."""
        x_cur, top, bottom = x, 10**9, 0
        for text, sub in parts:
            font, yy = (fsub, y + 30) if sub else (f, y)
            bb = d.textbbox((x_cur, yy), text, font=font)
            d.text((x_cur, yy), text, font=font, fill=ink)
            top, bottom = min(top, bb[1]), max(bottom, bb[3])
            x_cur = bb[2] + (2 if sub else 0)
        pad = 14
        return [int(1000 * (top - pad) / H), int(1000 * (x - pad) / W), int(1000 * (bottom + pad) / H), int(1000 * (x_cur + pad) / W)]

    q1 = put(80, "Q. Which term of the AP 3, 8, 13, 18, …", fq)
    q2 = put(140, "     is 78?", fq)
    qbox = [q1[0], q1[1], q2[2], max(q1[3], q2[3])]
    boxes = []
    y = 250
    for raw, _ in LINES:
        if raw.startswith("aₙ"):
            boxes.append(put_rich(y, [("a", False), ("n", True), (" = a + nd", False)]))
        else:
            boxes.append(put(y, raw, f, x=170))
        y += 128
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), boxes, qbox, (W, H)


SESSIONS: dict[str, dict] = {}

OPENING = (
    "Nice work! Line 1 is spot on ✓ (a = 3, d = 5), and your algebra in lines 3–5 is clean: "
    "each step follows from the one before. Now look at the formula in line 2, the one I've circled. "
    "Can you check whether it's right?"
)


def _lines(statuses: list[str] | None = None) -> list[dict]:
    _, boxes, _, _ = demo_page()
    st = statuses or STATUS
    return [
        {"n": i + 1, "raw": raw, "latex": tex, "box_2d": boxes[i], "status": st[i], "note": NOTES[i]}
        for i, (raw, tex) in enumerate(LINES)
    ]


def analyze(image_bytes: bytes | None, lang: str = "en") -> dict:
    sid = uuid.uuid4().hex[:12]
    SESSIONS[sid] = {"turn": 0, "path": None, "lang": lang, "hints": 1, "asks": 0}
    png, boxes, qbox, (w, h) = demo_page()
    return {
        "session_id": sid,
        "image_size": [w, h],
        "question": {"text": QUESTION[3:], "latex": r"\text{Which term of the AP } 3, 8, 13, 18, \dots \text{ is } 78?", "box_2d": qbox},
        "lines": _lines(),
        "diagnosis": {
            "outcome": "wrong",
            "error_line": 2,
            "root_cause_line": 2,
            "error_type": "false_formula",
            "misconception_id": "AP_NTH_TERM",
            "hypothesis": "uses aₙ = a + n·d (adds d one time too many)",
            "replay_match": True,
            "witness": {"kind": "known_case", "student_facing": "Put n = 1 in your formula: 3 + 1×5 = 8. Is the 1st term 8?"},
            "ecf_lines": [3, 4, 5],
            "correct_lines": [1],
            "confidence": "high",
            "evidence": "symbolic+replay",
        },
        "tutor": {"message": OPENING, "move": "POINT", "card": None, "highlight_line": 2, "done": False},
        "pending_confirmation": None,
        "debug": {
            "mode": "mock",
            "verdicts": [
                {"line": 1, "truth": "true", "validity": "new_premise", "checker": "arith_exact"},
                {"line": 2, "truth": "false", "validity": "new_premise", "checker": "formula_canonical + known_case"},
                {"line": 3, "truth": "false", "validity": "valid", "checker": "residual_ratio (1)"},
                {"line": 4, "truth": "false", "validity": "valid", "checker": "residual_ratio (−1)"},
                {"line": 5, "truth": "false", "validity": "valid", "checker": "solution_set"},
            ],
            "replay": {"rule_id": "AP_NTH_TERM", "predicted": "Eq(78, 3 + 5*n)", "match": True, "lines_explained": [2, 3, 4, 5]},
            "policy": {"ladder": "misconception", "phase": "LOCATE", "attempts": 0, "same_bug": 0, "confusion": 0},
            "leak_guard": {"checked": ["16", "16th", "a + (n-1)d", "3 + 5(n-1)"], "leaked": False},
            "timings": [{"stage": "read", "secs": 0.0}, {"stage": "solve", "secs": 0.0}, {"stage": "verify", "secs": 0.01}],
        },
    }


def _t(message: str, move: str, card: dict | None = None, done: bool = False, line: int | None = 2) -> dict:
    return {"message": message, "move": move, "card": card, "highlight_line": line, "done": done}


FIXED = re.compile(r"n\s*[−-]\s*1")


def reply(session_id: str, text: str) -> dict:
    s = SESSIONS.setdefault(session_id, {"turn": 0, "path": None, "lang": "en", "hints": 1, "asks": 0})
    s["turn"] += 1
    t = text.lower()
    fixed_statuses = ["correct"] + ["fixed"] * 4  # page still shows the old lines; fixed in chat
    lines = None
    policy = {"phase": "REPAIR", "attempts": s["turn"]}

    if s["path"] is None:
        s["path"] = "fast" if (FIXED.search(t) and "16" in t) else "confused"

    if s["path"] == "fast":
        if s["turn"] == 1:
            lines = _lines(fixed_statuses)
            tutor = _t(
                "Spot on: 16th term ✓, and you fixed it in one go. Quick challenge: Rohan says the 10th term of 2, 6, 10, … is 42. Can you find his mistake?",
                "RULE_CARD + BE_THE_TEACHER",
                {"kind": "rule", "title": "Rule card", "body": "aₙ = a + (n − 1)d. The 1st term has zero d's added, so the nth term has (n − 1) of them."},
                line=None,
            )
        else:
            ok = "38" in t
            tutor = _t(
                "Exactly. Rohan made the same mistake you just fixed. ✅" if ok else "Close. Count again how many 4's are added to reach the 10th term.",
                "WRAP" if ok else "FOCUS",
                {"kind": "summary", "title": "Session summary", "body": "AP_NTH_TERM · 1 hint · 0 bottom-outs · challenge passed"} if ok else None,
                done=ok, line=None,
            )
        return {"tutor": tutor, "lines": lines, "debug": {"mode": "mock", "path": "fast", "policy": policy}}

    # confused path (Hinglish), keyword driven
    if re.search(r"answer|bata do|just tell|solution", t):
        s["asks"] += 1
        tutor = _t(
            "Yeh confusion bahut common hai, achhe students bhi yahi galti karte hain 🙂 Answer tumhe khud milega, aur tum bas ek kadam door ho. Sirf itna batao: 4 aur 3 mein kya rishta hai?",
            "REASSURE + MICRO_STEPS",
        )
    elif "78" in t and FIXED.search(t) and "16" in t:
        lines = _lines(fixed_statuses)
        tutor = _t("Har line sahi ✓, 16th term! Ek last cheez: apne shabdon mein batao, formula mein (n − 1) kyun aata hai?", "TEACH_BACK", line=None)
    elif FIXED.search(t) and ("baar" in t or "a +" in t or "aₙ" in t or "a_n" in t or "d" in t):
        tutor = _t("Yesss 🎉 Ab line 2 se dobara likho aur solve karo. Type karo ya page ki nayi photo bhejo.", "CONTINUE")
    elif "kyunki" in t or "because" in t:
        tutor = _t(
            "Perfect explanation 👏 Ab ek aur try karo: AP 5, 9, 13, … ka kaunsa term 81 hai?",
            "RULE_CARD + TRANSFER",
            {"kind": "rule", "title": "Rule card", "body": "aₙ = a + (n−1)d. Pehle term mein 0 baar d, isliye n-th term mein (n−1) baar. / The 1st term has zero d's, so the nth term has (n−1)."},
            line=None,
        )
    elif "20" in t:
        tutor = _t(
            "20th term ✓, aur is baar bina kisi hint ke! 🌟",
            "WRAP",
            {"kind": "summary", "title": "Session summary", "body": "Misconception: AP_NTH_TERM (used a + nd) · hints before fix: 6 · bottom-outs: 0 · answer requests: 1 (declined) · Next: Seekho 2-min lesson “Why (n − 1)? AP as a staircase”"},
            done=True, line=None,
        )
    elif "n baar" in t:
        tutor = _t("Close! Dekho: term 2 → 1 jump, term 3 → 2 jumps, term 4 → 3 jumps. Jumps hamesha term number se kitne kam hote hain?", "FOCUS")
    elif "18" in t:
        tutor = _t("Ekdum sahi ✓ (aur 18 list mein bhi hai!). Pattern dekho: a₂ mein 1 baar +5, a₃ mein 2 baar, a₄ mein 3 baar. Toh aₙ mein kitni baar?", "MICRO_STEPS")
    elif "kyun" in t or "why" in t or "8" in t:
        tutor = _t(
            "Badhiya pakda! 👏 AP ko seedhiyon jaisa socho: tum pehli seedhi par ho, jahan value 3 hai. Har agli seedhi par +5 hota hai. Toh a₂ = 3 + 1×5, a₃ = 3 + 2×5. Batao: a₄ = 3 + __ × 5?",
            "REPRESENTATION_SWITCH + MICRO_STEPS",
        )
    else:
        tutor = _t(
            "Chalo ek chhota sa test karte hain 🙂 Apne formula mein n = 1 daalo: a₁ = 3 + 1×5 = ? Aur is AP ka pehla term kya hai?",
            "KNOWN_CASE",
        )
        policy["same_bug"] = 1
    return {"tutor": tutor, "lines": lines, "debug": {"mode": "mock", "path": "confused", "policy": policy}}


def confirm(session_id: str, choice: str) -> dict:
    return {"tutor": _t(f"Thanks, I'll read it as “{choice}”.", "CONFIRMED"), "lines": None, "debug": {"mode": "mock"}}
