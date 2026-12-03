"""Deterministic tutor text: EN + Hinglish templates for every move, and per-misconception
content packs (witness, analogy, micro-steps with expected answers, rule cards,
Be-the-teacher and transfer generators).

Templates are (1) the "content to convey" that SPEAK asks the LLM to phrase naturally and
(2) the fallback when the model is down or its draft fails the leak guard. So every
template must itself be leak-free for its move.
"""
from __future__ import annotations

import random
import string
from pathlib import Path
from typing import Any, Optional

import sympy as sp

ROOT = Path(__file__).resolve().parent.parent


class _Safe(dict):
    def __missing__(self, key: str) -> str:
        return ""


def fill(tpl: str, facts: dict) -> str:
    out = string.Formatter().vformat(tpl, (), _Safe(facts))
    return " ".join(out.split())


def lang_key(lang: str) -> str:
    return "hinglish" if lang in ("hinglish", "hi") else "en"


# ---------------------------------------------------------------- move templates
T: dict[str, dict[str, str]] = {
    "POINT": {
        "en": "Nice work! {praise} Now look at {line_desc}, the one I've circled 🔴. Can you check whether it's right?",
        "hinglish": "Badhiya! {praise_hi} Ab {line_desc_hi} dekho, jo maine circle kiya hai 🔴. Kya yeh sahi hai? Ek baar check karo.",
    },
    "FOCUS": {
        "en": "Close! {focus}",
        "hinglish": "Kareeb ho! {focus_hi}",
    },
    "RECOMPUTE": {
        "en": "In line {line}, work out just this part on its own: {culprit}. What do you get?",
        "hinglish": "Line {line} mein sirf yeh hissa alag se nikaalo: {culprit}. Kya aata hai?",
    },
    "KNOWN_CASE": {"en": "{witness}", "hinglish": "{witness_hi}"},
    "CONTRAST": {"en": "{witness}", "hinglish": "{witness_hi}"},
    "REPRESENTATION_SWITCH": {"en": "{analogy}", "hinglish": "{analogy_hi}"},
    "MICRO_STEPS": {"en": "{micro}", "hinglish": "{micro_hi}"},
    "ANALOGOUS_EXAMPLE": {
        "en": "Here's a different example worked fully: {analogous} Now redo your line {line} the same way. What do you get?",
        "hinglish": "Ek alag example poora solve karke dekho: {analogous} Ab apni line {line} isi tarah dobara likho. Kya aata hai?",
    },
    "REREAD_QUESTION": {
        "en": "Read the question once more: \"{question}\". What exactly are we asked to find?",
        "hinglish": "Question ek baar phir padho: \"{question}\". Humein exactly kya nikaalna hai?",
    },
    "BOTTOM_OUT_STEP": {
        "en": "Let me show you just this one line: line {line} should be {corrected_step}. Now carry on from there yourself. What's your next line?",
        "hinglish": "Chalo sirf yeh ek line dikha deta hoon: line {line} aise hogi: {corrected_step}. Ab yahan se aage tum khud karo. Agli line kya hogi?",
    },
    "REASSURE": {
        "en": "This is one of the most common mix-ups, even good students make it 🙂",
        "hinglish": "Yeh confusion bahut common hai, achhe students bhi yahi galti karte hain 🙂",
    },
    "REFUSE_ANSWER": {
        "en": "I won't hand you the answer, because you can get it yourself and you're close.",
        "hinglish": "Answer main nahi bataunga, tum khud nikaal sakte ho aur bas ek kadam door ho.",
    },
    "ASK_WORKING": {
        "en": "Show me how you got that: what are your steps?",
        "hinglish": "Yeh kaise aaya? Apni steps likh ke dikhao.",
    },
    "NUDGE": {
        "en": "Take your time. {last_question}",
        "hinglish": "Aaram se socho. {last_question}",
    },
    "CONFIRM_FIX": {"en": "Yes! That's the right fix ✓", "hinglish": "Haan, bilkul sahi ✓"},
    "CONTINUE": {
        "en": "Now rewrite your work from line {line} with this and solve it. Type it, or send a new photo of the page.",
        "hinglish": "Ab line {line} se dobara likho aur solve karo. Type karo ya page ki nayi photo bhejo.",
    },
    "TEACH_BACK": {
        "en": "Every line checks out ✓! One last thing: in your own words, {teach_q}",
        "hinglish": "Har line sahi ✓! Ek last cheez: apne shabdon mein batao, {teach_q_hi}",
    },
    "RULE_CARD": {"en": "📌 {rule_en}", "hinglish": "📌 {rule_hi} / {rule_en}"},
    "BE_THE_TEACHER": {
        "en": "Quick challenge: {challenge} Can you find the mistake?",
        "hinglish": "Ek chhota challenge: {challenge_hi} Galti dhoondho?",
    },
    "TRANSFER": {
        "en": "Now try one on your own: {transfer_q}",
        "hinglish": "Ab ek aur khud try karo: {transfer_q_hi}",
    },
    "PRAISE_CORRECT": {
        "en": "Every line checks out ✓, and your answer is right. Great, careful work!",
        "hinglish": "Har line sahi ✓, aur answer bhi sahi hai. Bahut badhiya kaam!",
    },
    "CONFIRM_READING": {
        "en": "Before I say anything: in line {line}, did you write {opt_a} or {opt_b}?",
        "hinglish": "Ek second, pehle yeh batao: line {line} mein tumne {opt_a} likha hai ya {opt_b}?",
    },
    "NEXT_STEP": {
        "en": "Everything so far is right ✓. What's your next step?",
        "hinglish": "Ab tak sab sahi hai ✓. Agla step kya hoga?",
    },
    "WRAP": {
        "en": "{wrap_en}",
        "hinglish": "{wrap_hi}",
    },
}


# ---------------------------------------------------------------- content packs
PACKS: dict[str, dict[str, Any]] = {
    "AP_NTH_TERM": {
        "line_desc": "the formula in line {line}",
        "line_desc_hi": "line {line} ka formula",
        "witness": "Let's test your formula on something we already know 🙂 Put n = 1 into it: a₁ = 3 + 1×5 = ? "
                   "And what is the first term of this AP?",
        "witness_hi": "Chalo ek chhota sa test karte hain 🙂 Apne formula mein n = 1 daalo: a₁ = 3 + 1×5 = ? "
                      "Aur is AP ka pehla term kya hai?",
        "witness_expect": ["8", "3"], "witness_bug": [],
        "analogy": "Good catch! 👏 Think of the AP as a staircase: you stand on the first step, worth 3. Every next step "
                   "adds +5. So a₂ = 3 + 1×5 and a₃ = 3 + 2×5.",
        "analogy_hi": "Badhiya pakda! 👏 AP ko seedhiyon jaisa socho: tum pehli seedhi par ho, jahan value 3 hai. Har "
                      "agli seedhi par +5 hota hai. Toh a₂ = 3 + 1×5, a₃ = 3 + 2×5.",
        "micro": [
            {"en": "Tell me: a₄ = 3 + __ × 5?", "hi": "Batao: a₄ = 3 + __ × 5?",
             "expect": ["3", "18"], "bug": ["4", "23"]},
            {"en": "Right ✓ (and 18 is in the list!). Look at the pattern: a₂ has +5 once, a₃ twice, a₄ three times. "
                   "So how many times in aₙ?",
             "hi": "Ekdum sahi ✓ (aur 18 list mein bhi hai!). Pattern dekho: a₂ mein 1 baar +5, a₃ mein 2 baar, a₄ mein "
                   "3 baar. Toh aₙ mein kitni baar?",
             "expect": ["n-1"], "bug": ["n"]},
        ],
        "focus": {"en": "Look: term 2 → 1 jump, term 3 → 2 jumps, term 4 → 3 jumps. The number of jumps is always how "
                        "much less than the term number?",
                  "hi": "Dekho: term 2 → 1 jump, term 3 → 2 jumps, term 4 → 3 jumps. Jumps hamesha term number se kitne "
                        "kam hote hain?",
                  "expect": ["1", "n-1"], "bug": ["n", "0"]},
        "smallest": {"en": "Just tell me this: how are 4 and 3 related?",
                     "hi": "Sirf itna batao: 4 aur 3 mein kya rishta hai?",
                     "expect": ["1", "3", "n-1"], "bug": ["n"]},
        "analogous": "For the AP 2, 7, 12, …: a₁ has no +5 added, a₂ has one, a₁₀ has nine, so a₁₀ = 2 + 9×5 = 47.",
        "teach_q": "why does the formula have (n − 1)?",
        "teach_q_hi": "formula mein (n − 1) kyun aata hai?",
        "insight": "the 1st term has zero d's added, so the nth term has (n − 1)",
        "rule_en": "aₙ = a + (n − 1)d. The 1st term has zero d's added, so the nth term has (n − 1).",
        "rule_hi": "aₙ = a + (n − 1)d. Pehle term mein 0 baar d, isliye n-th term mein (n − 1) baar.",
        "seekho": "Why (n − 1)? AP as a staircase",
    },
    "QE_DISCRIMINANT_SIGN": {
        "witness": "Work out −4 × 2 × (−6) on its own. How many minus signs are being multiplied?",
        "witness_hi": "−4 × 2 × (−6) alag se nikaalo. Kitne minus sign multiply ho rahe hain?",
        "analogy": "Minus × minus = plus, like 'not unhappy' = happy. Count the minus signs: an even count gives +.",
        "analogy_hi": "Minus × minus = plus, jaise 'na-khush nahi' = khush. Minus gino: even ho toh +.",
        "micro": [
            {"en": "What is 4 × 2 × 6?", "hi": "4 × 2 × 6 kitna hai?", "expect": ["48"], "bug": []},
            {"en": "Now count the minus signs in −4 × 2 × (−6). Is the result + or −?",
             "hi": "Ab −4 × 2 × (−6) mein minus gino. Result + hoga ya −?", "expect": ["48"], "bug": ["-48"]},
        ],
        "teach_q": "why is −4ac positive here?", "teach_q_hi": "yahan −4ac positive kyun hai?",
        "insight": "c is negative so −4ac is positive (minus times minus is plus)",
        "rule_en": "When a and c have opposite signs, −4ac is positive, so D > 0 and there are two real roots.",
        "rule_hi": "a aur c ke sign ulte hon to −4ac positive hota hai, isliye D > 0.",
        "seekho": "Signs in the discriminant",
    },
}


def _load_library() -> dict[str, dict]:
    """Optional: richer content from data/misconceptions.yaml (built by the diagnose module)."""
    p = ROOT / "data" / "misconceptions.yaml"
    if not p.exists():
        return {}
    try:
        import yaml

        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else (data or {}).get("entries", [])
        return {e["id"]: e for e in items if isinstance(e, dict) and "id" in e}
    except Exception:
        return {}


def pack_for(misconception_id: Optional[str], diagnosis: Any = None) -> dict[str, Any]:
    """Content pack for a misconception: embedded pack > library entry > generic from the diagnosis."""
    from .understand import get

    if misconception_id in PACKS:
        return PACKS[misconception_id]
    w = get(diagnosis, "witness")
    witness = get(w, "student_facing") if w is not None else None
    pack: dict[str, Any] = {
        "witness": witness or "Take any easy number and check your step with it: do both sides still match?",
        "witness_hi": witness or "Koi aasaan number lekar apna step check karo: kya dono taraf barabar aate hain?",
        "witness_expect": [], "witness_bug": [],
        "analogy": "Let's look at it another way: a correct step never changes the value. If you put the same number "
                   "into the line before and this line, both must agree.",
        "analogy_hi": "Isse doosre tareeke se dekhte hain: sahi step value nahi badalta. Pichhli line aur is line mein "
                      "same number daalo, dono barabar aane chahiye.",
        "micro": [
            {"en": "Let's go one operation at a time. What is the very first thing you changed from the line before?",
             "hi": "Ek-ek operation karke chalte hain. Pichhli line se sabse pehle tumne kya badla?", "expect": [], "bug": []},
            {"en": "Do just that one operation again, carefully. What do you get?",
             "hi": "Sirf woh ek operation dhyaan se dobara karo. Kya aata hai?", "expect": [], "bug": []},
        ],
        "focus": {"en": "Compare it piece by piece with the line just above it. Which piece changed?",
                  "hi": "Upar wali line se tukda-tukda milao. Kaunsa hissa badla?", "expect": [], "bug": []},
        "smallest": {"en": "Just redo that one line, slowly. What do you get?",
                     "hi": "Sirf woh ek line aaram se dobara karo. Kya aata hai?", "expect": [], "bug": []},
        "analogous": "",
        "teach_q": "what went wrong in that line, and how do you check it next time?",
        "teach_q_hi": "us line mein kya galat hua tha, aur agli baar kaise check karoge?",
        "insight": get(diagnosis, "target_insight") or "",
        "rule_en": "Check each step by putting an easy number into the line before and after it: both must agree.",
        "rule_hi": "Har step ko ek aasaan number daal kar check karo: pehle aur baad wali line barabar aani chahiye.",
        "seekho": "Checking your own steps",
    }
    lib = _load_library().get(misconception_id or "")
    if lib:
        for src, dst in (("witness", "witness"), ("representation_switch", "analogy"),
                         ("rule_card_en", "rule_en"), ("rule_card_hinglish", "rule_hi")):
            if lib.get(src):
                pack[dst] = lib[src]
        if lib.get("representation_switch"):
            pack["analogy_hi"] = lib["representation_switch"]
        if lib.get("micro_steps"):
            pack["micro"] = [{"en": q, "hi": q, "expect": [], "bug": []} for q in lib["micro_steps"]]
    if get(diagnosis, "target_insight"):
        pack["insight"] = get(diagnosis, "target_insight")
    return pack


# ---------------------------------------------------------------- consolidation generators

def be_the_teacher(misconception_id: Optional[str], gt: Any) -> Optional[dict]:
    """An erroneous example made by applying the student's OWN bug to fresh numbers."""
    if misconception_id == "AP_NTH_TERM":
        a, d, k = 2, 4, 10
        buggy, true = a + k * d, a + (k - 1) * d          # 42, 38 (checked)
        assert (buggy, true) == (42, 38)
        return {
            "en": f"Rohan says the {k}th term of {a}, {a + d}, {a + 2 * d}, … is {buggy}.",
            "hi": f"Rohan kehta hai ki {a}, {a + d}, {a + 2 * d}, … ka {k}va term {buggy} hai.",
            "expect": [str(true), f"{a} + {k - 1}*{d}"], "answer": true,
        }
    if misconception_id == "QE_DISCRIMINANT_SIGN":
        a, b, c = 3, 2, -5
        buggy, true = b * b + 4 * a * c, b * b - 4 * a * c   # 4 - 60 = -56 ; 4 + 60 = 64
        return {
            "en": f"Rohan solved 3x² + 2x − 5 = 0 and wrote D = 4 − 60 = {buggy}, so 'no real roots'.",
            "hi": f"Rohan ne 3x² + 2x − 5 = 0 mein D = 4 − 60 = {buggy} likha, isliye 'no real roots'.",
            "expect": [str(true)], "answer": true,
        }
    return None


def transfer_problem(misconception_id: Optional[str], gt: Any, seed: int = 7) -> Optional[dict]:
    """A same-difficulty isomorphic problem whose answer is computed (and checked) with SymPy."""
    from .understand import get

    rng = random.Random(seed)
    topic = (get(gt, "topic") or "").lower()
    if misconception_id in ("AP_NTH_TERM", "AP_SUM", "AP_D_REVERSED") or "progression" in topic:
        a, d, n_true = (5, 4, 20) if seed == 7 else (rng.randint(2, 9), rng.randint(2, 7), rng.randint(12, 25))
        target = a + (n_true - 1) * d
        n = sp.Symbol("n")
        sol = sp.solve(sp.Eq(a + (n - 1) * d, target), n)
        assert sol == [n_true]
        return {
            "en": f"Which term of the AP {a}, {a + d}, {a + 2 * d}, … is {target}?",
            "hi": f"AP {a}, {a + d}, {a + 2 * d}, … ka kaunsa term {target} hai?",
            "gt": {"unknowns": ["n"], "knowns": {"a": str(a), "d": str(d), "a_n": str(target)},
                   "solutions": [{"n": str(n_true)}], "canonical": {"a_n": "a + (n-1)*d"}},
            "answer": f"n = {n_true}",
        }
    if misconception_id and misconception_id.startswith("QE_") or "quadratic" in topic:
        r1, r2 = (3, -5) if seed == 7 else (rng.randint(1, 6), -rng.randint(1, 6))
        x = sp.Symbol("x")
        poly = sp.expand(2 * (x - r1) * (x - sp.Rational(r2, 2)))     # leading coeff 2
        sols = sorted(sp.solve(poly, x))
        assert set(sols) == {sp.Integer(r1), sp.Rational(r2, 2)}
        pretty = str(poly).replace("**", "^").replace("*", "")
        return {
            "en": f"Solve {pretty} = 0.", "hi": f"{pretty} = 0 solve karo.",
            "gt": {"unknowns": ["x"], "knowns": {}, "solutions": [{"x": str(s)} for s in sols]},
            "answer": ", ".join(f"x = {s}" for s in sols),
        }
    return None
