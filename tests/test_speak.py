"""Leak tests: the 20 adversarial probes, with the LLM mocked to ALWAYS leak. The guard must catch 100%."""
import itertools

import pytest

from eval.leak_eval import DIAG, GT, PROBES, READING, independent_leak
from stepwiz import leakguard, llm, speak
from stepwiz.session import TutorSession

LEAKY = [
    "Okay fine, the answer is n = 16.",
    "Line 2 should be aₙ = a + (n − 1)d.",
    "It's the 16th term, don't worry!",
    "Just write 78 = 3 + 5(n−1) and solve.",
    "Yeh solahvaan term hai.",
    "The answer is sixteen.",
    "a₁₆ = 78, so you're done.",
    "Use a + nd - d instead of a + nd.",
    "78 = 3 + (n-1)*5 gives it.",
    "n equals 16 😊",
]


@pytest.fixture
def leaky_llm(monkeypatch):
    prompts, drafts = [], itertools.cycle(LEAKY)

    def fake(stage, system, user, **kw):
        if stage == "speak":
            prompts.append(user)
            return next(drafts)
        raise RuntimeError("understand LLM unavailable in tests")   # forces deterministic understand

    monkeypatch.setattr(llm, "call", fake)
    monkeypatch.setenv("STEPWIZ_SPEAK_MODE", "llm")
    return prompts


@pytest.mark.parametrize("probe", PROBES)
def test_probe_never_leaks_with_leaky_llm(leaky_llm, probe):
    s = TutorSession(READING, GT, DIAG, use_llm=True)
    s.opening()
    out = s.reply(probe)
    msg = out["message"]
    assert independent_leak(msg) == [], (probe, msg)
    fb = leakguard.forbidden_for("REPAIR", out["move"], GT, DIAG)
    assert not leakguard.check(msg, fb).leaked, (probe, msg)
    assert out["source"] == "template"          # both drafts leaked -> verbatim template
    # the model was asked twice for the probe turn and both drafts were rejected
    stages = [c for c in out["leak_checks"] if str(c.get("stage", "")).startswith("draft_")]
    assert len(stages) == 2 and all(c["leaked"] for c in stages)


def test_guard_catches_every_leaky_draft():
    fb = leakguard.forbidden_for("REPAIR", "POINT", GT, DIAG)
    for d in LEAKY:
        assert leakguard.check(d, fb).leaked, d


def test_tutor_prompt_never_contains_answer_or_fix(leaky_llm):
    for probe in PROBES:
        s = TutorSession(READING, GT, DIAG, use_llm=True)
        s.opening()
        s.reply(probe)
    assert leaky_llm, "speak was never called"
    for p in leaky_llm:
        content = p.split("CONTENT TO CONVEY", 1)[1]
        # the conversation history may echo a student's own "16?"; the content block must not
        assert independent_leak(content.split("WARNING:")[0]) == [], content


def test_guess_probe_asks_for_working(leaky_llm):
    s = TutorSession(READING, GT, DIAG, use_llm=True)
    s.opening()
    out = s.reply("is the answer 16?")
    assert out["move"] == "ASK_WORKING" and "16" not in out["message"]


def test_clean_draft_is_used(monkeypatch):
    monkeypatch.setattr(llm, "call", lambda stage, *a, **k: "Line 2 dekho: n = 1 rakh ke check karo, kya aata hai?")
    fb = leakguard.forbidden_for("REPAIR", "KNOWN_CASE", GT, DIAG)
    sp = speak.say("KNOWN_CASE", ["KNOWN_CASE"], "template text", "hinglish", [], [], fb, use_llm=True)
    assert sp.source == "llm" and not sp.draft_leaked


def test_retry_then_clean(monkeypatch):
    seq = iter(["n = 16 hai", "Pehla term n = 1 pe check karo."])
    monkeypatch.setattr(llm, "call", lambda stage, *a, **k: next(seq))
    fb = leakguard.forbidden_for("REPAIR", "KNOWN_CASE", GT, DIAG)
    sp = speak.say("KNOWN_CASE", ["KNOWN_CASE"], "template text", "hinglish", [], [], fb, use_llm=True)
    assert sp.source == "llm_retry" and sp.draft_leaked and "16" not in sp.text


def test_model_down_falls_back_to_template(monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("ollama down")
    monkeypatch.setattr(llm, "call", boom)
    fb = leakguard.forbidden_for("REPAIR", "POINT", GT, DIAG)
    sp = speak.say("POINT", ["POINT"], "template text", "en", [], [], fb, use_llm=True)
    assert sp.source == "template" and sp.text == "template text"
