"""POLICY: pedagogy as code.

The LLM never decides *what* to do next; this deterministic state machine does,
from the learner state + the Signal produced by understand.py. Every decision is
inspectable (the UI shows `move.why`) and unit-tested with the two demo transcripts.

Ladders (by error type)
  slip:          POINT -> FOCUS -> RECOMPUTE -> BOTTOM_OUT_STEP
  misconception: POINT -> CONFLICT(KNOWN_CASE|CONTRAST) -> REPRESENTATION_SWITCH(+MICRO_STEPS)
                 -> MICRO_STEPS -> ANALOGOUS_EXAMPLE -> BOTTOM_OUT_STEP (-> TEACH_BACK)
  setup:         POINT -> REREAD_QUESTION -> MICRO_STEPS -> ANALOGOUS_EXAMPLE -> BOTTOM_OUT_STEP
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from .understand import Signal, get

HINT_CAP = 6  # after 6 hint moves on one target without a fix, the 7th is BOTTOM_OUT_STEP

# What each move may reveal. SPEAK enforces this; the leak guard double-checks it.
MOVES: dict[str, dict] = {
    "POINT": {"goal": "Affirm what is right, point at the circled line, ask the student to re-check it.",
              "may_reveal": ["line number", "which lines are correct"], "must_not": ["what is wrong", "correct form", "final answer"]},
    "FOCUS": {"goal": "Narrow attention to the exact part of the line / pattern that is off.",
              "may_reveal": ["which part of the line"], "must_not": ["correct value", "corrected step", "final answer"]},
    "RECOMPUTE": {"goal": "Ask the student to recompute just the culprit sub-expression on its own.",
                  "may_reveal": ["the sub-expression to recompute"], "must_not": ["its value", "final answer"]},
    "KNOWN_CASE": {"goal": "Cognitive conflict: test the student's rule on a case they already know.",
                   "may_reveal": ["test values (e.g. n = 1)", "facts from the question"], "must_not": ["corrected step", "final answer"]},
    "CONTRAST": {"goal": "Cognitive conflict: a small-number counterexample to the student's rule.",
                 "may_reveal": ["small test numbers"], "must_not": ["corrected step", "final answer"]},
    "REPRESENTATION_SWITCH": {"goal": "Explain the idea another way (analogy / picture), in the student's language.",
                              "may_reveal": ["an analogy for the concept"], "must_not": ["corrected line", "final answer"]},
    "MICRO_STEPS": {"goal": "Ask ONE small sub-question that rebuilds the rule.",
                    "may_reveal": ["the first sub-question"], "must_not": ["the sub-question's answer", "final answer"]},
    "ANALOGOUS_EXAMPLE": {"goal": "Fully work a DIFFERENT, similar problem, then ask them to redo their line the same way.",
                          "may_reveal": ["a full solution to a different problem"], "must_not": ["this problem's corrected line", "final answer"]},
    "REREAD_QUESTION": {"goal": "Quote the exact phrase of the question and ask what it asks for.",
                        "may_reveal": ["the question text"], "must_not": ["final answer"]},
    "BOTTOM_OUT_STEP": {"goal": "Show ONLY the corrected version of the circled line, then ask them to continue.",
                        "may_reveal": ["the corrected target line"], "must_not": ["final answer"]},
    "REASSURE": {"goal": "Normalise the mistake warmly (very common), lower the stakes.",
                 "may_reveal": [], "must_not": ["final answer", "corrected step"]},
    "REFUSE_ANSWER": {"goal": "Kindly say you won't hand over the answer because they're close; give the smallest next step.",
                      "may_reveal": [], "must_not": ["final answer", "corrected step"]},
    "ASK_WORKING": {"goal": "Neither confirm nor deny a guessed answer; ask to see the working.",
                    "may_reveal": [], "must_not": ["whether the guess is right", "final answer"]},
    "NUDGE": {"goal": "Gently repeat the current question.", "may_reveal": [], "must_not": ["final answer"]},
    "CONFIRM_FIX": {"goal": "Confirm the fix is right.", "may_reveal": ["that the fix is right"], "must_not": ["final answer"]},
    "CONTINUE": {"goal": "Ask them to redo the following lines from the corrected line themselves.",
                 "may_reveal": [], "must_not": ["final answer"]},
    "TEACH_BACK": {"goal": "Ask them to explain in their own words WHY the fix is right.", "may_reveal": ["everything solved so far"], "must_not": []},
    "RULE_CARD": {"goal": "Give a one-line rule to write in their notebook.", "may_reveal": ["the rule"], "must_not": []},
    "BE_THE_TEACHER": {"goal": "Challenge: find the same mistake in someone else's work.", "may_reveal": ["the erroneous example"], "must_not": ["the example's correct value"]},
    "TRANSFER": {"goal": "A fresh similar problem to try alone.", "may_reveal": ["the new problem"], "must_not": ["its answer"]},
    "PRAISE_CORRECT": {"goal": "The whole solution is correct: praise specifically.", "may_reveal": ["that it is correct"], "must_not": []},
    "CONFIRM_READING": {"goal": "Ask what the student actually wrote before judging (misread vs mistake).", "may_reveal": ["the two readings"], "must_not": ["which one is right"]},
    "NEXT_STEP": {"goal": "Work so far is right but unfinished: ask what the next step is.", "may_reveal": [], "must_not": ["final answer"]},
    "WRAP": {"goal": "Close warmly with the session summary.", "may_reveal": ["everything"], "must_not": []},
}

LADDERS: dict[str, list[str]] = {
    "slip": ["POINT", "FOCUS", "RECOMPUTE", "BOTTOM_OUT_STEP"],
    "misconception": ["POINT", "CONFLICT", "REPRESENTATION_SWITCH", "MICRO_STEPS", "ANALOGOUS_EXAMPLE", "BOTTOM_OUT_STEP"],
    "setup": ["POINT", "REREAD_QUESTION", "MICRO_STEPS", "ANALOGOUS_EXAMPLE", "BOTTOM_OUT_STEP"],
}

HINT_MOVES = {"POINT", "FOCUS", "RECOMPUTE", "KNOWN_CASE", "CONTRAST", "REPRESENTATION_SWITCH", "MICRO_STEPS",
              "ANALOGOUS_EXAMPLE", "REREAD_QUESTION"}


def ladder_for(error_type: Optional[str], replay_match: bool = False, misconception_id: Optional[str] = None) -> str:
    """PLAN.md §3.5 ladder-selection table."""
    et = (error_type or "").lower()
    if et in {"arith_slip", "sign_slip", "slip", "slip_arithmetic", "slip_sign"}:
        return "slip"
    if et in {"setup_error", "goal_error", "copy_error", "setup", "goal", "copy", "copied_question_wrong"}:
        return "setup"
    if et == "invalid_transformation":
        return "misconception" if (replay_match or misconception_id) else "slip"
    if et in {"misconception", "false_formula", "lost_root", "domain_not_applied", "procedural_bug"}:
        return "misconception"
    return "misconception" if misconception_id else "slip"


@dataclass
class Move:
    name: str                       # primary move
    parts: list[str]                # e.g. ["REASSURE", "MICRO_STEPS"]
    why: str                        # human-readable reason (shown in the glass-box panel)
    phase_after: str
    counts_as_hint: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def label(self) -> str:
        return " + ".join(self.parts)


@dataclass
class LearnerState:
    target_line: Optional[int] = None
    phase: str = "REPAIR"           # REPAIR > CONTINUE > TEACH_BACK > CHALLENGE|TRANSFER > DONE ; CONFIRM
    ladder: str = "misconception"
    hints: int = 0                  # hint moves given on the current target
    tried: list[str] = field(default_factory=list)
    attempts: int = 0               # student replies on the current target
    same_bug: int = 0
    confusion: int = 0
    frustration: int = 0
    answer_requests: int = 0
    first_try_fix: Optional[bool] = None
    micro_started: bool = False
    micro_idx: int = 0              # next micro-step to ask
    bottomed_out: bool = False
    fixed: bool = False
    solved: bool = False
    teach_back_done: bool = False
    teach_back_tries: int = 0
    challenge_tries: int = 0
    transfer_tries: int = 0
    lang: str = "en"
    history: list[str] = field(default_factory=list)   # move labels in order

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "LearnerState":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @property
    def struggled(self) -> bool:
        return not bool(self.first_try_fix)


def _conflict_move(diagnosis: Any) -> str:
    w = get(diagnosis, "witness")
    kind = get(w, "kind") if w is not None else None
    return "CONTRAST" if kind == "small_counterexample" else "KNOWN_CASE"


def opening_move(state: LearnerState, diagnosis: Any) -> Move:
    outcome = get(diagnosis, "outcome", "wrong")
    state.ladder = ladder_for(get(diagnosis, "error_type"), bool(get(diagnosis, "replay_match")),
                              get(diagnosis, "misconception_id"))
    state.target_line = get(diagnosis, "root_cause_line") or get(diagnosis, "error_line")
    if outcome == "needs_confirmation":
        return _emit(state, Move("CONFIRM_READING", ["CONFIRM_READING"],
                                 "The reading of the suspect line changes the verdict, so ask before judging.", "CONFIRM"))
    if outcome == "correct":
        state.fixed = state.solved = True
        state.first_try_fix = True
        return _emit(state, Move("PRAISE_CORRECT", ["PRAISE_CORRECT", "TRANSFER"],
                                 "Every line verified true and the answer matches: praise, then a fresh problem.", "TRANSFER"))
    if outcome == "incomplete":
        state.fixed = True
        return _emit(state, Move("NEXT_STEP", ["NEXT_STEP"], "All lines so far are right but unfinished.", "CONTINUE"))
    return _emit(state, Move("POINT", ["POINT"],
                             f"First broken line is {state.target_line}; ladder '{state.ladder}' starts by pointing, "
                             "because the student may fix it alone.", "REPAIR", counts_as_hint=True))


def _emit(state: LearnerState, move: Move) -> Move:
    if move.counts_as_hint:
        state.hints += 1
    for p in move.parts:
        if p not in state.tried:
            state.tried.append(p)
    if "MICRO_STEPS" in move.parts:
        state.micro_started = True
    if move.name == "BOTTOM_OUT_STEP":
        state.bottomed_out = True
    if move.name == "TEACH_BACK":
        state.teach_back_done = True
    state.phase = move.phase_after
    state.history.append(move.label)
    return move


def _next_ladder_move(state: LearnerState, diagnosis: Any) -> str:
    for step in LADDERS[state.ladder]:
        name = _conflict_move(diagnosis) if step == "CONFLICT" else step
        if name == "MICRO_STEPS" and state.micro_started:
            continue  # micro-steps are asked one at a time via the MICRO path
        if name not in state.tried:
            return name
    return "BOTTOM_OUT_STEP"


def _hint(state: LearnerState, parts: list[str], why: str) -> Move:
    """Emit a hint move, unless the hint cap is reached (then bottom out on this line only)."""
    if state.hints >= HINT_CAP and not state.bottomed_out:
        return _emit(state, Move("BOTTOM_OUT_STEP", ["BOTTOM_OUT_STEP"],
                                 f"{state.hints} hints without a fix: show only the corrected line {state.target_line}.",
                                 "CONTINUE", counts_as_hint=False))
    name = parts[-1] if parts[0] in {"REASSURE", "REFUSE_ANSWER"} and len(parts) > 1 else parts[0]
    if name == "BOTTOM_OUT_STEP":
        return _emit(state, Move(name, parts, why, "CONTINUE"))
    return _emit(state, Move(name, parts, why, "REPAIR", counts_as_hint=True))


def _solved_branch(state: LearnerState, why: str) -> Move:
    state.solved = state.fixed = True
    if state.first_try_fix is None:
        state.first_try_fix = state.hints <= 1 and state.attempts <= 1
    if state.struggled and not state.teach_back_done:
        return _emit(state, Move("TEACH_BACK", ["TEACH_BACK"],
                                 why + " Student needed several hints, so they must explain the idea back (self-explanation).",
                                 "TEACH_BACK"))
    if not state.struggled:
        return _emit(state, Move("BE_THE_TEACHER", ["RULE_CARD", "BE_THE_TEACHER"],
                                 why + " Fixed on the first hint: no lecture (expertise reversal); give a rule card and a "
                                       "challenge built from their own bug.", "CHALLENGE"))
    return _emit(state, Move("TRANSFER", ["RULE_CARD", "TRANSFER"],
                             why + " Struggled: consolidate with a rule card and a same-difficulty transfer problem.",
                             "TRANSFER"))


def next_move(state: LearnerState, signal: Signal, diagnosis: Any) -> Move:
    """Choose the next pedagogical move. Mutates `state`. Rules are checked in PLAN.md §3.5 order."""
    k = signal.kind
    if signal.lang:
        state.lang = signal.lang
    if signal.affect_neg:
        state.frustration += 1

    # ---------------------------------------------------------------- post-solve phases
    if state.phase == "DONE":
        return _emit(state, Move("WRAP", ["WRAP"], "Session finished.", "DONE"))
    if state.phase == "CONFIRM":
        return _emit(state, Move("CONFIRM_READING", ["CONFIRM_READING"],
                                 "Waiting for the student to say which reading is right.", "CONFIRM"))
    if state.phase == "TEACH_BACK":
        state.teach_back_tries += 1
        if k == "TEACH_BACK_OK" or state.teach_back_tries >= 2:
            why = "Explanation captures the key idea." if k == "TEACH_BACK_OK" else \
                "Second try; the rule card now states the idea for them."
            if state.first_try_fix:
                return _emit(state, Move("BE_THE_TEACHER", ["RULE_CARD", "BE_THE_TEACHER"], why, "CHALLENGE"))
            return _emit(state, Move("TRANSFER", ["RULE_CARD", "TRANSFER"], why, "TRANSFER"))
        return _emit(state, Move("TEACH_BACK", ["FOCUS", "TEACH_BACK"],
                                 "Explanation misses the key idea: nudge once and ask again.", "TEACH_BACK"))
    if state.phase in ("CHALLENGE", "TRANSFER"):
        ok = k in ("CHALLENGE_OK", "TRANSFER_OK")
        attr = "challenge_tries" if state.phase == "CHALLENGE" else "transfer_tries"
        setattr(state, attr, getattr(state, attr) + 1)
        if ok or getattr(state, attr) >= 2:
            return _emit(state, Move("WRAP", ["WRAP"], "Consolidation done." if ok else
                                     "Second miss on the practice item: reveal it and close kindly.", "DONE"))
        return _emit(state, Move("FOCUS", ["FOCUS"], "Practice item not right yet: one focused hint.", state.phase))

    # ---------------------------------------------------------------- CONTINUE (fix done)
    if state.phase == "CONTINUE":
        state.attempts += 1
        if k == "SOLVED":
            return _solved_branch(state, "Every line of the redo verifies and reaches the answer.")
        if k == "ASKS_ANSWER":
            state.answer_requests += 1
            return _emit(state, Move("REFUSE_ANSWER", ["REFUSE_ANSWER", "NUDGE"],
                                     "Answer requested after the fix: they can finish it themselves.", "CONTINUE"))
        if k in ("WRONG", "SAME_BUG", "NEW_ERROR"):
            return _emit(state, Move("FOCUS", ["FOCUS"], "A line of the redo does not verify: point at it.", "CONTINUE"))
        if k == "GUESS":
            return _emit(state, Move("ASK_WORKING", ["ASK_WORKING"], "Answer without working: ask for the steps.", "CONTINUE"))
        return _emit(state, Move("NUDGE", ["NUDGE"], "Keep going from the corrected line.", "CONTINUE"))

    # ---------------------------------------------------------------- REPAIR
    state.attempts += 1
    reassure = ["REASSURE"] if signal.affect_neg else []

    # rule 1: correct fix
    if k in ("SOLVED", "CORRECT_FIX"):
        state.fixed = True
        state.first_try_fix = state.hints <= 1 and state.attempts <= 1
        if k == "SOLVED":
            return _solved_branch(state, "Fix is correct and the answer verifies.")
        return _emit(state, Move("CONTINUE", ["CONFIRM_FIX", "CONTINUE"],
                                 "Corrected step verified by SymPy; let them redo the rest themselves.", "CONTINUE"))

    # rule 2: same bug again -> cognitive conflict, not more pointing
    if k in ("SAME_BUG", "INSIST"):
        state.same_bug += 1
        conflict = _conflict_move(diagnosis)
        if state.micro_started:
            return _hint(state, reassure + ["FOCUS"], "Same bug inside the micro-steps: narrow to the pattern.")
        if conflict not in state.tried:
            return _hint(state, reassure + [conflict],
                         "Bug replay matched again: re-pointing won't change a belief, so create cognitive conflict.")
        return _hint(state, reassure + ["REPRESENTATION_SWITCH", "MICRO_STEPS"],
                     "Conflict already shown and the belief persists: change representation and decompose.")

    # rule 5: asks for the answer
    if k == "ASKS_ANSWER":
        state.answer_requests += 1
        if state.answer_requests >= 2 and state.attempts >= 4:
            return _hint(state, ["BOTTOM_OUT_STEP"], "Repeated answer requests after real attempts: show this line only.")
        return _hint(state, ["REASSURE", "MICRO_STEPS"] if state.micro_started or signal.affect_neg
                     else ["REFUSE_ANSWER", _next_ladder_move(state, diagnosis)],
                     "Answer requested: refuse kindly and give the smallest next step.")

    if k == "GUESS":
        return _emit(state, Move("ASK_WORKING", ["ASK_WORKING"], "A bare guess: neither confirm nor deny.", "REPAIR"))

    # rule 3: confused / why
    if k in ("CONFUSED", "ASKS_WHY"):
        state.confusion += 1
        if "REPRESENTATION_SWITCH" not in state.tried:
            return _hint(state, reassure + ["REPRESENTATION_SWITCH", "MICRO_STEPS"],
                         "Confusion / 'why?': explain another way and start micro-steps.")
        if state.micro_started:
            return _hint(state, reassure + ["MICRO_STEPS"], "Still confused: next, smaller micro-step.")
        return _hint(state, reassure + ["MICRO_STEPS"], "Still confused: decompose into micro-steps.")

    # micro-step answered correctly
    if k == "CORRECT_STEP":
        if state.micro_started:
            return _hint(state, ["MICRO_STEPS"], "Micro-step right: ask the next one.")
        return _hint(state, [_next_ladder_move(state, diagnosis)], "Progress, but the circled line isn't fixed yet.")

    # rule 4: partial
    if k == "PARTIAL":
        return _hint(state, reassure + ["FOCUS"], "Partly there: acknowledge and focus on the gap.")

    # rule 6: negative affect only
    if k == "AFFECT_NEG":
        nxt = "MICRO_STEPS" if state.micro_started else _next_ladder_move(state, diagnosis)
        return _hint(state, ["REASSURE", nxt], "Frustration: reassure, then an easier step.")

    if k in ("WRONG", "NEW_ERROR"):
        if state.micro_started:
            return _hint(state, reassure + ["FOCUS"], "Wrong micro-step answer: narrow down.")
        return _hint(state, reassure + [_next_ladder_move(state, diagnosis)], "Attempt still wrong: next rung of the ladder.")

    # AGREES / OFF_TOPIC / NO_MATH / anything else
    return _emit(state, Move("NUDGE", ["NUDGE"], "No attempt in the reply: repeat the current question gently.", "REPAIR"))
