"""Shared contracts between LaalPen stages.

These Pydantic models are what the vision / reasoning models must return
(their JSON schema is sent to the model as a structured-output constraint).
Everything downstream (verify, diagnose, policy, speak, UI) builds on them.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

LineKind = Literal[
    "equation",      # has '=' and unknowns:     78 = 3 + 5n
    "expression",    # expression / '=' chain without unknown-solving:  = 7 + 76
    "formula",       # general rule stated:       a_n = a + (n-1)d,  D = b^2 - 4ac
    "given",         # value read off the question: a = 3, d = 5
    "statement",     # words / reasons:           D < 0 so no real roots
    "answer",        # final answer line:         n = 16,  x = 3 or x = -1/2
    "rough_work",    # side calculation in the margin
    "crossed_out",   # struck through by the student
]


class Uncertain(BaseModel):
    text: str = Field(description="the token exactly as you read it, e.g. '-5x'")
    alternatives: list[str] = Field(default_factory=list, description="other plausible readings, e.g. ['+5x']")
    why: str = Field(default="", description="short reason, e.g. 'sign smudged'")
    alt_sympy: list[str] = Field(
        default_factory=list,
        description="the WHOLE line re-written in SymPy syntax under each alternative reading (same order as alternatives)",
    )


class Line(BaseModel):
    n: int = Field(description="1-based line number, top to bottom (left column first)")
    raw: str = Field(description="verbatim transcription with unicode maths, errors kept exactly as written")
    latex: str = Field(default="", description="LaTeX of the line, faithful to what is written")
    sympy: list[str] = Field(
        default_factory=list,
        description="SymPy-syntax form(s) of the line; one item normally, two for a ± line; [] if not algebraic",
    )
    kind: LineKind
    box_2d: list[int] = Field(
        default_factory=list,
        description="bounding box of this line, [ymin, xmin, ymax, xmax] normalised to 0-1000",
    )
    uncertain: list[Uncertain] = Field(default_factory=list)
    legibility: Literal["clear", "partly_unclear", "unclear"] = "clear"


class Reading(BaseModel):
    question_text: str = Field(description="the question exactly as written/printed")
    question_latex: str = ""
    question_sympy: list[str] = Field(default_factory=list, description="the question's equation(s)/expression in SymPy syntax, if any")
    question_source: Literal["printed", "handwritten", "absent"] = "handwritten"
    question_box_2d: list[int] = Field(default_factory=list)
    lines: list[Line] = Field(default_factory=list)
    final_answer: Optional[str] = None
    scripts_seen: list[str] = Field(default_factory=list, description="e.g. ['latin', 'devanagari']")


class SolveOut(BaseModel):
    """Reference solution produced by the math reasoning model.

    All maths fields are SymPy-syntax strings using the STUDENT'S symbol names
    (subscripts with underscore: a_n, S_n). Python code turns them into GroundTruth.
    """

    topic: str = Field(description="NCERT Class 10 chapter name, e.g. 'Arithmetic Progressions'")
    chapter: Optional[int] = Field(default=None, description="NCERT Class 10 chapter number 1-14")
    goal: str = Field(description="what is asked, e.g. 'find n', 'find roots', 'prove identity', 'find S_20'")
    method: str = Field(default="", description="the method the student is using, e.g. 'nth term formula'")
    unknowns: list[str] = Field(default_factory=list, description="e.g. ['n']")
    knowns: dict[str, str] = Field(default_factory=dict, description="givens and derived values, e.g. {'a':'3','d':'5','a_n':'78'}")
    solutions: list[dict[str, str]] = Field(
        default_factory=list, description="each solution as {unknown: value}, e.g. [{'n':'16'}] or [{'x':'3/2'},{'x':'-2'}]"
    )
    intermediates: dict[str, str] = Field(default_factory=dict, description="named intermediate values, e.g. {'D':'49'}")
    canonical: dict[str, str] = Field(default_factory=dict, description="correct general formulas used, e.g. {'a_n':'a + (n-1)*d'}")
    known_cases: list[dict[str, str]] = Field(default_factory=list, description="small checkable cases, e.g. [{'n':'1','a_n':'3'}]")
    domain: dict[str, str] = Field(default_factory=dict, description="e.g. {'x':'positive'} when x is a length")
    start_expr: Optional[str] = Field(default=None, description="for identity proofs / simplification: the starting expression (LHS)")
    target_expr: Optional[str] = Field(default=None, description="for identity proofs: the RHS to reach")
    reference_steps: list[str] = Field(default_factory=list, description="correct solution steps in the student's own method (SymPy syntax or short text)")
    final_answer_text: str = Field(default="", description="human-readable final answer, e.g. 'n = 16 (16th term)'")
