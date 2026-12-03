"""Render synthetic "notebook photo" stand-ins for the eval pages S01-S12.

These are NOT real student photos. They are realistic stand-ins (handwriting fonts,
ruled paper, blue ink, per-glyph jitter, tilted lines, perspective, shadow, noise,
JPEG) so the pipeline can be tested before real photos exist. Real photos taken by
hand should go in eval/photos/ and are preferred for any reported numbers.

Line markup (one string per written line):
  x^2  x^{n-1}      superscript (single char, or braced group)
  a_n  a_{20}       subscript
  \\f{num}{den}      stacked fraction (num/den may contain ^ and _)
  leading "~~"      the line is struck through (crossed out)

Fonts: OFL handwriting fonts from github.com/google/fonts, downloaded to
data/datasets/fonts (see eval/results/datasets.md). Missing glyphs fall back to
Kalam (Devanagari, √, π), then Windows Segoe Print (θ), then Segoe UI Symbol (∴).

Usage:  .venv/Scripts/python.exe eval/make_pages.py
"""
from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONTS = ROOT / "data" / "datasets" / "fonts"
OUT = ROOT / "eval" / "samples" / "pages"
MANIFEST = ROOT / "eval" / "samples" / "manifest.json"

FALLBACKS = [FONTS / "Kalam-Regular.ttf", Path("C:/Windows/Fonts/segoepr.ttf"), Path("C:/Windows/Fonts/seguisym.ttf")]

# ------------------------------------------------------------------ page specs
# lines exactly as the student writes them. first_error_line counts attempt lines
# top-to-bottom, excluding the question and struck-out lines (same as plan/demo_and_eval.md).
PAGES = [
    dict(id="S01", font="PatrickHand-Regular.ttf",
         question="Q. Which term of the AP 3, 8, 13, 18, … is 78?",
         lines=["a = 3, d = 8 − 3 = 5", "a_n = a + nd", "78 = 3 + 5n", "5n = 75", "n = 15      Ans: 15th term"],
         first_error_line=2, root_cause_line=2, error_type="misconception", misconception_id="AP_NTH_TERM",
         expected_answer="n = 16", final_answer_correct=False, topic="Arithmetic Progressions"),
    dict(id="S02", font="Kalam-Regular.ttf",
         question="Q. Find the 20th term of the AP 7, 11, 15, …",
         lines=["माना a = 7, d = 11 − 7 = 4", "a_n = a + (n − 1)d", "a_{20} = 7 + (20 − 1) × 4", "= 7 + 76",
                "अतः a_{20} = 83"],
         first_error_line=None, root_cause_line=None, error_type="none", misconception_id=None,
         expected_answer="a_20 = 83", final_answer_correct=True, topic="Arithmetic Progressions"),
    dict(id="S03", font="Caveat.ttf",
         question="Q. Solve 2x^2 + x − 6 = 0 using the quadratic formula",
         lines=["a = 2, b = 1, c = −6", "D = b^2 − 4ac", "D = 1 − 4(2)(−6)", "D = 1 − 48 = −47",
                "D < 0, ∴ no real roots"],
         first_error_line=4, root_cause_line=4, error_type="slip", misconception_id="QE_DISCRIMINANT_SIGN",
         expected_answer="x = 3/2 or x = -2", final_answer_correct=False, topic="Quadratic Equations"),
    dict(id="S04", font="IndieFlower-Regular.ttf",
         question="Q. Solve by factorisation: 6x^2 − x − 2 = 0",
         lines=["6x^2 − x − 2 = 0", "6x^2 − 2x + x − 2 = 0", "2x(3x − 1) + 1(x − 2) = 0", "(2x + 1)(3x − 1) = 0",
                r"x = −\f{1}{2},  x = \f{1}{3}"],
         first_error_line=4, root_cause_line=2, error_type="procedural_bug", misconception_id="QE_SPLIT_USING_C",
         expected_answer="x = -1/2 or x = 2/3", final_answer_correct=False, topic="Quadratic Equations"),
    dict(id="S05", font="PatrickHand-Regular.ttf",
         question="Q. Solve x^2 − x − 12 = 0",
         lines=["x^2 − x − 12 = 0", "x^2 − 4x + 3x − 12 = 0", "~~x(x − 4) − 3(x − 4) = 0", "x(x − 4) + 3(x − 4) = 0",
                "(x − 4)(x + 3) = 0", "x = −4  or  x = 3"],
         first_error_line=5, root_cause_line=5, error_type="procedural_bug", misconception_id="QE_ZERO_PRODUCT_SIGN",
         expected_answer="x = 4 or x = -3", final_answer_correct=False, topic="Quadratic Equations"),
    dict(id="S06", font="Kalam-Regular.ttf",
         question="Q. Solve 2x^2 − 7x + 3 = 0 using the quadratic formula",
         lines=["a = 2, b = −7, c = 3", "D = (−7)^2 − 4(2)(3) = 49 − 24 = 25",
                r"x = \f{7 ± √25}{2 × 2} = \f{7 ± 5}{4}", r"x = 3  or  x = \f{1}{2}"],
         first_error_line=None, root_cause_line=None, error_type="none", misconception_id=None,
         expected_answer="x = 3 or x = 1/2", final_answer_correct=True, topic="Quadratic Equations"),
    dict(id="S07", font="ShadowsIntoLight.ttf", messy=True,
         question="Q. Solve by elimination: 2x + 3y = 12, 2x − y = 4",
         lines=["2x + 3y = 12  …(i)", "2x − y = 4  …(ii)", "(i) − (ii):  3y − y = 12 − 4", "2y = 8,  y = 4",
                "2x − 4 = 4,  x = 4"],
         first_error_line=3, root_cause_line=3, error_type="procedural_bug", misconception_id="LE_ELIM_SIGN",
         expected_answer="x = 3, y = 2", final_answer_correct=False, topic="Pair of Linear Equations"),
    dict(id="S08", font="Caveat.ttf",
         question=r"Q. Prove  \f{1 + tan^2A}{1 + cot^2A} = tan^2A",
         lines=[r"LHS = \f{1 + tan^2A}{1 + cot^2A}", r"= \f{sec A}{cosec A}", r"= \f{1/cos A}{1/sin A}",
                r"= \f{sin A}{cos A} = tan A", "= tan^2A = RHS"],
         first_error_line=2, root_cause_line=2, error_type="misconception", misconception_id="TRIG_FAKE_IDENTITY",
         expected_answer="identity holds (1 + tan^2 A = sec^2 A)", final_answer_correct=False, topic="Trigonometry",
         notes="line 5 is an invalid step that happens to be true"),
    dict(id="S09", font="IndieFlower-Regular.ttf",
         question="Q. Find the distance between (2, 3) and (5, 7)",
         lines=["d = (x_2 − x_1)^2 + (y_2 − y_1)^2", "= (5 − 2)^2 + (7 − 3)^2", "= 9 + 16", "= 25 units"],
         first_error_line=1, root_cause_line=1, error_type="procedural_bug", misconception_id="CG_DISTANCE",
         expected_answer="5 units", final_answer_correct=False, topic="Coordinate Geometry"),
    dict(id="S10", font="GochiHand-Regular.ttf",
         question="Q. Solve 3x + 5 = 2x − 7",
         lines=["3x + 5 = 2x − 7", "3x − 2x = −7 + 5", "x = −2"],
         first_error_line=2, root_cause_line=2, error_type="procedural_bug", misconception_id="ALG_TRANSPOSE_SIGN",
         expected_answer="x = -12", final_answer_correct=False, topic="Linear Equations"),
    dict(id="S11", font="Kalam-Regular.ttf",
         question="Q. Find the roots of x^2 − 7x + 12 = 0",
         lines=["x^2 − 7x + 12 = 0", "(x + 3)(x + 4) = 0", "x = 3  or  x = 4"],
         first_error_line=2, root_cause_line=2, error_type="procedural_bug", misconception_id="QE_FACTOR_SIGN",
         expected_answer="x = 3 or x = 4", final_answer_correct=True, topic="Quadratic Equations",
         notes="right answer, wrong reasoning: L2 and L3 are both invalid and cancel"),
    dict(id="S12", font="ArchitectsDaughter-Regular.ttf",
         question="Q. Solve x^2 − 5x + 6 = 0",
         lines=["x^2 + 5x + 6 = 0", "x^2 + 2x + 3x + 6 = 0", "x(x + 2) + 3(x + 2) = 0", "(x + 2)(x + 3) = 0",
                "x = −2,  x = −3"],
         first_error_line=1, root_cause_line=1, error_type="copy", misconception_id="COPY",
         expected_answer="x = 2 or x = 3", final_answer_correct=False, topic="Quadratic Equations"),
]

# ------------------------------------------------------------------ markup


@dataclass
class Tok:
    kind: str          # "t" text | "sup" | "sub" | "frac"
    text: str = ""
    num: list | None = None
    den: list | None = None


def _group(s: str, i: int) -> tuple[str, int]:
    if i < len(s) and s[i] == "{":
        depth, j = 1, i + 1
        while j < len(s) and depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            j += 1
        return s[i + 1:j - 1], j
    return (s[i], i + 1) if i < len(s) else ("", i)


def parse(s: str) -> list[Tok]:
    out, i, buf = [], 0, ""
    while i < len(s):
        if s.startswith("\\f", i):
            if buf:
                out.append(Tok("t", buf)); buf = ""
            num, i = _group(s, i + 2)
            den, i = _group(s, i)
            out.append(Tok("frac", num=parse(num), den=parse(den)))
        elif s[i] in "^_":
            if buf:
                out.append(Tok("t", buf)); buf = ""
            g, i2 = _group(s, i + 1)
            out.append(Tok("sup" if s[i] == "^" else "sub", g))
            i = i2
        else:
            buf += s[i]; i += 1
    if buf:
        out.append(Tok("t", buf))
    return out


SUP = str.maketrans("0123456789+-−n()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻ⁿ⁽⁾")
SUB = str.maketrans("0123456789+-−n()", "₀₁₂₃₄₅₆₇₈₉₊₋₋ₙ₍₎")


def to_unicode(s: str) -> str:
    """Ground-truth text for a markup line (what a perfect transcriber would output)."""
    def tok(t: Tok) -> str:
        if t.kind == "t":
            return t.text
        if t.kind == "sup":
            return t.text.translate(SUP) if all(c in "0123456789+-−n()" for c in t.text) else "^(" + t.text + ")"
        if t.kind == "sub":
            return t.text.translate(SUB) if all(c in "0123456789+-−n()" for c in t.text) else "_" + t.text
        num = "".join(tok(x) for x in t.num)
        den = "".join(tok(x) for x in t.den)
        wrap = lambda z: z if re.fullmatch(r"[\w√.]+", z) else "(" + z + ")"
        return wrap(num) + "/" + wrap(den)
    return "".join(tok(t) for t in parse(s.lstrip("~")))


# ------------------------------------------------------------------ rendering

class FontSet:
    def __init__(self, primary: Path, size: int):
        self.paths = [primary] + [p for p in FALLBACKS if p.exists() and p != primary]
        self.cmaps = [set(TTFont(str(p), fontNumber=0).getBestCmap()) for p in self.paths]
        self.cache: dict[tuple[int, int], ImageFont.FreeTypeFont] = {}
        self.size = size

    def font_for(self, ch: str, size: int) -> ImageFont.FreeTypeFont:
        idx = next((k for k, cm in enumerate(self.cmaps) if ord(ch) in cm), 0)
        key = (idx, size)
        if key not in self.cache:
            self.cache[key] = ImageFont.truetype(str(self.paths[idx]), size)
        return self.cache[key]


def render_tokens(draw, fs: FontSet, toks: list[Tok], x: float, base: float, size: int, ink, rng, jitter: float):
    """Draw tokens with baseline at `base`; return the new x."""
    for t in toks:
        if t.kind == "frac":
            small = int(size * 0.78)
            # measure
            wn = measure(fs, t.num, small)
            wd = measure(fs, t.den, small)
            w = max(wn, wd) + size * 0.2
            xn = x + (w - wn) / 2
            xd = x + (w - wd) / 2
            render_tokens(draw, fs, t.num, xn, base - size * 0.42, small, ink, rng, jitter)
            render_tokens(draw, fs, t.den, xd, base + size * 0.55, small, ink, rng, jitter)
            y = base - size * 0.28 + rng.uniform(-1.5, 1.5)
            draw.line([(x + rng.uniform(0, 3), y), (x + w - rng.uniform(0, 3), y + rng.uniform(-2, 2))],
                      fill=ink, width=max(2, size // 18))
            x += w + size * 0.12
            continue
        if t.kind in ("sup", "sub"):
            s = int(size * 0.6)
            dy = -size * 0.42 if t.kind == "sup" else size * 0.2
            x = render_text(draw, fs, t.text, x, base + dy, s, ink, rng, jitter) + size * 0.05
            continue
        x = render_text(draw, fs, t.text, x, base, size, ink, rng, jitter)
    return x


def render_text(draw, fs: FontSet, text: str, x: float, base: float, size: int, ink, rng, jitter: float) -> float:
    for ch in text:
        if ch == " ":
            x += size * rng.uniform(0.26, 0.36)
            continue
        sz = max(8, int(size * rng.uniform(1 - 0.06 * jitter, 1 + 0.06 * jitter)))
        f = fs.font_for(ch, sz)
        dy = rng.uniform(-2.2, 2.2) * jitter
        draw.text((x, base + dy), ch, font=f, fill=ink, anchor="ls")
        x += f.getlength(ch) * rng.uniform(0.95, 1.08) + rng.uniform(-0.5, 1.5) * jitter
    return x


def measure(fs: FontSet, toks: list[Tok], size: int) -> float:
    img = Image.new("L", (3000, 400))
    d = ImageDraw.Draw(img)
    return render_tokens(d, fs, toks, 0, 200, size, 255, random.Random(0), 0.0)


def ruled_page(w: int, h: int, gap: int, top: int, rng) -> Image.Image:
    base = np.full((h, w, 3), (246, 244, 236), np.float32)
    base += rng.normal(0, 2.0, (h, w, 1)).astype(np.float32)  # paper grain
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for y in range(top, h - 40, gap):
        d.line([(0, y), (w, y)], fill=(150, 185, 215), width=2)
    d.line([(int(w * 0.11), 0), (int(w * 0.11), h)], fill=(220, 120, 120), width=2)
    return img


def render_page(spec: dict, seed: int, variant: str = "") -> tuple[Image.Image, list[list[int]], dict]:
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    W, H, gap, top = 1240, 1754, 74, 150
    page = ruled_page(W, H, gap, top, nrng)
    messy = spec.get("messy", False)
    jitter = 2.0 if messy else 1.0
    size = 52 if not messy else 50
    fs = FontSet(FONTS / spec["font"], size)
    ink = (28, 48, 140) if rng.random() < 0.75 else (25, 25, 35)

    all_lines = [("q", spec["question"])] + [("l", s) for s in spec["lines"]]
    boxes = []  # page-space [x0, y0, x1, y1] for each line incl. question
    row = 1
    for kind, text in all_lines:
        struck = text.startswith("~~")
        toks = parse(text.lstrip("~"))
        has_frac = any(t.kind == "frac" for t in toks)
        if has_frac:
            row += 1  # fractions take two ruled rows
        base_y = top + gap * row - 12
        x0 = int(W * 0.13) + (0 if kind == "q" else rng.randint(10, 40))
        lsize = size
        while lsize > 26 and x0 + measure(fs, toks, lsize) * 1.06 > W - 40:  # students write smaller near the edge
            lsize -= 2
        layer = Image.new("RGBA", (W, gap * 3), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        lb = gap * 2  # local baseline
        x_end = render_tokens(ld, fs, toks, x0, lb, lsize, ink + (235,), rng, jitter)
        if struck:
            for k in range(2):
                yy = lb - size * 0.3 + rng.uniform(-4, 4)
                ld.line([(x0 - 8, yy + k * 6), (x_end + 8, yy - 3 + k * 6)], fill=ink + (230,), width=4)
        angle = rng.uniform(-1.2, 1.2) * (2.2 if messy else 1)
        layer = layer.rotate(angle, resample=Image.BICUBIC, center=(x0, lb))
        page.paste(layer, (0, base_y - lb), layer)
        top_px = base_y - size - (size * 0.75 if has_frac else 0)
        bot_px = base_y + size * 0.35 + (size * 0.75 if has_frac else 0)
        boxes.append([x0 - 6, int(top_px), int(x_end) + 6, int(bot_px)])
        row += 2 if has_frac else 1  # a fraction's denominator occupies the next ruled row

    img = np.array(page)
    # lighting: soft shadow gradient (phone held at an angle)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dim = 0.55 if variant == "dim" else 1.0
    light = 1.0 - 0.22 * (xx / W) * rng.uniform(0.4, 1.0) - 0.12 * (yy / H)
    cx, cy = rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H
    light -= 0.10 * np.exp(-(((xx - cx) / (W * 0.35)) ** 2 + ((yy - cy) / (H * 0.25)) ** 2))
    img = np.clip(img.astype(np.float32) * (light * dim)[..., None], 0, 255)

    # perspective warp onto a darker "table" background
    m = 70
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    jit = lambda: rng.uniform(-m, m) * (1.6 if variant == "tilt" else 1.0)
    dst = np.float32([[m + jit(), m + jit()], [W + m + jit(), m + jit()], [W + m + jit(), H + m + jit()],
                      [m + jit(), H + m + jit()]])
    OW, OH = W + 2 * m, H + 2 * m
    Mx = cv2.getPerspectiveTransform(src, dst)
    if variant == "tilt":  # ~15 deg in-plane rotation of the phone
        R = cv2.getRotationMatrix2D((OW / 2, OH / 2), 15, 0.86)
        Mx = np.vstack([R, [0, 0, 1]]) @ Mx
    table = np.full((OH, OW, 3), (92, 74, 60), np.float32) * dim
    warped = cv2.warpPerspective(img, Mx, (OW, OH), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.ones((H, W), np.float32), Mx, (OW, OH))
    out = warped * mask[..., None] + table * (1 - mask[..., None])
    out += nrng.normal(0, 4.0 if variant != "dim" else 7.0, out.shape)  # sensor noise
    out = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))

    # transform boxes -> normalised [ymin, xmin, ymax, xmax] 0-1000 (axis-aligned hull)
    norm = []
    for x0, y0, x1, y1 in boxes:
        pts = np.float32([[[x0, y0]], [[x1, y0]], [[x1, y1]], [[x0, y1]]])
        q = cv2.perspectiveTransform(pts, Mx).reshape(-1, 2)
        xs, ys = q[:, 0], q[:, 1]
        norm.append([int(1000 * ys.min() / OH), int(1000 * xs.min() / OW),
                     int(1000 * ys.max() / OH), int(1000 * xs.max() / OW)])
    return out, norm, {"font": spec["font"], "variant": variant or "normal", "seed": seed}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    jobs = [(s, "") for s in PAGES] + [(PAGES[0], "tilt"), (PAGES[0], "dim")]
    for k, (spec, variant) in enumerate(jobs):
        img, boxes, meta = render_page(spec, seed=100 + k, variant=variant)
        pid = spec["id"] + (f"_{variant}" if variant else "")
        path = OUT / f"{pid}.jpg"
        img.save(path, "JPEG", quality=85, optimize=True)
        kept = [ln for ln in spec["lines"] if not ln.startswith("~~")]
        struck = [to_unicode(ln) for ln in spec["lines"] if ln.startswith("~~")]
        entries.append({
            "id": pid,
            "file": path.relative_to(ROOT).as_posix(),
            "source": "synthetic (eval/make_pages.py); replace/augment with real photos in eval/photos/",
            "kind": "page",
            "synthetic": True,
            "topic": spec["topic"],
            "question": to_unicode(spec["question"]).removeprefix("Q. ").strip(),
            "gt_lines": [to_unicode(ln) for ln in kept],
            "gt_struck_out": struck,
            "gt_latex": None,
            "line_boxes": {"question": boxes[0], "all_written_rows": boxes[1:]},
            "has_error": spec["first_error_line"] is not None,
            "first_error_line": spec["first_error_line"],
            "root_cause_line": spec["root_cause_line"],
            "error_type": spec["error_type"],
            "misconception_id": spec["misconception_id"],
            "expected_answer": spec["expected_answer"],
            "final_answer_correct": spec["final_answer_correct"],
            "render": meta,
            "notes": ("SYNTHETIC handwriting-font render, not a real photo. Line numbers exclude the question and "
                      "struck-out lines. " + spec.get("notes", "")).strip(),
        })
        print(pid, path.name)
    old = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else []
    keep = [e for e in old if not e.get("synthetic")]
    MANIFEST.write_text(json.dumps(entries + keep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"manifest: {len(entries)} synthetic + {len(keep)} real")


if __name__ == "__main__":
    main()
