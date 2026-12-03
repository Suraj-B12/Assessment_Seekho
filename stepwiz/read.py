"""StepWiz READ stage: notebook photo -> validated `schemas.Reading`.

Strategy (multi-pass, because handwriting OCR fails in many small ways):
  1. Preprocess: EXIF transpose + resize so the model's coordinate space is known.
  2. Page read: the VLM transcribes the question + every line verbatim, with boxes (prompts/read_page.md).
  3. Box repair: model boxes are compared against a deterministic OpenCV line segmentation.
     The box *format* (yx/xy, 0-1000/pixels) is picked by best agreement. If the model boxes are unusable,
     segmentation boxes are assigned by reading order.
  4. Zoom-and-confirm: lines that are uncertain, unclear or whose SymPy does not parse are cropped, upscaled and
     re-read on their own (prompts/read_line.md). An optional second reader (OCR specialist) also reads the crop.
  5. Reconcile: readings that agree mathematically are confirmed. Disagreements never get silently "fixed".
     The page reading is kept and the other reading is attached as an `uncertain` alternative,
     so StepWiz can ask the student ("did you write -5 or +5?") before accusing them of a mistake.
  6. Optional consensus: a second page read on a contrast-enhanced variant, diffed line by line.
"""
from __future__ import annotations

import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Optional

import httpx
import sympy as sp
from PIL import Image
from pydantic import BaseModel, Field
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application, parse_expr,
                                        standard_transformations)

from . import llm
from .preprocess import (Prepared, boxes_sane, clamp_box, crop_box, enhance, load, normalise_box, prepare,
                         segment_lines, to_jpeg)
from .schemas import Line, Reading, Uncertain

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"


def _prompt(name: str) -> str:
    return (PROMPTS / name).read_text(encoding="utf-8")


class LineRead(BaseModel):
    """Output of the zoomed single-line re-read."""
    raw: str
    latex: str = ""
    sympy: list[str] = Field(default_factory=list)
    uncertain: list[Uncertain] = Field(default_factory=list)
    legibility: str = "clear"


# ------------------------------------------------------------------ model-specific geometry

def _model_family(model: str) -> str:
    m = model.lower()
    if "qwen2.5vl" in m or "qwen2.5-vl" in m or "qwen25vl" in m:
        return "qwen25vl"
    if "qwen3-vl" in m or "qwen3vl" in m:
        return "qwen3vl"
    return "generic"


def _prepare_for(model: str, image_bytes: bytes) -> Prepared:
    fam = _model_family(model)
    if fam == "qwen25vl":
        # Ollama's Qwen2.5-VL resizes to multiples of 28 within ~1.0 MP. We pre-resize to exactly such a size,
        # so absolute pixel boxes from the model refer to *our* image.
        img = load(image_bytes)
        w, h = img.size
        max_px = 28 * 28 * 1280
        s = min(1.0, (max_px / (w * h)) ** 0.5)
        if max(w, h) * s < 1000:  # upscale small images a little for legibility
            s = min((max_px / (w * h)) ** 0.5, 1000 / max(w, h))
        nw, nh = max(28, int(w * s) // 28 * 28), max(28, int(h * s) // 28 * 28)
        img = img.resize((nw, nh), Image.LANCZOS)
        return Prepared(img, to_jpeg(img), nw, nh, nw / w)
    if fam == "qwen3vl":
        img = load(image_bytes)
        w, h = img.size
        s = min(1.0, (1_400_000 / (w * h)) ** 0.5)
        if max(w, h) * s < 1000:
            s = 1000 / max(w, h)
        nw, nh = max(32, int(w * s) // 32 * 32), max(32, int(h * s) // 32 * 32)
        img = img.resize((nw, nh), Image.LANCZOS)
        return Prepared(img, to_jpeg(img), nw, nh, nw / w)
    return prepare(image_bytes)


_FORMATS = ("yxyx1000", "xyxy1000", "xyxy_px", "yxyx_px")


def _to_norm(box: list[float], fmt: str, W: int, H: int) -> Optional[list[int]]:
    if fmt == "yxyx_px":
        if not box or len(box) != 4:
            return None
        a, b, c, d = (float(v) for v in box)
        return clamp_box([a / H * 1000, b / W * 1000, c / H * 1000, d / W * 1000])
    try:
        return normalise_box(box, fmt, W, H)
    except (TypeError, ValueError):
        return None


def _iou_1d(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def _agreement(boxes: list[Optional[list[int]]], seg: list[list[int]]) -> float:
    """Mean best vertical IoU of each box against the segmentation boxes (0..1)."""
    if not seg:
        return 0.0
    scores = []
    for b in boxes:
        if not b:
            scores.append(0.0)
            continue
        scores.append(max(_iou_1d((b[0], b[2]), (s[0], s[2])) for s in seg))
    return sum(scores) / max(1, len(scores))


def fit_boxes(raw_boxes: list[list[float]], seg: list[list[int]], W: int, H: int,
              preferred: Optional[str] = None) -> tuple[list[Optional[list[int]]], str, float]:
    """Pick the box format whose normalised boxes agree best with the OpenCV segmentation."""
    best: tuple[list[Optional[list[int]]], str, float] = ([None] * len(raw_boxes), "none", -1.0)
    any_big = any(v > 1000 for b in raw_boxes if b for v in b)
    for fmt in _FORMATS:
        if fmt.endswith("1000") and any_big:
            continue
        normed = [_to_norm(b, fmt, W, H) for b in raw_boxes]
        score = _agreement(normed, seg) if seg else (1.0 if boxes_sane(normed) else 0.0)
        if fmt == preferred:
            score += 0.02  # tie-break toward the model's documented format
        if score > best[2]:
            best = (normed, fmt, score)
    return best


# ------------------------------------------------------------------ parsing helpers (light, local)

_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_LOCALS = {
    "deg": sp.pi / 180, "pi": sp.pi, "theta": sp.Symbol("theta"), "alpha": sp.Symbol("alpha"),
    "beta": sp.Symbol("beta"), "gamma": sp.Symbol("gamma"), "phi": sp.Symbol("phi"),
    "cosec": sp.csc, "csc": sp.csc, "sec": sp.sec, "cot": sp.cot, "sqrt": sp.sqrt, "cbrt": sp.cbrt,
    "Abs": sp.Abs, "E": sp.Symbol("E"), "S": sp.Symbol("S"), "N": sp.Symbol("N"), "I": sp.Symbol("I"),
    "Q": sp.Symbol("Q"), "O": sp.Symbol("O"), "lambda_": sp.Symbol("lambda"), "Delta": sp.Symbol("Delta"),
}

_UNICODE_FIX = {
    "−": "-", "–": "-", "—": "-", "×": "*", "·": "*", "÷": "/", "²": "**2", "³": "**3", "π": "pi", "θ": "theta",
    "α": "alpha", "β": "beta", "√": "sqrt", "°": "*deg", "≤": "<=", "≥": ">=", "≠": "!=",
}


def ascii_math(s: str) -> str:
    for k, v in _UNICODE_FIX.items():
        s = s.replace(k, v)
    return s


def _split_claims(s: str) -> list[str]:
    s = ascii_math(s)
    s = re.sub(r"\b(or|and|aur)\b", ",", s)
    return [p.strip() for p in re.split(r"[,;]", s) if p.strip()]


def _segments(claim: str) -> list[str]:
    claim = re.sub(r"(<=|>=|!=|<|>)", "=", claim)  # relations: just check sides parse
    return [p.strip() for p in claim.split("=")]


def parse_segment(seg: str) -> Optional[sp.Expr]:
    if not seg:
        return None
    try:
        return parse_expr(seg, local_dict=_LOCALS, transformations=_TRANSFORMS, evaluate=True)
    except Exception:
        return None


def sympy_parses(s: str) -> bool:
    """True if every '='-segment of every claim in a SymPy-syntax line parses (a leading '=' is allowed)."""
    claims = _split_claims(s)
    if not claims:
        return False
    for c in claims:
        segs = _segments(c)
        if segs and segs[0] == "":
            segs = segs[1:]
        if not segs or any(parse_segment(x) is None for x in segs):
            return False
    return True


def _norm_str(s: str) -> str:
    s = unicodedata.normalize("NFKC", ascii_math(s)).lower()
    return re.sub(r"\s+|\\,|\\ ", "", s)


def same_math(a: str, b: str) -> bool:
    """Do two SymPy-syntax lines say the same maths? String match first, then segment-wise symbolic equality."""
    if _norm_str(a) == _norm_str(b):
        return True
    ca, cb = _split_claims(a), _split_claims(b)
    if len(ca) != len(cb):
        return False
    for x, y in zip(ca, cb):
        sx, sy = _segments(x), _segments(y)
        if len(sx) != len(sy):
            return False
        for p, q in zip(sx, sy):
            if p == q == "":
                continue
            ep, eq = parse_segment(p), parse_segment(q)
            if ep is None or eq is None:
                return False
            try:
                if sp.simplify(sp.expand(ep - eq)) != 0:
                    return False
            except Exception:
                return False
    return True


# ------------------------------------------------------------------ second reader (OCR specialist)

def _available_models() -> set[str]:
    try:
        r = httpx.get(f"{llm.OLLAMA_URL}/api/tags", timeout=5)
        return {m["name"] for m in r.json().get("models", [])} | {m["name"].split(":")[0] for m in r.json().get("models", [])}
    except Exception:
        return set()


def second_reader(crop_jpeg: bytes) -> Optional[str]:
    """Plain-text/LaTeX reading of a line crop by an OCR specialist (glm-ocr), or None if unavailable."""
    _, model = llm.model_for("ocr2")
    if model not in _available_models():
        return None
    try:
        out = llm.call("ocr2", "", "Text Recognition:", images=[crop_jpeg], temperature=0.0, num_ctx=4096,
                       num_predict=256, timeout=120)
        return str(out).strip()
    except Exception:
        return None


# ------------------------------------------------------------------ public API

def crop_line(image_bytes: bytes, box_2d: list[int], pad: float = 0.35) -> bytes:
    """Crop a normalised [ymin, xmin, ymax, xmax] box (0-1000) from a photo and return upscaled JPEG bytes."""
    return to_jpeg(crop_box(load(image_bytes), box_2d, pad=pad))


def reread_line(image: Image.Image | bytes, line: Line, *, prev_raw: str = "", model: Optional[str] = None) -> Optional[LineRead]:
    """Zoomed re-read of one line. `image` should be the *prepared* image the boxes refer to."""
    if not line.box_2d:
        return None
    img = load(image) if isinstance(image, bytes) else image
    crop = to_jpeg(crop_box(img, line.box_2d))
    ctx = f"\nFor context only (do not transcribe it): the student's previous line was: {prev_raw}\n" if prev_raw else ""
    system = _prompt("read_line.md").replace("{context}", ctx)
    try:
        return llm.call("read_line", system, "Transcribe the main handwritten line in this crop.",
                        images=[crop], schema=LineRead, temperature=0.0, think=False, num_ctx=6144,
                        timeout=300, model=model)
    except Exception:
        return None


def _needs_reread(line: Line) -> list[str]:
    reasons = []
    if line.kind in ("crossed_out",):
        return reasons
    if line.uncertain:
        reasons.append("uncertain")
    if line.legibility != "clear":
        reasons.append(line.legibility)
    if line.kind not in ("statement",) and line.sympy and not all(sympy_parses(s) for s in line.sympy):
        reasons.append("sympy_unparsed")
    if line.kind in ("equation", "expression", "formula", "given", "answer") and not line.sympy:
        reasons.append("sympy_missing")
    return reasons


def _merge_uncertain(line: Line, text: str, alt_raw: str, alt_sympy: list[str], why: str) -> None:
    for u in line.uncertain:
        if alt_raw in u.alternatives:
            return
    line.uncertain.append(Uncertain(text=text, alternatives=[alt_raw], why=why, alt_sympy=alt_sympy[:1]))


def reconcile(line: Line, zoom: LineRead) -> str:
    """Merge a zoomed re-read into a page-read line. Returns 'agree' | 'replaced' | 'conflict'."""
    page_s, zoom_s = line.sympy, zoom.sympy
    if page_s and zoom_s and len(page_s) == len(zoom_s) and all(same_math(a, b) for a, b in zip(page_s, zoom_s)):
        # Both readers agree. Keep the page reading, but drop "uncertain" items the zoom read is sure about.
        if not zoom.uncertain and zoom.legibility == "clear":
            line.uncertain = []
            line.legibility = "clear"
        return "agree"
    page_ok = bool(page_s) and all(sympy_parses(s) for s in page_s)
    zoom_ok = bool(zoom_s) and all(sympy_parses(s) for s in zoom_s)
    if not page_ok and zoom_ok:
        old_raw, old_s = line.raw, line.sympy
        line.raw, line.latex, line.sympy = zoom.raw, zoom.latex or line.latex, zoom_s
        line.uncertain = list(zoom.uncertain)
        if old_s:
            _merge_uncertain(line, zoom.raw, old_raw, old_s, "page read differed (unparseable)")
        line.legibility = zoom.legibility if zoom.legibility in ("clear", "partly_unclear", "unclear") else "partly_unclear"
        return "replaced"
    if zoom_ok:
        # Genuine disagreement: keep the page reading, record the zoom reading as an alternative.
        _merge_uncertain(line, line.raw, zoom.raw, zoom_s, "zoomed re-read disagrees")
        line.legibility = "partly_unclear"
        return "conflict"
    return "agree" if not zoom_s else "conflict"


def _assign_from_segmentation(reading: Reading, seg: list[list[int]]) -> None:
    """Assign boxes by reading order when model boxes are unusable."""
    lines = [l for l in reading.lines]
    if not seg:
        return
    q_box = clamp_box(reading.question_box_2d) if reading.question_box_2d else None
    usable = seg
    # if there's one more segment than lines, the first is probably the question
    if len(seg) == len(lines) + 1 or (q_box and seg and _iou_1d((q_box[0], q_box[2]), (seg[0][0], seg[0][2])) > 0.3):
        usable = seg[1:]
        if not q_box:
            reading.question_box_2d = seg[0]
    if len(usable) >= len(lines):
        for l, b in zip(lines, usable):
            l.box_2d = b
    else:
        # fewer segments than lines (merged rows): spread lines proportionally over segments
        for i, l in enumerate(lines):
            l.box_2d = usable[min(len(usable) - 1, int(i * len(usable) / max(1, len(lines))))]


def read_page(prep: Prepared, *, model: Optional[str] = None, variant: str = "plain") -> Reading:
    img_bytes = prep.jpeg if variant == "plain" else to_jpeg(enhance(prep.image, variant))
    user = (f"Transcribe this notebook page exactly as written. The image is {prep.width}x{prep.height} pixels. "
            "Give every line's box_2d as [ymin, xmin, ymax, xmax] normalised to 0-1000. Return only JSON.")
    return llm.call("read", _prompt("read_page.md"), user, images=[img_bytes], schema=Reading,
                    temperature=0.0, think=False, num_ctx=12288, timeout=900, model=model)


def read_notebook(image_bytes: bytes, *, model: Optional[str] = None, zoom: bool = True,
                  second: bool = True, consensus: bool = False, reread_all: bool = False) -> tuple[Reading, dict[str, Any]]:
    """Photo bytes -> (Reading with normalised boxes, debug info).

    debug = {model, box_format, box_score, box_source, strategies, timings, lines: [{n, reasons, zoom, second, result}],
             image: prepared JPEG bytes (what the boxes refer to), width, height}
    """
    t0 = time.time()
    _, default_model = llm.model_for("read")
    model = model or default_model
    prep = _prepare_for(model, image_bytes)
    dbg: dict[str, Any] = {"model": model, "strategies": ["page_read"], "timings": {}, "lines": [],
                           "width": prep.width, "height": prep.height, "image": prep.jpeg}

    reading = read_page(prep, model=model)
    dbg["timings"]["page_read"] = round(time.time() - t0, 2)
    reading.lines.sort(key=lambda l: l.n)
    for i, l in enumerate(reading.lines, 1):
        l.n = i

    # --- boxes
    seg = segment_lines(prep.image)
    fam = _model_family(model)
    preferred = {"qwen25vl": "xyxy_px", "qwen3vl": "xyxy1000"}.get(fam, "yxyx1000")
    raw_boxes = [l.box_2d for l in reading.lines]
    normed, fmt, score = fit_boxes(raw_boxes, seg, prep.width, prep.height, preferred)
    qb = _to_norm(reading.question_box_2d, fmt, prep.width, prep.height) if reading.question_box_2d else None
    reading.question_box_2d = qb or []
    for l, b in zip(reading.lines, normed):
        l.box_2d = b or []
    dbg.update(box_format=fmt, box_score=round(score, 3), box_source="model")
    if reading.lines and (score < 0.35 or not boxes_sane(normed)):
        _assign_from_segmentation(reading, seg)
        dbg["box_source"] = "segmentation"
        dbg["strategies"].append("segmentation_boxes")

    # --- optional consensus page read on an enhanced variant
    if consensus:
        t1 = time.time()
        try:
            alt = read_page(prep, model=model, variant="clahe")
            dbg["strategies"].append("consensus_clahe")
            if len(alt.lines) == len(reading.lines):
                for l, a in zip(reading.lines, alt.lines):
                    if l.sympy and a.sympy and not all(same_math(x, y) for x, y in zip(l.sympy, a.sympy)):
                        _merge_uncertain(l, l.raw, a.raw, a.sympy, "second page read disagrees")
                        if l.legibility == "clear":
                            l.legibility = "partly_unclear"
        except Exception as e:  # pragma: no cover
            dbg["consensus_error"] = str(e)[:200]
        dbg["timings"]["consensus"] = round(time.time() - t1, 2)

    # --- zoom-and-confirm
    t2 = time.time()
    prev_raw = ""
    for l in reading.lines:
        reasons = _needs_reread(l)
        info: dict[str, Any] = {"n": l.n, "reasons": reasons}
        if zoom and l.box_2d and (reasons or (reread_all and l.kind not in ("statement", "crossed_out"))):
            z = reread_line(prep.image, l, prev_raw=prev_raw, model=os.getenv("STEPWIZ_MODEL_READ_LINE") or model)
            if z is not None:
                info["zoom"] = z.sympy
                info["result"] = reconcile(l, z)
                if "zoom_reread" not in dbg["strategies"]:
                    dbg["strategies"].append("zoom_reread")
            if second:
                txt = second_reader(to_jpeg(crop_box(prep.image, l.box_2d)))
                if txt is not None:
                    info["second"] = txt
                    if "second_reader" not in dbg["strategies"]:
                        dbg["strategies"].append("second_reader")
        dbg["lines"].append(info)
        prev_raw = l.raw
    dbg["timings"]["zoom"] = round(time.time() - t2, 2)
    dbg["timings"]["total"] = round(time.time() - t0, 2)
    return reading, dbg
