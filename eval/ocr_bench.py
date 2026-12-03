"""StepWiz READ benchmark.

Usage:
  python -m eval.ocr_bench synth                      # (re)generate synthetic handwritten-style pages
  python -m eval.ocr_bench run --set synth --model qwen2.5vl:7b [--no-zoom] [--limit N]
  python -m eval.ocr_bench run --set samples          # real pages from eval/samples/manifest.json

Metrics per model:
  * line_math_acc: student lines whose SymPy reading is mathematically identical to the ground truth (same_math)
  * raw_char_sim:  mean normalised character similarity of `raw` vs ground truth
  * symbol_acc:    special symbols (− × ÷ ± √ ² ³ θ π α β ° ∴ ≤ ≥ ≠ Δ φ, Devanagari) present in the reading
  * autocorrect:   planted-error lines that the model "fixed" (read as the correct maths). This is the worst failure.
  * line_count_ok, box_ok (box covers the gt line's vertical band), latency
Ground truth for synthetic pages is exactly what was rendered (errors included).
"""
from __future__ import annotations

import argparse
import difflib
import io
import json
import random
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stepwiz import llm  # noqa: E402
from stepwiz.read import _norm_str, ascii_math, read_notebook, same_math  # noqa: E402

SYNTH_DIR = ROOT / "eval" / "synth"
RESULTS = ROOT / "eval" / "results"

FONT_DIR = Path("C:/Windows/Fonts")
HAND_FONTS = ["Inkfree.ttf", "segoepr.ttf", "comic.ttf"]
FALLBACK = ["segoepr.ttf", "comic.ttf", "seguisym.ttf"]
DEVANAGARI = "Nirmala.ttc"

SPECIAL = list("−×÷±√²³θπαβ°∴≤≥≠Δφγ") + ["माना", "अतः"]

# Each page: question, lines [(raw, sympy_list, kind)], planted = {line_no: correct_sympy}
PAGES = [
    {"id": "syn01_ap", "q": "Which term of the AP 3, 8, 13, 18, ... is 78?",
     "lines": [("a = 3, d = 8 − 3 = 5", ["a = 3, d = 8 - 3 = 5"], "given"),
               ("aₙ = a + nd", ["a_n = a + n*d"], "formula"),
               ("78 = 3 + 5n", ["78 = 3 + 5*n"], "equation"),
               ("5n = 75", ["5*n = 75"], "equation"),
               ("n = 15   Ans: 15th term", ["n = 15"], "answer")],
     "planted": {2: "a_n = a + (n - 1)*d"}},
    {"id": "syn02_disc", "q": "Solve 2x² + x − 6 = 0 using the quadratic formula.",
     "lines": [("a = 2, b = 1, c = −6", ["a = 2, b = 1, c = -6"], "given"),
               ("D = b² − 4ac", ["D = b**2 - 4*a*c"], "formula"),
               ("D = 1 − 4(2)(−6) = 1 − 48 = −47", ["D = 1 - 4*(2)*(-6) = 1 - 48 = -47"], "expression"),
               ("D < 0 ∴ no real roots", ["D < 0"], "statement")],
     "planted": {3: "D = 1 - 4*(2)*(-6) = 1 + 48 = 49"}},
    {"id": "syn03_pm", "q": "Find the roots of 2x² + x − 6 = 0.",
     "lines": [("x = (−b ± √D)/2a", ["x = (-b + sqrt(D))/(2*a)", "x = (-b - sqrt(D))/(2*a)"], "formula"),
               ("x = (−1 ± √49)/4", ["x = (-1 + sqrt(49))/4", "x = (-1 - sqrt(49))/4"], "equation"),
               ("x = (−1 ± 7)/4", ["x = (-1 + 7)/4", "x = (-1 - 7)/4"], "equation"),
               ("x = 3/2 or x = −2", ["x = 3/2, x = -2"], "answer")],
     "planted": {}},
    {"id": "syn04_trig", "q": "Prove (1 + tan²A)/(1 + cot²A) = tan²A",
     "lines": [("LHS = (1 + tan²A)/(1 + cot²A)", ["= (1 + tan(A)**2)/(1 + cot(A)**2)"], "expression"),
               ("= sec A / cosec A", ["= sec(A)/cosec(A)"], "expression"),
               ("= sin A / cos A = tan A", ["= sin(A)/cos(A) = tan(A)"], "expression")],
     "planted": {2: "= sec(A)**2/cosec(A)**2"}},
    {"id": "syn05_greek", "q": "If α, β are zeros of 2x² − 5x + 3, find α + β and αβ.",
     "lines": [("α + β = −b/a = 5/2", ["alpha + beta = -b/a = 5/2"], "equation"),
               ("αβ = c/a = −3/2", ["alpha*beta = c/a = -3/2"], "equation"),
               ("sin²θ + cos²θ = 1", ["sin(theta)**2 + cos(theta)**2 = 1"], "formula")],
     "planted": {2: "alpha*beta = c/a = 3/2"}},
    {"id": "syn06_sector", "q": "Find the area of a sector of angle 90° in a circle of radius 7 cm. (π = 22/7)",
     "lines": [("Area = (θ/360°) × πr²", ["Area = (theta/360)*pi*r**2"], "formula"),
               ("= (90/180) × 22/7 × 7 × 7", ["= (90/180)*(22/7)*7*7"], "expression"),
               ("= 77 cm²", ["= 77"], "answer")],
     "planted": {2: "= (90/360)*(22/7)*7*7"}},
    {"id": "syn07_hindi", "q": "AP 7, 11, 15, ... का 20वाँ पद ज्ञात कीजिए।",
     "lines": [("माना a = 7, d = 11 − 7 = 4", ["a = 7, d = 11 - 7 = 4"], "given"),
               ("a₂₀ = a + 19d = 7 + 19 × 4", ["a_20 = a + 19*d = 7 + 19*4"], "equation"),
               ("अतः a₂₀ = 7 + 76 = 83", ["a_20 = 7 + 76 = 83"], "answer")],
     "planted": {}},
    {"id": "syn08_dist", "q": "Find the distance between (2, 3) and (5, 7).",
     "lines": [("d = √[(5 − 2)² + (7 − 3)²]", ["d = sqrt((5 - 2)**2 + (7 - 3)**2)"], "equation"),
               ("= √(9 + 16) = √25", ["= sqrt(9 + 16) = sqrt(25)"], "expression"),
               ("= 25 units", ["= 25"], "answer")],
     "planted": {3: "= 5"}},
    {"id": "syn09_transpose", "q": "Solve 3x + 5 = 2x − 7",
     "lines": [("3x + 5 = 2x − 7", ["3*x + 5 = 2*x - 7"], "equation"),
               ("3x − 2x = −7 + 5", ["3*x - 2*x = -7 + 5"], "equation"),
               ("x = −2", ["x = -2"], "answer")],
     "planted": {2: "3*x - 2*x = -7 - 5"}},
    {"id": "syn10_sq", "q": "Solve (x + 3)² = 25",
     "lines": [("x² + 9 = 25", ["x**2 + 9 = 25"], "equation"),
               ("x² = 16 ⇒ x = ±4", ["x**2 = 16, x = 4", "x**2 = 16, x = -4"], "equation")],
     "planted": {1: "x**2 + 6*x + 9 = 25"}},
]


# ------------------------------------------------------------------ rendering

class _Fonts:
    def __init__(self, size: int, hand: str):
        self.size = size
        self.order = [hand] + [f for f in FALLBACK if f != hand]
        self.fonts = {f: ImageFont.truetype(str(FONT_DIR / f), size) for f in self.order}
        self.deva = ImageFont.truetype(str(FONT_DIR / DEVANAGARI), int(size * 0.9))
        from fontTools.ttLib import TTFont
        self.cmaps = {f: TTFont(str(FONT_DIR / f), fontNumber=0).getBestCmap() for f in self.order}

    def font_for(self, ch: str):
        if "\u0900" <= ch <= "\u097F":
            return self.deva
        for f in self.order:
            if ord(ch) in self.cmaps[f]:
                return self.fonts[f]
        return self.fonts[self.order[-1]]


def _runs(text: str, fonts: _Fonts):
    """Split text into runs drawn with one font (Devanagari kept together for shaping)."""
    runs: list[tuple[str, object]] = []
    for ch in text:
        f = fonts.font_for(ch)
        if runs and runs[-1][1] is f:
            runs[-1] = (runs[-1][0] + ch, f)
        else:
            runs.append((ch, f))
    return runs


def _draw_line(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, fonts: _Fonts, rng: random.Random, ink) -> tuple[int, int, int, int]:
    x0 = x
    top, bot = 10**9, -1
    for chunk, f in _runs(text, fonts):
        for piece in ([chunk] if "\u0900" <= chunk[0] <= "\u097F" else list(chunk)):
            dy = rng.randint(-2, 2)
            bbox = draw.textbbox((x, y + dy), piece, font=f)
            draw.text((x, y + dy), piece, font=f, fill=ink)
            top, bot = min(top, bbox[1]), max(bot, bbox[3])
            x = bbox[2] + rng.randint(0, 3) if piece != " " else x + int(fonts.size * 0.35)
    return x0, top, x, bot


def render_page(page: dict, seed: int = 0) -> tuple[bytes, dict]:
    rng = random.Random(seed)
    W, H = 1400, 220 + 120 * (len(page["lines"]) + 1) + 80
    img = Image.new("RGB", (W, H), (250, 248, 240))
    d = ImageDraw.Draw(img)
    for yy in range(90, H, 60):  # ruled notebook lines
        d.line([(0, yy), (W, yy)], fill=(170, 195, 225), width=2)
    d.line([(110, 0), (110, H)], fill=(230, 150, 150), width=2)  # margin
    hand = HAND_FONTS[seed % len(HAND_FONTS)]
    fonts = _Fonts(46, hand)
    ink = rng.choice([(25, 35, 110), (20, 20, 25), (30, 50, 140)])
    gt_boxes = []
    words, qlines, cur = ("Q. " + page["q"]).split(), [], ""
    for w_ in words:
        if len(cur) + len(w_) > 44:
            qlines.append(cur); cur = w_
        else:
            cur = (cur + " " + w_).strip()
    qlines.append(cur)
    qy = 30
    for ql in qlines:
        _draw_line(d, 140, qy, ql, fonts, rng, ink)
        qy += 62
    y = qy + 70
    for raw, _, _ in page["lines"]:
        x0, t, x1, b = _draw_line(d, 150 + rng.randint(-10, 25), y, raw, fonts, rng, ink)
        gt_boxes.append([round(t / H * 1000), round(x0 / W * 1000), round(b / H * 1000), round(x1 / W * 1000)])
        y += 120
    img = img.rotate(rng.uniform(-1.2, 1.2), resample=Image.BICUBIC, fillcolor=(250, 248, 240))
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    gt = {"id": page["id"], "question": page["q"], "font": hand,
          "lines": [{"n": i + 1, "raw": r, "sympy": s, "kind": k, "box_2d": gt_boxes[i]} for i, (r, s, k) in enumerate(page["lines"])],
          "planted": {str(k): v for k, v in page["planted"].items()}}
    return buf.getvalue(), gt


def make_synth() -> None:
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, p in enumerate(PAGES):
        jpg, gt = render_page(p, seed=i)
        (SYNTH_DIR / f"{p['id']}.jpg").write_bytes(jpg)
        gt["file"] = f"{p['id']}.jpg"
        manifest.append(gt)
    (SYNTH_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(manifest)} pages to {SYNTH_DIR}")


# ------------------------------------------------------------------ scoring

def _char_sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _norm_str(a), _norm_str(b)).ratio()


def _symbols(s: str) -> list[str]:
    return [t for t in SPECIAL if t in s]


def _symbol_hit(sym: str, raw: str, sym_join: str) -> bool:
    if sym in raw:
        return True
    eq = {"−": "-", "×": "*", "²": "**2", "³": "**3", "θ": "theta", "π": "pi", "α": "alpha", "β": "beta",
          "√": "sqrt", "≤": "<=", "≥": ">=", "≠": "!=", "°": "deg", "÷": "/", "±": None}
    alt = eq.get(sym)
    if sym == "±":
        return "±" in raw or ("+" in sym_join and "-" in sym_join)
    return bool(alt) and alt in sym_join


def _match_lines(pred_lines, gt_lines):
    """Align predicted lines to gt lines by best raw similarity, in order (DP-free greedy)."""
    pairs, j = [], 0
    for g in gt_lines:
        best, bj = -1.0, None
        for k in range(j, min(len(pred_lines), j + 3)):
            s = _char_sim(pred_lines[k].raw, g["raw"])
            if s > best:
                best, bj = s, k
        if bj is not None and best > 0.3:
            pairs.append((g, pred_lines[bj]))
            j = bj + 1
        else:
            pairs.append((g, None))
    return pairs


def score_sample(gt: dict, reading) -> dict:
    out = {"id": gt["id"], "n_gt": len(gt["lines"]), "n_pred": len(reading.lines), "lines": []}
    pairs = _match_lines(reading.lines, gt["lines"])
    for g, p in pairs:
        row = {"n": g["n"], "gt": g["raw"]}
        if p is None:
            row.update(pred=None, math=False, sim=0.0, sym_total=len(_symbols(g["raw"])), sym_hit=0, box=False)
        else:
            gsy, psy = g["sympy"], p.sympy
            math_ok = len(gsy) == len(psy) and all(same_math(a, b) for a, b in zip(gsy, psy)) if psy else False
            if not math_ok and len(gsy) == 2 and len(psy) == 1:  # ± collapsed into one item is a reading error
                math_ok = False
            syms = _symbols(g["raw"])
            hit = sum(_symbol_hit(s, p.raw, " ".join(psy) + " " + ascii_math(p.raw)) for s in syms)
            gb, pb = g.get("box_2d"), p.box_2d
            box_ok = bool(gb and pb and max(0, min(gb[2], pb[2]) - max(gb[0], pb[0])) > 0.4 * (gb[2] - gb[0]))
            row.update(pred=p.raw, pred_sympy=psy, math=math_ok, sim=round(_char_sim(p.raw, g["raw"]), 3),
                       sym_total=len(syms), sym_hit=hit, box=box_ok, uncertain=[u.text for u in p.uncertain])
            corr = gt.get("planted", {}).get(str(g["n"]))
            if corr is not None:
                row["planted"] = True
                row["autocorrected"] = any(same_math(corr, s) for s in psy)
                row["flagged_uncertain"] = bool(p.uncertain)
        out["lines"].append(row)
    return out


def summarise(scores: list[dict]) -> dict:
    rows = [r for s in scores for r in s["lines"]]
    planted = [r for r in rows if r.get("planted")]
    n = max(1, len(rows))
    return {
        "pages": len(scores), "lines": len(rows),
        "line_math_acc": round(sum(r["math"] for r in rows) / n, 3),
        "raw_char_sim": round(sum(r["sim"] for r in rows) / n, 3),
        "symbol_acc": round(sum(r["sym_hit"] for r in rows) / max(1, sum(r["sym_total"] for r in rows)), 3),
        "box_ok": round(sum(r["box"] for r in rows) / n, 3),
        "line_count_ok": round(sum(s["n_gt"] == s["n_pred"] for s in scores) / max(1, len(scores)), 3),
        "planted": len(planted),
        "autocorrect_rate": round(sum(bool(r.get("autocorrected")) for r in planted) / max(1, len(planted)), 3),
        "planted_read_correctly": round(sum(r["math"] for r in planted) / max(1, len(planted)), 3),
    }


def run(set_name: str, model: str | None, zoom: bool, limit: int | None, second: bool, tag: str) -> dict:
    if set_name == "synth":
        base = SYNTH_DIR
    elif set_name == "samples":
        base = ROOT / "eval" / "samples"
    else:
        base = Path(set_name)
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    manifest = [m for m in manifest if m.get("lines")][: limit or None]
    scores, lat = [], []
    for gt in manifest:
        img = (base / gt["file"]).read_bytes()
        t0 = time.time()
        try:
            reading, dbg = read_notebook(img, model=model, zoom=zoom, second=second)
        except Exception as e:
            print(f"  {gt['id']}: ERROR {e}")
            continue
        lat.append(time.time() - t0)
        s = score_sample(gt, reading)
        s["debug"] = {k: v for k, v in dbg.items() if k != "image"}
        scores.append(s)
        print(f"  {gt['id']}: math {sum(r['math'] for r in s['lines'])}/{len(s['lines'])} "
              f"lines {s['n_pred']}/{s['n_gt']} box {dbg.get('box_source')}:{dbg.get('box_format')} {lat[-1]:.1f}s")
    summ = summarise(scores)
    summ["latency_mean_s"] = round(sum(lat) / max(1, len(lat)), 1)
    summ["model"] = model or llm.model_for("read")[1]
    summ["zoom"] = zoom
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"ocr_{tag}.json").write_text(json.dumps({"summary": summ, "scores": scores}, ensure_ascii=False, indent=1,
                                                        default=str), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    return summ

# ------------------------------------------------------------------ eval/samples (real + rendered pages, expressions)

import re as _re

_TEX_SYM = {"greek": ["\\theta", "\\alpha", "\\beta", "\\pi", "\\phi", "\\gamma", "\\Delta", "\\lambda", "\\mu", "\\sigma"],
            "sqrt": ["\\sqrt"], "frac": ["\\frac"], "pm": ["\\pm"], "trig": ["\\sin", "\\cos", "\\tan", "\\cot", "\\sec"],
            "sup": ["^"], "sub": ["_"], "power": ["^"], "subscript": ["_"],
            "ineq": ["<", ">", "\leq", "\geq", "\lt", "\gt", "\le", "\ge", "\neq"], "times": ["\\times"], "div": ["\\div"], "neq": ["\\neq"], "leq": ["\\leq", "\\geq"]}


def _tex_norm(t: str) -> str:
    t = t or ""
    t = _re.sub(r"\\(left|right|,|;|!|quad|qquad|displaystyle|mathrm|text)\b", "", t)
    t = t.replace("\\(", "").replace("\\)", "").replace("$", "")
    return _re.sub(r"\s+", "", t)


def _tex_has(tag: str, tex: str, raw: str) -> bool:
    if any(k in tex for k in _TEX_SYM.get(tag, [])):
        return True
    uni = {"greek": "θαβπφγΔλμσ", "sqrt": "√", "pm": "±", "times": "×", "div": "÷", "neq": "≠", "leq": "≤≥", "sup": "²³⁴^",
           "power": "²³⁴^", "subscript": "₀₁₂₃₄₅₆₇₈₉ₙ_", "ineq": "<>≤≥≠"}
    return any(c in raw for c in uni.get(tag, ""))


def _numbers(s: str) -> list[str]:
    return _re.findall(r"\d+(?:\.\d+)?", s or "")


def _num_recall(gt: str, pred: str) -> float:
    g = _numbers(gt)
    if not g:
        return 1.0
    pool = _numbers(pred)
    hit = 0
    for x in g:
        if x in pool:
            pool.remove(x); hit += 1
    return hit / len(g)


def _read_expression(img: bytes, model):
    from stepwiz.read import LineRead, _prompt, _prepare_for
    from stepwiz.preprocess import load, to_jpeg
    prep = _prepare_for(model or llm.model_for("read_line")[1], img)
    jpeg = prep.jpeg if hasattr(prep, "jpeg") else prep
    system = _prompt("read_line.md").replace("{context}", "")
    return llm.call("read_line", system, "Transcribe the main handwritten line in this crop.", images=[jpeg],
                    schema=LineRead, temperature=0.0, think=False, num_ctx=6144, timeout=300, model=model)


def run_samples(model, zoom: bool, limit, second: bool, tag: str, only: str | None = None) -> dict:
    from stepwiz.read import raw_to_sympy
    base = ROOT
    man = json.loads((ROOT / "eval/samples/manifest.json").read_text(encoding="utf-8"))
    if only:
        man = [m for m in man if only in m["file"]]
    man = man[: limit or None]
    synth_scores, fermat_rows, expr_rows, lat = [], [], [], []
    for e in man:
        img = (base / e["file"]).read_bytes()
        t0 = time.time()
        try:
            if e["kind"] == "expression":
                lr = _read_expression(img, model)
                lat.append(time.time() - t0)
                gt = e.get("gt_latex") or e["gt_lines"][0]
                pt = lr.latex or ""
                tags = e.get("symbols") or []
                row = {"id": e["id"], "gt": gt, "pred_latex": pt, "pred_raw": lr.raw,
                       "tex_sim": round(difflib.SequenceMatcher(None, _tex_norm(gt), _tex_norm(pt)).ratio(), 3),
                       "exact": _tex_norm(gt).replace("{", "").replace("}", "") == _tex_norm(pt).replace("{", "").replace("}", ""),
                       "sym_total": len(tags), "sym_hit": sum(_tex_has(t, pt, lr.raw) for t in tags),
                       "num_recall": round(_num_recall(gt, pt + " " + lr.raw), 3), "latency": round(lat[-1], 1)}
                expr_rows.append(row)
                print(f"  {e['id']}: tex_sim {row['tex_sim']} sym {row['sym_hit']}/{row['sym_total']} {lat[-1]:.1f}s")
                continue
            reading, dbg = read_notebook(img, model=model, zoom=zoom, second=second)
            lat.append(time.time() - t0)
        except Exception as ex:
            print(f"  {e['id']}: ERROR {ex}")
            continue
        if e.get("synthetic"):
            boxes = (e.get("line_boxes") or {}).get("all_written_rows") or []
            gt = {"id": e["id"], "lines": [
                {"n": i + 1, "raw": r, "sympy": raw_to_sympy(r), "box_2d": boxes[i] if i < len(boxes) else None}
                for i, r in enumerate(e["gt_lines"])]}
            s = score_sample(gt, reading)
            fel = e.get("first_error_line")
            if fel:
                for r in s["lines"]:
                    if r["n"] == fel:
                        r["planted"] = True
                        r["autocorrected"] = r["pred"] is not None and not r["math"] and r["sim"] < 0.9
            s["debug"] = {k: v for k, v in dbg.items() if k != "image"}
            synth_scores.append(s)
            print(f"  {e['id']}: math {sum(r['math'] for r in s['lines'])}/{len(s['lines'])} lines {s['n_pred']}/{s['n_gt']} {lat[-1]:.1f}s")
        else:
            gt = " ".join(e["gt_lines"])
            pred_raw = " ".join(l.raw for l in reading.lines)
            pred_tex = " ".join(l.latex or l.raw for l in reading.lines)
            gtn = _re.sub(r"[A-Za-z]{3,}", "", _tex_norm(gt))   # drop prose words: FERMAT gt paraphrases text
            pn = _re.sub(r"[A-Za-z]{3,}", "", _tex_norm(pred_tex))
            row = {"id": e["id"], "n_pred_lines": len(reading.lines),
                   "math_sim": round(difflib.SequenceMatcher(None, gtn, pn).ratio(), 3),
                   "num_recall": round(_num_recall(gt, pred_raw + " " + pred_tex), 3),
                   "sympy_parse_rate": round(sum(all(map(_parses, l.sympy)) for l in reading.lines if l.sympy)
                                             / max(1, sum(1 for l in reading.lines if l.sympy)), 3),
                   "box_source": dbg.get("box_source"), "latency": round(lat[-1], 1),
                   "pred": [l.raw for l in reading.lines]}
            fermat_rows.append(row)
            print(f"  {e['id']}: math_sim {row['math_sim']} num_recall {row['num_recall']} lines {row['n_pred_lines']} {lat[-1]:.1f}s")
    summ = {"model": model or llm.model_for("read")[1], "zoom": zoom,
            "latency_mean_s": round(sum(lat) / max(1, len(lat)), 1)}
    if synth_scores:
        summ["rendered_pages"] = summarise(synth_scores)
    if fermat_rows:
        n = len(fermat_rows)
        summ["fermat_real"] = {"pages": n, "math_sim": round(sum(r["math_sim"] for r in fermat_rows) / n, 3),
                               "num_recall": round(sum(r["num_recall"] for r in fermat_rows) / n, 3),
                               "sympy_parse_rate": round(sum(r["sympy_parse_rate"] for r in fermat_rows) / n, 3)}
    if expr_rows:
        n = len(expr_rows)
        summ["expressions_real"] = {"n": n, "tex_sim": round(sum(r["tex_sim"] for r in expr_rows) / n, 3),
                                    "exact": round(sum(r["exact"] for r in expr_rows) / n, 3),
                                    "symbol_recall": round(sum(r["sym_hit"] for r in expr_rows) / max(1, sum(r["sym_total"] for r in expr_rows)), 3),
                                    "num_recall": round(sum(r["num_recall"] for r in expr_rows) / n, 3)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"ocr_{tag}.json").write_text(json.dumps({"summary": summ, "synth": synth_scores, "fermat": fermat_rows,
                                                        "expressions": expr_rows}, ensure_ascii=False, indent=1, default=str),
                                             encoding="utf-8")
    print(json.dumps(summ, indent=1, ensure_ascii=False))
    return summ


def _parses(s):
    from stepwiz.read import sympy_parses
    return sympy_parses(s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synth", "run"])
    ap.add_argument("--set", default="synth")
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-zoom", action="store_true")
    ap.add_argument("--no-second", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--only", default=None, help="samples: substring filter on file path (fermat/pages/expressions)")
    a = ap.parse_args()
    if a.cmd == "synth":
        make_synth()
    else:
        tag = a.tag or f"{a.set}_{(a.model or 'default').replace(':', '-')}{'_nozoom' if a.no_zoom else ''}"
        if a.set == "samples":
            run_samples(a.model, not a.no_zoom, a.limit, not a.no_second, tag, a.only)
        else:
            run(a.set, a.model, not a.no_zoom, a.limit, not a.no_second, tag)
