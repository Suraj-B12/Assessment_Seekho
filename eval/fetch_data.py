"""Download and curate real handwritten-maths test data for StepWiz.

Sources (see eval/results/datasets.md for licences):
  * FERMAT (AI4Bharat, CC-BY-4.0) via the ungated mirror `phuongnt/fermat-split`:
    real handwritten solutions of NCERT-style (Class 7-12) questions with planted errors.
    The original `ai4bharat/FERMAT` is gated; set HF_TOKEN and --fermat-source=ai4bharat to use it.
  * CROHME 2019 (`Neeze/CROHME-full`): handwritten maths expressions + LaTeX (research use).
  * MathWriting human test split (`deepcopy/MathWriting-human`, Google, CC BY-NC-SA 4.0):
    human handwriting rendered to images + LaTeX.

Raw data goes to data/datasets/ (gitignored). A small curated set is copied to
eval/samples/ and described in eval/samples/manifest.json.

Downloads are untrusted data: this script only decodes images/text, it never executes
anything from them. Run it isolated:  .venv/Scripts/python.exe -I eval/fetch_data.py
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
import re
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "datasets"
SAMPLES = ROOT / "eval" / "samples"
MANIFEST = SAMPLES / "manifest.json"

# ---------------------------------------------------------------- helpers

def save_jpeg(img: Image.Image, path: Path, max_side: int = 1600, quality: int = 85) -> None:
    img = img.convert("RGB")
    w, h = img.size
    s = max_side / max(w, h)
    if s < 1:
        img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "JPEG", quality=quality, optimize=True)


def red_spans(latex: str) -> list[str]:
    """Contents of every \\textcolor{red}{...} (balanced braces)."""
    out, i, key = [], 0, r"\textcolor{red}{"
    while True:
        j = latex.find(key, i)
        if j < 0:
            return out
        k, depth = j + len(key), 1
        start = k
        while k < len(latex) and depth:
            depth += {"{": 1, "}": -1}.get(latex[k], 0)
            k += 1
        out.append(latex[start:k - 1].strip())
        i = k


def strip_red(latex: str) -> str:
    for s in red_spans(latex):
        latex = latex.replace(r"\textcolor{red}{" + s + "}", s, 1)
    return latex


def latex_lines(latex: str) -> list[str]:
    """Split a LaTeX solution into visual lines (rough: paragraphs, display rows, \\\\)."""
    t = latex.replace("\\begin{align*}", "\n").replace("\\end{align*}", "\n")
    t = t.replace("\\[", "\n").replace("\\]", "\n").replace("\\\\", "\n")
    return [ln.strip() for ln in t.split("\n") if ln.strip()]


# ---------------------------------------------------------------- FERMAT

CLASS10 = re.compile(
    r"quadratic|roots of|discriminant|progression|\bA\.?P\.?\b|nth term|zeroes|zeros of|polynomial|"
    r"pair of (linear )?equations|substitution method|elimination|HCF|LCM|irrational|"
    r"\\sin|\\cos|\\tan|\\sec|\\cot|sin\s?\\theta|theta|angle of elevation|angle of depression|"
    r"probability|\bdie\b|dice|coin|cards?\b|mean|median|mode|class interval|"
    r"distance between|section formula|divides the line|mid-?point|"
    r"cone|cylinder|hemisphere|sphere|cuboid|sector|area of|volume|surface area|"
    r"triangle|tangent|circle|solve", re.I)
NOT_CLASS10 = re.compile(
    r"\\int|\\lim|\\frac\{d|derivative|integra|differentia|matri|determinant|vector|direction cosine|"
    r"\\sum|\\log|\blog\b|sin\^\{-1\}|\\sin\^\{-1\}|inverse|complex|binomial|permutation|combination|"
    r"revenue|marginal|cost function|\\tan\s*\(x \+ y\)|sin\(x\+y\)|\(x\+y\)|-1710|ellipse|parabola|hyperbola|"
    r"rate of change|f''|f'\(|equation of the (circle|line)|\^\{-1\}|letter words|arrangement|machine is correctly|"
    r"godown|replacement|conditional|given that|Bayes|variance|standard deviation|inclination|slope|intercept|"
    r"relation|independent events|\(\s*-?\d+,\s*-?\d+,\s*-?\d+\s*\)|\\frac\{\d\d+\\pi\}", re.I)

TOPIC_RULES = [
    ("Quadratic Equations", r"quadratic|discriminant|roots of the equation|factorisation"),
    ("Arithmetic Progressions", r"progression|\bA\.?P\.?\b|nth term"),
    ("Pair of Linear Equations", r"pair of|substitution method|elimination|simultaneous"),
    ("Polynomials", r"zeroes|zeros of|polynomial"),
    ("Real Numbers", r"HCF|LCM|irrational"),
    ("Trigonometry", r"\\sin|\\cos|\\tan|\\sec|\\cot|theta|elevation|depression"),
    ("Probability", r"probab|\bdie\b|dice|coin|cards?\b"),
    ("Statistics", r"mean|median|mode|class interval"),
    ("Coordinate Geometry", r"distance between|section formula|divides the line|mid-?point"),
    ("Surface Areas and Volumes", r"cone|cylinder|hemisphere|sphere|cuboid|volume|surface area"),
    ("Areas Related to Circles", r"sector|area of"),
    ("Triangles / Circles", r"triangle|tangent|circle"),
]


def topic_of(q: str) -> str:
    for name, pat in TOPIC_RULES:
        if re.search(pat, q, re.I):
            return name
    return "Other"


def fermat(n_raw: int, n_samples: int, seed: int) -> list[dict]:
    from huggingface_hub import hf_hub_download

    dest = RAW / "fermat-split"
    path = hf_hub_download("phuongnt/fermat-split", "test_fermat_full_resolution.jsonl",
                           repo_type="dataset", local_dir=str(dest))
    picked = []
    with open(path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            r = json.loads(line)
            q = r["question"]
            if not CLASS10.search(q) or NOT_CLASS10.search(q):
                continue
            picked.append((idx, r))
    random.Random(seed).shuffle(picked)
    # keep a balance of correct / incorrect and topic diversity
    picked.sort(key=lambda t: topic_of(t[1]["question"]) == "Other")
    raw_dir = dest / "images"
    entries = []
    for k, (idx, r) in enumerate(picked[:n_raw]):
        b64 = r["images"][0].split(",", 1)[-1]
        img = Image.open(io.BytesIO(base64.b64decode(b64)))
        fid = f"fermat_{idx:04d}"
        save_jpeg(img, raw_dir / f"{fid}.jpg", max_side=2200, quality=92)
        spans = red_spans(r["student_answer"])
        has_error = r["labels"] == "Incorrect"
        clean = strip_red(r["student_answer"])
        lines = latex_lines(clean)
        first_err_line = None
        if has_error and spans:
            for li, ln in enumerate(lines, 1):
                if spans[0][:25] and spans[0][:25] in ln:
                    first_err_line = li
                    break
        entries.append({
            "id": fid,
            "file": f"data/datasets/fermat-split/images/{fid}.jpg",
            "source": "FERMAT (AI4Bharat, CC-BY-4.0) via phuongnt/fermat-split test split, row %d" % idx,
            "kind": "page",
            "synthetic": False,
            "topic": topic_of(r["question"]),
            "question": r["question"].strip(),
            "gt_lines": lines,
            "gt_latex": clean.strip(),
            "reference_latex": r["reference_answer"].strip(),
            "has_error": has_error,
            "first_error_line": first_err_line,
            "error_spans": spans if has_error else [],
            "notes": "gt_lines are the LaTeX source the student copied by hand; visual line breaks may differ. "
                     "Red spans mark the perturbed text (on 'Correct' items they are superficial, non-error edits).",
        })
    # curated subset into eval/samples
    chosen, seen_topics = [], {}
    n_correct = max(4, n_samples // 5)
    pools = [[e for e in entries if not e["has_error"]][:n_correct], [e for e in entries if e["has_error"]]]
    for pool in pools:
        for e in pool:
            t = e["topic"]
            if seen_topics.get(t, 0) >= 3 or t == "Other" or len(chosen) >= n_samples:
                continue
            seen_topics[t] = seen_topics.get(t, 0) + 1
            chosen.append(e)
    out = []
    for e in chosen:
        dst = SAMPLES / "fermat" / f"{e['id']}.jpg"
        save_jpeg(Image.open(ROOT / e["file"]), dst)
        out.append({**e, "file": dst.relative_to(ROOT).as_posix()})
    (dest / "subset.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"FERMAT: {len(picked)} Class-10-like rows, {len(entries)} saved raw, {len(out)} curated samples")
    return out


# ---------------------------------------------------------------- expressions

SYMBOLS = {
    "greek": r"\\(alpha|beta|theta|pi|gamma|delta|lambda|mu|sigma|phi|omega)\b",
    "sqrt": r"\\sqrt",
    "frac": r"\\frac",
    "pm": r"\\pm",
    "ineq": r"\\(leq|geq|le|ge|neq)\b|<|>",
    "trig": r"\\(sin|cos|tan|sec|cot|csc)\b",
    "power": r"\^",
    "subscript": r"_",
}


def symbol_tags(latex: str) -> list[str]:
    return [k for k, p in SYMBOLS.items() if re.search(p, latex)]


def expressions(repo: str, split_file: str, label_key: str, prefix: str, source: str,
                n_raw: int, n_samples: int, seed: int) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    dest = RAW / prefix
    p = hf_hub_download(repo, split_file, repo_type="dataset", local_dir=str(dest))
    table = pq.read_table(p)
    rows = table.to_pylist()
    rng = random.Random(seed)
    rng.shuffle(rows)

    exotic = re.compile(
        r"\\(sum|int|prod|hat|bar|vec|limits|infty|rightarrow|to|in|mathbb|mathcal|partial|nabla|"
        r"Omega|Gamma|Delta|Sigma|Phi|Psi|xi|zeta|eta|chi|psi|epsilon|varepsilon|tau|rho|nu|kappa|"
        r"approx|cdot|ldots|dots|left|right|begin|end|log|lim|exp)\b|[\[\]|!]")
    class10_greek = re.compile(r"\\(theta|alpha|beta|pi)\b")

    def score(r):
        lab = r[label_key]
        tags = symbol_tags(lab)
        return ((class10_greek.search(lab) is not None) * 4 + ("trig" in tags) * 3 + ("sqrt" in tags) * 2
                + ("pm" in tags) * 2 + ("ineq" in tags) * 2 + ("frac" in tags) + ("power" in tags)
                - 3 * len(exotic.findall(lab)))

    seen_lab, uniq = set(), []
    for r in rows:
        k = re.sub(r"\s+", "", r[label_key])
        if k not in seen_lab and 3 <= len(r[label_key]) <= 90:
            seen_lab.add(k)
            uniq.append(r)
    rows = uniq
    rows.sort(key=score, reverse=True)
    raw = rows[:n_raw]
    entries = []
    for i, r in enumerate(raw):
        img = r["image"]
        img = Image.open(io.BytesIO(img["bytes"])) if isinstance(img, dict) else img
        fid = f"{prefix}_{i:04d}"
        save_jpeg(img, dest / "images" / f"{fid}.jpg", max_side=1600, quality=92)
        lab = r[label_key].strip()
        entries.append({
            "id": fid, "file": f"data/datasets/{prefix}/images/{fid}.jpg", "source": source,
            "kind": "expression", "synthetic": False, "question": None,
            "gt_lines": [lab], "gt_latex": lab, "symbols": symbol_tags(lab),
            "has_error": None, "first_error_line": None, "notes": "",
        })
    (dest / "subset.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False), encoding="utf-8")
    # curated: cover each symbol class
    out, need = [], ["greek", "trig", "sqrt", "pm", "ineq", "frac", "subscript", "power"]
    used = set()
    for tag in need * 3:
        for e in entries:
            if e["id"] not in used and tag in e["symbols"]:
                used.add(e["id"]); out.append(e); break
        if len(out) >= n_samples:
            break
    res = []
    for e in out:
        dst = SAMPLES / "expressions" / f"{e['id']}.jpg"
        img = Image.open(ROOT / e["file"])
        # expression images are tiny; upscale for readability, keep aspect
        if max(img.size) < 600:
            s = 600 / max(img.size)
            img = img.resize((round(img.size[0] * s), round(img.size[1] * s)), Image.LANCZOS)
        save_jpeg(img, dst)
        res.append({**e, "file": dst.relative_to(ROOT).as_posix()})
    print(f"{prefix}: {len(rows)} rows, {len(entries)} saved raw, {len(res)} curated samples")
    return res


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip", nargs="*", default=[])
    a = ap.parse_args()
    SAMPLES.mkdir(parents=True, exist_ok=True)
    old = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else []
    keep = [e for e in old if e.get("synthetic")]  # synthetic pages are owned by make_pages.py
    new: list[dict] = []
    if "fermat" not in a.skip:
        new += fermat(n_raw=100, n_samples=22, seed=a.seed)
    if "crohme" not in a.skip:
        new += expressions("Neeze/CROHME-full", "data/2019-00000-of-00001.parquet", "label", "crohme2019",
                           "CROHME 2019 test set via Neeze/CROHME-full (research use; CROHME licence)",
                           n_raw=150, n_samples=12, seed=a.seed)
    if "mathwriting" not in a.skip:
        new += expressions("deepcopy/MathWriting-human",
                           "data/test-00000-of-00001-694f317d8b634199.parquet", "latex", "mathwriting",
                           "MathWriting human test split (Google, CC BY-NC-SA 4.0) via deepcopy/MathWriting-human",
                           n_raw=150, n_samples=10, seed=a.seed)
    MANIFEST.write_text(json.dumps(keep + new, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"manifest: {len(keep)} synthetic + {len(new)} real = {len(keep) + len(new)} entries -> {MANIFEST}")


if __name__ == "__main__":
    sys.exit(main())
