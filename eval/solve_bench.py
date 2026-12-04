"""Benchmark candidate SOLVE models on eval/problems_class10.json (33 NCERT Class 10 problems).

For each model config we ask for the SolveOut JSON (same prompt as production) and score:
  raw      : the model's own `solutions` equal the SymPy-verified answers (set comparison with SymPy, not strings)
  final    : after solve.check_ground_truth (SymPy override / formula recompute) - what the pipeline actually uses
  json_ok  : a valid SolveOut came back
and wall-clock latency. Proofs score on start/target being numerically equivalent.
Runs sequentially (the GPU is shared). Results cached by stepwiz.llm.

  .venv/Scripts/python.exe eval/solve_bench.py qwen3:8b:nothink qwen3:8b:think phi4-mini-reasoning:latest:think
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import sympy as sp  # noqa: E402

from stepwiz.groundtruth import from_solveout  # noqa: E402
from stepwiz.mathparse import numeric_equiv, values_equal  # noqa: E402
from stepwiz.schemas import Reading  # noqa: E402
from stepwiz.solve import ask_model, check_ground_truth  # noqa: E402


def sols_match(got: list[dict], expected: list[dict]) -> bool:
    exp = [{k: sp.sympify(v) for k, v in e.items()} for e in expected]
    if len(got) != len(exp):
        return False
    if all(len(e) == 1 for e in exp) and all(len(g) == 1 for g in got):
        # one unknown: judge the maths, not the label ("cos A" vs "cos_A")
        gv = [next(iter(g.values())) for g in got]
        return all(any(values_equal(v, w) for w in gv) for e in exp for v in e.values())
    for e in exp:
        if not any(all(any(gk.name == k and values_equal(gv, v) for gk, gv in g.items()) for k, v in e.items())
                   for g in got):
            return False
    return True


def score(p: dict, so) -> tuple[bool, bool]:
    gt = from_solveout(so, p["question_sympy"])
    if p["kind"] == "proof":
        ok = gt.start_expr is not None and gt.target_expr is not None and \
            numeric_equiv(gt.start_expr, gt.target_expr) is True
        gt2 = check_ground_truth(gt)
        return ok, gt2.verified == "sympy"
    raw = sols_match(gt.solutions, p["answers"])
    fin = sols_match(check_ground_truth(gt).solutions, p["answers"])
    return raw, fin


def run(config: str, probs: list[dict]) -> dict:
    if "@" in config:                       # "model:think@12" = first 12 problems only (slow configs)
        config, lim = config.split("@")
        probs = probs[: int(lim)]
    parts = config.split(":")
    think = None
    if parts[-1] in ("think", "nothink"):
        think = parts[-1] == "think"
        parts = parts[:-1]
    model = ":".join(parts)
    rows = []
    for p in probs:
        reading = Reading(question_text=p["question"], question_sympy=p["question_sympy"], lines=[])
        t0 = time.time()
        try:
            so = ask_model(reading, model=model, think=think, timeout=240)
            dt = time.time() - t0
            raw, fin = score(p, so)
            rows.append({"id": p["id"], "json_ok": True, "raw": raw, "final": fin, "secs": round(dt, 1),
                         "got": so.solutions if p["kind"] != "proof" else [so.start_expr, so.target_expr]})
        except Exception as e:
            rows.append({"id": p["id"], "json_ok": False, "raw": False, "final": False,
                         "secs": round(time.time() - t0, 1), "err": str(e)[:160]})
        r = rows[-1]
        print(f"  {config} {p['id']} raw={r['raw']} final={r['final']} {r['secs']}s {r.get('got', r.get('err'))}", flush=True)
    n = len(rows)
    secs = [r["secs"] for r in rows if r["secs"] >= 0.5] or [0.0]   # cache hits (0 s) are not latency
    return {"config": config, "n": n, "json_ok": sum(r["json_ok"] for r in rows), "raw": sum(r["raw"] for r in rows),
            "final": sum(r["final"] for r in rows), "p50": statistics.median(secs), "max": max(secs), "rows": rows}


def main() -> None:
    probs = json.loads((ROOT / "eval/problems_class10.json").read_text(encoding="utf-8"))
    configs = sys.argv[1:] or ["qwen3:8b:nothink", "qwen3:8b:think", "phi4-mini-reasoning:latest:think"]
    out_json = ROOT / "eval/results/solve_bench.json"
    results = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    for c in configs:
        print(f"== {c}", flush=True)
        results[c.split("@")[0]] = run(c, probs)
        out_json.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    write_md(results, probs)


def write_md(results: dict, probs: list[dict]) -> None:
    lines = ["# SOLVE model benchmark", "",
             f"{len(probs)} NCERT Class 10 problems across chapters 1-14 (`eval/problems_class10.json`); every expected",
             "answer was computed with SymPy. Scoring is a SymPy set comparison of the model's `solutions` (raw), and",
             "of the ground truth after `solve.check_ground_truth` (final: SymPy re-solves the question equations",
             "or recomputes from the canonical formula and overrides the model). Latency is wall-clock on the local",
             "RTX 4050 (6 GB), sequential, GPU shared with other work; cache hits are excluded from latency.", "",
             "| model (think) | valid JSON | raw correct | final correct | p50 s | max s |",
             "|---|---|---|---|---|---|"]
    for c, r in results.items():
        live = [x["secs"] for x in r["rows"] if x["secs"] >= 0.5] or [0.0]
        r["p50"], r["max"] = statistics.median(live), max(live)
        lines.append(f"| {c} | {r['json_ok']}/{r['n']} | {r['raw']}/{r['n']} | {r['final']}/{r['n']} | {r['p50']:.1f} | {r['max']:.1f} |")
    lines += ["", "## Decision", "",
              "- **Default for stage `solve`: `qwen3:8b`, thinking OFF** (`solve(reading, think=False)` is the default). Alone",
              "  it is 21/33 raw: it slips on arithmetic (a_20 = 79, S_20 = 250, roots of 6x² − 7x − 3). The pipeline uses the",
              "  ground truth AFTER SymPy, which re-solves the question equations or recomputes from a standard formula: 31/33.",
              "- Thinking ON is more accurate (10/10 raw on P01-P10) but p50 is about 86 s on the shared 6 GB GPU, and in the",
              "  end-to-end S01 run it hit the 300 s timeout. Too slow for the <90 s budget. Use `think=None` only on a free GPU.",
              "- End to end (real model, S01 page): SymPy overrode the model's n = 15 to 16; diagnosis = error L2, ECF [3,4,5],",
              "  AP_NTH_TERM, false_formula, matching the label.",
              "- `phi4-mini-reasoning` is unusable here: it ignores the JSON schema (8/15 valid, 0/15 correct) and the",
              "  Ollama build rejects `think`.",
              "- Remaining misses with thinking off: P11 (timeout), P31 (grouped-data mode, which has no equation for SymPy to check).",
              "- `qwen3:8b:think` ran on problems P01-P10 only (GPU time); the other configs cover their listed n."]
    lines += ["", "## Per-problem (raw / final)", "", "| id | " + " | ".join(results) + " |",
              "|---|" + "---|" * len(results)]
    for i, p in enumerate(probs):
        cells = []
        for c, r in results.items():
            row = next((x for x in r["rows"] if x["id"] == p["id"]), None)
            cells.append("—" if row is None else f"{'✓' if row['raw'] else '✗'} / {'✓' if row['final'] else '✗'} ({row['secs']}s)")
        lines.append(f"| {p['id']} | " + " | ".join(cells) + " |")
    (ROOT / "eval/results/solve_bench.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] == ["--rescore"]:     # re-score cached model outputs with the current SymPy checks
        out_json = ROOT / "eval/results/solve_bench.json"
        res = json.loads(out_json.read_text(encoding="utf-8"))
        probs = {p["id"]: p for p in json.loads((ROOT / "eval/problems_class10.json").read_text(encoding="utf-8"))}
        for c, r in res.items():
            parts = c.split(":")
            think = None
            if parts[-1] in ("think", "nothink"):
                think, parts = parts[-1] == "think", parts[:-1]
            for row in r["rows"]:
                if not row["json_ok"]:
                    continue
                p = probs[row["id"]]
                so = ask_model(Reading(question_text=p["question"], question_sympy=p["question_sympy"], lines=[]),
                               model=":".join(parts), think=think, timeout=5)
                row["raw"], row["final"] = score(p, so)
            r["raw"], r["final"] = sum(x["raw"] for x in r["rows"]), sum(x["final"] for x in r["rows"])
        out_json.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        write_md(res, list(probs.values()))
    elif sys.argv[1:] == ["--md"]:
        write_md(json.loads((ROOT / "eval/results/solve_bench.json").read_text(encoding="utf-8")),
                 json.loads((ROOT / "eval/problems_class10.json").read_text(encoding="utf-8")))
    else:
        main()
