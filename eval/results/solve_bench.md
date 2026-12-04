# SOLVE model benchmark

33 NCERT Class 10 problems across chapters 1-14 (`eval/problems_class10.json`); every expected
answer was computed with SymPy. Scoring is a SymPy set comparison of the model's `solutions` (raw), and
of the ground truth after `solve.check_ground_truth` (final: SymPy re-solves the question equations
or recomputes from the canonical formula and overrides the model). Latency is wall-clock on the local
RTX 4050 (6 GB), sequential, GPU shared with other work; cache hits are excluded from latency.

| model (think) | valid JSON | raw correct | final correct | p50 s | max s |
|---|---|---|---|---|---|
| qwen3:8b:nothink | 32/33 | 21/33 | 31/33 | 55.6 | 242.7 |
| phi4-mini-reasoning:latest | 8/15 | 0/15 | 3/15 | 44.5 | 242.6 |
| qwen3:8b:think | 10/10 | 10/10 | 10/10 | 86.2 | 175.5 |

## Decision

- **Default for stage `solve`: `qwen3:8b`, thinking OFF** (`solve(reading, think=False)` is the default). Alone
  it is 21/33 raw: it slips on arithmetic (a_20 = 79, S_20 = 250, roots of 6x² − 7x − 3). The pipeline uses the
  ground truth AFTER SymPy, which re-solves the question equations or recomputes from a standard formula: 31/33.
- Thinking ON is more accurate (10/10 raw on P01-P10) but p50 is about 86 s on the shared 6 GB GPU, and in the
  end-to-end S01 run it hit the 300 s timeout. Too slow for the <90 s budget. Use `think=None` only on a free GPU.
- End to end (real model, S01 page): SymPy overrode the model's n = 15 to 16; diagnosis = error L2, ECF [3,4,5],
  AP_NTH_TERM, false_formula, matching the label.
- `phi4-mini-reasoning` is unusable here: it ignores the JSON schema (8/15 valid, 0/15 correct) and the
  Ollama build rejects `think`.
- Remaining misses with thinking off: P11 (timeout), P31 (grouped-data mode, which has no equation for SymPy to check).
- `qwen3:8b:think` ran on problems P01-P10 only (GPU time); the other configs cover their listed n.

## Per-problem (raw / final)

| id | qwen3:8b:nothink | phi4-mini-reasoning:latest | qwen3:8b:think |
|---|---|---|---|
| P01 | ✓ / ✓ (36.0s) | ✗ / ✗ (40.6s) | ✓ / ✓ (97.7s) |
| P02 | ✓ / ✓ (0.0s) | ✗ / ✗ (242.6s) | ✓ / ✓ (87.1s) |
| P03 | ✓ / ✓ (0.0s) | ✗ / ✗ (44.5s) | ✓ / ✓ (175.5s) |
| P04 | ✗ / ✓ (0.0s) | ✗ / ✗ (242.4s) | ✓ / ✓ (81.7s) |
| P05 | ✗ / ✓ (0.0s) | ✗ / ✓ (5.4s) | ✓ / ✓ (164.2s) |
| P06 | ✓ / ✓ (0.0s) | ✗ / ✓ (4.9s) | ✓ / ✓ (81.9s) |
| P07 | ✓ / ✓ (43.2s) | ✗ / ✓ (4.7s) | ✓ / ✓ (87.3s) |
| P08 | ✓ / ✓ (31.1s) | ✗ / ✗ (242.4s) | ✓ / ✓ (71.1s) |
| P09 | ✓ / ✓ (40.2s) | ✗ / ✗ (6.1s) | ✓ / ✓ (69.2s) |
| P10 | ✓ / ✓ (48.5s) | ✗ / ✗ (242.4s) | ✓ / ✓ (85.4s) |
| P11 | ✗ / ✗ (242.7s) | ✗ / ✗ (242.4s) | — |
| P12 | ✓ / ✓ (52.0s) | ✗ / ✗ (4.9s) | — |
| P13 | ✗ / ✓ (43.4s) | ✗ / ✗ (242.4s) | — |
| P14 | ✓ / ✓ (52.2s) | ✗ / ✗ (242.4s) | — |
| P15 | ✓ / ✓ (36.9s) | ✗ / ✗ (5.8s) | — |
| P16 | ✗ / ✓ (39.0s) | — | — |
| P17 | ✗ / ✓ (64.5s) | — | — |
| P18 | ✗ / ✓ (76.1s) | — | — |
| P19 | ✗ / ✓ (65.5s) | — | — |
| P20 | ✓ / ✓ (70.6s) | — | — |
| P21 | ✗ / ✓ (55.3s) | — | — |
| P22 | ✗ / ✓ (67.6s) | — | — |
| P23 | ✓ / ✓ (62.9s) | — | — |
| P24 | ✓ / ✓ (55.9s) | — | — |
| P25 | ✓ / ✓ (64.8s) | — | — |
| P26 | ✓ / ✓ (57.6s) | — | — |
| P27 | ✗ / ✓ (74.7s) | — | — |
| P28 | ✓ / ✓ (47.2s) | — | — |
| P29 | ✓ / ✓ (38.2s) | — | — |
| P30 | ✓ / ✓ (53.7s) | — | — |
| P31 | ✗ / ✗ (60.9s) | — | — |
| P32 | ✓ / ✓ (56.7s) | — | — |
| P33 | ✓ / ✓ (61.5s) | — | — |
