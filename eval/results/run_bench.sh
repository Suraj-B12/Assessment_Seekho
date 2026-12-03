#!/bin/bash
# sequential READ bench (GPU is shared; never run two models at once)
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
M=${1:-qwen3-vl:4b-instruct}; T=${2:-4bi}
$PY -u -m eval.ocr_bench run --set synth --model $M --no-second --tag synth_$T
$PY -u -m eval.ocr_bench run --set samples --only expressions --limit 12 --model $M --no-second --tag expr_$T
$PY -u -m eval.ocr_bench run --set samples --only pages/ --model $M --no-second --tag rendered_$T
$PY -u -m eval.ocr_bench run --set samples --only fermat --limit 8 --model $M --no-second --tag fermat_$T
echo BENCH_DONE
