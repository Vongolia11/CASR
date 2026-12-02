#!/usr/bin/env bash
set -euo pipefail
# Run: PYTHONNOUSERSITE=1 bash benchmarks/trivia_hotpot_gpu/run_benchmark.sh "$PWD" 24
ROOT="$(realpath "${1:?need project root}")"
N="${2:-24}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$ROOT"
OUT="$ROOT/benchmarks/gpu_outputs_n${N}"
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT/questions" "$OUT/results"
test -f "$PROJECT/casr/llada_trace_backend.py" || {
 echo "ERROR: Missing $PROJECT/casr/llada_trace_backend.py" >&2;exit 2;
}
python "$HERE/scripts/prepare_questions.py" --root "$ROOT" --out "$OUT/questions" --n "$N" --warmup 2
for DS in triviaqa hotpotqa;do
  python "$HERE/scripts/benchmark_qa.py" \
    --project "$PROJECT" --questions-dir "$OUT/questions" --dataset "$DS" \
    --out "$OUT/$DS" --gen-length 128 --block-length 32
 done
python "$HERE/scripts/build_summary.py" --root "$OUT" --out "$OUT/results"
cp "$OUT/CASR_TRIVIA_HOTPOT_GPU_BENCH_RESULTS.zip" "$ROOT/CASR_TRIVIA_HOTPOT_GPU_BENCH_RESULTS.zip"
echo "UPLOAD ONE FILE: $ROOT/CASR_TRIVIA_HOTPOT_GPU_BENCH_RESULTS.zip"
