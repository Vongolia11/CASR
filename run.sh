#!/usr/bin/env bash
set -euo pipefail
# Usage: bash run.sh [historical|full|smoke|analyze]
# Default: offline analysis of the prebundled original labeled exp2 traces.
cd "$(dirname "$0")"
MODE="${1:-historical}"
if [[ "$MODE" == historical ]]; then
  exec bash "$(dirname "$0")/run_historical.sh"
fi
case "$MODE" in
 smoke) N="${CASR_N:-8}";;
 full|analyze) N="${CASR_N:-200}";;
 *) echo 'Usage: bash run.sh [historical|smoke|full|analyze]' >&2;exit 2;;
esac
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
# Keep HF artifacts out of HOME by default; .gitignore excludes this cache.
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
mkdir -p "$HF_HOME"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
# Default all five; only chosen datasets are prepared/evaluated.
read -r -a DATASETS <<< "${CASR_DATASETS:-triviaqa hotpotqa csqa arc_easy sciq}"
if [[ "$MODE" == analyze ]]; then
  RUN_NAME="${CASR_RUN_NAME:-full_n${N}_seed20261123}"
else
  RUN_NAME="${CASR_RUN_NAME:-${MODE}_n${N}_seed20261123}"
fi
OUT="$PWD/runs/$RUN_NAME"
mkdir -p "$OUT"
if [[ "$MODE" != analyze ]]; then
  python -m portable.cohort --out "$OUT" --datasets "${DATASETS[@]}" --limit "$N"
  python -m portable.generate --cohort "$OUT/cohort.jsonl" --out "$OUT" \
    --datasets "${DATASETS[@]}" --model-id "${CASR_MODEL:-GSAI-ML/LLaDA-8B-Instruct}"
  # Generator has exited: judge is loaded in a fresh process so VRAM is reusable.
  python -m portable.label --cohort "$OUT/cohort.jsonl" --out "$OUT" \
    --datasets "${DATASETS[@]}" --judge-mode "${CASR_JUDGE_MODE:-qwen}" \
    --judge-id "${CASR_JUDGE_MODEL:-Qwen/Qwen3-8B}"
fi
python -m portable.analyze --root "$OUT" --datasets "${DATASETS[@]}"
python -m portable.package_results --root "$OUT" --out "$PWD/CASR_RESULTS_${RUN_NAME}.zip"
echo "SUCCESS: $PWD/CASR_RESULTS_${RUN_NAME}.zip"
