#!/usr/bin/env bash
set -euo pipefail

# Run a small real MMFakeBench sample set.
# Defaults run 2 samples per label, 8 samples total.
# Set MMFAKE_DATASET_ROOT before running, or append extra run.py args.

cd "$(dirname "$0")/.."

: "${T2AGENT_BACKEND:=qwen3-vl-flash}"
: "${MMFAKE_DATASET_ROOT:=}"
: "${MMFAKE_DATASET_JSON:=MMFakeBench_val.json}"
: "${MMFAKE_LABEL_RANGES:=original:0-1,textual_veracity_distortion:0-1,visual_veracity_distortion:0-1,mismatch:0-1}"
: "${MMFAKE_ANSWER_PATH:=outputs/answers/mmfake_samples}"
: "${MMFAKE_LOG_PATH:=outputs/logs/mmfake_samples}"
: "${MMFAKE_QUIET:=0}"
: "${MMFAKE_PROGRESS:=1}"

if [ -z "$MMFAKE_DATASET_ROOT" ]; then
  echo "MMFAKE_DATASET_ROOT is required." >&2
  echo "Example: MMFAKE_DATASET_ROOT=/path/to/MMFakeBench_val bash scripts/run_mmfake_samples.sh" >&2
  exit 1
fi

python run.py \
  --backend "$T2AGENT_BACKEND" \
  --dataset_root "$MMFAKE_DATASET_ROOT" \
  --dataset_json "$MMFAKE_DATASET_JSON" \
  --label_ranges "$MMFAKE_LABEL_RANGES" \
  --answer_path "$MMFAKE_ANSWER_PATH" \
  --log_path "$MMFAKE_LOG_PATH" \
  --quiet "$MMFAKE_QUIET" \
  --progress "$MMFAKE_PROGRESS" \
  "$@"
