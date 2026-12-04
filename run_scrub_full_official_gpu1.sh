#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export DATA_ROOT="${DATA_ROOT:-$PWD/data/all_data_cache_s4}"
export BASE_MODEL_PATH="${BASE_MODEL_PATH:-$PWD/log1/base_c2_cache_s4_pre10_meta15_b16_0531_paper_best.pth}"

GPU_ID="${GPU_ID:-1}"
PATIENTS="${PATIENTS:-2 6 8 33 44 53 104 105 125}"
SCRUB_EPOCHS="${SCRUB_EPOCHS:-150}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export UNLEARN_EPOCHS="${SCRUB_EPOCHS}"
export UNLEARN_METHOD="${UNLEARN_METHOD:-SCRUB-Full}"
export UNLEARN_LR="${UNLEARN_LR:-2e-5}"
export UNLEARN_BATCH_SIZE="${UNLEARN_BATCH_SIZE:-2}"
export UNLEARN_EVAL_BATCH_SIZE="${UNLEARN_EVAL_BATCH_SIZE:-16}"
export UNLEARN_EVAL_SAMPLE_CAP="${UNLEARN_EVAL_SAMPLE_CAP:-1000}"
export UNLEARN_EVAL_EVERY="${UNLEARN_EVAL_EVERY:-2}"
export UNLEARN_MIA_MAX_SAMPLES="${UNLEARN_MIA_MAX_SAMPLES:-1000}"
export UNLEARN_CONF_MAX_SAMPLES="${UNLEARN_CONF_MAX_SAMPLES:-1000}"
export UNLEARN_RETAIN_FLOOR="${UNLEARN_RETAIN_FLOOR:-0.80}"
export UNLEARN_SEED="${UNLEARN_SEED:-42}"

# SCRUB hyperparameters. 0 means retain min-phase uses the same number of batches as the forget max-phase.
export SCRUB_T="${SCRUB_T:-4.0}"
export SCRUB_ALPHA_KL="${SCRUB_ALPHA_KL:-1.0}"
export SCRUB_GAMMA_CE="${SCRUB_GAMMA_CE:-1.0}"
export SCRUB_LAM_FORGET="${SCRUB_LAM_FORGET:-1.0}"
export SCRUB_RETAIN_BATCHES_PER_EPOCH="${SCRUB_RETAIN_BATCHES_PER_EPOCH:-0}"
# For original SCRUB-Full baseline, use last checkpoint. Set bestmia only if you want a separate SCRUB+selection variant.
export SCRUB_SELECT="${SCRUB_SELECT:-last}"

mkdir -p logs/unlearn log1/artifacts
SUMMARY_CSV="log1/artifacts/scrub_full_official_selected_gpu${GPU_ID}_${RUN_TAG}.csv"
export UNLEARN_SUMMARY_CSV="${SUMMARY_CSV}"

echo "============================================================"
echo "SCRUB-Full official-style baseline"
echo "GPU: ${GPU_ID}"
echo "Patients: ${PATIENTS}"
echo "Epochs: ${SCRUB_EPOCHS}"
echo "Summary: ${SUMMARY_CSV}"
echo "SCRUB_SELECT: ${SCRUB_SELECT}"
echo "============================================================"

for IDX in ${PATIENTS}; do
  echo
  echo "============================================================"
  echo "Running SCRUB-Full | idx ${IDX}"
  echo "============================================================"
  export UNLEARN_FORGET_INDEX="${IDX}"
  export UNLEARN_RUN_NAME="idx${IDX}_scrub_full_official_gpu${GPU_ID}_${RUN_TAG}"
  LOG_FILE="logs/unlearn/idx${IDX}_scrub_full_official_gpu${GPU_ID}_${RUN_TAG}.log"
  python -u unlearning2_scrub_full_official.py 2>&1 | tee "${LOG_FILE}"
done

echo
echo "[Done] Summary CSV: ${SUMMARY_CSV}"
