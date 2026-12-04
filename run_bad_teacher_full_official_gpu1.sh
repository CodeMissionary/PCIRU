#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# BadTeacher-Full-Official runner
# ------------------------------------------------------------
# Official-style Bad Teaching baseline:
#   good teacher = frozen original model
#   bad teacher  = frozen randomly initialized model
#   student      = original model, full-parameter update
#
# Default objective:
#   forget: KL(bad_teacher || student)
#   retain: KL(good_teacher || student)
#
# Default BADTEACHER_GAMMA_CE=0.0 keeps the objective close to the original
# bad-teaching formulation. You may set BADTEACHER_GAMMA_CE>0 only as an
# extra stabilized variant, not as the official baseline.
# ============================================================

cd "$(dirname "$0")"
mkdir -p logs/unlearn log1/artifacts

GPU_ID="${GPU_ID:-1}"
PATIENTS="${PATIENTS:-2 6 8 33 44 53 104 105 125}"
BADTEACHER_EPOCHS="${BADTEACHER_EPOCHS:-150}"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA_ROOT="${DATA_ROOT:-./data/all_data_cache_s4}"
export BASE_MODEL_PATH="${BASE_MODEL_PATH:-./log1/base_c2_cache_s4_pre10_meta15_b16_0531_paper_best.pth}"

export UNLEARN_SEED="${UNLEARN_SEED:-42}"
export UNLEARN_CLASS_NUM="${UNLEARN_CLASS_NUM:-2}"
export UNLEARN_NUM_LAYERS="${UNLEARN_NUM_LAYERS:-6}"

# Full-parameter baseline. Keep LR small.
export UNLEARN_LR="${UNLEARN_LR:-2e-6}"
export UNLEARN_BATCH_SIZE="${UNLEARN_BATCH_SIZE:-2}"
export UNLEARN_EVAL_BATCH_SIZE="${UNLEARN_EVAL_BATCH_SIZE:-16}"
export UNLEARN_EVAL_SAMPLE_CAP="${UNLEARN_EVAL_SAMPLE_CAP:-1000}"
export UNLEARN_NUM_WORKERS="${UNLEARN_NUM_WORKERS:-0}"
export UNLEARN_PIN_MEMORY="${UNLEARN_PIN_MEMORY:-0}"
export UNLEARN_RETAIN_FLOOR="${UNLEARN_RETAIN_FLOOR:-0.80}"
export UNLEARN_EVAL_EVERY="${UNLEARN_EVAL_EVERY:-2}"
export UNLEARN_MIA_MAX_SAMPLES="${UNLEARN_MIA_MAX_SAMPLES:-1000}"
export UNLEARN_CONF_MAX_SAMPLES="${UNLEARN_CONF_MAX_SAMPLES:-1000}"

# BadTeacher objective.
export BADTEACHER_T="${BADTEACHER_T:-4.0}"
export BADTEACHER_LAM_FORGET="${BADTEACHER_LAM_FORGET:-0.1}"
export BADTEACHER_ALPHA_KD="${BADTEACHER_ALPHA_KD:-1.0}"
export BADTEACHER_GAMMA_CE="${BADTEACHER_GAMMA_CE:-0.0}"
export BADTEACHER_RETAIN_BATCHES_PER_EPOCH="${BADTEACHER_RETAIN_BATCHES_PER_EPOCH:-0}"
export BADTEACHER_BAD_SEED="${BADTEACHER_BAD_SEED:-123}"
export BADTEACHER_SELECT="${BADTEACHER_SELECT:-last}"

STAMP_GROUP="$(date +%Y%m%d_%H%M%S)"
export UNLEARN_SUMMARY_CSV="./log1/artifacts/bad_teacher_full_official_selected_gpu${GPU_ID}_${STAMP_GROUP}.csv"
DRIVER_LOG="logs/unlearn/bad_teacher_full_official_selected_gpu${GPU_ID}_${STAMP_GROUP}_driver.log"

{
    echo "BadTeacher-Full-Official starts."
    echo "PATIENTS=${PATIENTS}"
    echo "GPU_ID=${GPU_ID}"
    echo "BADTEACHER_EPOCHS=${BADTEACHER_EPOCHS}"
    echo "SUMMARY=${UNLEARN_SUMMARY_CSV}"
    echo "UNLEARN_LR=${UNLEARN_LR}"
    echo "BADTEACHER_T=${BADTEACHER_T}"
    echo "BADTEACHER_LAM_FORGET=${BADTEACHER_LAM_FORGET}"
    echo "BADTEACHER_ALPHA_KD=${BADTEACHER_ALPHA_KD}"
    echo "BADTEACHER_GAMMA_CE=${BADTEACHER_GAMMA_CE}"
    echo "BADTEACHER_SELECT=${BADTEACHER_SELECT}"

    for IDX in ${PATIENTS}; do
        STAMP="$(date +%Y%m%d_%H%M%S)"
        RUN_NAME="idx${IDX}_bad_teacher_full_official_gpu${GPU_ID}_${STAMP}"
        LOG_FILE="logs/unlearn/${RUN_NAME}.log"

        echo "============================================================"
        echo "[RUN] idx=${IDX}, method=BadTeacher-Full-Official, epochs=${BADTEACHER_EPOCHS}, gpu=${GPU_ID}"
        echo "[LOG] ${LOG_FILE}"
        echo "============================================================"

        UNLEARN_FORGET_INDEX="$IDX" \
        UNLEARN_EPOCHS="$BADTEACHER_EPOCHS" \
        UNLEARN_METHOD="BadTeacher-Full-Official" \
        UNLEARN_RUN_NAME="$RUN_NAME" \
        python -u unlearning2_bad_teacher_full_official.py > "$LOG_FILE" 2>&1

        echo "[DONE] idx=${IDX}, method=BadTeacher-Full-Official"
    done

    echo "BadTeacher-Full-Official finished."
    echo "Summary CSV: ${UNLEARN_SUMMARY_CSV}"
    echo "Driver log: ${DRIVER_LOG}"
} | tee "$DRIVER_LOG"
