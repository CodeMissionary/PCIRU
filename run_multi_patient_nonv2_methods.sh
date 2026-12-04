#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Multi-patient native-budget comparison runner (NON-v2)
# - Reuses the existing unlearning_compare_methods.py unchanged
# - Reuses the existing unlearning2_with_method_epoch_timing.py unchanged
# - Keeps the existing CSV generation logic unchanged
# - FineTune-LoRA is limited to 20 epochs to avoid excessive runtime
#
# Default patients exclude idx6 because idx6 has already been completed.
# Examples:
#   GPU_ID=1 bash ./run_multi_patient_nonv2_methods.sh
#   GPU_ID=1 PATIENTS="0 2 8" bash ./run_multi_patient_nonv2_methods.sh
#   GPU_ID=1 PATIENTS="0 2 6 8" RUN_FINETUNE=0 bash ./run_multi_patient_nonv2_methods.sh
# ============================================================

cd "$(dirname "$0")"
mkdir -p logs/unlearn log1/artifacts

GPU_ID="${GPU_ID:-1}"
PATIENTS="${PATIENTS:-0 2 8}"

RUN_ORIGINAL="${RUN_ORIGINAL:-1}"
RUN_FINETUNE="${RUN_FINETUNE:-1}"
RUN_NEGGRAD="${RUN_NEGGRAD:-1}"
RUN_KL="${RUN_KL:-1}"
RUN_OURS_FULL="${RUN_OURS_FULL:-1}"

# Method-specific maximum epochs.
# Ours-Full may stop earlier when its original early-stop condition is met.
FINETUNE_EPOCHS="${FINETUNE_EPOCHS:-20}"
NEGGRAD_EPOCHS="${NEGGRAD_EPOCHS:-80}"
KL_EPOCHS="${KL_EPOCHS:-80}"
OURS_EPOCHS="${OURS_EPOCHS:-80}"

STAMP_GROUP="$(date +%Y%m%d_%H%M%S)"
SUMMARY="./log1/artifacts/multi_patient_nonv2_gpu${GPU_ID}_${STAMP_GROUP}.csv"
DRIVER_LOG="logs/unlearn/multi_patient_nonv2_gpu${GPU_ID}_${STAMP_GROUP}_driver.log"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA_ROOT="${DATA_ROOT:-$PWD/data/all_data_cache_s4}"
export BASE_MODEL_PATH="${BASE_MODEL_PATH:-$PWD/log1/base_c2_cache_s4_pre10_meta15_b16_0531_paper_best.pth}"

# Shared native-budget protocol. CSV generation remains inside the existing Python scripts.
export UNLEARN_SEED=42
export UNLEARN_LR=2e-5
export UNLEARN_BATCH_SIZE=2
export UNLEARN_EVAL_BATCH_SIZE=16
export UNLEARN_EVAL_SAMPLE_CAP=1000
export UNLEARN_RETAIN_FLOOR=0.80
export UNLEARN_RETAIN_PATIENCE=4
export UNLEARN_EVAL_EVERY=2
export UNLEARN_MIA_MAX_SAMPLES=1000
export UNLEARN_CONF_MAX_SAMPLES=1000
export UNLEARN_USE_LORA=1
export UNLEARN_SUMMARY_CSV="$SUMMARY"

run_one () {
    local IDX="$1"
    local MODE="$2"
    local METHOD="$3"
    local EPOCHS="$4"
    local STAMP
    STAMP="$(date +%Y%m%d_%H%M%S)"
    local RUN_NAME="idx${IDX}_${MODE}_nonv2_gpu${GPU_ID}_${STAMP}"
    local LOG_FILE="logs/unlearn/${RUN_NAME}.log"

    echo "============================================================"
    echo "Start idx=${IDX}, mode=${MODE}, method=${METHOD}, epochs=${EPOCHS}, physical_gpu=${GPU_ID}"
    echo "Log: ${LOG_FILE}"
    echo "============================================================"

    UNLEARN_FORGET_INDEX="$IDX" \
    UNLEARN_EPOCHS="$EPOCHS" \
    UNLEARN_BASELINE_MODE="$MODE" \
    UNLEARN_METHOD="$METHOD" \
    UNLEARN_RUN_NAME="$RUN_NAME" \
    python -u unlearning_compare_methods.py > "$LOG_FILE" 2>&1

    echo "Finished idx=${IDX}, mode=${MODE}"
}

for IDX in $PATIENTS
do
    echo "################################################################"
    echo "# Patient experiment starts: forget_index=${IDX}"
    echo "################################################################"

    if [[ "$RUN_ORIGINAL" == "1" ]]; then
        run_one "$IDX" original Original 0
    fi

    if [[ "$RUN_FINETUNE" == "1" ]]; then
        run_one "$IDX" finetune FineTune-LoRA-20ep "$FINETUNE_EPOCHS"
    fi

    if [[ "$RUN_NEGGRAD" == "1" ]]; then
        run_one "$IDX" neggrad NegGrad-LoRA "$NEGGRAD_EPOCHS"
    fi

    if [[ "$RUN_KL" == "1" ]]; then
        run_one "$IDX" kl KL-LoRA "$KL_EPOCHS"
    fi

    if [[ "$RUN_OURS_FULL" == "1" ]]; then
        # Stable Ours-Full profile aligned with the prior oldgood-style run.
        export UNLEARN_TARGET_MIA=0.52
        export UNLEARN_USE_FISHER=1
        export UNLEARN_FISHER_BATCHES=10
        export UNLEARN_USE_PCGRAD=1
        export UNLEARN_USE_REP_HOOKS=1
        export UNLEARN_K_FORGET=1
        export UNLEARN_K_FORGET_MAX=1
        export UNLEARN_K_FORGET_WARMUP=1
        export UNLEARN_FORGET_WARMUP_EPOCHS=2
        export UNLEARN_FORGET_REPEAT=1
        export UNLEARN_ADAPTIVE_K_FORGET=0
        export UNLEARN_LAM_NG=0.0
        export UNLEARN_LAM_CE=0.5
        export UNLEARN_LAM_KD=1.0
        export UNLEARN_LAM_ANCHOR=0.0001
        export UNLEARN_LAM_REP_RETAIN=0.2
        export UNLEARN_LAM_REP_FORGET=0.05
        run_one "$IDX" ours_full Ours-Full "$OURS_EPOCHS"
    fi

done

echo "All selected multi-patient NON-v2 methods finished."
echo "Summary CSV: $SUMMARY"
