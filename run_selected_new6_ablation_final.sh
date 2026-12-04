#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Final NIR-LoRA ablation runner for selected high-risk patients
# ------------------------------------------------------------
# Final method alignment:
#   Ours-Full = Uniform-KL Impair + CE/KD Repair + PCGrad + Fisher-Anchor + LoRA
#   NO Projection Head / NO Representation constraints.
#
# Default patients: 33 53 44 105 125 104
# Default variants: w/o Repair, w/o KD, w/o PCGrad, w/o Fisher-Anchor
# Optional: RUN_FULL=1 to rerun Ours-Full with the same ablation script.
# ============================================================

cd "$(dirname "$0")"
mkdir -p logs/unlearn log1/artifacts

GPU_ID="${GPU_ID:-1}"
PATIENTS="${PATIENTS:-33 53 44 105 125 104}"
ABLATION_EPOCHS="${ABLATION_EPOCHS:-150}"

RUN_FULL="${RUN_FULL:-0}"
RUN_WO_REPAIR="${RUN_WO_REPAIR:-1}"
RUN_WO_KD="${RUN_WO_KD:-1}"
RUN_WO_PCGRAD="${RUN_WO_PCGRAD:-1}"
RUN_WO_FISHER_ANCHOR="${RUN_WO_FISHER_ANCHOR:-1}"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA_ROOT="${DATA_ROOT:-./data/all_data_cache_s4}"
export BASE_MODEL_PATH="${BASE_MODEL_PATH:-./log1/base_c2_cache_s4_pre10_meta15_b16_0531_paper_best.pth}"

# Shared final Ours-Full profile.
export UNLEARN_SEED="${UNLEARN_SEED:-42}"
export UNLEARN_CLASS_NUM="${UNLEARN_CLASS_NUM:-2}"
export UNLEARN_NUM_LAYERS="${UNLEARN_NUM_LAYERS:-6}"
export UNLEARN_LR="${UNLEARN_LR:-2e-5}"
export UNLEARN_BATCH_SIZE="${UNLEARN_BATCH_SIZE:-2}"
export UNLEARN_EVAL_BATCH_SIZE="${UNLEARN_EVAL_BATCH_SIZE:-16}"
export UNLEARN_EVAL_SAMPLE_CAP="${UNLEARN_EVAL_SAMPLE_CAP:-1000}"
export UNLEARN_NUM_WORKERS="${UNLEARN_NUM_WORKERS:-0}"
export UNLEARN_PIN_MEMORY="${UNLEARN_PIN_MEMORY:-0}"
export UNLEARN_RETAIN_FLOOR="${UNLEARN_RETAIN_FLOOR:-0.80}"
export UNLEARN_EVAL_EVERY="${UNLEARN_EVAL_EVERY:-2}"
export UNLEARN_MIA_MAX_SAMPLES="${UNLEARN_MIA_MAX_SAMPLES:-1000}"
export UNLEARN_CONF_MAX_SAMPLES="${UNLEARN_CONF_MAX_SAMPLES:-1000}"
export UNLEARN_USE_LORA=1
export UNLEARN_TARGET_MIA="${UNLEARN_TARGET_MIA:-0.52}"
export UNLEARN_FISHER_BATCHES="${UNLEARN_FISHER_BATCHES:-10}"
export UNLEARN_K_FORGET="${UNLEARN_K_FORGET:-1}"
export UNLEARN_K_FORGET_MAX="${UNLEARN_K_FORGET_MAX:-1}"
export UNLEARN_K_FORGET_WARMUP="${UNLEARN_K_FORGET_WARMUP:-1}"
export UNLEARN_FORGET_WARMUP_EPOCHS="${UNLEARN_FORGET_WARMUP_EPOCHS:-2}"
export UNLEARN_FORGET_REPEAT="${UNLEARN_FORGET_REPEAT:-1}"
export UNLEARN_ADAPTIVE_K_FORGET="${UNLEARN_ADAPTIVE_K_FORGET:-0}"
export UNLEARN_LAM_NG=0.0

# IMPORTANT: final method does not use Projection Head or representation constraints.
export UNLEARN_USE_REP_HOOKS=0
export UNLEARN_TRAIN_PROJ_HEAD=0
export UNLEARN_LAM_REP_RETAIN=0.0
export UNLEARN_LAM_REP_FORGET=0.0

STAMP_GROUP="$(date +%Y%m%d_%H%M%S)"
export UNLEARN_SUMMARY_CSV="./log1/artifacts/final_ablation_selected_gpu${GPU_ID}_${STAMP_GROUP}.csv"
DRIVER_LOG="logs/unlearn/final_ablation_selected_gpu${GPU_ID}_${STAMP_GROUP}_driver.log"

run_one () {
    local IDX="$1"
    local SLUG="$2"
    local METHOD="$3"
    local USE_REPAIR="$4"
    local USE_PCGRAD="$5"
    local USE_FISHER="$6"
    local LAM_CE="$7"
    local LAM_KD="$8"
    local LAM_ANCHOR="$9"

    local STAMP RUN_NAME LOG_FILE
    STAMP="$(date +%Y%m%d_%H%M%S)"
    RUN_NAME="idx${IDX}_final_ablation_${SLUG}_gpu${GPU_ID}_${STAMP}"
    LOG_FILE="logs/unlearn/${RUN_NAME}.log"

    echo "============================================================"
    echo "[RUN] idx=${IDX}, variant=${METHOD}, epochs=${ABLATION_EPOCHS}, gpu=${GPU_ID}"
    echo "[LOG] ${LOG_FILE}"
    echo "============================================================"

    UNLEARN_FORGET_INDEX="$IDX" \
    UNLEARN_EPOCHS="$ABLATION_EPOCHS" \
    UNLEARN_METHOD="$METHOD" \
    UNLEARN_RUN_NAME="$RUN_NAME" \
    UNLEARN_USE_REPAIR="$USE_REPAIR" \
    UNLEARN_USE_PCGRAD="$USE_PCGRAD" \
    UNLEARN_USE_FISHER="$USE_FISHER" \
    UNLEARN_LAM_CE="$LAM_CE" \
    UNLEARN_LAM_KD="$LAM_KD" \
    UNLEARN_LAM_ANCHOR="$LAM_ANCHOR" \
    python -u unlearning2_ablation_nonv2.py > "$LOG_FILE" 2>&1

    echo "[DONE] idx=${IDX}, variant=${METHOD}"
}

{
    echo "Final ablation starts."
    echo "PATIENTS=${PATIENTS}"
    echo "GPU_ID=${GPU_ID}"
    echo "ABLATION_EPOCHS=${ABLATION_EPOCHS}"
    echo "SUMMARY=${UNLEARN_SUMMARY_CSV}"
    echo "RepConstraints disabled globally: USE_REP_HOOKS=${UNLEARN_USE_REP_HOOKS}, TRAIN_PROJ_HEAD=${UNLEARN_TRAIN_PROJ_HEAD}"

    for IDX in ${PATIENTS}; do
        if [[ "$RUN_FULL" == "1" ]]; then
            run_one "$IDX" "full" "Ours-Full" 1 1 1 0.5 1.0 0.0001
        fi
        if [[ "$RUN_WO_REPAIR" == "1" ]]; then
            # Fully skip repair branch; no PCGrad because no repair gradient exists.
            run_one "$IDX" "wo_repair" "Ours-w/o-Repair" 0 0 1 0.0 0.0 0.0001
        fi
        if [[ "$RUN_WO_KD" == "1" ]]; then
            run_one "$IDX" "wo_kd" "Ours-w/o-KD" 1 1 1 0.5 0.0 0.0001
        fi
        if [[ "$RUN_WO_PCGRAD" == "1" ]]; then
            run_one "$IDX" "wo_pcgrad" "Ours-w/o-PCGrad" 1 0 1 0.5 1.0 0.0001
        fi
        if [[ "$RUN_WO_FISHER_ANCHOR" == "1" ]]; then
            run_one "$IDX" "wo_fisher_anchor" "Ours-w/o-Fisher-Anchor" 1 1 0 0.5 1.0 0.0
        fi
    done

    echo "Final ablation finished."
    echo "Summary CSV: ${UNLEARN_SUMMARY_CSV}"
    echo "Driver log: ${DRIVER_LOG}"
} | tee "$DRIVER_LOG"
