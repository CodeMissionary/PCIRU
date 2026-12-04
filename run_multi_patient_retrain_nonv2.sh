#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Optional multi-patient Retrain-Full runner (NON-v2)
# Retrain is expensive, so the default runs only idx0 and idx8.
# idx6 was already completed previously.
#
# Examples:
#   GPU_ID=1 bash ./run_multi_patient_retrain_nonv2.sh
#   GPU_ID=1 PATIENTS="0 8" bash ./run_multi_patient_retrain_nonv2.sh
# ============================================================

cd "$(dirname "$0")"
mkdir -p logs/unlearn log1/artifacts log1/retrain_views

GPU_ID="${GPU_ID:-1}"
PATIENTS="${PATIENTS:-0 8}"
STAMP_GROUP="$(date +%Y%m%d_%H%M%S)"
SUMMARY="./log1/artifacts/multi_patient_retrain_nonv2_gpu${GPU_ID}_${STAMP_GROUP}.csv"

for IDX in $PATIENTS
do
    STAMP="$(date +%Y%m%d_%H%M%S)"
    RUN_NAME="idx${IDX}_retrain_full_nonv2_gpu${GPU_ID}_${STAMP}"
    LOG_FILE="logs/unlearn/${RUN_NAME}.log"

    echo "============================================================"
    echo "Start Retrain-Full idx=${IDX}, physical_gpu=${GPU_ID}"
    echo "Log: ${LOG_FILE}"
    echo "============================================================"

    CUDA_VISIBLE_DEVICES="$GPU_ID" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    DATA_ROOT="${DATA_ROOT:-$PWD/data/all_data_cache_s4}" \
    BASE_MODEL_PATH="${BASE_MODEL_PATH:-$PWD/log1/base_c2_cache_s4_pre10_meta15_b16_0531_paper_best.pth}" \
    UNLEARN_BASELINE_MODE=retrain \
    UNLEARN_METHOD=Retrain-Full \
    UNLEARN_FORGET_INDEX="$IDX" \
    UNLEARN_RUN_NAME="$RUN_NAME" \
    UNLEARN_SUMMARY_CSV="$SUMMARY" \
    UNLEARN_SEED=42 \
    UNLEARN_CLASS_NUM=2 \
    UNLEARN_NUM_LAYERS=6 \
    UNLEARN_BATCH_SIZE=2 \
    UNLEARN_EVAL_BATCH_SIZE=16 \
    UNLEARN_EVAL_SAMPLE_CAP=1000 \
    UNLEARN_MIA_MAX_SAMPLES=1000 \
    UNLEARN_CONF_MAX_SAMPLES=1000 \
    RETRAIN_SCRIPT=./retrain_full_from_train2_fixed.py \
    RETRAIN_ORIGINAL_TRAIN_SCRIPT=./train2_fixed.py \
    RETRAIN_SOURCE_CACHE_ROOT="${DATA_ROOT:-$PWD/data/all_data_cache_s4}" \
    RETRAIN_VIEW_PARENT=./log1/retrain_views \
    RETRAIN_LOG_DIR=./log1 \
    RETRAIN_PRETRAIN_EPOCHS=10 \
    RETRAIN_META_EPOCHS=15 \
    RETRAIN_TRAIN_BATCH_SIZE=16 \
    RETRAIN_EVAL_BATCH_SIZE=16 \
    RETRAIN_NUM_WORKERS=4 \
    RETRAIN_PIN_MEMORY=1 \
    RETRAIN_LR_ADAPTER=1e-5 \
    RETRAIN_USE_CMVN=1 \
    RETRAIN_USE_AUGMENT=1 \
    RETRAIN_USE_LABEL_SMOOTHING=1 \
    RETRAIN_LABEL_SMOOTHING=0.05 \
    RETRAIN_RUN_THRESHOLD_SEARCH=0 \
    RETRAIN_META_BODY_TRAIN=1 \
    python -u unlearning_compare_methods.py > "$LOG_FILE" 2>&1

    echo "Finished Retrain-Full idx=${IDX}"
done

echo "All selected Retrain-Full runs finished."
echo "Summary CSV: $SUMMARY"
