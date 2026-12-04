#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT="${PCIRU_ROOT:-$(cd "$HERE/../.." && pwd)}"
MODE=${1:-smoke}
case "$MODE" in
  smoke) IDS='33';;
  pilot) IDS='33 44 53 104 105 125';;
  *) echo 'Usage: bash run.sh smoke|pilot'; exit 2;;
esac
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export TEMPORAL_STRIDE=1 MAX_FRAMES=0
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export DATA_ROOT="${DATA_ROOT:-$ROOT/data/all_data_cache_s4}"
export BASE_MODEL_PATH="${BASE_MODEL_PATH:-$ROOT/log1/base_c2_cache_s4_pre10_meta15_b16_0531_paper_best.pth}"
STAMP=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
OUT="${HERE}/results/${MODE}_${STAMP}_$$"
mkdir -p "$OUT"
cd "$ROOT"
START=$(date +%s)
echo "北京时间开始: $(TZ=Asia/Shanghai date '+%F %T %Z')" | tee "$OUT/run.log"
set +e
python -u "$HERE/evaluate.py" --root "$ROOT" --manifest "$HERE/manifest_candidates.csv" --patients $IDS --mode "$MODE" --out "$OUT" 2>&1 | tee -a "$OUT/run.log"
RC=${PIPESTATUS[0]}
set -e
echo "北京时间结束: $(TZ=Asia/Shanghai date '+%F %T %Z'); 总秒数: $(($(date +%s)-START)); exit=$RC" | tee -a "$OUT/run.log"
echo "结果: $OUT"
exit "$RC"
