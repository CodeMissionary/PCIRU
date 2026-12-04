#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export TEMPORAL_STRIDE=1 MAX_FRAMES=0
MODE=${1:-}
STAMP=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$
OUT="$HERE/results/${MODE}_${STAMP}"
mkdir -p "$HERE/results" "$HERE/logs"
START=$(date +%s)
finish(){ local rc=$?; echo "北京时间结束: $(TZ=Asia/Shanghai date '+%F %T %Z'); 总秒数: $(($(date +%s)-START)); exit=$rc"; exit "$rc"; }
trap finish EXIT
echo "北京时间开始: $(TZ=Asia/Shanghai date '+%F %T %Z'); GPU=$CUDA_VISIBLE_DEVICES; mode=$MODE"
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
case "$MODE" in
  transfer) python transfer.py --out "$OUT" --reference-work "$HERE/../PCIRU_REBUTTAL_E02_E03/reference_work";;
  sens-validate) python validate_sensitivity.py --out "$OUT";;
  sens-smoke) python validate_sensitivity.py --out "$OUT" --smoke;;
  *) echo 'Usage: bash run.sh transfer|sens-validate|sens-smoke'; exit 2;;
esac
echo "结果: $OUT"
