#!/usr/bin/env bash
# 下一轮的主线：把双视角模型训满 40 轮。当前 v4 里最强的成员只训到 23 轮就早停（best ep17）。
#
# 用法（在 开发源码 目录下）：
#   nohup bash run_dual40.sh 2>&1 | tee logs/dual40.log &
#
# 预计：独占 GPU 约 40 分钟（57 s/epoch × 40）。
# 判据：缓存级准确率 > 74.46（现最强 d43）才算有效，否则不进入打包步骤。
set -uo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJ"
V=/root/autodl-tmp/work/venv/bin/python
INIT=/root/autodl-tmp/work/weights/videomae2_s.pth
OUT=runs/v11-dual-40ep

mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1

# 1) 缓存（新实例上要重建；已存在就跳过）
if [ ! -f cache/v224/manifest.json ]; then
  echo "[40ep] 重建 224 全身缓存"
  $V make_upper_cache.py --view global --output cache/v224 --size 224 --workers 48 || exit 1
fi
if [ ! -f cache/v224u/manifest.json ]; then
  echo "[40ep] 重建 224 上半身缓存"
  $V make_upper_cache.py --view upper --output cache/v224u --size 224 --workers 48 || exit 1
fi

# 2) 训练：把余弦周期拉长到 40 轮，不再 17 轮就见顶
if [ -d "$OUT" ]; then
  echo "[40ep] 已存在 $OUT，跳过训练"
else
  echo "[40ep] 开始训练 40 轮"
  $V baseline/training/train_dual.py \
    --cache cache/v224 --cache-upper cache/v224u --initial "$INIT" \
    --output "$OUT" --seed 43 \
    --epochs 40 --batch 8 --lr 1e-4 --layer-decay 0.8 --drop-path 0.1 \
    --mixup-alpha 0.2 --erase-prob 0.1 --min-epochs 25 --patience 8 \
    --smoothing 0.05 --class-power 0.25 > logs/dual40-train.log 2>&1 || {
      echo "[40ep] 训练失败："; tail -20 logs/dual40-train.log; exit 1; }
fi
$V -c "import json;d=json.load(open('$OUT/summary.json'));print('[40ep] best=%.2f ep=%d f1=%.2f'%(d['accuracy'],d['best_epoch'],d['macro_f1']))"

# 3) 原始图像面板（与提交推理完全一致）
echo "[40ep] 面板评估"
$V /root/autodl-tmp/work/eval_panel2.py --models \
  d40=$PWD/$OUT/best_ema.pt:224:dual \
  --out panel --device cuda > logs/panel-d40.log 2>&1
tail -3 logs/panel-d40.log

# 4) 重新选权重（与已有 11 个候选一起）
$V /root/autodl-tmp/work/weighted_select.py panel d40,d43,d42,upper42,v7s43,v7s44,v9base,v10s44 2>&1 | tail -8
echo "[40ep] 若 d40 单模型 > 74.25，则用 pack_final.py 与 verify_deliverable.py 重新打包复核"
