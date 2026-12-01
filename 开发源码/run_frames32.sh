#!/usr/bin/env bash
# P3：32 帧时序。计划里的判据是「subject-fold 均值 ≥1%，且不伤静态类」。
#
# 现状：所有缓存都是 16 帧（源视频本身帧数不等，均匀取 16 帧）。32 帧要重建缓存。
# 磁盘预算：32 帧 × 192 × 4 通道 ≈ 11.6 GB（16 帧 224 是 7.4 GB），先看剩余空间再跑。
#
# 用法（在 开发源码 下）：
#   nohup bash run_frames32.sh 2>&1 | tee logs/frames32.log &
set -uo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJ"
V=/root/autodl-tmp/work/venv/bin/python
INIT=/root/autodl-tmp/work/weights/videomae2_s.pth
CACHE=cache/v192f32

mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1

# 0) 磁盘守卫：少于 16 GB 直接退出，别把盘写满
#    只在「需要建缓存」时才检查——缓存已经建好时不该再拦。
AVAIL=$(df -BG --output=avail /root/autodl-tmp | tail -1 | tr -dc '0-9')
echo "[p3] 可用空间 ${AVAIL} GB（32 帧 192 缓存约需 11.6 GB）"
if [ ! -f "$CACHE/manifest.json" ] && [ "${AVAIL:-0}" -lt 16 ]; then
  echo "[p3] 空间不足。可先删掉失败的试验包与续训检查点："
  echo "       rm -rf /root/autodl-tmp/work/pkg_v* /root/autodl-tmp/work/开发源码/runs/*/last_ema.pt"
  exit 1
fi

# 1) 32 帧缓存（并行解码，48 进程）
#    如果上次建到一半被打断，目录存在但没有 manifest.json —— make_upper_cache 会直接
#    报「输出已存在」，必须先清掉，否则 P3 永远起不来。
if [ -d "$CACHE" ] && [ ! -f "$CACHE/manifest.json" ]; then
  echo "[p3] 清理上次未完成的缓存目录 $CACHE"
  rm -rf "$CACHE"
fi
if [ ! -f "$CACHE/manifest.json" ]; then
  echo "[p3] 建 32 帧 192 缓存"
  $V make_upper_cache.py --view global --output "$CACHE" --size 192 --frames 32 --workers 48 || exit 1
fi

# 2) 单视角 32 帧（先验证时序本身有没有用，成本最低）
if [ ! -d runs/v13-f32 ]; then
  echo "[p3] 训练单视角 32 帧"
  $V baseline/training/train_videomae_aug.py \
    --cache "$CACHE" --output runs/v13-f32 --initial "$INIT" \
    --architecture videomae2_s --frames 32 \
    --epochs 25 --batch 8 --lr 1e-4 --layer-decay 0.8 --drop-path 0.1 \
    --mixup-alpha 0.2 --mixup-prob 0.5 --erase-prob 0.1 \
    --min-epochs 12 --patience 6 --smoothing 0.05 --class-power 0.25 \
    --seed 42 > logs/v13-f32.log 2>&1 || { echo "[p3] 失败"; tail -20 logs/v13-f32.log; exit 1; }
fi
$V -c "import json;d=json.load(open('runs/v13-f32/summary.json'));print('[p3] 32 帧单视角 best=%.2f ep=%d'%(d['accuracy'],d['best_epoch']))"

# 3) 原始图像面板（注意 size 要写 192、模型内部会上采样到 224）
$V /root/autodl-tmp/work/eval_panel2.py --models \
  f32=32 --out panel --device cuda 2>/dev/null || \
  echo "[p3] 面板脚本的 eval_panel2 目前按 16 帧读帧，32 帧模型需要给 eval_panel2.py 加 --frames 参数后再评"

cat <<'NOTE'
[p3] 下一步（面板评估前必须做）：
     eval_panel2.py / eval_panel.py 里 read_frame_lists 的 frames 硬编码为 16，
     要用 32 帧模型评测，需要给它加 --frames 参数并按模型登记帧数。
     判据：32 帧单模型 ≥ 72.4（16 帧 224 单模型最好 71.5），且静态类不出错，才进集成。
NOTE
