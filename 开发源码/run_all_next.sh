#!/usr/bin/env bash
# 一条命令把下一轮的三个实验全部拉起来（96 GB 卡同时跑三路，各约 3–6 GB）。
#
#   cd /root/autodl-tmp/work/开发源码
#   nohup bash run_all_next.sh 2>&1 | tee logs/all-next.log &
#
# 三路互不共享变量，可以单独 kill。判据见 _agent/下一轮执行清单.md。
set -uo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJ"
V=/root/autodl-tmp/work/venv/bin/python
INIT=/root/autodl-tmp/work/weights/videomae2_s.pth
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1

# 0) 缓存守卫
for c in cache/v224 cache/v224u; do
  if [ ! -f "$c/manifest.json" ]; then
    echo "[all] 缺少 $c，先跑 make_upper_cache.py 重建"; exit 1
  fi
done
AVAIL=$(df -BG --output=avail /root/autodl-tmp | tail -1 | tr -dc '0-9')
echo "[all] 可用空间 ${AVAIL} GB"
if [ "${AVAIL:-0}" -lt 8 ]; then echo "[all] 空间不足 8 GB，先清理"; exit 1; fi

# 0.5) 自愈：删掉上次关机时被打断、没写 summary.json 的目录。
#     否则 train_*.py 会因为「Preserve previous run」直接报错，整条线白跑。
#     注意 pgrep 的模式必须与真实命令行一致：命令里是 `--output runs/xxx`，
#     所以要用 "output runs/xxx"，不能只用 "output xxx"（少了 runs/ 就永远匹配不到，
#     会把正在训练的目录删掉）。
for d in runs/v11-dual-40ep runs/p1-supcon runs/p1-ce runs/p1-smoke; do
  if [ -d "$d" ] && [ ! -f "$d/summary.json" ]; then
    if pgrep -f "output ${d}" > /dev/null; then
      echo "[all] $d 仍在训练中，保留"
    else
      echo "[all] 清理未完成的 $d"
      rm -rf "$d"
    fi
  fi
done

launch () {  # name, logfile, command...
  local name=$1 log=$2; shift 2
  if pgrep -f "$name" > /dev/null; then echo "[all] $name 已在跑，跳过"; return; fi
  nohup "$@" > "logs/$log" 2>&1 &
  echo "[all] 启动 $name pid=$!  → logs/$log"
  sleep 8
}

# 1) P2：双视角训满 40 轮（最稳的一条，先起）
launch "v11-dual-40ep" "dual40-train.log" \
  $V baseline/training/train_dual.py \
    --cache cache/v224 --cache-upper cache/v224u --initial "$INIT" \
    --output runs/v11-dual-40ep --seed 43 \
    --epochs 40 --batch 8 --lr 1e-4 --layer-decay 0.8 --drop-path 0.1 \
    --mixup-alpha 0.2 --erase-prob 0.1 --min-epochs 25 --patience 8 \
    --smoothing 0.05 --class-power 0.25

# 2) P1：跨被试对比学习，两臂（λ=0.1 / λ=0 同采样器）
launch "p1-supcon" "p1-supcon.log" \
  $V baseline/training/train_contrastive.py \
    --cache cache/v224 --initial "$INIT" --output runs/p1-supcon \
    --epochs 25 --supcon-weight 0.1 --p-classes 4 --k-samples 4

launch "p1-ce" "p1-ce.log" \
  $V baseline/training/train_contrastive.py \
    --cache cache/v224 --initial "$INIT" --output runs/p1-ce \
    --epochs 25 --supcon-weight 0 --p-classes 4 --k-samples 4

cat <<'TIP'
[all] 三路已起。监控：
  watch -n 60 "nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader"
  tail -3 logs/p1-supcon.log logs/p1-ce.log logs/dual40-train.log
  grep -h '"epoch"' runs/*/history.jsonl | tail -6

[all] 三路都结束后（约 1.5–2 h，并发会互相拖慢）：
  1) 各自看 summary.json 的 accuracy，与下面基线比：
       p1-ce     对照 v9-base224 71.46（注意 batch 16 vs 8 的差异）
       p1-supcon 判据 = 比 p1-ce 高 ≥1.5 点
       dual40    判据 = 比 d43 74.46（缓存级）高
  2) 达标的才进面板：
       $V /root/autodl-tmp/work/eval_panel2.py --models \
          dual40=runs/v11-dual-40ep/best_ema.pt:224:dual:16 \
          supcon=runs/p1-supcon/best_ema.pt:224:global:16 --out panel --device cuda
  3) 重新选权重 → pack_final.py → verify_deliverable.py（>75.54 才替换 pkg_v4）
TIP
date '+%H:%M'
