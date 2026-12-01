#!/usr/bin/env bash
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
echo "=== 环境 ==="
$V -c "import sys,torch,timm,ultralytics,cv2;print('py',sys.version.split()[0]);print('torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available());print('gpu',torch.cuda.get_device_name(0));print('timm/ultralytics/cv2 ok')" 2>&1 | tail -6
echo "=== 显存 ==="
nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader
echo "=== 清理上次被断电的残留 ==="
for d in v11-dual-40ep; do
  if [ -d "$P/runs/$d" ] && [ ! -f "$P/runs/$d/summary.json" ]; then
    echo "  rm -rf runs/$d（无 summary.json）"; rm -rf "$P/runs/$d"
  fi
done
echo "=== pkg_v4 完好性 ==="
cd /root/autodl-tmp/work/pkg_v4 && sha256sum -c SHA256SUMS.txt 2>&1 | tail -5
echo "=== 时间 ==="; date '+%H:%M'
