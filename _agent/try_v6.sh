#!/usr/bin/env bash
# 微调模型的评估包：单独目录打包 + 复核，只有更好才覆盖 pkg_v4。
set -u
V=/root/autodl-tmp/work/venv/bin/python
W=/root/autodl-tmp/work
P=$W/开发源码
cd $W
for i in $(seq 1 60); do
  [ -f $P/runs/v11-dual-ft/summary.json ] && break
  sleep 15
done
if [ ! -f $P/runs/v11-dual-ft/summary.json ]; then echo "[v6] 微调没跑完，放弃"; exit 0; fi
$V -c "import json;d=json.load(open('$P/runs/v11-dual-ft/summary.json'));print('[v6] 微调 best=%.2f ep=%d'%(d['accuracy'],d['best_epoch']))"
$V pack_final.py --out $W/pkg_v6 \
  --member d43ft=$P/runs/v11-dual-ft/best_ema.pt:224:dual:0.8 \
  --member v7s44=$W/seeds/seed-44/best_ema.pt:192:global:0.1 \
  --member v10s44=$P/runs/v10-seed44/best_ema.pt:224:global:0.1 \
  --source "D43-FT" 2>&1 | tail -2
cp $W/运行代码/inference.py $W/pkg_v6/inference.py
$V - <<'PY'
import json, pathlib
p = pathlib.Path('/root/autodl-tmp/work/pkg_v6/config.json')
c = json.loads(p.read_text(encoding='utf-8'))
c['crop_fallback'] = 'ir'
c['provenance']['source'] = '双视角 v11-dual-s43 微调版（0.8）+ v7-seed44 192（0.1）+ v10-seed44 224（0.1）'
c['provenance']['note'] = 'd43 再做 6 轮 lr=1e-5 短程微调（E20 配方）；IR 兜底裁剪已启用'
c['provenance']['members'] = ['v11-dual-s43-ft', 'v7-seed44', 'v10-seed44']
p.write_text(json.dumps(c, indent=4, ensure_ascii=False), encoding='utf-8')
PY
$V verify_deliverable.py --package $W/pkg_v6 --json-out $W/pkg_v6/verify.json 2>&1 \
  | grep -E 'accuracy|macro_f1|correct|parameters|latency_ms_p50'
date '+%H:%M'
