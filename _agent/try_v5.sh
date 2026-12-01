#!/usr/bin/env bash
# 关机前最后一步：如果第二个双视角模型够格，单独打个 v5 包试一次；不够格就什么都不动。
set -u
V=/root/autodl-tmp/work/venv/bin/python
W=/root/autodl-tmp/work
P=$W/开发源码
cd $W
S=$P/runs/v11-dual-s45/summary.json
if [ ! -f "$S" ]; then echo "[v5] 没有 summary，跳过"; exit 0; fi
ACC=$($V -c "import json;print('%.2f'%json.load(open('$S'))['accuracy'])")
echo "[v5] v11-dual-s45 缓存级准确率 = $ACC"
if [ "$(echo "$ACC < 72.5" | bc -l)" = "1" ]; then echo "[v5] 低于 72.5，跳过"; exit 0; fi
$V pack_final.py --out $W/pkg_v5 \
  --member d43=$P/runs/v11-dual-s43/best_ema.pt:224:dual:0.6 \
  --member d45=$P/runs/v11-dual-s45/best_ema.pt:224:dual:0.3 \
  --member v7s44=$W/seeds/seed-44/best_ema.pt:192:global:0.05 \
  --member v10s44=$P/runs/v10-seed44/best_ema.pt:224:global:0.05 \
  --source "dual d43 0.6 + dual d45 0.3 + v7s44 0.05 + v10s44 0.05" 2>&1 | tail -3
cp $W/运行代码/inference.py $W/pkg_v5/inference.py
$V - <<'PY'
import json, pathlib
p = pathlib.Path('/root/autodl-tmp/work/pkg_v5/config.json')
c = json.loads(p.read_text(encoding='utf-8'))
c['crop_fallback'] = 'ir'
p.write_text(json.dumps(c, indent=4, ensure_ascii=False), encoding='utf-8')
print('v5 config ready, components =', len(c['components']))
PY
cd $W && $V verify_deliverable.py --package $W/pkg_v5 --json-out $W/pkg_v5/verify.json 2>&1 \
  | grep -E 'accuracy|macro_f1|correct|parameters|latency_ms_p50'
date '+%H:%M'
