#!/usr/bin/env bash
# 最小复现：校验包完整性 → 检查环境 → 跑 466 段 → 与参考结果对比。
#
#   export VALIDATION_ROOT=/path/to/validation   # 其下有 466 个样本目录
#   bash minimal-repro/scripts/run_verify.sh
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG="$HERE/package"
REF="$HERE/reference"
FAIL=0
say() { printf '%s\n' "$*"; }
die() { printf '[FAIL] %s\n' "$*"; exit 1; }

say "== 1/5 检查目录 =="
[ -d "$PKG" ] || die "缺少 $PKG"
[ -f "$PKG/config.json" ] || die "缺少 package/config.json"
if [ ! -f "$PKG/model.pt" ]; then
  die "缺少 package/model.pt（254 MB，不入库）。见 README「你需要自备的两样东西」"
fi
[ -n "${VALIDATION_ROOT:-}" ] || die "请先 export VALIDATION_ROOT=<验证集根目录>"
[ -d "$VALIDATION_ROOT" ] || die "VALIDATION_ROOT 不存在：$VALIDATION_ROOT"
N=$(find "$VALIDATION_ROOT" -maxdepth 1 -mindepth 1 -type d | wc -l)
say "   验证集样本目录数：$N（应为 466）"
[ "$N" -eq 466 ] || say "   [WARN] 目录数不是 466，结果不可比"

say "== 2/5 校验 package 内文件 =="
if [ -f "$HERE/SHA256SUMS.txt" ]; then
  ( cd "$PKG" && sha256sum -c "$HERE/SHA256SUMS.txt" 2>&1 | grep -v ': OK$' || true )
  if ( cd "$PKG" && sha256sum -c "$HERE/SHA256SUMS.txt" >/dev/null 2>&1 ); then
    say "   全部一致 ✓"
  else
    say "   [WARN] 有文件与校验和不一致（model.pt 不在校验列表内，属正常）"
  fi
else
  say "   [WARN] 没有 SHA256SUMS.txt"
fi
if command -v sha256sum >/dev/null; then
  GOT=$(sha256sum "$PKG/model.pt" | cut -d' ' -f1)
  if [ "$GOT" = "64dd593872014d7fb8edc650846d004727e5d2e73fe28b441486e46d9e8af6f6" ]; then
    say "   model.pt 校验和一致 ✓"
  else
    say "   [WARN] model.pt 校验和不同：$GOT"
  fi
fi

say "== 3/5 检查环境 =="
PY=${PYTHON:-python3}
$PY - <<'PY' || die "缺少依赖：pip install -r package/requirements.txt"
import importlib, sys
need = ['torch', 'ultralytics', 'cv2', 'numpy', 'PIL']
missing = [m for m in need if importlib.util.find_spec(m) is None]
if missing:
    print('   缺失:', missing); sys.exit(1)
import torch
print('   torch', torch.__version__, '| cuda', torch.cuda.is_available())
PY

say "== 4/5 逐段推理（466 段）=="
cd "$PKG"
$PY "$HERE/scripts/verify_local.py" \
    --package "$PKG" \
    --val-root "$VALIDATION_ROOT" \
    --index "$REF/validation-index.csv" \
    --json-out "$HERE/verify-run.json" || die "推理失败"

say "== 5/5 与参考结果对比 =="
$PY - "$HERE" <<'PY'
import json, sys, pathlib
here = pathlib.Path(sys.argv[1])
run = json.loads((here / 'verify-run.json').read_text(encoding='utf-8'))
exp = json.loads((here / 'reference/expected.json').read_text(encoding='utf-8'))
print('   本次：acc=%.2f%%  f1=%.2f%%  %d/%d  params=%d' %
      (run['accuracy'], run['macro_f1'], run['correct'], run['total'], run['parameters']))
print('   参考：acc=%.2f%%  f1=%.2f%%  %d/%d  params=%d' %
      (exp['accuracy'], exp['macro_f1'], exp['correct'], exp['total'], exp['parameters']))
ok = abs(run['accuracy'] - exp['accuracy']) < 0.25 and run['parameters'] == exp['parameters']
print('   ' + ('一致 ✓' if ok else '不一致 ✗（逐段对比 reference/verify-expected.json）'))
sys.exit(0 if ok else 1)
PY
RC=$?
[ $RC -eq 0 ] && say "\n复现成功：与参考结果一致。" || say "\n复现未通过：见上。"
exit $RC
