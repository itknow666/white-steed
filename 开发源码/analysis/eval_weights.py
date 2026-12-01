"""评估任意一组权重文件（不做权重的 seed 目录约定）。

复用 seed_raw_eval.py 的评估逻辑，只是把「按 seed 目录找权重」换成「给什么评什么」。

用法（在 开发源码 下，GPU）：
    python analysis/eval_weights.py --weights runs/hand-3.0-s42/best_ema.pt runs/hand-3.0-s43/best_ema.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import seed_raw_eval  # noqa: E402  复用同一个评估循环与指标口径


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    OUT = HERE / "out"
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for path in args.weights:
        name = path.parent.name or path.stem
        name = f"eval-{name}"
        results.append(seed_raw_eval.evaluate(path, name, args.split, args.device, args.limit))

    print(f"\n{'模型':26}{'accuracy':>10}{'macro F1':>10}")
    for row in results:
        print(f"{row['name']:26}{row['accuracy']:10.2f}{row['macro_f1']:10.2f}")
    (OUT / "eval-weights.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
