"""TTA 各视角的统计检验：相对 base 的 Δacc / ΔmacroF1、配对 bootstrap、McNemar。

输入是 tta_sweep.py 产出的 `<name>-variants.npz`（每个视角一份 40 维概率）。
只做统计，不碰模型。

用法（在 开发源码 下）：
    .venv\\Scripts\\python.exe analysis\\tta_stats.py --probs analysis\\out\\tta-validation-variants.npz
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

NUM_CLASSES = 40
BASELINE = "base"


def macro_f1(labels: np.ndarray, preds: np.ndarray) -> float:
    cm = np.bincount(labels * NUM_CLASSES + preds, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = cm.diagonal()
    return float(np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1))) * 100)


def mcnemar(labels: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    a_right, b_right = a == labels, b == labels
    n01, n10 = int(np.sum(a_right & ~b_right)), int(np.sum(~a_right & b_right))
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    return n01, n10, min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probs", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=5000)
    args = parser.parse_args()

    data = np.load(args.probs, allow_pickle=True)
    labels = data["label"]
    names = [k for k in data.files if k not in ("sample_id", "label")]
    base = data[BASELINE].argmax(1)

    rng = np.random.default_rng(42)
    rows = []
    print(f"{'视角':14}{'acc':>7}{'Δacc':>8}{'95% CI':>18}{'p':>8}{'McNemar':>12}{'ΔF1':>8}")
    for name in names:
        preds = data[name].argmax(1)
        acc = float(np.mean(preds == labels) * 100)
        f1 = macro_f1(labels, preds)
        if name == BASELINE:
            print(f"{name:14}{acc:7.2f}{'—':>8}{'—':>18}{'—':>8}{'—':>12}{'—':>8}")
            rows.append({"variant": name, "accuracy": acc, "macro_f1": f1})
            continue
        deltas = np.empty(args.n_boot)
        for i in range(args.n_boot):
            idx = rng.integers(0, len(labels), len(labels))
            lab = labels[idx]
            deltas[i] = np.mean(preds[idx] == lab) * 100 - np.mean(base[idx] == lab) * 100
        lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
        p_boot = float(min(1.0, 2 * min(np.mean(deltas <= 0), np.mean(deltas >= 0))))
        n01, n10, p_mc = mcnemar(labels, preds, base)
        d_acc = acc - float(np.mean(base == labels) * 100)
        d_f1 = f1 - macro_f1(labels, base)
        rows.append({"variant": name, "accuracy": acc, "macro_f1": f1, "delta_acc": d_acc, "delta_f1": d_f1,
                     "ci95": [lo, hi], "p_bootstrap": p_boot, "mcnemar": [n01, n10, p_mc],
                     "significant": lo > 0})
        print(f"{name:14}{acc:7.2f}{d_acc:+8.2f}{f'[{lo:+.2f},{hi:+.2f}]':>18}{p_boot:8.3f}"
              f"{f'{n01}/{n10}':>12}{d_f1:+8.2f}")

    out = args.probs.with_name(args.probs.stem + "-stats.json")
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n已写入 {out}")
    print("判读：CI 跨 0 的增益不能宣称；延迟倍数见 tta_sweep 的 json/csv。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
