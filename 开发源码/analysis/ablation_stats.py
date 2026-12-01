"""消融结果的统计检验：配对 bootstrap + McNemar。

读取各组 best_predictions.npz（同一批 466 段、同一顺序），比较相对 R0 的差值是否
超出抽样噪声。macro F1 用与训练脚本一致的口径：2TP/(预测数+真值数)，40 类固定分母。

用法（在 开发源码 下）：
    .venv\\Scripts\\python.exe analysis\\ablation_stats.py --dir ..\\deliverables\\ablation-20261120
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

NUM_CLASSES = 40


def macro_f1(labels: np.ndarray, preds: np.ndarray) -> float:
    cm = np.bincount(labels * NUM_CLASSES + preds, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = cm.diagonal()
    return float(np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1))) * 100)


def load_run(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return data["labels"], data["probabilities"]


def mcnemar(labels: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """返回 (a 对 b 错的条数, b 对 a 错的条数, 双侧精确 p 值)。"""
    a_right = a == labels
    b_right = b == labels
    n01 = int(np.sum(a_right & ~b_right))
    n10 = int(np.sum(~a_right & b_right))
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    # 精确二项检验，p=0.5
    from math import comb
    k = min(n01, n10)
    p = 2 * sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return n01, n10, min(1.0, p)


def paired_bootstrap(labels, preds_a, preds_b, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(labels)
    d_acc = np.empty(n_boot)
    d_f1 = np.empty(n_boot)
    a_f1_point, b_f1_point = macro_f1(labels, preds_a), macro_f1(labels, preds_b)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        lab = labels[idx]
        d_acc[i] = np.mean(preds_a[idx] == lab) * 100 - np.mean(preds_b[idx] == lab) * 100
        d_f1[i] = macro_f1(lab, preds_a[idx]) - macro_f1(lab, preds_b[idx])
    p_acc = 2 * min(np.mean(d_acc <= 0), np.mean(d_acc >= 0))
    p_f1 = 2 * min(np.mean(d_f1 <= 0), np.mean(d_f1 >= 0))
    return {
        "delta_acc": np.mean(preds_a == labels) * 100 - np.mean(preds_b == labels) * 100,
        "delta_f1": a_f1_point - b_f1_point,
        "acc_ci": (float(np.percentile(d_acc, 2.5)), float(np.percentile(d_acc, 97.5))),
        "f1_ci": (float(np.percentile(d_f1, 2.5)), float(np.percentile(d_f1, 97.5))),
        "p_acc": float(min(1.0, p_acc)),
        "p_f1": float(min(1.0, p_f1)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--baseline", default="r0-baseline")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    runs = {}
    for folder in sorted(args.dir.glob("r[0-3]-*")):
        npz = folder / "best_predictions.npz"
        summary = folder / "summary.json"
        if not npz.is_file():
            continue
        labels, probs = load_run(npz)
        runs[folder.name] = {
            "labels": labels,
            "preds": probs.argmax(1),
            "summary": json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else {},
        }

    base = runs[args.baseline]
    labels = base["labels"]
    print(f"{'run':16} {'acc':>7} {'macroF1':>8} {'Δacc':>8} {'ΔF1':>8}  {'Δacc 95%CI':>18}  {'p(acc)':>7}")
    rows = []
    for name, item in runs.items():
        preds = item["preds"]
        acc = float(np.mean(preds == labels) * 100)
        f1 = macro_f1(labels, preds)
        if name == args.baseline:
            print(f"{name:16} {acc:7.2f} {f1:8.2f} {'—':>8} {'—':>8}  {'—':>18}  {'—':>7}")
            continue
        stats = paired_bootstrap(labels, preds, base["preds"], args.n_boot)
        n01, n10, p_mc = mcnemar(labels, preds, base["preds"])
        rows.append({"run": name, "acc": acc, "f1": f1, **stats, "mcnemar": (n01, n10, p_mc)})
        print(f"{name:16} {acc:7.2f} {f1:8.2f} {stats['delta_acc']:+8.2f} {stats['delta_f1']:+8.2f}  "
              f"[{stats['acc_ci'][0]:+6.2f}, {stats['acc_ci'][1]:+6.2f}]  {stats['p_acc']:7.3f}"
              f"   McNemar p={p_mc:.3f}")

    out = args.dir / "significance.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n已写入 {out}")
    print("判读：Δacc 的 95% CI 跨 0 → 该改动在 466 段上无法与噪声区分。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
