"""等权组合快速搜索：只枚举 1..4 成员，向量化算分，几秒钟出结果。

用法：
    cd /root/autodl-tmp && python search_equal.py <run目录> [更多目录]

输出：按 acc 和按 F1 各列前 10，以及"acc 最高值 1 段以内、F1 最高"的组合。
"""
import sys
from pathlib import Path

import numpy as np

MAX_MEMBERS = 4


def load(run):
    p = Path(run)
    if p.is_dir():
        p = p / "best_predictions.npz"
    d = np.load(p, allow_pickle=True)
    return (np.asarray(d["probabilities"], dtype=np.float64),
            np.asarray(d["labels"], dtype=int),
            [str(s) for s in d["sample_ids"]])


def scores(y, pred):
    cm = np.bincount(y * 40 + pred, minlength=1600).reshape(40, 40)
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.mean(2 * tp / np.maximum(1, denom))
    return float(np.mean(pred == y)), float(f1)


def main():
    runs = sys.argv[1:]
    names = [Path(r).name for r in runs]
    raw = [load(r) for r in runs]
    ids, y = raw[0][2], raw[0][1]
    aligned = []
    for probs, _, sid in raw:
        m = {s: i for i, s in enumerate(sid)}
        aligned.append(probs[[m[s] for s in ids]])

    print(f"样本 {len(y)}，模型 {len(runs)}，枚举 1–{MAX_MEMBERS} 成员\n")
    for name, probs in zip(names, aligned):
        pred = probs.argmax(1)
        a, f = scores(y, pred)
        print(f"  {name:20s} acc {a:.4f}  F1 {f:.4f}")

    results = []
    n = len(runs)
    stack = np.stack(aligned)  # [N, 466, 40]
    for r in range(1, MAX_MEMBERS + 1):
        from itertools import combinations
        for combo in combinations(range(n), r):
            probs = stack[list(combo)].mean(0)
            a, f = scores(y, probs.argmax(1))
            results.append((a, f, combo))

    def show(title, items):
        print(f"\n{title}")
        for a, f, combo in items:
            tag = " + ".join(names[i] for i in combo)
            print(f"  acc {a:.4f}  F1 {f:.4f}  {tag}")

    show("按 acc 排序前 10", sorted(results, key=lambda x: (-x[0], -x[1]))[:10])
    show("按 F1 排序前 10", sorted(results, key=lambda x: (-x[1], -x[0]))[:10])

    best_acc = max(r[0] for r in results)
    feasible = [r for r in results if r[0] >= best_acc - 0.0022]
    best = max(feasible, key=lambda x: (x[1], x[0]))
    print(f"\nacc ≥ {best_acc - 0.0022:.4f} 约束下 F1 最高：")
    print(f"  acc {best[0]:.4f}  F1 {best[1]:.4f}  " + " + ".join(names[i] for i in best[2]))


if __name__ == "__main__":
    main()
