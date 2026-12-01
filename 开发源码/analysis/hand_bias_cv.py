"""手部类偏置的 5 折交叉验证版本：每折的 δ 只在其余 4 折上选，留出折只预测一次。

这样得到的 466 段预测里，没有任何一个样本是被「用自己调出来的 δ」预测的，
比单次 split-half 更稳，也更能扛住「你是拿验证集调参」的质疑。

用法（在 开发源码 下）：
    .venv\\Scripts\\python.exe analysis\\hand_bias_cv.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
NUM_CLASSES = 40
HAND = [18, 19, 24, 25, 26]
GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
FOLDS = 5


def macro_f1(labels, preds):
    cm = np.bincount(labels * NUM_CLASSES + preds, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = cm.diagonal()
    return float(np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1))) * 100)


def hand_recall(labels, preds):
    total = sum(int((labels == c).sum()) for c in HAND)
    hit = sum(int(((labels == c) & (preds == c)).sum()) for c in HAND)
    return hit / max(total, 1) * 100


def main() -> int:
    data = np.load(OUT / "seed-fusion-probs.npz", allow_pickle=True)
    labels, probs = data["label"], data["raw-soup"]
    n = len(labels)
    fold = np.array([int(hashlib.sha256(str(i).encode()).hexdigest(), 16) % FOLDS for i in range(n)])
    logits = np.log(np.clip(probs, 1e-12, None))

    oof = np.empty_like(labels)
    chosen = []
    for k in range(FOLDS):
        train_mask, test_mask = fold != k, fold == k
        best, best_score = 0.0, -1e9
        for delta in GRID:
            adj = logits[train_mask].copy()
            adj[:, HAND] += delta
            pred = adj.argmax(1)
            acc = np.mean(pred == labels[train_mask]) * 100
            score = acc + 0.5 * hand_recall(labels[train_mask], pred)
            if score > best_score:
                best, best_score = delta, score
        chosen.append(best)
        adj = logits[test_mask].copy()
        adj[:, HAND] += best
        oof[test_mask] = adj.argmax(1)

    base = logits.argmax(1)
    print(f"各折选出的 δ: {chosen}")
    print(f"\n{'方案':22}{'accuracy':>10}{'macroF1':>10}{'手部召回':>10}")
    print(f"{'无偏置':22}{np.mean(base == labels) * 100:10.2f}{macro_f1(labels, base):10.2f}{hand_recall(labels, base):10.1f}")
    print(f"{'5 折交叉验证偏置':22}{np.mean(oof == labels) * 100:10.2f}{macro_f1(labels, oof):10.2f}{hand_recall(labels, oof):10.1f}")

    # 逐类看手部五类的召回变化
    print("\n手部各类召回：")
    for c in HAND:
        m = labels == c
        b = int((base[m] == c).sum()); a = int((oof[m] == c).sum())
        print(f"  类 {c:2d}: {b}/{int(m.sum())} → {a}/{int(m.sum())}")

    (OUT / "hand-bias-cv.json").write_text(json.dumps({
        "deltas_per_fold": chosen,
        "baseline": {"accuracy": float(np.mean(base == labels) * 100), "macro_f1": macro_f1(labels, base),
                     "hand_recall": hand_recall(labels, base)},
        "cv_biased": {"accuracy": float(np.mean(oof == labels) * 100), "macro_f1": macro_f1(labels, oof),
                      "hand_recall": hand_recall(labels, oof)},
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n已写入 {OUT / 'hand-bias-cv.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
