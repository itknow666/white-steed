"""手部类后处理偏置：给 5 个手部类的 logit 加常数偏置，看能否在不牺牲总体的情况下抬高它们的召回。

关键：偏置值在**一半样本**上选，在**另一半**上验证（按 sample_id 哈希固定切分）。
否则就是拿验证集调参，结论不可信。

用法（在 开发源码 下）：
    .venv\\Scripts\\python.exe analysis\\hand_bias.py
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
GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


def macro_f1(labels, preds):
    cm = np.bincount(labels * NUM_CLASSES + preds, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = cm.diagonal()
    return float(np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1))) * 100)


def hand_recall(labels, preds):
    hit = sum(1 for c in HAND if (labels == c).any() for i in np.where(labels == c)[0] if preds[i] == c)
    total = sum(int((labels == c).sum()) for c in HAND)
    return hit / max(total, 1) * 100


def main() -> int:
    data = np.load(OUT / "seed-fusion-probs.npz", allow_pickle=True)
    labels, probs = data["label"], data["raw-soup"]
    ids = np.array([f"idx{i}" for i in range(len(labels))]) if "sample_id" not in data.files else data["sample_id"]

    # 固定切分：按 sample_id 的哈希奇偶
    half = np.array([int(hashlib.sha256(str(s).encode()).hexdigest(), 16) % 2 for s in ids], dtype=bool)
    logits = np.log(np.clip(probs, 1e-12, None))

    print(f"切分：A {int((~half).sum())} 段 / B {int(half.sum())} 段")
    base_A, base_B = logits[~half].argmax(1), logits[half].argmax(1)
    print(f"无偏置：A acc {np.mean(base_A == labels[~half]) * 100:.2f}%（手部召回 {hand_recall(labels[~half], base_A):.1f}%）"
          f"  B acc {np.mean(base_B == labels[half]) * 100:.2f}%（手部召回 {hand_recall(labels[half], base_B):.1f}%）")

    best, best_score = 0.0, -1
    for delta in GRID:
        adj = logits[~half].copy()
        adj[:, HAND] += delta
        pred = adj.argmax(1)
        acc = np.mean(pred == labels[~half]) * 100
        score = acc + 0.5 * hand_recall(labels[~half], pred)   # 兼顾总体与手部
        if score > best_score:
            best, best_score = delta, score
    print(f"\n在 A 上选出的偏置 δ={best}")

    adj_B = logits[half].copy()
    adj_B[:, HAND] += best
    pred_B = adj_B.argmax(1)
    print(f"在 B 上验证：acc {np.mean(pred_B == labels[half]) * 100:.2f}%"
          f"（无偏置 {np.mean(base_B == labels[half]) * 100:.2f}%）"
          f"  手部召回 {hand_recall(labels[half], pred_B):.1f}%（无偏置 {hand_recall(labels[half], base_B):.1f}%）")
    print(f"  B 上 macro F1：{macro_f1(labels[half], pred_B):.2f}（无偏置 {macro_f1(labels[half], base_B):.2f}）")

    # 全量参考（仅供参考，不作为结论）
    adj_all = logits.copy()
    adj_all[:, HAND] += best
    print(f"\n全量参考：acc {np.mean(adj_all.argmax(1) == labels) * 100:.2f}%"
          f"（原 {np.mean(logits.argmax(1) == labels) * 100:.2f}%），"
          f"手部召回 {hand_recall(labels, adj_all.argmax(1)):.1f}%（原 {hand_recall(labels, logits.argmax(1)):.1f}%）")

    (OUT / "hand-bias.json").write_text(json.dumps(
        {"delta": best, "halfA_acc": float(np.mean(base_A == labels[~half]) * 100),
         "halfB_acc_before": float(np.mean(base_B == labels[half]) * 100),
         "halfB_acc_after": float(np.mean(pred_B == labels[half]) * 100)}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
