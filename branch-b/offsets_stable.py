"""只用"符号稳定"的两个类（看电视 25、弓步 35）做偏移，验证收益。

稳定性检验结果：6 个类里只有这两个在三次留一人物搜索中符号一致，
其余四类（玩手机、玩游戏、打电话、写字）符号来回翻，属于噪声拟合。

用法：
    python /root/autodl-tmp/offsets_stable.py
"""
import glob
import json

import numpy as np

# 三次搜索的取值：看电视 +1.75/+1.00/+1.00；弓步 +1.25/+1.25/+1.75
OFFSETS = {25: 1.25, 35: 1.40}
MEMBERS = [
    "/root/autodl-tmp/runs_071/v9-base224/best_predictions.npz",
    "/root/autodl-tmp/runs_071/s5-224-s42/best_predictions.npz",
    "/root/autodl-tmp/runs_cp0/best_predictions.npz",
]


def macro_f1(y, pred, n=40):
    out = []
    for c in range(n):
        tp = int(np.sum((pred == c) & (y == c)))
        fp = int(np.sum((pred == c) & (y != c)))
        fn = int(np.sum((pred != c) & (y == c)))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(out))


def apply(logp, offsets):
    adj = logp.copy()
    for c, off in offsets.items():
        adj[:, c] += off
    return adj.argmax(1)


def main():
    manifest = json.load(open(glob.glob("/root/autodl-tmp/work/*/cache/v224/manifest.json")[0], encoding="utf-8"))
    subject = {r["sample_id"]: str(r["subject"]) for r in manifest["samples"]}

    base = np.load(MEMBERS[0], allow_pickle=True)
    ids = [str(s) for s in base["sample_ids"]]
    probs = np.zeros((len(ids), 40))
    for path in MEMBERS:
        d = np.load(path, allow_pickle=True)
        m = {str(s): i for i, s in enumerate(d["sample_ids"])}
        probs += d["probabilities"][[m[s] for s in ids]]
    probs /= len(MEMBERS)
    logp = np.log(np.clip(probs, 1e-9, 1.0))
    y = base["labels"].astype(int)
    subs = np.array([subject.get(s, "?") for s in ids])

    base_pred = logp.argmax(1)
    new_pred = apply(logp, OFFSETS)
    print(f"偏移 {OFFSETS}\n")
    print(f"基线：acc {np.mean(base_pred == y):.4f}  F1 {macro_f1(y, base_pred):.4f}")
    print(f"加稳定偏移：acc {np.mean(new_pred == y):.4f}  F1 {macro_f1(y, new_pred):.4f}")

    print("\n分人物看（是否有人被拖累）：")
    for s in sorted(set(subs)):
        m = subs == s
        print(f"  {s:8s} n={int(m.sum()):3d}  "
              f"acc {np.mean(base_pred[m] == y[m]):.3f} -> {np.mean(new_pred[m] == y[m]):.3f}   "
              f"F1 {macro_f1(y[m], base_pred[m]):.3f} -> {macro_f1(y[m], new_pred[m]):.3f}")

    print("\n两个目标类的 recall：")
    for c, name in ((25, "看电视"), (35, "弓步")):
        m = y == c
        print(f"  {name}({c}) n={int(m.sum())}  {np.mean(base_pred[m] == c):.2f} -> {np.mean(new_pred[m] == c):.2f}")


if __name__ == "__main__":
    main()
