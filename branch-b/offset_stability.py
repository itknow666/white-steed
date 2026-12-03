"""偏移稳定性检验：三次留一人物，各搜一次偏移，看符号是否一致。

三次搜索分别把第 1/2/3 个验证人物留出，用其余两人搜索，记录得到的偏移。
若某类的偏移在三组里符号一致 → 规律稳定；符号来回翻 → 属于在这批样本上凑出来的。

用法：
    python /root/autodl-tmp/offset_stability.py
"""
import glob
import json

import numpy as np

WEAK = [25, 24, 26, 35, 19, 18]
NAMES = {25: "看电视", 24: "玩手机", 26: "玩游戏", 35: "弓步", 19: "打电话", 18: "写字"}
MEMBERS = [
    "/root/autodl-tmp/runs_071/v9-base224/best_predictions.npz",
    "/root/autodl-tmp/runs_071/s5-224-s42/best_predictions.npz",
    "/root/autodl-tmp/runs_cp0/best_predictions.npz",
]
GRID = np.arange(-2.0, 2.01, 0.25)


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
        if off:
            adj[:, c] += off
    return adj.argmax(1)


def tune(logp, y, passes=2):
    offsets = {c: 0.0 for c in WEAK}
    best = macro_f1(y, logp.argmax(1))
    for _ in range(passes):
        for c in WEAK:
            keep = offsets[c]
            for delta in GRID:
                offsets[c] = float(delta)
                f1 = macro_f1(y, apply(logp, offsets))
                if f1 > best + 1e-6:
                    best, keep = f1, float(delta)
            offsets[c] = keep
    return offsets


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
    subs = sorted({subject.get(s, "?") for s in ids})
    print(f"验证集人物 {len(subs)} 个：{subs}\n")

    runs = []
    for s in subs:
        test = np.array([subject.get(i, "?") == s for i in ids])
        train_idx = np.where(~test)[0]
        offsets = tune(logp[train_idx], y[train_idx])
        runs.append(offsets)
        print(f"留出 {s} 时搜出：" + "  ".join(f"{NAMES[c]}={offsets[c]:+.2f}" for c in WEAK))

    print("\n各类在三次搜索中的符号：")
    stable = 0
    for c in WEAK:
        vals = [r[c] for r in runs]
        signs = {np.sign(v) for v in vals}
        ok = len(signs) == 1
        stable += ok
        print(f"  {NAMES[c]:4s}  {'  '.join(f'{v:+.2f}' for v in vals)}   "
              f"{'符号一致 ✓' if ok else '符号不一致 ✗'}")
    print(f"\n符号一致的类：{stable}/{len(WEAK)}")


if __name__ == "__main__":
    main()
