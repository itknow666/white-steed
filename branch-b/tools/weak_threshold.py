"""弱类判决阈值：给 6 个低分类单独加 logit 偏移，目标最大化 macro F1。

评测方式：验证集内部按人物留一交叉验证（在某几个人身上调门槛，在没见过的人身上测），
因此报告的是"换人后仍成立"的收益，不是在同一批数据上调参再测试。

用法：
    python /root/autodl-tmp/weak_threshold.py
"""
import glob
import json

import numpy as np

WEAK = [25, 24, 26, 35, 19, 18]  # 看电视、玩手机、玩游戏、弓步、打电话、写字
ENSEMBLE_NPZ = [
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


def apply_offsets(logp, offsets):
    adj = logp.copy()
    for cls, off in offsets.items():
        if off:
            adj[:, cls] += off
    return adj.argmax(1)


def tune(logp, y, classes, passes=2):
    offsets = {c: 0.0 for c in classes}
    best = macro_f1(y, logp.argmax(1))
    for _ in range(passes):
        for c in classes:
            current = offsets[c]
            for delta in GRID:
                offsets[c] = float(delta)
                f1 = macro_f1(y, apply_offsets(logp, offsets))
                if f1 > best + 1e-6:
                    best, current = f1, float(delta)
            offsets[c] = current
    return offsets, best


def main():
    manifest = json.load(open(glob.glob("/root/autodl-tmp/work/*/cache/v224/manifest.json")[0], encoding="utf-8"))
    val_rows = [r for r in manifest["samples"] if r["split"] == "validation"]
    subject = {r["sample_id"]: str(r["subject"]) for r in val_rows}

    d0 = np.load(ENSEMBLE_NPZ[0], allow_pickle=True)
    ids = [str(s) for s in d0["sample_ids"]]
    probs = np.zeros((len(ids), 40))
    for path in ENSEMBLE_NPZ:
        dd = np.load(path, allow_pickle=True)
        m = {str(s): i for i, s in enumerate(dd["sample_ids"])}
        probs += dd["probabilities"][[m[s] for s in ids]]
    probs /= len(ENSEMBLE_NPZ)
    logp = np.log(np.clip(probs, 1e-9, 1.0))
    y = d0["labels"].astype(int)
    subs = np.array([subject.get(s, "?") for s in ids])

    base_pred = logp.argmax(1)
    print(f"基线：acc {np.mean(base_pred == y):.4f}  macroF1 {macro_f1(y, base_pred):.4f}")
    print(f"验证集人物数 {len(set(subs))}\n")

    pred_cv = base_pred.copy()
    for s in sorted(set(subs)):
        test = np.where(subs == s)[0]
        tune_idx = np.where(subs != s)[0]
        if len(test) == 0 or len(tune_idx) < len(y) * 0.5:
            continue
        offsets, _ = tune(logp[tune_idx], y[tune_idx], WEAK)
        pred_cv[test] = apply_offsets(logp[test], offsets)

    print(f"留一人物调门槛：acc {np.mean(pred_cv == y):.4f}  macroF1 {macro_f1(y, pred_cv):.4f}")
    print(f"变化：acc {100 * (np.mean(pred_cv == y) - np.mean(base_pred == y)):+.2f} 点，"
          f"F1 {100 * (macro_f1(y, pred_cv) - macro_f1(y, base_pred)):+.2f} 点")

    print("\n弱类 recall 变化：")
    names = {25: "看电视", 24: "玩手机", 26: "玩游戏", 35: "弓步", 19: "打电话", 18: "写字"}
    for c in WEAK:
        m = y == c
        if not m.any():
            continue
        before = float(np.mean(base_pred[m] == c))
        after = float(np.mean(pred_cv[m] == c))
        print(f"  {names[c]}({c:2d}) n={int(m.sum()):2d}  {before:.2f} -> {after:.2f}  ({after - before:+.2f})")


if __name__ == "__main__":
    main()
