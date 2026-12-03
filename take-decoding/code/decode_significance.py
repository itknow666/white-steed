"""精确结构版解码的显著性检验 + 修好了哪些混淆。

为什么单独做：这个项目历史上每次「提升」的 McNemar 都没过 0.05（最好的一次 p=0.073），
所以 +17 段必须给出配对检验，否则不该写进报告。
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
from scipy.stats import binomtest

from take_decode import structure, groups, PANEL, DEPLOYED, OUT
from take_decode_v2 import blend, distinct_labels, predict

# 与 take_decode_gated.py 完全一致的闸门：三轮等长、恰好三轮、每轮 ≥2
from collections import defaultdict


def main():
    info = structure()
    _, grp = groups(info)
    takes = defaultdict(lambda: defaultdict(int))
    for sid, v in info.items():
        takes[v["take"]][v["rep"]] += 1
    ok = {t for t, reps in takes.items()
          if len(reps) == 3 and len(set(reps.values())) == 1 and list(reps.values())[0] >= 2}

    data, ids = {}, None
    for p in sorted(PANEL.glob("*.npz")):
        with np.load(p) as z:
            data[p.stem] = z["probabilities"].astype(np.float64)
            ids = list(z["sample_ids"])
    y = np.array([info[s]["label"] for s in ids])
    subj = np.array([info[s]["subject"] for s in ids])
    base_p = sum(w * data[k] for k, w in DEPLOYED.items())
    base_pred = base_p.argmax(1)

    sc = blend(base_p, ids, grp, 1.0, "mean")
    labels = distinct_labels(sc, grp, ids, "soft")
    for key, mem in grp.items():
        if key[0] not in ok:
            for m in mem:
                labels.pop(m, None)
    pred = predict(labels, base_pred, ids)

    base_ok = base_pred == y
    new_ok = pred == y
    fixed = int((~base_ok & new_ok).sum())
    broke = int((base_ok & ~new_ok).sum())
    print(f"基线 {base_ok.sum()}/{len(y)} = {100*base_ok.mean():.2f}%")
    print(f"解码 {new_ok.sum()}/{len(y)} = {100*new_ok.mean():.2f}%")
    print(f"修正 {fixed}，破坏 {broke}，净 {fixed-broke:+d}")
    # McNemar 精确检验（双侧）
    p = binomtest(min(fixed, broke), fixed + broke, 0.5).pvalue if fixed + broke else 1.0
    print(f"McNemar 精确检验：b={fixed}, c={broke}, p = {p:.4f}")

    per = {}
    for s in sorted(set(subj)):
        m = subj == s
        f = int((~base_ok[m] & new_ok[m]).sum())
        b = int((base_ok[m] & ~new_ok[m]).sum())
        per[s] = {"base": 100 * base_ok[m].mean(), "new": 100 * new_ok[m].mean(),
                  "fixed": f, "broke": b}
        print(f"  {s:7s} {100*base_ok[m].mean():6.2f} → {100*new_ok[m].mean():6.2f}  (+{f}/-{b})")

    # 修好了哪些混淆
    classes = [c.split("_", 1)[1] for c in json.loads(
        (OUT.parent.parent / "运行代码" / "classes.json").read_text(encoding="utf-8"))]
    print("\n被修正的 (真类 ← 基线误判) 计数：")
    for (t, w), c in Counter((classes[y[i]], classes[base_pred[i]])
                             for i in np.nonzero(~base_ok & new_ok)[0]).most_common(12):
        print(f"  {t:24s} ← {w:22s} {c}")
    print("\n被破坏的 (真类 ← 解码误判) 计数：")
    for (t, w), c in Counter((classes[y[i]], classes[pred[i]])
                             for i in np.nonzero(base_ok & ~new_ok)[0]).most_common(10):
        print(f"  {t:24s} ← {w:22s} {c}")

    (OUT / "decode_significance.json").write_text(json.dumps({
        "baseline": float(100 * base_ok.mean()), "decoded": float(100 * new_ok.mean()),
        "fixed": fixed, "broke": broke, "net": fixed - broke, "mcnemar_p": float(p),
        "per_subject": per, "n_gate_passed_takes": len(ok), "n_takes": len(takes),
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
