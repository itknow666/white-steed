"""结构闸门：不做任何基于标签的调参，只用「这个 take 像不像 3 轮重复」来决定要不要池化。

闸门条件是纯结构的（来自文件名与帧数，与标签无关）：
  1. 该 take 恰好有 3 个轮次；
  2. 三轮的 clip 数完全相同；
  3. 每轮至少 2 个 clip。

满足才池化（λ=1，mean），不满足就退回逐 clip argmax。互异约束只加在满足闸门的 take 上。
这样「要不要用这个先验」不是从 466 段里挑出来的，而是由数据形态自己决定。
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from take_decode import structure, groups, PANEL, DEPLOYED, OUT
from take_decode_v2 import blend, distinct_labels, predict


def main():
    info = structure()
    _, grp = groups(info)
    data, ids = {}, None
    for p in sorted(PANEL.glob("*.npz")):
        with np.load(p) as z:
            data[p.stem] = z["probabilities"].astype(np.float64)
            ids = list(z["sample_ids"])
    y = np.array([info[s]["label"] for s in ids])
    subj = np.array([info[s]["subject"] for s in ids])
    base_p = sum(w * data[k] for k, w in DEPLOYED.items())
    base_pred = base_p.argmax(1)

    # ---- 每个 take 的结构诊断 ----
    takes = defaultdict(lambda: defaultdict(int))
    for sid, v in info.items():
        takes[v["take"]][v["rep"]] += 1
    ok_takes, detail = set(), []
    for take, reps in takes.items():
        lens = [reps.get(r, 0) for r in (1, 2, 3)]
        good = (len(reps) == 3) and (len(set(lens)) == 1) and (lens[0] >= 2)
        if good:
            ok_takes.add(take)
        detail.append((take, lens, good))

    print("按被试统计「三轮等长」的 take")
    for s in sorted(set(subj)):
        mine = [d for d in detail if d[0][0] == s]
        print(f"  {s:7s} take {len(mine):3d} 个，闸门通过 {sum(1 for d in mine if d[2]):3d}"
              f"  ({100*sum(1 for d in mine if d[2])/max(1,len(mine)):.0f}%)"
              f"   轮长分布 {Counter(tuple(d[1]) for d in mine).most_common(4)}")

    # ---- 用真标签量结构一致性（诊断）----
    agree = defaultdict(lambda: [0, 0])
    for key, members in grp.items():
        take, _ = key
        if take not in ok_takes or len(members) < 2:
            continue
        rep = agree[take[0]]
        rep[1] += 1
        rep[0] += len({info[m]["label"] for m in members}) == 1
    print("\n通过的 take 上，同组真标签一致率")
    for s, (a, b) in sorted(agree.items()):
        print(f"  {s:7s} {a}/{b} = {100*a/max(1,b):5.1f}%")

    # ---- 闸门版解码：只对通过的 take 池化 ----
    def gated(lam_outside, use_distinct):
        sc = blend(base_p, ids, grp, 1.0, "mean")          # 全部按 λ=1 池化
        labels = distinct_labels(sc, grp, ids, "soft" if use_distinct else "none")
        # 不通过的 take 退回逐 clip argmax
        for key, members in grp.items():
            if key[0] not in ok_takes:
                for m in members:
                    labels.pop(m, None)
        return predict(labels, base_pred, ids)

    cands = {
        "gate + mean + soft-distinct": gated(0, True),
        "gate + mean": gated(0, False),
    }
    print("\n结果（全部 466）")
    print(f"  基线                      {100*(base_pred==y).mean():6.2f}%  ({int((base_pred==y).sum())}/{len(y)})")
    for name, p in cands.items():
        per = "  ".join(f"{s}={100*(p[subj==s]==y[subj==s]).mean():6.2f}" for s in sorted(set(subj)))
        print(f"  {name:26s} {100*(p==y).mean():6.2f}%  ({int((p==y).sum())}/{len(y)})   [{per}]")

    # 通过闸门的样本占比
    gated_ids = {m for key, mem in grp.items() if key[0] in ok_takes for m in mem}
    print(f"\n闸门覆盖 {len(gated_ids)}/{len(y)} = {100*len(gated_ids)/len(y):.0f}% 的 clip")

    (OUT / "decode_gated.json").write_text(json.dumps({
        "baseline": float(100 * (base_pred == y).mean()),
        "gate_pass_takes": len(ok_takes),
        "gate_total_takes": len(takes),
        "gate_coverage_clips": len(gated_ids),
        "results": {k: float(100 * (v == y).mean()) for k, v in cands.items()},
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
