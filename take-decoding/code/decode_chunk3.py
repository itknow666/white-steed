"""可部署版：把「连续 3 段录制」当成一个 take 的 3 轮。

文件名只给了两件事：
  * 每段录制（轮）的起始帧号会回落 → 能把「轮」切准；
  * 每段录制内部的帧号连续 → 轮内顺序可靠。
缺的是「哪 3 轮属于同一个 take」。这里用一个纯结构的假设：一次 take 恰好跑 3 轮，
且三轮在时间上连续。于是把同一被试的录制按时间排好，每 3 段一组。

这个假设对不对，直接用 source_clip 的真值量。
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from take_decode import structure, BASE, OUT, PANEL, DEPLOYED
import numpy as np
from take_decode_v2 import blend, distinct_labels, predict

PAT = re.compile(r"_(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})\.(\d{3})_(\d+)\.", re.I)


def recordings(info):
    """把 clip 归并成「录制段」（帧号回落即新段）。"""
    clips = []
    for sid, v in info.items():
        d = BASE / "开发源码" / "data" / "raw" / "validation" / v["dir"] / "IR"
        nums = [int(m.group(6)) for f in sorted(d.glob("*.png")) if (m := PAT.search(f.name))]
        if nums and v["t"] is not None:
            clips.append({"sid": sid, "subject": v["subject"], "t": v["t"],
                          "lo": min(nums), "truth": (v["take"], v["rep"])})
    clips.sort(key=lambda c: (c["subject"], c["t"], c["sid"]))
    recs, cur = [], []
    for c in clips:
        if cur and (c["subject"] != cur[-1]["subject"] or c["lo"] < cur[-1]["lo"] - 1):
            recs.append(cur)
            cur = []
        cur.append(c)
    if cur:
        recs.append(cur)
    for r in recs:
        r.sort(key=lambda c: c["t"])
    return recs


def chunk3(recs):
    """同一被试内，每 3 段连续录制组成一个 take。"""
    by_sub = defaultdict(list)
    for r in recs:
        by_sub[r[0]["subject"]].append(r)
    grp = defaultdict(list)
    for subj, rs in by_sub.items():
        rs.sort(key=lambda r: r[0]["t"])
        for gi in range(0, len(rs) - 2, 3):
            triple = rs[gi:gi + 3]
            k = min(len(r) for r in triple)
            for pos in range(k):
                for r in triple:
                    grp[((subj, gi // 3), pos)].append(r[pos]["sid"])
    return grp


def main():
    info = structure()
    recs = recordings(info)
    print(f"录制段 {len(recs)} 段；每段 clip 数分布 {sorted(Counter(len(r) for r in recs).items())[:8]}")
    by_sid = {sid: v for sid, v in info.items()}
    grp = chunk3(recs)

    tot = exact = take_same = lab_same = 0
    for key, members in grp.items():
        if len(members) < 2:
            continue
        tot += 1
        truths = [by_sid[m]["take"] for m in members]
        exact += len(set(truths)) == 1
        take_same += len({t for t in truths}) == 1
        lab_same += len({by_sid[m]["label"] for m in members}) == 1
    print(f"\n分组 {tot} 个：同属一个真 take 的 {take_same}='{100*take_same/max(1,tot):.1f}%'，"
          f"真标签一致 {lab_same} = {100*lab_same/max(1,tot):.1f}%")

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
    pred = predict(labels, base_pred, ids)
    print(f"\n结果：基线 {100*(base_pred==y).mean():.2f}%  →  "
          f"chunk3 解码 {100*(pred==y).mean():.2f}%  ({int((pred==y).sum())}/{len(y)})")
    for s in sorted(set(subj)):
        m = subj == s
        print(f"   {s:7s} {100*(pred[m]==y[m]).mean():6.2f}%  (基线 {100*(base_pred[m]==y[m]).mean():6.2f}%)")

    (OUT / "decode_chunk3.json").write_text(json.dumps({
        "recordings": len(recs), "groups": len(grp), "groups_with_2plus": tot,
        "same_take": 100 * take_same / max(1, tot),
        "label_agreement": 100 * lab_same / max(1, tot),
        "baseline": float(100 * (base_pred == y).mean()),
        "chunk3": float(100 * (pred == y).mean()),
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()


