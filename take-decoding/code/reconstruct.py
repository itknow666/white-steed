"""只用文件名重建 (take, 轮, 轮内位次)，然后和 source_clip 的真值比对。

两条信号，都只来自文件名：
  1. **帧号回落 = 新的一次录制**。每次录制帧号从 ~20 重新开始，
     所以按时间排序后，帧号比前一个 clip 的首帧还小就切 take。
  2. **轮内间隔 ≤ 32 s，跨轮间隔 ≥ 51 s**（验证集实测），
     所以 take 内按 40 s 切轮，分界是干净的。

这个脚本先只回答一个问题：这样切出来的 (take, rep) 和真值差多少。
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from take_decode import structure, BASE, OUT

PAT = re.compile(r"_(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})\.(\d{3})_(\d+)\.", re.I)
REP_GAP = 40.0


def read_clips(info):
    clips = []
    for sid, v in info.items():
        d = BASE / "开发源码" / "data" / "raw" / "validation" / v["dir"] / "IR"
        fs = sorted(d.glob("*.png"))
        nums = [int(m.group(6)) for f in fs if (m := PAT.search(f.name))]
        if not nums:
            continue
        clips.append({"sid": sid, "subject": v["subject"], "t": v["t"], "lo": min(nums),
                      "hi": max(nums), "truth": (v["take"], v["rep"])})
    return clips


def segment(clips):
    """按 被试 → 帧号回落切 take → 40 s 切轮。返回 {(take_id, pos): [sid]}。"""
    clips = [c for c in clips if c["t"] is not None]
    clips.sort(key=lambda c: (c["subject"], c["t"], c["sid"]))
    takes, cur, prev = [], [], None
    for c in clips:
        new = (prev is None or c["subject"] != prev["subject"]
               or c["lo"] < prev["lo"] - 1)          # 帧号回落 = 新录制
        if new and cur:
            takes.append(cur)
            cur = []
        cur.append(c)
        prev = c
    if cur:
        takes.append(cur)

    grp = defaultdict(list)
    for ti, t in enumerate(takes):
        reps, r = [], []
        for c in t:
            if r and c["t"] - r[-1]["t"] > REP_GAP:
                reps.append(r)
                r = []
            r.append(c)
        if r:
            reps.append(r)
        for ri, rep in enumerate(reps):
            rep.sort(key=lambda c: c["t"])
            for pos, c in enumerate(rep):
                grp[(ti, ri, pos)].append(c["sid"])
    return grp, takes


def main():
    info = structure()
    clips = read_clips(info)
    grp, takes = segment(clips)
    print(f"重建：take {len(takes)} 个，动作组 {len(grp)} 个，覆盖 clip {sum(len(v) for v in grp.values())}/{len(info)}")

    by_sid = {c["sid"]: c for c in clips}
    # 与真值比对：重建的组内是否同 (take, rep)
    exact = part = tot = 0
    for key, members in grp.items():
        if len(members) < 2:
            continue
        tot += 1
        truths = [by_sid[m]["truth"] for m in members]
        exact += len(set(truths)) == 1
        part += len({t[0] for t in truths}) == 1
    print(f"\n与真值比对（{tot} 个重建动作组）：")
    print(f"  (take, 轮) 完全一致  {exact}/{tot} = {100*exact/max(1,tot):.1f}%")
    print(f"  至少 take 一致      {part}/{tot} = {100*part/max(1,tot):.1f}%")

    # 真标签一致性（诊断）：重建的组里标签是否真的相同
    agree = 0
    for key, members in grp.items():
        if len(members) < 2:
            continue
        agree += len({info[m]["label"] for m in members}) == 1
    print(f"  组内真标签一致      {agree}/{tot} = {100*agree/max(1,tot):.1f}%")

    # 每次重建 take 有几轮
    reps_per_take = Counter(len({k[1] for k in grp if k[0] == ti}) for ti in range(len(takes)))
    print(f"\n每个 take 的轮数分布: {sorted(reps_per_take.items())}")
    sizes = Counter(len(v) for v in grp.values())
    print(f"动作组大小分布: {sorted(sizes.items())}")

    (OUT / "reconstruct.json").write_text(json.dumps({
        "takes": len(takes), "groups": len(grp),
        "exact_take_rep_agreement": 100 * exact / max(1, tot),
        "take_only_agreement": 100 * part / max(1, tot),
        "label_agreement_within_group": 100 * agree / max(1, tot),
        "groups": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in grp.items()},
    }, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
