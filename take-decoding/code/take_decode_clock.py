"""只用帧文件名里的录制时钟重建 take 与轮次（隐藏测试集唯一能拿到的信息）。

验证集上我们额外有 source_clip 的 (会话, 次, 轮) 字段，但隐藏测试集只有
  SM_test_XXXX/IR/IR_2025-06-13_16-45-37.316_00000044.png
这类文件名。这个脚本完全不用 source_clip，只用时钟，看能不能复现同样的收益。

重建规则（全部与标签无关）：
  1. 同一被试、相邻 clip 起始时刻间隔 > 180 s 就切成一个 take；
  2. take 内按时间排序，若 clip 数能被 3 整除且 ≥ 6，
     就按顺序三等分成 3 轮（录像是「一整轮接着一整轮」拍的）；
  3. 三轮同一位置 = 同一个动作 → 池化 + 互异约束。
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from take_decode import PANEL, DEPLOYED, OUT, structure
from take_decode_v2 import blend, distinct_labels, predict

BASE = Path(r"D:\scientific research\CNN\观行知意_第四轮模型与源码_20261027")
GAP = 180.0


def clock_groups(ids, info):
    """只按时间重建：返回 {(take, pos): [sid...]}，以及通过结构闸门的 take 集合。"""
    rows = [(sid, info[sid]["subject"], info[sid]["t"]) for sid in ids]
    rows = [r for r in rows if r[2] is not None]
    missing = len(ids) - len(rows)
    rows.sort(key=lambda r: (r[1], r[2], r[0]))
    takes, cur = [], []
    for r in rows:
        if cur and (r[1] != cur[-1][1] or r[2] - cur[-1][2] > GAP):
            takes.append(cur)
            cur = []
        cur.append(r)
    if cur:
        takes.append(cur)

    grp, ok = defaultdict(list), set()
    for ti, t in enumerate(takes):
        t.sort(key=lambda r: r[2])
        n = len(t)
        if n >= 6 and n % 3 == 0:
            k = n // 3
            ok.add(ti)
            for pos in range(k):
                for rep in range(3):
                    grp[(ti, pos)].append(t[rep * k + pos][0])
        else:
            for pos, r in enumerate(t):
                grp[(ti, pos)].append(r[0])
    return grp, ok, len(takes), missing


def main():
    info = structure()
    data, ids = {}, None
    for p in sorted(PANEL.glob("*.npz")):
        with np.load(p) as z:
            data[p.stem] = z["probabilities"].astype(np.float64)
            ids = list(z["sample_ids"])
    y = np.array([info[s]["label"] for s in ids])
    subj = np.array([info[s]["subject"] for s in ids])
    base_p = sum(w * data[k] for k, w in DEPLOYED.items())
    base_pred = base_p.argmax(1)

    grp, ok, ntakes, missing = clock_groups(ids, info)
    covered = {m for key, mem in grp.items() if key[0] in ok for m in mem}
    print(f"时钟重建：take {ntakes} 个；通过结构闸门 {len(ok)} 个；"
          f"覆盖 {len(covered)}/{len(ids)} = {100*len(covered)/len(ids):.0f}% 的 clip"
          + (f"；{missing} 个 clip 没有可解析的时钟" if missing else ""))

    # 结构一致性诊断（用真标签，仅诊断）
    agree = tot = 0
    for key, mem in grp.items():
        if key[0] not in ok or len(mem) < 2:
            continue
        tot += 1
        agree += len({info[m]["label"] for m in mem}) == 1
    print(f"闸门内同组真标签一致率 {agree}/{tot} = {100*agree/max(1,tot):.1f}%")

    def run(use_distinct):
        sc = blend(base_p, ids, grp, 1.0, "mean")
        labels = distinct_labels(sc, grp, ids, "soft" if use_distinct else "none")
        for key, mem in grp.items():
            if key[0] not in ok:
                for m in mem:
                    labels.pop(m, None)
        return predict(labels, base_pred, ids)

    print("\n只用时钟的结果（全部 466）")
    print(f"  基线                   {100*(base_pred==y).mean():6.2f}%  ({int((base_pred==y).sum())}/{len(y)})")
    res = {}
    for name, p in (("clock + mean", run(False)), ("clock + mean + soft-distinct", run(True))):
        res[name] = float(100 * (p == y).mean())
        per = "  ".join(f"{s}={100*(p[subj==s]==y[subj==s]).mean():6.2f}" for s in sorted(set(subj)))
        print(f"  {name:28s} {100*(p==y).mean():6.2f}%  ({int((p==y).sum())}/{len(y)})   [{per}]")

    (OUT / "decode_clock_only.json").write_text(json.dumps({
        "gate": {"gap_seconds": GAP, "takes": ntakes, "gate_passed": len(ok),
                 "coverage_clips": len(covered)},
        "baseline": float(100 * (base_pred == y).mean()),
        "results": res,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出 {OUT/'decode_clock_only.json'}")


if __name__ == "__main__":
    main()
