"""按被试分组的分折脚本：给 subject-level 交叉验证/留出实验提供折划分。

数据里没有直接给「被试」列，但有 provenance.json（每段记录 subject 与 source_clip），
train 与 validation 的被试集合互不相交，所以：
  * 官方 validation（3 位被试）是天然的 held-out 组；
  * 训练集 12 位被试可以再切 K 折，得到 subject-grouped 的内部估计。

输出 JSON 供训练侧读取；本脚本只做划分与体检，不训练。

用法（在 开发源码 下）：
    .venv\\Scripts\\python.exe analysis\\group_split.py --folds 4
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "raw"
OUT = HERE / "out"
NUM_CLASSES = 40


def load_split(split: str) -> list[dict]:
    path = DATA / split / "provenance.json"
    if not path.is_file():
        raise SystemExit(f"[group_split] 缺少 {path}（需要 provenance.json 才能按被试分组）")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["samples"]


def assign_folds(subjects: list[str], counts: dict[str, int], folds: int) -> dict[str, int]:
    """按样本数从大到小贪心分配，每次给当前最小的折，尽量均衡。"""
    buckets = [0] * folds
    mapping: dict[str, int] = {}
    for subject in sorted(subjects, key=lambda s: (-counts[s], s)):
        target = min(range(folds), key=lambda i: (buckets[i], i))
        mapping[subject] = target
        buckets[target] += counts[subject]
    return mapping


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=int, default=4, help="训练集内部的折数（12 位被试，4 折=每折 3 人）")
    parser.add_argument("--out", type=Path, default=OUT / "subject-folds.json")
    args = parser.parse_args()

    train = load_split("train")
    val = load_split("validation")
    train_counts = Counter(s["subject"] for s in train)
    val_counts = Counter(s["subject"] for s in val)
    overlap = set(train_counts) & set(val_counts)

    mapping = assign_folds(list(train_counts), train_counts, args.folds)
    folds = defaultdict(list)
    for sample in train:
        folds[mapping[sample["subject"]]].append(sample)

    print(f"[group_split] train {len(train)} 段 / {len(train_counts)} 位被试；"
          f"validation {len(val)} 段 / {len(val_counts)} 位被试")
    print(f"[group_split] 交集 {sorted(overlap) if overlap else '空'}（必须为空）")
    if overlap:
        raise SystemExit("[group_split] 被试跨划分重叠，分组验证不成立")

    table = []
    for index in range(args.folds):
        rows = folds[index]
        subjects = sorted({r["subject"] for r in rows})
        classes = Counter(r["label"] for r in rows)
        table.append({
            "fold": index,
            "subjects": subjects,
            "n_samples": len(rows),
            "n_classes": len(classes),
            "classes_with_one_sample": sorted(c for c, n in classes.items() if n == 1),
        })
        print(f"[group_split] fold {index}: {len(rows):4d} 段, {len(classes):2d} 类, 被试 {subjects}")

    # 类覆盖体检：这个类在几折里能出现（少于 2 折就没法做稳定估计）
    appear = defaultdict(int)
    for index in range(args.folds):
        for label in {r["label"] for r in folds[index]}:
            appear[label] += 1
    fragile = sorted(label for label in range(NUM_CLASSES) if appear[label] < 2)
    if fragile:
        print(f"[group_split] 注意：{len(fragile)} 个类只在 1 折内出现 → {fragile}，"
              "这些类的折间 F1 方差会很大")

    payload = {
        "kind": "subject_group_kfold",
        "folds": args.folds,
        "seed_note": "贪心均衡分配，不依赖随机数，可复现",
        "subject_to_fold": mapping,
        "fold_summary": table,
        "validation_subjects": sorted(val_counts),
        "train_validation_overlap": sorted(overlap),
        "fragile_classes_single_fold": fragile,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[group_split] 已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
