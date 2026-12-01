"""按被试重切缓存：把 v128 缓存拆成「留出组当验证、其余当训练」的新缓存。

为什么不能只改 manifest：`Clips` 用 `cache/{split}.npy` 存取，行号必须与该 split 的数组
一一对应。只改 split 标签会让行号错位，于是必须真正重写数组。

用法（在 开发源码 下）：
    python analysis/build_fold_cache.py --source cache/v128 --output cache/fold-A --fold A
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold", choices=("A", "B"), required=True)
    args = parser.parse_args()

    meta = json.loads((args.source / "manifest.json").read_text(encoding="utf-8"))
    rows = meta["samples"]
    train_subjects = sorted({r["subject"] for r in rows if r["split"] == "train"})
    if len(train_subjects) != 12:
        raise SystemExit(f"训练被试应为 12 位，实际 {len(train_subjects)}")
    held = train_subjects[:6] if args.fold == "A" else train_subjects[6:]

    train_pool = [r for r in rows if r["split"] == "train"]
    train_index = {id(r): i for i, r in enumerate(train_pool)}
    keep = [i for i, r in enumerate(train_pool) if r["subject"] not in held]
    held_rows = [i for i, r in enumerate(train_pool) if r["subject"] in held]

    print(f"fold {args.fold}: 留出 {held}")
    print(f"  训练 {len(keep)} 段，验证 {len(held_rows)} 段（官方 validation 的 466 段本次不使用）")

    source_train = np.load(args.source / "train.npy", mmap_mode="r")
    train_array = np.asarray(source_train[keep])
    val_array = np.asarray(source_train[held_rows])

    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "train.npy", train_array)
    np.save(args.output / "validation.npy", val_array)

    new_rows = []
    for split, indices in (("train", keep), ("validation", held_rows)):
        for new_row, index in enumerate(indices):
            item = dict(train_pool[index])
            item["split"] = split
            item["row"] = new_row
            new_rows.append(item)

    new_meta = dict(meta)
    new_meta["samples"] = new_rows
    new_meta["fold"] = args.fold
    new_meta["held_out_subjects"] = held
    new_meta["note"] = "subject-group holdout；官方 validation 的 466 段未参与本次实验"
    (args.output / "manifest.json").write_text(json.dumps(new_meta, ensure_ascii=False), encoding="utf-8")

    print(f"  已写入 {args.output}（train {train_array.shape}，validation {val_array.shape}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
