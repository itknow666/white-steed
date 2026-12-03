"""v13 最终交付：打包 + 生成验证集 CSV + 核对提交硬限制。

用法：
    python /root/autodl-tmp/ship_v13.py
"""
import csv
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

SRC = Path("/root/autodl-tmp/submit_v13")
DST = Path("/root/autodl-tmp/submit_v13_pkg")
ZIP = Path("/root/autodl-tmp/submit_v13.zip")
CSV_OUT = Path("/root/autodl-tmp/validation_predictions_v13.csv")
MANIFEST = Path("/root/autodl-tmp/manifest_re.json")

REQUIRED = [
    "inference.py", "predict.py", "depth_ir_io.py", "build_cache.py", "crop_policy.py",
    "videomae_model.py", "candidate_models.py", "raw_model.py", "ig65m_backbone.py",
    "config.json", "yolo11n.pt", "classes.json",
]
LIMITS = {"zip": 20 * 1024 * 1024, "files": 256, "unzip": 64 * 1024 * 1024}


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


def pack():
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    copied, missing = [], []
    for name in REQUIRED:
        src = SRC / name
        if src.is_file():
            shutil.copy2(src, DST / name)
            copied.append(name)
        else:
            missing.append(name)
    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in sorted(DST.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(DST))
    with zipfile.ZipFile(ZIP) as zf:
        unzip = sum(i.file_size for i in zf.infolist())
        count = len(zf.infolist())
    size = ZIP.stat().st_size
    print(f"打包：{count} 个文件 / 压缩 {size / 2**20:.2f} MiB / 解压 {unzip / 2**20:.2f} MiB")
    print(f"限额：{LIMITS['files']} 文件 / {LIMITS['zip'] / 2**20:.0f} MiB / {LIMITS['unzip'] / 2**20:.0f} MiB")
    ok = count <= LIMITS["files"] and size <= LIMITS["zip"] and unzip <= LIMITS["unzip"]
    print("结论：" + ("合规 ✓" if ok else "不合规 ✗"))
    if missing:
        print(f"注意：以下文件缺失，未打包：{missing}")


def make_csv():
    sys.path.insert(0, str(SRC))
    from inference import Model

    cfg = json.loads((SRC / "config.json").read_text(encoding="utf-8"))
    cfg["weights_path"] = str(SRC / cfg["weights_file"])
    cfg["package_dir"] = str(SRC)
    model = Model(cfg, "cuda")
    print(f"\n模型加载：参数 {model.parameters:,}，偏移 {cfg.get('class_offsets')}")

    rows = [r for r in json.loads(MANIFEST.read_text(encoding="utf-8"))["samples"]
            if r["split"] == "validation"]
    records, labels, preds = [], [], []
    started = time.time()
    for i, r in enumerate(rows, 1):
        sample = Path(r["depth_dir"]).resolve().parent
        score = np.asarray(model.predict(str(sample)), dtype=float)
        label = int(score.argmax())
        records.append((r["sample_id"], label))
        labels.append(int(r["label"]))
        preds.append(label)
        if i % 150 == 0:
            print(f"  {i}/{len(rows)}  {time.time() - started:.0f}s", flush=True)

    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "predicted_class"])
        writer.writerows(records)
    labels, preds = np.array(labels), np.array(preds)
    print(f"\n已写出 {CSV_OUT}（{len(records)} 行）")
    print(f"acc {np.mean(preds == labels):.4f}   macroF1 {macro_f1(labels, preds):.4f}")


if __name__ == "__main__":
    pack()
    make_csv()
