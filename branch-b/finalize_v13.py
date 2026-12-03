"""构建并验证"稳定子集偏移"版（submit_v13）。

偏移只用两个符号稳定的类：看电视 25 = +1.25，弓步 35 = +1.40
（三次留一人物搜索的均值；其余四类符号不稳，全部置 0）

用法：
    python /root/autodl-tmp/finalize_v13.py
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

PKG_ROOT = Path("/root/autodl-tmp/v7code")
DST = Path("/root/autodl-tmp/submit_v13")
WEIGHTS = Path("/root/autodl-tmp/v8m3.pt")
CFG_SRC = Path("/root/autodl-tmp/cfg3.json")
MANIFEST = Path("/root/autodl-tmp/manifest_re.json")
OFFSETS = {25: 1.25, 35: 1.40}

PATCH_OLD = "            return (scores/total).cpu().tolist()\n"
PATCH_NEW = (
    "            offsets = self.config.get('class_offsets')\n"
    "            if offsets:\n"
    "                import torch as _torch\n"
    "                vec = _torch.tensor([float(offsets.get(str(i), 0.0)) for i in range(40)],\n"
    "                                    device=scores.device)\n"
    "                scores = scores * _torch.exp(vec)\n"
    "            return (scores/total).cpu().tolist()\n"
)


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


def build():
    for f in (WEIGHTS, CFG_SRC):
        assert f.is_file(), f"缺少 {f}"
    pkg = sorted(p for p in PKG_ROOT.iterdir() if p.is_dir())[0]
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(pkg, DST)
    shutil.copy2(WEIGHTS, DST / WEIGHTS.name)

    config = json.loads(CFG_SRC.read_text(encoding="utf-8"))
    config["class_offsets"] = {str(k): v for k, v in OFFSETS.items()}
    (DST / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    inf = DST / "inference.py"
    source = inf.read_text(encoding="utf-8")
    assert source.count(PATCH_OLD) == 1
    inf.write_text(source.replace(PATCH_OLD, PATCH_NEW), encoding="utf-8")
    print(f"已构建 {DST}，偏移 {config['class_offsets']}")
    return DST


def evaluate(dst):
    sys.path.insert(0, str(dst))
    from inference import Model

    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    cfg["weights_path"] = str(dst / cfg["weights_file"])
    cfg["package_dir"] = str(dst)
    model = Model(cfg, "cuda")
    print(f"模型加载：参数 {model.parameters:,}")

    rows = [r for r in json.loads(MANIFEST.read_text(encoding="utf-8"))["samples"]
            if r["split"] == "validation"]
    preds, labels = [], []
    started = time.time()
    for i, r in enumerate(rows, 1):
        sample = Path(r["depth_dir"]).resolve().parent
        score = np.asarray(model.predict(str(sample)), dtype=float)
        preds.append(int(score.argmax()))
        labels.append(int(r["label"]))
        if i % 100 == 0:
            print(f"  {i}/{len(rows)}  {time.time() - started:.0f}s", flush=True)
    preds, labels = np.array(preds), np.array(labels)
    print(f"\n最终：acc {np.mean(preds == labels):.4f}   macroF1 {macro_f1(labels, preds):.4f}   "
          f"耗时 {time.time() - started:.0f}s")


if __name__ == "__main__":
    evaluate(build())
