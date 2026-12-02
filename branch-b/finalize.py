"""一条命令：写入弱类偏移 -> 重建提交目录 -> 打补丁 -> 自检 -> 跑完验证并输出最终分数。

幂等：重复执行结果一致；失败不会留下半成品（每次都从干净包重建）。

用法：
    python /root/autodl-tmp/finalize.py
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

PKG_ROOT = Path("/root/autodl-tmp/v7code")
DST = Path("/root/autodl-tmp/submit_v10")
WEIGHTS = Path("/root/autodl-tmp/v8m3.pt")
CFG_SRC = Path("/root/autodl-tmp/cfg3.json")
MANIFEST = Path("/root/autodl-tmp/manifest_re.json")
OFFSETS = {25: 1.00, 24: -0.75, 26: 0.50, 35: 1.25, 19: -2.00, 18: -1.50}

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
    pkg = sorted(p for p in PKG_ROOT.iterdir() if p.is_dir())[0]
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(pkg, DST)

    assert WEIGHTS.is_file(), f"缺少权重 {WEIGHTS}"
    shutil.copy2(WEIGHTS, DST / WEIGHTS.name)

    config = json.loads(CFG_SRC.read_text(encoding="utf-8"))
    config["class_offsets"] = {str(k): v for k, v in OFFSETS.items()}
    (DST / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    inf = DST / "inference.py"
    source = inf.read_text(encoding="utf-8")
    assert "half = max(8" not in source, "来源包带了 TTA，中止"
    if source.count(PATCH_OLD) != 1:
        raise SystemExit(f"补丁锚点出现 {source.count(PATCH_OLD)} 次，中止")
    inf.write_text(source.replace(PATCH_OLD, PATCH_NEW), encoding="utf-8")

    final = inf.read_text(encoding="utf-8")
    assert "half = max(8" not in final and "class_offsets" in final
    return DST


def evaluate(dst):
    sys.path.insert(0, str(dst))
    from inference import Model

    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    cfg["weights_path"] = str(dst / cfg["weights_file"])
    cfg["package_dir"] = str(dst)
    model = Model(cfg, "cuda")
    print(f"模型已加载：参数 {model.parameters:,}，组件 {len(cfg['components'])}，"
          f"偏移 {cfg['class_offsets']}")

    rows = [r for r in json.loads(MANIFEST.read_text(encoding="utf-8"))["samples"]
            if r["split"] == "validation"]
    preds, labels = [], []
    started = time.time()
    for i, r in enumerate(rows, 1):
        sample = Path(r["depth_dir"]).resolve().parent
        scores = np.asarray(model.predict(str(sample)), dtype=float)
        preds.append(int(scores.argmax()))
        labels.append(int(r["label"]))
        if i % 100 == 0:
            print(f"  {i}/{len(rows)}  {time.time() - started:.0f}s", flush=True)
    preds, labels = np.array(preds), np.array(labels)
    acc, f1 = float(np.mean(preds == labels)), macro_f1(labels, preds)
    print(f"\n最终：acc {acc:.4f}   macroF1 {f1:.4f}   耗时 {time.time() - started:.0f}s")
    return acc, f1


if __name__ == "__main__":
    d = build()
    print(f"目录已重建：{d}")
    evaluate(d)
