"""只打包推理必需的文件，并自动核对提交硬限制。

用法：
    python /root/autodl-tmp/pack_submit.py

输出：
    /root/autodl-tmp/submit_final.zip   并打印文件数、压缩大小、解压大小与是否合规
"""
import json
import shutil
import zipfile
from pathlib import Path

SRC = Path("/root/autodl-tmp/submit_v10")
DST = Path("/root/autodl-tmp/submit_final")
ZIP = Path("/root/autodl-tmp/submit_final.zip")

REQUIRED = [
    "inference.py", "predict.py", "depth_ir_io.py", "build_cache.py", "crop_policy.py",
    "videomae_model.py", "candidate_models.py", "raw_model.py", "ig65m_backbone.py",
    "config.json", "yolo11n.pt", "classes.json",
]
LIMITS = {"zip_bytes": 20 * 1024 * 1024, "files": 256, "unzip_bytes": 64 * 1024 * 1024}


def main():
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    missing = []
    for name in REQUIRED:
        src = SRC / name
        if src.is_file():
            shutil.copy2(src, DST / name)
        else:
            missing.append(name)
    if missing:
        print(f"注意：以下文件在源目录里不存在，已跳过：{missing}")

    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(DST.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(DST))

    with zipfile.ZipFile(ZIP) as zf:
        infos = zf.infolist()
        unzip_bytes = sum(i.file_size for i in infos)
    zip_bytes = ZIP.stat().st_size
    count = len(infos)

    print(f"文件数 {count} / {LIMITS['files']}")
    print(f"压缩后 {zip_bytes / 2**20:.2f} MiB / {LIMITS['zip_bytes'] / 2**20:.0f} MiB")
    print(f"解压后 {unzip_bytes / 2**20:.2f} MiB / {LIMITS['unzip_bytes'] / 2**20:.0f} MiB")
    ok = count <= LIMITS["files"] and zip_bytes <= LIMITS["zip_bytes"] and unzip_bytes <= LIMITS["unzip_bytes"]
    print("结论：" + ("合规" if ok else "不合规，需要继续裁剪"))
    print("\n包含文件：")
    for info in infos:
        print(f"  {info.filename:28s} {info.file_size / 2**10:8.1f} KiB")

    params = json.loads((SRC / "config.json").read_text(encoding="utf-8"))
    print(f"\n配置：{len(params['components'])} 个组件，class_offsets={params.get('class_offsets')}")


if __name__ == "__main__":
    main()
