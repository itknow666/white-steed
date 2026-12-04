"""Package the independently reproduced V15 seed101 weight interpolation."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import fitz

from package_v15_weight_separation import digest, revise_report


EXPECTED_WEIGHT = "9064bdd56e8084db135965c9e71bdcb5d5a02a248681dc5826bbe802b8eb6543"
EXTENDED_WEIGHT = "f9acddeaa5429dafdf3a587b119a896bf8811812f390ebcfc04bd0f9303cf5a3"


def addendum(report, rows, hashes, body_font):
    supplement = fitz.open()
    page = supplement.new_page(width=595.28, height=841.89)
    font = "V15ReportCJK"
    page.insert_font(fontname=font, fontfile=str(body_font))
    navy = (0.04, .19, .25)
    line = (0.77, .83, .85)
    page.insert_text((54, 70), "补充复验及冻结文件", fontname=font, fontsize=22, color=navy)
    page.draw_line((54, 89), (541, 89), color=line, width=1)
    timing = "表内延迟为三次平均延迟的中位数。" if all("timing_runs_ms" in m for _, m in rows) else ""
    paragraphs = [
        "报告主体记录原 V15。此页记录后续固定权重合成及对应的提交文件。",
        "最终候选将原 V15 与 seed101 延训最优 EMA 等权合成。seed101 从 V14 初始化，沿用原始双视图缓存、SuperV15 蒸馏与训练噪声权重，训练 20 轮。公开验证缓存选中第 2 轮。推理使用原 V15 的代码、两种官方模态和本地 YOLO11n 检测器。",
        "在 Linux、Python 3.10.20、PyTorch 2.5.1+cu118 上分别复验 466 段公开验证原图。两张卡的预测 CSV 逐条一致。"
        + timing + "按复现的同卡开发包参考值，公开估分均为 94.27/100。正式分数由组委会使用封闭测试集和固定参考值计算。",
    ]
    top = 107
    for paragraph in paragraphs:
        room = fitz.Rect(54, top, 541, top + 106)
        remaining = page.insert_textbox(room, paragraph, fontname=font, fontsize=11.5,
                                         lineheight=1.48, color=navy)
        assert remaining >= 0
        top += 106 - remaining + 12

    x = (54, 134, 215, 304, 389, 475)
    headings = ("GPU", "命中", "准确率", "Macro F1", "平均 ms", "参数 M")
    for left, title in zip(x, headings):
        page.insert_text((left, top + 13), title, fontname=font, fontsize=11.5, color=navy)
    page.draw_line((54, top + 20), (541, top + 20), color=line, width=.8)
    for index, (gpu, metric) in enumerate(rows, 1):
        cells = (gpu, f"{metric['correct']}/466", f"{metric['accuracy']:.2f}%",
                 f"{metric['macro_f1']:.2f}%", f"{metric['mean_latency_ms']:.2f}", f"{metric['parameters']/1e6:.2f}")
        for left, value in zip(x, cells):
            page.insert_text((left, top + 21 + 24 * index), value, fontname="helv", fontsize=10.5, color=navy)
    top += 90
    page.insert_text((54, top), "冻结文件 SHA256", fontname=font, fontsize=13, color=navy)
    for name, checksum in hashes.items():
        top += 26
        page.insert_text((54, top), name, fontname=font, fontsize=11, color=navy)
        top += 15
        page.insert_text((54, top), checksum, fontname="cour", fontsize=8.4, color=navy)
    page.insert_text((295, 805), "8", fontname="times-roman", fontsize=10, color=navy)
    supplement.subset_fonts()
    report.insert_pdf(supplement)
    supplement.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blend-model", type=Path, required=True)
    parser.add_argument("--metrics-root", type=Path, required=True)
    parser.add_argument("--font-file", type=Path, required=True)
    parser.add_argument("--body-font", type=Path, required=True)
    args = parser.parse_args()
    original = args.original / "官网上传"
    upload = args.output / "官网上传"
    qq = args.output / "QQ发送"
    upload.mkdir(parents=True)
    qq.mkdir(parents=True)
    assert digest(args.blend_model) == EXPECTED_WEIGHT
    weights = qq / "model.pt"
    shutil.copy2(args.blend_model, weights)
    assert digest(weights) == EXPECTED_WEIGHT
    detector = qq / "yolo11n.pt"
    shutil.copy2(args.original / "QQ发送" / detector.name, detector)
    sources = [(gpu, args.metrics_root / key / "v15-seed101-blend50")
               for gpu, key in (("RTX 4090", "4090"), ("RTX 4090D", "4090d"))]
    reference_csv = sources[0][1] / "validation.csv"
    assert reference_csv.read_bytes() == (sources[1][1] / "validation.csv").read_bytes()
    validation = upload / "validation.csv"
    shutil.copy2(reference_csv, validation)
    rows = [(gpu, json.loads((path / "metrics.json").read_text(encoding="utf-8"))) for gpu, path in sources]
    assert all(metric["total"] == 466 and metric["correct"] == 354 for _, metric in rows)

    archive = upload / "V15_submission_code.zip"
    old_archive = original / archive.name
    instructions = (
        "# 跨卡复验权重的生成\n\n"
        "保留原 ZIP 的全部训练与推理代码。在原 V15 训练配方中复用 seed101 的所有配置，"
        "仅将轮数从 8 延长至 20。用 V14 初始化，类别幂次 0.45，batch 2，梯度累积 8，"
        "学习率 8e-6，开启 dyn-jet、ir-jitter，使用原 SuperV15 教师、噪声权重与四折划分。"
        "CPU 数据增强设 OMP_NUM_THREADS=16、MKL_NUM_THREADS=16。用公开验证缓存选中的第 2 轮 EMA。\n\n"
        f"延训 EMA 的 SHA256 为 `{EXTENDED_WEIGHT}`。使用 `training/tools/merge_v15_checkpoints.py` "
        "将原 V15 传给 `--anchor`、延训 EMA 传给 `--donor`，取生成的 `model_50.pt` 并命名为 `model.pt`。"
        "检测文件 `yolo11n.pt` 与它放在同一目录。\n"
    )
    with ZipFile(old_archive) as source, ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=6) as output:
        for entry in source.infolist():
            output.writestr(entry, source.read(entry))
        output.write(Path(__file__).with_name("merge_v15_checkpoints.py"), "training/tools/merge_v15_checkpoints.py")
        output.writestr("training/跨卡复验权重复现.md", instructions)
    with ZipFile(archive) as built:
        assert built.testzip() is None and len(built.infolist()) <= 256 and archive.stat().st_size <= 20 * 2**20
        assert sum(entry.file_size for entry in built.infolist()) <= 64 * 2**20
        assert not any(name.endswith((".pt", ".pth", ".safetensors")) for name in built.namelist())

    pdf_name = "V15_技术报告.pdf"
    hashes = {"分类权重 model.pt": digest(weights), "检测器 yolo11n.pt": digest(detector),
              "代码 ZIP": digest(archive), "验证 CSV": digest(validation)}
    replacements = [(digest(old_archive), hashes["代码 ZIP"]),
                    (digest(args.original / "QQ发送/model.pt"), hashes["分类权重 model.pt"]),
                    (digest(original / validation.name), hashes["验证 CSV"])]
    with TemporaryDirectory(prefix="wujie-v15-report-") as temporary:
        stage = original / pdf_name
        for index, (old, new) in enumerate(replacements):
            next_pdf = Path(temporary) / f"revision_{index}.pdf"
            revise_report(stage, next_pdf, old, new, args.font_file)
            stage = next_pdf
        with fitz.open(stage) as report:
            addendum(report, rows, hashes, args.body_font)
            report.save(upload / pdf_name, garbage=4, deflate=True)
    (args.output / "V15_作品自述.md").write_text(
        "## 观行知意 V15 · 深度与红外双视图动作识别\n\n"
        "系统读取同步的深度图和红外图，使用红外人物检测定位全身与上半身视图。共享 VideoMAE 主干与动态时空头输出 40 类动作得分。\n\n"
        "最终冻结权重由原 V15 和 seed101 延训最佳 EMA 等权合成。训练入口为 `training/tools/v15_train_student.py`，配方与权重合成方式见 ZIP 内的 `training/跨卡复验权重复现.md`。"
        "推理入口为根目录的 `inference.py` 和 `config.json`，权重 `model.pt` 与 `yolo11n.pt` 在同一目录。\n\n"
        "在 RTX 4090 与 4090D 的 Linux 离线环境中，466 段公开验证的预测逐条一致，均答对 354 段，准确率 75.97%，Macro F1 73.86%。随作品提交的 CSV 对应这一冻结权重。\n",
        encoding="utf-8")
    print(json.dumps(hashes, ensure_ascii=False))


if __name__ == "__main__":
    main()
