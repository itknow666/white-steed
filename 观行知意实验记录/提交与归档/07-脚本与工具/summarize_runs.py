"""Build the experiment scoreboard from completed JSON results."""
import argparse
import csv
import json
from math import comb
from pathlib import Path


def score(acc, f1, latency, ref_acc, ref_latency):
    ratio = min(acc/ref_acc, 1.)
    gain = min(max(acc-ref_acc, 0.)/min(15.,100.-ref_acc),1.)
    parts = (60.*ratio, 20.*gain, .1*f1, 10.*ratio*min(1.,ref_latency/latency))
    return (*parts,sum(parts))


def predictions(path):
    with path.open(newline="",encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        return {row["sample_id"]:int(row["predicted_class"]) for row in rows}


def read_runs(root):
    runs = []
    for folder, machine in (("4090d","4090D"),("4090","4090")):
        for path in sorted(root.glob(f"{folder}/*/metrics.json")):
            info = json.loads(path.read_text(encoding="utf-8"))
            if info.get("total") == 466:
                runs.append((path.parent.name,info,path.parent/"validation.csv",machine))
    paths = sorted(root.glob("4090/public_replay/*.json")) + sorted(root.glob("4090/temporal_v15/*.json"))
    paths.extend(sorted(root.glob("4090/v15_tail/v15_tail.json")))
    paths.extend(sorted(root.glob("4090/v15_mirror/*.json")))
    for path in paths:
        info = json.loads(path.read_text(encoding="utf-8"))
        if info.get("n") == 466:
            runs.append((path.stem,info,path.with_suffix(".csv"),"4090"))
    path = root/"4090/swin_temporal/swin_temporal.json"
    if path.exists():
        info = json.loads(path.read_text(encoding="utf-8"))
        runs.append((path.stem,info,path.with_suffix(".csv"),"4090"))
    return runs


def paired_difference(labels, before, after):
    assert labels.keys()==before.keys()==after.keys()
    gains = sum(after[key]==label and before[key]!=label for key,label in labels.items())
    losses = sum(after[key]!=label and before[key]==label for key,label in labels.items())
    total = gains+losses
    p = min(1., 2*sum(comb(total,i) for i in range(min(gains,losses)+1))/2**total)
    return gains,losses,p


def generate(root, destination, manifest=None):
    runs = read_runs(root)
    if not runs:
        raise ValueError("No completed public replays")
    references = {machine:(info["accuracy"],info["mean_latency_ms"]) for name,info,_,machine in runs if name=="v1"}
    fallback = (100*255/466,91.11)
    anchors = {machine:predictions(path) for name,_,path,machine in runs if name=="base" and path.is_file()}
    lines = [
        "# 观行知意双卡探索结果",
        "",
        "公开验证集各 466 段。原始 PNG 单段推理，首段计入分类指标，延迟从第二段计。"
        "参数包含参与推理的已冻结模块与检测器。",
        "",
        "同卡估分使用该卡本轮 V1 项目基线的准确率和平均延迟。实际比赛采用组委固定参考值及封闭测试集。",
        "",
        "| 候选 | GPU | 命中 | 准确率 | Macro F1 | 平均 ms | P95 ms | 参数 M | 基准分 | 提升分 | 类别分 | 效率分 | 估分 /100 | 折合 /50 | 相对 V8 改判 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    outputs = []
    for name,info,csv_path,machine in runs:
        mean = info["mean_latency_ms"]
        if machine in references or machine=="4090D":
            result = score(info["accuracy"],info["macro_f1"],mean,*references.get(machine,fallback))
            points = [f"{v:.2f}" for v in (*result,result[-1]/2)]
        else:
            # A latency reference on the same GPU is needed for a defensible ranking.
            result = (0,0,0,0,-1)
            points = ["—"]*6
        differ = "—"
        anchor = anchors.get(machine)
        if anchor is not None and csv_path.is_file():
            current = predictions(csv_path)
            if current.keys()==anchor.keys() and len(current)==466:
                differ = str(sum(v!=anchor[k] for k,v in current.items()))
        correct = info.get("correct",info.get("hits"))
        count = info.get("parameters",info.get("params"))
        row = (f"| {name} | {machine} | {correct}/466 | {info['accuracy']:.2f}% |"
               f" {info['macro_f1']:.2f}% | {mean:.2f} | {info['p95_latency_ms']:.2f} |"
               f" {count/1e6:.2f} | "+" | ".join(points)+f" | {differ} |")
        outputs.append((result[-1],info["accuracy"],row))
    lines.extend(row for _,_,row in sorted(outputs,reverse=True))
    lines.extend([""])
    for machine,(accuracy,latency) in sorted(references.items()):
        lines.append(f"- {machine} 项目 V1 参考准确率 {accuracy:.4f}%，平均延迟 {latency:.2f} ms。")
    if "4090D" not in references:
        lines.append("- 4090D 估分暂用前次 RTX 4090 复验的 V1 参考，54.7210% 和 91.11 ms。")
    if "4090" not in references:
        lines.append("- RTX 4090 的同卡参考尚未完成，当前仅列实测原始指标。")
    if manifest:
        rows = json.loads(manifest.read_text(encoding="utf-8-sig"))["samples"]
        labels = {row["file"]+".npy":row["label"] for row in rows}
        baselines = {(machine,name):predictions(path) for name,_,path,machine in runs
                     if name in {"base","v15","v15_anchor"} and path.is_file()}
        lines.extend(["","## 同卡配对对照","",
                      "每行与同卡原版配对。改对和改错均以相同 466 段的真实标签核对。","",
                      "| 候选 | GPU | 原版 | 改对 | 改错 | McNemar 双侧 p |","|---|---|---|---:|---:|---:|"])
        for name,_,path,machine in runs:
            if name.startswith("v15_") and name!="v15_anchor":
                control = "v15_anchor"
            elif name.startswith("v15-"):
                control = "v15"
            elif name.startswith(("cache-","v8-release-")):
                control = "base"
            else:
                continue
            before = baselines.get((machine,control))
            if before is not None and path.is_file():
                gains,losses,p = paired_difference(labels,before,predictions(path))
                lines.append(f"| {name} | {machine} | {control} | {gains} | {losses} | {p:.4f} |")
    oof = root/"4090/train_side/summary.json"
    if oof.exists():
        data = json.loads(oof.read_text(encoding="utf-8"))
        lines.extend(["","## 训练侧人物隔离对照","",
                      f"教师每折 {data['teacher_epochs']} 轮，学生每折 {data['student_epochs']} 轮。",
                      "外层验证人物与该折学生及用于蒸馏的内层教师隔离。","",
                      "| 候选 | 正确 /1,995 | 准确率 | Macro F1 |",
                      "|---|---:|---:|---:|"])
        for name,row in sorted(data["aggregate"].items(),key=lambda kv:kv[1]["accuracy"],reverse=True):
            lines.append(f"| {name} | {row['hits']} | {row['accuracy']:.2f}% | {row['macro_f1']:.2f}% |")
    lines.extend([
        "", "## 实验来源与训练口径", "",
        "- 双时序窗取自 Falcons 的奇偶帧思路。另做短动作窗口和单片段运动区域裁剪，独立比较深度与 IR 融合。" 
        " [Falcons](https://github.com/xiaokj37/cuhkx-falcons) [运动窗口原方法](https://github.com/kuokuant-oss/CUHK-X-Competition-Small-Model-Track/blob/main/METHOD.md)",
        "- 横向翻转只处理当前片段的整人和上半身输入。固定空间 token 合并保留时序位置，分别实测两档压缩。"
        " [YE Mao 方案](https://github.com/EterHF/CUHKX-Small_Track-HAR) [视频 token 合并研究](https://arxiv.org/abs/2506.03885)",
        "- 三种冻结教师从 TorchVision 的 Kinetics-400 通用预训练开始。模型权重来源与 SHA256 有独立日志。"
        " [MViTv2-S](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.mvit_v2_s.html)"
        " [Video Swin-T](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.swin3d_t.html)"
        " [R(2+1)D-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.r2plus1d_18.html)",
        "- V15 分类头、时序残差头和尾块分别训练 96、120 和 24 轮。已有 V14 与 C1 训练侧 OOF 教师提供软目标，"
        "权重全部拟合在本题 1,995 段训练样本。所有候选固定后再测公开 466 段。"
    ])
    destination.write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--manifest",type=Path)
    args = parser.parse_args()
    generate(args.results,args.output,args.manifest)

