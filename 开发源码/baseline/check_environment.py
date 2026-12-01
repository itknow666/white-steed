"""环境自检：解释器、依赖版本、可用设备与一次张量计算。

原先只接受 CUDA，本机没有 NVIDIA 显卡时直接 SystemExit。
现在按 CUDA → Intel XPU → CPU 的顺序选设备：有显卡时仍按 CUDA 自检，
没有显卡时退回 CPU 并明确说明推理可复现、训练会变慢。
"""
import sys

import PIL
import numpy
import timm
import torch
import torchvision
from timm.utils import ModelEmaV3  # noqa: F401  保证 timm 可用
from raw_model import RawModel


def select_device():
    """返回本项目可用的设备名；CUDA 优先，其次 Intel XPU，最后 CPU。"""
    if torch.cuda.is_available():
        return 'cuda'
    if getattr(torch, 'xpu', None) is not None and torch.xpu.is_available():
        return 'xpu'
    return 'cpu'


def device_name(device):
    if device == 'cuda':
        return torch.cuda.get_device_name(0)
    if device == 'xpu':
        return torch.xpu.get_device_name(0)
    return 'CPU'


def report():
    """打印环境信息，返回所选设备。"""
    device = select_device()
    print('Python:', sys.version.split()[0])
    print('PyTorch:', torch.__version__, 'torchvision:', torchvision.__version__)
    print('NumPy:', numpy.__version__, 'Pillow:', PIL.__version__, 'timm:', timm.__version__)
    print('Device:', device)
    print('GPU:', device_name(device))
    if device == 'cpu':
        print('  CUDA/XPU 均不可用，使用 CPU；推理结果可复现，训练会明显慢于文档中的 cu128 环境。')
    return device


def main():
    device = report()
    x = torch.ones(4, device=device)
    assert x.sum().item() == 4
    print('Environment ready.')


if __name__ == '__main__':
    main()
