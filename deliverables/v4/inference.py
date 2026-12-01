"""与赛事Model接口兼容；只加载本地参数，支持同步人物裁剪及翻转平均。

支持的分类器（architecture 字段）：
  r34         R(2+1)D-34（IG65M/K400）
  swin3dt     torchvision Video Swin-T（v4 及之前，包内 68.24% 权重用这个）
  videomae2_s VideoMAE V2 蒸馏 ViT-S/16（v7 起，输入 192 内部上采样到 224）
ensemble 支持 1–8 个分量，顺序、权重由 config 的 components 决定。
（v4 起最多 3 个；v10 起放宽到 8，因为 100M 参数上限内可以放 4 个 ViT-S。）
"""
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from raw_model import RawModel
from depth_ir_io import sample_frame_lists, read_frame_lists, uniform_indices
from build_cache import crop_window

SUPPORTED_ARCHITECTURES = ('r34', 'swin3dt', 'videomae2_s', 'videomae2_s_dual', 'videomae2_s_upper')


def ir_fallback_window(ir_paths, scale=1.4):
    """YOLO 没框到人时的兜底：IR 里人体最亮，用亮度分位数估一个框。

    审计依据（466 段验证集）：检测失败的 20 段错误率 80%，其余 22.4%；
    改用 IR 兜底框后这 20 段从 4/20 提到 6/20，且没有把原本对的改错。
    只影响「检测不到人」的样本，对正常样本零影响。
    """
    from PIL import Image
    pixels = None
    for index in uniform_indices(len(ir_paths), 4):
        with Image.open(ir_paths[int(index)]) as image:
            value = np.asarray(image.convert('L'), dtype=np.float32) / 255.
        pixels = value if pixels is None else np.maximum(pixels, value)
    height, width = pixels.shape
    mask = pixels > max(0.35, float(np.percentile(pixels, 97)))
    if mask.sum() < 30:
        return None
    ys, xs = np.nonzero(mask)
    x0, x1 = np.percentile(xs, [3, 97])
    y0, y1 = np.percentile(ys, [3, 97])
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return crop_window([[x0, y0, x1, y1]], width, height)


def build_classifier(name: str, channels: int = 4):
    """按名字构造一个分类器；新增架构只需在这里加一个分支。"""
    if name == 'r34':
        return RawModel(channels=channels, pretrained=None)
    if name == 'swin3dt':
        from video_swin import VideoSwin
        return VideoSwin()
    if name == 'videomae2_s':
        from videomae_model import VideoMAEClassifier
        return VideoMAEClassifier(pretrained=None)
    if name == 'videomae2_s_upper':
        from videomae_model import VideoMAEClassifier
        return VideoMAEClassifier(pretrained=None)
    if name == 'videomae2_s_dual':
        from videomae_dual import DualViewClassifier
        return DualViewClassifier(pretrained=None)
    raise ValueError(f'unknown architecture: {name}（可选 {SUPPORTED_ARCHITECTURES}）')


class Model:
    def __init__(self, config, device):
        self.config, self.device = dict(config), str(device)
        architecture = config.get('architecture', 'r34')
        self.components = config.get('components', []) if architecture == 'ensemble' else []
        if architecture == 'ensemble':
            if not 1 <= len(self.components) <= 8:
                raise ValueError('Expected one to eight explicitly configured components')
            self.model = torch.nn.ModuleList([build_classifier(s['architecture']) for s in self.components])
            weights = [float(s['weight']) for s in self.components]
            if any(not torch.isfinite(torch.tensor(w)) or w < 0 for w in weights) or sum(weights) <= 0:
                raise ValueError('Invalid component weights')
            self._has_dual = any(s.get('architecture') == 'videomae2_s_dual' for s in self.components)
        else:
            self.model = build_classifier(architecture, int(config.get('channels', 4)))
            self._has_dual = architecture == 'videomae2_s_dual'
        self.model.load_state_dict(torch.load(config['weights_path'], map_location='cpu', weights_only=True), strict=True)
        self.model.to(device).eval()
        if self.device.startswith('cuda') and config.get('channels_last_3d', True):
            self.model.to(memory_format=torch.channels_last_3d)
        self.parameters = sum(p.numel() for p in self.model.parameters())
        self.detector = None
        if config.get('person_crop', False):
            from ultralytics import YOLO
            directory = Path(config.get('package_dir', Path(__file__).parent)).resolve()
            detector_path = (directory/config['detector_file']).resolve()
            if not detector_path.is_relative_to(directory) or not detector_path.is_file():
                raise ValueError('Missing local detector file')
            self.detector = YOLO(str(detector_path))
            self.parameters += sum(p.numel() for p in self.detector.model.parameters())
        if self.parameters > 100_000_000:
            raise ValueError('Inference parameters exceed 100M')

    @torch.inference_mode()
    def _paths_crop(self, sample_path, all_scales=False):
        depth, ir = sample_frame_lists(sample_path)
        scales = {float(self.config.get('crop_scale',1.4))}
        if all_scales:
            scales.update(float(s.get('crop_scale',1.4)) for s in self.components)
        if any(not np.isfinite(s) or s < 1 for s in scales):
            raise ValueError('Invalid crop scale')
        crops = {s:None for s in scales}
        boxes = []
        width = height = None
        if self.detector is not None:
            probes = [str(ir[int(i)]) for i in sorted(set(uniform_indices(len(ir), 8).tolist()))]
            # 与官方缓存生成器相同的conf、imgsz和裁剪算法；GPU仅加快运算。
            for result in self.detector.predict(probes, classes=[0], conf=.25, imgsz=640,
                    verbose=False, device=self.device):
                height, width = result.orig_shape
                if len(result.boxes):
                    boxes.append(result.boxes.xyxy[result.boxes.conf.argmax()].tolist())
            if boxes:
                for scale in scales:
                    if scale == 1.4:
                        crops[scale] = crop_window(boxes, width, height)
                    else:
                        from crop_policy import crop_window_scaled
                        crops[scale] = crop_window_scaled(boxes,width,height,scale)
        if width is None and self._has_dual:
            from PIL import Image
            with Image.open(depth[0]) as image:
                width, height = image.size
        if not boxes and self.config.get('crop_fallback') == 'ir':
            # 检测不到人时不要把整帧直接喂进去：用 IR 亮度兜底框（见 ir_fallback_window）
            window = ir_fallback_window(ir)
            if window is not None:
                crops[1.4] = window
        crop = crops if all_scales else crops[float(self.config.get('crop_scale',1.4))]
        return depth, ir, crop, boxes, (width, height)

    @torch.inference_mode()
    def prepare(self, sample_path):
        depth, ir, crop, _, _ = self._paths_crop(sample_path)
        return self._input(depth, ir, crop, self.config)

    def _input(self, depth, ir, crop, spec):
        x = read_frame_lists(depth, ir, frames=int(spec.get('frames',16)), size=int(spec.get('size',128)),
                             crop=crop, depth_mode='color', include_ir=True)
        if spec.get('ir_contrast',False):
            from ir_contrast import enhance
            x = enhance(np.rint(x*255).astype(np.uint8)).astype(np.float32)/255.
        return x

    @torch.inference_mode()
    def predict(self, sample_path):
        if self.components:
            # 多个分类器共享同一次人物定位；全部参数在初始化时统一计数。
            depth, ir, crops, boxes, (width, height) = self._paths_crop(sample_path, all_scales=True)
            scores, total = None, 0.
            for classifier, spec in zip(self.model, self.components):
                arch = spec.get('architecture')
                if arch == 'videomae2_s_upper':
                    from videomae_dual import upper_window
                    window = upper_window(boxes, width, height) if boxes else None
                    x = self._input(depth, ir, window, spec)
                    value = self._scores(classifier, x, bool(spec.get('flip_tta', False)))
                else:
                    x = self._input(depth, ir, crops[float(spec.get('crop_scale', 1.4))], spec)
                    if arch == 'videomae2_s_dual':
                        from videomae_dual import upper_window
                        window = upper_window(boxes, width, height) if boxes else None
                        upper = self._input(depth, ir, window, spec)
                        value = self._scores_dual(classifier, x, upper, bool(spec.get('flip_tta', False)))
                    else:
                        value = self._scores(classifier, x, bool(spec.get('flip_tta', False)))
                weight = float(spec['weight'])
                scores = value*weight if scores is None else scores+value*weight
                total += weight
            return (scores/total).cpu().tolist()
        x = self.prepare(sample_path)
        return self._scores(self.model, x, bool(self.config.get('flip_tta', False))).cpu().tolist()

    def _prep(self, x):
        tensor = torch.from_numpy(x).unsqueeze(0).to(self.device)
        if self.device.startswith('cuda') and self.config.get('channels_last_3d', True):
            tensor = tensor.contiguous(memory_format=torch.channels_last_3d)
        return tensor

    def _scores_dual(self, classifier, x, x_upper, flip):
        """双视角：两个视角共享主干，一次前向算两个输入，不增加参数。"""
        g = self._prep(x)
        u = self._prep(x_upper)
        if flip:
            g = torch.cat([g, g.flip(-1)], dim=0)
            u = torch.cat([u, u.flip(-1)], dim=0)
        context = torch.autocast('cuda', dtype=torch.float16) if self.device.startswith('cuda') and self.config.get('amp', True) else nullcontext()
        with context:
            logits = classifier(g, u)
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite output')
        return logits.float().softmax(1).mean(0)

    def _scores(self, classifier, x, flip):
        tensor = self._prep(x)
        if flip:
            tensor = torch.cat([tensor, tensor.flip(-1)], dim=0)
        context = torch.autocast('cuda', dtype=torch.float16) if self.device.startswith('cuda') and self.config.get('amp', True) else nullcontext()
        with context:
            logits = classifier(tensor)
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite output')
        # 同族模型共享同一次定位；概率平均须与训练验证保持一致。
        return logits.float().softmax(1).mean(0)
