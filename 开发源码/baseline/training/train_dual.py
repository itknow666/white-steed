"""P2：全身 + 上半身双视角，共享 VideoMAE ViT-S 主干 + 逐维门控融合。

设计要点（对应计划 P2）：
- 同一个主干重复使用，主体参数不增加，只增加一次前向；
- 两个视角从训练阶段就联合学习，不是推理时临时改输入分布（与已否证的 TTA 不同）；
- 门控 g 逐维决定每个特征取多少全身、多少上半身，便于模型自动降权噪声视角。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from timm.utils import ModelEmaV3

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from videomae_model import VideoMAEEncoder, four_channels  # noqa: E402


def write(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def save(path, data):
    temp = Path(str(path) + '.partial')
    torch.save(data, temp)
    temp.replace(path)


class PairedClips(Dataset):
    """两个缓存按 sample_id 对齐的一个样本 = (全身, 上半身, 标签, 序号)。"""

    def __init__(self, cache_g, cache_u, split, training=False, erase_prob=0.1):
        self.cg, self.cu = Path(cache_g), Path(cache_u)
        mg = json.loads((self.cg / 'manifest.json').read_text(encoding='utf-8'))
        mu = json.loads((self.cu / 'manifest.json').read_text(encoding='utf-8'))
        g = [r for r in mg['samples'] if r['split'] == split]
        u = {r['sample_id']: r for r in mu['samples'] if r['split'] == split}
        if {r['sample_id'] for r in g} != set(u):
            raise ValueError('两个缓存的样本集合不一致')
        self.pairs = [(r['row'], u[r['sample_id']]['row'], int(r['label']), r['sample_id'], r['subject'])
                      for r in g]
        self.split, self.training, self.erase_prob = split, training, erase_prob
        self.ag = self.au = None
        if mg['shape_per_sample'][:2] != mu['shape_per_sample'][:2] or \
                mg['shape_per_sample'][0] != mu['shape_per_sample'][0]:
            raise ValueError('两个缓存的通道/帧数不一致')
        self.meta = mg

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        if self.ag is None:
            self.ag = np.load(self.cg / (self.split + '.npy'), mmap_mode='r')
            self.au = np.load(self.cu / (self.split + '.npy'), mmap_mode='r')
        rg, ru, label, _, _ = self.pairs[index]
        xg = torch.from_numpy(self.ag[rg].copy()).float().div_(255)
        xu = torch.from_numpy(self.au[ru].copy()).float().div_(255)
        if self.training:
            if random.random() < .5:
                xg, xu = xg.flip(-1), xu.flip(-1)
            if random.random() < self.erase_prob:
                for x in (xg, xu):
                    size = x.shape[-1]
                    side = max(1, round(size * math.sqrt(random.uniform(.02, .08))))
                    top, left = random.randint(0, size - side), random.randint(0, size - side)
                    x[:, :, top:top+side, left:left+side] = 0.
        return xg, xu, label, index


def metrics(labels, probabilities):
    if not np.isfinite(probabilities).all():
        raise RuntimeError('Nonfinite validation probabilities')
    cm = np.bincount(labels * 40 + probabilities.argmax(1), minlength=1600).reshape(40, 40)
    tp = cm.diagonal()
    return {'accuracy': float(100 * tp.sum() / len(labels)),
            'macro_f1': float(100 * np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1)))),
            'confusion': cm.tolist()}


class DualViewClassifier(nn.Module):
    name = 'videomae2_s_dual'

    def __init__(self, pretrained=None, dropout=.5, drop_path=.1):
        super().__init__()
        net = VideoMAEEncoder(drop_path=drop_path)
        if pretrained:
            state = torch.load(Path(pretrained), map_location='cpu', weights_only=False)
            state = state.get('module', state.get('model', state))
            state = {k: v.float() for k, v in state.items() if not k.startswith('head.')}
            missing, unexpected = net.load_state_dict(state, strict=False)
            if missing or unexpected:
                raise RuntimeError(f'VideoMAE weights mismatch: {missing} {unexpected}')
        net.patch_embed.proj = four_channels(net.patch_embed.proj)
        self.encoder, self.dim = net, net.num_features
        self.gate = nn.Sequential(nn.Linear(2 * self.dim, self.dim), nn.Sigmoid())
        nn.init.zeros_(self.gate[0].bias)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * self.dim, 40))
        nn.init.normal_(self.head[1].weight, std=.01)
        nn.init.zeros_(self.head[1].bias)
        mean, std = [.485, .456, .406], [.229, .224, .225]
        self.register_buffer('mean', torch.tensor(mean + [sum(mean) / 3]).view(1, 4, 1, 1, 1))
        self.register_buffer('std', torch.tensor(std + [sum(std) / 3]).view(1, 4, 1, 1, 1))

    def _enc(self, x):
        b, c, t, h, w = x.shape
        if (h, w) != (224, 224):
            x = F.interpolate(x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w),
                              size=(224, 224), mode='bilinear', align_corners=False)
            x = x.reshape(b, t, c, 224, 224).permute(0, 2, 1, 3, 4)
        return self.encoder(((x - self.mean) / self.std).contiguous())

    def forward(self, xg, xu):
        fg, fu = self._enc(xg), self._enc(xu)
        g = self.gate(torch.cat([fg, fu], 1))
        return self.head(torch.cat([g * fg, (1 - g) * fu], 1))

    def layer_groups(self, lr, decay, head_multiplier, weight_decay):
        depth = len(self.encoder.blocks)
        groups = {}
        for name, p in self.named_parameters():
            if name.startswith('head.'):
                layer, scale = depth + 1, head_multiplier
            elif name.startswith('encoder.blocks.'):
                layer = int(name.split('.')[2]) + 1
                scale = decay ** (depth + 1 - layer)
            elif name.startswith('encoder.fc_norm'):
                layer, scale = depth + 1, 1.0
            elif name.startswith('gate.'):
                layer, scale = depth + 1, 1.0
            else:
                layer, scale = 0, decay ** (depth + 1)
            no_wd = p.ndim == 1 or name.endswith('_bias')
            key = (layer, no_wd, scale)
            if key not in groups:
                groups[key] = {'params': [], 'lr': lr * scale, 'lr_scale': scale,
                               'weight_decay': 0. if no_wd else weight_decay}
            groups[key]['params'].append(p)
        return list(groups.values())


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    probs = np.empty((len(loader.dataset), 40), dtype=np.float32)
    labels = np.empty(len(loader.dataset), dtype=np.int64)
    for xg, xu, y, index in loader:
        xg = xg.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last_3d)
        xu = xu.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last_3d)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            p = model(xg, xu).float().softmax(1)
        probs[index.numpy()], labels[index.numpy()] = p.cpu().numpy(), y.numpy()
    return metrics(labels, probs), probs, labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True, help='全身视角缓存（v224）')
    p.add_argument('--cache-upper', type=Path, required=True, help='上半身视角缓存（v224u）')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--initial', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--head-multiplier', type=float, default=10)
    p.add_argument('--bn-momentum', type=float, default=.01)
    p.add_argument('--class-power', type=float, default=.25)
    p.add_argument('--hand-boost', type=float, default=1.)
    p.add_argument('--smoothing', type=float, default=.05)
    p.add_argument('--patience', type=int, default=6)
    p.add_argument('--min-epochs', type=int, default=12)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--erase-prob', type=float, default=.1)
    p.add_argument('--mixup-alpha', type=float, default=.2)
    p.add_argument('--layer-decay', type=float, default=.8)
    p.add_argument('--drop-path', type=float, default=.1)
    p.add_argument('--weight-decay', type=float, default=.05)
    p.add_argument('--max-batches', type=int, default=0)
    p.add_argument('--init-full', action='store_true',
                   help='--initial 给的是完整双视角权重（含 gate/head），严格加载而非只喂编码器')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(f'Preserve previous run: {a.output}')
    a.output.mkdir(parents=True)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.set_num_threads(4)   # 与单视角训练器一致：不限线程会让多进程互相抢 CPU，单轮慢 3~5 倍
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    train = PairedClips(a.cache, a.cache_upper, 'train', True, a.erase_prob)
    val = PairedClips(a.cache, a.cache_upper, 'validation', False, 0.)
    if len(train) != 1995 or len(val) != 466:
        raise ValueError('Expected full published training and validation sets')
    subjects = [{p[4] for p in ds.pairs} for ds in (train, val)]
    if subjects[0] & subjects[1]:
        raise ValueError('Subjects overlap')
    counts = np.bincount([p[2] for p in train.pairs], minlength=40)
    weights = counts.astype(np.float32) ** -a.class_power
    weights /= weights.mean()
    if a.hand_boost != 1.:
        weights[[18, 19, 24, 25, 26]] *= float(a.hand_boost)
    model = DualViewClassifier(pretrained=None, dropout=.5, drop_path=a.drop_path)
    if a.init_full:
        # --initial 给的是完整双视角权重（含 gate/head），严格加载后做短程微调
        model.load_state_dict(torch.load(a.initial, map_location='cpu', weights_only=True), strict=True)
        print('[init] 整模型严格加载：%s' % a.initial, flush=True)
    else:
        model = DualViewClassifier(pretrained=a.initial, dropout=.5, drop_path=a.drop_path)
    model.to(device='cuda')
    params = sum(q.numel() for q in model.parameters()) + train.meta['detector_parameters']
    optimizer = torch.optim.AdamW(model.layer_groups(a.lr, a.layer_decay, a.head_multiplier, a.weight_decay))
    ema = ModelEmaV3(model, decay=.99, device='cuda')
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device='cuda'), label_smoothing=a.smoothing)
    train_loader = DataLoader(train, batch_size=a.batch, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val, batch_size=a.batch, shuffle=False, num_workers=0, pin_memory=True)
    config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(a).items()}
    config.update(total_parameters=params, cache_sha256=sha(a.cache / 'manifest.json'),
                  cache_upper_sha256=sha(a.cache_upper / 'manifest.json'),
                  initial_sha256=sha(a.initial), gpu=torch.cuda.get_device_name(),
                  class_weights_train_only=weights.tolist(), test_accessed=False,
                  decision_note='P2 双视角；选择依据为验证集，仅用于本轮筛选')
    write(a.output / 'config.json', config)
    total_steps = len(train_loader) * a.epochs
    warmup = len(train_loader)
    step, best, best_epoch, stale = 0, (-1., -1.), 0, 0
    started = time.time()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, a.epochs + 1):
        model.train()
        losses, seen, correct, epoch_start = 0., 0, 0, time.time()
        for batch_index, (xg, xu, y, _) in enumerate(train_loader, 1):
            if a.max_batches and batch_index > a.max_batches:
                break
            factor = .2 + .8 * (step + 1) / warmup if step < warmup else \
                .05 + .95 * .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
            for group in optimizer.param_groups:
                group['lr'] = a.lr * group['lr_scale'] * factor
            xg = xg.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last_3d)
            xu = xu.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last_3d)
            y = y.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            lam, permutation = 1., None
            if a.mixup_alpha > 0 and len(y) > 1 and random.random() < .5:
                lam = float(np.random.beta(a.mixup_alpha, a.mixup_alpha))
                permutation = torch.randperm(len(y), device=y.device)
                xg = (lam * xg + (1 - lam) * xg[permutation]).contiguous(memory_format=torch.channels_last_3d)
                xu = (lam * xu + (1 - lam) * xu[permutation]).contiguous(memory_format=torch.channels_last_3d)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                scores = model(xg, xu)
                loss = criterion(scores, y) if permutation is None else \
                    lam * criterion(scores, y) + (1 - lam) * criterion(scores, y[permutation])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            ema.update(model, step=step)
            step += 1
            losses += loss.item() * len(y)
            correct += float((scores.argmax(1) == y).sum()) * lam
            if permutation is not None:
                correct += float((scores.argmax(1) == y[permutation]).sum()) * (1 - lam)
            seen += len(y)
            if batch_index == 1 or batch_index % 50 == 0 or batch_index == len(train_loader):
                write(a.output / 'progress.json', {'epoch': epoch, 'batch': batch_index,
                      'batches': len(train_loader), 'train_loss': losses / seen,
                      'train_accuracy': 100 * correct / seen, 'elapsed_sec': time.time() - started,
                      'lr': optimizer.param_groups[0]['lr'],
                      'peak_gpu_mib': torch.cuda.max_memory_allocated() / 2**20})
        m, probabilities, labels = evaluate(ema.module, val_loader)
        score = (m['accuracy'], m['macro_f1'])
        if score > best:
            best, best_epoch, stale = score, epoch, 0
            save(a.output / 'best_ema.pt', ema.module.state_dict())
            write(a.output / 'best_metrics.json', dict(m, epoch=epoch))
            np.savez_compressed(a.output / 'best_predictions.npz', probabilities=probabilities,
                                labels=labels, sample_ids=np.array([p[3] for p in val.pairs]))
        else:
            stale += 1
        save(a.output / 'last_ema.pt', ema.module.state_dict())
        row = {'epoch': epoch, 'train_loss': losses / seen, 'train_accuracy': 100 * correct / seen,
               'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'], 'best_accuracy': best[0],
               'train_sec': time.time() - epoch_start, 'elapsed_sec': time.time() - started}
        with (a.output / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)
        if epoch >= a.min_epochs and stale >= a.patience:
            break
    best_metrics = json.loads((a.output / 'best_metrics.json').read_text(encoding='utf-8'))
    write(a.output / 'summary.json', {'best_epoch': best_epoch, 'epochs_completed': epoch,
          'accuracy': best_metrics['accuracy'], 'macro_f1': best_metrics['macro_f1'],
          'parameters': params, 'elapsed_sec': time.time() - started,
          'peak_gpu_mib': torch.cuda.max_memory_allocated() / 2**20})


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    main()
