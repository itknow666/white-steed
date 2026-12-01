"""P1：跨被试监督对比学习（CE + λ·SupCon），配 P-K 采样。

动机（计划 P1）：验证集三个被试准确率 71.8% / 80.7% / 71.0%，
说明模型在记体型、服装、动作习惯。对策是让**同类不同人**的特征靠近：

1. P-K 采样：每个 batch 取 P 个类 × 每类 K 个样本，且**尽量来自不同被试**；
2. 损失 = CE + λ · SupCon（同类为正样本对，跨被试自然成为主要正样本来源）；
3. 单变量：λ=0 时退化为原配方（可用 `--supcon-weight 0` 做对照臂）。

与双视角那条线互不干扰：本脚本只吃单视角缓存，主干仍是 VideoMAE ViT-S。
"""
from __future__ import annotations

import argparse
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
from torch.utils.data import DataLoader, Dataset, Sampler
from timm.utils import ModelEmaV3

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from videomae_model import VideoMAEClassifier  # noqa: E402


def write(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def save(path, data):
    temp = Path(str(path) + '.partial')
    torch.save(data, temp)
    temp.replace(path)


class Clips(Dataset):
    """与 train_videomae_aug.CLips 同语义，额外暴露 subject 供 P-K 采样使用。"""

    def __init__(self, cache, split, training=False, erase_prob=.1):
        self.cache = Path(cache)
        self.meta = json.loads((self.cache / 'manifest.json').read_text(encoding='utf-8'))
        self.rows = sorted([r for r in self.meta['samples'] if r['split'] == split], key=lambda r: r['row'])
        self.split, self.training, self.array, self.erase_prob = split, training, None, erase_prob

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.array is None:
            self.array = np.load(self.cache / (self.split + '.npy'), mmap_mode='r')
        x = torch.from_numpy(self.array[index].copy()).float().div_(255)
        if self.training:
            if random.random() < .5:
                x = x.flip(-1)
            size = x.shape[-1]
            side = round(size * random.uniform(.85, 1.0))
            top, left = random.randint(0, size - side), random.randint(0, size - side)
            x = F.interpolate(x.permute(1, 0, 2, 3)[:, :, top:top+side, left:left+side],
                              size=(size, size), mode='bilinear', align_corners=False).permute(1, 0, 2, 3)
            if random.random() < self.erase_prob:
                side = max(1, round(size * math.sqrt(random.uniform(.02, .08))))
                top, left = random.randint(0, size - side), random.randint(0, size - side)
                x[:, :, top:top+side, left:left+side] = 0.
        return x, int(self.rows[index]['label']), index


class PKSubjectSampler(Sampler):
    """每个 batch：P 个类 × K 个样本，同类的 K 个**尽量来自不同被试**。"""

    def __init__(self, rows, p_classes=4, k_samples=4, batches_per_epoch=None, seed=42):
        self.rows = rows
        self.p, self.k = p_classes, k_samples
        self.by_class = {}
        for i, r in enumerate(rows):
            self.by_class.setdefault(int(r['label']), []).append(i)
        self.classes = [c for c, v in self.by_class.items() if len(v) >= 2]
        self.n = batches_per_epoch or max(1, len(rows) // (p_classes * k_samples))
        self.rng = random.Random(seed)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.rng = random.Random(1000 + epoch)

    def __len__(self):
        return self.n

    def __iter__(self):
        for _ in range(self.n):
            classes = self.rng.sample(self.classes, min(self.p, len(self.classes)))
            batch = []
            for c in classes:
                pool = self.by_class[c]
                by_subject = {}
                for i in pool:
                    by_subject.setdefault(self.rows[i]['subject'], []).append(i)
                subjects = list(by_subject)
                self.rng.shuffle(subjects)
                picked = []
                # 先每个被试取一个，凑不够再允许同一被试重复
                for s in subjects:
                    if len(picked) >= self.k:
                        break
                    picked.append(self.rng.choice(by_subject[s]))
                while len(picked) < self.k:
                    picked.append(self.rng.choice(pool))
                batch.extend(picked)
            self.rng.shuffle(batch)
            yield batch


def supcon(features, labels, temperature=.1):
    """Supervised Contrastive（Khosla et al.）——同类为正样本对。"""
    f = F.normalize(features.float(), dim=1)
    sim = f @ f.t() / temperature
    n = labels.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=labels.device)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    sim = sim - sim.max(1, keepdim=True).values.detach()
    exp = torch.exp(sim) * ~eye
    log_prob = sim - torch.log(exp.sum(1, keepdim=True) + 1e-12)
    pos_count = pos.sum(1)
    valid = pos_count > 0
    if valid.sum() == 0:
        return features.sum() * 0.
    return -((log_prob * pos).sum(1)[valid] / pos_count[valid]).mean()


def features_and_logits(model, x):
    """复刻 VideoMAEClassifier.forward，但把 384 维特征也吐出来。"""
    b, c, t, h, w = x.shape
    if (h, w) != (224, 224):
        x = F.interpolate(x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w),
                          size=(224, 224), mode='bilinear', align_corners=False)
        x = x.reshape(b, t, c, 224, 224).permute(0, 2, 1, 3, 4)
    feat = model.encoder(((x - model.mean) / model.std).contiguous())
    return feat, model.head(feat)


def metrics(labels, probabilities):
    cm = np.bincount(labels * 40 + probabilities.argmax(1), minlength=1600).reshape(40, 40)
    tp = cm.diagonal()
    return {'accuracy': float(100 * tp.sum() / len(labels)),
            'macro_f1': float(100 * np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1))))}


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    probs = np.empty((len(loader.dataset), 40), dtype=np.float32)
    labels = np.empty(len(loader.dataset), dtype=np.int64)
    for x, y, index in loader:
        x = x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last_3d)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            p = model(x).float().softmax(1)
        probs[index.numpy()], labels[index.numpy()] = p.cpu().numpy(), y.numpy()
    return metrics(labels, probs), probs, labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--initial', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--batch', type=int, default=16, help='P*K')
    p.add_argument('--p-classes', type=int, default=4)
    p.add_argument('--k-samples', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--head-multiplier', type=float, default=10.)
    p.add_argument('--layer-decay', type=float, default=.8)
    p.add_argument('--drop-path', type=float, default=.1)
    p.add_argument('--weight-decay', type=float, default=.05)
    p.add_argument('--class-power', type=float, default=.25)
    p.add_argument('--smoothing', type=float, default=.05)
    p.add_argument('--supcon-weight', type=float, default=.1, help='0 = 纯 CE 对照臂')
    p.add_argument('--temperature', type=float, default=.1)
    p.add_argument('--erase-prob', type=float, default=.1)
    p.add_argument('--mixup-alpha', type=float, default=.2)
    p.add_argument('--min-epochs', type=int, default=12)
    p.add_argument('--patience', type=int, default=6)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-batches', type=int, default=0)
    a = p.parse_args()
    if a.p_classes * a.k_samples != a.batch:
        raise SystemExit('batch 必须等于 p_classes * k_samples')
    if a.output.exists():
        raise FileExistsError('Preserve previous run: %s' % a.output)
    a.output.mkdir(parents=True)
    random.seed(a.seed); np.random.seed(a.seed)
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    torch.set_num_threads(4)   # 与其它训练器一致：不限线程会让多进程互相抢 CPU，单轮慢 3~5 倍
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    train = Clips(a.cache, 'train', True, a.erase_prob)
    val = Clips(a.cache, 'validation', False, 0.)
    if len(train) != 1995 or len(val) != 466:
        raise ValueError('Expected full published training and validation sets')
    counts = np.bincount([r['label'] for r in train.rows], minlength=40)
    weights = counts.astype(np.float32) ** -a.class_power
    weights /= weights.mean()
    model = VideoMAEClassifier(pretrained=a.initial, dropout=.5, drop_path=a.drop_path)
    model.to(device='cuda')
    optimizer = torch.optim.AdamW(model.layer_groups(a.lr, a.layer_decay, a.head_multiplier, a.weight_decay))
    ema = ModelEmaV3(model, decay=.99, device='cuda')
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device='cuda'), label_smoothing=a.smoothing)
    sampler = PKSubjectSampler(train.rows, a.p_classes, a.k_samples,
                               batches_per_epoch=len(train) // a.batch, seed=a.seed)
    train_loader = DataLoader(train, batch_sampler=sampler, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)
    write(a.output / 'config.json', {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
          | {'total_parameters': sum(q.numel() for q in model.parameters()),
             'note': 'P1 跨被试对比学习；单变量：supcon_weight'})
    total_steps = len(train_loader) * a.epochs
    warmup = len(train_loader)
    step, best, best_epoch, stale = 0, (-1., -1.), 0, 0
    started = time.time()
    for epoch in range(1, a.epochs + 1):
        sampler.set_epoch(epoch)
        model.train()
        losses = ce_sum = con_sum = 0.
        seen = correct = 0
        for batch_index, (x, y, _) in enumerate(train_loader, 1):
            if a.max_batches and batch_index > a.max_batches:
                break
            factor = (.2 + .8 * (step + 1) / warmup) if step < warmup else \
                (.05 + .95 * .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup))))
            for group in optimizer.param_groups:
                group['lr'] = a.lr * group['lr_scale'] * factor
            x = x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last_3d)
            y = y.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            lam, permutation = 1., None
            if a.mixup_alpha > 0 and random.random() < .5:
                lam = float(np.random.beta(a.mixup_alpha, a.mixup_alpha))
                permutation = torch.randperm(len(y), device=y.device)
                x = (lam * x + (1 - lam) * x[permutation]).contiguous(memory_format=torch.channels_last_3d)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                feat, scores = features_and_logits(model, x)
                ce = criterion(scores, y) if permutation is None else \
                    lam * criterion(scores, y) + (1 - lam) * criterion(scores, y[permutation])
                con = supcon(feat, y, a.temperature) if a.supcon_weight > 0 else feat.sum() * 0.
                loss = ce + a.supcon_weight * con
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            ema.update(model, step=step)
            step += 1
            losses += loss.item() * len(y); ce_sum += ce.item() * len(y); con_sum += con.item() * len(y)
            correct += float((scores.argmax(1) == y).sum()) * lam
            seen += len(y)
            if batch_index == 1 or batch_index % 25 == 0:
                print(json.dumps({'epoch': epoch, 'batch': batch_index, 'loss': losses / seen,
                                  'ce': ce_sum / seen, 'supcon': con_sum / seen,
                                  'train_acc': 100 * correct / seen, 'grad': float(norm),
                                  'elapsed': round(time.time() - started, 1)}), flush=True)
        m, probabilities, labels = evaluate(ema.module, val_loader)
        score = (m['accuracy'], m['macro_f1'])
        if score > best:
            best, best_epoch, stale = score, epoch, 0
            save(a.output / 'best_ema.pt', ema.module.state_dict())
            write(a.output / 'best_metrics.json', dict(m, epoch=epoch))
            np.savez_compressed(a.output / 'best_predictions.npz', probabilities=probabilities,
                                labels=labels, sample_ids=np.array([r['sample_id'] for r in val.rows]))
        else:
            stale += 1
        save(a.output / 'last_ema.pt', ema.module.state_dict())
        row = {'epoch': epoch, 'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'],
               'best_accuracy': best[0], 'loss': losses / seen, 'ce': ce_sum / seen,
               'supcon': con_sum / seen, 'train_sec': round(time.time() - started, 1)}
        with (a.output / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)
        if epoch >= a.min_epochs and stale >= a.patience:
            break
    best_metrics = json.loads((a.output / 'best_metrics.json').read_text(encoding='utf-8'))
    write(a.output / 'summary.json', {'best_epoch': best_epoch, 'epochs_completed': epoch,
          'accuracy': best_metrics['accuracy'], 'macro_f1': best_metrics['macro_f1'],
          'supcon_weight': a.supcon_weight})


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    main()
