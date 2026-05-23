#!/usr/bin/env python3
"""Standard backprop MNIST baseline — for apples-to-apples comparison against SPELA.

By default uses the same 784 -> 1024 -> 10 MLP topology as `examples/mnist.py`
so the comparison is purely "single forward pass / local cosine loss" (SPELA)
vs "backprop / cross-entropy" (this script). Pass `--arch cnn` for a small
LeNet-style ConvNet, which on MNIST routinely hits >99% with this recipe.

Modern recipe:
- AdamW optimizer with weight decay
- Cosine LR schedule (with linear warmup)
- Optional label smoothing
- Mixed precision (CUDA / ROCm)
- Tracks best val accuracy across epochs, saves that checkpoint
"""
from __future__ import annotations

import argparse
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ---- models ----------------------------------------------------------------


class MLP(nn.Module):
    """784 -> hidden -> 10 — matches the SPELA baseline topology."""

    def __init__(self, hidden: int = 1024, dropout: float = 0.0):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(784, hidden)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        return self.fc2(x)


class SmallCNN(nn.Module):
    """A small, modern conv net. ~99.4% on MNIST with the default recipe."""

    def __init__(self, dropout: float = 0.25):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                      # 28 -> 14
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                      # 14 -> 7
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),                         # -> (B, 64)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---- data ------------------------------------------------------------------


def make_loaders(batch_size: int, data_dir: str, num_workers: int = 2):
    # MNIST channel mean / std — standard precomputed values
    tfm_train = transforms.Compose([
        transforms.RandomCrop(28, padding=2),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    tfm_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=tfm_train)
    test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=tfm_test)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=False,
    )
    test_loader = DataLoader(
        test_ds, batch_size=512, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, test_loader


# ---- LR schedule -----------------------------------------------------------


def cosine_warmup_lambda(warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.0):
    """LambdaLR multiplier: linear warmup then cosine decay to `min_lr_ratio * base_lr`."""
    def fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cos
    return fn


# ---- train / eval ----------------------------------------------------------


def train_one_epoch(model, loader, optimizer, scheduler, scaler, criterion,
                    device, amp_dtype, grad_clip_norm):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0
    use_amp = scaler is not None and scaler.is_enabled()

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        scheduler.step()

        total_loss += loss.detach().item() * y.size(0)
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)

    return total_loss / total, total_correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)
    return total_correct / total


# ---- driver ----------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description="Modern backprop MNIST baseline")
    p.add_argument("--arch", choices=["mlp", "cnn"], default="mlp")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--warmup-frac", type=float, default=0.05,
                   help="fraction of total steps used for linear warmup")
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--hidden", type=int, default=1024, help="MLP hidden size")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, help="cuda/cpu/None (auto)")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--amp", action="store_true", help="enable mixed precision (CUDA only)")
    p.add_argument("--amp-dtype", choices=["bf16", "fp16"], default="bf16")
    p.add_argument("--save", default=None, help="path to save best checkpoint")
    args = p.parse_args()

    torch.manual_seed(args.seed)

    device = torch.device(args.device) if args.device else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )

    train_loader, test_loader = make_loaders(args.batch_size, args.data_dir, args.num_workers)

    if args.arch == "mlp":
        model = MLP(hidden=args.hidden, dropout=args.dropout).to(device)
    else:
        model = SmallCNN(dropout=args.dropout if args.dropout > 0 else 0.25).to(device)

    n_params = sum(p.numel() for p in model.parameters())

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, int(args.warmup_frac * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=cosine_warmup_lambda(warmup_steps, total_steps)
    )

    amp_enabled = args.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    if hasattr(torch.amp, "GradScaler"):
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        except TypeError:
            scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    print(
        f"arch={args.arch}  params={n_params:,}  device={device}  "
        f"amp={amp_enabled}({args.amp_dtype})  "
        f"epochs={args.epochs}  batch={args.batch_size}  lr={args.lr}  wd={args.weight_decay}  "
        f"label_smoothing={args.label_smoothing}  warmup_steps={warmup_steps}/{total_steps}"
    )

    best_acc = 0.0
    best_epoch = 0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler,
            criterion, device, amp_dtype, args.grad_clip_norm,
        )
        val_acc = evaluate(model, test_loader, device)
        dt = time.time() - t0
        cur_lr = scheduler.get_last_lr()[0]
        marker = ""
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            marker = "  *new best*"
            if args.save:
                torch.save({"model": model.state_dict(), "epoch": epoch, "val_acc": val_acc},
                           args.save)
        print(
            f"epoch {epoch:3d}/{args.epochs}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc*100:5.2f}%  "
            f"val_acc={val_acc*100:5.2f}%  "
            f"lr={cur_lr:.2e}  {dt:5.1f}s{marker}"
        )

    print(
        f"\ndone in {time.time() - t_start:.1f}s  |  "
        f"best val acc: {best_acc*100:.2f}% (epoch {best_epoch})"
    )
    if args.save:
        print(f"best checkpoint saved to {args.save}")


if __name__ == "__main__":
    main()
