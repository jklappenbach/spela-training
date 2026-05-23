#!/usr/bin/env python3
"""Online personalization demo: SPELA adapting to user-specific input drift in real time.

Scenario
--------
1. Pretrain a 2-layer MLP on clean MNIST (a few epochs is enough — we're not
   chasing SOTA, just a starting checkpoint).
2. A "user" comes online whose handwriting is systematically distorted (fixed
   affine transform). The clean-MNIST model's accuracy drops because it never
   saw this distribution.
3. Stream individual examples through three model copies, all starting from
   the same pretrained checkpoint:
     - frozen      : never updates
     - adapt-head  : per-example local update of the LAST layer only
     - adapt-all   : per-example local update of every layer
4. Report rolling accuracy at checkpoints, and per-example latency.

What this proves
----------------
- SPELA's training and inference share the same forward pass, so adaptation
  costs are tiny per request.
- The "head-only" mode is the realistic deployment pattern: backbone stays
  stable, just the classifier head adapts. It captures most of the recovery
  for a fraction of the per-example cost.
- Frozen accuracy stays flat (or drifts further) while adaptive accuracy
  climbs back toward clean-MNIST levels within a few hundred examples.
"""
from __future__ import annotations

import argparse
import copy
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from spela_train import SpelaConfig, SpelaTrainer


def build_trainer(seed: int, device: torch.device) -> SpelaTrainer:
    torch.manual_seed(seed)
    fc1 = nn.Linear(784, 1024)
    fc2 = nn.Linear(1024, 10)
    cfg = SpelaConfig(
        num_classes=10,
        lr=1e-3,
        optimizer="adamw",
        loss_type="cosface",
        cosine_scale=30.0,
        lr_schedule="constant",  # online updates: no schedule
        seed=seed,
        device=device,
    )
    return SpelaTrainer(nn.Sequential(fc1, fc2), [fc1, fc2], [nn.ReLU(), nn.Identity()], cfg)


def clone_trainer(template: SpelaTrainer, freeze_backbone: bool, freeze_all: bool) -> SpelaTrainer:
    """Build a fresh trainer with the same topology + cfg, copy weights and
    class vectors from `template`, then optionally freeze layers.
    """
    fc1 = nn.Linear(784, 1024)
    fc2 = nn.Linear(1024, 10)
    layers = [fc1, fc2]
    new = SpelaTrainer(nn.Sequential(*layers), layers, [nn.ReLU(), nn.Identity()], template.cfg)
    # Copy weights
    for src, dst in zip(template.layers, new.layers):
        dst.load_state_dict(src.state_dict())
    # Copy class vectors (they're fixed priors, so just clone)
    new.class_vectors = [cv.clone() for cv in template.class_vectors]
    new._dims = list(template._dims)
    # Apply freezing
    if freeze_all:
        for layer in new.layers:
            for p in layer.parameters():
                p.requires_grad = False
    elif freeze_backbone:
        # freeze everything except the last layer
        for layer in new.layers[:-1]:
            for p in layer.parameters():
                p.requires_grad = False
    return new


def distort(x: torch.Tensor, shift_x: int, shift_y: int, rotate_deg: float) -> torch.Tensor:
    """Apply a fixed affine warp (the "user's handwriting style") to one image."""
    if x.dim() == 3:
        x = x.unsqueeze(0)
    return TF.affine(x, angle=rotate_deg, translate=(shift_x, shift_y), scale=1.0, shear=0.0)


def make_loaders(batch_size: int, data_dir: str, num_workers: int = 2):
    tfm = transforms.ToTensor()
    train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=tfm)
    test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=tfm)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True),
    )


def pretrain(trainer: SpelaTrainer, train_loader, test_loader, epochs: int):
    print(f"Pretraining on clean MNIST for {epochs} epochs...")
    trainer.fit(train_loader, epochs=epochs, val_loader=test_loader)
    accs = trainer.evaluate_per_layer(test_loader)
    print(f"  clean-MNIST acc — hidden: {accs[0] * 100:.2f}%  output: {accs[1] * 100:.2f}%")
    return accs[-1]


def stream_loop(
    trainers: Dict[str, Tuple[SpelaTrainer, bool]],
    test_loader: DataLoader,
    shift_x: int,
    shift_y: int,
    rotate_deg: float,
    n_examples: int,
    buffer_size: int,
    checkpoints: List[int],
    device: torch.device,
) -> Dict[str, List[Tuple[int, float, float]]]:
    """Stream distorted examples through each trainer. `trainers[name] = (trainer, do_train)`.

    Returns: {name: [(window_end, rolling_acc, mean_ms_per_example), ...]}
    """
    history: Dict[str, List[Tuple[int, float, float]]] = {name: [] for name in trainers}
    rolling_correct: Dict[str, List[int]] = {name: [] for name in trainers}
    rolling_dt: Dict[str, List[float]] = {name: [] for name in trainers}
    buffer: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {name: [] for name in trainers}

    seen = 0
    checkpoint_idx = 0
    window = 500  # last-N rolling window

    for batch_x, batch_y in test_loader:
        for i in range(batch_x.size(0)):
            if seen >= n_examples:
                break
            # Apply user's distortion
            x = distort(batch_x[i], shift_x, shift_y, rotate_deg).to(device)
            y = batch_y[i : i + 1].to(device)

            for name, (trainer, do_train) in trainers.items():
                t0 = time.perf_counter()
                with torch.no_grad():
                    pred = trainer.predict_layer(x)
                dt_pred = time.perf_counter() - t0

                rolling_correct[name].append(int(pred.item() == y.item()))

                # Buffered training step
                if do_train:
                    buffer[name].append((x.squeeze(0), y.squeeze(0)))
                    if len(buffer[name]) >= buffer_size:
                        xs = torch.stack([b[0] for b in buffer[name]])
                        ys = torch.stack([b[1] for b in buffer[name]])
                        t1 = time.perf_counter()
                        trainer.train_epoch([(xs, ys)])
                        dt_train = (time.perf_counter() - t1) / len(buffer[name])
                        buffer[name].clear()
                    else:
                        dt_train = 0.0
                else:
                    dt_train = 0.0

                rolling_dt[name].append((dt_pred + dt_train) * 1000.0)

                # Trim rolling buffer
                if len(rolling_correct[name]) > window:
                    rolling_correct[name].pop(0)
                    rolling_dt[name].pop(0)

            seen += 1

            if checkpoint_idx < len(checkpoints) and seen >= checkpoints[checkpoint_idx]:
                for name in trainers:
                    rc = rolling_correct[name]
                    rd = rolling_dt[name]
                    if rc:
                        acc = sum(rc) / len(rc)
                        ms = sum(rd) / len(rd)
                        history[name].append((seen, acc, ms))
                checkpoint_idx += 1

            if seen >= n_examples:
                break
        if seen >= n_examples:
            break
    return history


def main():
    p = argparse.ArgumentParser(description="SPELA online personalization demo")
    p.add_argument("--pretrain-epochs", type=int, default=3)
    p.add_argument("--n-stream", type=int, default=5000, help="number of distorted examples in the stream")
    p.add_argument("--buffer-size", type=int, default=8, help="examples buffered between optimizer steps")
    p.add_argument("--shift-x", type=int, default=3)
    p.add_argument("--shift-y", type=int, default=-2)
    p.add_argument("--rotate", type=float, default=-8.0, help="rotation in degrees")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, help="cuda/cpu/None (auto)")
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device) if args.device else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )

    train_loader, test_loader = make_loaders(args.batch_size, args.data_dir, args.num_workers)

    # 1) Pretrain a baseline trainer on clean MNIST.
    base = build_trainer(args.seed, device)
    clean_acc = pretrain(base, train_loader, test_loader, args.pretrain_epochs)

    # 2) Three copies that diverge from here.
    frozen = clone_trainer(base, freeze_backbone=False, freeze_all=True)
    head = clone_trainer(base, freeze_backbone=True, freeze_all=False)
    full = clone_trainer(base, freeze_backbone=False, freeze_all=False)

    print(
        f"\nDistortion: shift=({args.shift_x}, {args.shift_y}) px, rotate={args.rotate}°  |  "
        f"stream={args.n_stream}  buffer={args.buffer_size}  device={device}"
    )

    # 3) Quick baseline: how badly does the distortion hurt before any adaptation?
    test_distorted = []
    for xb, yb in test_loader:
        for i in range(xb.size(0)):
            test_distorted.append((distort(xb[i], args.shift_x, args.shift_y, args.rotate).squeeze(0), yb[i]))
            if len(test_distorted) >= 1000:
                break
        if len(test_distorted) >= 1000:
            break
    xs = torch.stack([t[0] for t in test_distorted])
    ys = torch.stack([t[1] for t in test_distorted])
    pre_drift_loader = [(xs.to(device), ys.to(device))]
    pre_drift_acc = frozen.evaluate(pre_drift_loader)
    print(f"Distorted-test acc BEFORE any adaptation (on 1000 examples): {pre_drift_acc * 100:.2f}%")
    print(f"(clean-MNIST acc for reference: {clean_acc * 100:.2f}%)\n")

    # 4) Stream and adapt.
    # Build a sorted, capped, deduplicated checkpoint schedule so it works for
    # any --n-stream value.
    raw_checkpoints = [500, 1000, 2000, 3500, 5000, 7500, 10000, args.n_stream]
    checkpoints = sorted({c for c in raw_checkpoints if c <= args.n_stream})
    history = stream_loop(
        trainers={
            "frozen":     (frozen, False),
            "adapt-head": (head,   True),
            "adapt-all":  (full,   True),
        },
        test_loader=test_loader,
        shift_x=args.shift_x,
        shift_y=args.shift_y,
        rotate_deg=args.rotate,
        n_examples=args.n_stream,
        buffer_size=args.buffer_size,
        checkpoints=checkpoints,
        device=device,
    )

    # 5) Report.
    names = ["frozen", "adapt-head", "adapt-all"]
    print(f"{'Seen':>6}  |  " + "  ".join(f"{n:^10s}" for n in names))
    print("-" * (8 + len(names) * 14))
    n_rows = max(len(h) for h in history.values())
    for i in range(n_rows):
        row = []
        seen = None
        for name in names:
            h = history[name]
            if i < len(h):
                s, acc, _ = h[i]
                seen = s
                row.append(f"{acc * 100:5.2f}%")
            else:
                row.append("   —   ")
        print(f"{seen:>6}  |  " + "      ".join(row))

    print(f"\nLatency per example (rolling, last window):")
    for name in names:
        h = history[name]
        if h:
            _, _, ms = h[-1]
            print(f"  {name:<10s}: {ms:.2f} ms")


if __name__ == "__main__":
    main()
