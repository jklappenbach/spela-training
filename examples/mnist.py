#!/usr/bin/env python3
"""End-to-end MNIST training with SPELA(O).

Reproduces the paper's reference MLP topology: 784 - 1024 - 10. Paper reports
~95.58% test accuracy after 100 epochs; ~86% after a single epoch.

Usage:
    pip install -e ".[vision]"
    python examples/mnist.py --epochs 10
"""
from __future__ import annotations

import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from spela_train import SpelaConfig, SpelaTrainer


def make_loaders(batch_size: int, data_dir: str, num_workers: int = 2):
    tfm = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=tfm)
    test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=tfm)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, test_loader


def main():
    p = argparse.ArgumentParser(description="SPELA(O) MNIST demo")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    p.add_argument("--loss-type", choices=["cosine", "cosface"], default="cosface")
    p.add_argument("--cosine-margin", type=float, default=0.0)
    p.add_argument("--cosine-scale", type=float, default=30.0)
    p.add_argument("--lr-schedule", choices=["cosine", "constant"], default="cosine")
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, help="cuda/cpu/None (auto)")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--save", default=None, help="path to save checkpoint after training")
    args = p.parse_args()

    torch.manual_seed(args.seed)

    fc1 = nn.Linear(784, args.hidden)
    fc2 = nn.Linear(args.hidden, 10)
    layers = [fc1, fc2]
    activations = [nn.ReLU(), nn.Identity()]

    device = torch.device(args.device) if args.device else None
    cfg = SpelaConfig(
        num_classes=10,
        lr=args.lr,
        optimizer=args.optimizer,
        loss_type=args.loss_type,
        cosine_margin=args.cosine_margin,
        cosine_scale=args.cosine_scale,
        lr_schedule=args.lr_schedule,
        device=device,
        seed=args.seed,
    )
    trainer = SpelaTrainer(nn.Sequential(*layers), layers, activations, cfg)

    train_loader, test_loader = make_loaders(args.batch_size, args.data_dir, args.num_workers)

    # Build the per-layer LR schedule now that steps-per-epoch is known.
    if args.lr_schedule != "constant":
        trainer.build_schedulers(total_steps=args.epochs * len(train_loader))

    print(
        f"layers: 784 -> {args.hidden} -> 10  |  epochs: {args.epochs}  |  batch: {args.batch_size}  |  "
        f"device: {trainer.device}\n"
        f"optimizer={args.optimizer}  lr={args.lr}  schedule={args.lr_schedule}  "
        f"loss={args.loss_type}(scale={args.cosine_scale}, margin={args.cosine_margin})"
    )

    for epoch in range(1, args.epochs + 1):
        m = trainer.train_epoch(train_loader)
        accs = trainer.evaluate_per_layer(test_loader)
        loss_str = " ".join(f"{l:.4f}" for l in m["loss_per_layer"])
        acc_str = " ".join(f"{a * 100:5.2f}%" for a in accs)
        print(
            f"epoch {epoch:3d}  loss_avg={m['loss_avg']:.4f}  "
            f"loss[layer]=[{loss_str}]  acc[layer]=[{acc_str}]"
        )

    final = accs[-1]
    print(f"\nFinal test accuracy (output layer): {final * 100:.2f}%")
    print(f"Final test accuracy (hidden layer):  {accs[0] * 100:.2f}%")

    if args.save:
        trainer.save(args.save)
        print(f"Saved checkpoint to {args.save}")


if __name__ == "__main__":
    main()
