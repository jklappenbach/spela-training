#!/usr/bin/env python3
"""TensorFlow-port MNIST demo, mirroring `examples/mnist.py`.

Same recipe: 784 -> 1024 -> 10 MLP, AdamW per layer, cosine LR schedule,
CosFace loss. Validates the TF port produces comparable accuracy to the
PyTorch reference (~98% on MNIST after ~10 epochs).
"""
from __future__ import annotations

import argparse
import os

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf

from spela_train_tf import SpelaConfigTF, SpelaTrainerTF


def load_mnist(batch_size: int):
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = (x_train.astype(np.float32) / 255.0).reshape(-1, 784)
    x_test = (x_test.astype(np.float32) / 255.0).reshape(-1, 784)
    y_train = y_train.astype(np.int64)
    y_test = y_test.astype(np.int64)

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(60000, seed=42)
        .batch(batch_size, drop_remainder=False)
        .prefetch(tf.data.AUTOTUNE)
    )
    test_ds = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .batch(512)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, test_ds


def main():
    p = argparse.ArgumentParser(description="TF SPELA(O) MNIST demo")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    p.add_argument("--loss-type", choices=["cosine", "cosface"], default="cosface")
    p.add_argument("--cosine-margin", type=float, default=0.0)
    p.add_argument("--cosine-scale", type=float, default=30.0)
    p.add_argument("--lr-schedule", choices=["cosine", "constant"], default="cosine")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    fc1 = tf.keras.layers.Dense(args.hidden)
    fc2 = tf.keras.layers.Dense(10)
    layers = [fc1, fc2]
    # Build the layers so .trainable_variables exist before the trainer
    # tries to construct optimizer state.
    _ = tf.keras.Sequential(layers)(tf.zeros((1, 784)))

    cfg = SpelaConfigTF(
        num_classes=10,
        lr=args.lr,
        optimizer=args.optimizer,
        loss_type=args.loss_type,
        cosine_margin=args.cosine_margin,
        cosine_scale=args.cosine_scale,
        lr_schedule=args.lr_schedule,
        seed=args.seed,
    )
    trainer = SpelaTrainerTF(layers, [tf.nn.relu, tf.identity], cfg)

    train_ds, test_ds = load_mnist(args.batch_size)

    print(
        f"layers: 784 -> {args.hidden} -> 10  |  epochs: {args.epochs}  |  batch: {args.batch_size}\n"
        f"optimizer={args.optimizer}  lr={args.lr}  schedule={args.lr_schedule}  "
        f"loss={args.loss_type}(scale={args.cosine_scale}, margin={args.cosine_margin})"
    )

    if args.lr_schedule != "constant":
        # cardinality is known for batched-from-tensor-slices datasets
        steps_per_epoch = int(train_ds.cardinality().numpy())
        trainer.build_schedulers(total_steps=args.epochs * steps_per_epoch * len(layers))

    for epoch in range(1, args.epochs + 1):
        m = trainer.train_epoch(train_ds)
        accs = trainer.evaluate_per_layer(test_ds)
        loss_str = " ".join(f"{l:.4f}" for l in m["loss_per_layer"])
        acc_str = " ".join(f"{a * 100:5.2f}%" for a in accs)
        print(
            f"epoch {epoch:3d}  loss_avg={m['loss_avg']:.4f}  "
            f"loss[layer]=[{loss_str}]  acc[layer]=[{acc_str}]"
        )

    print(f"\nFinal output-layer accuracy: {accs[-1] * 100:.2f}%")


if __name__ == "__main__":
    main()
