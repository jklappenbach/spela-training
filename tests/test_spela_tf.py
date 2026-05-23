"""Smoke + correctness tests for the TensorFlow port of SPELA."""
from __future__ import annotations

import os

import numpy as np
import pytest

# Skip the whole module if TF isn't installed (the package's main dep is torch).
tf = pytest.importorskip("tensorflow")

# Quiet TF logs during tests.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from spela_train_tf import (
    SpelaConfigTF,
    SpelaTrainerTF,
    generate_symmetric_vectors_tf,
)


def _toy_separable(n_per_class: int = 64, num_classes: int = 4, dim: int = 16, seed: int = 0):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((num_classes, dim)).astype(np.float32) * 5.0
    xs, ys = [], []
    for c in range(num_classes):
        noise = 0.3 * rng.standard_normal((n_per_class, dim)).astype(np.float32)
        xs.append(centers[c] + noise)
        ys.append(np.full((n_per_class,), c, dtype=np.int64))
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    perm = rng.permutation(len(x))
    return x[perm], y[perm]


def _to_batches(x, y, batch_size: int = 32):
    """Plain Python list of batches — TF accepts these as iterables."""
    out = []
    for i in range(0, len(x), batch_size):
        out.append((tf.constant(x[i : i + batch_size]), tf.constant(y[i : i + batch_size])))
    return out


def test_symmetric_vectors_unit_norm():
    v = generate_symmetric_vectors_tf(10, 32, method="farthest", seed=0)
    norms = tf.norm(v, axis=1).numpy()
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_symmetric_vectors_separate_classes():
    """Regression check on the max-similarity farthest-point fix in TF too."""
    v = generate_symmetric_vectors_tf(4, 4, method="farthest", seed=0).numpy()
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    sims = v @ v.T
    np.fill_diagonal(sims, -1.0)
    assert sims.max() < 0.95, f"near-duplicate class vectors: {sims.max():.3f}"


def test_lazy_init_mlp_dim_change():
    """Per-layer embedding dim must match each layer's actual output."""
    x, y = _toy_separable(n_per_class=16, num_classes=3, dim=16, seed=0)
    loader = _to_batches(x, y, batch_size=8)

    layers = [
        tf.keras.layers.Dense(64),
        tf.keras.layers.Dense(8),
        tf.keras.layers.Dense(3),
    ]
    # Build the layers so trainable_variables exist.
    _ = tf.keras.Sequential(layers)(tf.zeros((1, 16)))

    cfg = SpelaConfigTF(num_classes=3, lr=1e-2, seed=0, lr_schedule="constant")
    trainer = SpelaTrainerTF(
        layers,
        activations=[tf.nn.relu, tf.nn.relu, tf.identity],
        cfg=cfg,
    )
    trainer.train_epoch(loader)

    assert trainer.class_vectors[0].shape == (3, 64)
    assert trainer.class_vectors[1].shape == (3, 8)
    assert trainer.class_vectors[2].shape == (3, 3)


def test_train_reduces_loss_separable_data():
    """The TF trainer should train to >85% on the same synthetic task the
    PyTorch trainer hits >90% on. (Slight floor difference is fine — main
    point is that the algorithm trains.)
    """
    x, y = _toy_separable(n_per_class=64, num_classes=4, dim=16, seed=0)
    loader = _to_batches(x, y, batch_size=32)

    layers = [tf.keras.layers.Dense(32), tf.keras.layers.Dense(4)]
    _ = tf.keras.Sequential(layers)(tf.zeros((1, 16)))

    cfg = SpelaConfigTF(
        num_classes=4,
        optimizer="adamw",
        lr=3e-3,
        loss_type="cosface",
        cosine_scale=30.0,
        cosine_margin=0.0,
        lr_schedule="cosine",
        seed=0,
    )
    trainer = SpelaTrainerTF(layers, [tf.nn.relu, tf.identity], cfg)
    trainer.fit(loader, epochs=30)
    acc = trainer.evaluate(loader)
    assert acc > 0.85, f"expected >85%, got {acc:.3f}"


def test_per_layer_evaluation_returns_list():
    x, y = _toy_separable(n_per_class=16, num_classes=3, dim=8, seed=0)
    loader = _to_batches(x, y, batch_size=8)

    layers = [tf.keras.layers.Dense(16), tf.keras.layers.Dense(3)]
    _ = tf.keras.Sequential(layers)(tf.zeros((1, 8)))

    cfg = SpelaConfigTF(num_classes=3, lr=1e-2, seed=0, lr_schedule="constant")
    trainer = SpelaTrainerTF(layers, [tf.nn.relu, tf.identity], cfg)
    trainer.train_epoch(loader)
    accs = trainer.evaluate_per_layer(loader)
    assert len(accs) == 2
    assert all(0.0 <= a <= 1.0 for a in accs)


def test_save_load_roundtrip(tmp_path):
    x, y = _toy_separable(n_per_class=16, num_classes=2, dim=8, seed=0)
    loader = _to_batches(x, y, batch_size=8)

    def build():
        layers = [tf.keras.layers.Dense(16), tf.keras.layers.Dense(2)]
        _ = tf.keras.Sequential(layers)(tf.zeros((1, 8)))
        cfg = SpelaConfigTF(num_classes=2, lr=1e-2, seed=0, lr_schedule="constant")
        return SpelaTrainerTF(layers, [tf.nn.relu, tf.identity], cfg)

    t1 = build()
    t1.train_epoch(loader)
    ckpt = tmp_path / "spela_tf.pkl"
    t1.save(str(ckpt))

    t2 = build()
    t2.load(str(ckpt))

    preds1 = t1.predict_layer(x).numpy()
    preds2 = t2.predict_layer(x).numpy()
    assert np.array_equal(preds1, preds2)

    for cv1, cv2 in zip(t1.class_vectors, t2.class_vectors):
        assert np.allclose(cv1.numpy(), cv2.numpy(), atol=1e-6)
