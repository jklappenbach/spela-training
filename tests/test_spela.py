"""Smoke + correctness tests for the SPELA trainer."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from spela_train import SpelaConfig, SpelaTrainer, generate_symmetric_vectors


def test_generate_symmetric_vectors_unit_norm():
    v = generate_symmetric_vectors(10, 32, method="farthest", seed=0)
    norms = v.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_generate_symmetric_vectors_shape():
    v = generate_symmetric_vectors(7, 16, method="random", seed=0)
    assert v.shape == (7, 16)


def test_farthest_point_separates_classes():
    """Regression test: earlier farthest-point implementation could pick
    near-duplicate vectors (cosine ~1.0) for low class counts in low-dim
    spaces. After the max-sim fix, distinct classes must have cosine well
    below 1.
    """
    for num_classes, dim in [(4, 4), (10, 10), (10, 32)]:
        v = generate_symmetric_vectors(num_classes, dim, method="farthest", seed=0)
        vn = v / v.norm(dim=1, keepdim=True)
        sims = vn @ vn.t()
        sims.fill_diagonal_(-1.0)  # ignore self-similarity
        max_off_diag = sims.max().item()
        assert max_off_diag < 0.95, (
            f"farthest-point produced near-duplicate class vectors for "
            f"num_classes={num_classes}, dim={dim}: max off-diagonal cos = {max_off_diag}"
        )


def test_lazy_init_handles_dim_change():
    """The pre-fix code probed every layer with the same input shape, so an
    MLP with non-monotonic widths got wrongly-shaped class vectors. After the
    lazy-init fix each layer's vectors should match that layer's output dim.
    """
    torch.manual_seed(0)
    x = torch.randn(32, 16)
    y = torch.randint(0, 3, (32,))
    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=False)

    fc1 = nn.Linear(16, 64)
    fc2 = nn.Linear(64, 8)
    fc3 = nn.Linear(8, 3)
    layers = [fc1, fc2, fc3]
    cfg = SpelaConfig(num_classes=3, lr=1e-2, seed=0, device=torch.device("cpu"))
    trainer = SpelaTrainer(
        nn.Sequential(*layers),
        layers,
        [nn.ReLU(), nn.ReLU(), nn.Identity()],
        cfg,
    )
    trainer.train_epoch(loader)

    assert trainer.class_vectors[0].shape == (3, 64)
    assert trainer.class_vectors[1].shape == (3, 8)
    assert trainer.class_vectors[2].shape == (3, 3)


def test_lazy_init_handles_cnn_dim_change():
    """CNN stack — intermediate layer outputs have different per-sample feature
    dims after GAP+flatten than the original input. Pre-fix this triggered the
    'same probe shape for all layers' bug.
    """
    torch.manual_seed(0)
    x = torch.randn(8, 3, 16, 16)
    y = torch.randint(0, 4, (8,))
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)

    block1 = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),  # -> (B, 32)
    )
    block2 = nn.Sequential(nn.Linear(32, 64), nn.ReLU())  # -> (B, 64)
    head = nn.Linear(64, 4)  # -> (B, 4)
    layers = [block1, block2, head]
    cfg = SpelaConfig(num_classes=4, lr=1e-2, seed=0, device=torch.device("cpu"))
    trainer = SpelaTrainer(nn.Sequential(), layers, [None, None, nn.Identity()], cfg)
    trainer.train_epoch(loader)

    assert trainer.class_vectors[0].shape == (4, 32)
    assert trainer.class_vectors[1].shape == (4, 64)
    assert trainer.class_vectors[2].shape == (4, 4)


def test_mlp_trains_separable_data():
    """Sanity: SPELA should fit a small, clearly-separable synthetic task to >90%."""
    torch.manual_seed(0)
    centers = torch.randn(4, 16) * 5
    n_per_class = 64
    xs, ys = [], []
    for c in range(4):
        xs.append(centers[c].unsqueeze(0) + 0.3 * torch.randn(n_per_class, 16))
        ys.append(torch.full((n_per_class,), c, dtype=torch.long))
    x = torch.cat(xs)
    y = torch.cat(ys)
    loader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True)

    fc1 = nn.Linear(16, 32)
    fc2 = nn.Linear(32, 4)
    layers = [fc1, fc2]
    cfg = SpelaConfig(num_classes=4, lr=1e-1, seed=0, device=torch.device("cpu"))
    trainer = SpelaTrainer(
        nn.Sequential(*layers), layers, [nn.ReLU(), nn.Identity()], cfg
    )
    for _ in range(15):
        trainer.train_epoch(loader)
    acc = trainer.evaluate(loader)
    assert acc > 0.9, f"expected >90% on linearly-separable data, got {acc:.3f}"


def test_per_layer_metrics_collected():
    torch.manual_seed(0)
    x = torch.randn(32, 8)
    y = torch.randint(0, 3, (32,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)

    fc1 = nn.Linear(8, 16)
    fc2 = nn.Linear(16, 3)
    layers = [fc1, fc2]
    cfg = SpelaConfig(num_classes=3, lr=1e-2, seed=0, device=torch.device("cpu"))
    trainer = SpelaTrainer(
        nn.Sequential(*layers), layers, [nn.ReLU(), nn.Identity()], cfg
    )
    metrics = trainer.train_epoch(loader)
    assert "loss_per_layer" in metrics
    assert len(metrics["loss_per_layer"]) == 2
    accs = trainer.evaluate_per_layer(loader)
    assert len(accs) == 2
    assert all(0.0 <= a <= 1.0 for a in accs)


def test_fit_records_history():
    torch.manual_seed(0)
    x = torch.randn(32, 8)
    y = torch.randint(0, 3, (32,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)

    fc1 = nn.Linear(8, 16)
    fc2 = nn.Linear(16, 3)
    layers = [fc1, fc2]
    cfg = SpelaConfig(num_classes=3, lr=1e-2, seed=0, device=torch.device("cpu"))
    trainer = SpelaTrainer(
        nn.Sequential(*layers), layers, [nn.ReLU(), nn.Identity()], cfg
    )
    trainer.fit(loader, epochs=2, val_loader=loader, per_layer_eval=True)
    assert len(trainer.metrics_history) == 2
    assert "loss_per_layer" in trainer.metrics_history[0]["train"]
    assert "acc_per_layer" in trainer.metrics_history[0]["val"]


def test_raw_input_is_normalized_when_enabled():
    """Per the SPELA paper (Algorithm 1, line 6), every layer's input is
    L2-normalized before the linear transform — including the raw network input
    h_0 — when normalize_layer_inputs=True. We capture the first layer's input
    and verify it's unit-norm.
    """
    torch.manual_seed(0)
    x = torch.randn(8, 4) * 100.0  # large-magnitude inputs to make the test stark
    y = torch.randint(0, 2, (8,))
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)

    captured = {}

    class Capture(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, t):
            captured["in_norm"] = t.norm(dim=1).detach().clone()
            return self.m(t)

    fc1 = Capture(nn.Linear(4, 8))
    fc2 = nn.Linear(8, 2)
    layers = [fc1, fc2]
    cfg = SpelaConfig(
        num_classes=2, lr=1e-2, seed=0, device=torch.device("cpu"),
        normalize_layer_inputs=True,
    )
    trainer = SpelaTrainer(
        nn.Sequential(*layers), layers, [nn.ReLU(), nn.Identity()], cfg
    )
    trainer.train_epoch(loader)

    assert torch.allclose(captured["in_norm"], torch.ones_like(captured["in_norm"]), atol=1e-5), (
        f"layer 0 should see unit-norm input when normalize_layer_inputs=True; got norms {captured['in_norm']}"
    )


def test_save_load_roundtrip(tmp_path):
    torch.manual_seed(0)
    x = torch.randn(16, 8)
    y = torch.randint(0, 2, (16,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)

    def build():
        fc1 = nn.Linear(8, 16)
        fc2 = nn.Linear(16, 2)
        cfg = SpelaConfig(num_classes=2, lr=1e-2, seed=0, device=torch.device("cpu"))
        return SpelaTrainer(
            nn.Sequential(fc1, fc2), [fc1, fc2], [nn.ReLU(), nn.Identity()], cfg
        )

    t1 = build()
    t1.train_epoch(loader)
    ckpt = tmp_path / "spela.pt"
    t1.save(str(ckpt))

    t2 = build()
    t2.load(str(ckpt))

    preds1 = t1.predict_layer(x)
    preds2 = t2.predict_layer(x)
    assert torch.equal(preds1, preds2)

    for cv1, cv2 in zip(t1.class_vectors, t2.class_vectors):
        assert torch.allclose(cv1.cpu(), cv2.cpu(), atol=1e-6)


def test_adamw_optimizer_smoke():
    """AdamW per-layer should successfully reduce loss on a trivial task."""
    torch.manual_seed(0)
    x = torch.randn(64, 8)
    y = torch.randint(0, 3, (64,))
    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=False)

    fc1 = nn.Linear(8, 16)
    fc2 = nn.Linear(16, 3)
    cfg = SpelaConfig(
        num_classes=3, optimizer="adamw", lr=1e-3, seed=0,
        lr_schedule="constant", device=torch.device("cpu"),
    )
    trainer = SpelaTrainer(
        nn.Sequential(fc1, fc2), [fc1, fc2], [nn.ReLU(), nn.Identity()], cfg
    )
    m0 = trainer.train_epoch(loader)
    for _ in range(4):
        m = trainer.train_epoch(loader)
    assert m["loss_avg"] < m0["loss_avg"], (
        f"AdamW failed to reduce loss: {m0['loss_avg']:.4f} -> {m['loss_avg']:.4f}"
    )


def test_cosine_schedule_decays_lr():
    """LR should ramp up during warmup then decay toward min_lr_ratio*lr."""
    torch.manual_seed(0)
    x = torch.randn(64, 8)
    y = torch.randint(0, 2, (64,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)

    fc1 = nn.Linear(8, 16)
    fc2 = nn.Linear(16, 2)
    cfg = SpelaConfig(
        num_classes=2, optimizer="adamw", lr=1e-2, seed=0,
        lr_schedule="cosine", warmup_frac=0.1, min_lr_ratio=0.01,
        device=torch.device("cpu"),
    )
    trainer = SpelaTrainer(
        nn.Sequential(fc1, fc2), [fc1, fc2], [nn.ReLU(), nn.Identity()], cfg
    )
    trainer.fit(loader, epochs=4)
    # After fit() the schedulers should exist and the LR should be near min.
    final_lr = trainer.optimizers[0].param_groups[0]["lr"]
    assert final_lr < cfg.lr, f"LR didn't decay: still {final_lr}"
    assert final_lr <= cfg.lr * cfg.min_lr_ratio * 1.1 + 1e-9, (
        f"LR should be near min_lr_ratio*lr={cfg.lr * cfg.min_lr_ratio:.4e}, got {final_lr:.4e}"
    )


def test_cosface_loss_trains_separable_data():
    """CosFace loss should solve the synthetic separable task at least as
    well as the original cosine loss did (>=90%)."""
    torch.manual_seed(0)
    centers = torch.randn(4, 16) * 5
    xs, ys = [], []
    for c in range(4):
        xs.append(centers[c].unsqueeze(0) + 0.3 * torch.randn(64, 16))
        ys.append(torch.full((64,), c, dtype=torch.long))
    x = torch.cat(xs)
    y = torch.cat(ys)
    loader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True)

    fc1 = nn.Linear(16, 32)
    fc2 = nn.Linear(32, 4)
    cfg = SpelaConfig(
        num_classes=4,
        optimizer="adamw",
        lr=3e-3,
        loss_type="cosface",
        cosine_scale=30.0,
        cosine_margin=0.0,  # margin makes optimization harder on tiny data
        lr_schedule="cosine",
        seed=0,
        device=torch.device("cpu"),
    )
    trainer = SpelaTrainer(
        nn.Sequential(fc1, fc2), [fc1, fc2], [nn.ReLU(), nn.Identity()], cfg
    )
    trainer.fit(loader, epochs=30)
    acc = trainer.evaluate(loader)
    assert acc > 0.9, f"expected >90% with cosface, got {acc:.3f}"


def test_amp_dtype_validation():
    """Requesting amp=True without a sane amp_dtype must fail loudly."""
    import pytest

    fc = nn.Linear(8, 4)
    cfg = SpelaConfig(
        num_classes=4,
        amp=True,
        amp_dtype=torch.float32,  # invalid
        device=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"),
    )
    if cfg.device.type != "cuda":
        # AMP is only enabled on CUDA; constructor won't validate dtype
        # because amp_enabled becomes False. Skip this assertion on CPU.
        return
    with pytest.raises(ValueError):
        SpelaTrainer(nn.Sequential(fc), [fc], [nn.Identity()], cfg)
