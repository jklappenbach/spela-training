"""
SPELA(O) Trainer for PyTorch nn.Module networks.

Implements the Solo Pass Embedded Learning Algorithm using local, per-layer
cosine-similarity losses with symmetric class vectors. This trainer performs a
single forward sweep across a provided, ordered list of layers and updates each
layer immediately using its local loss, without backpropagating through other
layers.

References: docs/spela-paper.txt (SPELA / SPELA(O))
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SpelaConfig:
    num_classes: int

    # Per-layer optimizer. Defaults updated to a modern recipe (AdamW) — closes
    # most of the gap to backprop. Set optimizer="sgd" to reproduce paper-exact
    # behavior; you'll typically also want lr=1e-2 there.
    optimizer: str = "adamw"  # "adamw" | "sgd"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    momentum: float = 0.0  # SGD only
    adamw_betas: Tuple[float, float] = (0.9, 0.999)  # AdamW only

    # Per-layer LR schedule. `cosine` = linear warmup -> cosine decay to
    # min_lr_ratio * lr by end of training. `constant` keeps lr fixed.
    # Schedules are built lazily inside `fit()` once total_steps is known.
    lr_schedule: str = "cosine"  # "cosine" | "constant"
    warmup_frac: float = 0.05
    min_lr_ratio: float = 0.0

    # Loss formulation.
    # - "cosine":  paper-exact, -cosine(h, target_class_vector).mean()
    # - "cosface": CosFace-style cross-entropy over cosines to ALL class
    #              vectors, with optional additive margin. Implicitly pushes
    #              activations away from non-target class vectors, not just
    #              toward target. Almost always the better choice.
    loss_type: str = "cosface"
    cosine_margin: float = 0.0  # additive margin on target cosine; CosFace uses ~0.35
    cosine_scale: float = 30.0  # temperature scaling for cross-entropy logits

    device: Optional[torch.device] = None
    dtype: Optional[torch.dtype] = None
    auto_flatten: bool = True
    normalize_layer_inputs: bool = True
    grad_clip_norm: Optional[float] = None
    amp: bool = False
    amp_dtype: torch.dtype = torch.bfloat16  # only used when amp=True
    embeddings_method: str = "farthest"  # "farthest" or "random"
    embeddings_candidates: int = 2048
    seed: Optional[int] = None


def _resolve_device_dtype(
    device: Optional[torch.device], dtype: Optional[torch.dtype]
) -> Tuple[torch.device, Optional[torch.dtype]]:
    dev = device if device is not None else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    return dev, dtype


def _flatten_features(x: torch.Tensor) -> torch.Tensor:
    if x.dim() <= 2:
        return x
    return x.flatten(start_dim=1)


def _normalize(x: torch.Tensor, dim: int = 1, eps: float = 1e-8) -> torch.Tensor:
    return F.normalize(x, p=2, dim=dim, eps=eps)


@torch.no_grad()
def generate_symmetric_vectors(
    num_classes: int,
    dim: int,
    method: str = "farthest",
    num_candidates: int = 2048,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Generate N unit vectors in R^dim to serve as class "symmetric vectors".

    Methods:
    - "random": random Gaussian vectors normalized to unit norm.
    - "farthest": greedy farthest-point sampling on the unit sphere from a candidate pool.

    Returns tensor of shape (num_classes, dim).
    """
    assert num_classes > 0 and dim > 0
    dev = device if device is not None else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    gen = torch.Generator(device=dev)
    if seed is not None:
        gen.manual_seed(seed)

    if method == "random" or num_classes >= num_candidates:
        m = torch.randn((num_classes, dim), device=dev, dtype=dtype, generator=gen)
        return _normalize(m, dim=1)

    cand = torch.randn((num_candidates, dim), device=dev, dtype=dtype, generator=gen)
    cand = _normalize(cand, dim=1)

    idx0 = torch.randint(0, num_candidates, (1,), device=dev, generator=gen).item()
    chosen_vecs = [cand[idx0]]

    # Farthest-point sampling: for each candidate, track the MAX cosine
    # similarity to any vector already chosen. Pick the candidate whose worst-
    # case neighbor among the chosen is the most distant (smallest max-sim).
    # The earlier version used `min` over chosen, which optimized the wrong
    # objective and could pick near-duplicate class vectors (e.g. for 4 classes
    # in 4-dim it produced two vectors with cosine 1.0).
    max_sim = (cand @ cand[idx0].unsqueeze(1)).squeeze(1)

    for _ in range(1, num_classes):
        far_idx = torch.argmin(max_sim).item()
        v = cand[far_idx]
        chosen_vecs.append(v)
        sims = (cand @ v.unsqueeze(1)).squeeze(1)
        max_sim = torch.maximum(max_sim, sims)

    vecs = torch.stack(chosen_vecs, dim=0)
    return _normalize(vecs, dim=1)


def _make_grad_scaler(enabled: bool) -> Any:
    """Modern API if available, legacy otherwise. Lets us target torch>=2.1."""
    if hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


class SpelaTrainer:
    """
    SPELA(O) trainer operating on an ordered list of layers.

    Args:
        model:       optional container nn.Module (only used for .to(device); the
                     algorithm itself only touches `layers`).
        layers:      ordered list of modules called sequentially during training.
                     Each layer's output (after its optional activation) is the
                     activation used by the local loss; it must reduce to a per-
                     sample vector (shape (B, D)) via auto_flatten or a user-
                     supplied pooling activation.
        activations: optional list, one entry per layer, applied after the layer
                     module. None means "no activation."
        cfg:         SpelaConfig.
    """

    def __init__(
        self,
        model: nn.Module,
        layers: Sequence[nn.Module],
        activations: Optional[Sequence[Optional[Callable[[torch.Tensor], torch.Tensor]]]] = None,
        cfg: Optional[SpelaConfig] = None,
    ):
        if cfg is None:
            raise ValueError("SpelaConfig must be provided")
        if len(layers) == 0:
            raise ValueError("At least one layer must be provided for SPELA training.")
        if activations is not None and len(activations) != len(layers):
            raise ValueError("activations, if provided, must have the same length as layers.")

        self.model = model
        self.layers: List[nn.Module] = list(layers)
        self.acts: List[Optional[Callable[[torch.Tensor], torch.Tensor]]] = (
            list(activations) if activations is not None else [None] * len(layers)
        )
        self.cfg = cfg

        self.device, self.dtype = _resolve_device_dtype(cfg.device, cfg.dtype)
        self.model.to(self.device)
        if self.dtype is not None:
            self.model.to(self.dtype)
        for layer in self.layers:
            layer.to(self.device)
            if self.dtype is not None:
                layer.to(self.dtype)

        # Per-layer state. Embeddings are created lazily on the first forward of
        # each layer using the actual h_out shape — this is the fix for CNN
        # stacks whose intermediate dimensions differ from the input dimension.
        self.class_vectors: List[torch.Tensor] = [torch.empty(0, device=self.device) for _ in self.layers]
        self._dims: List[Optional[int]] = [None] * len(self.layers)

        # Per-layer optimizers (parameters known at trainer init time).
        self.optimizers: List[torch.optim.Optimizer] = []
        for layer in self.layers:
            params = [p for p in layer.parameters() if p.requires_grad]
            if not params:
                # Placeholder optimizer for parameter-less layers (e.g. activation
                # wrappers passed in `layers`). SGD with an empty list is fine.
                params = [torch.zeros(0, requires_grad=True)]
            self.optimizers.append(self._make_optimizer(params))

        # Per-layer LR schedulers. Built lazily inside fit() once total_steps
        # is known. Falls back to no-op constant schedule for direct calls to
        # train_epoch().
        self.schedulers: List[Optional[torch.optim.lr_scheduler.LambdaLR]] = [None] * len(self.layers)

        # AMP only on CUDA (ROCm uses the CUDA-compat path).
        self._amp_enabled = bool(cfg.amp) and self.device.type == "cuda"
        if self._amp_enabled and cfg.amp_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                f"cfg.amp_dtype must be torch.float16 or torch.bfloat16 when amp=True, "
                f"got {cfg.amp_dtype}"
            )
        self.scaler = _make_grad_scaler(enabled=self._amp_enabled)

        # Training metrics history. Each entry: {epoch, train: {...}, val: {...} | None}
        self.metrics_history: List[Dict[str, Any]] = []

    # ---- internals ---------------------------------------------------------

    def _make_optimizer(self, params: List[torch.Tensor]) -> torch.optim.Optimizer:
        opt_name = self.cfg.optimizer.lower()
        if opt_name == "adamw":
            return torch.optim.AdamW(
                params,
                lr=self.cfg.lr,
                weight_decay=self.cfg.weight_decay,
                betas=self.cfg.adamw_betas,
            )
        if opt_name == "sgd":
            return torch.optim.SGD(
                params,
                lr=self.cfg.lr,
                momentum=self.cfg.momentum,
                weight_decay=self.cfg.weight_decay,
            )
        raise ValueError(
            f"unknown optimizer {self.cfg.optimizer!r}; expected 'adamw' or 'sgd'"
        )

    def build_schedulers(self, total_steps: int) -> None:
        """Public entry point for direct callers of `train_epoch` who want the
        cosine LR schedule without using `fit()`. Idempotent.
        """
        self._build_schedulers(total_steps)

    def _build_schedulers(self, total_steps: int) -> None:
        """Construct one LambdaLR per layer for cosine-with-warmup schedule.
        Called lazily from fit() once it knows steps-per-epoch * epochs.
        """
        if self.cfg.lr_schedule == "constant":
            self.schedulers = [None] * len(self.layers)
            return
        if self.cfg.lr_schedule != "cosine":
            raise ValueError(
                f"unknown lr_schedule {self.cfg.lr_schedule!r}; expected 'cosine' or 'constant'"
            )
        warmup_steps = max(1, int(self.cfg.warmup_frac * total_steps))
        min_ratio = self.cfg.min_lr_ratio

        def make_lambda():
            def fn(step: int) -> float:
                if step < warmup_steps:
                    return float(step + 1) / float(max(1, warmup_steps))
                progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                progress = min(1.0, max(0.0, progress))
                return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
            return fn

        self.schedulers = [
            torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=make_lambda())
            for opt in self.optimizers
        ]

    def _first_layer_is_linear(self) -> bool:
        return isinstance(self.layers[0], nn.Linear)

    def _maybe_init_layer_embeddings(self, layer_idx: int, h_out: torch.Tensor) -> None:
        """Create class vectors for `layer_idx` if not already initialized."""
        if self.class_vectors[layer_idx].numel() > 0:
            return
        D = h_out.flatten(start_dim=1).shape[1]
        self._dims[layer_idx] = D
        self.class_vectors[layer_idx] = generate_symmetric_vectors(
            self.cfg.num_classes,
            D,
            method=self.cfg.embeddings_method,
            num_candidates=self.cfg.embeddings_candidates,
            device=self.device,
            dtype=self.dtype,
            seed=self.cfg.seed,
        )

    def _layer_forward(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        y = self.layers[layer_idx](x)
        act = self.acts[layer_idx]
        if act is not None:
            y = act(y)
        if self.cfg.auto_flatten:
            y = _flatten_features(y)
        return y

    def _local_loss(self, layer_idx: int, h: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        vecs = self.class_vectors[layer_idx]
        h_n = _normalize(h, dim=1)
        vecs_n = _normalize(vecs, dim=1)

        if self.cfg.loss_type == "cosine":
            # Paper-exact: -cos(h, target).mean(). Only pulls toward target,
            # never explicitly pushes away from non-target class vectors.
            cos = (h_n * vecs_n[labels]).sum(dim=1)
            return -cos.mean()

        if self.cfg.loss_type == "cosface":
            # Cross-entropy over cosines to ALL class vectors, with optional
            # additive margin on the target. Implicitly separates classes.
            cos_all = h_n @ vecs_n.t()  # (B, C)
            if self.cfg.cosine_margin > 0.0:
                margin = torch.zeros_like(cos_all)
                margin.scatter_(1, labels.unsqueeze(1), self.cfg.cosine_margin)
                cos_all = cos_all - margin
            logits = self.cfg.cosine_scale * cos_all
            return F.cross_entropy(logits, labels)

        raise ValueError(
            f"unknown loss_type {self.cfg.loss_type!r}; expected 'cosine' or 'cosface'"
        )

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        """Move to device/dtype and flatten if the first layer is Linear."""
        x = x.to(self.device)
        if self.dtype is not None:
            x = x.to(self.dtype)
        if self.cfg.auto_flatten and x.dim() > 2 and self._first_layer_is_linear():
            x = _flatten_features(x)
        return x

    # ---- training ----------------------------------------------------------

    def train_epoch(
        self, dataloader: Iterable[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Dict[str, Any]:
        """One epoch. Returns per-layer and aggregate loss metrics.

        Returns:
            {
                "loss_avg": float,
                "loss_per_layer": list[float],
                "n_batches": int,
            }
        """
        self.model.train()
        for layer in self.layers:
            layer.train()

        L = len(self.layers)
        loss_sum_per_layer = [0.0] * L
        n_batches = 0

        for x, y in dataloader:
            x = self._prepare_input(x)
            y = y.to(self.device)

            h = x
            for i in range(L):
                # Per Algorithm 1 line 6 in the SPELA paper, every layer input
                # (including the raw network input h_0) is L2-normalized before
                # the linear transform when normalize_layer_inputs=True.
                h_in = h
                if self.cfg.normalize_layer_inputs and h_in.dim() >= 2:
                    h_in = _normalize(h_in, dim=1)
                h_in = h_in.detach()

                opt = self.optimizers[i]
                opt.zero_grad(set_to_none=True)

                has_trainable = any(p.requires_grad for p in self.layers[i].parameters())

                if self._amp_enabled:
                    with torch.autocast(device_type="cuda", dtype=self.cfg.amp_dtype):
                        h_out = self._layer_forward(i, h_in)
                        self._maybe_init_layer_embeddings(i, h_out)
                        loss = self._local_loss(i, h_out, y) if has_trainable else None
                    if has_trainable:
                        self.scaler.scale(loss).backward()
                        if self.cfg.grad_clip_norm is not None:
                            self.scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(
                                self.layers[i].parameters(), self.cfg.grad_clip_norm
                            )
                        self.scaler.step(opt)
                else:
                    h_out = self._layer_forward(i, h_in)
                    self._maybe_init_layer_embeddings(i, h_out)
                    if has_trainable:
                        loss = self._local_loss(i, h_out, y)
                        loss.backward()
                        if self.cfg.grad_clip_norm is not None:
                            torch.nn.utils.clip_grad_norm_(
                                self.layers[i].parameters(), self.cfg.grad_clip_norm
                            )
                        opt.step()
                    else:
                        loss = None

                # Step the per-layer LR scheduler if one was built (via fit()).
                sched = self.schedulers[i] if i < len(self.schedulers) else None
                if sched is not None and has_trainable:
                    sched.step()

                h = h_out.detach()
                if loss is not None:
                    loss_sum_per_layer[i] += loss.detach().item()

            if self._amp_enabled:
                # Update scaler ONCE per batch, not once per layer.
                self.scaler.update()
            n_batches += 1

        denom = max(1, n_batches)
        loss_per_layer = [s / denom for s in loss_sum_per_layer]
        loss_avg = sum(loss_per_layer) / max(1, L)
        return {
            "loss_avg": loss_avg,
            "loss_per_layer": loss_per_layer,
            "n_batches": n_batches,
        }

    # ---- inference ---------------------------------------------------------

    @torch.no_grad()
    def predict_layer(self, x: torch.Tensor, from_layer: int = -1) -> torch.Tensor:
        """Predict class indices using the nearest class vector at the chosen layer.

        from_layer: index in [0, L-1] or -1 for last layer.
        Returns: (B,) int64 tensor of predicted class indices.
        """
        self.model.eval()
        for layer in self.layers:
            layer.eval()
        x = self._prepare_input(x)

        L = len(self.layers)
        target = (L - 1) if from_layer == -1 else from_layer

        h = x
        for i in range(target + 1):
            if self.cfg.normalize_layer_inputs and h.dim() >= 2:
                h = _normalize(h, dim=1)
            h = self._layer_forward(i, h)
            self._maybe_init_layer_embeddings(i, h)

        h_n = _normalize(_flatten_features(h), dim=1)
        vecs_n = _normalize(self.class_vectors[target], dim=1)
        sims = h_n @ vecs_n.t()
        return sims.argmax(dim=1)

    @torch.no_grad()
    def evaluate(
        self,
        dataloader: Iterable[Tuple[torch.Tensor, torch.Tensor]],
        from_layer: int = -1,
    ) -> float:
        """Top-1 accuracy at a single chosen layer (default: last)."""
        correct = 0
        total = 0
        for x, y in dataloader:
            y = y.to(self.device)
            preds = self.predict_layer(x, from_layer)
            correct += (preds == y).sum().item()
            total += y.numel()
        return correct / max(1, total)

    @torch.no_grad()
    def evaluate_per_layer(
        self, dataloader: Iterable[Tuple[torch.Tensor, torch.Tensor]]
    ) -> List[float]:
        """Top-1 accuracy at every layer, in one pass through the data.

        Useful for SPELA's early-exit story: a single sweep tells you how
        accuracy ramps with depth.
        """
        for layer in self.layers:
            layer.eval()

        L = len(self.layers)
        correct = [0] * L
        total = 0

        for x, y in dataloader:
            x_in = self._prepare_input(x)
            y = y.to(self.device)

            h = x_in
            for i in range(L):
                if self.cfg.normalize_layer_inputs and h.dim() >= 2:
                    h = _normalize(h, dim=1)
                h = self._layer_forward(i, h)
                # Skip untrained layers (no vectors yet)
                if self.class_vectors[i].numel() == 0:
                    continue
                h_n = _normalize(_flatten_features(h), dim=1)
                vecs_n = _normalize(self.class_vectors[i], dim=1)
                sims = h_n @ vecs_n.t()
                preds = sims.argmax(dim=1)
                correct[i] += (preds == y).sum().item()
            total += y.numel()

        return [c / max(1, total) for c in correct]

    # ---- driver ------------------------------------------------------------

    def fit(
        self,
        dataloader: Iterable[Tuple[torch.Tensor, torch.Tensor]],
        epochs: int = 1,
        val_loader: Optional[Iterable[Tuple[torch.Tensor, torch.Tensor]]] = None,
        log_fn: Optional[Callable[[int, float, Optional[float]], None]] = None,
        per_layer_eval: bool = False,
    ) -> None:
        """Train for `epochs` epochs.

        log_fn signature (kept backward-compatible): (epoch, train_loss_avg, val_acc | None).
        For richer per-layer metrics, inspect `self.metrics_history` afterwards.
        """
        # Build LR schedulers now that we know total step count.
        if self.cfg.lr_schedule != "constant":
            try:
                steps_per_epoch = len(dataloader)  # works for DataLoader
            except TypeError:
                steps_per_epoch = None
            if steps_per_epoch:
                self._build_schedulers(total_steps=epochs * steps_per_epoch)

        for e in range(1, epochs + 1):
            train_metrics = self.train_epoch(dataloader)
            val_metrics: Optional[Dict[str, Any]] = None
            if val_loader is not None:
                if per_layer_eval:
                    val_metrics = {"acc_per_layer": self.evaluate_per_layer(val_loader)}
                else:
                    val_metrics = {"acc": self.evaluate(val_loader, from_layer=-1)}
            self.metrics_history.append({"epoch": e, "train": train_metrics, "val": val_metrics})

            if log_fn is not None:
                val_acc: Optional[float] = None
                if val_metrics is not None:
                    if "acc" in val_metrics:
                        val_acc = float(val_metrics["acc"])
                    elif "acc_per_layer" in val_metrics:
                        val_acc = float(val_metrics["acc_per_layer"][-1])
                log_fn(e, float(train_metrics["loss_avg"]), val_acc)

    # ---- checkpointing -----------------------------------------------------

    def save(self, path: str) -> None:
        """Persist trainer state (layer weights, optimizers, class vectors, history)."""
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent or ".", exist_ok=True)
        ckpt = {
            "class_vectors": [cv.detach().cpu() for cv in self.class_vectors],
            "dims": list(self._dims),
            "layer_states": [layer.state_dict() for layer in self.layers],
            "optimizer_states": [opt.state_dict() for opt in self.optimizers],
            "metrics_history": self.metrics_history,
        }
        torch.save(ckpt, path)

    def load(self, path: str, strict: bool = True) -> None:
        """Restore trainer state. The trainer must already be constructed with
        the same layer topology — only weights and optimizer momentum state
        are restored.
        """
        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=True)
        except (TypeError, RuntimeError):
            ckpt = torch.load(path, map_location=self.device)

        n = len(self.layers)
        if strict and len(ckpt["layer_states"]) != n:
            raise ValueError(
                f"checkpoint has {len(ckpt['layer_states'])} layers; trainer has {n}"
            )

        for layer, state in zip(self.layers, ckpt["layer_states"]):
            layer.load_state_dict(state)
        for opt, state in zip(self.optimizers, ckpt["optimizer_states"]):
            opt.load_state_dict(state)
        self.class_vectors = [cv.to(self.device) for cv in ckpt["class_vectors"]]
        self._dims = list(ckpt.get("dims", [None] * n))
        self.metrics_history = list(ckpt.get("metrics_history", []))


__all__ = [
    "SpelaConfig",
    "SpelaTrainer",
    "generate_symmetric_vectors",
]
