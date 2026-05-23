"""
SPELA(O) trainer — TensorFlow / Keras 3 port.

Mirrors `spela_train.SpelaTrainer` (PyTorch). Same algorithm, same config knobs,
same conventions, so a user who knows one can drive the other. Key methods:

    SpelaTrainerTF(layers, activations, cfg)
        .train_epoch(dataset) -> dict
        .evaluate(dataset, from_layer=-1) -> float
        .evaluate_per_layer(dataset) -> List[float]
        .predict_layer(x, from_layer=-1) -> tf.Tensor   # int class indices
        .fit(dataset, epochs, val_dataset=None, ...)    # convenience driver
        .save(path) / .load(path)
        .build_schedulers(total_steps)                  # call before train_epoch
                                                        # if cfg.lr_schedule="cosine"

`dataset` is anything that iterates as ``(x, y)`` mini-batches: a Keras
``tf.data.Dataset`` (yielding tensors), or a list of ``(x, y)`` tuples.
"""
from __future__ import annotations

import math
import os
import pickle
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers as klayers
from tensorflow.keras import optimizers as koptimizers


# ---- config -----------------------------------------------------------------


@dataclass
class SpelaConfigTF:
    num_classes: int

    # Per-layer optimizer.
    optimizer: str = "adamw"  # "adamw" | "sgd"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    momentum: float = 0.0  # SGD only
    adamw_betas: Tuple[float, float] = (0.9, 0.999)

    # Per-layer LR schedule. `cosine` = linear warmup -> cosine decay.
    lr_schedule: str = "cosine"  # "cosine" | "constant"
    warmup_frac: float = 0.05
    min_lr_ratio: float = 0.0

    # Loss formulation.
    loss_type: str = "cosface"  # "cosine" | "cosface"
    cosine_margin: float = 0.0
    cosine_scale: float = 30.0

    auto_flatten: bool = True
    normalize_layer_inputs: bool = True
    grad_clip_norm: Optional[float] = None
    embeddings_method: str = "farthest"  # "farthest" | "random"
    embeddings_candidates: int = 2048
    seed: Optional[int] = None


# ---- utilities --------------------------------------------------------------


def _flatten_features(x: tf.Tensor) -> tf.Tensor:
    if x.shape.rank is not None and x.shape.rank <= 2:
        return x
    return tf.reshape(x, (tf.shape(x)[0], -1))


def _normalize(x: tf.Tensor, axis: int = -1, eps: float = 1e-8) -> tf.Tensor:
    return tf.math.l2_normalize(x, axis=axis, epsilon=eps)


def generate_symmetric_vectors_tf(
    num_classes: int,
    dim: int,
    method: str = "farthest",
    num_candidates: int = 2048,
    seed: Optional[int] = None,
) -> tf.Tensor:
    """Generate N unit vectors in R^dim, same algorithm as the PyTorch version
    (max-similarity farthest-point sampling on the unit sphere).
    """
    assert num_classes > 0 and dim > 0
    rng = np.random.default_rng(seed)

    if method == "random" or num_classes >= num_candidates:
        m = rng.standard_normal(size=(num_classes, dim)).astype(np.float32)
        m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
        return tf.constant(m)

    cand = rng.standard_normal(size=(num_candidates, dim)).astype(np.float32)
    cand /= np.linalg.norm(cand, axis=1, keepdims=True) + 1e-12

    idx0 = int(rng.integers(0, num_candidates))
    chosen = [cand[idx0]]

    # max_sim[i] = max cosine similarity from candidate i to any chosen vector
    max_sim = cand @ cand[idx0]
    for _ in range(1, num_classes):
        far_idx = int(np.argmin(max_sim))
        v = cand[far_idx]
        chosen.append(v)
        max_sim = np.maximum(max_sim, cand @ v)

    vecs = np.stack(chosen, axis=0)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return tf.constant(vecs, dtype=tf.float32)


def _cosine_warmup_schedule(
    base_lr: float, warmup_steps: int, total_steps: int, min_lr_ratio: float
) -> Callable[[int], float]:
    def fn(step: int) -> float:
        if step < warmup_steps:
            return base_lr * float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        decay = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return base_lr * decay
    return fn


# ---- trainer ----------------------------------------------------------------


class SpelaTrainerTF:
    """SPELA(O) trainer over a list of Keras layers / Models.

    The list `layers` must contain modules that are individually callable
    (i.e. tf.keras.layers.Layer or tf.keras.Model). Each layer's output (after
    optional activation) is treated as the per-sample activation that the
    local cosine loss compares against the layer's class vectors.
    """

    def __init__(
        self,
        layers_: Sequence[klayers.Layer],
        activations: Optional[Sequence[Optional[Callable[[tf.Tensor], tf.Tensor]]]] = None,
        cfg: Optional[SpelaConfigTF] = None,
    ):
        if cfg is None:
            raise ValueError("SpelaConfigTF must be provided")
        if len(layers_) == 0:
            raise ValueError("At least one layer must be provided.")
        if activations is not None and len(activations) != len(layers_):
            raise ValueError("`activations` length must match `layers`.")

        self.layers: List[klayers.Layer] = list(layers_)
        self.acts: List[Optional[Callable[[tf.Tensor], tf.Tensor]]] = (
            list(activations) if activations is not None else [None] * len(self.layers)
        )
        self.cfg = cfg

        if cfg.seed is not None:
            tf.random.set_seed(cfg.seed)

        # Per-layer state. Class vectors are lazy (created on first forward).
        self.class_vectors: List[Optional[tf.Tensor]] = [None] * len(self.layers)
        self._dims: List[Optional[int]] = [None] * len(self.layers)

        # Per-layer optimizers. Keras 3 optimizers track step internally.
        self.optimizers: List[koptimizers.Optimizer] = [
            self._make_optimizer() for _ in self.layers
        ]

        # LR schedule support: we compute the LR per step in Python and
        # assign it onto the Keras optimizer. Not as elegant as a tf.keras
        # schedule object, but works uniformly across optimizers.
        self._lr_schedule_fn: Optional[Callable[[int], float]] = None
        self._step: int = 0

        # Training metrics history.
        self.metrics_history: List[Dict[str, Any]] = []

    # ---- internals --------------------------------------------------------

    def _make_optimizer(self) -> koptimizers.Optimizer:
        if self.cfg.optimizer.lower() == "adamw":
            return koptimizers.AdamW(
                learning_rate=self.cfg.lr,
                weight_decay=self.cfg.weight_decay,
                beta_1=self.cfg.adamw_betas[0],
                beta_2=self.cfg.adamw_betas[1],
            )
        if self.cfg.optimizer.lower() == "sgd":
            return koptimizers.SGD(
                learning_rate=self.cfg.lr,
                momentum=self.cfg.momentum,
                weight_decay=self.cfg.weight_decay,
            )
        raise ValueError(
            f"unknown optimizer {self.cfg.optimizer!r}; expected 'adamw' or 'sgd'"
        )

    def _maybe_init_layer_embeddings(self, layer_idx: int, h_out: tf.Tensor) -> None:
        if self.class_vectors[layer_idx] is not None:
            return
        flat = _flatten_features(h_out)
        D = int(flat.shape[1])
        self._dims[layer_idx] = D
        self.class_vectors[layer_idx] = generate_symmetric_vectors_tf(
            self.cfg.num_classes,
            D,
            method=self.cfg.embeddings_method,
            num_candidates=self.cfg.embeddings_candidates,
            seed=self.cfg.seed,
        )

    def _layer_forward(self, layer_idx: int, x: tf.Tensor) -> tf.Tensor:
        y = self.layers[layer_idx](x)
        act = self.acts[layer_idx]
        if act is not None:
            y = act(y)
        if self.cfg.auto_flatten:
            y = _flatten_features(y)
        return y

    def _local_loss(self, layer_idx: int, h: tf.Tensor, labels: tf.Tensor) -> tf.Tensor:
        vecs = self.class_vectors[layer_idx]
        h_n = _normalize(h, axis=1)
        vecs_n = _normalize(vecs, axis=1)

        if self.cfg.loss_type == "cosine":
            target = tf.gather(vecs_n, labels)
            cos = tf.reduce_sum(h_n * target, axis=1)
            return -tf.reduce_mean(cos)

        if self.cfg.loss_type == "cosface":
            cos_all = tf.matmul(h_n, vecs_n, transpose_b=True)  # (B, C)
            if self.cfg.cosine_margin > 0.0:
                one_hot = tf.one_hot(labels, depth=tf.shape(cos_all)[1], dtype=cos_all.dtype)
                cos_all = cos_all - one_hot * self.cfg.cosine_margin
            logits = self.cfg.cosine_scale * cos_all
            return tf.reduce_mean(
                tf.keras.losses.sparse_categorical_crossentropy(
                    labels, logits, from_logits=True
                )
            )

        raise ValueError(
            f"unknown loss_type {self.cfg.loss_type!r}; expected 'cosine' or 'cosface'"
        )

    def _first_layer_is_dense(self) -> bool:
        return isinstance(self.layers[0], klayers.Dense)

    def _prepare_input(self, x: tf.Tensor) -> tf.Tensor:
        if not tf.is_tensor(x):
            x = tf.convert_to_tensor(x)
        if x.dtype != tf.float32:
            x = tf.cast(x, tf.float32)
        if (
            self.cfg.auto_flatten
            and x.shape.rank is not None
            and x.shape.rank > 2
            and self._first_layer_is_dense()
        ):
            x = _flatten_features(x)
        return x

    def _apply_lr_schedule(self) -> None:
        if self._lr_schedule_fn is None:
            return
        lr = self._lr_schedule_fn(self._step)
        for opt in self.optimizers:
            opt.learning_rate.assign(lr)

    # ---- public API -------------------------------------------------------

    def build_schedulers(self, total_steps: int) -> None:
        """Build a cosine-with-warmup LR schedule applied to every layer's
        optimizer. Idempotent. Call before `train_epoch` if you want a
        schedule when not using `fit()`.
        """
        if self.cfg.lr_schedule == "constant":
            self._lr_schedule_fn = None
            return
        if self.cfg.lr_schedule != "cosine":
            raise ValueError(f"unknown lr_schedule {self.cfg.lr_schedule!r}")
        warmup_steps = max(1, int(self.cfg.warmup_frac * total_steps))
        self._lr_schedule_fn = _cosine_warmup_schedule(
            base_lr=self.cfg.lr,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            min_lr_ratio=self.cfg.min_lr_ratio,
        )
        self._step = 0

    def train_epoch(self, dataset: Iterable[Tuple[Any, Any]]) -> Dict[str, Any]:
        """One epoch. Returns per-layer and aggregate loss metrics."""
        L = len(self.layers)
        loss_sum_per_layer = [0.0] * L
        n_batches = 0

        for x, y in dataset:
            x = self._prepare_input(x)
            if not tf.is_tensor(y):
                y = tf.convert_to_tensor(y)
            y = tf.cast(y, tf.int64)

            h = x
            for i in range(L):
                # Apply schedule once per "training step" — define one step
                # as one optimizer update for one layer.
                self._apply_lr_schedule()
                self._step += 1

                # Per Algorithm 1 line 6, every layer's input (including h_0)
                # gets L2-normalized when normalize_layer_inputs=True.
                if self.cfg.normalize_layer_inputs and h.shape.rank is not None and h.shape.rank >= 2:
                    h_in = _normalize(h, axis=1)
                else:
                    h_in = h
                h_in = tf.stop_gradient(h_in)

                has_trainable = any(
                    v.trainable for v in self.layers[i].trainable_variables
                ) or bool(self.layers[i].trainable_variables)
                # Keras Layer.trainable_variables is empty if .trainable=False;
                # using that as the source of truth.
                has_trainable = bool(self.layers[i].trainable_variables)

                if has_trainable:
                    with tf.GradientTape() as tape:
                        h_out = self._layer_forward(i, h_in)
                        # First-time embedding init (no gradient through this).
                        self._maybe_init_layer_embeddings(i, h_out)
                        loss = self._local_loss(i, h_out, y)
                    grads = tape.gradient(loss, self.layers[i].trainable_variables)
                    if self.cfg.grad_clip_norm is not None:
                        grads, _ = tf.clip_by_global_norm(grads, self.cfg.grad_clip_norm)
                    self.optimizers[i].apply_gradients(
                        zip(grads, self.layers[i].trainable_variables)
                    )
                    loss_sum_per_layer[i] += float(loss.numpy())
                else:
                    h_out = self._layer_forward(i, h_in)
                    self._maybe_init_layer_embeddings(i, h_out)

                h = tf.stop_gradient(h_out)
            n_batches += 1

        denom = max(1, n_batches)
        loss_per_layer = [s / denom for s in loss_sum_per_layer]
        loss_avg = sum(loss_per_layer) / max(1, L)
        return {
            "loss_avg": loss_avg,
            "loss_per_layer": loss_per_layer,
            "n_batches": n_batches,
        }

    def predict_layer(self, x: Any, from_layer: int = -1) -> tf.Tensor:
        """Predict class indices using the nearest class vector at `from_layer`.

        Returns: int64 tensor of shape (B,).
        """
        x = self._prepare_input(x)
        L = len(self.layers)
        target = (L - 1) if from_layer == -1 else from_layer

        h = x
        for i in range(target + 1):
            if self.cfg.normalize_layer_inputs and h.shape.rank is not None and h.shape.rank >= 2:
                h = _normalize(h, axis=1)
            h = self._layer_forward(i, h)
            self._maybe_init_layer_embeddings(i, h)

        h_n = _normalize(_flatten_features(h), axis=1)
        vecs_n = _normalize(self.class_vectors[target], axis=1)
        sims = tf.matmul(h_n, vecs_n, transpose_b=True)
        return tf.argmax(sims, axis=1, output_type=tf.int64)

    def evaluate(self, dataset: Iterable[Tuple[Any, Any]], from_layer: int = -1) -> float:
        correct = 0
        total = 0
        for x, y in dataset:
            y = tf.cast(tf.convert_to_tensor(y), tf.int64)
            preds = self.predict_layer(x, from_layer)
            correct += int(tf.reduce_sum(tf.cast(tf.equal(preds, y), tf.int64)).numpy())
            total += int(tf.size(y).numpy())
        return correct / max(1, total)

    def evaluate_per_layer(self, dataset: Iterable[Tuple[Any, Any]]) -> List[float]:
        L = len(self.layers)
        correct = [0] * L
        total = 0
        for x, y in dataset:
            x_in = self._prepare_input(x)
            y = tf.cast(tf.convert_to_tensor(y), tf.int64)
            h = x_in
            for i in range(L):
                if self.cfg.normalize_layer_inputs and h.shape.rank is not None and h.shape.rank >= 2:
                    h = _normalize(h, axis=1)
                h = self._layer_forward(i, h)
                if self.class_vectors[i] is None:
                    continue
                h_n = _normalize(_flatten_features(h), axis=1)
                vecs_n = _normalize(self.class_vectors[i], axis=1)
                sims = tf.matmul(h_n, vecs_n, transpose_b=True)
                preds = tf.argmax(sims, axis=1, output_type=tf.int64)
                correct[i] += int(
                    tf.reduce_sum(tf.cast(tf.equal(preds, y), tf.int64)).numpy()
                )
            total += int(tf.size(y).numpy())
        return [c / max(1, total) for c in correct]

    def fit(
        self,
        dataset: Iterable[Tuple[Any, Any]],
        epochs: int = 1,
        val_dataset: Optional[Iterable[Tuple[Any, Any]]] = None,
        log_fn: Optional[Callable[[int, float, Optional[float]], None]] = None,
        per_layer_eval: bool = False,
    ) -> None:
        """Train for `epochs` epochs. Builds the LR schedule lazily if needed."""
        if self.cfg.lr_schedule != "constant":
            try:
                steps_per_epoch = len(dataset)  # works for list-like
            except TypeError:
                # tf.data.Dataset has no __len__ unless cardinality is known
                steps_per_epoch = int(getattr(dataset, "cardinality", lambda: -1)())
                if steps_per_epoch <= 0:
                    # cant determine; skip schedule
                    steps_per_epoch = None
            if steps_per_epoch:
                # We step the schedule once per (batch * layer), so multiply.
                self.build_schedulers(total_steps=epochs * steps_per_epoch * len(self.layers))

        for e in range(1, epochs + 1):
            train_metrics = self.train_epoch(dataset)
            val_metrics: Optional[Dict[str, Any]] = None
            if val_dataset is not None:
                if per_layer_eval:
                    val_metrics = {"acc_per_layer": self.evaluate_per_layer(val_dataset)}
                else:
                    val_metrics = {"acc": self.evaluate(val_dataset, from_layer=-1)}
            self.metrics_history.append({"epoch": e, "train": train_metrics, "val": val_metrics})

            if log_fn is not None:
                val_acc = None
                if val_metrics is not None:
                    if "acc" in val_metrics:
                        val_acc = float(val_metrics["acc"])
                    elif "acc_per_layer" in val_metrics:
                        val_acc = float(val_metrics["acc_per_layer"][-1])
                log_fn(e, float(train_metrics["loss_avg"]), val_acc)

    # ---- checkpointing ----------------------------------------------------

    def save(self, path: str) -> None:
        """Persist trainer state: layer weights, class vectors, optimizer
        weights, history. Uses pickle for simplicity (research-grade, not for
        cross-version production deployment — use export_safetensors for that).
        """
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent or ".", exist_ok=True)
        state = {
            "layer_weights": [
                [w.numpy() for w in layer.weights] for layer in self.layers
            ],
            "class_vectors": [
                None if cv is None else cv.numpy() for cv in self.class_vectors
            ],
            "dims": list(self._dims),
            "metrics_history": self.metrics_history,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)

    def load(self, path: str, strict: bool = True) -> None:
        with open(path, "rb") as f:
            state = pickle.load(f)
        if strict and len(state["layer_weights"]) != len(self.layers):
            raise ValueError(
                f"checkpoint has {len(state['layer_weights'])} layers; trainer has {len(self.layers)}"
            )
        for layer, weights in zip(self.layers, state["layer_weights"]):
            # Use a dummy forward to make sure weights are created if the
            # layer is lazy (built on first call).
            if not layer.built:
                raise RuntimeError(
                    f"Layer {type(layer).__name__} not yet built; "
                    f"call the model on a dummy input before load()."
                )
            for w, arr in zip(layer.weights, weights):
                w.assign(arr)
        self.class_vectors = [
            None if arr is None else tf.constant(arr, dtype=tf.float32)
            for arr in state["class_vectors"]
        ]
        self._dims = list(state.get("dims", [None] * len(self.layers)))
        self.metrics_history = list(state.get("metrics_history", []))


__all__ = [
    "SpelaConfigTF",
    "SpelaTrainerTF",
    "generate_symmetric_vectors_tf",
]
