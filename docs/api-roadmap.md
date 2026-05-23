# API roadmap: making SPELA amenable to real applications

The current `SpelaTrainer` is a clean reference implementation. To take it from "research code" to "drop-in for production deployment scenarios," several API additions would carry their weight. This document maps each application from `README.md` / discussion to the specific API gaps it surfaces and proposes a concrete change.

The proposals are ordered roughly by leverage — the early ones unlock multiple use cases each.

---

## A. Streaming primitives — used by every online use case

Today: training requires a `DataLoader` (or any iterable that yields fixed-shape `(x, y)` batches). For a serving loop adapting one example at a time, you have to manually `torch.stack` two single-example tensors and wrap them in `[(xs, ys)]`. The online-personalization demo did exactly this.

**Proposal:** add a `Trainer.observe(x, y)` method that takes a single example *or* a mini-batch and returns the per-layer loss(es). Internally it handles batch promotion, accumulation, and the periodic `opt.step()`.

```python
class SpelaTrainer:
    def observe(self, x: Tensor, y: Tensor | int) -> Optional[Dict[str, float]]:
        """Online single-example or single-batch update.

        Accumulates into an internal buffer of size `cfg.online_buffer_size`,
        runs train_epoch on it when full, returns the per-layer metrics on
        that step (None otherwise).
        """
```

Bonus surface: `Trainer.flush()` to force a step on a partial buffer (e.g., when serving shuts down).

**Config additions:**
- `online_buffer_size: int = 8` — examples per gradient step in `.observe()` mode
- `online_flush_every: int | None = None` — auto-flush after N observations regardless of buffer fill (for stragglers)

**Unlocks:** keyboard / wake-word / wearable / camera-trap / industrial QA — every online scenario.

---

## B. Per-layer training control — "freeze backbone, adapt head"

Today: you freeze layers by setting `requires_grad=False` on their params manually, and the trainer's recent fix makes `train_epoch` skip the backward/step for those layers. It works but it's implicit.

**Proposal:** `Trainer.set_layer_trainable(idx_or_slice, trainable: bool)` plus a `Trainer.freeze_backbone()` / `Trainer.unfreeze_all()` pair. Cleaner intent, no fiddling with parameter flags.

```python
trainer.freeze_backbone()       # freezes all but the last layer
trainer.set_layer_trainable(0, False)   # explicit per-index
```

**Adjacent: per-layer LR multipliers and update cadence.** Even if a layer is trainable, you may want it to learn at 1/10 the rate of the head, or only step every K observations:

```python
cfg.lr_multipliers = [0.1, 0.5, 1.0]    # per layer
cfg.update_cadences = [10, 5, 1]         # train layer i every cadences[i] observations
```

The first lets the backbone drift slowly, the head fast. The second is even more aggressive: the backbone only gets gradient steps on every 10th observation.

**Unlocks:** keyboard / wearable / industrial QA (slow backbone drift, fast head adapt) / LLM finetune (LoRA-style behavior without backprop).

---

## C. Confidence gating — "only train when sure"

Today: every call to `train_epoch` blindly trusts the labels.

**Real-world labels are noisy or partial.** Two situations come up constantly:

1. **Pseudo-labeling at the edge** — no human label, so you use the model's own prediction as the label. Trustworthy only when the model is confident.
2. **User-confirmed labels** — the user provides a label only when corrected (e.g., a misclassification UI). You should only train on examples where you have a real label.

**Proposal:** `Trainer.observe()` accepts `label=None` to indicate "no ground truth" and:

```python
class SpelaTrainer:
    def observe(self, x, y=None, *, min_confidence: float | None = None):
        """If y is None and self-distillation is enabled, use predict_layer(x)
        as a pseudo-label, but only when top-1 cosine similarity exceeds
        min_confidence.
        """
```

**Config additions:**
- `self_distill: bool = False` — when True and `y is None`, use predict_layer's result as the pseudo-label
- `confidence_threshold: float = 0.7` — minimum target-cosine for a pseudo-label to be used; below this, skip the update

**Unlocks:** wake-word / wearable (intermittent labels) / camera-trap (rare confirmed sightings).

---

## D. Catastrophic-forgetting guards — "don't drift too far from the baseline"

The MNIST personalization demo showed adapt-all overshooting (91% vs head-only's 93%). On a longer stream with non-stationary noise, you'd see worse: the adapted model can forget its pretrained capabilities.

Backprop research has good answers (EWC, MAS, replay buffers). SPELA's fixed-prior structure already helps, but we can do better cheaply.

**Proposal 1: anchor regularization.** Store a snapshot of the pretrained weights `W_0`. Add an L2 penalty `λ * ||W - W_0||²` to each layer's local loss. This is essentially L2-SP (started from pretrained).

```python
cfg.anchor_to_init: bool = False    # snapshot params at construction time
cfg.anchor_lambda: float = 0.0      # strength of the L2 anchor; 1e-3 ~ 1e-2 typical
```

**Proposal 2: rollback on drift detection.** Track a sliding-window accuracy metric. If it drops more than X pp below baseline for N consecutive windows, restore from the last known-good checkpoint.

```python
class DriftMonitor:
    def __init__(self, trainer, baseline_acc, window=200, tolerance_pp=5.0): ...
    def observe(self, was_correct: bool) -> Optional[str]:  # "rollback" | "ok"
        ...
```

This is an *external* helper class that drives `trainer.save()` and `trainer.load()` — keeps the trainer itself simple.

**Proposal 3: shadow-model double-buffer.** Hold two trainer copies: `live` (serves traffic) and `shadow` (trains aggressively). Periodically validate `shadow` on a held-out canary set; promote to `live` only if metrics improve. Atomic pointer swap.

**Unlocks:** industrial QA / wearable / wake-word — all long-running production deployments where bad adaptation can break the system.

---

## E. Hot model swap — "promote shadow to live atomically"

Once you have a shadow-model pattern, you need a way to swap weights without tearing in flight requests.

**Proposal:** `SpelaTrainer.swap_weights_from(other: SpelaTrainer, layers: Sequence[int] | None = None)` that does a `torch.no_grad()` in-place copy of the chosen layers. Cheap, holds a lock for one matmul-worth of time.

```python
shadow.train_for(1000)               # update aggressively offline-ish
if canary_acc(shadow) > canary_acc(live):
    live.swap_weights_from(shadow)   # atomic promotion
```

**Unlocks:** any high-availability serving scenario.

---

## F. Self-supervised local losses — break the "must be classification" constraint

The biggest structural limit on SPELA's applicability is that it only works for tasks with discrete class anchors. Modern ML lives largely outside that — self-supervised pretraining, contrastive learning, regression, generative.

**Proposal:** abstract `_local_loss` into a plug-in interface. The current cosine / cosface implementations stay; new ones get added.

```python
class LocalLoss(Protocol):
    def __call__(self, h: Tensor, *, layer_idx: int, **ctx) -> Tensor: ...

# Built-in implementations
class CosineToTarget: ...               # current default
class CosFace(margin=0.0, scale=30.0): ...  # current "cosface"
class SimSiamLocal(target_proj_dim=64): ... # SSL: predict its own future activation
class BarlowTwinsLocal: ...             # SSL: feature-decorrelation per layer
class HuberToTarget: ...                # regression
```

`cfg.loss_type: str` becomes `cfg.loss_fn: LocalLoss | str` accepting either a key for the built-ins or a callable.

**Unlocks:** SSL pretraining (next-frame video, next-token text), regression tasks (signal denoising, sensor calibration), generative-ish use cases.

This is the largest single piece of work in the roadmap but it determines whether SPELA stays a classification-only curiosity or becomes a generic local-learning toolkit.

---

## G. Sparse / quantized updates — "for real edge deployment"

The motivating story for SPELA is edge devices with tight memory. Today's trainer keeps fp32 (or fp16) optimizer state per layer. For a phone, fp32 Adam states (2 momentums per param) double the model footprint.

**Proposal 1: 8-bit AdamW.** Optional `cfg.optimizer = "adamw_8bit"` backed by `bitsandbytes` (or a simple in-house implementation; the math is straightforward).

**Proposal 2: SGD with no momentum** as the smallest possible per-layer optimizer (one param tensor, no state). Already supported via `optimizer="sgd", momentum=0` — just document it as the edge-favored choice.

**Proposal 3: structured sparsity in updates.** Only update top-k% of parameter values per step. Saves write bandwidth on flash/eMMC and reduces NVRAM wear on edge devices that persist weights.

**Unlocks:** real on-device deployment to phones / wearables / IoT.

---

## H. Persistence and migration — "save once, load anywhere"

Today: `trainer.save() / load()` uses `torch.save`, which embeds Python-pickled state. Fine for research, hostile for production.

**Proposal:** an export-to-portable-format method:

```python
trainer.export_safetensors("model.safetensors")   # weights only, portable
trainer.export_onnx("model.onnx", example_input)  # for inference-side deployment
trainer.export_state_dict_json("state.json")      # cfg + class vectors (for offline analysis)
```

For load, `from_safetensors` reconstructs weights into an already-constructed `SpelaTrainer` skeleton.

**Unlocks:** mobile deployment (CoreML / TensorFlow Lite conversion paths), reproducibility audits, model registry integration.

---

## I. Telemetry hooks — "I need to know if it's working in prod"

Today: `trainer.metrics_history` only updates inside `fit()`. The online demo had to recompute things outside.

**Proposal:** `Trainer.add_observer(callback)` that fires on every `observe()` step with a dict of `{loss_per_layer, lr_per_layer, layer_grad_norms, time_ms}`. Users wire this to Prometheus / OpenTelemetry / logs.

```python
trainer.add_observer(lambda metrics: prometheus.gauge("spela_loss_l0").set(metrics["loss_per_layer"][0]))
```

**Unlocks:** any production deployment (monitoring is non-negotiable).

---

## J. Multi-modal / dictionary class vectors — "classes change at runtime"

For wake-word personalization or speaker recognition, the set of classes itself evolves: a new user enrolls. Today's API requires `num_classes` at construction.

**Proposal:** `Trainer.add_class(name: str, init: Literal["farthest", "orthogonal", "random"] = "farthest")` that adds a new class vector to every layer's prior set, chosen to maximize the minimum cosine distance to existing classes. Returns the new class index.

```python
new_idx = trainer.add_class()   # user enrolls a new wake-word
trainer.observe(x_new, label=new_idx)
```

**Unlocks:** speaker enrollment, dynamic taxonomies, few-shot custom classification.

---

# Application → API map summary

| Scenario | Most-needed APIs (from above) |
|---|---|
| Wake-word / speaker personalization | A (observe), B (freeze backbone), J (add_class), G (8-bit) |
| Predictive text / autocomplete | A, B, F (SSL local loss for next-token), I (telemetry) |
| Wearable health monitor | A, B, C (confidence gating), D (rollback), G (sparse) |
| Industrial defect QA | A, C, D (drift monitor), E (hot swap), I |
| Camera-trap wildlife | A, C, J (new species), D (rollback) |
| Recommendation re-ranker | A, F (ranking loss), I |
| LLM online finetune | A, B (head-only LoRA-style), F (next-token SSL local loss) |
| On-device training generally | A, G (memory), H (export portable) |

---

# Suggested first cut

If we were to land a v0.2 with the highest-leverage subset:

1. **A** — `observe()` + buffering. Foundation for everything else.
2. **B** — `freeze_backbone()` / `set_layer_trainable()` / `lr_multipliers`. Already works under the hood; just clean the API.
3. **C** — confidence gating with self-distillation. Small change, big real-world unlock.
4. **D** — anchor regularization (one config flag + one line in `_local_loss`). Drift monitor as a separate utility class.
5. **F** — refactor `_local_loss` to be pluggable. Lays groundwork for non-classification tasks.

(E, G, H, I, J can come later as needed; none of them are blockers for the first deployable use cases.)
