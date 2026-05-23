spela-training

Lightweight PyTorch implementation of SPELA(O) — Solo Pass Embedded Learning Algorithm — that trains neural networks with local, per-layer losses in a single forward sweep (no global backprop). Each layer is trained by minimizing a cosine-similarity loss against fixed, per-layer class embeddings ("symmetric vectors") on the unit sphere; the next layer's input is detached, so the entire pass is forward-only.

What is here
- `src/spela_train.py`: `SpelaTrainer`, `SpelaConfig`, utilities — PyTorch reference implementation.
- `src/spela_train_tf.py`: `SpelaTrainerTF`, `SpelaConfigTF` — TensorFlow/Keras 3 port mirroring the PyTorch API.
- `examples/mnist.py`: end-to-end MNIST demo (PyTorch).
- `examples/mnist_tf.py`: same demo, TF port.
- `examples/mnist_backprop.py`: modern-recipe backprop baseline (AdamW + cosine LR + label smoothing).
- `examples/online_personalization.py`: SPELA adapting to a drifting MNIST stream in real time — frozen vs adapt-head vs adapt-all comparison.
- `tests/test_spela.py`: PyTorch trainer tests (14).
- `tests/test_spela_tf.py`: TF trainer tests (6).
- `docs/api-roadmap.md`: concrete API proposals for production use cases.
- `docs/spela-paper.txt`: text version of the paper for reference.
- `docs/2402.09769v2.pdf`: original PDF.

Requirements
- Python 3.9+
- PyTorch 2.1+

Install

```
python -m venv .venv
source .venv/bin/activate
pip install -e .                # core library
pip install -e ".[vision]"      # adds torchvision for the MNIST example
pip install -e ".[dev]"         # adds pytest + ruff
```

Once installed, `from spela_train import SpelaTrainer, SpelaConfig` from anywhere.

Quick start (MLP)

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from spela_train import SpelaTrainer, SpelaConfig

fc1 = nn.Linear(784, 1024)
fc2 = nn.Linear(1024, 10)
layers = [fc1, fc2]
activations = [nn.ReLU(), nn.Identity()]

cfg = SpelaConfig(num_classes=10, lr=1e-2, seed=0)
trainer = SpelaTrainer(nn.Sequential(*layers), layers, activations, cfg)

# train_loader yields (x, y); x is (B, 1, 28, 28) — auto-flattened for Linear layers.
trainer.fit(train_loader, epochs=10, val_loader=test_loader, per_layer_eval=True)

# Inspect per-layer metrics
for h in trainer.metrics_history:
    print(h["epoch"], h["train"]["loss_per_layer"], h["val"]["acc_per_layer"])

# Inference from any layer (early-exit)
acc_final  = trainer.evaluate(test_loader, from_layer=-1)
acc_hidden = trainer.evaluate(test_loader, from_layer=0)
```

CNN blocks

Each block's output must reduce to a per-sample feature vector (B, D). The common pattern is global average pooling + flatten inside the block. Embedding dimensions are inferred lazily from each block's actual output, so blocks may have different output dims.

```python
import torch.nn as nn
from spela_train import SpelaTrainer, SpelaConfig

block1 = nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1),
    nn.BatchNorm2d(32),
    nn.ReLU(inplace=True),
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),                          # -> (B, 32)
)
block2 = nn.Sequential(nn.Linear(32, 64), nn.ReLU(inplace=True))  # -> (B, 64)
head   = nn.Linear(64, 10)                                        # -> (B, 10)

layers = [block1, block2, head]
activations = [None, None, nn.Identity()]
cfg = SpelaConfig(num_classes=10, lr=5e-3, seed=0)
trainer = SpelaTrainer(nn.Sequential(), layers, activations, cfg)
```

How it works (brief)
- For each layer, the trainer computes the layer's activation `h` and minimizes `-cosine(h, class_vector[y])` locally.
- Class vectors live on the unit sphere and are fixed. Two generation methods are provided:
  - `random`: unit-normalized Gaussian samples.
  - `farthest` (default): greedy farthest-point selection on the sphere for better separation.
- Each layer has its own optimizer (per-layer SGD) and is updated immediately after its local loss is computed. The activation passed to the next layer is detached — single forward pass, no backprop chain.
- Embeddings are sized lazily, per layer, from the actual activation dim on the first batch. This makes CNN stacks work correctly even when intermediate dimensions change.

Configuration highlights

Modernized recipe (defaults):
- `optimizer="adamw"`, `lr=1e-3`, `weight_decay=1e-4` — replaces the paper's pure SGD; closes most of the gap to backprop. Set `optimizer="sgd"` (with `lr=1e-2`, `momentum=0.9`) for paper-exact behavior.
- `lr_schedule="cosine"`, `warmup_frac=0.05` — linear warmup → cosine decay. Built lazily inside `fit()`. If you call `train_epoch()` directly, call `trainer.build_schedulers(total_steps)` first.
- `loss_type="cosface"`, `cosine_scale=30.0`, `cosine_margin=0.0` — cross-entropy over cosines to **all** class vectors, with optional additive margin. Implicitly pushes activations away from non-target embeddings rather than just toward the target. Set `loss_type="cosine"` for paper-exact behavior.

Other knobs:
- `num_classes`: required.
- `device`, `dtype`: target device/dtype.
- `auto_flatten=True`: flatten non-vector outputs to `(B, D)`. For CNNs, prefer global pooling + flatten inside the block.
- `normalize_layer_inputs=True`: L2-normalize every layer's input per Algorithm 1 of the paper.
- `amp`: enable mixed precision (CUDA / ROCm). Set `amp_dtype` to `torch.float16` or `torch.bfloat16`.
- `grad_clip_norm`: optional per-layer gradient clipping.
- `embeddings_method`: `"farthest"` (default) or `"random"`.
- `seed`: makes the class-vector init deterministic.

Paper-exact override:
```python
cfg = SpelaConfig(
    num_classes=10,
    optimizer="sgd", lr=1e-2, momentum=0.0,
    lr_schedule="constant",
    loss_type="cosine",
)
```

Per-layer metrics and early-exit
SPELA can classify from any layer's activation, so per-layer accuracy is a first-class output:

```python
loss = trainer.train_epoch(train_loader)
print(loss["loss_per_layer"])

accs = trainer.evaluate_per_layer(test_loader)
print({i: a for i, a in enumerate(accs)})
```

Checkpointing

```python
trainer.save("ckpt.pt")
# ... later, in a new process:
trainer2 = SpelaTrainer(...)   # same topology
trainer2.load("ckpt.pt")
```

Run the example

```
pip install -e ".[vision]"
python examples/mnist.py --epochs 10
```

Run the tests

```
pip install -e ".[dev]"
pytest tests/test_spela.py        # PyTorch suite
pytest tests/test_spela_tf.py     # TF suite — requires `pip install tensorflow`
```

The TF and PyTorch test files must be run in *separate* pytest invocations.
Loading both numpy + torch + tensorflow extension modules in one Python
process causes a benign segfault at interpreter shutdown — all tests pass
correctly, but the combined exit code is non-zero.

Online adaptation demo

```
./examples/online_personalization.py --pretrain-epochs 3 --n-stream 5000
```

Pretrains on clean MNIST, then streams 5000 distorted (shifted + rotated)
examples through three model copies — frozen, head-only adaptation, and
full adaptation. Reports rolling accuracy and per-example latency. Shows
SPELA's "out of phase" inference + training pattern in action.

TF port

```
pip install tensorflow
./examples/mnist_tf.py --epochs 10
```

Mirrors the PyTorch demo. Same recipe, same algorithm, same config knobs.

Citation
- Aditya Somasundaram, Pushkal Mishra, Ayon Borthakur. "Learning Using a Single Forward Pass." arXiv:2402.09769. <https://arxiv.org/abs/2402.09769>

License: MIT. For research and educational purposes.
