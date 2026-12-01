# P09 — Training systems

[Curriculum home](../../README.md) · [MLX documentation](https://ml-explore.github.io/mlx/build/html/) · [MLX source](https://github.com/ml-explore/mlx)

**Prerequisites:** [P03 — Function transformations](../p03_function_transforms/README.md), [P05 — Unified memory](../p05_unified_memory/README.md), [P07 — Compilation](../p07_compilation/README.md)

**Build target:** A reproducible small-model training and checkpointing loop.

**Capstone relevance:** Supports C1, C2, C4.

> Read the theory, run the small API probes, then build the target yourself. The snippets are demonstrations, not the solution. Create your own files; none are supplied.

## 1. Mental model

Training repeats a forward pass, scalar loss, differentiation and parameter update. Model parameters, gradients, optimizer state and activations have different lifetimes. Adam-like optimizers typically maintain additional moments; gradient accumulation reduces microbatch activation requirements but does not eliminate parameter or optimizer memory. Checkpointing activations trades computation for memory, whereas saving a training checkpoint persists state across program restarts. MLX's lazy state updates require careful evaluation boundaries.

## 2. Read upstream

- [Neural networks](https://ml-explore.github.io/mlx/build/html/python/nn.html), [Module](https://ml-explore.github.io/mlx/build/html/python/nn/module.html), [optimizers](https://ml-explore.github.io/mlx/build/html/python/optimizers.html).
- [MLP example](https://ml-explore.github.io/mlx/build/html/examples/mlp.html) — read after attempting your own training loop.
- [Compilation](https://ml-explore.github.io/mlx/build/html/usage/compile.html) — explicit mutable state in compiled training.
- [Saving/loading](https://ml-explore.github.io/mlx/build/html/usage/saving_and_loading.html) and [module checkpoint transform](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.nn.utils.checkpoint.html).
- [MLX examples](https://github.com/ml-explore/mlx-examples) — examine training scripts and evaluation boundaries.

## 3. API probes

```python
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

layer = nn.Linear(4, 2)
x = mx.ones((8, 4))
logits = layer(x)
print(logits.shape)
print(layer.parameters().keys())
optimizer = optim.Adam(learning_rate=1e-3)
```

A model-level derivative is created with `nn.value_and_grad(model, loss_fn)`. The optimizer accepts a model and its gradient tree. Read the state contract rather than copying a full training loop. Cross entropy expects logits and appropriate target indices; do not apply softmax first.

## 4. Build it yourself

1. Generate a seeded, linearly separable synthetic classification dataset; split train/validation before tuning. Start with a linear classifier, then a small two-layer MLP.
2. Write a scalar loss, train step and evaluation loop using `nn.value_and_grad` and MLX optimizers. Verify one update manually on a tiny example. Set training/evaluation mode explicitly.
3. Implement sample-weighted gradient accumulation over microbatches. Test equivalence to a full batch with SGD, fixed parameters and no stochastic layers; update once per effective batch.
4. Save parameters, optimizer state, step, and enough random/data-order state to resume a deterministic run. Document the limits of exact reproducibility across devices and versions.
5. Compare eager Python orchestration and compiled training with all mutated state accounted for. Evaluate loss, model state and optimizer state at appropriate boundaries.
6. Optional: use a small real dataset (MNIST) once the synthetic tests pass; compare activation checkpointing on a deeper network.

## 5. Experiments

| ID | Vary | Measure |
|---|---|---|
| E01 | SGD vs Adam; learning rate | training/validation loss and optimizer bytes |
| E02 | full batch vs microbatches | gradient equivalence, peak memory, examples/s |
| E03 | uncompiled vs compiled step | first-call cost and warm step time |
| E04 | uninterrupted vs save/reload | next-step loss and parameter equivalence |
| E05 | optional checkpointing, depth | recomputation time vs peak memory |

## 6. Acceptance tests

- [ ] Tiny synthetic problem learns above a trivial baseline and loss decreases.
- [ ] A deterministic microbatch update matches its full-batch reference within tolerance.
- [ ] Checkpoint restore reproduces the next deterministic update.
- [ ] Benchmarks evaluate all updated state; no hidden graph accumulation.
- [ ] Report memory costs by component where measurable, estimates otherwise.

**Carry forward:** model fixture, training/evaluation utilities, checkpoint and transform knowledge for P10/P11; useful workload for C2/C4.

## Finish and reflect

Save your own implementation, tests, raw results and a short findings note in this directory. Record hardware, MLX version, dtype, shapes, device, warmups, repetitions and synchronization method. Use the [root measurement protocol](../../README.md#measurement-protocol). Explain one surprising result and one limitation before moving on.
