# P03 — Function transformations

[Curriculum home](../../README.md) · [MLX documentation](https://ml-explore.github.io/mlx/build/html/) · [MLX source](https://github.com/ml-explore/mlx)

**Prerequisites:** [P01 — Tensor representation](../p01_tensor_representation/README.md), [P02 — Numerical computation](../p02_numerical_computation/README.md)

**Build target:** A transformation correctness laboratory.

**Capstone relevance:** C2, C4; supports C1.

> Read the theory, run the small API probes, then build the target yourself. The snippets are demonstrations, not the solution. Create your own files; none are supplied.

## 1. Mental model

MLX differentiates functions rather than relying on a mutable `backward()` workflow. A scalar loss maps parameters to a value; reverse-mode autodiff propagates cotangents to compute its gradient. `vmap` transforms a function to operate over batch axes. `checkpoint` trades retained forward intermediates for recomputation during differentiation. A transformed function can itself be transformed, subject to supported primitives and purity/state rules.

## 2. Read upstream

- [Function transforms](https://ml-explore.github.io/mlx/build/html/usage/function_transforms.html) and [transform API](https://ml-explore.github.io/mlx/build/html/python/transforms.html) — grad, value_and_grad, vmap, checkpoint, jvp, vjp.
- [Neural networks](https://ml-explore.github.io/mlx/build/html/python/nn.html) — module-specific differentiation and parameter trees.
- [Core source](https://github.com/ml-explore/mlx/tree/main/mlx) — search `vjp`, `jvp`, `vmap` and primitive derivative definitions. Follow a multiplication derivative to its primitive.

## 3. API probes

```python
import mlx.core as mx

f = lambda x: mx.sum(x * x)
x = mx.array([1.0, 2.0, -3.0])
value, gradient = mx.value_and_grad(f)(x)
print(value, gradient)
print(mx.vmap(f)(mx.ones((4, 3))))
```

Predict the gradient analytically. Change the batch axis and inspect the result. Try `mx.grad(mx.grad(...))` on a scalar-input, scalar-output function.

## 4. Build it yourself

1. Create a gradient checker using central finite differences on small FP32 inputs. Use an epsilon sweep and a float64 NumPy reference for selected functions.
2. Validate linear, quadratic, sigmoid-like and matmul-based scalar objectives using analytic gradients or independent derivatives.
3. Compare a Python loop over examples, explicit vectorized math and `vmap`; test different batch axes and compare results.
4. Build a deep pure function with repeated layers. Compare gradients with and without checkpointing; do not assume a fixed memory saving.
5. Optional: investigate JVP/VJP duality using the identity `<Jv,u> = <v,Jᵀu>`.

## 5. Experiments

| ID | Vary | Measure |
|---|---|---|
| E01 | finite-difference epsilon 1e-1 to 1e-5 | gradient error curve |
| E02 | batch 1, 8, 64, 256 | loop vs vmap vs vectorized time |
| E03 | depth and activation size | checkpoint peak memory and backward latency |
| E04 | grad then vmap vs vmap then aggregate loss | per-example vs aggregated gradient semantics |

If memory counters are unfamiliar, use the P05 APIs as a preview, then revisit E03 after P05. Evaluate all result leaves, not just the loss.

## 6. Acceptance tests

- [ ] Analytic and transformed gradients agree on known functions.
- [ ] Finite differences identify at least one deliberately incorrect derivative.
- [ ] Vectorized outputs match independent per-example outputs.
- [ ] Checkpointed gradients match ordinary gradients; report time and memory separately.

**Carry forward:** gradient checks for custom kernels and training; a mental model of transformations for C2.

## Finish and reflect

Save your own implementation, tests, raw results and a short findings note in this directory. Record hardware, MLX version, dtype, shapes, device, warmups, repetitions and synchronization method. Use the [root measurement protocol](../../README.md#measurement-protocol). Explain one surprising result and one limitation before moving on.
