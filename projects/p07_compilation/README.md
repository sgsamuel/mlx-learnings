# P07 — Compilation

[Curriculum home](../../README.md) · [MLX documentation](https://ml-explore.github.io/mlx/build/html/) · [MLX source](https://github.com/ml-explore/mlx)

**Prerequisites:** [P03 — Function transformations](../p03_function_transforms/README.md), [P04 — Lazy execution](../p04_lazy_execution/README.md)

**Build target:** A compilation and specialization experiment suite.

**Capstone relevance:** C1, C2, C4; supports C3.

> Read the theory, run the small API probes, then build the target yourself. The snippets are demonstrations, not the solution. Create your own files; none are supplied.

## 1. Mental model

MLX `compile` transforms an MLX computation function, optimizing supported graph regions and generating execution code. It is not a general compiler for arbitrary Python control flow. Specialization, tracing, optimization and backend compilation can contribute to first-call costs. Fusion can reduce dispatches and intermediate memory traffic, but not every operation fuses. Shape changes may trigger additional work; shapeless compilation has constraints.

## 2. Read upstream

- [Compilation guide](https://ml-explore.github.io/mlx/build/html/usage/compile.html) — purity, state, shapeless behavior and compiled training.
- [`mx.compile`](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.compile.html) — arguments and state contract.
- [Core source](https://github.com/ml-explore/mlx/tree/main/mlx) — search `compile`, graph simplification, fusion and cache keys.
- [Metal backend](https://github.com/ml-explore/mlx/tree/main/mlx/backend/metal) — locate compiled operation code generation and dispatch.

## 3. API probes

```python
import mlx.core as mx

def expression(x):
    return mx.tanh(x * 0.5 + 1.0)

compiled = mx.compile(expression)
x = mx.ones((1024, 1024))
mx.eval(x)
mx.eval(compiled(x))
mx.eval(compiled(x))
```

Run the same function uncompiled and compare values. The first call can include compilation, but a persistent backend cache may make a fresh process less than fully cold. Try `mx.compile(expression, shapeless=True)` on compatible shape changes.

## 4. Build it yourself

1. Build a runner for uncompiled, shape-specialized and shapeless functions, with distinct first-call and warmed latency.
2. Create expressions containing elementwise chains, reductions, matmul and mixed patterns. Validate compiled output against the uncompiled path and P02 tolerances.
3. Drive a fixed-shape workload, alternating shapes, changing dtype and changing function instances. Keep inputs prepared outside measured regions.
4. Test a deliberately stateful function separately. Use documented compile inputs/outputs or a pure function with explicit state; explain how a Python side effect can differ from an array dependency.
5. Optional: compare gradient of compiled and compiled gradient functions on a simple objective.

## 5. Experiments

| ID | Vary | Measure |
|---|---|---|
| E01 | elementwise chain depth | warmed latency, peak allocation |
| E02 | fixed vs alternating shapes | first-call and per-shape times |
| E03 | shapeless vs default compilation | correctness and latency distribution |
| E04 | matmul + activation vs elementwise-only | speedup and trace evidence for fusion |

Compute a break-even iteration count only when warmed execution is faster; use incremental first-call cost divided by per-iteration savings as an estimate. Do not infer an exact number of fused kernels solely from timing.

## 6. Acceptance tests

- [ ] Compilation preserves results for every supported shape/dtype in the suite.
- [ ] First-call and warmed execution are reported separately.
- [ ] At least one non-beneficial case is investigated rather than omitted.
- [ ] State handling and shapeless limitations are documented.

**Carry forward:** baseline and graph optimization evidence for C2, compiled decode for C1 and comparison paths for C4.

## Finish and reflect

Save your own implementation, tests, raw results and a short findings note in this directory. Record hardware, MLX version, dtype, shapes, device, warmups, repetitions and synchronization method. Use the [root measurement protocol](../../README.md#measurement-protocol). Explain one surprising result and one limitation before moving on.
