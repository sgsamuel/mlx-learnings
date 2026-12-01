# P04 — Lazy execution

[Curriculum home](../../README.md) · [MLX documentation](https://ml-explore.github.io/mlx/build/html/) · [MLX source](https://github.com/ml-explore/mlx)

**Prerequisites:** [P01 — Tensor representation](../p01_tensor_representation/README.md)

**Build target:** An evaluation-aware timing and graph-lifetime laboratory.

**Capstone relevance:** C1, C2, C3, C4.

> Read the theory, run the small API probes, then build the target yourself. The snippets are demonstrations, not the solution. Create your own files; none are supplied.

## 1. Mental model

MLX builds computations lazily. Constructing an output expression can create graph nodes without performing the numerical work. Evaluation requests materialize demanded results, and reading a scalar on the host can impose a synchronization boundary. Graphs and references have lifetimes: repeatedly appending unevaluated expressions can increase pending work. Compiling, scheduling and completing a graph are distinct events.

## 2. Read upstream

- [Lazy evaluation](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html) — explicit and implicit evaluation.
- [Transforms](https://ml-explore.github.io/mlx/build/html/python/transforms.html) — eval and async_eval.
- [Devices and streams](https://ml-explore.github.io/mlx/build/html/python/devices_and_streams.html) — synchronize.
- [Core source](https://github.com/ml-explore/mlx/tree/main/mlx) — search `eval`, `async_eval` and scheduler traversal; locate Python bindings in the repository.

## 3. API probes

```python
import mlx.core as mx
from time import perf_counter

x = mx.random.normal((512, 512))
mx.eval(x)
t0 = perf_counter()
y = x @ x
t1 = perf_counter()
mx.eval(y)
t2 = perf_counter()
print('construction:', t1 - t0, 'evaluation:', t2 - t1)
```

This is one illustrative observation, not a reliable benchmark. Re-evaluating the same `y` is not a second matmul. Create fresh outputs for independent trials. Try an expression ending in `.item()` on a scalar; compare to explicit evaluation.

## 4. Build it yourself

1. Design a benchmark utility that accepts a function producing fresh output arrays; evaluate input fixtures before trials.
2. Distinguish graph construction, evaluation, total wall time and async submission/completion. For async tests, await actual outputs before measuring completion.
3. Add warmups, repetitions, raw sample export and median/p95 reporting. Include an empty or identity baseline to expose measurement overhead.
4. Construct repeated state updates under evaluation intervals 1, 8, 64 and end-only. Verify the final result agrees across policies and record resource usage.
5. Investigate implicit evaluation through printing, NumPy conversion and scalar extraction. Avoid these inside measured regions except when deliberately testing them.

## 5. Experiments

| ID | Vary | Measure |
|---|---|---|
| E01 | identity, elementwise, matmul | construction vs evaluated time |
| E02 | cached result vs fresh result | elapsed time and correctness |
| E03 | evaluation interval | total time and peak memory (revisit P05) |
| E04 | async submit then independent host work | submission, completion and overlap |

## 6. Acceptance tests

- [ ] Benchmark repeats create fresh computation and evaluate every relevant output.
- [ ] Measurement records explicitly distinguish execution and host overhead.
- [ ] Equivalent evaluation policies produce equivalent final values.
- [ ] Report warm and first-call results separately, without claiming the first call is necessarily a cold Metal compiler cache.

**Carry forward:** the benchmarking utility becomes the foundation of all later performance experiments.

## Finish and reflect

Save your own implementation, tests, raw results and a short findings note in this directory. Record hardware, MLX version, dtype, shapes, device, warmups, repetitions and synchronization method. Use the [root measurement protocol](../../README.md#measurement-protocol). Explain one surprising result and one limitation before moving on.
