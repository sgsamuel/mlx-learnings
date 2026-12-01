# P05 — Unified memory

[Curriculum home](../../README.md) · [MLX documentation](https://ml-explore.github.io/mlx/build/html/) · [MLX source](https://github.com/ml-explore/mlx)

**Prerequisites:** [P04 — Lazy execution](../p04_lazy_execution/README.md)

**Build target:** A memory accounting and lifetime experiment suite.

**Capstone relevance:** C1, C2, C3, C4.

> Read the theory, run the small API probes, then build the target yourself. The snippets are demonstrations, not the solution. Create your own files; none are supplied.

## 1. Mental model

Apple Silicon CPU and GPU share physical memory; MLX arrays can be consumed by either without the explicit host-to-device transfer pattern typical of discrete GPUs. That does not remove synchronization, bandwidth limits, layout conversion or allocation overhead. Logical tensor size, MLX active allocations, allocator cache, peak allocation and OS memory pressure are different metrics. A reference kept by Python or an unevaluated dependency can extend a buffer's lifetime.

## 2. Read upstream

- [Unified memory](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html).
- [Active memory](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.get_active_memory.html), [peak memory](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.get_peak_memory.html), [cache memory](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.get_cache_memory.html) — read definitions, not just names.
- [Metal backend](https://github.com/ml-explore/mlx/tree/main/mlx/backend/metal) — find allocation and buffer reuse paths; search `allocator`, `cache` and `wired`.

## 3. API probes

```python
import mlx.core as mx

print('before:', mx.get_active_memory(), mx.get_cache_memory())
mx.reset_peak_memory()
x = mx.ones((1024, 1024), dtype=mx.float32)
mx.eval(x)
print('live:', x.nbytes, mx.get_active_memory(), mx.get_peak_memory())
del x
print('after deletion:', mx.get_active_memory(), mx.get_cache_memory())
```

Repeat in a fresh process, and then with an explicit `mx.clear_cache()` after work completes. Cached memory is not necessarily leaked memory. Other allocations may be included. Check the public memory API for your installed release before using limits.

## 4. Build it yourself

1. Build a snapshot utility recording active, cached, peak and logical bytes at labeled evaluation boundaries. Add optional OS-level observations using `vm_stat` or Activity Monitor.
2. Test single vs multiple live tensors, retained vs dropped references, lazy chains vs evaluated boundaries, and repeated fixed-shape allocation.
3. Implement an analytical estimator for a set of tensor shapes/dtypes. Compare it against measured peak usage; report unexplained differences rather than inventing an allocation decomposition.
4. Add a memory budget guard to your experiment runner. Start with small allocations (MiB-scale); stop on unexpected pressure, swap or allocation errors. Never deliberately exhaust system RAM.

## 5. Experiments

| ID | Vary | Measure |
|---|---|---|
| E01 | one/multiple live arrays | logical vs active bytes |
| E02 | release vs retain references | active and cached deltas |
| E03 | repeated fixed vs varying shape | peak/cache behavior and latency |
| E04 | chain depth and eval frequency | retained intermediates and peak usage |

Reset peak counters consistently and synchronize before snapshots. Measure baseline active bytes; peak is an allocator counter, not process RSS. Treat cache-clearing experiments separately from realistic warm runs.

## 6. Acceptance tests

- [ ] Distinguish live tensor estimates, allocator counters and OS pressure.
- [ ] Demonstrate a reproducible retention scenario without exhausting memory.
- [ ] Explain what your counters cannot prove about physical residency or fragmentation.
- [ ] Publish a conservative experiment budget and enforce it.

**Carry forward:** resource accounting for graph liveness, KV caches, model residency and autotuning.

## Finish and reflect

Save your own implementation, tests, raw results and a short findings note in this directory. Record hardware, MLX version, dtype, shapes, device, warmups, repetitions and synchronization method. Use the [root measurement protocol](../../README.md#measurement-protocol). Explain one surprising result and one limitation before moving on.
