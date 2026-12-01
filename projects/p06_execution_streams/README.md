# P06 — Execution streams

[Curriculum home](../../README.md) · [MLX documentation](https://ml-explore.github.io/mlx/build/html/) · [MLX source](https://github.com/ml-explore/mlx)

**Prerequisites:** [P04 — Lazy execution](../p04_lazy_execution/README.md), [P05 — Unified memory](../p05_unified_memory/README.md)

**Build target:** A CPU/GPU stream and concurrency benchmark.

**Capstone relevance:** C1, C2, C3, C4.

> Read the theory, run the small API probes, then build the target yourself. The snippets are demonstrations, not the solution. Create your own files; none are supplied.

## 1. Mental model

A device selects a processor; a stream represents an ordered sequence of operations on that device. Independent work may overlap, but dependencies and shared resources can serialize or slow it down. Multiple GPU streams do not imply multiple GPUs or guaranteed parallel kernel execution. Unified memory can make CPU/GPU cooperation convenient while introducing bandwidth contention.

## 2. Read upstream

- [Using streams](https://ml-explore.github.io/mlx/build/html/usage/using_streams.html) and [devices and streams API](https://ml-explore.github.io/mlx/build/html/python/devices_and_streams.html).
- [Unified memory](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html).
- [Metal backend](https://github.com/ml-explore/mlx/tree/main/mlx/backend/metal) — search stream, command buffer, event and synchronization paths.
- [Apple Metal documentation](https://developer.apple.com/metal/) — command execution and profiling terminology.

## 3. API probes

```python
import mlx.core as mx

cpu = mx.new_stream(mx.cpu)
gpu = mx.new_stream(mx.gpu)
x = mx.ones((256, 256))
mx.eval(x)
a = mx.matmul(x, x, stream=cpu)
b = mx.matmul(x, x, stream=gpu)
mx.async_eval(a, b)
mx.eval(a, b)
print(a[0, 0], b[0, 0])
```

Compare independent results with a dependent expression that consumes `a` on the GPU stream. Evaluate final results; a submission timestamp alone does not imply completion.

## 4. Build it yourself

1. Extend P04 with explicit device and stream configuration, and P05 snapshots.
2. Measure CPU and GPU baselines for identical operation shapes. Use supported dtypes on both and compare accuracy.
3. Build two independent workloads and a dependent workload. Compare serial execution with asynchronous evaluation on separate streams, including same-device and cross-device cases.
4. Record isolated service times and concurrent makespan. Calculate overlap only from equivalent work; use a trace to distinguish actual overlap from timing artifacts.
5. If possible, use Xcode Instruments / Metal System Trace to investigate command-buffer behavior. Trace capture may depend on macOS/Xcode permissions and tooling.

## 5. Experiments

| ID | Vary | Measure |
|---|---|---|
| E01 | CPU vs GPU, small to large matmul | evaluated latency and crossover |
| E02 | one vs two GPU streams | independent workload makespan |
| E03 | independent CPU/GPU vs dependent CPU→GPU | latency, contention, result correctness |
| E04 | compute-heavy vs bandwidth-heavy pairs | slowdown relative to isolated runs |

Use fixed inputs, fresh outputs, and wait for every workload. Report concurrent makespan as well as per-job latency where you can observe it. Avoid claiming overlap from speedup alone.

## 6. Acceptance tests

- [ ] CPU and GPU outputs agree within chosen precision tolerances.
- [ ] Correctness survives explicit cross-stream dependencies.
- [ ] Explain any negative scaling or lack of overlap.
- [ ] Distinguish measured makespan from unobserved kernel-level execution.

**Carry forward:** stream-aware experiments and interference measurements for C1/C2/C3.

## Finish and reflect

Save your own implementation, tests, raw results and a short findings note in this directory. Record hardware, MLX version, dtype, shapes, device, warmups, repetitions and synchronization method. Use the [root measurement protocol](../../README.md#measurement-protocol). Explain one surprising result and one limitation before moving on.
