# P12 — Workload characterization

[Curriculum home](../../README.md) · [MLX documentation](https://ml-explore.github.io/mlx/build/html/) · [MLX source](https://github.com/ml-explore/mlx)

**Prerequisites:** [P06 — Execution streams](../p06_execution_streams/README.md), [P07 — Compilation](../p07_compilation/README.md), [P08 — Metal kernels](../p08_metal_kernels/README.md), [P10 — Transformer execution](../p10_transformer_execution/README.md), [P11 — Model representation](../p11_model_representation/README.md)

**Build target:** A workload generator and reproducible performance report.

**Capstone relevance:** C1, C2, C3, C4.

> Read the theory, run the small API probes, then build the target yourself. The snippets are demonstrations, not the solution. Create your own files; none are supplied.

## 1. Mental model

Infrastructure performance depends on the workload regime, not a single benchmark number. Arithmetic intensity is operations per byte moved; a roofline-style estimate bounds attainable performance by compute capacity and bandwidth. Prefill and decode have different shapes and bottlenecks; batching may increase throughput while worsening individual latency. Requests can arrive in bursts, have variable lengths, and contend for memory. Characterization should discover these regimes before designing a scheduler, compiler or kernel selector.

## 2. Read upstream

- [Lazy evaluation](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html), [compilation](https://ml-explore.github.io/mlx/build/html/usage/compile.html), [streams](https://ml-explore.github.io/mlx/build/html/usage/using_streams.html) and [unified memory](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html) — revisit the measurement implications.
- [MLX-LM](https://github.com/ml-explore/mlx-lm) and [generation source](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py) — benchmark and generation behavior; inspect the version's benchmark entry point.
- [MLX Metal backend](https://github.com/ml-explore/mlx/tree/main/mlx/backend/metal) — relate operator regimes to dispatch paths.
- [Apple Metal](https://developer.apple.com/metal/) — trace actual GPU activity when available.

## 3. API probe

```python
import mlx.core as mx

m, n, k = 64, 256, 128
a = mx.ones((m, k), dtype=mx.float32)
b = mx.ones((k, n), dtype=mx.float32)
mx.eval(a, b)
c = a @ b
mx.eval(c)
print('estimated FLOPs:', 2*m*n*k)
print('logical input/output bytes:', a.nbytes + b.nbytes + c.nbytes)
```

The FLOP convention counts multiply and add separately; the bytes are an idealized logical traffic estimate, not a measured hardware counter. Cache reuse and intermediate allocations can change actual memory traffic.

## 4. Build it yourself

1. Combine P04/P05 measurement tools and P01/P02 fixtures into a reusable runner. Define a result schema with workload ID, seed, shapes, dtype, device/stream, baseline, timing mode, raw samples and correctness status.
2. Sweep elementwise, reduction, GEMV/GEMM and attention regimes. Compare native, compiled and custom candidates only when outputs are equivalent.
3. Benchmark P10 prefill/decode, with P11 dense/quantized weights where available. Include fixed and mixed prompt/output lengths, batch sizes and memory budget.
4. Build a seeded request trace generator: fixed intervals, bursts and a Poisson-style arrival pattern; include short/long prompts and optional distinct model IDs. First replay sequentially or against a simple FIFO baseline. Record arrival, start, first completed token and completion timestamps; no production scheduler yet.
5. Plot latency-throughput curves, p50/p95/p99 when sample counts justify them, memory vs batch/context, and operation regime maps. Mark failed, unsupported or budget-excluded points explicitly.
6. Write a decision memo identifying one candidate optimization for each capstone, the evidence that motivates it and a falsifiable acceptance criterion.

## 5. Experiments

| ID | Vary | Measure |
|---|---|---|
| E01 | operation shape, dtype, native/compiled/custom | latency, estimated FLOPS/bandwidth, error |
| E02 | prompt length, generated length, batch size | TTFT, inter-token latency, tokens/s |
| E03 | model representation, resident models | memory and reload/first-run cost |
| E04 | arrival rate, bursts and mixed lengths | queue delay, tail latency, goodput |
| E05 | serial vs concurrent streams | interference, latency, throughput |

TTFT is arrival-to-first-observable-token; report service-only TTFT separately if queueing is excluded. Inter-token latency is spacing between emitted tokens; tokens/s includes a specified measurement window. Goodput is requests or tokens meeting a specified SLO per unit time. For synthetic load, report offered load, achieved throughput and dropped/cancelled requests.

## 6. Acceptance tests

- [ ] Re-run a workload using recorded config and seed.
- [ ] Every result row includes a correctness status and timing semantics.
- [ ] At least one compute/memory regime contrast and one latency/throughput trade-off are supported by measurements.
- [ ] No unfair baseline (e.g. cached output vs fresh execution, or differently sized models without disclosure).
- [ ] Produce a report with four evidence-driven capstone hypotheses; null results are valid.

**Carry forward:** workload traces, benchmark suite and measured optimization targets for C1–C4.

## Finish and reflect

Save your own implementation, tests, raw results and a short findings note in this directory. Record hardware, MLX version, dtype, shapes, device, warmups, repetitions and synchronization method. Use the [root measurement protocol](../../README.md#measurement-protocol). Explain one surprising result and one limitation before moving on.
