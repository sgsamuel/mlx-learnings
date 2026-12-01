# P08 — Metal kernels

[Curriculum home](../../README.md) · [MLX documentation](https://ml-explore.github.io/mlx/build/html/) · [MLX source](https://github.com/ml-explore/mlx)

**Prerequisites:** [P02 — Numerical computation](../p02_numerical_computation/README.md), [P06 — Execution streams](../p06_execution_streams/README.md), [P07 — Compilation](../p07_compilation/README.md)

**Build target:** A small collection of independently validated custom GPU kernels.

**Capstone relevance:** C2, C4; supports C1.

> Read the theory, run the small API probes, then build the target yourself. The snippets are demonstrations, not the solution. Create your own files; none are supplied.

## 1. Mental model

A Metal compute grid contains threads grouped into threadgroups; SIMD groups execute cooperating lanes. A kernel maps output indices to independent or cooperative work. Threadgroup memory and barriers can enable reductions and tiling, but incorrect synchronization, out-of-bounds accesses and poor memory access patterns break correctness or performance. Start with one thread per element before moving to cooperative kernels.

MLX can compile a custom Metal source body and launch it using array inputs and declared output shapes/dtypes. It is not necessary to create a standalone Metal application.

## 2. Read upstream

- [Custom Metal kernels](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html) — signatures, source body, grid/threadgroup and template parameters.
- [Fast API](https://ml-explore.github.io/mlx/build/html/python/fast.html) — native baselines.
- [Metal backend source](https://github.com/ml-explore/mlx/tree/main/mlx/backend/metal) — locate the kernel directory and inspect elementwise, reduction and normalization kernels.
- [Metal documentation](https://developer.apple.com/metal/) — language and GPU execution model.

## 3. API probe

The following trivial copy is a launch demonstration, not an optimized exercise solution. It deliberately uses exactly 32 elements and threads.

```python
import mlx.core as mx

copy_kernel = mx.fast.metal_kernel(
    name='tutorial_copy',
    input_names=['x'],
    output_names=['y'],
    source='uint i = thread_position_in_grid.x; y[i] = x[i];',
)
x = mx.arange(32).astype(mx.float32)
(y,) = copy_kernel(
    inputs=[x], output_shapes=[x.shape], output_dtypes=[x.dtype],
    grid=(32, 1, 1), threadgroup=(32, 1, 1),
)
mx.eval(y)
print(y)
```

For arbitrary sizes add bounds handling before rounding up the grid. Check the version-specific API and supported threadgroup sizes; do not assume every device uses the same limits.

## 4. Build it yourself

1. Implement a bounds-checked affine or activation kernel. Test odd sizes and zero-size behavior (reject or handle explicitly).
2. Implement a row reduction, first a simple baseline and then a cooperative threadgroup approach. Handle tails and choose accumulation precision deliberately.
3. Implement stable softmax or RMSNorm using your P02 reference; compare to native MLX and `mx.fast` where applicable.
4. Explore a fused elementwise chain. Compare against both ordinary MLX and `mx.compile`, not just an unoptimized baseline.
5. Stretch: tiled GEMM, or blockwise attention. Custom gradients are optional; until validated, mark your custom kernels inference-only.

## 5. Experiments

| ID | Vary | Measure |
|---|---|---|
| E01 | size, dtype, alignment and odd tails | correctness and latency |
| E02 | threadgroup configuration | latency, bandwidth estimate |
| E03 | dense vs sliced inputs; contiguity policy | copy/preparation-inclusive time |
| E04 | native vs compiled vs custom | warmed and first-call time, peak memory |

Construct each kernel callable once outside timed trials unless measuring build cost. Compare equal semantics, including dtype and accumulation. Use conservative launch bounds and avoid data races. Effective bandwidth is logical bytes/time, not necessarily hardware traffic.

## 6. Acceptance tests

- [ ] Correctness across supported dtypes and both aligned and odd sizes.
- [ ] No unchecked out-of-bounds dispatch; explicitly define unsupported shapes.
- [ ] Native MLX fallback for unsupported inputs.
- [ ] Report a performance regime and a counterexample; no requirement to beat MLX.

**Carry forward:** validated kernel candidates and dispatch metadata for C4, optional lowering targets for C2.

## Finish and reflect

Save your own implementation, tests, raw results and a short findings note in this directory. Record hardware, MLX version, dtype, shapes, device, warmups, repetitions and synchronization method. Use the [root measurement protocol](../../README.md#measurement-protocol). Explain one surprising result and one limitation before moving on.
