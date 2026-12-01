# P01 — Tensor representation

[Curriculum home](../../README.md) · [MLX documentation](https://ml-explore.github.io/mlx/build/html/) · [MLX source](https://github.com/ml-explore/mlx)

**Prerequisites:** None; complete the root setup first.

**Build target:** A tensor inspection and layout benchmark tool.

**Capstone relevance:** C1, C2, C3, C4.

> Read the theory, run the small API probes, then build the target yourself. The snippets are demonstrations, not the solution. Create your own files; none are supplied.

## 1. Mental model

A tensor is a typed multidimensional array. Shape describes logical dimensions; a layout describes how logical indices map into storage. Broadcasting is an index rule, not a promise that a large tensor is physically copied. For matrix multiplication `(M,K) @ (K,N)`, the output is `(M,N)`; the inner dimension is reduced. Reshaping, transposing and slicing can change the logical access pattern without necessarily allocating a new dense buffer. MLX may materialize an intermediate when an operator requires it. Do not assume NumPy's view or aliasing guarantees apply to MLX.

## 2. Read upstream

- [Quick start](https://ml-explore.github.io/mlx/build/html/usage/quick_start.html) — creation, operations, devices.
- [Array API](https://ml-explore.github.io/mlx/build/html/python/array.html) and [indexing](https://ml-explore.github.io/mlx/build/html/usage/indexing.html) — inspect shape, dtype, size, indexing semantics.
- [Operations](https://ml-explore.github.io/mlx/build/html/python/ops.html) — reshape, transpose, broadcast_to, matmul.
- [Core source](https://github.com/ml-explore/mlx/tree/main/mlx) — find array descriptors and shape/stride handling; search `array`, `strides`, `broadcast_shapes` and `matmul` in your checkout. Distinguish internal descriptors from the public Python API.

## 3. API probes

Predict every output shape before running this.

```python
import mlx.core as mx

x = mx.arange(12).reshape(3, 4).astype(mx.float32)
b = mx.arange(4).astype(mx.float32)
print(x.shape, x.dtype, x.nbytes)
print((x + b).shape)
print(x.T.shape)
print((x @ x.T).shape)
```

Try `x[:, ::2]`, `mx.broadcast_to(b, (3, 4))`, and a transpose followed by reshape. Inspect values against NumPy. `nbytes` is logical tensor size, not necessarily incremental physical allocation.

## 4. Build it yourself

1. Write a tensor inspector reporting shape, rank, dtype, logical bytes and operation provenance. Use only public metadata; do not invent a `strides` property if your version does not expose it.
2. Implement a broadcasting compatibility checker from trailing dimensions, including scalar and singleton cases. Validate against MLX, including incompatible shapes.
3. Build a matrix multiplication shape validator that handles leading batch dimensions and rejects mismatched inner axes. Start with rank >= 2; document any vector rules you add.
4. Build a layout experiment driver generating mathematically equivalent contiguous, transposed and sliced inputs. Keep construction outside timed compute for the first baseline.

## 5. Experiments

| ID | Vary | Measure / verify |
|---|---|---|
| E01 | scalar, singleton, rank-2/3, invalid broadcasts | predicted vs actual shapes and values |
| E02 | float16, float32, int32, mixed types | result dtype and logical byte count |
| E03 | dense vs transposed/sliced matrices of equal logical shape | evaluated latency; note when preparation is included |
| E04 | matrix size 64, 256, 1024 | throughput; layout effects at equal shapes |

For E03, use identical logical data and compare to NumPy. Time fresh outputs with `mx.eval` (P04 will improve the harness). Do not infer that a layout caused a copy from timing alone.

## 6. Acceptance tests

- [ ] Shape predictions agree with MLX on at least 30 generated cases, including invalid cases.
- [ ] Numerical values match NumPy after indexing, broadcasting and transpose.
- [ ] Report logical bytes separately from allocator observations.
- [ ] Explain why layout is important for kernel dispatch and graph shape inference.

**Carry forward:** shape/dtype validation and reproducible tensor fixtures for C2 and C4, plus byte estimates for C1/C3.

## Finish and reflect

Save your own implementation, tests, raw results and a short findings note in this directory. Record hardware, MLX version, dtype, shapes, device, warmups, repetitions and synchronization method. Use the [root measurement protocol](../../README.md#measurement-protocol). Explain one surprising result and one limitation before moving on.
