# P02 — Numerical computation

[Curriculum home](../../README.md) · [MLX documentation](https://ml-explore.github.io/mlx/build/html/) · [MLX source](https://github.com/ml-explore/mlx)

**Prerequisites:** [P01 — Tensor representation](../p01_tensor_representation/README.md)

**Build target:** A precision and numerical-stability test suite.

**Capstone relevance:** C1, C2, C4.

> Read the theory, run the small API probes, then build the target yourself. The snippets are demonstrations, not the solution. Create your own files; none are supplied.

## 1. Mental model

Floating-point storage, compute precision and accumulation precision are distinct. FP16 has narrower exponent range than BF16; BF16 has fewer mantissa bits. Summation order and cancellation affect accuracy. Softmax can overflow when computed directly; subtracting the maximum logit changes neither the mathematical probability nor the normalization denominator's relative terms. For RMS normalization, epsilon prevents division by a zero or tiny scale. Lower precision is useful only when the accuracy and performance trade-off is acceptable.

## 2. Read upstream

- [Numerical precision](https://ml-explore.github.io/mlx/build/html/usage/precision.html) — hardware-dependent matmul modes and reduced precision.
- [Operations](https://ml-explore.github.io/mlx/build/html/python/ops.html) — softmax, logsumexp, sum, astype.
- [Fast operators](https://ml-explore.github.io/mlx/build/html/python/fast.html) — normalization and attention baselines.
- [Core source](https://github.com/ml-explore/mlx/tree/main/mlx) and [Metal backend](https://github.com/ml-explore/mlx/tree/main/mlx/backend/metal) — search softmax, reduction and matmul implementations; identify accumulation dtype rather than assuming it.

## 3. API probes

```python
import mlx.core as mx

x = mx.array([1000.0, 1001.0, 1002.0])
print(mx.exp(x))
print(mx.softmax(x))
print(mx.logsumexp(x))
for dtype in (mx.float32, mx.float16, mx.bfloat16):
    y = mx.array([1.0, 1.001, 0.00001]).astype(dtype)
    print(dtype, y.astype(mx.float32))
```

Explain why exponentiation alone overflows, and why casting back to float32 cannot recover bits lost during conversion.

## 4. Build it yourself

1. Implement naive and stable softmax, log-softmax and RMSNorm using basic MLX operations; use native functions only as references.
2. Design a NumPy float64 oracle and error metrics: maximum absolute error, relative error with a denominator floor, and finite/nonfinite count. For BF16, convert evaluated values to FP32 before NumPy comparison if needed.
3. Construct adversarial inputs: extreme logits, near-constant vectors, mixed magnitudes, zeros and long reduction axes. For all-masked attention rows, define a policy later in P10 instead of silently accepting NaNs.
4. Compare dtype and accumulation choices; include performance only after numerical validity passes.

## 5. Experiments

| ID | Vary | Measure |
|---|---|---|
| E01 | logits scale 1, 10, 100, 1000 | nonfinite count, probability sum, oracle error |
| E02 | reduction length 32–16384; input ordering | absolute/relative error |
| E03 | FP32, FP16, BF16; epsilon and input scale | RMSNorm error and stability |
| E04 | matmul dtype and shapes, documented precision settings | latency, error against float64 reference |

For E04 record any precision environment variables and hardware support. Never label FP32 storage as proof of full FP32 internal arithmetic.

## 6. Acceptance tests

- [ ] Stable softmax sums to one within dtype-appropriate tolerance on finite inputs.
- [ ] Naive overflow is reproduced and explained.
- [ ] RMSNorm handles zeros and supported small-scale inputs.
- [ ] Tolerances are explicit and justified, not widened merely to pass tests.

**Carry forward:** numerical oracle and precision policies for transformer attention, graph rewriting and custom kernels.

## Finish and reflect

Save your own implementation, tests, raw results and a short findings note in this directory. Record hardware, MLX version, dtype, shapes, device, warmups, repetitions and synchronization method. Use the [root measurement protocol](../../README.md#measurement-protocol). Explain one surprising result and one limitation before moving on.
