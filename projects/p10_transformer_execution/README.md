# P10 — Transformer execution

[Curriculum home](../../README.md) · [MLX documentation](https://ml-explore.github.io/mlx/build/html/) · [MLX source](https://github.com/ml-explore/mlx)

**Prerequisites:** [P02 — Numerical computation](../p02_numerical_computation/README.md), [P05 — Unified memory](../p05_unified_memory/README.md), [P07 — Compilation](../p07_compilation/README.md)

**Build target:** A tiny causal decoder and reference generation path.

**Capstone relevance:** C1, C2, C3, C4.

> Read the theory, run the small API probes, then build the target yourself. The snippets are demonstrations, not the solution. Create your own files; none are supplied.

## 1. Mental model

A causal decoder maps token IDs to logits over a vocabulary. Each layer contains attention and a feed-forward transformation with normalization and residuals. Attention projects hidden states into Q, K and V, computes scaled query/key similarities, applies a causal mask and forms weighted sums of values. RoPE introduces position-dependent rotations of queries/keys. Prefill processes a prompt; decoding processes newly generated tokens. A KV cache avoids recomputing prior key/value projections, trading memory for work. This is the central workload for C1.

Use explicit shapes: Q `(B,Hq,T,D)`, K/V `(B,Hkv,S,D)`. Start with `Hq == Hkv`, no padding and `T == S`; extend to cached decoding and grouped-query attention only after correctness.

## 2. Read upstream

- [MLX layers](https://ml-explore.github.io/mlx/build/html/python/nn/layers.html) — embedding, linear, normalization, RoPE.
- [Fast API](https://ml-explore.github.io/mlx/build/html/python/fast.html) and [fast attention](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.fast.scaled_dot_product_attention.html).
- [MLX-LM Llama implementation](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/llama.py) — shape conventions and model block structure.
- [MLX-LM cache](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py) and [generation](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py) — cache contracts, offsets and generation lifecycle. Read these for comparison, not to copy the full project.

## 3. API probes

```python
import mlx.core as mx

q = mx.random.normal((1, 2, 4, 8))
k = mx.random.normal((1, 2, 4, 8))
v = mx.random.normal((1, 2, 4, 8))
out = mx.fast.scaled_dot_product_attention(q, k, v, scale=8**-0.5)
print(out.shape)
```

The probe is **unmasked** attention, not a valid causal decoder. Add a mask according to the current API in your exercise. Use small shapes first and verify fast attention against your own basic-ops reference.

## 4. Build it yourself

1. Implement scaled dot-product attention using MLX matmul, stable softmax and a causal mask. Test that modifying a future token does not change earlier outputs.
2. Add multi-head projections, reshape/transpose, RoPE and a decoder block using MLX layers where appropriate. Explain positional offsets. Include a deliberately tiny model configuration (e.g., width 64, 2 heads, 2 layers, vocabulary 128).
3. Assemble the decoder, embedding and output head. Generate tokens via greedy decoding with a full-context recomputation baseline. Use deterministic random weights or a tiny trained synthetic task; fluent text is not required.
4. Implement a basic per-layer KV cache with explicit length/position bookkeeping. Verify cached logits against full-context logits for multiple positions and prompt lengths. Distinguish valid tokens from allocated capacity.
5. Substitute native fast attention and compare correctness, including causal masking for prefill and decode. An offset-aware mask is required when query and key lengths differ; do not assume a square triangular mask works.
6. Optional: small pretrained model compatibility, grouped-query attention and sampling. Keep tokenization and weight loading separate from core model execution.

## 5. Experiments

| ID | Vary | Measure |
|---|---|---|
| E01 | context 16, 64, 128, 256 | prefill latency, peak memory |
| E02 | full recompute vs KV cache | per-token decode latency, cache growth |
| E03 | native vs reference attention | numerical error and latency |
| E04 | batch 1, 2, 4, 8 | throughput and latency |

Estimate KV payload bytes as `2 * layers * B * Hkv * S * D * bytes_per_element`; compare against observed allocations, noting metadata, capacity and temporaries. Measure token generation completion, not Python submission alone.

## 6. Acceptance tests

- [ ] Causal invariance and shape contracts pass.
- [ ] Cached and uncached logits match within tolerance across positions.
- [ ] Greedy outputs agree when logits are not ambiguous ties; report tie cases.
- [ ] Prefill and decode measured separately, with cache bytes reported.
- [ ] Native fast attention is a reference path, not silently the entire implementation.

**Carry forward:** tiny decoder, cache interface, generation baseline and shape fixtures for all four capstones.

## Finish and reflect

Save your own implementation, tests, raw results and a short findings note in this directory. Record hardware, MLX version, dtype, shapes, device, warmups, repetitions and synchronization method. Use the [root measurement protocol](../../README.md#measurement-protocol). Explain one surprising result and one limitation before moving on.
