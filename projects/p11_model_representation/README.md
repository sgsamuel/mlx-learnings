# P11 — Model representation

[Curriculum home](../../README.md) · [MLX documentation](https://ml-explore.github.io/mlx/build/html/) · [MLX source](https://github.com/ml-explore/mlx)

**Prerequisites:** [P09 — Training systems](../p09_training_systems/README.md), [P10 — Transformer execution](../p10_transformer_execution/README.md)

**Build target:** A model storage, quantization and adaptation study.

**Capstone relevance:** C1, C3, C4; supports C2.

> Read the theory, run the small API probes, then build the target yourself. The snippets are demonstrations, not the solution. Create your own files; none are supplied.

## 1. Mental model

Model architecture and weight representation are independent concerns. Serialization defines how parameters are persisted and reconstructed. Quantization replaces weights with packed low-bit values and group-level metadata, reducing storage but potentially adding arithmetic or accuracy costs. LoRA adds a low-rank parameter update `ΔW = (α/r) BA` while keeping a base weight fixed. Distillation changes the learning target from only labels to information supplied by a teacher; it is not itself a storage format. These mechanisms can interact, but test them independently first.

## 2. Read upstream

- [Saving and loading arrays](https://ml-explore.github.io/mlx/build/html/usage/saving_and_loading.html), [Module](https://ml-explore.github.io/mlx/build/html/python/nn/module.html).
- [`mx.quantize`](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html), [`mx.dequantize`](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.dequantize.html), [operations including quantized matmul](https://ml-explore.github.io/mlx/build/html/python/ops.html).
- [`nn.quantize`](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.nn.quantize.html).
- [MLX-LM](https://github.com/ml-explore/mlx-lm) — inspect weight conversion and adapter/fine-tuning code; locate the quantized linear and LoRA paths in the installed version.
- [Metal backend](https://github.com/ml-explore/mlx/tree/main/mlx/backend/metal) — search quantized matmul dispatch and supported group configurations.

## 3. API probes

```python
import mlx.core as mx

w = mx.random.normal((32, 128)).astype(mx.float16)
packed, scales, biases = mx.quantize(w, group_size=64, bits=4, mode='affine')
restored = mx.dequantize(packed, scales, biases, group_size=64, bits=4, mode='affine')
print(w.shape, packed.shape, restored.shape)
print(w.nbytes, packed.nbytes + scales.nbytes + biases.nbytes)
```

Use the affine mode here, not other quantization formats that may have different return values or supported group sizes. Verify shapes against your version. `quantized_matmul` is a separate execution path; compare it to an ordinary matmul with dequantized weights before comparing to original weights.

## 4. Build it yourself

1. Implement a serialization round-trip for P09/P10 weights using a named tensor format such as safetensors. Store architecture config separately, validate keys and shapes on load, and reject incompatible checkpoints.
2. Design a weight-representation adapter. Measure packed payload plus metadata, reconstruction error and layer/model output error. Evaluate native quantized matmul against dequantize-then-matmul and original dense weights.
3. Implement a simple groupwise affine quantization reference for small NumPy arrays (unpacked codes are sufficient); explain scale, offset, clipping, constant groups and why MLX packing must not be guessed from logical shapes.
4. Implement a LoRA wrapper around a frozen linear weight, train only its adapter parameters on a tiny task and verify base weights remain unchanged. Compare with full fine-tuning; verify merged vs unmerged output.
5. Implement a small distillation study using P09. Train a teacher and smaller student on identical data splits. Compare hard-label cross entropy with a combination of hard-label and teacher soft-target loss; for temperature T, use temperature-scaled logits and the conventional T² weighting of KL divergence. Freeze teacher outputs and evaluate on held-out examples. Do not tune on test data.

## 5. Experiments

| ID | Vary | Measure |
|---|---|---|
| E01 | dense/quantized serialized weights | file bytes, load latency, evaluated memory |
| E02 | supported bits and group sizes | reconstruction and task error, throughput |
| E03 | input rows 1, 8, 64 | quantized vs dense matmul regimes |
| E04 | LoRA rank | trainable params, quality, peak memory |
| E05 | student size, temperature, loss mix | accuracy and student latency vs hard-label baseline |

Use a fixed validation protocol and identical workload semantics. For quantization report quality, metadata and total model memory, not just theoretical bits per weight. Distillation comparisons should hold student architecture fixed when isolating the loss.

## 6. Acceptance tests

- [ ] Serialization round-trip preserves weights and model outputs.
- [ ] Quantized execution matches dequantized reference within tolerance, with separate error vs original dense weights.
- [ ] Frozen base weights remain unchanged during adapter training.
- [ ] Distillation experiment includes a same-size, same-training-budget non-distilled student baseline.
- [ ] Report representation and task-quality trade-offs without requiring any technique to win.

**Carry forward:** representation/loading interface, quantized operator candidates and quality metrics for C1/C3/C4.

## Finish and reflect

Save your own implementation, tests, raw results and a short findings note in this directory. Record hardware, MLX version, dtype, shapes, device, warmups, repetitions and synchronization method. Use the [root measurement protocol](../../README.md#measurement-protocol). Explain one surprising result and one limitation before moving on.
