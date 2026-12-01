# mlx-learnings

A hands-on, MLX-native systems engineering curriculum for Apple Silicon. Build twelve progressively richer projects yourself, then use the shared foundation to implement four ML infrastructure capstones. This repository is intentionally **README-only**: no starter source files, generated solutions, agent instructions, tests or pre-populated results.

## What you will learn

Start with tensor semantics, numerical correctness and MLX's transformations. Move through lazy execution, memory, streams, compilation and custom Metal kernels. Apply these to training, transformer execution and model representation, then characterize workloads before designing infrastructure. The four capstones are independent consumers of the same foundation; none requires the experimental compiler or kernels in order to function.

## Setup on Apple Silicon

Use a native arm64 Python environment on macOS. Check the [current MLX installation requirements](https://ml-explore.github.io/mlx/build/html/install.html) before installing. Python 3.12 is the suggested starting version; use a supported alternative if required. `uv` is optional but recommended. From this directory:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install mlx numpy pytest
python -c 'import mlx.core as mx; x = mx.arange(4); mx.eval(x); print(x)'
uname -m
sw_vers
python -c 'from importlib.metadata import version; print(version("mlx"))'
```

If `uname -m` is not `arm64`, check that your terminal and Python are not running under Rosetta. Install `hypothesis`, `matplotlib` and `mlx-lm` only as needed. Record package versions (`uv pip freeze`) when running experiments. Xcode/Instruments is optional until hardware profiling; no cloud GPU, cluster or model downloads are required for the core exercises. Keep your first models tiny and use generated datasets. Never use a memory stress test that risks system exhaustion.

## How to study

1. Read the project's mental model and official documentation. Write predictions before running snippets.
2. Run the short API probes interactively; change inputs and explain the observed results. These are deliberately not completed project implementations.
3. Attempt the build requirements yourself. Use upstream implementations to resolve questions or compare results, not as a substitute for your own work.
4. Add your own tests and experiments, retain raw measurements, write a findings note, and check the acceptance criteria.
5. Promote reusable utilities only when a second project needs them. A successful experiment need not outperform native MLX.

## Curriculum

| ID | Tutorial | Build target |
|---|---|---|
| P01 | [Tensor representation](projects/p01_tensor_representation/README.md) | A tensor inspection and layout benchmark tool. |
| P02 | [Numerical computation](projects/p02_numerical_computation/README.md) | A precision and numerical-stability test suite. |
| P03 | [Function transformations](projects/p03_function_transforms/README.md) | A transformation correctness laboratory. |
| P04 | [Lazy execution](projects/p04_lazy_execution/README.md) | An evaluation-aware timing and graph-lifetime laboratory. |
| P05 | [Unified memory](projects/p05_unified_memory/README.md) | A memory accounting and lifetime experiment suite. |
| P06 | [Execution streams](projects/p06_execution_streams/README.md) | A CPU/GPU stream and concurrency benchmark. |
| P07 | [Compilation](projects/p07_compilation/README.md) | A compilation and specialization experiment suite. |
| P08 | [Metal kernels](projects/p08_metal_kernels/README.md) | A small collection of independently validated custom GPU kernels. |
| P09 | [Training systems](projects/p09_training_systems/README.md) | A reproducible small-model training and checkpointing loop. |
| P10 | [Transformer execution](projects/p10_transformer_execution/README.md) | A tiny causal decoder and reference generation path. |
| P11 | [Model representation](projects/p11_model_representation/README.md) | A model storage, quantization and adaptation study. |
| P12 | [Workload characterization](projects/p12_workload_characterization/README.md) | A workload generator and reproducible performance report. |

P01–P04 establish computational semantics. P05–P08 establish runtime/hardware understanding. P09–P12 introduce realistic ML workloads. Work in numbered order for the default path; prerequisites in each README describe the more flexible dependency graph. P03 previews memory measurement, which you can revisit in P05.

## Dependency graph

```mermaid
flowchart TD
    P01["P01 Tensors"] --> P02["P02 Numerics"]
    P01 --> P03["P03 Transforms"]
    P02 --> P03
    P01 --> P04["P04 Lazy execution"]
    P04 --> P05["P05 Unified memory"]
    P04 --> P06["P06 Streams"]
    P05 --> P06
    P03 --> P07["P07 Compilation"]
    P04 --> P07
    P02 --> P08["P08 Metal kernels"]
    P06 --> P08
    P07 --> P08
    P03 --> P09["P09 Training"]
    P05 --> P09
    P07 --> P09
    P02 --> P10["P10 Transformer"]
    P05 --> P10
    P07 --> P10
    P09 --> P11["P11 Model representation"]
    P10 --> P11
    P06 --> P12["P12 Workload characterization"]
    P07 --> P12
    P08 --> P12
    P10 --> P12
    P11 --> P12
    P12 --> C1["C1 Inference engine"]
    P12 --> C2["C2 Graph compiler/runtime"]
    P12 --> C3["C3 Multi-model serving"]
    P12 --> C4["C4 Adaptive kernels"]
    C1 --> I["Integrated demo"]
    C2 --> I
    C3 --> I
    C4 --> I
```

The diagram represents curriculum readiness, not mandatory software dependencies. Every capstone uses native MLX as its correctness/fallback path. Dependencies are intentionally educational and can be revisited out of order.

## Capstone destinations

| Capstone | Foundation to emphasize | Final build target | Key metrics |
|---|---|---|---|
| C1 — Inference engine | P04–P07, P10–P12 | Single-model decoding, KV caching, dynamic/continuous batching, chunked prefill; optional paging, prefix reuse and speculative decoding | TTFT, inter-token latency, throughput, cache bytes |
| C2 — Graph compiler and runtime | P01–P08, P12 | Small explicit IR, shape inference, graph rewrites, liveness estimates, MLX/native/custom lowering | Correctness, warm/first-call time, peak bytes, trace evidence |
| C3 — Multi-model serving | P04–P06, P10–P12 | Model residency, memory budgeting, queues, backpressure, eviction, SLO-aware scheduling | Goodput, p95 latency, cold starts, memory pressure |
| C4 — Adaptive kernel framework | P01–P02, P04–P08, P10–P12 | Validated Metal candidates, tuning cache, shape-aware dispatch, native fallback | Latency, tuning overhead, error, end-to-end impact |

The capstones are described, not implemented or supplied as extra project directories. After the twelve tutorials, choose your implementation order based on evidence from P12. Suggested bottom-up order: C4, C2, C1, C3. C1 can start against native MLX at any point after its prerequisites. Integrate the four only after they work independently; use component toggles and an ablation study.

## Measurement protocol

- **Correctness first:** seeded fixtures, independent reference when possible, explicit dtype-specific tolerances and finite-value checks. NumPy float64 is useful for small numerical references; native MLX is a comparison path, not an independent oracle for MLX itself.
- **Timing:** prepare and evaluate inputs before a compute-only trial. Construct fresh outputs each repetition and force completion of every relevant output (`mx.eval`); synchronize the correct stream if necessary. For async tests record submission and completion separately. Use `time.perf_counter_ns` or `perf_counter`.
- **Warmup:** start with 5–10 warmups and at least 30 timed repeats for inexpensive operations; adapt counts for expensive workloads. Preserve first-call results separately; a fresh process may still use a persistent Metal compiler cache. Use more samples for reliable tail percentiles (e.g. hundreds or thousands for p99).
- **Memory:** synchronize at sample boundaries, reset peak memory consistently, record starting active bytes, active/cache/peak values and optional OS pressure. Logical bytes and allocator counters do not establish physical residency or OS RSS. Do not subtract counters indiscriminately or compare dissimilar scopes.
- **Fair comparisons:** same inputs, dtype, shapes, semantics, workload boundaries and correctness criteria. Separate construction, setup, transfers/conversion, compilation and end-to-end costs. Report both absolute timings and speedup; distinguish estimated FLOPS/bandwidth from hardware counters.
- **Reproducibility:** record chip, RAM, OS, Python/MLX versions, source revision, dtype, seeds, stream/device, workload settings, warmups, repetitions, power/thermal context where practical, and raw samples. Use consistent experiment conditions; do not conceal failures, unsupported points, or null results.

Suggested layout to create yourself inside a project as you work:

```text
README.md            # tutorial (already present)
implementation.py    # your solution
experiments.py       # your experiment driver
tests/               # your correctness tests
results/             # machine-readable measurements
FINDINGS.md          # predictions, observations, limitations
```

Suggested result fields: `experiment_id`, `variant`, `seed`, `mlx_version`, `hardware`, `shape`, `dtype`, `device`, `stream`, `warmups`, `repeats`, `timing_mode`, `latency_ns`, `peak_bytes`, `correctness_status`, `notes`. Add workload-specific fields when needed. Keep raw per-trial data, not only aggregates.

## Primary references

- [MLX documentation](https://ml-explore.github.io/mlx/build/html/) — start here for the public Python contract.
- [MLX GitHub](https://github.com/ml-explore/mlx) — authoritative upstream source.
- [Core implementation](https://github.com/ml-explore/mlx/tree/main/mlx) and [Metal backend](https://github.com/ml-explore/mlx/tree/main/mlx/backend/metal) — follow actual primitives and dispatch behavior.
- [MLX Examples](https://github.com/ml-explore/mlx-examples) — idiomatic implementations.
- [MLX-LM](https://github.com/ml-explore/mlx-lm) — model loading, inference, cache and serving reference.
- [Apple Metal](https://developer.apple.com/metal/) — GPU execution and tooling.

For reproducible source study, use the release/tag matching your installed version rather than assuming `main` matches the wheel. The documentation links target the live MLX site; APIs and source paths may evolve. The tutorials were authored against the publicly documented API and source references; their snippets have not been executed on Apple Silicon in this environment. Treat runtime validation as your first exercise.
