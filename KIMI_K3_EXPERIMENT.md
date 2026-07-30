# Kimi K3 EXO/MLX experiment

This branch is the MLX-core part of a coordinated public experiment:

- [EXO](https://github.com/EternaPeptix/exo/tree/experiment/kimi-k3-uvmax-optimization-stack-v6)
- [MLX-LM](https://github.com/EternaPeptix/mlx-lm/tree/experiment/kimi-k3-uvmax-optimization-stack-v6)
- [MLX](https://github.com/EternaPeptix/mlx/tree/experiment/kimi-k3-uvmax-optimization-stack-v6)

This branch preserves the exact Darwin/JACCL lineage used by the two-Mac Kimi
K3 benchmarks. It is based on the `address-rdma-gpu-locks` JACCL integration
and adds the eval-walk and read-only gather-index caching changes used by the
installed `0.32.0.dev20260730+57b87fe4` runtime.

Those CPU-side scheduling changes do not alter evaluated operations or their
numerical order. The benchmarked build retained four-rail JACCL and produced
the reference deterministic Kimi K3 completion digest.

The v6 checkpoint does not promote another MLX-core kernel. Its executable
core remains the benchmarked `57b87fe47cfce34d6dc59d0e274d8ee36bfb9308`
lineage. Wider MLA attention blocks and affine-8 QMV tilings remain separate
probes because they were either unsupported for the required shape or slower
than this reference.

The coordinated MLX-LM branch adds an opt-in eager asynchronous decode
schedule on top of this exact runtime. Its matched canonical TP2 screening run
improved median decode throughput from `12.0465` to `12.9399` tok/s while
retaining the reference completion digest. No additional MLX-core change is
required for that schedule.

The current coordinated MLX-LM commit
`7dd55bb3f3be0a5451ed968c7fe60b1e47d6f064` additionally contains the
authoritative packed MoE front, exact row-tiled KDA prefill, exact fused
experts/down reduction, AttnRes/RMSNorm fusion, corrected exact router, and
zero-copy KDA skinny/wide projection packs, plus the exact routed-up/shared/
residual output fusion. With those paths and the exact asynchronous schedule,
the latest five-run full-model TP2 screen reached `14.2375` decode tok/s,
`+0.91%` over the wide-KDA stack and `+4.81%` over fused down/reduction alone,
while retaining the canonical completion digest. A separate 1,067-token
coding prompt reached `14.2155` tok/s (`+0.99%` over wide KDA). The routed-add
fusion saved `0.636 ms/token` and did not change persistent model allocation.

An earlier SIMD-reduction router reached `13.7189` median decode tok/s but
changed the canonical completion digest in all five live repetitions. It is
rejected and excluded. The corrected sequential-reduction router retained the
digest and reached `13.8160` tok/s before the KDA skinny pack was added.

The row-4 KDA path also improved full-model prefill from `146.3746` to
`147.4168` prompt tok/s at 2K target context and from a `153.2673` warmed
control to `154.9942` prompt tok/s at 8K. The packed path removes
approximately `6.93 GiB` of persistent duplicate projection storage per rank.
These features are implemented above MLX core and remain opt-in; no additional
MLX-core change is needed for the measured gains. The sanitized run record is
published in the coordinated
[EXO branch](https://github.com/EternaPeptix/exo/blob/experiment/kimi-k3-uvmax-optimization-stack-v6/docs/kimi_k3_tp2_benchmark_20260730.json).

Earlier DGX Spark CUDA/MoE experiments remain public on
[`experiment/exo-mlx-inference-optimizations`](https://github.com/EternaPeptix/mlx/tree/experiment/exo-mlx-inference-optimizations).
They are deliberately not replayed onto this newer JACCL base because CUDA QMM
layout changed upstream and that combination has not been revalidated.
