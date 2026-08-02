# Kimi K3 dual-source Steel SDPA design

Status: Stage 2 bounded-memory Metal specialization implemented. Default-off
Stage 3 model wiring has passed controlled two-M3-Ultra TP2 validation through
128K context.

This branch is rooted at the accepted MLX runtime commit `21d51838`. It does
not alter an existing attention path or expose a misleading materializing API.
It records the smallest production implementation that removes Kimi K3's
context-sized RoPE score tensor while preserving the fast 128-dimensional
prefill path.

## Stage 2 implementation evidence

The first specialization now dispatches for FP16/BF16 K3 expanded-prefill
geometry: D0=128, D1=64, Dv=128, 48 or 96 query heads, independent one-head
secondary GQA, and query lengths greater than eight. Primary GQA, causal,
boolean, and additive array masks are supported. Unsupported shapes, CPU/CUDA,
decode-sized queries, and gradient tracing retain the composite fallback.

The Metal numerical matrix covers partial Q/K tiles, 48/96 query heads,
primary head counts 48/12/1, non-contiguous sequence/head layouts, FP16/BF16,
causal and boolean masks, and unequal signed scales. Its allocator regression
test measures the allocation delta after materializing inputs: it is exactly
the 393,216-byte output for both K=512 and K=4096 at B=1, H=48, Q=32. The
delta therefore has zero measured K slope and is far below one 12 MiB BF16
`[1,48,32,4096]` score tensor.

## Stage 3 model and fleet evidence

The MLX-LM integration remains separately guarded by
`MLX_LM_KIMI_K3_FACTORIZED_SDPA_PREFILL`; the global default is off. The exact
MLX build at `4db34b040a29adf803c2c45e677d6cf8e1b855f3` passed nine focused
tests and 24 subtests on an M3 Ultra. The two deployed Macs used byte-identical
artifacts; the core extension SHA-256 was
`168412383db933aa0f26d3fdf73b1b2bba7affedbacc8eecc98377236d806b02`.

Steady-state primitive timings established a long-context crossover:

| Query / context | Factorized | Materialized incumbent | Change | Candidate peak allocation |
| --- | ---: | ---: | ---: | ---: |
| Q256 / K8192 | 4.5135 ms | 4.1810 ms | -7.37% | 3 MiB vs 196.5 MiB |
| Q2048 / K32768 | 110.904 ms | 124.160 ms | +11.95% | 24 MiB vs about 6.04 GiB |
| Q4096 / K32768 | 216.961 ms | 247.703 ms | +14.17% | 48 MiB vs about 12.07 GiB |

A controlled TP2 A/B/A/B at 32K retained 148.9216 prompt tok/s for the
materialized control and 152.1070 for factorized Q4096, a 2.14% gain with
12.747 GB less peak memory. The high-signal 128K run placed the candidate
first from a cold state and the control second from a warmed state:

| 128K arm | Prompt tok/s | Elapsed | Peak memory |
| --- | ---: | ---: | ---: |
| Factorized Q4096, cold first | **112.6089** | 1163.9579 s | 411.0472 GB |
| Materialized Q2048, warmed second | 100.9810 | 1297.9872 s | 430.4506 GB |

The conservative ordering still produced an 11.51% throughput gain, saved
134.0293 seconds, and reduced peak memory by 19.403 GB. Every arm emitted the
same completion digest,
`bdd05581bc1ce6825e3516113220f771d7b53b0cadce5550ed883587b4681d03`;
no OOM or fallback occurred. This supports promotion as a long-prefill tier,
not as a universal replacement for the faster short-context incumbent.

## Decision

Implement a separate inference primitive named
`factorized_scaled_dot_product_attention` before changing the existing SDPA
ABI. Its mathematical contract is

```text
softmax(
    scale0 * (q0 @ k0.T)
  + scale1 * (q1 @ k1.T)
  + mask
) @ value
```

The first fused Metal specialization is deliberately narrow:

```text
dtype:               float16 or bfloat16, all five inputs equal
batch:               any batch accepted by current full Steel SDPA
query length:        > 8
primary dimensions:  q0/k0/value D = 128
secondary dimension: q1/k1 D = 64
query heads:         q0 H = q1 H
primary KV heads:    k0 H = value H; divides query heads
secondary KV heads:  k1 H divides query heads independently
mask:                none, causal, boolean array, or additive array
training/sinks:      composite fallback
```

This exactly covers Kimi K3 TP2 prefill (`H=48`, primary KV heads `48`,
secondary KV heads `1`) without committing MLX core to Kimi-specific names.
Unsupported shapes use the composite reference. The model integration stays
default-off until the memory, numerical, and model-level gates below pass.

Do not make D512 latent attention the default fast path. It avoids expanded
K/V as well as the score tensor, but performs about four times the primary
attention work. The measured short-context reference was 9.20 ms/layer versus
2.65 ms/layer for D128 expanded attention. Keep D512 as an explicit capacity
mode for the 1M-context memory envelope.

## Audited baseline

### Accepted MLX core

`21d51838` is the accepted v8 runtime base used for this promotion. The
factorized API and fallback are isolated in `7a7332f2`; the fused Metal
implementation, tests, and this evidence document are isolated in `4db34b04`.
The inherited Steel SDPA behavior relevant to the comparison is:

- `ScaledDotProductAttention::use_fallback` routes full attention only for
  query length greater than eight and equal query/value head dimensions.
- the non-NAX Steel path uses `BQ=32`, `WM=4`, and `WN=1`;
- D128 selects `BK=16`;
- the grid is `(ceil(Q/BQ), Hq, B)`;
- one threadgroup owns one query-head/query tile and scans all key tiles;
- masking and online softmax occur before V accumulation, so no primary score
  tensor is written to global memory;
- strides are 64-bit and key/query positions are `int`, which is sufficient
  for 1M tokens;
- array masks are broadcast by the API. A broadcast view is cheap, but a
  caller-created Q-by-K boolean causal mask still consumes 256 MiB for the
  production chunk geometries below.

### MLX-LM prototype `8bda648`

The prototype establishes correct dual-source algebra and cache accounting.
Its scalar custom Metal kernel is not a production kernel:

- it emits a D512 latent result and then unembeds it;
- it keeps online-softmax state in float32 and does not allocate a score
  workspace;
- it processes keys serially with scalar per-lane dot products instead of
  Steel MMA tiles;
- at 48 heads, Q=64, K=8K it measured 30.55 ms/layer versus 2.65 ms/layer for
  the accepted expanded path;
- its 3 MiB temporary is exactly the required D512 output at that geometry.

The useful result is the contract, not the implementation. The Python tiled
reference is also not a bounded runtime path because MLX lazy evaluation can
retain every loop tile.

## Why this removes 24 GiB

After TP2, one rank has 48 query heads. The accepted MLX-LM path constructs
the independent RoPE contribution as BF16 `[1, 48, Q, K]` and passes it as an
additive SDPA mask:

```text
score bytes = 2 * 48 * Q * K
```

EXO chooses chunks with the same Q*K product near both target contexts:

| Context | Q chunk | RoPE score | Expanded K+V | BF16 latent cache |
| ---: | ---: | ---: | ---: | ---: |
| 131,072 | 2,048 | 24 GiB | 3 GiB | 3.375 GiB |
| 1,048,576 | 256 | 24 GiB | 24 GiB | 27 GiB |

The fused D128 primitive retains expanded K/V but never creates the 24 GiB
score. Its global temporary is the normal output plus any caller-provided
mask. A causal flag also removes the 256 MiB boolean Q-by-K mask.

The D512 capacity specialization additionally avoids the 3/24 GiB expanded
K/V tensor. It should be enabled only when the D128 expansion does not fit.

## Public API contract

Add this API rather than overloading the meaning of `mask`:

```cpp
MLX_API array factorized_scaled_dot_product_attention(
    const array& q0,
    const array& k0,
    const array& values,
    const array& q1,
    const array& k1,
    float scale0,
    float scale1,
    const std::string& mask_mode = "",
    std::optional<array> mask_arr = {},
    StreamOrDevice s = {});
```

Python:

```python
mx.fast.factorized_scaled_dot_product_attention(
    q0,
    k0,
    value,
    q1,
    k1,
    scale0=scale,
    scale1=scale,
    mask="causal",  # None, "causal", bool array, or additive array
)
```

Both query arrays have shape `[B,Hq,Q,Dx]`. Each key source has its own KV
head count, and each count must divide `Hq`. `k0`, `k1`, and `value` share B
and K; `k0` and `value` share the primary KV-head count. The result is
`[B,Hq,Q,Dv]`.

The two source scales are independent in both the API and the first fast
specialization. Keep a second score accumulator tile for the secondary source.
For BF16/FP16, scale the secondary Q values while loading them into
threadgroup memory and round them back to the input type before MMA. Then form

```text
S0 = float32_mma(q0, k0) * scale0
S1 = float32_mma(input_type(q1 * scale1), k1)
S  = S0 + S1
```

This mirrors Kimi K3's accepted `(q_pe * scale) @ k_pe.T` expression more
closely than accumulating both unscaled products and multiplying once. It
also retains a general API. A common-scale/no-second-tile variant may be
benchmarked later, but only after model-level numerical gates.

The fallback must reshape each source to its own five-dimensional GQA form,
materialize each score as `[B,Hq,Q,K]`, add them, apply the mask, run precise
softmax, and multiply by primary V. It is for correctness, CPU, gradients,
and unsupported shapes only. MLX-LM must never select it for 128K/1M.

## Primitive and dispatch

Add a separate `FactorizedScaledDotProductAttention : public Custom` rather
than changing `ScaledDotProductAttention` input numbering or VJP assumptions.

Input order is fixed:

```text
0 q0, 1 k0, 2 value, 3 q1, 4 k1, [5 mask]
```

The primitive state is `(scale0, scale1, do_causal, has_array_mask)`. It has a
composite fallback and initially always falls back for training, CPU, CUDA,
Q<=8, unsupported types/dimensions, sinks, or non-divisible GQA. This keeps
decode and every existing SDPA call unchanged.

Metal dispatch selects the new kernel only for the narrow contract. Disable
NAX until it has its own correctness and performance data. Copy only inputs
whose feature stride is not one, matching the current full Steel path.

## Steel kernel

Use a separate kernel template so existing SDPA binaries and register
allocation cannot regress:

```cpp
template <
    typename T,
    int BQ,
    int BK,
    int BD0,
    int BD1,
    int WM,
    int WN,
    typename MaskType,
    typename AccumType = float>
kernel void factorized_attention(...);
```

Initial instantiation:

```text
BQ=32, BK=16, BD0=128, BD1=64, WM=4, WN=1
```

Keep current primary Q shared memory and add a second Q region. Reuse the
existing K/V region for primary K, secondary K, and V at different phases of
each key tile. With BF16/FP16 the approximate threadgroup allocation is:

```text
primary Q:   32 * (128 + 8) * 2 = 8.50 KiB
secondary Q: 32 * (64 + 8) * 2 = 4.50 KiB
shared K/V: (16 + 8) * 128 * 2 = 6.00 KiB
total:                              19.00 KiB
```

This is safely below 32 KiB. A naive BQ64 version is exactly at the 32 KiB
limit before compiler/runtime needs and must not be the first implementation.

Per threadgroup:

```text
load q0 tile once
load q1 tile once
cooperatively replace q1_smem[i] with input_type(q1_smem[i] * scale1)
barrier
for each key tile:
    load k0 tile into shared KV storage
    S0tile = MMA(q0, k0)
    S0tile *= scale0 * log2(e)
    barrier
    load k1 tile into the same shared KV storage
    S1tile = MMA(input_type(q1 * scale1), k1)
    Stile = S0tile + S1tile * log2(e)
    apply partial-key, causal, and optional array masks to Stile
    barrier
    load value tile into the same shared KV storage
    update float32 online max, denominator, and output numerator
normalize and store output
```

The existing `BlockLoaderT` need not learn a transform for the first version:
load Q1 normally, then let the whole threadgroup scale disjoint shared-memory
elements and synchronize once before the key loop. Q1 is loaded only once per
threadgroup, so this preserves the accepted input-precision rounding with
negligible work relative to scanning K. Store `scale0` and `scale1` in
`FactorizedAttnParams`; the primary scale remains a float32 post-MMA multiply,
matching current Steel SDPA.

Secondary KV head selection is independent:

```text
primary_head   = query_head / primary_gqa_factor
secondary_head = query_head / secondary_gqa_factor
```

Use `int` or wider for all absolute Q/K positions. Do not introduce `short`
position arithmetic; 1M exceeds it. Keep float32 score/softmax/output
accumulation and the current `exp2` convention.

The straightforward kernel rereads the shared secondary K source once per
query head and query tile. It adds 25% to the D128 K+V bytes scanned by the
existing per-head Steel layout while eliminating the global 24 GiB write and
read. Measure this version first. If it is bandwidth-neutral or slower, the
next kernel should group four query heads per threadgroup so one D64 K tile is
shared across them; do not revert to global score materialization.

## Exact file map

Core/API:

- `mlx/fast.h`: declare the new API.
- `mlx/fast.cpp`: validation, composite reference, primitive construction,
  equivalence, and fallback VJP behavior.
- `mlx/fast_primitives.h`: add the separate primitive class.
- `mlx/export.cpp`: register primitive serialization.
- `python/src/fast.cpp`: bind the Python signature and documentation.
- `mlx/backend/no_gpu/primitives.cpp`: force fallback without a GPU.
- `mlx/backend/cuda/scaled_dot_product_attention.cpp`: force fallback in the
  first iteration; do not silently route it as ordinary CUDA SDPA.

Metal host:

- `mlx/backend/metal/scaled_dot_product_attention.cpp`: add the narrow
  eligibility check, layout copies, output strides, params, bindings, and
  dispatch.
- `mlx/backend/metal/kernels/steel/attn/params.h`: add
  `FactorizedAttnParams` with secondary strides, dimension, GQA factor, and
  scale.
- `mlx/backend/metal/kernels.h`: declare the JIT/nojit kernel lookup.
- `mlx/backend/metal/jit_kernels.cpp`: generate the new template definition.
- `mlx/backend/metal/nojit_kernels.cpp`: retrieve precompiled kernels.

Metal kernel/build:

- `mlx/backend/metal/kernels/steel/attn/kernels/steel_factorized_attention.h`:
  new kernel, copied from the D128 branch of `steel_attention.h` and kept
  structurally close for review.
- `mlx/backend/metal/kernels/steel/attn/kernels/steel_factorized_attention.metal`:
  instantiate BF16/FP16 x boolean/additive-mask forms for 128+64.
- `mlx/backend/metal/CMakeLists.txt`: add `make_jit_source` for the new header.
- `mlx/backend/metal/jit/includes.h`: declare the generated source accessor.

Tests/benchmark:

- `python/tests/test_fast_factorized_sdpa.py`: API, fallback, Metal, GQA,
  masking, layout, and error contracts.
- external steady-state M3 Ultra screens cover the production K3 geometry,
  allocator slope, and scaling crossover; model policy remains outside MLX
  core.

MLX-LM follow-up, based on `8bda648`:

- `mlx_lm/models/kimi_k3.py`: in prefill only, pass `q_nope`, expanded K/V,
  `q_pe`, and shared `k_pe` directly to the new primitive. Pass the original
  boolean mask, not `pe_scores`.
- retain the scalar latent prototype only as a correctness fixture or remove
  it after the D512 Steel capacity path exists;
- use three explicit modes: `off`, `expanded_factorized`, and
  `latent_factorized`; invalid values fail closed.

## Test matrix

### API and fallback

- rank, batch, Q/K length, feature-dimension, dtype, and head-count errors;
- `Hq=48`, primary `Hkv in {48, 12, 1}`, secondary `Hkv in {48, 8, 1}`;
- distinct primary/secondary GQA factors in the same call;
- Q/K partial tiles: Q `{9,31,32,33,65}`, K `{15,16,17,127,128,129}`;
- masks: none, causal with `K-Q` offset, scalar/2D/4D boolean, and additive;
- non-contiguous head/sequence layouts;
- FP16 and BF16; float32 fallback;
- unequal positive/negative scales on the Metal path;
- gradients compare to the composite reference and never enter the inference
  Metal kernel;
- export/import round trip preserves both scales and causal state.

Compare against a reference that scales and computes each source separately
before addition. Use the same tolerance policy as current Steel SDPA, then add
model-level checks rather than demanding bitwise equality from a different
floating-point reduction order.

### Memory and scaling

Allocator tracing, not only output shape, must prove that the Metal fast path
does not allocate `[B,H,Q,K]`. Test short K values and fit peak temporary
memory versus K; slope must exclude `B*H*Q*sizeof(T)` per key token. Also
assert the analytic production projections:

```text
48 * 2048 * 131072 * 2 = 24 GiB removed
48 *  256 * 1048576 * 2 = 24 GiB removed
```

Never run the composite fallback at those production sizes.

### Performance

Use short contexts to select tilings, but require the algorithmic memory and
work to generalize:

- microbench Q `{64,256}`, K `{2K,8K,32K}` on one M3 Ultra;
- compare full current sequence: RoPE GEMM + mask write + D128 SDPA;
- require factorized D128 median no slower at 8K and a decreasing or stable
  ratio as K grows;
- profile K1 reads before considering four-head sharing;
- only then run EXO TP2 at the canonical short prompt;
- run 128K allocator/capacity validation after short gates pass; 1M only after
  the 8-bit cache/capacity mode is ready.

### Model promotion

- default remains off;
- canonical and coding prompt logits/top-1/continuations;
- TP2 rank equivalence and deterministic digest;
- no change to Q=1 decode throughput or path;
- prefill throughput and peak memory at the same chunk policy;
- no fallback marker in logs for the production K3 geometry.

## Staged implementation order

1. Land the API, composite fallback, primitive serialization, and exhaustive
   CPU/fallback tests. Do not wire MLX-LM yet.
2. Land the separate D128+D64 Metal kernel with independent scales and prove
   allocation slope plus synthetic correctness.
3. Wire default-off Kimi K3 expanded-factorized prefill and run model gates.
   Completed through the controlled 128K TP2 gate above.
4. Tune BQ/head sharing only from counters and timing.
5. Add a D512+D64 one-KV-head Steel capacity specialization.
6. Add tile-local affine 8-bit latent/RoPE dequantization; never dequantize a
   full context cache.

This order obtains the 24 GiB win without tying correctness to an unmeasured
kernel and keeps decode unchanged while prefill work proceeds.
