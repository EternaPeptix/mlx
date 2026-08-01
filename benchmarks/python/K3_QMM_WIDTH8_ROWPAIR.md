# Kimi K3 width-eight QMM row-pair audit

## Decision

Keep and commit the affine-8 row-pair kernel as a **default-off M3 Max
candidate**. It is bit-exact and materially faster on every rank-local dense
shape actually used by Kimi K3 width-eight verification. Do not enable it on
the two-Mac service until the same A/B passes on both M3 Ultra TP2 ranks.

The candidate is selected only by:

```sh
MLX_METAL_K3_AFFINE8_ROWPAIR=1
```

The value must be exactly `0` or `1`. Unset and `0` retain stock MLX. The
dispatch additionally requires all of the following:

- affine quantization, 8 bits, group size 64, and a present affine bias;
- BF16 activations, non-batched weights (`B == 1`), and exactly `M == 8`;
- one of the exact `(K, N)` pairs `(7168, 896)`, `(7168, 3072)`,
  `(7168, 3584)`, `(7168, 10624)`, `(3584, 7168)`, or `(3072, 7168)`.

Widths 1 and 3-7, the affine-2 expert bank, the affine-4 vocabulary head,
other models, and unsupported shapes remain on their existing kernels. In
particular, ordinary one-token decode has zero candidate dispatches.

## Source geometry

The authoritative checkpoint config used for the audit is
`kimi-k3-config.json`, SHA-256
`d041003554810a367bb600d18733976bdd21041bb46e75cc1e27c7b15fe034d0`.
It describes 93 transformer layers, hence 92 sparse layers, and contains:

| Quantization | Config entries |
| --- | ---: |
| affine 8-bit, group 64 | 555 |
| affine 6-bit, group 64 | 582 |
| affine 2-bit, group 128 | 276 |
| affine 4-bit, group 64 | 2 |

The accepted packed MoE-front module is decode-only. At width eight, the
current MLX-LM source fails closed to four separate front calls: shared gate
and up (`7168 -> 3072` twice), router (`7168 -> 896`), and routed latent down
(`7168 -> 3584`). Routed up (`3584 -> 7168`) and shared down
(`3072 -> 7168`) are also unfused at width eight. The production screen below
therefore weights six calls per sparse layer, not the decode-only packed shape.

The `(7168, 10624)` dispatch entry is retained for a separately reviewed
future MLX-LM width-eight packed-front gate. It is not counted as a current
production hit.

## Kernel

Stock `qmv_fast` launches one threadgroup row per verifier position. The new
kernel places two independent verifier rows in one threadgroup and loads each
8-bit quantized weight byte into a register once before applying it to both
rows. Each output preserves stock arithmetic: the same K ownership per lane,
the same FP32 multiply-add order, the same affine bias term, the same
`simd_sum`, and the same final BF16 cast.

The build includes a no-JIT BF16/affine8/group64/row2 instantiation. There is
no affine-4 production instantiation.

## Method

Hardware: Apple M3 Max, 64 GiB, `applegpu_g15s`.

All QMM tests create packed quantized arrays directly; they do not load or
modify a model checkpoint. Timings are synchronized, dependency-serialized
chains over distinct weight banks. Each large projection uses 374-409 MiB of
distinct packed weights; the small router uses 104 MiB, still larger than the
chip's cache. Each decisive A/B alternates stock-first and candidate-first in
fresh processes because the environment selector is read once.

### Current width-eight production shapes

Twelve paired processes per shape, four warmup chains and fifteen measured
chains per process:

| Rank-local call | Calls/layer | Stock median | Row-pair median | Paired speedup | Wins | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| router `7168 -> 896` | 1 | 0.066182 ms | 0.060944 ms | 1.0975x | 11/12 | 24/24 |
| routed down `7168 -> 3584` | 1 | 0.252576 ms | 0.218326 ms | 1.1580x | 12/12 | 24/24 |
| shared gate/up `7168 -> 3072` | 2 | 0.221044 ms | 0.194315 ms | 1.1270x | 12/12 | 24/24 |
| routed up `3584 -> 7168` | 1 | 0.254738 ms | 0.218113 ms | 1.1797x | 12/12 | 24/24 |
| shared down `3072 -> 7168` | 1 | 0.216238 ms | 0.190741 ms | 1.1288x | 12/12 | 24/24 |

Weighted across six calls, the local dense affine-8 component falls from
`1.231823` to `1.076754 ms/sparse-layer` (1.1440x). Across 92 sparse layers,
that is a **14.266 ms width-eight target-call saving on this M3 Max**.

Artifact: `k3_qmm_width8_real_shapes_rowpair_paired_m3max.json`.

### Stock width curve

The corrected production-shape stock sweep gives this M3-Max-equivalent sum
over all 92 sparse layers:

| Width | Affine-8 dense component |
| ---: | ---: |
| 1 | 43.112 ms |
| 3 | 44.142 ms |
| 4 | 51.420 ms |
| 5 | 73.707 ms |
| 6 | 93.593 ms |
| 7 | 102.896 ms |
| 8 | 113.961 ms |

This checkpoint does not reproduce the reported M=3 cliff from MLX issue
3553 for affine-8 K3 shapes; the material rise begins above width four.
Widths 3-7 are deliberately excluded from the candidate because exploratory
row-pair results were shape- and timing-mode-dependent, whereas width eight
won coherently on every production shape.

Artifact: `k3_qmm_real_shapes_width_sweep_m3max.json`.

## Width-eight packed-front follow-up

A production-geometry comparison built one combined packed bank from the same
rows as the four separate calls, in exact output order: shared gate, shared
up, router, routed down. Separate outputs were concatenated before hashing.
The five distinct banks total 385.8 MiB.

| Front implementation | Median |
| --- | ---: |
| Four stock calls plus concatenate | 0.793096 ms |
| One packed row-pair call | 0.640388 ms |

The packed call won 12/12 pairs at a 1.2490x paired median. All 24 BF16
digests were identical:
`c0e862315aebc36e809fc6f4152ffa6b5dacc5b99ab5fe076e138696e3a6e519`.

Artifact: `k3_w8_packed_front_rowpair_paired_m3max.json`.

This does **not** make packed width-eight production-ready by itself. MLX-LM
still needs a fail-closed width-eight contract and tests. Conservatively
excluding the benchmark's concatenate cost, replacing the current four front
QMMs with the packed call projects 11.082 ms saved over 92 layers. Adding the
measured routed-up and shared-down row-pair savings yields 16.798 ms per
width-eight call on this M3 Max. Including the explicitly requested
concatenate baseline gives 19.764 ms.

## Affine-2 expert path

K3's selected experts are affine-2/group-128 gather-QMVs, not dense QMV rows.
Gate/up are `3584 -> 1536` twice and down is `1536 -> 3584`, with 16 selected
experts per token. Verifier width increases the gather batch to 128 expert
slots; it does not make `M == 8` inside the gather kernel, and selected rows
generally address different expert weights. The affine-8 row-pair therefore
cannot apply.

A synthetic 128-expert, dependency-serialized, cache-resistant sweep measured
the stock expert component at 32.431 ms for width one and 196.997 ms for width
eight when multiplied over 92 layers on M3 Max. These are diagnostic
M3-Max-equivalent kernel sums, not additive predictions for the optimized M3
Ultra TP2 runtime: ordinary decode uses separate fused expert kernels.

Six paired processes with the affine-8 flag disabled/enabled produced equal
digests for both expert shapes at widths one and eight. The width-eight paired
ratios were 1.0449x for gate/up and 1.0033x for down, consistent with process
noise around an identical gather-QMV dispatch; the core shape/bit gate proves
the code path is unchanged.

Artifacts: `k3_affine2_expert_width_m3max.json` and
`k3_affine2_expert_width_unaffected_paired_m3max.json`.

## Affine-4 vocabulary-head rejection

The TP2 local vocabulary head is affine-4/group-64,
`7168 -> 81920`, at width eight. A temporary exact row-pair prototype was
screened over two distinct 315 MiB banks and then removed:

| Head kernel | Median |
| --- | ---: |
| Stock | 3.912979 ms |
| Row-pair prototype | 4.097281 ms |

The candidate was bit-exact but regressed by 4.1% at the paired median and won
only 1/12 pairs. No vocabulary dispatch, environment flag, or affine-4 kernel
instantiation remains in the committed source. A fused local-argmax design is
a different, still-open optimization axis.

Artifact: `k3_vocab_width8_rowpair_paired_m3max.json`.

## Model-level estimate and gates

The candidate's ordinary decode impact is exactly **0 ms/token** by dispatch
construction (`M == 8` is mandatory).

For width-eight verification, the current-source M3 Max projection is
**-14.266 ms/target call**. The measured TP2 target call is 255.13 ms. If
50-100% of the M3 Max saving transfers to M3 Ultra, that sensitivity range is
approximately 248.00-240.86 ms per target call. With an 8 ms draft, the mean
emitted-token threshold for 17 tok/s would fall from 4.473 to approximately
4.352-4.231. These are projections, not M3 Ultra measurements.

Required promotion gates:

1. Build this exact commit on both M3 Ultra ranks.
2. Repeat the cache-resistant per-shape stock/candidate A/B on each rank.
3. Run the real TP2 width-eight target verifier with fixed checkpoint, prompt,
   cache state, JACCL rails, and output/cache digest comparison.
4. Run ordinary width-one control and widths three through seven with the
   selector enabled to prove zero behavioral and timing change.
5. Treat packed-front MLX-LM promotion as a separate change with its own exact
   full-layer and end-to-end tests.

## Validation

- No-JIT Metal build: `python setup.py build_ext --inplace -j8` passed.
- Upstream targeted tests passed: `test_qmv`, `test_gather_qmm`, and
  `test_gather_qmm_sorted`.
- All decisive stock/candidate output digests were byte-identical.
- A matching-shape malformed selector raised
  `ValueError: MLX_METAL_K3_AFFINE8_ROWPAIR must be exactly 0 or 1`.
- `git diff --check` passed.

No live runner, service, network interface, checkpoint cache, or model file was
read or modified during this audit.

Upstream reference: <https://github.com/ml-explore/mlx/issues/3553>.
