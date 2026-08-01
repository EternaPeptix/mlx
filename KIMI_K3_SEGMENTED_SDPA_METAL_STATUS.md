# Kimi K3 bounded segmented SDPA Metal status

This branch contains an integrated, exact-geometry Metal prototype for Kimi K3
DSpark attention. It remains opt-in inaccessible to MLX-LM because the public
capability list intentionally contains only `composite_v1`, not
`bounded_memory_metal_v1`.

## Implementation

- BF16 inputs and output: `q=[1,64,7,64]`, `k0/v0=[1,16,S,64]`,
  `k1/v1=[1,16,7,64]`, `scale=0.125`.
- Four fixed context splits and 32-token K/V tiles.
- Pass one dispatches 16 x 4 threadgroups of 896 threads. Each K/V tile is
  loaded once into 8 KiB of threadgroup memory and reused by four GQA heads at
  all seven query positions.
- Online maxima, denominators, and value accumulators are FP32.
- Pass two merges the four partial softmax triples and writes BF16 output.
- The fixed FP32 partial workspace is 473,088 bytes; output is 57,344 bytes.
- Capacity-backed sequence slices retain their actual strides. Inputs are
  copied only when the last-dimension stride is not one.
- CPU, unsupported shapes/dtypes/scales, transforms, and gradient tracing use
  the exact portable composite fallback.

## Local gates

The full MLX build passed. Sixteen focused tests passed, covering explicit
concatenation equivalence, BF16 production geometry, tile and split boundaries,
adversarial bank dominance, capacity-backed slices, compile, vmap, gradient
fallback, CPU fallback, mixed dtype, and validation errors.

Measured allocator delta was 538,624 bytes at every tested context length:

| Context | Allocator delta |
|---:|---:|
| 512 | 538,624 B |
| 8,192 | 538,624 B |
| 131,072 | 538,624 B |
| 1,048,569 | 538,624 B |

The expected workspace plus output is 530,432 bytes; the remaining 8,192 bytes
are allocator rounding. There is no context-length-dependent output workspace.

## Why capability promotion is withheld

Local M3 Max timing did not clear the performance gate against concatenation
plus MLX SDPA:

| Context | Segmented p50 | Reference p50 | Relative speed |
|---:|---:|---:|---:|
| 512 | 0.326 ms | 0.327 ms | 1.001x |
| 8,192 | 2.089 ms | 1.292 ms | 0.619x |
| 131,072 | 16.043 ms | 15.108 ms | 0.942x |

The allocator goal is proven locally, but M3 Ultra p50/p95 screening and
model-level proposal/acceptance checks have not run. Advertising
`bounded_memory_metal_v1` before those gates would allow the MLX-LM opt-in to
select a path that is currently slower at representative contexts. The next
iteration should screen split counts 2/4/8 on M3 Ultra and promote the token
only after the winning variant clears those remaining gates.
