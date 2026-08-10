# K3 affine2 grouped-scale cache result

Status: passed local exactness and paired timing; pending real-weight M3 Ultra
and TP2 validation.

This clean candidate is based directly on the B6 core commit `b8bcc98e`. It
does not contain the rejected mixed-tail or BN64 experiments.

The default-off kernel caches each BF16 affine2 scale and its derived
`-2 * scale` bias in thread-local state across the four BK32 reduction tiles
covered by one group-size-128 quantization group. It preserves dequantization,
MMA, and accumulation order. Enable it with:

```text
MLX_METAL_K3_AFFINE2_SCALE_CACHE=1
```

The prototype compiled in the no-JIT Metal build, and all focused affine2
tests passed with exact control/candidate/stored-bias parity. Its complete
4,096-token top-k-8 gate/up/SiTU/down M3 Max benchmark used production-shape
packed banks and K-varying scales.

| Metric | Control | Scale-cache candidate |
| --- | ---: | ---: |
| Median triplet time | 143.881 ms | 140.920 ms |
| Median paired speedup |  | 1.0209x |
| Mean paired speedup |  | 1.0225x |
| Candidate wins |  | 21 / 21 |
| BF16 digest parity |  | exact |

The longer incremental gate required at least 1.01x median, 14/21 wins, and
exact output; it passed. This is not yet evidence of a 300 tok/s fleet result.
Production B6 remains untouched until real weights on an M3 Ultra and then TP2
A/B/A confirm the improvement.

After transplanting only the candidate onto clean B6 commit `b8bcc98e`, the
fresh build passed all 10 focused tests. A new nine-pair benchmark remained
exact, won 9/9 pairs, and measured a 1.0339x median paired speedup. This proves
the gain does not depend on the rejected experiment commits.

Artifacts:

- `../k3_prefill_300_frontier_20260809/scale-cache-triplet-m3max-9p.json`
- `../k3_prefill_300_frontier_20260809/scale-cache-triplet-m3max-21p.json`
- `../k3_prefill_300_frontier_20260809/scale-cache-clean-b6-m3max-9p.json`
