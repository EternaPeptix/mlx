#!/usr/bin/env python3
"""Focused triplet-only microbench (more rounds, min-of-N) for noisy machines."""
import json
import os
import sys
import time

sys.path.insert(0, "/tmp/k3-prefetch/python")
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

CFG, OUTDIR = sys.argv[1], sys.argv[2]
os.makedirs(OUTDIR, exist_ok=True)
SHAPES = [("triplet", 3, 7168, 18432, 6), ("triplet", 3, 7168, 6144, 6)]
WARMUP, LAUNCHES, REPS = 30, 100, 12

results = {}
for family, M, K, N, bits in SHAPES:
    tag = f"{family}_K{K}_N{N}"
    mx.random.seed(hash((K, N, bits)) % (2**31))
    w, scales, biases = mx.quantize(
        mx.random.normal((N, K), dtype=mx.float32), group_size=64, bits=bits
    )
    scales, biases = scales.astype(mx.bfloat16), biases.astype(mx.bfloat16)
    x = mx.random.normal((1, M, K), dtype=mx.float32).astype(mx.bfloat16)
    mx.eval(w, scales, biases, x)

    def op():
        return mx.quantized_matmul(
            x, w, scales, biases, transpose=True, group_size=64, bits=bits
        )

    y = op()
    mx.eval(y)
    np.save(os.path.join(OUTDIR, f"{CFG}_{tag}.npy"), np.array(y.view(mx.uint16)))

    for _ in range(WARMUP):
        mx.eval(op())
    best = float("inf")
    for _ in range(REPS):
        outs = []
        t0 = time.perf_counter()
        for _ in range(LAUNCHES):
            outs.append(op())
        mx.eval(outs)
        best = min(best, (time.perf_counter() - t0) / LAUNCHES)
    nbytes = N * K * bits // 8 + (N * K // 64) * 4 + M * K * 2 + M * N * 2
    results[tag] = {"us_per_launch": best * 1e6, "gbs": nbytes / best / 1e9}
    print(f"{CFG:12s} {tag:22s} {best*1e6:8.2f} us {nbytes/best/1e9:7.1f} GB/s")

with open(os.path.join(OUTDIR, f"{CFG}.json"), "w") as f:
    json.dump(results, f, indent=2)
