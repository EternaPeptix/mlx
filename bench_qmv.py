#!/usr/bin/env python3
"""Bit-exactness + microbench harness for K3 QMV prefetch.

Usage: bench_qmv.py <config-name> <outdir>
Env gates must be set by the caller (they are latched at static init).
Writes <outdir>/<config-name>.json with per-shape timing and output digests,
and <outdir>/<config-name>_<tag>.npy with raw uint16 bit patterns.
"""
import json
import os
import sys
import time

sys.path.insert(0, "/tmp/k3-prefetch/python")
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

CFG = sys.argv[1]
OUTDIR = sys.argv[2]
os.makedirs(OUTDIR, exist_ok=True)

# (family, M, K, N, bits)
SHAPES = [
    ("rowpair", 8, 7168, 896, 8),
    ("rowpair", 8, 7168, 3072, 8),
    ("rowpair", 8, 7168, 3584, 8),
    ("rowpair", 8, 3584, 7168, 8),
    ("rowpair", 8, 3072, 7168, 8),
    ("triplet", 3, 7168, 18432, 6),
    ("triplet", 3, 7168, 6144, 6),
]

WARMUP = 20
LAUNCHES = 200
REPS = 5

results = {}
for family, M, K, N, bits in SHAPES:
    tag = f"{family}_K{K}_N{N}"
    mx.random.seed(hash((K, N, bits)) % (2**31))
    wf = mx.random.normal((N, K), dtype=mx.float32)
    w, scales, biases = mx.quantize(wf, group_size=64, bits=bits)
    scales = scales.astype(mx.bfloat16)
    biases = biases.astype(mx.bfloat16)
    x = mx.random.normal((1, M, K), dtype=mx.float32).astype(mx.bfloat16)
    mx.eval(w, scales, biases, x)

    def op():
        return mx.quantized_matmul(
            x, w, scales, biases, transpose=True, group_size=64, bits=bits
        )

    y = op()
    mx.eval(y)
    bits_out = np.array(y.view(mx.uint16))
    np.save(os.path.join(OUTDIR, f"{CFG}_{tag}.npy"), bits_out)

    for _ in range(WARMUP):
        mx.eval(op())
    best = float("inf")
    for _ in range(REPS):
        outs = []
        t0 = time.perf_counter()
        for _ in range(LAUNCHES):
            outs.append(op())
        mx.eval(outs)
        dt = time.perf_counter() - t0
        best = min(best, dt / LAUNCHES)
    us = best * 1e6
    nbytes = (
        N * K * bits // 8          # packed weights
        + (N * K // 64) * 2 * 2    # scales + biases (bf16)
        + M * K * 2                # x
        + M * N * 2                # y
    )
    gbs = nbytes / best / 1e9
    results[tag] = {"us_per_launch": us, "gbs": gbs}
    print(f"{CFG:12s} {tag:24s} {us:8.2f} us/launch  {gbs:7.1f} GB/s", flush=True)

with open(os.path.join(OUTDIR, f"{CFG}.json"), "w") as f:
    json.dump(results, f, indent=2)
print("DONE", CFG)
