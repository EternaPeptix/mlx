# Copyright © 2026 Apple Inc.

import argparse
import gc
import json
import math
import statistics
import time

import mlx.core as mx

SPLITS = 4
PARTIAL_BYTES = SPLITS * 1 * 64 * 7 * (64 + 1 + 1) * 4
OUTPUT_BYTES = 1 * 64 * 7 * 64 * 2


def make_inputs(context_length):
    shapes = (
        (1, 64, 7, 64),
        (1, 16, context_length, 64),
        (1, 16, context_length, 64),
        (1, 16, 7, 64),
        (1, 16, 7, 64),
    )
    inputs = tuple(mx.zeros(shape, dtype=mx.bfloat16) for shape in shapes)
    mx.eval(*inputs)
    mx.synchronize()
    return inputs


def segmented(inputs):
    return mx.fast.segmented_scaled_dot_product_attention(*inputs, scale=0.125)


def concatenated(inputs):
    q, k0, v0, k1, v1 = inputs
    k = mx.concatenate((k0, k1), axis=2)
    v = mx.concatenate((v0, v1), axis=2)
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)


def percentile(values, probability):
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(probability * len(ordered)) - 1)
    return ordered[index]


def measure(context_length, warmup, iterations, include_reference):
    inputs = make_inputs(context_length)
    for _ in range(warmup):
        mx.eval(segmented(inputs))
    mx.synchronize()
    mx.clear_cache()

    baseline = mx.get_active_memory()
    mx.reset_peak_memory()
    output = segmented(inputs)
    mx.eval(output)
    mx.synchronize()
    allocator_delta = mx.get_peak_memory() - baseline

    segmented_times = []
    for _ in range(iterations):
        start = time.perf_counter()
        mx.eval(segmented(inputs))
        mx.synchronize()
        segmented_times.append(time.perf_counter() - start)

    result = {
        "context_length": context_length,
        "allocator_delta_bytes": allocator_delta,
        "fixed_workspace_plus_output_bytes": PARTIAL_BYTES + OUTPUT_BYTES,
        "segmented_p50_ms": 1000 * statistics.median(segmented_times),
        "segmented_p95_ms": 1000 * percentile(segmented_times, 0.95),
    }
    if include_reference:
        for _ in range(warmup):
            mx.eval(concatenated(inputs))
        mx.synchronize()
        reference_times = []
        for _ in range(iterations):
            start = time.perf_counter()
            mx.eval(concatenated(inputs))
            mx.synchronize()
            reference_times.append(time.perf_counter() - start)
        result.update(
            {
                "reference_p50_ms": 1000 * statistics.median(reference_times),
                "reference_p95_ms": 1000 * percentile(reference_times, 0.95),
                "p50_speedup": statistics.median(reference_times)
                / statistics.median(segmented_times),
            }
        )

    del output, inputs
    gc.collect()
    mx.clear_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", default="512,8192,131072")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--include-reference", action="store_true")
    parser.add_argument("--include-1m", action="store_true")
    args = parser.parse_args()

    lengths = [int(length) for length in args.lengths.split(",")]
    if args.include_1m and 1048569 not in lengths:
        lengths.append(1048569)
    print(
        json.dumps(
            {
                "capabilities": list(
                    mx.fast.segmented_scaled_dot_product_attention_capabilities()
                ),
                "results": [
                    measure(
                        length,
                        args.warmup,
                        args.iterations,
                        args.include_reference,
                    )
                    for length in lengths
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
