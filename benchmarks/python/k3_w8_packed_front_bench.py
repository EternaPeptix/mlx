"""Compare K3 W8's four stock MoE-front launches with one packed launch."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import mlx.core as mx


INPUT_WIDTH = 7168
WIDTH = 8
GROUP_SIZE = 64
BITS = 8
# Match PackedK3MoEFront's output order exactly.
OUTPUT_PARTS = (
    ("shared_gate", 3072),
    ("shared_up", 3072),
    ("router_gate", 896),
    ("routed_down", 3584),
)
OUTPUT_WIDTH = sum(width for _, width in OUTPUT_PARTS)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("separate", "packed"), required=True)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--cache-pool-mib", type=int, default=384)
    parser.add_argument("--max-banks", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1626)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def _quantized_nbytes() -> int:
    packed = OUTPUT_WIDTH * INPUT_WIDTH * BITS // 8
    groups = OUTPUT_WIDTH * (INPUT_WIDTH // GROUP_SIZE)
    return packed + 2 * groups * 2


def _make_bank(bank: int):
    packed_width = INPUT_WIDTH * BITS // 32
    packed_count = OUTPUT_WIDTH * packed_width
    weight = mx.arange(
        bank * packed_count,
        (bank + 1) * packed_count,
        dtype=mx.uint32,
    ).reshape(OUTPUT_WIDTH, packed_width)
    group_shape = (OUTPUT_WIDTH, INPUT_WIDTH // GROUP_SIZE)
    scales = mx.full(group_shape, 0.0078125 + bank / 65536, dtype=mx.bfloat16)
    biases = mx.full(group_shape, -0.125 + bank / 1024, dtype=mx.bfloat16)
    return weight, scales, biases


def _qmm(x, weight, scales, biases):
    return mx.quantized_matmul(
        x,
        weight,
        scales,
        biases,
        transpose=True,
        group_size=GROUP_SIZE,
        bits=BITS,
        mode="affine",
    )


def _front(x, bank, variant: str):
    weight, scales, biases = bank
    if variant == "packed":
        return _qmm(x, weight, scales, biases)
    outputs = []
    start = 0
    for _, width in OUTPUT_PARTS:
        end = start + width
        outputs.append(
            _qmm(x, weight[start:end], scales[start:end], biases[start:end])
        )
        start = end
    return mx.concatenate(outputs, axis=-1)


def _chain(inputs, banks, order, variant: str):
    dependency = None
    for index in order:
        x = inputs[index]
        if dependency is not None:
            x = mx.depends(x, dependency)
        dependency = _front(x, banks[index], variant)
    assert dependency is not None
    return dependency


def _summary(samples):
    ordered = sorted(samples)
    return {
        "median_ms": statistics.median(ordered),
        "mean_ms": statistics.mean(ordered),
        "minimum_ms": ordered[0],
        "p10_ms": ordered[int(0.10 * (len(ordered) - 1))],
        "p90_ms": ordered[int(0.90 * (len(ordered) - 1))],
        "maximum_ms": ordered[-1],
    }


def main() -> None:
    args = _parse_args()
    bytes_per_bank = _quantized_nbytes()
    bank_count = min(
        args.max_banks,
        max(2, math.ceil(args.cache_pool_mib * 1024 * 1024 / bytes_per_bank)),
    )
    banks = [_make_bank(bank) for bank in range(bank_count)]
    mx.eval([array for bank in banks for array in bank])
    inputs = []
    for bank in range(bank_count):
        mx.random.seed(args.seed + bank)
        inputs.append(
            mx.random.uniform(
                low=-1.0,
                high=1.0,
                shape=(WIDTH, INPUT_WIDTH),
            ).astype(mx.bfloat16)
        )
    mx.eval(inputs)
    mx.synchronize()
    orders = []
    for trial in range(args.warmup + args.trials):
        shift = (trial * 3 + WIDTH) % bank_count
        order = list(range(shift, bank_count)) + list(range(shift))
        if trial % 2:
            order.reverse()
        orders.append(order)
    samples = []
    digest = None
    for trial, order in enumerate(orders):
        output = _chain(inputs, banks, order, args.variant)
        started = time.perf_counter_ns()
        mx.eval(output)
        mx.synchronize()
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6 / bank_count
        if trial >= args.warmup:
            samples.append(elapsed_ms)
        if digest is None:
            digest = hashlib.sha256(bytes(output)).hexdigest()
    result = {
        "schema": "k3-w8-packed-front/v1",
        "device": mx.device_info(),
        "variant": args.variant,
        "geometry": {
            "input_width": INPUT_WIDTH,
            "output_width": OUTPUT_WIDTH,
            "width": WIDTH,
            "output_parts": list(OUTPUT_PARTS),
            "bits": BITS,
            "group_size": GROUP_SIZE,
        },
        "protocol": {
            "dependency_serialized": True,
            "cache_resistant_distinct_weight_banks": True,
            "bank_count": bank_count,
            "quantized_bytes_per_bank": bytes_per_bank,
            "weight_pool_bytes": bank_count * bytes_per_bank,
            "warmup_chains": args.warmup,
            "measured_chains": args.trials,
            "seed": args.seed,
        },
        "timing": _summary(samples),
        "samples_ms_per_front": samples,
        "output_sha256": digest,
    }
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(serialized, end="")
    if args.json_out is not None:
        args.json_out.write_text(serialized, encoding="utf-8")
    del banks
    gc.collect()
    mx.clear_cache()


if __name__ == "__main__":
    main()
