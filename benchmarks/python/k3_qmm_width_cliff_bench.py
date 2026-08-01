"""Cache-resistant Kimi K3 small-M affine QMM benchmark.

This benchmark models the rank-local dense projections exercised by a TP2
Kimi K3 target verification call.  It deliberately evaluates dependency-
ordered chains over enough distinct quantized weight buffers to exceed the
system-level cache.  Timing a single hot weight repeatedly materially
understates the memory traffic that dominates the 93-layer target.

The script creates packed quantized arrays directly.  It does not load or
modify a model checkpoint.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx


@dataclass(frozen=True)
class Projection:
    name: str
    input_width: int
    output_width: int
    bits: int
    group_size: int
    layer_count: int
    multiplicity: int
    note: str


# These are the post-TP2 dimensions actually dispatched by target verification.
# The accepted packed MoE front is decode-only and fails closed when the token
# width is greater than one.  Width-eight therefore executes the router gate,
# routed latent down, and two shared fronts separately.  Routed up and shared
# down are likewise unfused at width eight.  The five shapes below represent
# all six affine-8/group-64 calls in each of K3's 92 sparse layers.
PROJECTIONS = (
    Projection(
        "router_gate",
        7168,
        896,
        8,
        64,
        92,
        1,
        "MoE router logits",
    ),
    Projection(
        "routed_expert_down",
        7168,
        3584,
        8,
        64,
        92,
        1,
        "hidden to routed latent",
    ),
    Projection(
        "shared_expert_front",
        7168,
        3072,
        8,
        64,
        92,
        2,
        "separate shared gate and up projections",
    ),
    Projection(
        "routed_expert_up",
        3584,
        7168,
        8,
        64,
        92,
        1,
        "routed latent to hidden",
    ),
    Projection(
        "shared_expert_down",
        3072,
        7168,
        8,
        64,
        92,
        1,
        "TP2 shared expert intermediate to hidden",
    ),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", default="1,2,3,8")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--cache-pool-mib", type=int, default=256)
    parser.add_argument("--max-banks", type=int, default=16)
    parser.add_argument("--seed", type=int, default=3553)
    parser.add_argument("--projection", action="append")
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def _quantized_nbytes(spec: Projection) -> int:
    packed = spec.output_width * spec.input_width * spec.bits // 8
    groups = spec.output_width * (spec.input_width // spec.group_size)
    # Both affine scale and zero-point bias use the activation dtype (BF16).
    return packed + 2 * groups * 2


def _make_bank(spec: Projection, bank: int):
    packed_width = spec.input_width * spec.bits // 32
    packed_count = spec.output_width * packed_width
    # Direct packed construction avoids a full BF16 source matrix.  Different
    # offsets keep banks physically and numerically distinct.
    weight = mx.arange(
        bank * packed_count,
        (bank + 1) * packed_count,
        dtype=mx.uint32,
    ).reshape(spec.output_width, packed_width)
    group_shape = (spec.output_width, spec.input_width // spec.group_size)
    scale = mx.full(group_shape, 0.0078125 + bank / 65536, dtype=mx.bfloat16)
    bias = mx.full(group_shape, -0.125 + bank / 1024, dtype=mx.bfloat16)
    return weight, scale, bias


def _summary(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {
        "median_ms": statistics.median(ordered),
        "mean_ms": statistics.mean(ordered),
        "minimum_ms": ordered[0],
        "p10_ms": ordered[int(0.10 * (len(ordered) - 1))],
        "p90_ms": ordered[int(0.90 * (len(ordered) - 1))],
        "maximum_ms": ordered[-1],
    }


def _chain(
    inputs: list[mx.array],
    banks: list[tuple[mx.array, mx.array, mx.array]],
    spec: Projection,
    order: list[int],
) -> mx.array:
    dependency = None
    for index in order:
        x = inputs[index]
        if dependency is not None:
            x = mx.depends(x, dependency)
        weight, scale, bias = banks[index]
        dependency = mx.quantized_matmul(
            x,
            weight,
            scale,
            bias,
            transpose=True,
            group_size=spec.group_size,
            bits=spec.bits,
            mode="affine",
        )
    assert dependency is not None
    return dependency


def _bench_projection(
    spec: Projection,
    widths: list[int],
    *,
    warmup: int,
    trials: int,
    target_pool_bytes: int,
    max_banks: int,
    seed: int,
) -> dict:
    bytes_per_bank = _quantized_nbytes(spec)
    bank_count = min(
        max_banks,
        max(2, math.ceil(target_pool_bytes / bytes_per_bank)),
    )
    banks = [_make_bank(spec, bank) for bank in range(bank_count)]
    mx.eval([array for bank in banks for array in bank])
    mx.synchronize()

    result = {
        "projection": asdict(spec),
        "quantized_bytes_per_bank": bytes_per_bank,
        "bank_count": bank_count,
        "weight_pool_bytes": bank_count * bytes_per_bank,
        "widths": {},
    }
    for width in widths:
        mx.random.seed(seed + width)
        inputs = [
            mx.random.uniform(
                low=-1.0,
                high=1.0,
                shape=(width, spec.input_width),
            ).astype(mx.bfloat16)
            for _ in range(bank_count)
        ]
        mx.eval(inputs)

        orders = []
        for trial in range(warmup + trials):
            # Deterministic coprime rotations prevent one bank from always
            # occupying the same position in the dependency chain.
            shift = (trial * 3 + width) % bank_count
            order = list(range(shift, bank_count)) + list(range(shift))
            if trial % 2:
                order.reverse()
            orders.append(order)

        samples = []
        digest = None
        for trial, order in enumerate(orders):
            output = _chain(inputs, banks, spec, order)
            started = time.perf_counter_ns()
            mx.eval(output)
            mx.synchronize()
            elapsed_ms = (time.perf_counter_ns() - started) / 1e6 / bank_count
            if trial >= warmup:
                samples.append(elapsed_ms)
            if digest is None:
                digest = hashlib.sha256(bytes(output)).hexdigest()

        width_result = _summary(samples)
        width_result["samples_ms_per_qmm"] = samples
        width_result["output_sha256"] = digest
        result["widths"][str(width)] = width_result

    m1 = result["widths"].get("1")
    if m1 is not None:
        base = m1["median_ms"]
        for width, width_result in result["widths"].items():
            width_result["ratio_vs_m1"] = width_result["median_ms"] / base
            width_result["efficiency_vs_sequential"] = (
                int(width) * base / width_result["median_ms"]
            )

    del banks
    gc.collect()
    mx.clear_cache()
    return result


def main() -> None:
    args = _parse_args()
    widths = [int(value) for value in args.widths.split(",")]
    if not widths or any(width < 1 for width in widths):
        raise ValueError("widths must be positive integers")
    requested = set(args.projection or [spec.name for spec in PROJECTIONS])
    specs = [spec for spec in PROJECTIONS if spec.name in requested]
    unknown = requested - {spec.name for spec in specs}
    if unknown:
        raise ValueError(f"unknown projections: {sorted(unknown)!r}")

    result = {
        "schema": "k3-qmm-width-cliff/v1",
        "device": mx.device_info(),
        "protocol": {
            "dependency_serialized": True,
            "cache_resistant_distinct_weight_banks": True,
            "widths": widths,
            "warmup_chains": args.warmup,
            "measured_chains": args.trials,
            "target_cache_pool_mib": args.cache_pool_mib,
            "max_banks": args.max_banks,
            "seed": args.seed,
        },
        "results": [],
    }
    for spec in specs:
        result["results"].append(
            _bench_projection(
                spec,
                widths,
                warmup=args.warmup,
                trials=args.trials,
                target_pool_bytes=args.cache_pool_mib * 1024 * 1024,
                max_banks=args.max_banks,
                seed=args.seed,
            )
        )

    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(serialized, end="")
    if args.json_out is not None:
        args.json_out.write_text(serialized, encoding="utf-8")


if __name__ == "__main__":
    main()
