"""Cache-resistant Kimi K3 TP2 affine-2 expert gather-QMV benchmark.

The selected experts use a different primitive from K3's dense affine-8
projections: ``gather_qmm`` routes to gather-QMV because every expert matrix
sees one row, while verifier width increases the batch of expert selections.
This benchmark models the rank-local gate/up and down geometries without
loading a checkpoint.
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
class ExpertProjection:
    name: str
    input_width: int
    output_width: int
    multiplicity: int
    layer_count: int = 92
    bits: int = 2
    group_size: int = 128


PROJECTIONS = (
    ExpertProjection("gate_up", 3584, 1536, 2),
    ExpertProjection("down", 1536, 3584, 1),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", default="1,3,4,5,6,7,8")
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--trials", type=int, default=11)
    parser.add_argument("--touched-pool-mib", type=int, default=256)
    parser.add_argument("--max-banks", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2219)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def _bytes_per_expert(spec: ExpertProjection) -> int:
    packed = spec.output_width * spec.input_width * spec.bits // 8
    groups = spec.output_width * (spec.input_width // spec.group_size)
    return packed + 2 * groups * 2


def _make_bank(spec: ExpertProjection, experts: int, bank: int):
    packed_width = spec.input_width * spec.bits // 32
    packed_count = experts * spec.output_width * packed_width
    weight = mx.arange(
        bank * packed_count,
        (bank + 1) * packed_count,
        dtype=mx.uint32,
    ).reshape(experts, spec.output_width, packed_width)
    group_shape = (
        experts,
        spec.output_width,
        spec.input_width // spec.group_size,
    )
    scales = mx.full(group_shape, 0.0078125 + bank / 65536, dtype=mx.bfloat16)
    biases = mx.full(group_shape, -0.125 + bank / 1024, dtype=mx.bfloat16)
    return weight, scales, biases


def _make_call_inputs(
    spec: ExpertProjection,
    width: int,
    experts: int,
    top_k: int,
    bank: int,
    seed: int,
):
    mx.random.seed(seed + width * 257 + bank)
    token_inputs = mx.random.uniform(
        low=-1.0,
        high=1.0,
        shape=(width, spec.input_width),
    ).astype(mx.bfloat16)
    expert_ids = [
        (bank * 17 + token * top_k + slot) % experts
        for token in range(width)
        for slot in range(top_k)
    ]
    indices = mx.array(expert_ids, dtype=mx.uint32).reshape(1, width, top_k)
    if indices.size >= 64:
        flat_indices = indices.flatten()
        order = mx.argsort(flat_indices)
        x = token_inputs[order // top_k].reshape(width * top_k, 1, spec.input_width)
        indices = flat_indices[order]
        sorted_indices = True
    else:
        x = token_inputs.reshape(1, width, 1, 1, spec.input_width)
        sorted_indices = False
    return x, indices, sorted_indices


def _chain(inputs, banks, spec: ExpertProjection, order: list[int]):
    dependency = None
    for index in order:
        x, indices, sorted_indices = inputs[index]
        if dependency is not None:
            x = mx.depends(x, dependency)
        weight, scales, biases = banks[index]
        dependency = mx.gather_qmm(
            x,
            weight,
            scales,
            biases,
            rhs_indices=indices,
            transpose=True,
            group_size=spec.group_size,
            bits=spec.bits,
            mode="affine",
            sorted_indices=sorted_indices,
        )
    assert dependency is not None
    return dependency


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


def _bench_projection(spec: ExpertProjection, args: argparse.Namespace, widths):
    per_expert = _bytes_per_expert(spec)
    banks = [_make_bank(spec, args.experts, bank) for bank in range(args.max_banks)]
    mx.eval([array for bank in banks for array in bank])
    mx.synchronize()
    result = {
        "projection": asdict(spec),
        "experts_in_synthetic_bank": args.experts,
        "bytes_per_expert": per_expert,
        "allocated_weight_pool_bytes": per_expert * args.experts * len(banks),
        "widths": {},
    }
    target_touched = args.touched_pool_mib * 1024 * 1024
    for width in widths:
        unique_experts = min(args.experts, width * args.top_k)
        touched_per_bank = unique_experts * per_expert
        bank_count = min(
            args.max_banks,
            max(2, math.ceil(target_touched / touched_per_bank)),
        )
        call_inputs = [
            _make_call_inputs(
                spec, width, args.experts, args.top_k, bank, args.seed
            )
            for bank in range(bank_count)
        ]
        mx.eval([array for parts in call_inputs for array in parts[:2]])
        orders = []
        for trial in range(args.warmup + args.trials):
            shift = (trial * 5 + width) % bank_count
            order = list(range(shift, bank_count)) + list(range(shift))
            if trial % 2:
                order.reverse()
            orders.append(order)
        samples = []
        digest = None
        for trial, order in enumerate(orders):
            output = _chain(call_inputs, banks, spec, order)
            started = time.perf_counter_ns()
            mx.eval(output)
            mx.synchronize()
            elapsed_ms = (time.perf_counter_ns() - started) / 1e6 / bank_count
            if trial >= args.warmup:
                samples.append(elapsed_ms)
            if digest is None:
                digest = hashlib.sha256(bytes(output)).hexdigest()
        width_result = _summary(samples)
        width_result.update(
            {
                "samples_ms_per_gather": samples,
                "output_sha256": digest,
                "bank_count": bank_count,
                "unique_experts_per_bank": unique_experts,
                "touched_weight_pool_bytes": touched_per_bank * bank_count,
                "sorted_indices": width * args.top_k >= 64,
            }
        )
        result["widths"][str(width)] = width_result
    del banks
    gc.collect()
    mx.clear_cache()
    return result


def main() -> None:
    args = _parse_args()
    widths = [int(value) for value in args.widths.split(",")]
    if not widths or any(width < 1 for width in widths):
        raise ValueError("widths must be positive integers")
    if args.top_k < 1 or args.top_k > args.experts:
        raise ValueError("top-k must be between 1 and experts")
    result = {
        "schema": "k3-affine2-expert-width/v1",
        "device": mx.device_info(),
        "protocol": {
            "dependency_serialized": True,
            "cache_resistant_distinct_weight_banks": True,
            "sort_excluded_from_timing": True,
            "widths": widths,
            "top_k": args.top_k,
            "warmup_chains": args.warmup,
            "measured_chains": args.trials,
            "target_touched_pool_mib": args.touched_pool_mib,
            "max_banks": args.max_banks,
            "seed": args.seed,
        },
        "results": [
            _bench_projection(spec, args, widths) for spec in PROJECTIONS
        ],
    }
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(serialized, end="")
    if args.json_out is not None:
        args.json_out.write_text(serialized, encoding="utf-8")


if __name__ == "__main__":
    main()
