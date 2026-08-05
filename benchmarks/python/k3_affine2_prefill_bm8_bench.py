"""Benchmark Kimi K3 TP2 affine-2 prefill on a recorded route distribution."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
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


PROJECTIONS = (
    Projection("gate_up", 3584, 1536),
    Projection("down", 1536, 3584),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--route-jsonl", type=Path, required=True)
    parser.add_argument("--record", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def _load_counts(path: Path, record_index: int) -> tuple[dict, list[int]]:
    if record_index < 0:
        raise ValueError("record must be non-negative")
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index == record_index:
                record = json.loads(line)
                break
        else:
            raise ValueError(f"route record {record_index} not found")
    counts = record["expert_counts"]
    if (
        len(counts) != record["num_experts"]
        or sum(counts) != record["total_routes"]
        or record["top_k"] != 16
    ):
        raise ValueError("route record violates the Kimi K3 profiling contract")
    return record, counts


def _segment_stats(counts: list[int], bm: int) -> dict[str, float | int]:
    indices = [expert for expert, count in enumerate(counts) for _ in range(count)]
    segments = 0
    for start in range(0, len(indices), bm):
        tile = indices[start : start + bm]
        segments += 1 + sum(a != b for a, b in zip(tile, tile[1:]))
    capacity = segments * bm
    return {
        "bm": bm,
        "segments": segments,
        "row_capacity": capacity,
        "row_utilization": len(indices) / capacity,
    }


def _summary(samples: list[float]) -> dict[str, float | list[float]]:
    ordered = sorted(samples)
    return {
        "median_ms": statistics.median(ordered),
        "mean_ms": statistics.mean(ordered),
        "minimum_ms": ordered[0],
        "maximum_ms": ordered[-1],
        "samples_ms": samples,
    }


def _bench_projection(
    projection: Projection,
    counts: list[int],
    warmup: int,
    trials: int,
) -> dict:
    experts = len(counts)
    routes = sum(counts)
    packed_width = projection.input_width * 2 // 32
    weight = mx.zeros(
        (experts, projection.output_width, packed_width), dtype=mx.uint32
    )
    scales = mx.full(
        (
            experts,
            projection.output_width,
            projection.input_width // 128,
        ),
        0.0078125,
        dtype=mx.bfloat16,
    )
    x = mx.full(
        (routes, 1, projection.input_width), 0.03125, dtype=mx.bfloat16
    )
    indices = mx.concatenate(
        [mx.full((count,), expert) for expert, count in enumerate(counts) if count]
    ).astype(mx.uint32)
    mx.eval(weight, scales, x, indices)
    mx.synchronize()

    samples = []
    digest = None
    for trial in range(warmup + trials):
        output = mx.gather_qmm(
            x,
            weight,
            scales,
            rhs_indices=indices,
            transpose=True,
            group_size=128,
            bits=2,
            mode="affine2",
            sorted_indices=True,
        )
        started = time.perf_counter_ns()
        mx.eval(output)
        mx.synchronize()
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        if trial >= warmup:
            samples.append(elapsed_ms)
        if digest is None:
            digest = hashlib.sha256(bytes(output)).hexdigest()

    result = {
        "projection": asdict(projection),
        "weight_bytes": weight.nbytes,
        "scale_bytes": scales.nbytes,
        "input_bytes": x.nbytes,
        "output_bytes": output.nbytes,
        "output_sha256": digest,
        **_summary(samples),
    }
    del output, indices, x, scales, weight
    gc.collect()
    mx.clear_cache()
    return result


def main() -> None:
    args = _parse_args()
    if args.warmup < 1 or args.trials < 1:
        raise ValueError("warmup and trials must be positive")
    record, counts = _load_counts(args.route_jsonl, args.record)
    enabled = os.environ.get("MLX_METAL_K3_AFFINE2_GATHER_BM8", "0")
    if enabled not in ("0", "1"):
        raise ValueError("MLX_METAL_K3_AFFINE2_GATHER_BM8 must be 0 or 1")
    result = {
        "schema": "k3-affine2-prefill-bm8/v1",
        "candidate_enabled": enabled == "1",
        "device": mx.device_info(),
        "route": {
            "source": str(args.route_jsonl),
            "record": args.record,
            "layer_index": record["layer_index"],
            "experts": record["num_experts"],
            "routes": record["total_routes"],
            "tokens": record["tokens"],
            "top_k": record["top_k"],
            "counts_sha256": record["expert_counts_sha256"],
            "bm8": _segment_stats(counts, 8),
            "bm16": _segment_stats(counts, 16),
        },
        "protocol": {
            "warmup": args.warmup,
            "trials": args.trials,
            "weights": "materialized_zero_packed_uint32",
            "scales": "materialized_constant_bfloat16",
            "sort_excluded_from_timing": True,
            "synchronize_each_trial": True,
        },
        "results": [
            _bench_projection(projection, counts, args.warmup, args.trials)
            for projection in PROJECTIONS
        ],
    }
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(serialized, end="")
    if args.json_out is not None:
        args.json_out.write_text(serialized, encoding="utf-8")


if __name__ == "__main__":
    main()
