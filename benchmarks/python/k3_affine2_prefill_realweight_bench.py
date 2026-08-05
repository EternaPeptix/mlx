"""Benchmark Kimi K3 affine2 prefill with real rank-local checkpoint weights."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

import mlx.core as mx


PROJECTIONS = {
    "gate_proj": (3584, 1536),
    "up_proj": (3584, 1536),
    "down_proj": (1536, 3584),
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--route-jsonl", type=Path, required=True)
    parser.add_argument("--record", type=int, default=6)
    parser.add_argument(
        "--tokens",
        type=int,
        help="proportionally project the recorded expert counts to this token count",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def _load_route(path: Path, record_index: int) -> tuple[dict, list[int]]:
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
        or record["total_routes"] != record["tokens"] * record["top_k"]
    ):
        raise ValueError("route record violates the Kimi K3 profiling contract")
    return record, counts


def _scale_counts(counts: list[int], target: int) -> list[int]:
    total = sum(counts)
    exact = [count * target / total for count in counts]
    scaled = [math.floor(value) for value in exact]
    remainder = target - sum(scaled)
    order = sorted(
        range(len(counts)),
        key=lambda index: (exact[index] - scaled[index], counts[index]),
        reverse=True,
    )
    for index in order[:remainder]:
        scaled[index] += 1
    if sum(scaled) != target:
        raise AssertionError("scaled counts do not match target")
    return scaled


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
    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "minimum_ms": min(samples),
        "maximum_ms": max(samples),
        "samples_ms": samples,
    }


def _load_tensor(
    checkpoint: Path,
    weight_map: dict[str, str],
    name: str,
) -> tuple[mx.array, str]:
    filename = weight_map[name]
    tensors = mx.load(str(checkpoint / filename))
    value = tensors[name]
    del tensors
    return value, filename


def _bench_projection(
    checkpoint: Path,
    weight_map: dict[str, str],
    layer: int,
    projection: str,
    counts: list[int],
    tokens: int,
    warmup: int,
    trials: int,
) -> dict:
    input_width, output_width = PROJECTIONS[projection]
    prefix = (
        f"language_model.model.layers.{layer}.mlp.switch_mlp.{projection}"
    )
    weight, weight_file = _load_tensor(checkpoint, weight_map, prefix + ".weight")
    scales, scales_file = _load_tensor(checkpoint, weight_map, prefix + ".scales")
    expected_weight_shape = (len(counts), output_width, input_width * 2 // 32)
    expected_scale_shape = (len(counts), output_width, input_width // 128)
    if weight.shape != expected_weight_shape or weight.dtype != mx.uint32:
        raise ValueError(
            f"unexpected {projection} weight: {weight.shape} {weight.dtype}"
        )
    if scales.shape != expected_scale_shape or scales.dtype != mx.bfloat16:
        raise ValueError(
            f"unexpected {projection} scales: {scales.shape} {scales.dtype}"
        )

    routes = sum(counts)
    rhs_indices = mx.concatenate(
        [mx.full((count,), expert) for expert, count in enumerate(counts) if count]
    ).astype(mx.uint32)
    # Every prompt token contributes exactly top-k=16 routed rows. The recorded
    # profile retained expert counts rather than token-to-expert assignments, so
    # use a deterministic balanced token map inside the exact expert-sorted order.
    token_indices = (mx.arange(routes, dtype=mx.uint32) % tokens).astype(mx.uint32)
    mx.random.seed(20260805 + input_width)
    token_activations = mx.random.normal((tokens, input_width)).astype(mx.bfloat16)
    x = token_activations[token_indices][:, None, :]
    mx.eval(weight, scales, rhs_indices, x)
    mx.synchronize()

    samples = []
    digest = None
    for trial in range(warmup + trials):
        output = mx.gather_qmm(
            x,
            weight,
            scales,
            rhs_indices=rhs_indices,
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
        "projection": projection,
        "input_width": input_width,
        "output_width": output_width,
        "weight_tensor": prefix + ".weight",
        "scales_tensor": prefix + ".scales",
        "weight_file": weight_file,
        "scales_file": scales_file,
        "weight_shape": list(weight.shape),
        "scales_shape": list(scales.shape),
        "weight_bytes": weight.nbytes,
        "scales_bytes": scales.nbytes,
        "input_bytes": x.nbytes,
        "output_bytes": output.nbytes,
        "output_sha256": digest,
        **_summary(samples),
    }
    del output, x, token_activations, token_indices, rhs_indices, scales, weight
    gc.collect()
    mx.clear_cache()
    return result


def main() -> None:
    args = _parse_args()
    if args.warmup < 1 or args.trials < 1:
        raise ValueError("warmup and trials must be positive")
    index_path = args.checkpoint / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    record, counts = _load_route(args.route_jsonl, args.record)
    benchmark_tokens = args.tokens or record["tokens"]
    if benchmark_tokens <= 0:
        raise ValueError("tokens must be positive")
    if benchmark_tokens != record["tokens"]:
        counts = _scale_counts(counts, benchmark_tokens * record["top_k"])
    enabled = os.environ.get("MLX_METAL_K3_AFFINE2_GATHER_BM8", "0")
    if enabled not in ("0", "1"):
        raise ValueError("MLX_METAL_K3_AFFINE2_GATHER_BM8 must be 0 or 1")
    result = {
        "schema": "k3-affine2-prefill-realweight/v1",
        "candidate_enabled": enabled == "1",
        "device": mx.device_info(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_index": str(index_path),
        "route": {
            "source": str(args.route_jsonl),
            "record": args.record,
            "layer_index": record["layer_index"],
            "experts": record["num_experts"],
            "routes": sum(counts),
            "tokens": benchmark_tokens,
            "source_tokens": record["tokens"],
            "counts_projected": benchmark_tokens != record["tokens"],
            "top_k": record["top_k"],
            "counts_sha256": record["expert_counts_sha256"],
            "bm8": _segment_stats(counts, 8),
            "bm16": _segment_stats(counts, 16),
        },
        "protocol": {
            "warmup": args.warmup,
            "trials": args.trials,
            "real_packed_checkpoint_weights": True,
            "real_checkpoint_scales": True,
            "deterministic_bfloat16_activations": True,
            "balanced_synthetic_token_map": True,
            "sort_excluded_from_timing": True,
            "synchronize_each_trial": True,
        },
        "results": [
            _bench_projection(
                args.checkpoint,
                weight_map,
                record["layer_index"],
                projection,
                counts,
                benchmark_tokens,
                args.warmup,
                args.trials,
            )
            for projection in PROJECTIONS
        ],
    }
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(serialized, end="")
    if args.json_out is not None:
        args.json_out.write_text(serialized, encoding="utf-8")


if __name__ == "__main__":
    main()
