"""Project sorted Kimi K3 expert-route tile efficiency across prompt sizes."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--route-jsonl", type=Path, required=True)
    parser.add_argument("--record", type=int, default=6)
    parser.add_argument(
        "--tokens",
        default="128,256,512,1024,2048,4096,7704,8192,32768",
    )
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def _load_record(path: Path, record_index: int) -> dict:
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index == record_index:
                return json.loads(line)
    raise ValueError(f"route record {record_index} not found")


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


def _stats(counts: list[int], bm: int) -> dict[str, float | int]:
    offset = 0
    fixed_segments = 0
    aligned_segments = 0
    for count in counts:
        if count:
            fixed_segments += (offset + count - 1) // bm - offset // bm + 1
            aligned_segments += math.ceil(count / bm)
        offset += count
    fixed_capacity = fixed_segments * bm
    aligned_capacity = aligned_segments * bm
    return {
        "bm": bm,
        "fixed_segments": fixed_segments,
        "fixed_capacity": fixed_capacity,
        "fixed_utilization": offset / fixed_capacity,
        "aligned_segments": aligned_segments,
        "aligned_capacity": aligned_capacity,
        "aligned_utilization": offset / aligned_capacity,
        "cross_expert_segment_inflation": fixed_segments / aligned_segments,
    }


def main() -> None:
    args = _parse_args()
    record = _load_record(args.route_jsonl, args.record)
    token_counts = [int(value) for value in args.tokens.split(",")]
    if not token_counts or any(value <= 0 for value in token_counts):
        raise ValueError("tokens must be positive")
    rows = []
    for tokens in token_counts:
        routes = tokens * record["top_k"]
        counts = _scale_counts(record["expert_counts"], routes)
        bm16 = _stats(counts, 16)
        bm8 = _stats(counts, 8)
        rows.append(
            {
                "tokens": tokens,
                "routes": routes,
                "active_experts": sum(count > 0 for count in counts),
                "bm16": bm16,
                "bm8": bm8,
                "bm8_vs_bm16_fixed_capacity": (
                    bm8["fixed_capacity"] / bm16["fixed_capacity"]
                ),
                "bm8_vs_bm16_fixed_segments": (
                    bm8["fixed_segments"] / bm16["fixed_segments"]
                ),
            }
        )
    result = {
        "schema": "k3-affine2-route-tile-crossover/v1",
        "source": str(args.route_jsonl),
        "record": args.record,
        "source_tokens": record["tokens"],
        "source_top_k": record["top_k"],
        "source_counts_sha256": record["expert_counts_sha256"],
        "scaling": "largest-remainder proportional projection",
        "rows": rows,
    }
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(serialized, end="")
    if args.json_out is not None:
        args.json_out.write_text(serialized, encoding="utf-8")


if __name__ == "__main__":
    main()

