"""Alternating real-weight screen for K3 device-side expert tasks."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--route-jsonl", type=Path, required=True)
    parser.add_argument("--record", type=int, default=6)
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def _run(script: Path, args: argparse.Namespace, enabled: bool) -> dict:
    environment = os.environ.copy()
    environment["MLX_METAL_K3_AFFINE2_GATHER_BM8"] = "1"
    environment["MLX_METAL_K3_AFFINE2_EXPERT_TASKS"] = "1" if enabled else "0"
    environment["MLX_METAL_K3_AFFINE2_GATHER_BN16"] = "0"
    command = [
        sys.executable,
        str(script),
        "--checkpoint",
        str(args.checkpoint),
        "--route-jsonl",
        str(args.route_jsonl),
        "--record",
        str(args.record),
        "--warmup",
        str(args.warmup),
        "--trials",
        str(args.trials),
    ]
    if args.tokens is not None:
        command.extend(("--tokens", str(args.tokens)))
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    return json.loads(completed.stdout)


def main() -> None:
    args = _parse_args()
    if args.pairs < 1:
        raise ValueError("pairs must be positive")
    script = Path(__file__).with_name("k3_affine2_prefill_realweight_bench.py")
    records = []
    for pair in range(args.pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        record = {"pair": pair}
        for enabled in order:
            record["candidate" if enabled else "control"] = _run(
                script, args, enabled
            )
        records.append(record)

    projections = {}
    for index, projection in enumerate(records[0]["control"]["results"]):
        name = projection["projection"]
        control = [
            record["control"]["results"][index]["median_ms"]
            for record in records
        ]
        candidate = [
            record["candidate"]["results"][index]["median_ms"]
            for record in records
        ]
        ratios = [
            before / after
            for before, after in zip(control, candidate, strict=True)
        ]
        digests = {
            record[variant]["results"][index]["output_sha256"]
            for record in records
            for variant in ("control", "candidate")
        }
        projections[name] = {
            "control_median_ms": statistics.median(control),
            "candidate_median_ms": statistics.median(candidate),
            "median_paired_speedup": statistics.median(ratios),
            "mean_paired_speedup": statistics.mean(ratios),
            "candidate_wins": sum(ratio > 1.0 for ratio in ratios),
            "pairs": len(ratios),
            "all_output_digests_equal": len(digests) == 1,
            "output_sha256": next(iter(digests)) if len(digests) == 1 else None,
            "paired_speedups": ratios,
        }
    result = {
        "schema": "k3-affine2-expert-tasks-paired/v1",
        "protocol": {
            "pairs": args.pairs,
            "alternating_process_order": True,
            "control": "BM8 fixed global row tiles",
            "candidate": "BM8 device-side expert-block task schedule",
            "candidate_flag": "MLX_METAL_K3_AFFINE2_EXPERT_TASKS",
            "checkpoint": str(args.checkpoint),
            "route_jsonl": str(args.route_jsonl),
            "record": args.record,
            "tokens": args.tokens,
            "warmup": args.warmup,
            "trials": args.trials,
        },
        "route": records[0]["control"]["route"],
        "projections": projections,
        "records": records,
    }
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(serialized, end="")
    if args.json_out is not None:
        args.json_out.write_text(serialized, encoding="utf-8")


if __name__ == "__main__":
    main()
