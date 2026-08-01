"""Alternating-process paired driver for the K3 W8 packed-front screen."""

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
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--cache-pool-mib", type=int, default=384)
    parser.add_argument("--max-banks", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1626)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def _run(script: Path, args: argparse.Namespace, packed: bool) -> dict:
    environment = os.environ.copy()
    environment["MLX_METAL_K3_AFFINE8_ROWPAIR"] = "1" if packed else "0"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--variant",
            "packed" if packed else "separate",
            "--warmup",
            str(args.warmup),
            "--trials",
            str(args.trials),
            "--cache-pool-mib",
            str(args.cache_pool_mib),
            "--max-banks",
            str(args.max_banks),
            "--seed",
            str(args.seed),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    return json.loads(completed.stdout)


def main() -> None:
    args = _parse_args()
    script = Path(__file__).with_name("k3_w8_packed_front_bench.py")
    records = []
    for pair in range(args.pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        record = {"pair": pair}
        for packed in order:
            record["packed_rowpair" if packed else "separate_stock"] = _run(
                script, args, packed
            )
        records.append(record)
    separate = [record["separate_stock"]["timing"]["median_ms"] for record in records]
    packed = [record["packed_rowpair"]["timing"]["median_ms"] for record in records]
    ratios = [before / after for before, after in zip(separate, packed, strict=True)]
    digests = {
        record[variant]["output_sha256"]
        for record in records
        for variant in ("separate_stock", "packed_rowpair")
    }
    result = {
        "schema": "k3-w8-packed-front-paired/v1",
        "protocol": {
            "pairs": args.pairs,
            "alternating_process_order": True,
            "separate_flag": "MLX_METAL_K3_AFFINE8_ROWPAIR=0",
            "packed_flag": "MLX_METAL_K3_AFFINE8_ROWPAIR=1",
            "warmup_chains_per_process": args.warmup,
            "measured_chains_per_process": args.trials,
            "cache_pool_mib": args.cache_pool_mib,
            "max_banks": args.max_banks,
            "seed": args.seed,
        },
        "aggregate": {
            "separate_stock_median_ms": statistics.median(separate),
            "packed_rowpair_median_ms": statistics.median(packed),
            "median_paired_speedup": statistics.median(ratios),
            "mean_paired_speedup": statistics.mean(ratios),
            "packed_wins": sum(ratio > 1.0 for ratio in ratios),
            "pairs": len(ratios),
            "all_output_digests_equal": len(digests) == 1,
            "output_sha256": next(iter(digests)) if len(digests) == 1 else None,
            "paired_speedups": ratios,
        },
        "records": records,
    }
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(serialized, end="")
    if args.json_out is not None:
        args.json_out.write_text(serialized, encoding="utf-8")


if __name__ == "__main__":
    main()
