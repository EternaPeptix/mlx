"""Alternating-process A/B driver for the K3 small-M row-tile prototype."""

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
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--widths", default="3,8")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument("--cache-pool-mib", type=int, default=384)
    parser.add_argument("--max-banks", type=int, default=16)
    parser.add_argument("--seed", type=int, default=3553)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def _run(script: Path, args: argparse.Namespace, tuned: bool) -> dict:
    environment = os.environ.copy()
    environment["MLX_METAL_K3_AFFINE8_ROWPAIR"] = "1" if tuned else "0"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--widths",
            args.widths,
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
    script = Path(__file__).with_name("k3_qmm_width_cliff_bench.py")
    records = []
    for pair in range(args.pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        record = {"pair": pair}
        for tuned in order:
            record["rowtile" if tuned else "stock"] = _run(script, args, tuned)
        records.append(record)

    projections = {}
    for projection_index, stock_result in enumerate(records[0]["stock"]["results"]):
        name = stock_result["projection"]["name"]
        projection = {"widths": {}}
        for width in args.widths.split(","):
            stock = [
                record["stock"]["results"][projection_index]["widths"][width][
                    "median_ms"
                ]
                for record in records
            ]
            rowtile = [
                record["rowtile"]["results"][projection_index]["widths"][width][
                    "median_ms"
                ]
                for record in records
            ]
            ratios = [
                stock_ms / rowtile_ms
                for stock_ms, rowtile_ms in zip(stock, rowtile, strict=True)
            ]
            digests = {
                record[variant]["results"][projection_index]["widths"][width][
                    "output_sha256"
                ]
                for record in records
                for variant in ("stock", "rowtile")
            }
            projection["widths"][width] = {
                "stock_median_ms": statistics.median(stock),
                "rowtile_median_ms": statistics.median(rowtile),
                "median_paired_speedup": statistics.median(ratios),
                "mean_paired_speedup": statistics.mean(ratios),
                "rowtile_wins": sum(ratio > 1.0 for ratio in ratios),
                "pairs": len(ratios),
                "all_output_digests_equal": len(digests) == 1,
                "output_sha256": next(iter(digests)) if len(digests) == 1 else None,
                "paired_speedups": ratios,
            }
        projections[name] = projection

    result = {
        "schema": "k3-qmm-width-cliff-paired/v1",
        "protocol": {
            "pairs": args.pairs,
            "alternating_process_order": True,
            "candidate": "affine8_rowpair",
            "widths": [int(width) for width in args.widths.split(",")],
            "warmup_chains_per_process": args.warmup,
            "measured_chains_per_process": args.trials,
            "cache_pool_mib": args.cache_pool_mib,
            "max_banks": args.max_banks,
            "seed": args.seed,
        },
        "projections": projections,
        "records": records,
    }
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(serialized, end="")
    if args.json_out is not None:
        args.json_out.write_text(serialized, encoding="utf-8")


if __name__ == "__main__":
    main()
