"""Separate-process A/B driver proving the affine-8 gate leaves experts alone."""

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
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--widths", default="1,8")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument("--touched-pool-mib", type=int, default=256)
    parser.add_argument("--max-banks", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2219)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def _run(script: Path, args: argparse.Namespace, enabled: bool) -> dict:
    environment = os.environ.copy()
    environment["MLX_METAL_K3_AFFINE8_ROWPAIR"] = "1" if enabled else "0"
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
            "--touched-pool-mib",
            str(args.touched_pool_mib),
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
    script = Path(__file__).with_name("k3_affine2_expert_width_bench.py")
    records = []
    for pair in range(args.pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        record = {"pair": pair}
        for enabled in order:
            record["enabled" if enabled else "disabled"] = _run(
                script, args, enabled
            )
        records.append(record)
    projections = {}
    for projection_index, result in enumerate(records[0]["disabled"]["results"]):
        name = result["projection"]["name"]
        projection = {"widths": {}}
        for width in args.widths.split(","):
            disabled = [
                record["disabled"]["results"][projection_index]["widths"][width][
                    "median_ms"
                ]
                for record in records
            ]
            enabled = [
                record["enabled"]["results"][projection_index]["widths"][width][
                    "median_ms"
                ]
                for record in records
            ]
            ratios = [
                before / after
                for before, after in zip(disabled, enabled, strict=True)
            ]
            digests = {
                record[variant]["results"][projection_index]["widths"][width][
                    "output_sha256"
                ]
                for record in records
                for variant in ("disabled", "enabled")
            }
            projection["widths"][width] = {
                "disabled_median_ms": statistics.median(disabled),
                "enabled_median_ms": statistics.median(enabled),
                "median_paired_ratio": statistics.median(ratios),
                "mean_paired_ratio": statistics.mean(ratios),
                "enabled_wins": sum(ratio > 1.0 for ratio in ratios),
                "pairs": len(ratios),
                "all_output_digests_equal": len(digests) == 1,
                "output_sha256": next(iter(digests)) if len(digests) == 1 else None,
                "paired_ratios": ratios,
            }
        projections[name] = projection
    result = {
        "schema": "k3-affine2-expert-width-paired/v1",
        "protocol": {
            "pairs": args.pairs,
            "alternating_process_order": True,
            "candidate_flag": "MLX_METAL_K3_AFFINE8_ROWPAIR",
            "expected_dispatch": "unchanged gather_qmv",
            "widths": [int(width) for width in args.widths.split(",")],
            "warmup_chains_per_process": args.warmup,
            "measured_chains_per_process": args.trials,
            "target_touched_pool_mib": args.touched_pool_mib,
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
