"""Sweep real-weight K3 expert-task performance across prompt sizes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--route-jsonl", type=Path, required=True)
    parser.add_argument("--record", type=int, default=6)
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=(32, 64, 128, 256, 384, 512, 574, 640, 768),
    )
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if any(tokens < 1 for tokens in args.tokens):
        raise ValueError("token counts must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pair_script = Path(__file__).with_name("k3_affine2_expert_tasks_pair.py")
    records = []
    for tokens in args.tokens:
        output = args.output_dir / f"k3-expert-tasks-{tokens}t.json"
        command = [
            sys.executable,
            str(pair_script),
            "--checkpoint",
            str(args.checkpoint),
            "--route-jsonl",
            str(args.route_jsonl),
            "--record",
            str(args.record),
            "--tokens",
            str(tokens),
            "--pairs",
            str(args.pairs),
            "--warmup",
            str(args.warmup),
            "--trials",
            str(args.trials),
            "--json-out",
            str(output),
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)
        result = json.loads(output.read_text(encoding="utf-8"))
        records.append(
            {
                "tokens": tokens,
                "routes": result["route"]["routes"],
                "artifact": str(output),
                "projections": {
                    name: {
                        "median_paired_speedup": values[
                            "median_paired_speedup"
                        ],
                        "mean_paired_speedup": values["mean_paired_speedup"],
                        "candidate_wins": values["candidate_wins"],
                        "pairs": values["pairs"],
                        "all_output_digests_equal": values[
                            "all_output_digests_equal"
                        ],
                    }
                    for name, values in result["projections"].items()
                },
            }
        )

    result = {
        "schema": "k3-affine2-expert-tasks-context-sweep/v1",
        "protocol": {
            "checkpoint": str(args.checkpoint),
            "route_jsonl": str(args.route_jsonl),
            "record": args.record,
            "tokens": args.tokens,
            "pairs": args.pairs,
            "warmup": args.warmup,
            "trials": args.trials,
        },
        "records": records,
    }
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.json_out.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
