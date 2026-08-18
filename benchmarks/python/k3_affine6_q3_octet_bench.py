"""Per-launch cost of the K3 affine-6 Q3 MoE expert QMV at width 3 vs width 8.

The question this answers is whether a width-8 speculative verify is affordable:
a width-8 launch has to cost less than 8/3 of a width-3 launch for the longer
accept run to pay for itself.  Each variant runs in a fresh child process (the
kernel selectors are cached in function-local statics) and the two columns of a
pair are run back to back in alternating order, so drift in clocks or thermals
lands on both sides.

Weights are drawn from several distinct banks rotated between chains so the
weight stream cannot simply sit in cache, which is the regime the real MoE path
runs in.  Chains are serialized with mx.depends so the GPU cannot overlap the
launches being measured.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

_OCTET = "MLX_METAL_K3_AFFINE6_Q3_OCTET"
_OCTET_VARIANT = "MLX_METAL_K3_AFFINE6_Q3_OCTET_VARIANT"
_TRIPLET_V2 = "MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V2"
_TRIPLET_V3 = "MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V3"
_TRIPLET_V5 = "MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V5"
_K = 7168
_BITS = 6
_GROUP_SIZE = 64

# label -> (rows, extra environment)
_VARIANTS = {
    "m3_generic": (3, {}),
    "m3_triplet_v3": (3, {_TRIPLET_V2: "1", _TRIPLET_V3: "1"}),
    "m3_triplet_v5": (3, {_TRIPLET_V2: "1", _TRIPLET_V5: "1"}),
    "m8_generic": (8, {_OCTET: "0"}),
    "m8_octet_r1": (8, {_OCTET: "1", _OCTET_VARIANT: "r1"}),
    "m8_octet_r2": (8, {_OCTET: "1", _OCTET_VARIANT: "r2"}),
    "m8_octet_r4": (8, {_OCTET: "1", _OCTET_VARIANT: "r4"}),
    "m8_octet_n2": (8, {_OCTET: "1", _OCTET_VARIANT: "n2"}),
    "m8_octet_n4": (8, {_OCTET: "1", _OCTET_VARIANT: "n4"}),
    "m8_octet_n8": (8, {_OCTET: "1", _OCTET_VARIANT: "n8"}),
    # Null controls: byte-identical to the variant they shadow, so the ratio
    # they report is the measurement noise floor and nothing else.
    "m3_triplet_v5_null": (3, {_TRIPLET_V2: "1", _TRIPLET_V5: "1"}),
    "m8_octet_r2_null": (8, {_OCTET: "1", _OCTET_VARIANT: "r2"}),
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=18432)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument("--launches-per-chain", type=int, default=32)
    parser.add_argument("--cache-pool-mib", type=int, default=384)
    parser.add_argument("--max-banks", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3553)
    parser.add_argument("--baseline", default="m3_triplet_v5")
    parser.add_argument("--candidates", default="m8_generic,m8_octet_r1,m8_octet_r2,m8_octet_r4")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--child", help=argparse.SUPPRESS)
    return parser.parse_args()


def _projection_nbytes(n: int) -> int:
    return n * _K * _BITS // 8 + 4 * n * (_K // _GROUP_SIZE)


def _make_projection(n: int, bank: int, mx):
    packed_width = _K * _BITS // 32
    start = bank * n * packed_width
    weight = mx.arange(
        start, start + n * packed_width, dtype=mx.uint32
    ).reshape(n, packed_width)
    groups = (n, _K // _GROUP_SIZE)
    scale = mx.full(groups, 0.0078125 + bank / 65536, dtype=mx.bfloat16)
    bias = mx.full(groups, -0.125 + bank / 1024, dtype=mx.bfloat16)
    return weight, scale, bias


def _child(args: argparse.Namespace) -> dict:
    import mlx.core as mx

    rows, _ = _VARIANTS[args.child]
    n = args.n
    bank_count = min(
        args.max_banks,
        max(2, math.ceil(args.cache_pool_mib * 1024 * 1024 / _projection_nbytes(n))),
    )
    banks = [_make_projection(n, bank, mx) for bank in range(bank_count)]
    mx.eval([array for bank in banks for array in bank])

    mx.random.seed(args.seed)
    inputs = [
        mx.random.uniform(low=-1.0, high=1.0, shape=(1, rows, _K)).astype(mx.bfloat16)
        for _ in range(bank_count)
    ]
    mx.eval(inputs)
    mx.synchronize()

    def _qmv(x, bank):
        weight, scale, bias = bank
        return mx.quantized_matmul(
            x,
            weight,
            scale,
            bias,
            transpose=True,
            group_size=_GROUP_SIZE,
            bits=_BITS,
            mode="affine",
        )

    samples = []
    for trial in range(args.warmup + args.trials):
        dependency = None
        for launch in range(args.launches_per_chain):
            bank = (trial + launch) % bank_count
            x = inputs[bank]
            if dependency is not None:
                x = mx.depends(x, dependency)
            dependency = _qmv(x, banks[bank])
        assert dependency is not None

        started = time.perf_counter_ns()
        mx.eval(dependency)
        mx.synchronize()
        elapsed_us = (time.perf_counter_ns() - started) / 1e3 / args.launches_per_chain
        if trial >= args.warmup:
            samples.append(elapsed_us)

    ordered = sorted(samples)
    result = {
        "variant": args.child,
        "rows": rows,
        "n": n,
        "bank_count": bank_count,
        "weight_pool_bytes": bank_count * _projection_nbytes(n),
        "median_us_per_launch": statistics.median(ordered),
        "mean_us_per_launch": statistics.mean(ordered),
        "min_us_per_launch": ordered[0],
        "max_us_per_launch": ordered[-1],
        "samples_us_per_launch": samples,
        "selectors": {
            key: os.environ.get(key, "unset")
            for key in (_OCTET, _OCTET_VARIANT, _TRIPLET_V2, _TRIPLET_V3, _TRIPLET_V5)
        },
    }
    del banks, inputs
    gc.collect()
    mx.clear_cache()
    return result


def _run_child(args: argparse.Namespace, variant: str) -> dict:
    environment = os.environ.copy()
    for key in (_OCTET, _OCTET_VARIANT, _TRIPLET_V2, _TRIPLET_V3, _TRIPLET_V5):
        environment.pop(key, None)
    environment.update(_VARIANTS[variant][1])
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        variant,
        "--n",
        str(args.n),
        "--warmup",
        str(args.warmup),
        "--trials",
        str(args.trials),
        "--launches-per-chain",
        str(args.launches_per_chain),
        "--cache-pool-mib",
        str(args.cache_pool_mib),
        "--max-banks",
        str(args.max_banks),
        "--seed",
        str(args.seed),
    ]
    completed = subprocess.run(
        command, check=True, capture_output=True, text=True, env=environment, timeout=1800
    )
    return json.loads(completed.stdout)


def main() -> None:
    args = _parse_args()
    if args.child is not None:
        print(json.dumps(_child(args), sort_keys=True))
        return

    candidates = [name for name in args.candidates.split(",") if name]
    for name in (args.baseline, *candidates):
        if name not in _VARIANTS:
            raise ValueError(f"unknown variant {name!r}")

    ratios: dict[str, list[float]] = {name: [] for name in candidates}
    baseline_us: list[float] = []
    candidate_us: dict[str, list[float]] = {name: [] for name in candidates}
    for pair in range(args.pairs):
        for name in candidates:
            order = (args.baseline, name) if pair % 2 == 0 else (name, args.baseline)
            measured = {label: _run_child(args, label) for label in order}
            base = measured[args.baseline]["median_us_per_launch"]
            cand = measured[name]["median_us_per_launch"]
            ratios[name].append(cand / base)
            baseline_us.append(base)
            candidate_us[name].append(cand)

    result = {
        "schema": "k3-affine6-q3-octet-paired/v1",
        "protocol": {
            "n": args.n,
            "k": _K,
            "bits": _BITS,
            "group_size": _GROUP_SIZE,
            "pairs": args.pairs,
            "launches_per_chain": args.launches_per_chain,
            "warmup_chains": args.warmup,
            "measured_chains": args.trials,
            "alternating_process_order": True,
            "dependency_serialized": True,
            "baseline": args.baseline,
        },
        "baseline_median_us_per_launch": statistics.median(baseline_us),
        "results": {
            name: {
                "median_us_per_launch": statistics.median(candidate_us[name]),
                "median_ratio_to_baseline": statistics.median(ratios[name]),
                "min_ratio_to_baseline": min(ratios[name]),
                "max_ratio_to_baseline": max(ratios[name]),
                "ratios": ratios[name],
            }
            for name in candidates
        },
    }
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(serialized, end="")
    if args.json_out is not None:
        args.json_out.write_text(serialized, encoding="utf-8")


if __name__ == "__main__":
    main()
