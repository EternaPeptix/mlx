"""Cache-resistant paired gate for K3's affine-6 Q4 QKV/gate quad."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


_SELECTOR = "MLX_METAL_K3_AFFINE6_Q4_QUAD"
_KDA_LAYERS = 69
_M = 4
_K = 7168
_QKV_N = 18432
_GATE_N = 6144
_BITS = 6
_GROUP_SIZE = 64


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument("--cache-pool-mib", type=int, default=384)
    parser.add_argument("--max-banks", type=int, default=4)
    parser.add_argument("--seed", type=int, default=4517)
    parser.add_argument("--required-speedup", type=float, default=1.05)
    parser.add_argument("--required-saved-ms-per-round", type=float, default=3.0)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def _projection_nbytes(n: int) -> int:
    packed = n * _K * _BITS // 8
    groups = n * (_K // _GROUP_SIZE)
    return packed + 2 * groups * 2


def _make_projection(n: int, bank: int, offset: int, mx):
    packed_width = _K * _BITS // 32
    packed_count = n * packed_width
    start = (offset + bank) * packed_count
    weight = mx.arange(start, start + packed_count, dtype=mx.uint32).reshape(
        n, packed_width
    )
    groups = (n, _K // _GROUP_SIZE)
    scale = mx.full(groups, 0.0078125 + bank / 65536, dtype=mx.bfloat16)
    bias = mx.full(groups, -0.125 + bank / 1024, dtype=mx.bfloat16)
    return weight, scale, bias


def _qmv(x, projection, mx):
    weight, scale, bias = projection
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


def _summary(samples: list[float]) -> dict[str, object]:
    ordered = sorted(samples)
    return {
        "median_ms_per_kda_layer": statistics.median(ordered),
        "mean_ms_per_kda_layer": statistics.mean(ordered),
        "minimum_ms_per_kda_layer": ordered[0],
        "maximum_ms_per_kda_layer": ordered[-1],
        "samples_ms_per_kda_layer": samples,
    }


def _child(args: argparse.Namespace) -> dict[str, object]:
    import mlx.core as mx

    bytes_per_bank = _projection_nbytes(_QKV_N) + _projection_nbytes(_GATE_N)
    target_bytes = args.cache_pool_mib * 1024 * 1024
    bank_count = min(args.max_banks, max(2, math.ceil(target_bytes / bytes_per_bank)))
    qkv = [_make_projection(_QKV_N, bank, 0, mx) for bank in range(bank_count)]
    gate = [_make_projection(_GATE_N, bank, 17, mx) for bank in range(bank_count)]
    mx.eval([array for family in (qkv, gate) for bank in family for array in bank])

    mx.random.seed(args.seed)
    inputs = [
        mx.random.uniform(low=-1.0, high=1.0, shape=(1, _M, _K)).astype(
            mx.bfloat16
        )
        for _ in range(bank_count)
    ]
    mx.eval(inputs)
    mx.synchronize()

    samples: list[float] = []
    digest = None
    for trial in range(args.warmup + args.trials):
        shift = (trial * 2 + 1) % bank_count
        order = list(range(shift, bank_count)) + list(range(shift))
        if trial % 2:
            order.reverse()
        dependency = None
        for bank in order:
            x = inputs[bank]
            if dependency is not None:
                x = mx.depends(x, dependency)
            qkv_output = _qmv(x, qkv[bank], mx)
            gate_input = mx.depends(inputs[bank], qkv_output)
            dependency = _qmv(gate_input, gate[bank], mx)
        assert dependency is not None
        started = time.perf_counter_ns()
        mx.eval(dependency)
        mx.synchronize()
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6 / bank_count
        if trial >= args.warmup:
            samples.append(elapsed_ms)
        if digest is None:
            digest = hashlib.sha256(bytes(dependency)).hexdigest()

    result = {
        "device": mx.device_info(),
        "selector": os.environ.get(_SELECTOR, "unset"),
        "bank_count": bank_count,
        "bytes_per_qkv_gate_bank": bytes_per_bank,
        "weight_pool_bytes": bank_count * bytes_per_bank,
        "output_sha256": digest,
        **_summary(samples),
    }
    del qkv, gate, inputs
    gc.collect()
    mx.clear_cache()
    return result


def _run_child(args: argparse.Namespace, candidate: bool) -> dict[str, object]:
    environment = os.environ.copy()
    environment[_SELECTOR] = "1" if candidate else "0"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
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
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        env=environment,
        timeout=600,
    )
    return json.loads(completed.stdout)


def main() -> None:
    args = _parse_args()
    if args.child:
        print(json.dumps(_child(args), sort_keys=True))
        return
    if args.pairs < 1 or args.warmup < 1 or args.trials < 3:
        raise ValueError("pairs/warmup/trials must be positive and trials >= 3")

    records: list[dict[str, object]] = []
    for pair in range(args.pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        record: dict[str, object] = {"pair": pair}
        for candidate in order:
            record["candidate" if candidate else "stock"] = _run_child(
                args, candidate
            )
        stock = record["stock"]
        candidate = record["candidate"]
        assert isinstance(stock, dict) and isinstance(candidate, dict)
        stock_ms = float(stock["median_ms_per_kda_layer"])
        candidate_ms = float(candidate["median_ms_per_kda_layer"])
        record["paired_speedup"] = stock_ms / candidate_ms
        record["paired_saved_ms_per_kda_layer"] = stock_ms - candidate_ms
        record["paired_saved_ms_per_q4_round"] = (
            stock_ms - candidate_ms
        ) * _KDA_LAYERS
        records.append(record)

    speedups = [float(record["paired_speedup"]) for record in records]
    saved_round = [float(record["paired_saved_ms_per_q4_round"]) for record in records]
    digests = {
        str(record[variant]["output_sha256"])
        for record in records
        for variant in ("stock", "candidate")
    }
    exact = len(digests) == 1
    median_speedup = statistics.median(speedups)
    median_saved_round = statistics.median(saved_round)
    majority_positive = sum(value > 0 for value in saved_round) > len(records) // 2
    passed = exact and majority_positive and (
        median_speedup >= args.required_speedup
        or median_saved_round >= args.required_saved_ms_per_round
    )
    result = {
        "schema": "k3-affine6-q4-quad-paired/v1",
        "protocol": {
            "pairs": args.pairs,
            "alternating_process_order": True,
            "dependency_serialized": True,
            "cache_resistant_distinct_weight_banks": True,
            "qkv_shape": [1, _M, _K, _QKV_N],
            "gate_shape": [1, _M, _K, _GATE_N],
            "kda_layers_per_q4_round": _KDA_LAYERS,
            "warmup_chains_per_process": args.warmup,
            "measured_chains_per_process": args.trials,
            "target_cache_pool_mib": args.cache_pool_mib,
        },
        "gate": {
            "required_median_speedup": args.required_speedup,
            "required_saved_ms_per_q4_round": args.required_saved_ms_per_round,
            "median_paired_speedup": median_speedup,
            "median_paired_saved_ms_per_q4_round": median_saved_round,
            "candidate_wins": sum(value > 0 for value in saved_round),
            "pairs": len(records),
            "all_output_digests_equal": exact,
            "output_sha256": next(iter(digests)) if exact else None,
            "passed": passed,
        },
        "records": records,
    }
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(serialized, end="")
    if args.json_out is not None:
        args.json_out.write_text(serialized, encoding="utf-8")


if __name__ == "__main__":
    main()
