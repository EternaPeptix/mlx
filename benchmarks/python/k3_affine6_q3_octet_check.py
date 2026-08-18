"""Accuracy gate for the M=8 ("octet") affine-6 Q3 QMV kernel.

Each configuration runs in its own child process because the octet selector is
read once through a function-local static, so it has to be set before the first
dispatch.  The reference is a float32 matmul against the dequantized weights,
which is what the kernel is trying to approximate; ULP distances are measured in
the bfloat16 output space (both sides rounded to bfloat16 first).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

_SELECTOR = "MLX_METAL_K3_AFFINE6_Q3_OCTET"
_VARIANT = "MLX_METAL_K3_AFFINE6_Q3_OCTET_VARIANT"
_TRIPLET_V5 = "MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V5"
_TRIPLET_V2 = "MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V2"
_K = 7168
_BITS = 6
_GROUP_SIZE = 64
_SHAPES = (18432, 6144)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=4157)
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--child-n", type=int)
    return parser.parse_args()


def _child(args: argparse.Namespace) -> dict:
    import numpy as np

    import mlx.core as mx

    n = args.child_n
    m = args.rows
    mx.random.seed(args.seed)
    reference_weight = mx.random.normal(shape=(n, _K)).astype(mx.bfloat16)
    weight, scale, bias = mx.quantize(
        reference_weight, group_size=_GROUP_SIZE, bits=_BITS, mode="affine"
    )
    dequantized = mx.dequantize(
        weight, scale, bias, group_size=_GROUP_SIZE, bits=_BITS, mode="affine"
    )
    x = mx.random.uniform(low=-1.0, high=1.0, shape=(1, m, _K)).astype(mx.bfloat16)
    mx.eval(weight, scale, bias, dequantized, x)

    candidate = mx.quantized_matmul(
        x,
        weight,
        scale,
        bias,
        transpose=True,
        group_size=_GROUP_SIZE,
        bits=_BITS,
        mode="affine",
    )
    exact = x.astype(mx.float32) @ dequantized.astype(mx.float32).T
    mx.eval(candidate, exact)

    got = np.asarray(candidate.astype(mx.float32))
    want = np.asarray(exact)
    magnitude = np.abs(want)
    error = np.abs(got - want)

    # ULP distance in the bfloat16 grid: bfloat16 is the top 16 bits of a
    # float32, so the monotone ordinal of a bfloat16 is the sign-magnitude
    # transform of that half word.
    def _ordinal(values: np.ndarray) -> np.ndarray:
        rounded = np.asarray(mx.array(values).astype(mx.bfloat16).astype(mx.float32))
        bits = rounded.astype(np.float32).view(np.uint32) >> 16
        signed = bits.astype(np.int32)
        negative = signed >= 0x8000
        return np.where(negative, 0x8000 - signed, signed).astype(np.int64)

    ulp = np.abs(_ordinal(got) - _ordinal(want))
    # Outputs that land near zero are pure cancellation: a bfloat16 ordinal gap
    # there spans many exponents and says nothing about kernel quality, so the
    # well-conditioned slice is reported alongside the raw numbers.
    conditioned = magnitude >= float(np.sqrt((want**2).mean()))

    return {
        "n": n,
        "rows": m,
        "selector": os.environ.get(_SELECTOR, "unset"),
        "variant_selector": os.environ.get(_VARIANT, "unset"),
        "max_abs_error": float(error.max()),
        "mean_abs_error": float(error.mean()),
        "max_rel_error": float((error / np.maximum(magnitude, 1e-6)).max()),
        "reference_rms": float(np.sqrt((want**2).mean())),
        "max_ulp": int(ulp.max()),
        "mean_ulp": float(ulp.mean()),
        "p50_ulp": float(np.percentile(ulp, 50)),
        "p99_ulp": float(np.percentile(ulp, 99)),
        "ulp_le_1_fraction": float((ulp <= 1).mean()),
        "ulp_le_2_fraction": float((ulp <= 2).mean()),
        "conditioned_fraction": float(conditioned.mean()),
        "conditioned_max_ulp": int(ulp[conditioned].max()),
        "conditioned_max_rel_error": float(
            (error[conditioned] / magnitude[conditioned]).max()
        ),
        "output_sum": float(got.astype(np.float64).sum()),
    }


def _run_child(args: argparse.Namespace, n: int, env: dict[str, str]) -> dict:
    environment = os.environ.copy()
    environment.update(env)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child-n",
        str(n),
        "--seed",
        str(args.seed),
        "--rows",
        str(args.rows),
    ]
    completed = subprocess.run(
        command, check=True, capture_output=True, text=True, env=environment, timeout=900
    )
    return json.loads(completed.stdout)


def main() -> None:
    args = _parse_args()
    if args.child_n is not None:
        print(json.dumps(_child(args), sort_keys=True))
        return

    records = []
    for n in _SHAPES:
        for label, env in (
            ("m8_generic", {_SELECTOR: "0"}),
            ("m8_octet_r1", {_SELECTOR: "1", _VARIANT: "r1"}),
            ("m8_octet_r2", {_SELECTOR: "1", _VARIANT: "r2"}),
            ("m8_octet_r4", {_SELECTOR: "1", _VARIANT: "r4"}),
            ("m8_octet_n2", {_SELECTOR: "1", _VARIANT: "n2"}),
            ("m8_octet_n4", {_SELECTOR: "1", _VARIANT: "n4"}),
            ("m8_octet_n8", {_SELECTOR: "1", _VARIANT: "n8"}),
        ):
            record = _run_child(args, n, env)
            record["variant"] = label
            records.append(record)

    result = {"schema": "k3-affine6-q3-octet-accuracy/v1", "records": records}
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(serialized, end="")
    if args.json_out is not None:
        args.json_out.write_text(serialized, encoding="utf-8")


if __name__ == "__main__":
    main()
