# Copyright © 2026 Apple Inc.

"""Regression coverage for the opt-in Kimi K3 affine-6 Q4 quad QMV."""

import json
import os
import subprocess
import sys
import unittest

import mlx.core as mx
import mlx_tests


_SELECTOR = "MLX_METAL_K3_AFFINE6_Q4_QUAD"
_AUX_METALLIB = "MLX_METAL_K3_AFFINE6_Q4_AUX_METALLIB"
_AMBIENT_AUX_METALLIB = os.environ.get(_AUX_METALLIB)
_PRODUCTION_SHAPES = ((7168, 18432), (7168, 6144))


_CHILD_SOURCE = r"""
import gc
import hashlib
import json
import sys

import mlx.core as mx


PRODUCTION_SHAPES = ((7168, 18432), (7168, 6144))


def evaluate(m, k, n, *, layout="batch1", bits=6, seed=4517):
    mx.random.seed(seed + 19 * m + 3 * k + n + bits)
    packed_width = k * bits // 32
    weight = mx.arange(n * packed_width, dtype=mx.uint32).reshape(
        n, packed_width
    )
    scales = mx.full((n, k // 64), 0.0078125, dtype=mx.bfloat16)
    biases = mx.full((n, k // 64), -0.125, dtype=mx.bfloat16)
    x = mx.random.uniform(
        low=-1.0,
        high=1.0,
        shape=(m, k),
        dtype=mx.float32,
    ).astype(mx.bfloat16)
    if layout == "batch1":
        x = x[None]
    elif layout != "flat":
        raise ValueError(f"unknown layout {layout!r}")

    output = mx.quantized_matmul(
        x,
        weight,
        scales,
        biases,
        transpose=True,
        group_size=64,
        bits=bits,
        mode="affine",
    )
    mx.eval(output)
    result = {
        "digest": hashlib.sha256(bytes(output)).hexdigest(),
        "shape": tuple(output.shape),
    }
    del x, weight, scales, biases, output
    gc.collect()
    mx.clear_cache()
    return result


def selector_reached(m, k, n, *, layout="batch1", bits=6):
    try:
        evaluate(m, k, n, layout=layout, bits=bits)
    except ValueError as error:
        return "MLX_METAL_K3_AFFINE6_Q4_QUAD" in str(error)
    return False


def error_message(m, k, n, *, layout="batch1", bits=6):
    try:
        evaluate(m, k, n, layout=layout, bits=bits)
    except (RuntimeError, ValueError) as error:
        return str(error)
    return None


def main():
    mode = json.loads(sys.argv[1])["mode"]
    result = {}
    if mode == "probe":
        result["selector_reached"] = selector_reached(4, 7168, 6144)
    elif mode == "digests":
        for k, n in PRODUCTION_SHAPES:
            result[f"batch1:{k}:{n}"] = evaluate(4, k, n)
    elif mode == "malformed_matches":
        for k, n in PRODUCTION_SHAPES:
            result[f"batch1:{k}:{n}"] = selector_reached(4, k, n)
    elif mode == "controls":
        for width in (1, 2, 3, 8):
            result[f"width:{width}"] = evaluate(width, 7168, 6144)
        result["flat_m4"] = evaluate(4, 7168, 6144, layout="flat")
        result["neighbor_n"] = evaluate(4, 7168, 6152)
        result["affine8"] = evaluate(4, 7168, 6144, bits=8)
    elif mode == "aux_probe":
        result["error"] = error_message(4, 7168, 6144)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
"""


def _run_child(
    mode: str,
    selector: str | None,
    aux_metallib: str | None = None,
) -> dict:
    environment = os.environ.copy()
    environment["MLX_ENABLE_CACHE_THRASHING_CHECK"] = "0"
    if selector is None:
        environment.pop(_SELECTOR, None)
    else:
        environment[_SELECTOR] = selector
    if aux_metallib is None and _AMBIENT_AUX_METALLIB is None:
        environment.pop(_AUX_METALLIB, None)
    else:
        environment[_AUX_METALLIB] = (
            aux_metallib
            if aux_metallib is not None
            else _AMBIENT_AUX_METALLIB
        )
    completed = subprocess.run(
        [sys.executable, "-c", _CHILD_SOURCE, json.dumps({"mode": mode})],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
        timeout=300,
    )
    return json.loads(completed.stdout)


@unittest.skipUnless(mx.metal.is_available(), "Metal is not available")
class TestK3Affine6Q4Quad(mlx_tests.MLXTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        probe = _run_child("probe", "malformed")
        if not probe["selector_reached"]:
            architecture = mx.device_info().get("architecture", "unknown")
            raise unittest.SkipTest(
                "this Metal architecture routes M=4 through QMM before the "
                f"affine-6 Q4 selector ({architecture})"
            )

    def test_production_shapes_are_bit_exact(self):
        unset = _run_child("digests", None)
        disabled = _run_child("digests", "0")
        enabled = _run_child("digests", "1")
        self.assertEqual(unset, disabled)
        self.assertEqual(disabled, enabled)
        self.assertEqual(
            {
                tuple(map(int, key.split(":")[1:]))
                for key in enabled
                if key.startswith("batch1:")
            },
            set(_PRODUCTION_SHAPES),
        )
        self.assertEqual(
            tuple(enabled["batch1:7168:18432"]["shape"]),
            (1, 4, 18432),
        )

    def test_selector_is_strict_and_only_reached_for_exact_matches(self):
        matching = _run_child("malformed_matches", "malformed")
        self.assertTrue(matching)
        self.assertTrue(all(matching.values()), matching)

        controls = _run_child("controls", "malformed")
        self.assertEqual(
            {key for key in controls if key.startswith("width:")},
            {"width:1", "width:2", "width:3", "width:8"},
        )
        self.assertIn("flat_m4", controls)
        self.assertIn("neighbor_n", controls)
        self.assertIn("affine8", controls)

    def test_auxiliary_metallib_path_is_strict(self):
        probe = _run_child("aux_probe", "1", "relative.metallib")
        self.assertIsNotNone(probe["error"])
        self.assertIn(_AUX_METALLIB, probe["error"])
        self.assertIn("absolute path ending in .metallib", probe["error"])


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
