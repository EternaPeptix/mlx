# Copyright © 2026 Apple Inc.

"""Regression coverage for the opt-in Kimi K3 affine-8 row-pair QMV."""

import json
import os
import subprocess
import sys
import unittest

import mlx.core as mx
import mlx_tests


_SELECTOR = "MLX_METAL_K3_AFFINE8_ROWPAIR"
_PRODUCTION_SHAPES = (
    (7168, 896),
    (7168, 3072),
    (7168, 3584),
    (3584, 7168),
    (3072, 7168),
)


_CHILD_SOURCE = r"""
import gc
import hashlib
import json
import sys

import mlx.core as mx


PRODUCTION_SHAPES = (
    (7168, 896),
    (7168, 3072),
    (7168, 3584),
    (3584, 7168),
    (3072, 7168),
)


def arrays(m, k, n, *, layout="flat", seed=1626):
    mx.random.seed(seed + 17 * m + 3 * k + n)
    packed_width = k // 4
    groups = k // 64
    weight = mx.random.randint(
        0,
        (1 << 31) - 1,
        shape=(n, packed_width),
        dtype=mx.uint32,
    )
    scales = mx.random.uniform(
        low=0.001,
        high=0.03125,
        shape=(n, groups),
        dtype=mx.float32,
    ).astype(mx.bfloat16)
    biases = mx.random.uniform(
        low=-0.5,
        high=0.5,
        shape=(n, groups),
        dtype=mx.float32,
    ).astype(mx.bfloat16)
    x = mx.random.uniform(
        low=-1.0,
        high=1.0,
        shape=(m, k),
        dtype=mx.float32,
    ).astype(mx.bfloat16)

    if layout == "batch1":
        x = x.reshape(1, m, k)
    elif layout == "flattened_2x4":
        if m != 8:
            raise ValueError("flattened_2x4 requires m == 8")
        x = x.reshape(2, 4, k)
    elif layout == "singleton_batched_weights":
        x = x.reshape(1, m, k)
        weight = weight[None]
        scales = scales[None]
        biases = biases[None]
    elif layout == "batch2":
        if m != 8:
            raise ValueError("batch2 requires m == 8")
        x = mx.stack([x, x * mx.array(0.5, dtype=x.dtype)])
        weight = mx.stack([weight, weight])
        scales = mx.stack([scales, scales])
        biases = mx.stack([biases, biases])
    elif layout != "flat":
        raise ValueError(f"unknown layout {layout!r}")
    return x, weight, scales, biases


def evaluate(m, k, n, *, layout="flat", seed=1626):
    x, weight, scales, biases = arrays(m, k, n, layout=layout, seed=seed)
    output = mx.quantized_matmul(
        x,
        weight,
        scales,
        biases,
        transpose=True,
        group_size=64,
        bits=8,
        mode="affine",
    )
    mx.eval(output)
    digest = hashlib.sha256(bytes(output)).hexdigest()
    shape = tuple(output.shape)
    del x, weight, scales, biases, output
    gc.collect()
    return {"digest": digest, "shape": shape}


def main():
    request = json.loads(sys.argv[1])
    mode = request["mode"]
    result = {}
    if mode == "probe":
        try:
            evaluate(8, 7168, 896)
        except ValueError as error:
            result["selector_reached"] = "MLX_METAL_K3_AFFINE8_ROWPAIR" in str(error)
        else:
            result["selector_reached"] = False
    elif mode == "digests":
        for k, n in PRODUCTION_SHAPES:
            result[f"flat:{k}:{n}"] = evaluate(8, k, n)
        for layout in ("batch1", "flattened_2x4", "singleton_batched_weights"):
            result[f"{layout}:7168:896"] = evaluate(
                8,
                7168,
                896,
                layout=layout,
                seed=3553,
            )
    elif mode == "malformed_matches":
        cases = [("flat", k, n) for k, n in PRODUCTION_SHAPES]
        cases.extend(
            (layout, 7168, 896)
            for layout in ("batch1", "flattened_2x4", "singleton_batched_weights")
        )
        for layout, k, n in cases:
            key = f"{layout}:{k}:{n}"
            try:
                evaluate(8, k, n, layout=layout, seed=3558)
            except ValueError as error:
                result[key] = "MLX_METAL_K3_AFFINE8_ROWPAIR" in str(error)
            else:
                result[key] = False
    elif mode == "controls":
        for width in (*range(1, 8), 9):
            result[f"width:{width}"] = evaluate(width, 7168, 896, seed=3559)
        result["nonmatching_m8"] = evaluate(8, 7168, 1024, seed=3560)
        result["batched_b2_m8"] = evaluate(
            8,
            7168,
            896,
            layout="batch2",
            seed=3561,
        )
        # The former future-only packed-front shape must remain on stock MLX.
        result["removed_packed_front_m8"] = evaluate(8, 7168, 10624, seed=3562)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
"""


def _run_child(mode: str, selector: str | None) -> dict:
    environment = os.environ.copy()
    environment["MLX_ENABLE_CACHE_THRASHING_CHECK"] = "0"
    if selector is None:
        environment.pop(_SELECTOR, None)
    else:
        environment[_SELECTOR] = selector
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            _CHILD_SOURCE,
            json.dumps({"mode": mode}),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
        timeout=180,
    )
    return json.loads(completed.stdout)


@unittest.skipUnless(mx.metal.is_available(), "Metal is not available")
class TestK3Affine8RowPair(mlx_tests.MLXTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        probe = _run_child("probe", "malformed")
        if not probe["selector_reached"]:
            architecture = mx.device_info().get("architecture", "unknown")
            raise unittest.SkipTest(
                "this Metal architecture routes M=8 through QMM before the "
                f"row-pair selector ({architecture})"
            )

    def test_matching_production_shapes_are_bit_exact(self):
        unset = _run_child("digests", None)
        disabled = _run_child("digests", "0")
        enabled = _run_child("digests", "1")
        self.assertEqual(unset, disabled)
        self.assertEqual(disabled, enabled)
        flat_shapes = {
            tuple(map(int, key.split(":")[1:]))
            for key in enabled
            if key.startswith("flat:")
        }
        self.assertEqual(
            flat_shapes,
            set(_PRODUCTION_SHAPES),
        )

    def test_malformed_selector_reaches_every_matching_layout(self):
        results = _run_child("malformed_matches", "malformed")
        self.assertTrue(results)
        self.assertTrue(all(results.values()), results)

    def test_unsupported_widths_shapes_and_batches_fail_closed(self):
        results = _run_child("controls", "malformed")
        self.assertEqual(
            {key for key in results if key.startswith("width:")},
            {*(f"width:{width}" for width in range(1, 8)), "width:9"},
        )
        self.assertIn("nonmatching_m8", results)
        self.assertIn("batched_b2_m8", results)
        self.assertIn("removed_packed_front_m8", results)


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
