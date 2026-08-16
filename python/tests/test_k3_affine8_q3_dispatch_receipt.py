# Copyright © 2026 Apple Inc.

"""Runtime coverage for the K3 affine8 Q3 native dispatch receipt."""

import json
import os
import subprocess
import sys
import unittest


_SELECTOR = "MLX_METAL_K3_AFFINE8_Q3_TRIPLET"
_RECEIPT_SELECTOR = "MLX_METAL_K3_AFFINE8_Q3_DISPATCH_RECEIPT"
_EXPECTED_INVALID = f"{_RECEIPT_SELECTOR} must be exactly 0 or 1"


_CHILD_SOURCE = r"""
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

import mlx.core as mx


GETTERS = {
    "total": "mlx_k3_affine8_q3_triplet_dispatch_count",
    "n4480": "mlx_k3_affine8_q3_triplet_dispatch_count_n4480",
    "n6144": "mlx_k3_affine8_q3_triplet_dispatch_count_n6144",
    "n10624": "mlx_k3_affine8_q3_triplet_dispatch_count_n10624",
}
RESET = "mlx_k3_affine8_q3_triplet_reset_dispatch_counts"


def receipt_api():
    core_file = mx.__file__
    if not core_file:
        raise RuntimeError("mlx.core has no filesystem identity")
    core_path = Path(core_file).resolve(strict=True)
    libmlx = core_path.parent / "lib" / "libmlx.dylib"
    if libmlx.is_symlink() or not libmlx.is_file():
        raise RuntimeError("libmlx must be a regular, non-symlink sibling")
    libmlx = libmlx.resolve(strict=True)
    library = ctypes.CDLL(str(libmlx))
    getters = {}
    for field, symbol in GETTERS.items():
        getter = getattr(library, symbol)
        getter.argtypes = []
        getter.restype = ctypes.c_uint64
        getters[field] = getter
    reset = getattr(library, RESET)
    reset.argtypes = []
    reset.restype = None
    return libmlx, getters, reset


def loaded_libmlx(expected):
    libsystem = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    image_count = libsystem._dyld_image_count
    image_count.argtypes = []
    image_count.restype = ctypes.c_uint32
    image_name = libsystem._dyld_get_image_name
    image_name.argtypes = [ctypes.c_uint32]
    image_name.restype = ctypes.c_char_p
    matches = []
    for index in range(image_count()):
        raw = image_name(index)
        if raw:
            path = Path(os.fsdecode(raw)).resolve()
            if path.name == "libmlx.dylib":
                matches.append(path)
    if matches != [expected]:
        raise RuntimeError(f"loaded libmlx mismatch: {matches!r} != {[expected]!r}")
    return str(matches[0])


def snapshot(getters):
    return {field: getter() for field, getter in getters.items()}


def evaluate(n):
    k = 7168
    bits = 8
    mx.random.seed(810624 + n)
    weight = mx.arange(n * (k * bits // 32), dtype=mx.uint32).reshape(
        n, k * bits // 32
    )
    scales = mx.full((n, k // 64), 0.0078125, dtype=mx.bfloat16)
    biases = mx.full((n, k // 64), -0.125, dtype=mx.bfloat16)
    x = mx.random.uniform(
        low=-1.0,
        high=1.0,
        shape=(1, 3, k),
        dtype=mx.float32,
    ).astype(mx.bfloat16)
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
    mx.synchronize()
    result = {
        "shape": list(output.shape),
        "sha256": hashlib.sha256(bytes(output)).hexdigest(),
    }
    del x, weight, scales, biases, output
    gc.collect()
    mx.clear_cache()
    return result


def main():
    case = json.loads(sys.argv[1])["case"]
    libmlx, getters, reset = receipt_api()
    loaded = loaded_libmlx(libmlx)
    reset()
    before = snapshot(getters)
    if before != {field: 0 for field in GETTERS}:
        raise RuntimeError(f"reset failed: {before!r}")

    if case == "probe":
        try:
            value = mx.zeros((1,), dtype=mx.float32)
            mx.eval(value)
            mx.synchronize()
        except RuntimeError as error:
            print(
                json.dumps(
                    {
                        "available": False,
                        "counts": snapshot(getters),
                        "error": str(error),
                        "loaded_libmlx": loaded,
                    },
                    sort_keys=True,
                )
            )
            return
        print(
            json.dumps(
                {
                    "available": True,
                    "counts": snapshot(getters),
                    "loaded_libmlx": loaded,
                },
                sort_keys=True,
            )
        )
        return

    if case == "invalid_receipt":
        try:
            evaluate(10624)
        except (RuntimeError, ValueError) as error:
            print(
                json.dumps(
                    {
                        "error": str(error),
                        "counts": snapshot(getters),
                        "loaded_libmlx": loaded,
                    },
                    sort_keys=True,
                )
            )
            return
        raise RuntimeError("invalid receipt selector unexpectedly succeeded")

    widths = (4480, 6144, 10624) if case == "receipt_on" else (10624,)
    outputs = {str(n): evaluate(n) for n in widths}
    after = snapshot(getters)
    reset()
    after_reset = snapshot(getters)
    print(
        json.dumps(
            {
                "after": after,
                "after_reset": after_reset,
                "before": before,
                "loaded_libmlx": loaded,
                "outputs": outputs,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
"""


def _run(case: str, selector: str, receipt: str | None) -> dict:
    environment = os.environ.copy()
    environment[_SELECTOR] = selector
    if receipt is None:
        environment.pop(_RECEIPT_SELECTOR, None)
    else:
        environment[_RECEIPT_SELECTOR] = receipt
    environment["MLX_ENABLE_CACHE_THRASHING_CHECK"] = "0"
    completed = subprocess.run(
        [sys.executable, "-c", _CHILD_SOURCE, json.dumps({"case": case})],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
        timeout=300,
    )
    return json.loads(completed.stdout)


@unittest.skipUnless(sys.platform == "darwin", "native Metal receipt requires macOS")
class TestK3Affine8Q3DispatchReceiptApi(unittest.TestCase):
    def test_exported_api_resolves_and_resets_without_device_work(self) -> None:
        result = _run("probe", "0", "0")
        self.assertEqual(
            result["counts"],
            {"total": 0, "n4480": 0, "n6144": 0, "n10624": 0},
        )
        self.assertTrue(result["loaded_libmlx"].endswith("/mlx/lib/libmlx.dylib"))


@unittest.skipUnless(sys.platform == "darwin", "native Metal receipt requires macOS")
class TestK3Affine8Q3DispatchReceipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        probe = _run("probe", "0", "0")
        if not probe["available"]:
            raise unittest.SkipTest(probe["error"])

    def test_receipt_is_default_off_strict_and_width_specific(self) -> None:
        generic = _run("generic", "0", "1")
        default = _run("default", "1", None)
        disabled = _run("disabled", "1", "0")
        enabled = _run("receipt_on", "1", "1")

        zeros = {"total": 0, "n4480": 0, "n6144": 0, "n10624": 0}
        for result in (generic, default, disabled):
            self.assertEqual(result["before"], zeros)
            self.assertEqual(result["after"], zeros)
            self.assertEqual(result["after_reset"], zeros)

        self.assertEqual(
            enabled["after"],
            {"total": 3, "n4480": 1, "n6144": 1, "n10624": 1},
        )
        self.assertEqual(enabled["after_reset"], zeros)

        control_digest = generic["outputs"]["10624"]["sha256"]
        for result in (default, disabled, enabled):
            self.assertEqual(
                result["outputs"]["10624"]["sha256"],
                control_digest,
            )
            self.assertEqual(result["outputs"]["10624"]["shape"], [1, 3, 10624])

    def test_invalid_receipt_fails_before_counting(self) -> None:
        result = _run("invalid_receipt", "1", "invalid")
        self.assertIn(_EXPECTED_INVALID, result["error"])
        self.assertEqual(
            result["counts"],
            {"total": 0, "n4480": 0, "n6144": 0, "n10624": 0},
        )


if __name__ == "__main__":
    unittest.main()
