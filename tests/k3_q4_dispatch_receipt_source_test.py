#!/usr/bin/env python3
"""Source-level guardrails for the K3 Q4 native dispatch receipt."""

from __future__ import annotations

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "mlx" / "backend" / "metal" / "quantized.cpp"
HEADER = ROOT / "mlx" / "backend" / "metal" / "k3_dispatch_receipt.h"


class DispatchReceiptSourceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = SOURCE.read_text()
        cls.header = HEADER.read_text()

    def test_symbols_have_c_abi_and_default_visibility(self) -> None:
        for symbol in (
            "mlx_k3_affine6_q4_quad_dispatch_count",
            "mlx_k3_affine6_q4_quad_reset_dispatch_count",
        ):
            self.assertRegex(
                self.header,
                rf'extern\s+"C"\s+MLX_API[^;]*\b{symbol}\s*\(',
            )
            self.assertRegex(
                self.source,
                rf'extern\s+"C"\s+MLX_API[^{{]*\b{symbol}\s*\([^{{]*\)\s*noexcept\s*{{',
            )

    def test_counter_is_relaxed_and_process_local(self) -> None:
        self.assertIn(
            "std::atomic<std::uint64_t> k3_affine6_q4_quad_dispatch_count{0};",
            self.source,
        )
        self.assertEqual(
            self.source.count("k3_affine6_q4_quad_dispatch_count.fetch_add("),
            1,
        )
        self.assertNotRegex(self.source, r"k3_affine6_q4_quad_dispatch_count.*fstream")

    def test_receipt_selector_is_cached_default_off_and_strict(self) -> None:
        selector = re.search(
            r"bool k3_affine6_q4_dispatch_receipt_enabled\(\) \{(?P<body>.*?)\n\}",
            self.source,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(selector)
        body = selector.group("body")
        self.assertIn("static const bool enabled", body)
        self.assertIn("MLX_METAL_K3_AFFINE6_Q4_DISPATCH_RECEIPT", body)
        self.assertRegex(body, r'value == nullptr \|\| std::string\(value\) == "0"')
        self.assertRegex(body, r'std::string\(value\) == "1"')
        self.assertIn("must be exactly 0 or 1", body)

    def test_increment_is_inside_exact_q4_guard_before_dispatch(self) -> None:
        guard = re.search(
            r'if \(mode == "affine" && biases && group_size == 64 && bits == 6 &&'
            r'.*?M == 4 &&.*?is_k3_affine6_q4_quad_shape\('
            r'.*?k3_affine6_q4_quad_enabled\(\)\) \{(?P<body>.*?)\n  \}',
            self.source,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(guard)
        body = guard.group("body")
        receipt_gate = body.index("k3_affine6_q4_dispatch_receipt_enabled()")
        increment = body.index("k3_affine6_q4_quad_dispatch_count.fetch_add(")
        dispatch = body.index("qmv_k3_affine6_q4_quad(")
        returned = body.index("return;")
        self.assertLess(receipt_gate, increment)
        self.assertLess(increment, dispatch)
        self.assertLess(dispatch, returned)


if __name__ == "__main__":
    unittest.main()
