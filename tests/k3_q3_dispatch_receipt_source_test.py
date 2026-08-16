#!/usr/bin/env python3
"""Source-level guardrails for the K3 affine8 Q3 native dispatch receipt."""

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
            "mlx_k3_affine8_q3_triplet_dispatch_count",
            "mlx_k3_affine8_q3_triplet_dispatch_count_n4480",
            "mlx_k3_affine8_q3_triplet_dispatch_count_n6144",
            "mlx_k3_affine8_q3_triplet_dispatch_count_n10624",
            "mlx_k3_affine8_q3_triplet_reset_dispatch_counts",
        ):
            self.assertRegex(
                self.header,
                rf'extern\s+"C"\s+MLX_API[^;]*\b{symbol}\s*\(',
            )
            self.assertRegex(
                self.source,
                rf'extern\s+"C"\s+MLX_API[^{{]*\b{symbol}\s*\([^{{]*\)\s*noexcept\s*{{',
            )

    def test_counters_are_relaxed_and_process_local(self) -> None:
        counters = (
            "k3_affine8_q3_triplet_dispatch_count",
            "k3_affine8_q3_triplet_dispatch_count_n4480",
            "k3_affine8_q3_triplet_dispatch_count_n6144",
            "k3_affine8_q3_triplet_dispatch_count_n10624",
        )
        for counter in counters:
            self.assertIn(
                f"std::atomic<std::uint64_t> {counter}{{0}};",
                self.source,
            )
            self.assertEqual(self.source.count(f"{counter}.fetch_add("), 1)
            self.assertNotRegex(self.source, rf"{counter}.*fstream")

    def test_reset_clears_aggregate_and_each_packed_width_counter(self) -> None:
        reset = re.search(
            r"mlx_k3_affine8_q3_triplet_reset_dispatch_counts\(\) noexcept "
            r"\{(?P<body>.*?)\n\}",
            self.source,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(reset)
        body = reset.group("body")
        for counter in (
            "k3_affine8_q3_triplet_dispatch_count",
            "k3_affine8_q3_triplet_dispatch_count_n4480",
            "k3_affine8_q3_triplet_dispatch_count_n6144",
            "k3_affine8_q3_triplet_dispatch_count_n10624",
        ):
            self.assertIn(f"{counter}.store(", body)

    def test_receipt_selector_is_cached_default_off_and_strict(self) -> None:
        selector = re.search(
            r"bool k3_affine8_q3_dispatch_receipt_enabled\(\) \{(?P<body>.*?)\n\}",
            self.source,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(selector)
        body = selector.group("body")
        self.assertIn("static const bool enabled", body)
        self.assertEqual(
            body.count("MLX_METAL_K3_AFFINE8_Q3_DISPATCH_RECEIPT"),
            2,
        )
        self.assertNotIn('std::getenv("MLX_METAL_K3_AFFINE8_Q3_TRIPLET")', body)
        self.assertRegex(body, r'value == nullptr \|\| std::string\(value\) == "0"')
        self.assertRegex(body, r'std::string\(value\) == "1"')
        self.assertIn("must be exactly 0 or 1", body)

    def test_increment_is_inside_exact_q3_guard_before_dispatch(self) -> None:
        guard = re.search(
            r'if \(mode == "affine" && biases && group_size == 64 && bits == 8 &&'
            r'.*?B == 1 && M == 3 &&.*?is_k3_affine8_q3_triplet_shape\('
            r'.*?k3_affine8_q3_triplet_enabled\(\)\) \{(?P<body>.*?)\n  \}',
            self.source,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(guard)
        body = guard.group("body")
        receipt_gate = body.index("k3_affine8_q3_dispatch_receipt_enabled()")
        increment = body.index("k3_affine8_q3_triplet_dispatch_count.fetch_add(")
        n4480 = body.index("k3_affine8_q3_triplet_dispatch_count_n4480.fetch_add(")
        n6144 = body.index("k3_affine8_q3_triplet_dispatch_count_n6144.fetch_add(")
        n10624 = body.index("k3_affine8_q3_triplet_dispatch_count_n10624.fetch_add(")
        dispatch = body.index("qmv_k3_affine8_q3_triplet(")
        returned = body.index("return;")
        self.assertLess(receipt_gate, increment)
        for width_increment in (n4480, n6144, n10624):
            self.assertLess(increment, width_increment)
            self.assertLess(width_increment, dispatch)
        self.assertLess(dispatch, returned)


if __name__ == "__main__":
    unittest.main()
