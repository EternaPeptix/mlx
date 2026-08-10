# Copyright © 2026 Apple Inc.

import os
import tempfile
import unittest

import mlx.core as mx


class TestAffine2GatherQMM(unittest.TestCase):
    @staticmethod
    def _inputs(batch, *, experts=8, out_features=32, in_features=512):
        x = mx.random.normal((batch, 1, in_features)).astype(mx.bfloat16)
        w = mx.random.normal((experts, out_features, in_features))
        qw, scales, _ = mx.quantize(w, group_size=128, bits=2)
        scales = scales.astype(mx.bfloat16)
        biases = (-2 * scales).astype(mx.bfloat16)
        rhs_indices = mx.repeat(mx.arange(experts), batch // experts)
        return x, qw, scales, biases, rhs_indices

    def _compare(self, batch, *, sorted_indices):
        x, qw, scales, biases, rhs_indices = self._inputs(batch)

        def affine(x):
            return mx.gather_qmm(
                x,
                qw,
                scales,
                biases,
                rhs_indices=rhs_indices,
                group_size=128,
                bits=2,
                mode="affine",
                sorted_indices=sorted_indices,
            )

        def affine2(x):
            return mx.gather_qmm(
                x,
                qw,
                scales,
                rhs_indices=rhs_indices,
                group_size=128,
                bits=2,
                mode="affine2",
                sorted_indices=sorted_indices,
            )

        # Alternate modes to catch accidental pipeline-cache aliasing.
        for _ in range(3):
            expected = affine(x)
            actual = affine2(x)
            mx.eval(expected, actual)
            self.assertTrue(mx.array_equal(expected, actual).item())

        compiled_affine = mx.compile(affine)(x)
        compiled_affine2 = mx.compile(affine2)(x)
        mx.eval(compiled_affine, compiled_affine2)
        self.assertTrue(mx.array_equal(compiled_affine, compiled_affine2).item())

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_short_gather_qmv_is_bit_exact(self):
        self._compare(8, sorted_indices=False)

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_sorted_gather_qmm_rhs_is_bit_exact(self):
        # B >= 16 and B / E >= 4 selects gather_qmm_rhs.
        self._compare(32, sorted_indices=True)

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_same_runtime_export_import_is_bit_exact(self):
        x, qw, scales, biases, rhs_indices = self._inputs(32)

        def affine2(value):
            return mx.gather_qmm(
                value,
                qw,
                scales,
                rhs_indices=rhs_indices,
                group_size=128,
                bits=2,
                mode="affine2",
                sorted_indices=True,
            )

        expected = mx.gather_qmm(
            x,
            qw,
            scales,
            biases,
            rhs_indices=rhs_indices,
            group_size=128,
            bits=2,
            mode="affine",
            sorted_indices=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "affine2.mlxfn")
            mx.export_function(path, affine2, x)
            imported = mx.import_function(path)
            (actual,) = imported(x)
            mx.eval(expected, actual)
        self.assertTrue(mx.array_equal(expected, actual).item())

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_unaligned_sorted_gather_qmm_rhs_is_bit_exact(self):
        tokens, top_k, experts = 5, 8, 8
        x, qw, scales, biases, _ = self._inputs(
            tokens, experts=experts, out_features=40
        )
        unsorted_indices = mx.tile(mx.arange(experts), (tokens, 1))
        order = mx.argsort(unsorted_indices.flatten())
        rhs_indices = unsorted_indices.flatten()[order]
        x = x[order // top_k]
        expected = mx.gather_qmm(
            x,
            qw,
            scales,
            biases,
            rhs_indices=rhs_indices,
            group_size=128,
            bits=2,
            mode="affine",
            sorted_indices=True,
        )
        actual = mx.gather_qmm(
            x,
            qw,
            scales,
            rhs_indices=rhs_indices,
            group_size=128,
            bits=2,
            mode="affine2",
            sorted_indices=True,
        )
        mx.eval(expected, actual)
        self.assertTrue(mx.array_equal(expected, actual).item())

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_large_imbalanced_sorted_gather_qmm_rhs_is_bit_exact(self):
        # With MLX_METAL_K3_AFFINE2_GATHER_BM8=1 this exercises the opt-in
        # short-prefill tile on deliberately uneven expert runs, including
        # runs that cross both 8- and 16-row boundaries.
        counts = [3, 5, 9, 15, 17, 31, 127, 305]
        batch = sum(counts)
        x, qw, scales, biases, _ = self._inputs(
            batch, experts=len(counts), out_features=40
        )
        rhs_indices = mx.concatenate(
            [mx.full((count,), expert) for expert, count in enumerate(counts)]
        )
        expected = mx.gather_qmm(
            x,
            qw,
            scales,
            biases,
            rhs_indices=rhs_indices,
            group_size=128,
            bits=2,
            mode="affine",
            sorted_indices=True,
        )
        actual = mx.gather_qmm(
            x,
            qw,
            scales,
            rhs_indices=rhs_indices,
            group_size=128,
            bits=2,
            mode="affine2",
            sorted_indices=True,
        )
        mx.eval(expected, actual)
        self.assertTrue(mx.array_equal(expected, actual).item())

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_expert_task_bm8_and_bm16_are_bit_exact(self):
        # With both K3 opt-in flags enabled, 4096 routed rows selects the BM8
        # task kernel and 16384 routed rows selects its BM16 counterpart.
        for counts in (
            [257, 383, 521, 719, 997, 1219],
            [1001, 2003, 3007, 4001, 5003, 1369],
        ):
            with self.subTest(batch=sum(counts)):
                batch = sum(counts)
                x, qw, scales, biases, _ = self._inputs(
                    batch, experts=len(counts), out_features=40
                )
                rhs_indices = mx.concatenate(
                    [
                        mx.full((count,), expert)
                        for expert, count in enumerate(counts)
                    ]
                )
                expected = mx.gather_qmm(
                    x,
                    qw,
                    scales,
                    biases,
                    rhs_indices=rhs_indices,
                    group_size=128,
                    bits=2,
                    mode="affine",
                    sorted_indices=True,
                )
                actual = mx.gather_qmm(
                    x,
                    qw,
                    scales,
                    rhs_indices=rhs_indices,
                    group_size=128,
                    bits=2,
                    mode="affine2",
                    sorted_indices=True,
                )
                mx.eval(expected, actual)
                self.assertTrue(mx.array_equal(expected, actual).item())

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_expert_task_switch_is_request_dynamic(self):
        env_name = "MLX_METAL_K3_AFFINE2_EXPERT_TASKS"
        original = os.environ.get(env_name)
        counts = [257, 383, 521, 719, 997, 1219]
        batch = sum(counts)
        x, qw, scales, _, _ = self._inputs(
            batch, experts=len(counts), out_features=40
        )
        rhs_indices = mx.concatenate(
            [mx.full((count,), expert) for expert, count in enumerate(counts)]
        )

        def affine2():
            return mx.gather_qmm(
                x,
                qw,
                scales,
                rhs_indices=rhs_indices,
                group_size=128,
                bits=2,
                mode="affine2",
                sorted_indices=True,
            )

        try:
            os.environ[env_name] = "invalid"
            with self.assertRaises(ValueError):
                mx.eval(affine2())

            os.environ[env_name] = "0"
            control = affine2()
            mx.eval(control)

            os.environ[env_name] = "1"
            candidate = affine2()
            mx.eval(candidate)
            self.assertTrue(mx.array_equal(control, candidate).item())
        finally:
            if original is None:
                os.environ.pop(env_name, None)
            else:
                os.environ[env_name] = original

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_expert_scale_cache_is_dynamic_and_bit_exact(self):
        env_names = (
            "MLX_METAL_K3_AFFINE2_EXPERT_TASKS",
            "MLX_METAL_K3_AFFINE2_GATHER_BM8",
            "MLX_METAL_K3_AFFINE2_SCALE_CACHE",
        )
        original = {name: os.environ.get(name) for name in env_names}
        # M=4472 guarantees the expert-task path. The partial N tile exercises
        # the cached safe loader; gs128 spans four BK32 reduction tiles.
        counts = [512] + [256 + remainder for remainder in range(1, 16)]
        batch = sum(counts)
        x, qw, scales, biases, _ = self._inputs(
            batch, experts=len(counts), out_features=40
        )
        rhs_indices = mx.concatenate(
            [mx.full((count,), expert) for expert, count in enumerate(counts)]
        )

        def affine2():
            return mx.gather_qmm(
                x,
                qw,
                scales,
                rhs_indices=rhs_indices,
                group_size=128,
                bits=2,
                mode="affine2",
                sorted_indices=True,
            )

        try:
            for name in env_names:
                os.environ[name] = "0"
            os.environ[env_names[0]] = "1"
            control = affine2()
            mx.eval(control)

            os.environ[env_names[2]] = "1"
            candidate = affine2()
            mx.eval(candidate)
            self.assertTrue(mx.array_equal(control, candidate).item())

            expected = mx.gather_qmm(
                x,
                qw,
                scales,
                biases,
                rhs_indices=rhs_indices,
                group_size=128,
                bits=2,
                mode="affine",
                sorted_indices=True,
            )
            mx.eval(expected)
            self.assertTrue(mx.array_equal(expected, candidate).item())

            os.environ[env_names[2]] = "invalid"
            with self.assertRaisesRegex(ValueError, "must be exactly 0 or 1"):
                mx.eval(affine2())
        finally:
            for name, value in original.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def test_invalid_contracts_fail_closed(self):
        x, qw, scales, biases, rhs_indices = self._inputs(8)
        common = dict(rhs_indices=rhs_indices, group_size=128, bits=2, mode="affine2")

        with self.assertRaises(ValueError):
            mx.quantize(x, group_size=128, bits=2, mode="affine2")
        with self.assertRaises(ValueError):
            mx.gather_qmm(x, qw, scales, biases, **common)
        with self.assertRaises(ValueError):
            mx.gather_qmm(x, qw, scales.astype(mx.float32), **common)
        with self.assertRaises(ValueError):
            mx.gather_qmm(x, qw, scales, **(common | {"group_size": 64}))
        with self.assertRaises(ValueError):
            mx.gather_qmm(x, qw, scales, **(common | {"bits": 4}))
        with self.assertRaises(ValueError):
            mx.gather_qmm(x, qw, scales, **(common | {"transpose": False}))
        with self.assertRaises(ValueError):
            mx.gather_qmm(x[:, :0], qw, scales, **common)
        with self.assertRaises(ValueError):
            mx.gather_qmm(x, qw, scales, group_size=128, bits=2, mode="affine2")

        x_m2 = mx.broadcast_to(x[:, :1], (8, 2, 512))
        with self.assertRaises(ValueError):
            mx.gather_qmm(x_m2, qw, scales, **common)

        with self.assertRaises(RuntimeError):
            mx.grad(
                lambda value: mx.sum(mx.gather_qmm(value, qw, scales, **common))
            )(x)

        x_bad, qw_bad, scales_bad, _, rhs_bad = self._inputs(
            8, out_features=30
        )
        with self.assertRaises(ValueError):
            mx.gather_qmm(
                x_bad,
                qw_bad,
                scales_bad,
                rhs_indices=rhs_bad,
                group_size=128,
                bits=2,
                mode="affine2",
            )

    def test_cpu_backend_fails_closed(self):
        x, qw, scales, _, rhs_indices = self._inputs(8)
        with self.assertRaises(ValueError):
            mx.gather_qmm(
                x,
                qw,
                scales,
                rhs_indices=rhs_indices,
                group_size=128,
                bits=2,
                mode="affine2",
                stream=mx.cpu,
            )


if __name__ == "__main__":
    unittest.main()
