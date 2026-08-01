# Copyright © 2026 Apple Inc.

import os
import tempfile
import unittest

import mlx.core as mx
import mlx_tests


def segmented_attention_reference(q, k0, v0, k1, v1, *, scale):
    def expand_heads(x):
        repeats = q.shape[1] // x.shape[1]
        return mx.repeat(x, repeats, axis=1) if repeats > 1 else x

    k = mx.concatenate((expand_heads(k0), expand_heads(k1)), axis=2)
    v = mx.concatenate((expand_heads(v0), expand_heads(v1)), axis=2)
    scores = (q * mx.array(scale, q.dtype)) @ mx.swapaxes(k, -1, -2)
    return mx.softmax(scores, axis=-1, precise=True) @ v


class TestFastSegmentedSDPA(mlx_tests.MLXTestCase):
    def make_inputs(
        self,
        *,
        batch=2,
        query_heads=12,
        heads0=3,
        heads1=2,
        query_length=7,
        length0=11,
        length1=5,
        head_dim=8,
        value_dim=6,
        dtype=mx.float32,
    ):
        mx.random.seed(63)

        def normal(shape):
            return (0.25 * mx.random.normal(shape=shape)).astype(dtype)

        return (
            normal((batch, query_heads, query_length, head_dim)),
            normal((batch, heads0, length0, head_dim)),
            normal((batch, heads0, length0, value_dim)),
            normal((batch, heads1, length1, head_dim)),
            normal((batch, heads1, length1, value_dim)),
        )

    def assert_attention_close(self, inputs, *, scale=0.37):
        expected = segmented_attention_reference(*inputs, scale=scale)
        output = mx.fast.segmented_scaled_dot_product_attention(*inputs, scale=scale)
        mx.eval(expected, output)
        tolerance = 3e-2 if output.dtype != mx.float32 else 1e-5
        self.assertEqual(output.shape, expected.shape)
        self.assertEqual(output.dtype, expected.dtype)
        self.assertTrue(
            mx.allclose(output, expected, rtol=tolerance, atol=tolerance).item()
        )

    def test_matches_concatenated_softmax_with_independent_gqa(self):
        self.assert_attention_close(self.make_inputs())

    def test_capability_fails_closed_for_bounded_memory(self):
        capabilities = mx.fast.segmented_scaled_dot_product_attention_capabilities()
        self.assertEqual(capabilities, ("composite_v1",))
        self.assertNotIn("bounded_memory_metal_v1", capabilities)

    def test_k3_dspark_contract_geometry(self):
        self.assert_attention_close(
            self.make_inputs(
                batch=1,
                query_heads=64,
                heads0=16,
                heads1=16,
                query_length=7,
                length0=29,
                length1=7,
                head_dim=64,
                value_dim=64,
                dtype=mx.bfloat16,
            ),
            scale=0.125,
        )

    def test_k3_capacity_slices_preserve_exact_semantics(self):
        mx.random.seed(117)

        def normal(shape):
            return (0.15 * mx.random.normal(shape=shape)).astype(mx.bfloat16)

        q = normal((1, 7, 64, 64)).swapaxes(1, 2)
        k0 = normal((1, 16, 41, 64))[:, :, :29, :]
        v0 = normal((1, 16, 41, 64))[:, :, :29, :]
        k1 = normal((1, 16, 16, 64))[:, :, 4:11, :]
        v1 = normal((1, 16, 16, 64))[:, :, 4:11, :]
        self.assert_attention_close((q, k0, v0, k1, v1), scale=0.125)

    def test_k3_context_tile_and_split_boundaries(self):
        context_lengths = (1, 24, 25, 26, 31, 32, 33, 120, 121, 122)
        for context_length in context_lengths:
            with self.subTest(context_length=context_length):
                self.assert_attention_close(
                    self.make_inputs(
                        batch=1,
                        query_heads=64,
                        heads0=16,
                        heads1=16,
                        query_length=7,
                        length0=context_length,
                        length1=7,
                        head_dim=64,
                        value_dim=64,
                        dtype=mx.bfloat16,
                    ),
                    scale=0.125,
                )

    def test_k3_adversarial_bank_dominance(self):
        q = mx.ones((1, 64, 7, 64), dtype=mx.bfloat16)
        k0 = mx.full((1, 16, 33, 64), 10.0, dtype=mx.bfloat16)
        v0 = mx.full((1, 16, 33, 64), 7.0, dtype=mx.bfloat16)
        k1 = mx.full((1, 16, 7, 64), -10.0, dtype=mx.bfloat16)
        v1 = mx.full((1, 16, 7, 64), -11.0, dtype=mx.bfloat16)
        output = mx.fast.segmented_scaled_dot_product_attention(
            q, k0, v0, k1, v1, scale=0.125
        )
        expected = mx.full(output.shape, 7.0, dtype=mx.bfloat16)
        mx.eval(output, expected)
        self.assertTrue(mx.all(mx.isfinite(output)).item())
        self.assertTrue(mx.allclose(output, expected, rtol=0.0, atol=0.0).item())

    def test_k3_compile_and_vmap_transform_gates(self):
        inputs = self.make_inputs(
            batch=1,
            query_heads=64,
            heads0=16,
            heads1=16,
            query_length=7,
            length0=33,
            length1=7,
            head_dim=64,
            value_dim=64,
            dtype=mx.bfloat16,
        )

        def segmented(*args):
            return mx.fast.segmented_scaled_dot_product_attention(*args, scale=0.125)

        eager = segmented(*inputs)
        compiled = mx.compile(segmented)(*inputs)
        batched_inputs = tuple(mx.stack((x, x * 0.5)) for x in inputs)
        vmapped = mx.vmap(segmented)(*batched_inputs)
        expected_vmapped = mx.stack(
            (segmented(*inputs), segmented(*(x * 0.5 for x in inputs)))
        )
        mx.eval(eager, compiled, vmapped, expected_vmapped)
        self.assertTrue(mx.allclose(compiled, eager, rtol=0.03, atol=0.03).item())
        self.assertTrue(
            mx.allclose(vmapped, expected_vmapped, rtol=0.03, atol=0.03).item()
        )

    def test_k3_shapeless_compile_does_not_reuse_static_batch_geometry(self):
        inputs = self.make_inputs(
            batch=1,
            query_heads=64,
            heads0=16,
            heads1=16,
            query_length=7,
            length0=33,
            length1=7,
            head_dim=64,
            value_dim=64,
            dtype=mx.bfloat16,
        )

        def segmented(*args):
            return mx.fast.segmented_scaled_dot_product_attention(*args, scale=0.125)

        compiled = mx.compile(segmented, shapeless=True)
        batch1_output = compiled(*inputs)
        batch2_inputs = tuple(mx.concatenate((x, x * 0.5), axis=0) for x in inputs)
        batch2_output = compiled(*batch2_inputs)
        batch1_expected = segmented_attention_reference(*inputs, scale=0.125)
        batch2_expected = segmented_attention_reference(*batch2_inputs, scale=0.125)
        mx.eval(batch1_output, batch2_output, batch1_expected, batch2_expected)
        self.assertTrue(
            mx.allclose(batch1_output, batch1_expected, rtol=0.03, atol=0.03).item()
        )
        self.assertTrue(
            mx.allclose(batch2_output, batch2_expected, rtol=0.03, atol=0.03).item()
        )

    def test_k3_export_import_round_trip(self):
        inputs = self.make_inputs(
            batch=1,
            query_heads=64,
            heads0=16,
            heads1=16,
            query_length=7,
            length0=33,
            length1=7,
            head_dim=64,
            value_dim=64,
            dtype=mx.bfloat16,
        )

        def segmented(*args):
            return mx.fast.segmented_scaled_dot_product_attention(*args, scale=0.125)

        expected = segmented(*inputs)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "segmented_sdpa.mlxfn")
            mx.export_function(path, segmented, *inputs)
            imported = mx.import_function(path)
            (output,) = imported(*inputs)
            mx.eval(expected, output)
            self.assertTrue(mx.allclose(output, expected, rtol=0.03, atol=0.03).item())

    def test_k3_training_uses_composite_fallback(self):
        inputs = self.make_inputs(
            batch=1,
            query_heads=64,
            heads0=16,
            heads1=16,
            query_length=7,
            length0=9,
            length1=7,
            head_dim=64,
            value_dim=64,
            dtype=mx.bfloat16,
        )
        cotangent = mx.ones((1, 64, 7, 64), dtype=mx.bfloat16)

        def segmented(*args):
            return mx.fast.segmented_scaled_dot_product_attention(*args, scale=0.125)

        output, gradients = mx.vjp(segmented, inputs, [cotangent])
        mx.eval(*output, *gradients)
        self.assertEqual(output[0].shape, cotangent.shape)
        self.assertTrue(mx.all(mx.isfinite(output[0])).item())
        for gradient, primal in zip(gradients, inputs):
            self.assertEqual(gradient.shape, primal.shape)
            self.assertTrue(mx.all(mx.isfinite(gradient)).item())

    @unittest.skipUnless(mx.metal.is_available(), "Metal is not available")
    def test_k3_allocator_delta_is_context_invariant(self):
        fixed_workspace = 4 * 1 * 64 * 7 * (64 + 1 + 1) * 4
        output_bytes = 1 * 64 * 7 * 64 * 2

        def peak_delta(context_length):
            inputs = tuple(
                mx.zeros(shape, dtype=mx.bfloat16)
                for shape in (
                    (1, 64, 7, 64),
                    (1, 16, context_length, 64),
                    (1, 16, context_length, 64),
                    (1, 16, 7, 64),
                    (1, 16, 7, 64),
                )
            )
            mx.eval(*inputs)
            mx.synchronize()
            mx.clear_cache()
            baseline = mx.get_active_memory()
            mx.reset_peak_memory()
            output = mx.fast.segmented_scaled_dot_product_attention(
                *inputs, scale=0.125
            )
            mx.eval(output)
            mx.synchronize()
            return mx.get_peak_memory() - baseline

        small_delta = peak_delta(512)
        large_delta = peak_delta(8192)
        allocator_slack = 64 * 1024
        expected = fixed_workspace + output_bytes
        self.assertLessEqual(small_delta, expected + allocator_slack)
        self.assertLessEqual(large_delta, expected + allocator_slack)
        self.assertLessEqual(abs(large_delta - small_delta), allocator_slack)

    def test_explicit_cpu_stream(self):
        with mx.stream(mx.cpu):
            inputs = self.make_inputs(
                batch=1,
                query_heads=4,
                heads0=2,
                heads1=1,
                query_length=3,
                length0=5,
                length1=2,
                head_dim=4,
                value_dim=3,
            )
            expected = segmented_attention_reference(*inputs, scale=0.5)
            output = mx.fast.segmented_scaled_dot_product_attention(
                *inputs, scale=0.5, stream=mx.cpu
            )
            mx.eval(expected, output)
        self.assertTrue(mx.allclose(output, expected, rtol=1e-5, atol=1e-5).item())

    def test_float16_bfloat16_and_dtype_promotion(self):
        for dtype in (mx.float16, mx.bfloat16):
            with self.subTest(dtype=dtype):
                self.assert_attention_close(self.make_inputs(dtype=dtype))

        inputs = list(self.make_inputs(dtype=mx.float16))
        inputs[3] = inputs[3].astype(mx.float32)
        output = mx.fast.segmented_scaled_dot_product_attention(*inputs, scale=0.37)
        self.assertEqual(output.dtype, mx.float32)
        self.assert_attention_close(inputs)

    def test_noncontiguous_inputs_and_distinct_bank_lengths(self):
        mx.random.seed(91)

        def normal(shape):
            return 0.2 * mx.random.normal(shape=shape)

        inputs = (
            normal((1, 5, 8, 4)).swapaxes(1, 2),
            normal((1, 13, 2, 4)).swapaxes(1, 2),
            normal((1, 13, 2, 7)).swapaxes(1, 2),
            normal((1, 3, 4, 4)).swapaxes(1, 2),
            normal((1, 3, 4, 7)).swapaxes(1, 2),
        )
        self.assert_attention_close(inputs, scale=-0.29)

    def test_compile_and_vmap_match_eager(self):
        inputs = self.make_inputs(
            batch=1,
            query_heads=4,
            heads0=2,
            heads1=1,
            query_length=2,
            length0=3,
            length1=2,
            head_dim=4,
            value_dim=3,
        )

        def segmented(*args):
            return mx.fast.segmented_scaled_dot_product_attention(*args, scale=0.31)

        eager = segmented(*inputs)
        compiled = mx.compile(segmented)(*inputs)
        batched_inputs = tuple(mx.stack((x, x * 0.5)) for x in inputs)
        vmapped = mx.vmap(segmented)(*batched_inputs)
        expected_vmapped = mx.stack(
            (segmented(*inputs), segmented(*(x * 0.5 for x in inputs)))
        )
        mx.eval(eager, compiled, vmapped, expected_vmapped)
        self.assertTrue(mx.allclose(compiled, eager, rtol=1e-5, atol=1e-5).item())
        self.assertTrue(
            mx.allclose(vmapped, expected_vmapped, rtol=1e-5, atol=1e-5).item()
        )

    def test_stable_when_one_bank_dominates(self):
        q = mx.ones((1, 2, 1, 2))
        k0 = mx.full((1, 1, 3, 2), 100.0)
        v0 = mx.full((1, 1, 3, 2), 7.0)
        k1 = mx.full((1, 1, 2, 2), -100.0)
        v1 = mx.full((1, 1, 2, 2), -11.0)
        output = mx.fast.segmented_scaled_dot_product_attention(
            q, k0, v0, k1, v1, scale=1.0
        )
        mx.eval(output)
        self.assertTrue(mx.all(mx.isfinite(output)).item())
        expected = mx.full(output.shape, 7.0, dtype=output.dtype)
        self.assertTrue(mx.allclose(output, expected).item())

    def test_gradients_match_concatenated_reference(self):
        inputs = self.make_inputs(
            batch=1,
            query_heads=4,
            heads0=2,
            heads1=1,
            query_length=2,
            length0=3,
            length1=2,
            head_dim=3,
            value_dim=2,
        )
        cotangent = mx.ones((1, 4, 2, 2))

        def reference(*args):
            return segmented_attention_reference(*args, scale=0.31)

        def segmented(*args):
            return mx.fast.segmented_scaled_dot_product_attention(*args, scale=0.31)

        expected_output, expected_gradients = mx.vjp(reference, inputs, [cotangent])
        output, gradients = mx.vjp(segmented, inputs, [cotangent])
        self.assertTrue(mx.allclose(output[0], expected_output[0]).item())
        for gradient, expected in zip(gradients, expected_gradients):
            self.assertTrue(
                mx.allclose(gradient, expected, rtol=1e-5, atol=1e-5).item()
            )

    def test_shape_and_type_errors(self):
        q, k0, v0, k1, v1 = self.make_inputs(
            batch=1,
            query_heads=4,
            heads0=2,
            heads1=1,
            query_length=3,
            length0=5,
            length1=2,
        )

        def call(*args):
            return mx.fast.segmented_scaled_dot_product_attention(*args, scale=1.0)

        bad_inputs = (
            (q[0], k0, v0, k1, v1),
            (q, mx.zeros((2, 2, 5, 8)), v0, k1, v1),
            (q, k0, mx.zeros((1, 1, 5, 6)), k1, v1),
            (q, k0, mx.zeros((1, 2, 4, 6)), k1, v1),
            (q, mx.zeros((1, 2, 5, 7)), v0, k1, v1),
            (q, k0, v0, mx.zeros((1, 3, 2, 8)), v1),
            (q, k0, v0, k1, mx.zeros((1, 1, 2, 5))),
            (mx.zeros((1, 0, 3, 8)), k0, v0, k1, v1),
            (mx.zeros((1, 4, 0, 8)), k0, v0, k1, v1),
            (q, mx.zeros((1, 2, 0, 8)), mx.zeros((1, 2, 0, 6)), k1, v1),
        )
        for inputs in bad_inputs:
            with (
                self.subTest(shapes=tuple(x.shape for x in inputs)),
                self.assertRaises(ValueError),
            ):
                call(*inputs)

        integer_inputs = tuple(x.astype(mx.int32) for x in (q, k0, v0, k1, v1))
        with self.assertRaises(ValueError):
            call(*integer_inputs)


if __name__ == "__main__":
    unittest.main()
