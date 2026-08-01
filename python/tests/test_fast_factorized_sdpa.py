# Copyright © 2026 Apple Inc.

import os
import tempfile
import unittest

import mlx.core as mx
import mlx_tests


def factorized_attention_reference(
    q0, k0, v, q1, k1, *, scale0, scale1, mask=None
):
    def source_scores(q, k, scale):
        batch, query_heads, query_length, feature_dim = q.shape
        key_heads = k.shape[1]
        repeats = query_heads // key_heads
        q = q * mx.array(scale, q.dtype)
        if repeats > 1:
            q = q.reshape(
                batch, key_heads, repeats, query_length, feature_dim
            )
            k = mx.expand_dims(k, 2)
        scores = q @ mx.swapaxes(k, -1, -2)
        if repeats > 1:
            scores = scores.reshape(
                batch, query_heads, query_length, k.shape[-2]
            )
        return scores

    scores = source_scores(q0, k0, scale0) + source_scores(q1, k1, scale1)
    if mask is not None:
        if isinstance(mask, str):
            query_length = q0.shape[-2]
            key_length = k0.shape[-2]
            query_indices = mx.arange(key_length - query_length, key_length)
            key_indices = mx.arange(key_length)
            mask = query_indices[:, None] >= key_indices[None]
        if mask.dtype == mx.bool_:
            scores = mx.where(mask, scores, mx.finfo(scores.dtype).min)
        else:
            scores = scores + mask

    probabilities = mx.softmax(scores, axis=-1, precise=True)
    batch, query_heads, query_length, key_length = probabilities.shape
    value_heads = v.shape[1]
    repeats = query_heads // value_heads
    if repeats > 1:
        probabilities = probabilities.reshape(
            batch, value_heads, repeats, query_length, key_length
        )
        v = mx.expand_dims(v, 2)
    output = probabilities @ v
    if repeats > 1:
        output = output.reshape(
            batch, query_heads, query_length, output.shape[-1]
        )
    return output


class TestFastFactorizedSDPA(mlx_tests.MLXTestCase):
    def make_inputs(
        self,
        *,
        batch=2,
        query_heads=12,
        primary_heads=3,
        secondary_heads=2,
        query_length=9,
        key_length=17,
        primary_dim=8,
        secondary_dim=4,
        value_dim=6,
        dtype=mx.float32,
    ):
        mx.random.seed(17)

        def normal(shape):
            return (0.25 * mx.random.normal(shape=shape)).astype(dtype)

        return (
            normal((batch, query_heads, query_length, primary_dim)),
            normal((batch, primary_heads, key_length, primary_dim)),
            normal((batch, primary_heads, key_length, value_dim)),
            normal((batch, query_heads, query_length, secondary_dim)),
            normal((batch, secondary_heads, key_length, secondary_dim)),
        )

    def assert_attention_close(
        self, inputs, *, scale0=0.37, scale1=-0.21, mask=None
    ):
        expected = factorized_attention_reference(
            *inputs, scale0=scale0, scale1=scale1, mask=mask
        )
        output = mx.fast.factorized_scaled_dot_product_attention(
            *inputs, scale0=scale0, scale1=scale1, mask=mask
        )
        mx.eval(expected, output)
        tolerance = 2e-2 if output.dtype != mx.float32 else 1e-5
        self.assertEqual(output.shape, expected.shape)
        self.assertTrue(
            mx.allclose(output, expected, rtol=tolerance, atol=tolerance).item()
        )

    def make_k3_inputs(
        self,
        *,
        query_heads=48,
        primary_heads=48,
        query_length=9,
        key_length=17,
        dtype=mx.bfloat16,
        noncontiguous=False,
    ):
        mx.random.seed(41)

        def normal(shape):
            return (0.15 * mx.random.normal(shape=shape)).astype(dtype)

        if noncontiguous:
            q0 = normal((1, query_length, query_heads, 128)).swapaxes(1, 2)
            k0 = normal((1, key_length, primary_heads, 128)).swapaxes(1, 2)
            v = normal((1, key_length, primary_heads, 128)).swapaxes(1, 2)
            q1 = normal((1, query_length, query_heads, 64)).swapaxes(1, 2)
            k1 = normal((1, key_length, 1, 64)).swapaxes(1, 2)
        else:
            q0 = normal((1, query_heads, query_length, 128))
            k0 = normal((1, primary_heads, key_length, 128))
            v = normal((1, primary_heads, key_length, 128))
            q1 = normal((1, query_heads, query_length, 64))
            k1 = normal((1, 1, key_length, 64))
        return q0, k0, v, q1, k1

    def test_independent_gqa_and_scales(self):
        for dtype in (mx.float32, mx.float16, mx.bfloat16):
            with self.subTest(dtype=dtype):
                self.assert_attention_close(self.make_inputs(dtype=dtype))

    @unittest.skipUnless(mx.metal.is_available(), "Metal is not available")
    def test_k3_metal_partial_tiles_gqa_masks_and_layouts(self):
        cases = (
            (mx.float16, 48, 48, 9, 17, None, False),
            (mx.bfloat16, 48, 12, 31, 129, "causal", False),
            (mx.float16, 48, 1, 32, 128, "boolean", False),
            (mx.bfloat16, 96, 96, 33, 127, "boolean", False),
            (mx.float16, 96, 12, 65, 129, "causal", True),
        )
        for dtype, heads, primary_heads, q_len, k_len, mask, strided in cases:
            with self.subTest(
                dtype=dtype,
                heads=heads,
                primary_heads=primary_heads,
                query_length=q_len,
                key_length=k_len,
                mask=mask,
                strided=strided,
            ):
                inputs = self.make_k3_inputs(
                    query_heads=heads,
                    primary_heads=primary_heads,
                    query_length=q_len,
                    key_length=k_len,
                    dtype=dtype,
                    noncontiguous=strided,
                )
                if mask == "boolean":
                    mask = mx.arange(k_len)[None, :] <= (
                        mx.arange(q_len)[:, None] + k_len - q_len
                    )
                self.assert_attention_close(
                    inputs, scale0=0.071, scale1=-0.113, mask=mask
                )

    @unittest.skipUnless(mx.metal.is_available(), "Metal is not available")
    def test_k3_metal_allocator_slope_excludes_score_tensor(self):
        def peak_delta(key_length):
            inputs = tuple(
                mx.zeros(shape, dtype=mx.bfloat16)
                for shape in (
                    (1, 48, 32, 128),
                    (1, 48, key_length, 128),
                    (1, 48, key_length, 128),
                    (1, 48, 32, 64),
                    (1, 1, key_length, 64),
                )
            )
            mx.eval(*inputs)
            mx.synchronize()
            mx.clear_cache()
            baseline = mx.get_active_memory()
            mx.reset_peak_memory()
            output = mx.fast.factorized_scaled_dot_product_attention(
                *inputs,
                scale0=0.0883883476,
                scale1=0.0883883476,
                mask="causal",
            )
            mx.eval(output)
            mx.synchronize()
            return mx.get_peak_memory() - baseline, output.nbytes

        small_peak, small_output = peak_delta(512)
        large_peak, large_output = peak_delta(4096)
        allocator_slack = 64 * 1024
        self.assertLessEqual(small_peak, small_output + allocator_slack)
        self.assertLessEqual(large_peak, large_output + allocator_slack)
        self.assertLessEqual(abs(large_peak - small_peak), allocator_slack)

        # A single BF16 [B,H,Q,K] score at K=4096 is already 12 MiB.
        one_score_bytes = 48 * 32 * 4096 * 2
        self.assertLess(large_peak, one_score_bytes // 4)

        # Both production EXO chunk policies remove the same 24 GiB score.
        self.assertEqual(48 * 2048 * 131072 * 2, 24 * 1024**3)
        self.assertEqual(48 * 256 * 1048576 * 2, 24 * 1024**3)

    def test_masks_and_lower_right_causal_alignment(self):
        inputs = self.make_inputs(query_length=5, key_length=9)
        boolean_mask = mx.arange(9)[None, :] <= mx.arange(5)[:, None] + 4
        additive_mask = mx.where(boolean_mask, 0.0, -100.0)[None, None]
        masks = (None, "causal", mx.array(True), boolean_mask, additive_mask)
        for mask in masks:
            with self.subTest(mask_type=type(mask).__name__):
                self.assert_attention_close(inputs, mask=mask)

    def test_noncontiguous_inputs_and_distinct_value_dimension(self):
        mx.random.seed(9)
        q0 = mx.random.normal((2, 7, 12, 8)).swapaxes(1, 2)
        k0 = mx.random.normal((2, 11, 3, 8)).swapaxes(1, 2)
        v = mx.random.normal((2, 11, 3, 5)).swapaxes(1, 2)
        q1 = mx.random.normal((2, 7, 12, 4)).swapaxes(1, 2)
        k1 = mx.random.normal((2, 11, 2, 4)).swapaxes(1, 2)
        self.assert_attention_close((q0, k0, v, q1, k1))

    def test_five_input_dtype_promotion(self):
        inputs = list(self.make_inputs(dtype=mx.float16))
        inputs[3] = inputs[3].astype(mx.float32)
        inputs[4] = inputs[4].astype(mx.float32)
        output = mx.fast.factorized_scaled_dot_product_attention(
            *inputs, scale0=0.37, scale1=-0.21
        )
        promoted = tuple(x.astype(mx.float32) for x in inputs)
        expected = factorized_attention_reference(
            *promoted, scale0=0.37, scale1=-0.21
        )
        self.assertEqual(output.dtype, mx.float32)
        self.assertTrue(mx.allclose(output, expected, rtol=1e-5, atol=1e-5).item())

    def test_gradients_use_composite_fallback(self):
        inputs = self.make_inputs(
            batch=1,
            query_heads=4,
            primary_heads=2,
            secondary_heads=1,
            query_length=3,
            key_length=5,
            primary_dim=4,
            secondary_dim=3,
            value_dim=2,
        )
        cotangent = mx.ones((1, 4, 3, 2))

        def reference(*args):
            return factorized_attention_reference(
                *args, scale0=0.31, scale1=-0.27, mask="causal"
            )

        def fast(*args):
            return mx.fast.factorized_scaled_dot_product_attention(
                *args, scale0=0.31, scale1=-0.27, mask="causal"
            )

        expected_output, expected_gradients = mx.vjp(reference, inputs, [cotangent])
        output, gradients = mx.vjp(fast, inputs, [cotangent])
        self.assertTrue(mx.allclose(output[0], expected_output[0]).item())
        for gradient, expected in zip(gradients, expected_gradients):
            self.assertTrue(
                mx.allclose(gradient, expected, rtol=1e-5, atol=1e-5).item()
            )

    def test_export_import_preserves_scales_and_causal_mask(self):
        inputs = self.make_inputs(
            batch=1,
            query_heads=4,
            primary_heads=2,
            secondary_heads=1,
            query_length=3,
            key_length=5,
        )

        def attention(*args):
            return mx.fast.factorized_scaled_dot_product_attention(
                *args, scale0=0.31, scale1=-0.27, mask="causal"
            )

        expected = attention(*inputs)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "factorized_sdpa.mlxfn")
            mx.export_function(path, attention, *inputs)
            imported = mx.import_function(path)
            (output,) = imported(*inputs)
            self.assertTrue(
                mx.allclose(output, expected, rtol=1e-5, atol=1e-5).item()
            )

    def test_shape_and_type_errors(self):
        q0, k0, v, q1, k1 = self.make_inputs(
            batch=1,
            query_heads=4,
            primary_heads=2,
            secondary_heads=1,
            query_length=3,
            key_length=5,
        )

        def call(*args, mask=None):
            return mx.fast.factorized_scaled_dot_product_attention(
                *args, scale0=1.0, scale1=1.0, mask=mask
            )

        bad_inputs = (
            (q0[0], k0, v, q1, k1),
            (q0, mx.zeros((2, 2, 5, 8)), v, q1, k1),
            (q0, k0, v, mx.zeros((1, 3, 3, 4)), k1),
            (q0, k0, v, mx.zeros((1, 4, 2, 4)), k1),
            (q0, k0, v, q1, mx.zeros((1, 1, 4, 4))),
            (q0, mx.zeros((1, 2, 5, 7)), v, q1, k1),
            (q0, k0, mx.zeros((1, 1, 5, 6)), q1, k1),
            (q0, k0, v, q1, mx.zeros((1, 3, 5, 4))),
            (
                mx.zeros((1, 0, 3, 8)),
                k0,
                v,
                mx.zeros((1, 0, 3, 4)),
                k1,
            ),
            (
                mx.zeros((1, 4, 0, 8)),
                k0,
                v,
                mx.zeros((1, 4, 0, 4)),
                k1,
            ),
            (
                mx.zeros((1, 4, 3, 0)),
                mx.zeros((1, 2, 5, 0)),
                v,
                q1,
                k1,
            ),
        )
        for inputs in bad_inputs:
            with self.subTest(shapes=tuple(x.shape for x in inputs)):
                with self.assertRaises(ValueError):
                    call(*inputs)

        integer_inputs = tuple(x.astype(mx.int32) for x in (q0, k0, v, q1, k1))
        with self.assertRaises(ValueError):
            call(*integer_inputs)
        with self.assertRaises(ValueError):
            call(q0, k0, v, q1, k1, mask=mx.ones((1, 1, 1, 1, 5)))
        with self.assertRaises(ValueError):
            call(q0, k0, v, q1, k1, mask="not-causal")
        half_inputs = tuple(x.astype(mx.float16) for x in (q0, k0, v, q1, k1))
        with self.assertRaises(ValueError):
            call(*half_inputs, mask=mx.ones((3, 5), dtype=mx.float32))
        with self.assertRaises(ValueError):
            output = call(q0, k0, v, q1, k1, mask=mx.ones((2, 7)))
            mx.eval(output)


if __name__ == "__main__":
    unittest.main()
