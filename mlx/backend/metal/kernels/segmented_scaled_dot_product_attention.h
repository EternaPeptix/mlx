// Copyright © 2026 Apple Inc.

#pragma once

#include <metal_simdgroup>

#include "mlx/backend/metal/kernels/utils.h"

using namespace metal;

struct SegmentedSDPAParams {
  int context_length;
  int noise_length;
  size_t q_strides[3];
  size_t k0_strides[3];
  size_t v0_strides[3];
  size_t k1_strides[3];
  size_t v1_strides[3];
  float scale;
};

static constant constexpr int segmented_sdpa_splits = 4;
static constant constexpr int segmented_sdpa_gqa = 4;
static constant constexpr int segmented_sdpa_queries = 7;
static constant constexpr int segmented_sdpa_dim = 64;
static constant constexpr int segmented_sdpa_tile = 32;

[[kernel, max_total_threads_per_threadgroup(896)]] void
segmented_sdpa_bf16_pass1(
    const device bfloat16_t* queries [[buffer(0)]],
    const device bfloat16_t* keys0 [[buffer(1)]],
    const device bfloat16_t* values0 [[buffer(2)]],
    const device bfloat16_t* keys1 [[buffer(3)]],
    const device bfloat16_t* values1 [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    device float* partial_sum [[buffer(6)]],
    device float* partial_max [[buffer(7)]],
    const constant SegmentedSDPAParams& params [[buffer(8)]],
    uint3 threadgroup_position [[threadgroup_position_in_grid]],
    uint3 thread_position [[thread_position_in_threadgroup]],
    uint linear_thread [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]]) {
  constexpr int tile_elements = segmented_sdpa_tile * segmented_sdpa_dim;
  constexpr int threads_per_group =
      32 * segmented_sdpa_gqa * segmented_sdpa_queries;

  threadgroup bfloat16_t key_tile[tile_elements];
  threadgroup bfloat16_t value_tile[tile_elements];

  const int kv_head = threadgroup_position.x;
  const int split = threadgroup_position.y;
  const int batch = threadgroup_position.z;
  const int query_head = kv_head * segmented_sdpa_gqa + thread_position.y;
  const int query_position = thread_position.z;
  const int total_length = params.context_length + params.noise_length;
  const int split_begin = (total_length * split) / segmented_sdpa_splits;
  const int split_end = (total_length * (split + 1)) / segmented_sdpa_splits;

  const size_t query_offset = batch * params.q_strides[0] +
      query_head * params.q_strides[1] + query_position * params.q_strides[2] +
      simd_lane * 2;
  float query[2] = {
      params.scale * static_cast<float>(queries[query_offset]),
      params.scale * static_cast<float>(queries[query_offset + 1])};
  float output[2] = {0.0f, 0.0f};
  float max_score = Limits<float>::finite_min;
  float sum_exp_score = 0.0f;

  for (int tile_begin = split_begin; tile_begin < split_end;
       tile_begin += segmented_sdpa_tile) {
    const int tile_count = min(segmented_sdpa_tile, split_end - tile_begin);
    const int active_elements = tile_count * segmented_sdpa_dim;

    for (int index = linear_thread; index < active_elements;
         index += threads_per_group) {
      const int token_in_tile = index / segmented_sdpa_dim;
      const int dimension = index % segmented_sdpa_dim;
      const int logical_token = tile_begin + token_in_tile;
      if (logical_token < params.context_length) {
        const size_t key_offset = batch * params.k0_strides[0] +
            kv_head * params.k0_strides[1] +
            logical_token * params.k0_strides[2] + dimension;
        const size_t value_offset = batch * params.v0_strides[0] +
            kv_head * params.v0_strides[1] +
            logical_token * params.v0_strides[2] + dimension;
        key_tile[index] = keys0[key_offset];
        value_tile[index] = values0[value_offset];
      } else {
        const int noise_token = logical_token - params.context_length;
        const size_t key_offset = batch * params.k1_strides[0] +
            kv_head * params.k1_strides[1] +
            noise_token * params.k1_strides[2] + dimension;
        const size_t value_offset = batch * params.v1_strides[0] +
            kv_head * params.v1_strides[1] +
            noise_token * params.v1_strides[2] + dimension;
        key_tile[index] = keys1[key_offset];
        value_tile[index] = values1[value_offset];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int token = 0; token < tile_count; ++token) {
      const int offset = token * segmented_sdpa_dim + simd_lane * 2;
      float score = query[0] * static_cast<float>(key_tile[offset]) +
          query[1] * static_cast<float>(key_tile[offset + 1]);
      score = simd_sum(score);

      const float new_max = max(max_score, score);
      const float old_factor = fast::exp(max_score - new_max);
      const float score_factor = fast::exp(score - new_max);
      max_score = new_max;
      sum_exp_score = sum_exp_score * old_factor + score_factor;
      output[0] = output[0] * old_factor +
          score_factor * static_cast<float>(value_tile[offset]);
      output[1] = output[1] * old_factor +
          score_factor * static_cast<float>(value_tile[offset + 1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const size_t partial_row =
      ((split * 1 + batch) * 64 + query_head) * 7 + query_position;
  if (simd_lane == 0) {
    partial_sum[partial_row] = sum_exp_score;
    partial_max[partial_row] = max_score;
  }
  const size_t partial_offset =
      partial_row * segmented_sdpa_dim + simd_lane * 2;
  partial_out[partial_offset] = output[0];
  partial_out[partial_offset + 1] = output[1];
}

[[kernel, max_total_threads_per_threadgroup(32)]] void
segmented_sdpa_bf16_pass2(
    const device float* partial_out [[buffer(0)]],
    const device float* partial_sum [[buffer(1)]],
    const device float* partial_max [[buffer(2)]],
    device bfloat16_t* output [[buffer(3)]],
    uint3 threadgroup_position [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]) {
  const int query_head = threadgroup_position.x;
  const int query_position = threadgroup_position.y;
  const int batch = threadgroup_position.z;

  float max_score = Limits<float>::finite_min;
  for (int split = 0; split < segmented_sdpa_splits; ++split) {
    const size_t partial_row =
        ((split * 1 + batch) * 64 + query_head) * 7 + query_position;
    max_score = max(max_score, partial_max[partial_row]);
  }

  float sum_exp_score = 0.0f;
  float result[2] = {0.0f, 0.0f};
  for (int split = 0; split < segmented_sdpa_splits; ++split) {
    const size_t partial_row =
        ((split * 1 + batch) * 64 + query_head) * 7 + query_position;
    const float factor = fast::exp(partial_max[partial_row] - max_score);
    sum_exp_score += partial_sum[partial_row] * factor;
    const size_t partial_offset =
        partial_row * segmented_sdpa_dim + simd_lane * 2;
    result[0] += partial_out[partial_offset] * factor;
    result[1] += partial_out[partial_offset + 1] * factor;
  }

  const float inverse_sum = 1.0f / sum_exp_score;
  const size_t output_offset =
      ((batch * 64 + query_head) * 7 + query_position) * 64 + simd_lane * 2;
  output[output_offset] = static_cast<bfloat16_t>(result[0] * inverse_sum);
  output[output_offset + 1] = static_cast<bfloat16_t>(result[1] * inverse_sum);
}
