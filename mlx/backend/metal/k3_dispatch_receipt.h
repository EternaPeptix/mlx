// Copyright © 2026 Apple Inc.

#pragma once

#include <cstdint>

#include "mlx/api.h"

// Process-local attribution for the Kimi K3 affine8 width-three specialization.
// The counter records branch selection, not successful GPU completion, and is
// disabled unless MLX_METAL_K3_AFFINE8_Q3_DISPATCH_RECEIPT is exactly "1".
extern "C" MLX_API std::uint64_t
mlx_k3_affine8_q3_triplet_dispatch_count() noexcept;

extern "C" MLX_API std::uint64_t
mlx_k3_affine8_q3_triplet_dispatch_count_n4480() noexcept;

extern "C" MLX_API std::uint64_t
mlx_k3_affine8_q3_triplet_dispatch_count_n6144() noexcept;

extern "C" MLX_API std::uint64_t
mlx_k3_affine8_q3_triplet_dispatch_count_n10624() noexcept;

extern "C" MLX_API void
mlx_k3_affine8_q3_triplet_reset_dispatch_counts() noexcept;

// Process-local attribution for the Kimi K3 affine6 width-four specialization.
// The counter records branch selection, not successful GPU completion, and is
// disabled unless MLX_METAL_K3_AFFINE6_Q4_DISPATCH_RECEIPT is exactly "1".
extern "C" MLX_API std::uint64_t
mlx_k3_affine6_q4_quad_dispatch_count() noexcept;

extern "C" MLX_API void
mlx_k3_affine6_q4_quad_reset_dispatch_count() noexcept;

// Process-local attribution for the Kimi K3 MoE slot-merge path
// (MLX_METAL_K3_MOE_SLOT_MERGE).  The deferred counter records QMV
// dispatches routed through the merge path, the flush counter records kernel
// launches actually encoded, and the merged counter records launches that
// carried two or more slots.  Launches saved = deferred - flush.
extern "C" MLX_API std::uint64_t
mlx_k3_moe_slot_merge_deferred_count() noexcept;

extern "C" MLX_API std::uint64_t mlx_k3_moe_slot_merge_flush_count() noexcept;

extern "C" MLX_API std::uint64_t
mlx_k3_moe_slot_merge_merged_flush_count() noexcept;

extern "C" MLX_API void mlx_k3_moe_slot_merge_reset_counts() noexcept;
