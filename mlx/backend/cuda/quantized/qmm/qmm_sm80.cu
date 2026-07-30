// Copyright © 2026 Apple Inc.

#include "mlx/backend/cuda/device/qmm_sm80.cuh"

#include "mlx/backend/cuda/cutlass_utils.cuh"
#include "mlx/backend/cuda/jit_module.h"
#include "mlx/backend/cuda/kernel_utils.cuh"
#include "mlx/backend/cuda/quantized/qmm/qmm.h"
#include "mlx/backend/cuda/quantized/qmm/qmm_utils.h"
#include "mlx/utils.h"

#include "cuda_jit_sources.h"

namespace mlx::core {

namespace {

inline auto make_cta_tiler(int m, int group_size, int tile_n = 128) {
  int tile_m = std::max(16, std::min(64, next_power_of_2(m)));
  int tile_k = std::max(64, group_size);
  return cute::make_shape(tile_m, tile_n, tile_k);
}

} // namespace

void qmm_sm80(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& lhs_indices,
    const std::optional<array>& rhs_indices,
    array& out,
    int bits,
    int group_size,
    QuantizationMode mode,
    cu::CommandEncoder& encoder) {
  auto [m, n, k, l, broadcast_b] = make_problem_shape(x, w, out);
  auto cta_tiler = make_cta_tiler(m, group_size);

  std::string module_name = fmt::format(
      "qmm_sm80_tn_{}_m{}_b{}_g{}_{}",
      dtype_to_string(x.dtype()),
      cute::size<0>(cta_tiler),
      bits,
      group_size,
      quantization_mode_to_string(mode));

  auto [ctype_x, ctype_q, ctype_s] = get_qmm_cutlass_types(x, bits, mode);
  std::string kernel_name = fmt::format(
      "mlx::core::cu::qmm_sm80_kernel<{}, {}, {}, {}, {}>",
      group_size,
      ctype_x,
      ctype_q,
      ctype_s,
      cta_tiler_to_string(cta_tiler));

  cu::JitModule& mod = cu::get_jit_module(encoder.device(), module_name, [&]() {
    return std::make_tuple(
        false, jit_source_qmm_sm80, std::vector{kernel_name});
  });

  encoder.set_input_array(x);
  encoder.set_input_array(w);
  encoder.set_input_array(scales);
  if (biases) {
    encoder.set_input_array(*biases);
  }
  if (lhs_indices) {
    encoder.set_input_array(*lhs_indices);
  }
  if (rhs_indices) {
    encoder.set_input_array(*rhs_indices);
  }
  encoder.set_output_array(out);

  dim3 num_blocks{
      uint32_t(cute::ceil_div(m, cute::size<0>(cta_tiler))),
      uint32_t(cute::ceil_div(n, cute::size<1>(cta_tiler))),
      uint32_t(l)};
  dim3 block_dims{uint32_t(cute::size(cu::make_tiled_mma()))};

  auto [sA_layout, sB_layout, sC_layout] = cu::make_smem_layouts(cta_tiler);
  size_t smem_bytes = std::max(
      cute::cosize(sA_layout) * x.itemsize() +
          cute::cosize(sB_layout) * bits / 8,
      cute::cosize(sC_layout) * x.itemsize());

  auto kernel = mod.get_kernel(kernel_name, [&](CUfunction kernel) {
    if (smem_bytes > 48000) {
      cuFuncSetAttribute(
          kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes);
    }
  });

  encoder.add_kernel_node_ex(
      kernel,
      num_blocks,
      block_dims,
      {},
      smem_bytes,
      gpu_ptr<void>(x),
      gpu_ptr<void>(w),
      gpu_ptr<void>(scales),
      biases ? gpu_ptr<void>(*biases) : nullptr,
      lhs_indices ? gpu_ptr<void>(*lhs_indices) : nullptr,
      rhs_indices ? gpu_ptr<void>(*rhs_indices) : nullptr,
      gpu_ptr<void>(out),
      m,
      n,
      k,
      l,
      broadcast_b);
}

void qmm_sm80_sorted(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const array& rhs_indices,
    array& out,
    int bits,
    int group_size,
    QuantizationMode mode,
    cu::CommandEncoder& encoder) {
  auto [m, n, k, l, broadcast_b] = make_problem_shape(x, w, out);
  int experts = w.size() / (w.shape(-2) * w.shape(-1));
  int rows_per_expert = std::max(1, l / std::max(1, experts));
  auto cta_tiler = make_cta_tiler(rows_per_expert, group_size, 256);
  // M64/N256 accumulators saturate the 128-thread kernel's register file.
  // Use twice as many warps for those long-prefill tiles, while preserving the
  // lower-overhead 128-thread path for the smaller M16/M32 cases.
  bool wide_threads = cute::size<0>(cta_tiler) >= 64;
  int tile_rows = cute::size<0>(cta_tiler);

  auto [ctype_x, ctype_q, ctype_s] = get_qmm_cutlass_types(x, bits, mode);
  bool packed_opt_in = env::get_var("MLX_CUDA_SORTED_QMM_PACKED", 0);
  bool packed_b =
      packed_opt_in && mode == QuantizationMode::Mxfp4 && bits == 4 &&
      group_size == 32 && n % 256 == 0 && k % 64 == 0;

  // At short and medium prompt lengths, map a bounded number of CTA slots to
  // each expert, with a device-side fallback to direct rows for heavily
  // skewed routing. This adapts weight access without adding temporary
  // descriptor storage to every GatherQMM node in MLX's lazy graph.
  // Tokenization commonly lands a nominal 8K prompt a few rows below the
  // exact four-tiles-per-expert boundary. Enter the direct path one average
  // row per expert early so those near-boundary requests do not select a much
  // larger adaptive grid for a negligible reduction in rows.
  int direct_threshold = experts * (4 * tile_rows - 1);
  bool use_adaptive_tiles = l < direct_threshold;
  int tile_slots = cute::ceil_div(rows_per_expert, tile_rows);
  if (2 * rows_per_expert >= tile_rows) {
    ++tile_slots;
  }
  std::string module_name =
      packed_b
      ? fmt::format(
            "qmm_sm80_sorted_v39_prepare_adaptive{}_n256_t{}_tn_{}_m{}_b{}_g{}_{}",
            use_adaptive_tiles ? 1 : 0,
            wide_threads ? 256 : 128,
            dtype_to_string(x.dtype()),
            tile_rows,
            bits,
            group_size,
            quantization_mode_to_string(mode))
      : use_adaptive_tiles
      ? fmt::format(
            "qmm_sm80_sorted_v23_adaptive_tiles_n256_t{}_tn_{}_m{}_b{}_g{}_{}",
            wide_threads ? 256 : 128,
            dtype_to_string(x.dtype()),
            tile_rows,
            bits,
            group_size,
            quantization_mode_to_string(mode))
      : fmt::format(
            "qmm_sm80_sorted_v21_large_direct_n256_t{}_tn_{}_m{}_b{}_g{}_{}",
            wide_threads ? 256 : 128,
            dtype_to_string(x.dtype()),
            tile_rows,
            bits,
            group_size,
            quantization_mode_to_string(mode));

  std::string kernel_name =
      packed_b && use_adaptive_tiles
      ? fmt::format(
            "mlx::core::cu::qmm_sm80_sorted_persistent_tiles_kernel<{}, {}, {}, "
            "{}, {}, {}, true>",
            group_size,
            wide_threads,
            ctype_x,
            ctype_q,
            ctype_s,
            cta_tiler_to_string(cta_tiler))
      : packed_b
      ? fmt::format(
            "mlx::core::cu::qmm_sm80_sorted_rows_kernel<{}, {}, {}, {}, {}, "
            "{}, true>",
            group_size,
            wide_threads,
            ctype_x,
            ctype_q,
            ctype_s,
            cta_tiler_to_string(cta_tiler))
      : use_adaptive_tiles
      ? fmt::format(
            "mlx::core::cu::qmm_sm80_sorted_adaptive_tiles_kernel<{}, {}, {}, "
            "{}, {}, {}>",
            group_size,
            wide_threads,
            ctype_x,
            ctype_q,
            ctype_s,
            cta_tiler_to_string(cta_tiler))
      : fmt::format(
            "mlx::core::cu::qmm_sm80_sorted_rows_kernel<{}, {}, {}, {}, {}, "
            "{}>",
            group_size,
            wide_threads,
            ctype_x,
            ctype_q,
            ctype_s,
            cta_tiler_to_string(cta_tiler));

  bool persistent_packed = packed_b && use_adaptive_tiles;
  constexpr const char* prepare_kernel_name =
      "mlx::core::cu::qmm_sm80_prepare_scheduler";
  cu::JitModule& mod = cu::get_jit_module(encoder.device(), module_name, [&]() {
    std::vector<std::string> kernel_names{kernel_name};
    if (persistent_packed) {
      kernel_names.emplace_back(prepare_kernel_name);
    }
    return std::make_tuple(
        false, jit_source_qmm_sm80, std::move(kernel_names));
  });

  array scheduler_state({2}, uint32, nullptr, {});
  if (persistent_packed) {
    scheduler_state.set_data(
        cu::malloc_async(scheduler_state.nbytes(), encoder));
    encoder.add_temporary(scheduler_state);
  }

  encoder.set_input_array(x);
  encoder.set_input_array(w);
  encoder.set_input_array(scales);
  if (biases) {
    encoder.set_input_array(*biases);
  }
  encoder.set_input_array(rhs_indices);
  encoder.set_output_array(out);

  int work_items = std::max(
      experts * tile_slots, int(cute::ceil_div(l, tile_rows)));
  int n_tiles = int(cute::ceil_div(n, cute::size<1>(cta_tiler)));
  dim3 block_dims{uint32_t(wide_threads ? 256 : 128)};

  auto [sA_layout, sB_layout, sC_layout] =
      cu::make_smem_layouts(cta_tiler);
  size_t smem_bytes = std::max(
      cute::cosize(sA_layout) * x.itemsize() +
          cute::cosize(sB_layout) * bits / 8 +
          (packed_b
               ? 3 * cute::size<1>(cta_tiler) *
                   cute::size<2>(cta_tiler) / group_size *
                   scales.itemsize() + 16
               : 0),
      cute::cosize(sC_layout) * x.itemsize());

  auto configure_smem = [&](CUfunction kernel) {
    if (smem_bytes > 48000) {
      cuFuncSetAttribute(
          kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes);
    }
  };
  auto kernel = mod.get_kernel(kernel_name, configure_smem);

  int persistent_blocks = std::min(
      work_items * n_tiles,
      2 * encoder.device().multiprocessor_count());
  dim3 num_blocks{
      persistent_packed
          ? uint32_t(persistent_blocks)
          : use_adaptive_tiles
          ? uint32_t(work_items)
          : uint32_t(cute::ceil_div(l, tile_rows)),
      persistent_packed ? 1u : uint32_t(n_tiles),
      1};

  if (persistent_packed) {
    encoder.set_output_array(scheduler_state);
    auto prepare_kernel = mod.get_kernel(prepare_kernel_name);
    encoder.add_kernel_node(
        prepare_kernel,
        dim3(1),
        dim3(128),
        gpu_ptr<uint32_t>(rhs_indices),
        gpu_ptr<uint32_t>(scheduler_state),
        l,
        experts);
    encoder.set_input_array(scheduler_state);
    encoder.add_kernel_node_ex(
        kernel,
        num_blocks,
        block_dims,
        {},
        smem_bytes,
        gpu_ptr<void>(x),
        gpu_ptr<void>(w),
        gpu_ptr<void>(scales),
        biases ? gpu_ptr<void>(*biases) : nullptr,
        gpu_ptr<void>(rhs_indices),
        gpu_ptr<uint32_t>(scheduler_state),
        gpu_ptr<void>(out),
        l,
        n,
        k,
        experts,
        tile_slots);
  } else if (use_adaptive_tiles) {
    encoder.add_kernel_node_ex(
        kernel,
        num_blocks,
        block_dims,
        {},
        smem_bytes,
        gpu_ptr<void>(x),
        gpu_ptr<void>(w),
        gpu_ptr<void>(scales),
        biases ? gpu_ptr<void>(*biases) : nullptr,
        gpu_ptr<void>(rhs_indices),
        gpu_ptr<void>(out),
        l,
        n,
        k,
        experts,
        tile_slots);
  } else {
    encoder.add_kernel_node_ex(
        kernel,
        num_blocks,
        block_dims,
        {},
        smem_bytes,
        gpu_ptr<void>(x),
        gpu_ptr<void>(w),
        gpu_ptr<void>(scales),
        biases ? gpu_ptr<void>(*biases) : nullptr,
        gpu_ptr<void>(rhs_indices),
        gpu_ptr<void>(out),
        l,
        n,
        k,
        experts);
  }
}

} // namespace mlx::core
