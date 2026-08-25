// Copyright © 2023-2026 Apple Inc.

#include <atomic>
#include <cstdlib>
#include <stdexcept>

#include "mlx/backend/common/quantized.h"
#include "mlx/backend/common/broadcasting.h"
#include "mlx/backend/common/compiled.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/k3_dispatch_receipt.h"
#include "mlx/backend/metal/kernels.h"
#include "mlx/backend/metal/reduce.h"
#include "mlx/backend/metal/unary.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"
#include "mlx/utils.h"

namespace mlx::core {

namespace {

std::atomic<std::uint64_t> k3_affine8_q3_triplet_dispatch_count{0};
std::atomic<std::uint64_t> k3_affine8_q3_triplet_dispatch_count_n4480{0};
std::atomic<std::uint64_t> k3_affine8_q3_triplet_dispatch_count_n6144{0};
std::atomic<std::uint64_t> k3_affine8_q3_triplet_dispatch_count_n10624{0};
std::atomic<std::uint64_t> k3_affine6_q4_quad_dispatch_count{0};

template <typename... Args>
auto get_quantized_kernel_wrapped(
    metal::Device& d,
    const std::string& name,
    const std::string& func,
    const std::string& mode,
    const std::string& type,
    int group_size,
    int bits,
    Args... args) {
  std::string template_def;
  bool is_affine = mode == "affine" || mode == "affine2";
  std::string fname = (is_affine ? "affine_" : "fp_") + func;
  template_def = get_template_definition(
      name, fname, type, group_size, bits, std::forward<Args>(args)...);
  return get_quantized_kernel(d, name, template_def, mode);
}

template <typename... Args>
auto get_qmm_nax_kernel_wrapped(
    metal::Device& d,
    const std::string& name,
    const std::string& func,
    const std::string& mode,
    const std::string& type,
    int group_size,
    int bits,
    Args... args) {
  std::string template_def;
  std::string fname = ((mode == "affine") ? "affine_" : "fp_") + func;
  template_def = get_template_definition(
      name, fname, type, group_size, bits, std::forward<Args>(args)...);
  return get_qmm_nax_kernel(d, name, template_def, mode);
}

inline array
ensure_row_contiguous(const array& x, metal::Device& d, const Stream& s) {
  if (!x.flags().row_contiguous) {
    array x_copy = contiguous_copy_gpu(x, s);
    metal::get_command_encoder(s).add_temporary(x_copy);
    return x_copy;
  } else {
    return x;
  }
}

inline array ensure_row_contiguous_matrix(
    const array& x,
    metal::Device& d,
    const Stream& s) {
  if (x.ndim() < 2) {
    if (x.strides()[0] == 1) {
      return x;
    }
  } else {
    auto stride_0 = x.strides()[x.ndim() - 2];
    auto stride_1 = x.strides()[x.ndim() - 1];
    if (stride_0 == x.shape(-1) && stride_1 == 1) {
      return x;
    }
  }
  array x_copy = contiguous_copy_gpu(x, s);
  metal::get_command_encoder(s).add_temporary(x_copy);
  return x_copy;
}

inline int get_qmv_batch_limit(int D, int O, metal::Device& d) {
  auto arch_size = d.get_architecture().back();
  auto arch_gen = d.get_architecture_gen();
  if (arch_gen >= 17 && arch_size != 'd') {
    if (D <= 2048 && O <= 2048) {
      return 33;
    } else if (D <= 4096 && O <= 4096) {
      return 25;
    } else {
      return 13;
    }
  } else if (arch_gen >= 15 && arch_size != 'd') {
    if (D <= 2048 && O <= 2048) {
      return 13;
    } else if (D <= 4096 && O <= 4096) {
      return 15;
    } else {
      return 13;
    }
  } else if (arch_gen >= 13) {
    switch (arch_size) {
      case 'd':
        if (D <= 2048 && O <= 2048) {
          return 32;
        } else if (D <= 4096 && O <= 4096) {
          return 18;
        } else {
          return 12;
        }
      default:
        if (D <= 2048 && O <= 2048) {
          return 14;
        } else if (D <= 4096 && O <= 4096) {
          return 10;
        } else {
          return 6;
        }
    }
  } else {
    switch (arch_size) {
      case 'd':
        if (D <= 2048 && O <= 2048) {
          return 32;
        } else if (D <= 4096 && O <= 4096) {
          return 18;
        } else {
          return 12;
        }
      default:
        if (D <= 2048 && O <= 2048) {
          return 18;
        } else if (D <= 4096 && O <= 4096) {
          return 12;
        } else {
          return 10;
        }
    }
  }
}

// Must match the K step in qmv_fast_impl (kernels/quantized.h):
//   pack_factor<bits, 32>() * (bits == 2 ? 1 : 2) * SIMD_SIZE
inline int qmv_fast_k_alignment(int bits) {
  return get_pack_factor(bits, 32) * (bits == 2 ? 1 : 2) * 32;
}

inline int add_strides_and_shapes(
    CommandEncoder& compute_encoder,
    bool skip,
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    int offset) {
  if (skip) {
    return offset;
  }

  // TODO: Collapse batch dimensions

  int x_batch_ndims = x.ndim() - 2;
  int w_batch_ndims = w.ndim() - 2;
  compute_encoder.set_bytes(x_batch_ndims, offset++);
  compute_encoder.set_vector_bytes(x.shape(), offset++);
  compute_encoder.set_vector_bytes(x.strides(), offset++);
  compute_encoder.set_bytes(w_batch_ndims, offset++);
  compute_encoder.set_vector_bytes(w.shape(), offset++);
  compute_encoder.set_vector_bytes(w.strides(), offset++);
  compute_encoder.set_vector_bytes(scales.strides(), offset++);
  if (biases) {
    compute_encoder.set_vector_bytes(biases->strides(), offset++);
  }

  return offset;
}

inline int add_gather_strides_and_shapes(
    CommandEncoder& compute_encoder,
    const array& lhs_indices,
    const array& rhs_indices,
    int offset) {
  auto [shape, strides] = collapse_contiguous_dims(
      lhs_indices.shape(), {lhs_indices.strides(), rhs_indices.strides()});
  int ndims = shape.size();

  compute_encoder.set_bytes(ndims, offset++);
  compute_encoder.set_vector_bytes(shape, offset++);
  compute_encoder.set_vector_bytes(strides[0], offset++);
  compute_encoder.set_vector_bytes(strides[1], offset++);

  return offset;
}

auto get_quantize_kernel_dims(
    MTL::ComputePipelineState* kernel,
    const array& w,
    const array& out,
    int group_size,
    int bits,
    bool dequantize = false) {
  // Treat uint32 as uint8 in kernel
  constexpr int uint8_per_uint32 = 4;
  constexpr int simd_size = 32;
  int packs_per_int = (bits == 3 || bits == 5) ? 8 : bits == 6 ? 4 : 8 / bits;
  int per_thread =
      dequantize ? packs_per_int : std::max(group_size / simd_size, 1);
  size_t nthreads =
      dequantize ? out.size() / packs_per_int : w.size() / per_thread;

  NS::UInteger thread_group_size = kernel->maxTotalThreadsPerThreadgroup();
  if (thread_group_size > nthreads) {
    thread_group_size = nthreads;
  }
  auto group_dims = MTL::Size(thread_group_size, 1, 1);
  bool use_2d = nthreads > UINT_MAX;
  auto grid_shape = w.shape();
  if (dequantize) {
    grid_shape.back() *= uint8_per_uint32;
  } else {
    grid_shape.back() /= per_thread;
  }
  MTL::Size grid_dims = use_2d ? get_2d_grid_dims(grid_shape, w.strides())
                               : MTL::Size(nthreads, 1, 1);
  return std::make_tuple(grid_dims, group_dims);
}

void quantize_impl(
    const std::vector<array>& inputs,
    std::vector<array>& outputs,
    QuantizationMode mode,
    int group_size,
    int bits,
    bool dequantize,
    Stream s) {
  auto& w_pre = inputs[0];
  auto& out = outputs[0];
  out.set_data(allocator::malloc(out.nbytes()));

  auto& d = metal::device(s.device);
  auto& compute_encoder = metal::get_command_encoder(s);

  bool has_biases = (mode == QuantizationMode::Affine);
  bool has_global_scale = !has_biases && (inputs.size() > (1 + dequantize));

  auto w = ensure_row_contiguous(w_pre, d, s);
  if (dequantize) {
    auto scales = ensure_row_contiguous(inputs[1], d, s);
    if (has_biases) {
      auto biases = ensure_row_contiguous(inputs[2], d, s);
      compute_encoder.set_input_array(biases, 2);
    } else if (has_global_scale) {
      compute_encoder.set_input_array(inputs[2], 2);
    }
    compute_encoder.set_input_array(w, 0);
    compute_encoder.set_input_array(scales, 1);
    compute_encoder.set_output_array(out, 3);
  } else {
    auto& scales = outputs[1];
    scales.set_data(allocator::malloc(scales.nbytes()));
    if (has_biases) {
      auto& biases = outputs[2];
      biases.set_data(allocator::malloc(biases.nbytes()));
      compute_encoder.set_output_array(biases, 3);
    } else if (has_global_scale) {
      compute_encoder.set_input_array(inputs[1], 3);
    }
    compute_encoder.set_input_array(w, 0);
    compute_encoder.set_output_array(out, 1);
    compute_encoder.set_output_array(scales, 2);
  }

  auto type_string = dequantize ? get_type_string(out.dtype())
                                : get_type_string(w_pre.dtype());
  auto mode_string = quantization_mode_to_string(mode);
  std::string kname;
  concatenate(
      kname,
      mode_string + (dequantize ? "_dequantize" : "_quantize"),
      "_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits);
  if (!has_biases) {
    concatenate(kname, "_hgs_", has_global_scale ? "true" : "false");
  }
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      dequantize ? "dequantize" : "quantize",
      mode_string,
      type_string,
      group_size,
      bits,
      has_global_scale);

  auto [grid_dims, group_dims] =
      get_quantize_kernel_dims(kernel, w, out, group_size, bits, dequantize);
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.dispatch_threads(grid_dims, group_dims);
}

auto quantize_input(
    const array& w,
    const std::optional<array>& global_scale,
    QuantizationMode mode,
    int group_size,
    int bits,
    metal::Device& d,
    Stream s) {
  auto wq_shape = w.shape();
  wq_shape.back() = w.shape(-1) * bits / 32;
  auto scales_shape = w.shape();
  scales_shape.back() = w.shape(-1) / group_size;

  std::vector<array> inputs{w};
  if (global_scale) {
    inputs.push_back(*global_scale);
  }
  std::vector<array> outputs{
      array(wq_shape, uint32, nullptr, {}),
      array(scales_shape, uint8, nullptr, {})};
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.add_temporary(outputs[0]);
  compute_encoder.add_temporary(outputs[1]);
  quantize_impl(inputs, outputs, mode, group_size, bits, false, s);
  return std::make_tuple(outputs[0], outputs[1]);
}

void fp_quantize_dequantize(
    const array& in,
    const std::optional<array>& global_scale,
    array& out,
    const std::string& mode,
    int group_size,
    int bits,
    metal::Device& d,
    const Stream& s) {
  auto& compute_encoder = metal::get_command_encoder(s);

  auto w = ensure_row_contiguous(in, d, s);
  compute_encoder.set_input_array(w, 0);
  if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 1);
  }
  compute_encoder.set_output_array(out, 2);
  auto type_string = get_type_string(in.dtype());
  std::string kname;
  concatenate(
      kname,
      mode + "_quantize_dequantize_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_hgs_",
      global_scale ? "true" : "false");
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      "quantize_dequantize",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value());

  auto [grid_dims, group_dims] =
      get_quantize_kernel_dims(kernel, w, out, group_size, bits);
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.dispatch_threads(grid_dims, group_dims);
}

array quantize_dequantize_input(
    const array& x_pre,
    const std::optional<array>& global_scale,
    const std::string& mode,
    int group_size,
    int bits,
    metal::Device& d,
    Stream s) {
  bool donate_x = x_pre.is_donatable();
  array x = ensure_row_contiguous(x_pre, d, s);
  // If x is a copy it should be donatable
  donate_x |= x.is_donatable();
  auto xhat =
      donate_x ? x : array(allocator::malloc(x.nbytes()), x.shape(), x.dtype());
  if (!donate_x) {
    metal::get_command_encoder(s).add_temporary(xhat);
  }
  fp_quantize_dequantize(x, global_scale, xhat, mode, group_size, bits, d, s);
  return xhat;
}

} // namespace

extern "C" MLX_API std::uint64_t
mlx_k3_affine8_q3_triplet_dispatch_count() noexcept {
  return k3_affine8_q3_triplet_dispatch_count.load(std::memory_order_relaxed);
}

extern "C" MLX_API std::uint64_t
mlx_k3_affine8_q3_triplet_dispatch_count_n4480() noexcept {
  return k3_affine8_q3_triplet_dispatch_count_n4480.load(
      std::memory_order_relaxed);
}

extern "C" MLX_API std::uint64_t
mlx_k3_affine8_q3_triplet_dispatch_count_n6144() noexcept {
  return k3_affine8_q3_triplet_dispatch_count_n6144.load(
      std::memory_order_relaxed);
}

extern "C" MLX_API std::uint64_t
mlx_k3_affine8_q3_triplet_dispatch_count_n10624() noexcept {
  return k3_affine8_q3_triplet_dispatch_count_n10624.load(
      std::memory_order_relaxed);
}

extern "C" MLX_API void
mlx_k3_affine8_q3_triplet_reset_dispatch_counts() noexcept {
  k3_affine8_q3_triplet_dispatch_count.store(0, std::memory_order_relaxed);
  k3_affine8_q3_triplet_dispatch_count_n4480.store(
      0, std::memory_order_relaxed);
  k3_affine8_q3_triplet_dispatch_count_n6144.store(
      0, std::memory_order_relaxed);
  k3_affine8_q3_triplet_dispatch_count_n10624.store(
      0, std::memory_order_relaxed);
}

extern "C" MLX_API std::uint64_t
mlx_k3_affine6_q4_quad_dispatch_count() noexcept {
  return k3_affine6_q4_quad_dispatch_count.load(std::memory_order_relaxed);
}

extern "C" MLX_API void
mlx_k3_affine6_q4_quad_reset_dispatch_count() noexcept {
  k3_affine6_q4_quad_dispatch_count.store(0, std::memory_order_relaxed);
}

void qmv_quad(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  constexpr int quads_per_simd = 8;
  constexpr int results_per_quadgroup = 8;
  int bn = quads_per_simd * results_per_quadgroup;
  int simdgroup_size = 32;
  MTL::Size group_dims(simdgroup_size, 1, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());

  concatenate(
      kname,
      mode + "_qmv_quad_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_d_",
      K,
      B > 1 ? "_batch_1" : "_batch_0");
  auto kernel = get_quantized_kernel_wrapped(
      d, kname, "qmv_quad", mode, type_string, group_size, bits, K, B > 1);
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  add_strides_and_shapes(compute_encoder, B <= 1, x, w, scales, biases, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void qmv(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  int bn = 8;
  int bk = 32;

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  bool fast = N % bn == 0 && K % qmv_fast_k_alignment(bits) == 0;
  // A narrower output tile reduces register pressure for large
  // floating-point quantized matrix-vector products on M5 Max GPUs.
  bool use_narrow_qmv = fast && N >= 4096 && d.get_architecture_gen() == 17 &&
      d.get_architecture().back() == 's' && mode == "nvfp4";
  int results_per_simdgroup = use_narrow_qmv ? 2 : 4;
  bn = 2 * results_per_simdgroup;
  MTL::Size group_dims(bk, 2, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  concatenate(
      kname,
      mode + (fast ? "_qmv_fast_" : "_qmv_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      use_narrow_qmv ? "_r_2" : "",
      B > 1 ? "_batch_1" : "_batch_0",
      global_scale ? "_hgs" : "");
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      (fast ? "qmv_fast" : "qmv"),
      mode,
      type_string,
      group_size,
      bits,
      B > 1,
      global_scale.has_value(),
      results_per_simdgroup);

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  add_strides_and_shapes(compute_encoder, B <= 1, x, w, scales, biases, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

// affine qmv_wide only beats qmv on gen-15+; fp benefits on every gen.
inline bool use_qmv_wide(const std::string& mode, metal::Device& d) {
  return mode != "affine" || d.get_architecture_gen() >= 15;
}

// Dispatches qmv_wide (fp modes -> fp_qmv_wide, affine -> affine_qmv_wide):
// vecs_per_tg input vectors streamed and reused per weight group.
void qmv_wide(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  // vecs_per_tg is the per-threadgroup input-vector tile. Each tile re-reads
  // the weights, so use the fewest tiles, then the smallest tile that fills
  // them.
  int n_tiles = (M + 4) / 5; // ceil(M / 5); tile size caps at 5
  int vecs_per_tg = (M + n_tiles - 1) / n_tiles;

  // k_lanes: lanes reducing K per output row (32/k_lanes rows per simdgroup).
  // The affine subchunk decode has enough ALU per weight load to favor more
  // rows per simdgroup (kl8); the fp modes' vectorized dot is balanced at 16.
  int k_lanes = mode == "affine" ? 8 : 16;
  constexpr int num_simdgroups = 2;
  int B = out.size() / M / N;
  bool batched = B > 1;
  // Output rows per threadgroup: (32 / k_lanes) per simdgroup x num_simdgroups.
  int rows_per_tg = (32 / k_lanes) * num_simdgroups;

  MTL::Size group_dims(32, num_simdgroups, 1);
  MTL::Size grid_dims(
      (M + vecs_per_tg - 1) / vecs_per_tg,
      (N + rows_per_tg - 1) / rows_per_tg,
      B);

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + "_qmv_wide_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_nv_",
      vecs_per_tg,
      "_kl_",
      k_lanes,
      batched ? "_batch_1" : "_batch_0");
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      "qmv_wide",
      mode,
      type_string,
      group_size,
      bits,
      vecs_per_tg,
      k_lanes,
      batched);

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  add_strides_and_shapes(compute_encoder, !batched, x, w, scales, biases, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

bool k3_affine8_rowpair_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("MLX_METAL_K3_AFFINE8_ROWPAIR");
    if (value == nullptr || std::string(value) == "0") {
      return false;
    }
    if (std::string(value) == "1") {
      return true;
    }
    throw std::invalid_argument(
        "MLX_METAL_K3_AFFINE8_ROWPAIR must be exactly 0 or 1");
  }();
  return enabled;
}

bool k3_affine8_crossrow_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("MLX_METAL_K3_AFFINE8_CROSSROW");
    if (value == nullptr || std::string(value) == "0") {
      return false;
    }
    if (std::string(value) == "1") {
      return true;
    }
    throw std::invalid_argument(
        "MLX_METAL_K3_AFFINE8_CROSSROW must be exactly 0 or 1");
  }();
  return enabled;
}

bool k3_affine6_q3_triplet_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("MLX_METAL_K3_AFFINE6_Q3_TRIPLET");
    if (value == nullptr || std::string(value) == "0") {
      return false;
    }
    if (std::string(value) == "1") {
      return true;
    }
    throw std::invalid_argument(
        "MLX_METAL_K3_AFFINE6_Q3_TRIPLET must be exactly 0 or 1");
  }();
  return enabled;
}

bool k3_affine6_q3_triplet_v2_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V2");
    if (value == nullptr || std::string(value) == "0") {
      return false;
    }
    if (std::string(value) == "1") {
      return true;
    }
    throw std::invalid_argument(
        "MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V2 must be exactly 0 or 1");
  }();
  return enabled;
}

// Rows per SIMD group for the v2 triplet.  A screened sweep over 1/2/4 on an
// M3 Ultra found one row fastest for all three covered projections, including
// the wide N=18432 one: the extra threadgroups are worth more than the shared
// activation reads they give up.  The 1/2/4 override is retained so the choice
// can be re-screened without a rebuild.
int k3_affine6_q3_triplet_v2_rows(int N) {
  static const int forced = [] {
    const char* value =
        std::getenv("MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V2_ROWS");
    if (value == nullptr || std::string(value) == "auto") {
      return 0;
    }
    const std::string text(value);
    if (text == "1" || text == "2" || text == "4") {
      return std::stoi(text);
    }
    throw std::invalid_argument(
        "MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V2_ROWS must be auto, 1, 2 or 4");
  }();
  if (forced != 0) {
    return forced;
  }
  return 1;
}

bool k3_affine6_q3_triplet_v3_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V3");
    if (value == nullptr || std::string(value) == "0") {
      return false;
    }
    if (std::string(value) == "1") {
      return true;
    }
    throw std::invalid_argument(
        "MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V3 must be exactly 0 or 1");
  }();
  return enabled;
}

bool k3_affine8_q3_triplet_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("MLX_METAL_K3_AFFINE8_Q3_TRIPLET");
    if (value == nullptr || std::string(value) == "0") {
      return false;
    }
    if (std::string(value) == "1") {
      return true;
    }
    throw std::invalid_argument(
        "MLX_METAL_K3_AFFINE8_Q3_TRIPLET must be exactly 0 or 1");
  }();
  return enabled;
}

bool k3_affine8_q3_dispatch_receipt_enabled() {
  static const bool enabled = [] {
    const char* value =
        std::getenv("MLX_METAL_K3_AFFINE8_Q3_DISPATCH_RECEIPT");
    if (value == nullptr || std::string(value) == "0") {
      return false;
    }
    if (std::string(value) == "1") {
      return true;
    }
    throw std::invalid_argument(
        "MLX_METAL_K3_AFFINE8_Q3_DISPATCH_RECEIPT must be exactly 0 or 1");
  }();
  return enabled;
}

bool k3_affine6_q4_quad_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("MLX_METAL_K3_AFFINE6_Q4_QUAD");
    if (value == nullptr || std::string(value) == "0") {
      return false;
    }
    if (std::string(value) == "1") {
      return true;
    }
    throw std::invalid_argument(
        "MLX_METAL_K3_AFFINE6_Q4_QUAD must be exactly 0 or 1");
  }();
  return enabled;
}

bool k3_affine6_q4_dispatch_receipt_enabled() {
  static const bool enabled = [] {
    const char* value =
        std::getenv("MLX_METAL_K3_AFFINE6_Q4_DISPATCH_RECEIPT");
    if (value == nullptr || std::string(value) == "0") {
      return false;
    }
    if (std::string(value) == "1") {
      return true;
    }
    throw std::invalid_argument(
        "MLX_METAL_K3_AFFINE6_Q4_DISPATCH_RECEIPT must be exactly 0 or 1");
  }();
  return enabled;
}

const std::string& k3_affine6_q4_aux_metallib_path() {
  static const std::string path = [] {
    const char* value =
        std::getenv("MLX_METAL_K3_AFFINE6_Q4_AUX_METALLIB");
    if (value == nullptr || value[0] == '\0') {
      return std::string{};
    }
    std::string path(value);
    constexpr const char* suffix = ".metallib";
    constexpr size_t suffix_size = 9;
    if (path.front() != '/' || path.size() <= suffix_size ||
        path.compare(path.size() - suffix_size, suffix_size, suffix) != 0) {
      throw std::invalid_argument(
          "MLX_METAL_K3_AFFINE6_Q4_AUX_METALLIB must be an absolute "
          "path ending in .metallib");
    }
    return path;
  }();
  return path;
}

bool k3_packed_front_rowpair_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("MLX_METAL_K3_PACKED_FRONT_ROWPAIR");
    if (value == nullptr || std::string(value) == "0") {
      return false;
    }
    if (std::string(value) == "1") {
      return true;
    }
    throw std::invalid_argument(
        "MLX_METAL_K3_PACKED_FRONT_ROWPAIR must be exactly 0 or 1");
  }();
  return enabled;
}

bool k3_affine2_gather_bm8_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("MLX_METAL_K3_AFFINE2_GATHER_BM8");
    if (value == nullptr || std::string(value) == "0") {
      return false;
    }
    if (std::string(value) == "1") {
      return true;
    }
    throw std::invalid_argument(
        "MLX_METAL_K3_AFFINE2_GATHER_BM8 must be exactly 0 or 1");
  }();
  return enabled;
}

bool k3_affine2_expert_tasks_enabled() {
  // Keep this switch request-dynamic so a loaded TP2 model can run a causal
  // A/B/A/B prefill bracket. The shape guard at the call site runs first, so
  // one-token decode never pays for the environment lookup.
  const char* value = std::getenv("MLX_METAL_K3_AFFINE2_EXPERT_TASKS");
  if (value == nullptr || std::string(value) == "0") {
    return false;
  }
  if (std::string(value) == "1") {
    return true;
  }
  throw std::invalid_argument(
      "MLX_METAL_K3_AFFINE2_EXPERT_TASKS must be exactly 0 or 1");
}

bool k3_affine2_scale_cache_enabled() {
  const char* value = std::getenv("MLX_METAL_K3_AFFINE2_SCALE_CACHE");
  if (value == nullptr || std::string(value) == "0") {
    return false;
  }
  if (std::string(value) == "1") {
    return true;
  }
  throw std::invalid_argument(
      "MLX_METAL_K3_AFFINE2_SCALE_CACHE must be exactly 0 or 1");
}

bool is_k3_affine8_rowtile_shape(int K, int N) {
  return (K == 7168 && (N == 896 || N == 3072 || N == 3584)) ||
      (K == 3584 && N == 7168) || (K == 3072 && N == 7168);
}

// v2 scope: the three rank-local affine6 projections a width-three verifier
// issues.  v1 covered only the two K=7168 shapes.
// The six affine8/group-64 projections a MoE layer issues at width three:
// routed_expert_up/down, the three shared-expert projections, and the router.
// The wider K=7168 cases are the exact authoritative packed views of the four
// same-input MoE-front projections: shared gate/up (N=6144), router/latent down
// (N=4480), or the complete front (N=10624).  They retain the same affine8
// layout and width-three contract while removing two or three launches.
bool is_k3_affine8_q3_triplet_shape(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    int K,
    int N) {
  const bool shape_pair =
      (K == 7168 &&
       (N == 896 || N == 3072 || N == 3584 || N == 4480 || N == 6144 ||
        N == 10624)) ||
      (K == 3584 && N == 7168) || (K == 3072 && N == 7168);
  return shape_pair && x.ndim() == 3 && x.shape(-3) == 1 && x.shape(-2) == 3 &&
      x.shape(-1) == K && w.ndim() == 2 && w.shape(-2) == N &&
      w.shape(-1) == K / 4 && w.dtype() == uint32 && scales.ndim() == 2 &&
      scales.shape(-2) == N && scales.shape(-1) == K / 64 &&
      scales.dtype() == bfloat16 && biases && biases->ndim() == 2 &&
      biases->shape(-2) == N && biases->shape(-1) == K / 64 &&
      biases->dtype() == bfloat16;
}

bool is_k3_affine6_q3_triplet_v2_shape(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    int K,
    int N) {
  const bool shape_pair = (K == 7168 && (N == 18432 || N == 6144)) ||
      (K == 6144 && N == 7168);
  return shape_pair && x.ndim() == 3 && x.shape(-3) == 1 && x.shape(-2) == 3 &&
      x.shape(-1) == K && w.ndim() == 2 && w.shape(-2) == N &&
      w.shape(-1) == K * 3 / 16 && w.dtype() == uint32 && scales.ndim() == 2 &&
      scales.shape(-2) == N && scales.shape(-1) == K / 64 &&
      scales.dtype() == bfloat16 && biases && biases->ndim() == 2 &&
      biases->shape(-2) == N && biases->shape(-1) == K / 64 &&
      biases->dtype() == bfloat16;
}

bool is_k3_affine6_q3_triplet_shape(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    int K,
    int N) {
  return K == 7168 && (N == 18432 || N == 6144) && x.ndim() == 3 &&
      x.shape(-3) == 1 && x.shape(-2) == 3 && x.shape(-1) == 7168 &&
      w.ndim() == 2 && w.shape(-2) == N && w.shape(-1) == 1344 &&
      w.dtype() == uint32 && scales.ndim() == 2 && scales.shape(-2) == N &&
      scales.shape(-1) == 112 && scales.dtype() == bfloat16 && biases &&
      biases->ndim() == 2 && biases->shape(-2) == N &&
      biases->shape(-1) == 112 && biases->dtype() == bfloat16;
}

bool is_k3_affine6_q4_quad_shape(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    int K,
    int N) {
  return K == 7168 && (N == 18432 || N == 6144) && x.ndim() == 3 &&
      x.shape(-3) == 1 && x.shape(-2) == 4 && x.shape(-1) == 7168 &&
      w.ndim() == 2 && w.shape(-2) == N && w.shape(-1) == 1344 &&
      w.dtype() == uint32 && scales.ndim() == 2 && scales.shape(-2) == N &&
      scales.shape(-1) == 112 && scales.dtype() == bfloat16 && biases &&
      biases->ndim() == 2 && biases->shape(-2) == N &&
      biases->shape(-1) == 112 && biases->dtype() == bfloat16;
}

bool is_k3_packed_front_rowtile_shape(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    int K,
    int N) {
  return K == 7168 && N == 10624 && x.ndim() == 3 && x.shape(-3) == 1 &&
      x.shape(-2) == 8 && x.shape(-1) == 7168 && w.ndim() == 2 &&
      w.shape(-2) == 10624 && w.shape(-1) == 1792 && w.dtype() == uint32 &&
      scales.ndim() == 2 && scales.shape(-2) == 10624 &&
      scales.shape(-1) == 112 && scales.dtype() == bfloat16 && biases &&
      biases->ndim() == 2 && biases->shape(-2) == 10624 &&
      biases->shape(-1) == 112 && biases->dtype() == bfloat16;
}

void qmv_k3_rowpair(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  constexpr int results_per_simdgroup = 4;
  constexpr int num_simdgroups = 2;
  // Cross-row sharing (mlxfast qmv_fast_crossrow port): the vectorized
  // crossrow kernel streams each weight byte once for a 3-row x-group
  // (3+3+2 at M = 8), cutting weight traffic 25% versus pairs while its
  // vec<float, NA> lanes keep the register tile at pair size.  It wins on
  // every K3 rowpair shape; the tail group must have >= 2 rows, so it only
  // takes M % 3 != 1.
  const bool crossrow = k3_affine8_crossrow_enabled() && (M % 3) != 1;
  const int rows_per_threadgroup = crossrow ? 3 : 2;
  MTL::Size group_dims(32, num_simdgroups, 1);
  MTL::Size grid_dims(
      (M + rows_per_threadgroup - 1) / rows_per_threadgroup,
      (N + results_per_simdgroup * num_simdgroups - 1) /
          (results_per_simdgroup * num_simdgroups),
      1);

  const char* base = crossrow ? "qmv_crossrow" : "qmv_rowtile";
  std::string kname;
  kname.reserve(96);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + "_" + base + "_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_m_",
      rows_per_threadgroup);
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      base,
      mode,
      type_string,
      group_size,
      bits,
      rows_per_threadgroup);

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);
  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void qmv_k3_affine8_q3_triplet(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    int group_size,
    int bits,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  constexpr int results_per_simdgroup = 1;
  constexpr int num_simdgroups = 2;
  MTL::Size group_dims(32, num_simdgroups, 1);
  MTL::Size grid_dims(
      1,
      (N + results_per_simdgroup * num_simdgroups - 1) /
          (results_per_simdgroup * num_simdgroups),
      1);

  std::string kname;
  kname.reserve(96);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      "affine8_qmv_triplet_r1_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits);
  auto kernel = get_quantized_kernel_wrapped(
      d, kname, "affine8_qmv_triplet_r1", mode, type_string, group_size, bits);

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);
  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  compute_encoder.set_input_array(*biases, c++);
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void qmv_k3_affine6_q3_triplet(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    int group_size,
    int bits,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode,
    int results_per_simdgroup = 4) {
  constexpr int num_simdgroups = 2;
  MTL::Size group_dims(32, num_simdgroups, 1);
  MTL::Size grid_dims(
      1,
      (N + results_per_simdgroup * num_simdgroups - 1) /
          (results_per_simdgroup * num_simdgroups),
      1);

  // The v3 kernels unpack each weight block once and run the affine-8-style
  // eight-FMA row accumulation; selected by MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V3.
  const bool v3 = k3_affine6_q3_triplet_v3_enabled();
  const std::string variant = results_per_simdgroup == 1
      ? (v3 ? "qmv_triplet3_r1" : "qmv_triplet_r1")
      : results_per_simdgroup == 2 ? (v3 ? "qmv_triplet3_r2" : "qmv_triplet_r2")
                                   : (v3 ? "qmv_triplet3_r4" : "qmv_triplet");
  std::string kname;
  kname.reserve(96);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + "_" + variant + "_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits);
  auto kernel = get_quantized_kernel_wrapped(
      d, kname, variant, mode, type_string, group_size, bits);

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);
  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  compute_encoder.set_input_array(*biases, c++);
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void qmv_k3_affine6_q4_quad(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    int group_size,
    int bits,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  constexpr int results_per_simdgroup = 4;
  constexpr int num_simdgroups = 2;
  MTL::Size group_dims(32, num_simdgroups, 1);
  MTL::Size grid_dims(
      1,
      (N + results_per_simdgroup * num_simdgroups - 1) /
          (results_per_simdgroup * num_simdgroups),
      1);

  std::string kname;
  kname.reserve(96);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + "_qmv_k3_quad_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits);
  MTL::ComputePipelineState* kernel;
  const auto& aux_metallib = k3_affine6_q4_aux_metallib_path();
  if (aux_metallib.empty()) {
    kernel = get_quantized_kernel_wrapped(
        d, kname, "qmv_k3_quad", mode, type_string, group_size, bits);
  } else {
    auto library = d.get_library("k3_affine6_q4_quad_aux", aux_metallib);
    kernel = d.get_kernel(kname, library);
  }

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);
  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  compute_encoder.set_input_array(*biases, c++);
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void qvm_split_k(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  auto& compute_encoder = metal::get_command_encoder(s);

  int split_k = K > 8192 ? 32 : 8;
  int split_D = (K + split_k - 1) / split_k;
  int B = out.size() / M / N;
  B *= split_k;

  constexpr int num_simdgroups = 2;
  constexpr int bk = 32;
  int bn = std::min(group_size, 32) * num_simdgroups;
  MTL::Size group_dims = MTL::Size(bk, num_simdgroups, 1);
  MTL::Size grid_dims = MTL::Size(M, (N + bn - 1) / bn, B);

  auto x_shape = x.shape();
  auto x_strides = x.strides();
  if (x_shape.size() == 1) {
    x_shape.insert(x_shape.begin(), 1);
    x_strides.insert(x_strides.begin(), 0);
  }

  int x_ndim = x_shape.size();
  int x_batch_ndims = x_ndim - 2;
  int w_batch_ndims = w.ndim() - 2;
  auto w_shape = w.shape();
  auto w_strides = w.strides();
  auto s_strides = scales.strides();

  // Add split_k dim with reshapes
  x_shape.insert(x_shape.end() - 2, split_k);
  x_shape.back() /= split_k;
  x_strides.insert(x_strides.end() - 2, split_D);
  x_strides[x_ndim - 1] = split_D;
  x_batch_ndims += 1;

  w_shape.insert(w_shape.end() - 2, split_k);
  w_shape[w.ndim() - 1] /= split_k;
  w_strides.insert(w_strides.end() - 2, split_D * w.shape(-1));
  w_batch_ndims += 1;
  s_strides.insert(s_strides.end() - 2, split_D * scales.shape(-1));

  int final_block_size = K - (split_k - 1) * split_D;

  auto temp_shape = out.shape();
  if (temp_shape.size() == 1) {
    temp_shape.insert(temp_shape.begin(), 1);
  }
  temp_shape.insert(temp_shape.end() - 2, split_k);
  array intermediate(temp_shape, x.dtype(), nullptr, {});
  intermediate.set_data(allocator::malloc(intermediate.nbytes()));
  compute_encoder.add_temporary(intermediate);

  std::string type_string = get_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  concatenate(
      kname,
      mode + "_qvm_split_k_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_spk_",
      split_k);

  // Encode and dispatch kernel
  auto kernel = get_quantized_kernel_wrapped(
      d, kname, "qvm_split_k", mode, type_string, group_size, bits, split_k);

  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(intermediate, c++);
  compute_encoder.set_bytes(split_D, c++);
  compute_encoder.set_bytes(N, c++);

  compute_encoder.set_bytes(x_batch_ndims, c++);
  compute_encoder.set_vector_bytes(x_shape, c++);
  compute_encoder.set_vector_bytes(x_strides, c++);
  compute_encoder.set_bytes(w_batch_ndims, c++);
  compute_encoder.set_vector_bytes(w_shape, c++);
  compute_encoder.set_vector_bytes(w_strides, c++);
  compute_encoder.set_vector_bytes(s_strides, c++);
  if (biases) {
    auto b_strides = biases->strides();
    b_strides.insert(b_strides.end() - 2, split_D * biases->shape(-1));
    compute_encoder.set_vector_bytes(b_strides, c++);
  }
  compute_encoder.set_bytes(final_block_size, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

  int axis = intermediate.ndim() - 3;
  ReductionPlan plan(
      ReductionOpType::ContiguousStridedReduce,
      {intermediate.shape(axis)},
      {intermediate.strides(axis)});
  strided_reduce_general_dispatch(
      intermediate, out, "sum", plan, {axis}, compute_encoder, d, s);
}

void qvm(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  constexpr int num_simdgroups = 2;
  constexpr int bk = 32;
  int bn = std::min(group_size, 32) * num_simdgroups;
  MTL::Size group_dims(bk, num_simdgroups, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + "_qvm_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      B > 1 ? "_batch_1" : "_batch_0",
      global_scale ? "_hgs" : "");
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      "qvm",
      mode,
      type_string,
      group_size,
      bits,
      B > 1,
      global_scale.has_value());
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  add_strides_and_shapes(compute_encoder, B <= 1, x, w, scales, biases, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void qmm_nax(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  int wm = 2;
  int wn = 2;
  // Use smaller bm when one block covers all of M.
  int bm = (M <= 32) ? 32 : 64;
  int bn = 64;
  int bk = 64;
  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, B);

  std::string kname;
  kname.reserve(64);
  bool aligned = N % 64 == 0;
  bool batched = B > 1;
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + (transpose ? "_qmm_t_nax_" : "_qmm_n_nax_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_bm",
      bm,
      "_bn",
      bn,
      "_bk",
      bk,
      "_wm",
      wm,
      "_wn",
      wn,
      transpose ? (aligned ? "_alN_true" : "_alN_false") : "",
      batched ? "_batch_1" : "_batch_0");
  std::string template_def;
  MTL::ComputePipelineState* kernel;
  if (transpose) {
    kernel = get_qmm_nax_kernel_wrapped(
        d,
        kname,
        "qmm_t_nax",
        mode,
        type_string,
        group_size,
        bits,
        aligned,
        batched,
        bm,
        bk,
        bn,
        wm,
        wn);
  } else {
    kernel = get_qmm_nax_kernel_wrapped(
        d,
        kname,
        "qmm_n_nax",
        mode,
        type_string,
        group_size,
        bits,
        batched,
        bm,
        bk,
        bn,
        wm,
        wn);
  }
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  add_strides_and_shapes(compute_encoder, B <= 1, x, w, scales, biases, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void gather_qmm_nax(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  int wm = 2;
  int wn = 2;
  int bm = 64;
  int bn = 64;
  // The gather qmm NAX kernels are instantiated with BK = 64 only; any
  // other value here makes the kernel name lookup fail.
  int bk = 64;
  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, B);

  std::string kname;
  kname.reserve(64);
  bool aligned = N % 64 == 0;
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + (transpose ? "_gather_qmm_t_nax_" : "_gather_qmm_n_nax_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_bm",
      bm,
      "_bn",
      bn,
      "_bk",
      bk,
      "_wm",
      wm,
      "_wn",
      wn,
      transpose ? (aligned ? "_alN_true" : "_alN_false") : "");
  MTL::ComputePipelineState* kernel;
  if (transpose) {
    kernel = get_qmm_nax_kernel_wrapped(
        d,
        kname,
        "gather_qmm_t_nax",
        mode,
        type_string,
        group_size,
        bits,
        aligned,
        bm,
        bk,
        bn,
        wm,
        wn);
  } else {
    kernel = get_qmm_nax_kernel_wrapped(
        d,
        kname,
        "gather_qmm_n_nax",
        mode,
        type_string,
        group_size,
        bits,
        bm,
        bk,
        bn,
        wm,
        wn);
  }

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_input_array(lhs_indices, c++);
  compute_encoder.set_input_array(rhs_indices, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  c = add_strides_and_shapes(compute_encoder, false, x, w, scales, biases, c);
  add_gather_strides_and_shapes(compute_encoder, lhs_indices, rhs_indices, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void qmm(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  bool has_nax_kernel =
      metal::is_nax_available() && (transpose || mode == "affine");
  if (has_nax_kernel && transpose && (K % 64 == 0) &&
      (env::enable_tf32() || x.dtype() != float32)) {
    return qmm_nax(
        /* const array& x = */ x,
        /* const array& w = */ w,
        /* const array& scales = */ scales,
        /* const std::optional<array>& biases = */ biases,
        /* array& out = */ out,
        /* bool transpose = */ transpose,
        /* int group_size = */ group_size,
        /* int bits = */ bits,
        /* int M = */ M,
        /* int N = */ N,
        /* int K = */ K,
        /* metal::Device& d = */ d,
        /* const Stream& s = */ s,
        /* const std::string& mode = */ mode);
  }

  int B = out.size() / M / N;

  int wm = 2;
  int wn = 2;
  int bm = 32;
  int bn = 32;
  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, B);

  std::string kname;
  kname.reserve(64);
  bool aligned = N % 32 == 0;
  bool batched = B > 1;
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + (transpose ? "_qmm_t_" : "_qmm_n_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      transpose ? (aligned ? "_alN_true" : "_alN_false") : "",
      batched ? "_batch_1" : "_batch_0");
  std::string template_def;
  MTL::ComputePipelineState* kernel;
  if (transpose) {
    kernel = get_quantized_kernel_wrapped(
        d,
        kname,
        "qmm_t",
        mode,
        type_string,
        group_size,
        bits,
        aligned,
        batched);
  } else {
    kernel = get_quantized_kernel_wrapped(
        d, kname, "qmm_n", mode, type_string, group_size, bits, batched);
  }
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  add_strides_and_shapes(compute_encoder, B <= 1, x, w, scales, biases, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void qmm_splitk(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  // Choose split_k to target ~512 threadgroups
  int bm = 32, bn = 32;
  int n_tiles = (N + bn - 1) / bn;
  int m_tiles = (M + bm - 1) / bm;
  int current_tgs = n_tiles * m_tiles;
  int split_k = std::max(1, 512 / current_tgs);

  // Each K partition must be a whole number of BK-wide (32) K-tiles as well as
  // whole quantization groups. The qmm_t_splitk kernels tile K by BK=32 and do
  // not bound the K dimension, so a partition smaller than BK (e.g. nvfp4's
  // group_size=16) would over-read into the next group's weights/scales.
  int k_align = group_size > 32 ? group_size : 32;
  split_k = std::min(split_k, K / k_align);

  // Ensure K divides evenly by split_k * k_align
  while (split_k > 1 && (K % (split_k * k_align) != 0)) {
    split_k--;
  }
  if (split_k <= 1) {
    return qmm(
        x, w, scales, biases, out, true, group_size, bits, M, N, K, d, s, mode);
  }

  int k_partition_size = K / split_k;
  int split_k_partition_stride = M * N;

  // Allocate intermediate buffer: insert split_k at the front so that
  // partition_stride = M * N matches the leading stride of the buffer.
  auto& compute_encoder = metal::get_command_encoder(s);
  auto temp_shape = out.shape();
  if (temp_shape.size() == 1) {
    temp_shape.insert(temp_shape.begin(), 1);
  }
  temp_shape.insert(temp_shape.begin(), split_k);
  array intermediate(temp_shape, x.dtype(), nullptr, {});
  intermediate.set_data(allocator::malloc(intermediate.nbytes()));
  compute_encoder.add_temporary(intermediate);

  // Grid: (N_tiles, M_tiles, split_k)
  MTL::Size group_dims(32, 2, 2);
  MTL::Size grid_dims(n_tiles, m_tiles, split_k);

  bool aligned = N % 32 == 0;
  std::string type_string = get_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  concatenate(
      kname,
      mode + "_qmm_t_splitk_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      aligned ? "_alN_true" : "_alN_false");
  auto kernel = get_quantized_kernel_wrapped(
      d, kname, "qmm_t_splitk", mode, type_string, group_size, bits, aligned);

  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(intermediate, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  compute_encoder.set_bytes(k_partition_size, c++);
  compute_encoder.set_bytes(split_k_partition_stride, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

  // Sum across split_k dimension (axis 0)
  ReductionPlan plan(
      ReductionOpType::ContiguousStridedReduce,
      {intermediate.shape(0)},
      {intermediate.strides(0)});
  strided_reduce_general_dispatch(
      intermediate, out, "sum", plan, {0}, compute_encoder, d, s);
}

void gather_qmm(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  if (metal::is_nax_available() && transpose && (K % 64 == 0) &&
      (env::enable_tf32() || x.dtype() != float32)) {
    return gather_qmm_nax(
        /* const array& x = */ x,
        /* const array& w = */ w,
        /* const array& scales = */ scales,
        /* const std::optional<array>& biases = */ biases,
        /* const array& lhs_indices = */ lhs_indices,
        /* const array& rhs_indices = */ rhs_indices,
        /* array& out = */ out,
        /* bool transpose = */ transpose,
        /* int group_size = */ group_size,
        /* int bits = */ bits,
        /* int M = */ M,
        /* int N = */ N,
        /* int K = */ K,
        /* metal::Device& d = */ d,
        /* const Stream& s = */ s,
        /* const std::string& mode = */ mode);
  }

  int B = out.size() / M / N;

  int wm = 2;
  int wn = 2;
  int bm = 32;
  int bn = 32;
  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, B);

  std::string kname;
  kname.reserve(64);
  bool aligned = N % 32 == 0;
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + (transpose ? "_gather_qmm_t_" : "_gather_qmm_n_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      transpose ? (aligned ? "_alN_true" : "_alN_false") : "");
  MTL::ComputePipelineState* kernel;
  if (transpose) {
    kernel = get_quantized_kernel_wrapped(
        d, kname, "gather_qmm_t", mode, type_string, group_size, bits, aligned);
  } else {
    kernel = get_quantized_kernel_wrapped(
        d, kname, "gather_qmm_n", mode, type_string, group_size, bits);
  }

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_input_array(lhs_indices, c++);
  compute_encoder.set_input_array(rhs_indices, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  c = add_strides_and_shapes(compute_encoder, false, x, w, scales, biases, c);
  add_gather_strides_and_shapes(compute_encoder, lhs_indices, rhs_indices, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void gather_qmv(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  int bn = 8;
  int bk = 32;
  MTL::Size group_dims(bk, 2, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  bool fast = N % bn == 0 && K % qmv_fast_k_alignment(bits) == 0;
  bool derive_affine2_bias = mode == "affine2";
  if (derive_affine2_bias && !fast) {
    throw std::runtime_error(
        "[gather_qmm] affine2 requires the fast gather-QMV path.");
  }
  concatenate(
      kname,
      mode + (fast ? "_gather_qmv_fast_" : "_gather_qmv_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs" : "");

  auto kernel = fast
      ? get_quantized_kernel_wrapped(
            d,
            kname,
            "gather_qmv_fast",
            mode,
            type_string,
            group_size,
            bits,
            global_scale.has_value(),
            derive_affine2_bias)
      : get_quantized_kernel_wrapped(
            d,
            kname,
            "gather_qmv",
            mode,
            type_string,
            group_size,
            bits,
            global_scale.has_value());

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_input_array(lhs_indices, c++);
  compute_encoder.set_input_array(rhs_indices, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  c = add_strides_and_shapes(compute_encoder, false, x, w, scales, biases, c);
  add_gather_strides_and_shapes(compute_encoder, lhs_indices, rhs_indices, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void gather_qvm(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  constexpr int num_simdgroups = 2;
  constexpr int bk = 32;
  int bn = std::min(group_size, 32) * num_simdgroups;
  MTL::Size group_dims(bk, num_simdgroups, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + "_gather_qvm_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs" : "");
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      "gather_qvm",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value());
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_input_array(lhs_indices, c++);
  compute_encoder.set_input_array(rhs_indices, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  c = add_strides_and_shapes(compute_encoder, false, x, w, scales, biases, c++);
  add_gather_strides_and_shapes(compute_encoder, lhs_indices, rhs_indices, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void gather_qmm_rhs_nax(
    const array& x_,
    const array& w_,
    const array& scales_,
    const std::optional<array>& biases_,
    const array& indices_,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string mode) {
  // Start by normalizing the indices
  array indices = ensure_row_contiguous(indices_, d, s);

  // Broadcast x with indices. If we are here that means lhs_indices were not
  // provided so the lhs_indices are implied to be the shape of x broadcasted
  // with rhs_indices. We need only broadcast x and copy it as if applying the
  // lhs_indices.
  auto broadcast_with_indices = [&d, &s, &indices](const array& x) {
    if (x.size() / x.shape(-2) / x.shape(-1) == indices.size()) {
      return ensure_row_contiguous(x, d, s);
    }

    auto x_shape = indices.shape();
    x_shape.push_back(x.shape(-2));
    x_shape.push_back(x.shape(-1));
    array new_x(std::move(x_shape), x.dtype(), nullptr, {});
    broadcast(x, new_x);
    return ensure_row_contiguous(new_x, d, s);
  };

  // Normalize the input arrays
  array x = broadcast_with_indices(x_);
  array w = ensure_row_contiguous(w_, d, s);
  array scales = ensure_row_contiguous(scales_, d, s);
  std::optional<array> biases;
  if (biases_) {
    biases = ensure_row_contiguous(*biases_, d, s);
  }

  // Use smaller bm for many experts and few tokens.
  int E = w.size() / w.shape(-1) / w.shape(-2);
  int bm = (M / E < 64) ? 32 : 64;
  int bn = 64, bk = 64;
  int wm = 2, wn = 2;

  const bool align_M = (M % bm) == 0;
  const bool align_N = (N % bn) == 0;
  const bool align_K = (K % bk) == 0;

  // Make the kernel name
  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode +
          (transpose ? "_gather_qmm_rhs_nax_nt_" : "_gather_qmm_rhs_nax_nn_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_bm_",
      bm,
      "_bn_",
      bn,
      "_bk_",
      bk,
      "_wm_",
      wm,
      "_wn_",
      wn);

  metal::MTLFCList func_consts = {
      {&align_M, MTL::DataType::DataTypeBool, 200},
      {&align_N, MTL::DataType::DataTypeBool, 201},
      {&align_K, MTL::DataType::DataTypeBool, 202},
  };

  // And the kernel hash that includes the function constants
  std::string hash_name;
  hash_name.reserve(128);
  concatenate(
      hash_name,
      kname,
      "_align_M_",
      align_M ? 't' : 'n',
      "_align_N_",
      align_N ? 't' : 'n',
      "_align_K_",
      align_K ? 't' : 'n');

  // Get and set the kernel
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_gather_qmm_nax_kernel(
      d,
      kname,
      hash_name,
      func_consts,
      x,
      group_size,
      bits,
      mode,
      bm,
      bn,
      bk,
      wm,
      wn,
      transpose);
  compute_encoder.set_compute_pipeline_state(kernel);

  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, 1);

  int c = 0;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  compute_encoder.set_input_array(indices, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(M, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(K, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void gather_qmm_rhs(
    const array& x_,
    const array& w_,
    const array& scales_,
    const std::optional<array>& biases_,
    const array& indices_,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string mode) {
  if (mode != "affine2" && metal::is_nax_available() && transpose &&
      (env::enable_tf32() || x_.dtype() != float32)) {
    return gather_qmm_rhs_nax(
        /* const array& x_ = */ x_,
        /* const array& w_ = */ w_,
        /* const array& scales_ = */ scales_,
        /* const std::optional<array>& biases_ = */ biases_,
        /* const array& indices_ = */ indices_,
        /* array& out = */ out,
        /* bool transpose = */ transpose,
        /* int group_size = */ group_size,
        /* int bits = */ bits,
        /* int M = */ M,
        /* int N = */ N,
        /* int K = */ K,
        /* metal::Device& d = */ d,
        /* const Stream& s = */ s,
        /* const std::string mode = */ mode);
  }

  // Start by normalizing the indices
  array indices = ensure_row_contiguous(indices_, d, s);

  // Broadcast x with indices. If we are here that means lhs_indices were not
  // provided so the lhs_indices are implied to be the shape of x broadcasted
  // with rhs_indices. We need only broadcast x and copy it as if applying the
  // lhs_indices.
  auto broadcast_with_indices = [&d, &s, &indices](const array& x) {
    if (x.size() / x.shape(-2) / x.shape(-1) == indices.size()) {
      return ensure_row_contiguous(x, d, s);
    }

    auto x_shape = indices.shape();
    x_shape.push_back(x.shape(-2));
    x_shape.push_back(x.shape(-1));
    array new_x(std::move(x_shape), x.dtype(), nullptr, {});
    broadcast(x, new_x);
    return ensure_row_contiguous(new_x, d, s);
  };

  // Normalize the input arrays
  array x = broadcast_with_indices(x_);
  array w = ensure_row_contiguous(w_, d, s);
  array scales = ensure_row_contiguous(scales_, d, s);
  std::optional<array> biases;
  if (biases_) {
    biases = ensure_row_contiguous(*biases_, d, s);
  }

  // The sorted K3 short-prefill path often has short expert runs. BM=8 reduces
  // padded expert-row work relative to the generic BM=16 kernel, but loses
  // weight reuse once the runs grow. Real K3 weights retain a gain through
  // 12K routed rows and establish a crossover by 16K, so fail closed to BM16
  // above the measured winning tier.
  const bool use_k3_affine2_bm8 = k3_affine2_gather_bm8_enabled() &&
      mode == "affine2" && transpose && group_size == 128 && bits == 2 &&
      x.dtype() == bfloat16 && M >= 512 && M <= 12288;
  // Real K3 routes win consistently from 4K through 123,264 routed rows.
  // The exactly aligned 131,072-row case regresses, so retain the generic
  // kernel at and above that measured boundary.
  const bool use_k3_affine2_expert_tasks = mode == "affine2" && transpose &&
      group_size == 128 && bits == 2 && x.dtype() == bfloat16 && M >= 4096 &&
      M < 131072 && k3_affine2_expert_tasks_enabled();
  int bm = use_k3_affine2_bm8 ? 8 : 16;
  int bn = 32, bk = 32;
  int wm = 1, wn = 2;
  // Group size 128 spans four BK32 reduction tiles. The affine2 checkpoint
  // binds the same BF16 scale allocation as both scale and bias, so this exact
  // specialization loads and derives the group parameters once per group.
  const bool use_k3_affine2_scale_cache = use_k3_affine2_expert_tasks &&
      bm == 16 && k3_affine2_scale_cache_enabled();

  // Expert tasks can end at any row within BM, even when M itself is aligned.
  const bool align_M = !use_k3_affine2_expert_tasks && (M % bm) == 0;
  const bool align_N = (N % bn) == 0;
  const bool align_K = (K % bk) == 0;

  // Make the kernel name
  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode +
          (use_k3_affine2_expert_tasks
               ? (use_k3_affine2_scale_cache
                      ? "_gather_qmm_rhs_tasks_cached_nt_"
                      : "_gather_qmm_rhs_tasks_nt_")
               : (transpose ? "_gather_qmm_rhs_nt_" : "_gather_qmm_rhs_nn_")),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_bm_",
      bm,
      "_bn_",
      bn,
      "_bk_",
      bk,
      "_wm_",
      wm,
      "_wn_",
      wn);

  metal::MTLFCList func_consts = {
      {&align_M, MTL::DataType::DataTypeBool, 200},
      {&align_N, MTL::DataType::DataTypeBool, 201},
      {&align_K, MTL::DataType::DataTypeBool, 202},
  };

  // And the kernel hash that includes the function constants
  std::string hash_name;
  hash_name.reserve(128);
  concatenate(
      hash_name,
      kname,
      "_align_M_",
      align_M ? 't' : 'n',
      "_align_N_",
      align_N ? 't' : 'n',
      "_align_K_",
      align_K ? 't' : 'n');

  // Build a compact device-side table of expert-aligned BM blocks.  The
  // scheduler also writes Metal's uint3 indirect-dispatch dimensions, so the
  // QMM launches exactly the populated tasks without a host readback.
  auto& compute_encoder = metal::get_command_encoder(s);
  std::optional<array> task_count;
  std::optional<array> task_starts;
  std::optional<array> task_lengths;
  std::optional<array> task_experts;
  uint32_t task_capacity = 0;
  if (use_k3_affine2_expert_tasks) {
    const uint32_t max_active_experts =
        std::min<uint32_t>(M, static_cast<uint32_t>(w.shape(0)));
    task_capacity = (M + max_active_experts * (bm - 1) + bm - 1) / bm;
    task_count.emplace(Shape{3}, uint32, nullptr, std::vector<array>{});
    task_starts.emplace(
        Shape{static_cast<ShapeElem>(task_capacity)},
        uint32,
        nullptr,
        std::vector<array>{});
    task_lengths.emplace(
        Shape{static_cast<ShapeElem>(task_capacity)},
        uint32,
        nullptr,
        std::vector<array>{});
    task_experts.emplace(
        Shape{static_cast<ShapeElem>(task_capacity)},
        uint32,
        nullptr,
        std::vector<array>{});
    task_count->set_data(allocator::malloc(task_count->nbytes()));
    task_starts->set_data(allocator::malloc(task_starts->nbytes()));
    task_lengths->set_data(allocator::malloc(task_lengths->nbytes()));
    task_experts->set_data(allocator::malloc(task_experts->nbytes()));

    array zero = array(0, uint32);
    fill_gpu(zero, *task_count, s);
    compute_encoder.add_temporary(zero);

    auto schedule_kernel = d.get_kernel("k3_affine2_build_expert_tasks");
    compute_encoder.set_compute_pipeline_state(schedule_kernel);
    int schedule_arg = 0;
    compute_encoder.set_input_array(indices, schedule_arg++);
    compute_encoder.set_output_array(*task_count, schedule_arg++);
    compute_encoder.set_output_array(*task_starts, schedule_arg++);
    compute_encoder.set_output_array(*task_lengths, schedule_arg++);
    compute_encoder.set_output_array(*task_experts, schedule_arg++);
    compute_encoder.set_bytes(static_cast<uint32_t>(M), schedule_arg++);
    compute_encoder.set_bytes(static_cast<uint32_t>(bm), schedule_arg++);
    compute_encoder.set_bytes(task_capacity, schedule_arg++);
    compute_encoder.set_bytes(
        static_cast<uint32_t>((N + bn - 1) / bn), schedule_arg++);
    const auto schedule_group = std::min<NS::UInteger>(
        256, schedule_kernel->maxTotalThreadsPerThreadgroup());
    compute_encoder.dispatch_threads(
        MTL::Size(M, 1, 1), MTL::Size(schedule_group, 1, 1));
  }

  // Get and set the QMM kernel.
  auto kernel = get_gather_qmm_kernel(
      d,
      kname,
      hash_name,
      func_consts,
      x,
      group_size,
      bits,
      mode,
      bm,
      bn,
      bk,
      wm,
      wn,
      transpose,
      use_k3_affine2_expert_tasks,
      use_k3_affine2_scale_cache);
  compute_encoder.set_compute_pipeline_state(kernel);

  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims(
      (N + bn - 1) / bn,
      use_k3_affine2_expert_tasks ? task_capacity : (M + bm - 1) / bm,
      1);

  int c = 0;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  if (use_k3_affine2_expert_tasks) {
    compute_encoder.set_input_array(*task_starts, c++);
    compute_encoder.set_input_array(*task_lengths, c++);
    compute_encoder.set_input_array(*task_experts, c++);
    compute_encoder.set_input_array(*task_count, c++);
    compute_encoder.set_output_array(out, c++);
    compute_encoder.set_bytes(M, c++);
    compute_encoder.set_bytes(N, c++);
    compute_encoder.set_bytes(K, c++);
    compute_encoder.add_temporary(*task_count);
    compute_encoder.add_temporary(*task_starts);
    compute_encoder.add_temporary(*task_lengths);
    compute_encoder.add_temporary(*task_experts);
  } else {
    compute_encoder.set_input_array(indices, c++);
    compute_encoder.set_output_array(out, c++);
    compute_encoder.set_bytes(M, c++);
    compute_encoder.set_bytes(N, c++);
    compute_encoder.set_bytes(K, c++);
  }

  if (use_k3_affine2_expert_tasks) {
    compute_encoder.dispatch_threadgroups_indirect(*task_count, 0, group_dims);
  } else {
    compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
  }
}

void dispatch_qmv(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;
  if (mode == "affine" && biases && group_size == 64 && bits == 8 &&
      x.dtype() == bfloat16 && B == 1 && M == 3 &&
      is_k3_affine8_q3_triplet_shape(x, w, scales, biases, K, N) &&
      k3_affine8_q3_triplet_enabled()) {
    if (k3_affine8_q3_dispatch_receipt_enabled()) {
      k3_affine8_q3_triplet_dispatch_count.fetch_add(
          1, std::memory_order_relaxed);
      if (N == 4480) {
        k3_affine8_q3_triplet_dispatch_count_n4480.fetch_add(
            1, std::memory_order_relaxed);
      } else if (N == 6144) {
        k3_affine8_q3_triplet_dispatch_count_n6144.fetch_add(
            1, std::memory_order_relaxed);
      } else if (N == 10624) {
        k3_affine8_q3_triplet_dispatch_count_n10624.fetch_add(
            1, std::memory_order_relaxed);
      }
    }
    qmv_k3_affine8_q3_triplet(
        x, w, scales, biases, out, group_size, bits, N, K, d, s, mode);
    return;
  }
  if (mode == "affine" && biases && group_size == 64 && bits == 6 &&
      x.dtype() == bfloat16 && B == 1 && M == 3 &&
      is_k3_affine6_q3_triplet_v2_shape(x, w, scales, biases, K, N) &&
      k3_affine6_q3_triplet_v2_enabled()) {
    // N=18432 already has 2304 threadgroups with four rows per SIMD group;
    // the narrow projections need the one-row variant to fill the GPU.
    qmv_k3_affine6_q3_triplet(
        x, w, scales, biases, out, group_size, bits, N, K, d, s, mode,
        k3_affine6_q3_triplet_v2_rows(N));
    return;
  }
  if (mode == "affine" && biases && group_size == 64 && bits == 6 &&
      x.dtype() == bfloat16 && B == 1 && M == 4 &&
      is_k3_affine6_q4_quad_shape(x, w, scales, biases, K, N) &&
      k3_affine6_q4_quad_enabled()) {
    if (k3_affine6_q4_dispatch_receipt_enabled()) {
      k3_affine6_q4_quad_dispatch_count.fetch_add(
          1, std::memory_order_relaxed);
    }
    qmv_k3_affine6_q4_quad(
        x, w, scales, biases, out, group_size, bits, N, K, d, s, mode);
    return;
  }
  if (mode == "affine" && biases && group_size == 64 && bits == 6 &&
      x.dtype() == bfloat16 && B == 1 && M == 3 &&
      is_k3_affine6_q3_triplet_shape(x, w, scales, biases, K, N) &&
      k3_affine6_q3_triplet_enabled()) {
    qmv_k3_affine6_q3_triplet(
        x, w, scales, biases, out, group_size, bits, N, K, d, s, mode);
    return;
  }
  if (mode == "affine" && biases && group_size == 64 && bits == 8 &&
      x.dtype() == bfloat16 && B == 1 && M == 8 &&
      ((is_k3_affine8_rowtile_shape(K, N) && k3_affine8_rowpair_enabled()) ||
       (is_k3_packed_front_rowtile_shape(x, w, scales, biases, K, N) &&
        k3_packed_front_rowpair_enabled()))) {
    qmv_k3_rowpair(
        x, w, scales, biases, out, group_size, bits, M, N, K, d, s, mode);
    return;
  }
  // It is a qmv with a small inner dimension so route to qmv_quad kernel
  if ((K == 128 || K == 64) && is_power_of_2(bits) && !global_scale) {
    qmv_quad(x, w, scales, biases, out, group_size, bits, M, N, K, d, s, mode);
    return;
  }

  // The K3 selectors were certified bit-exact against the stock qmv kernel.
  // MLX 0.32.2's newer qmv_wide kernel has a different accumulation order,
  // so keep exact selector-matching shapes on qmv when their selector is off.
  // This preserves a meaningful bit-exact control without changing dispatch
  // for any shape outside the retained K3 surface.
  const bool k3_exact_control_shape = mode == "affine" && biases &&
      group_size == 64 && x.dtype() == bfloat16 && B == 1 &&
      ((bits == 6 && M == 3 &&
        (is_k3_affine6_q3_triplet_v2_shape(
             x, w, scales, biases, K, N) ||
         is_k3_affine6_q3_triplet_shape(x, w, scales, biases, K, N))) ||
       (bits == 6 && M == 4 &&
        is_k3_affine6_q4_quad_shape(x, w, scales, biases, K, N)) ||
       (bits == 8 && M == 3 &&
        is_k3_affine8_q3_triplet_shape(x, w, scales, biases, K, N)) ||
       (bits == 8 && M == 8 &&
        (is_k3_affine8_rowtile_shape(K, N) ||
         is_k3_packed_front_rowtile_shape(
             x, w, scales, biases, K, N))));

  // Small batch so route to qmv_wide, which reuses each weight group across the
  // M vectors.
  if (M >= 2 && use_qmv_wide(mode, d) && !global_scale &&
      !k3_exact_control_shape) {
    qmv_wide(x, w, scales, biases, out, group_size, bits, M, N, K, d, s, mode);
    return;
  }
  qmv(x,
      w,
      scales,
      biases,
      global_scale,
      out,
      group_size,
      bits,
      M,
      N,
      K,
      d,
      s,
      mode);
}

void QuantizedMatmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);

  out.set_data(allocator::malloc(out.nbytes()));

  // Make sure the last two dims of x and w, s, b are contiguous. This should
  // be relaxed for x.
  array x = ensure_row_contiguous_matrix(inputs[0], d, s);
  array w = ensure_row_contiguous_matrix(inputs[1], d, s);
  array scales = ensure_row_contiguous_matrix(inputs[2], d, s);
  std::optional<array> biases = std::nullopt;
  if (inputs.size() == 4) {
    biases = ensure_row_contiguous_matrix(inputs[3], d, s);
  }

  // Extract the matmul shapes
  bool non_batched = w.ndim() == 2 && x.flags().row_contiguous;
  int K = x.shape(-1);
  int M = non_batched ? x.size() / K : x.shape(-2);
  int N = out.shape(-1);

  int vector_limit = transpose_ ? get_qmv_batch_limit(K, N, d) : 4;
  auto mode = quantization_mode_to_string(mode_);
  // It is a matrix matrix product.
  if (M >= vector_limit) {
    // Use split-K qmm for small M with transposed weights (non-batched only)
    int B = out.size() / M / N;
    if (transpose_ && B == 1) {
      qmm_splitk(
          x, w, scales, biases, out, group_size_, bits_, M, N, K, d, s, mode);
      return;
    }
    qmm(x,
        w,
        scales,
        biases,
        out,
        transpose_,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  // Run of the mill qmv
  if (transpose_) {
    dispatch_qmv(
        x,
        w,
        scales,
        biases,
        std::nullopt,
        out,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  // Run of the mill qvm
  if (K < 1024) {
    qvm(x,
        w,
        scales,
        biases,
        std::nullopt,
        out,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  // Qvm with large dimension so route to a split K kernel for more parallelism
  qvm_split_k(
      x, w, scales, biases, out, group_size_, bits_, M, N, K, d, s, mode);
  return;
}

void GatherQMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);

  out.set_data(allocator::malloc(out.nbytes()));

  array x = ensure_row_contiguous_matrix(inputs[0], d, s);
  array w = ensure_row_contiguous_matrix(inputs[1], d, s);
  array scales = ensure_row_contiguous_matrix(inputs[2], d, s);
  std::optional<array> biases = std::nullopt;
  if (inputs.size() == 6) {
    biases = ensure_row_contiguous_matrix(inputs[3], d, s);
  }
  const array& lhs_indices = inputs[inputs.size() - 2];
  const array& rhs_indices = inputs[inputs.size() - 1];

  int K = x.shape(-1);
  int M = x.shape(-2);
  int N = out.shape(-1);
  int B = out.size() / M / N;
  int E = w.size() / w.shape(-1) / w.shape(-2);
  int vector_limit = transpose_ ? get_qmv_batch_limit(K, N, d) : 4;
  auto mode = quantization_mode_to_string(mode_);

  // We are walking x in order and w is also in order so we can batch up the
  // matmuls and reuse reading x and w.
  //
  // TODO: Tune 16 and 4 here a bit better.
  if (M == 1 && B >= 16 && right_sorted_ == true && B / E >= 4) {
    gather_qmm_rhs(
        x,
        w,
        scales,
        biases,
        rhs_indices,
        out,
        transpose_,
        group_size_,
        bits_,
        x.size() / K,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  // affine2 deliberately implements only the two K3 M=1 paths.  Keep it out
  // of generic gather-QMM even if future vector-limit tuning would route M=1
  // there.
  if (mode_ == QuantizationMode::Affine2Derived) {
    gather_qmv(
        x,
        w,
        scales,
        biases,
        std::nullopt,
        lhs_indices,
        rhs_indices,
        out,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  // It is a matrix matrix product
  if (M >= vector_limit) {
    gather_qmm(
        x,
        w,
        scales,
        biases,
        lhs_indices,
        rhs_indices,
        out,
        transpose_,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  if (transpose_) {
    gather_qmv(
        x,
        w,
        scales,
        biases,
        std::nullopt,
        lhs_indices,
        rhs_indices,
        out,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  gather_qvm(
      x,
      w,
      scales,
      biases,
      std::nullopt,
      lhs_indices,
      rhs_indices,
      out,
      group_size_,
      bits_,
      M,
      N,
      K,
      d,
      s,
      mode);
}

void QQMatmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);

  const array& x_pre = inputs[0];
  const array& w_pre = inputs[1];
  auto mode = quantization_mode_to_string(mode_);

  out.set_data(allocator::malloc(out.nbytes()));

  // - 2 inputs: x, w (non-quantized w)
  // - 3 inputs: x, w, scales_w (quantized w)
  bool w_quantized = (inputs[1].dtype() == uint32);
  int base_size = w_quantized ? 3 : 2;
  // For nvfp4, global scales are optional but must be both present or both
  // absent If present, they add 2 more inputs (global_scale_x, global_scale_w)
  bool has_global_scales =
      mode_ == QuantizationMode::Nvfp4 && inputs.size() == base_size + 2;
  assert(inputs.size() == base_size || has_global_scales);

  std::optional<array> global_scale_x;
  std::optional<array> global_scale_w;
  if (has_global_scales) {
    global_scale_x = inputs[inputs.size() - 2];
    global_scale_w = inputs[inputs.size() - 1];
  }

  // Quantize weights.
  auto [w_q, scales_w] = !w_quantized
      ? quantize_input(w_pre, global_scale_w, mode_, group_size_, bits_, d, s)
      : std::make_tuple(
            ensure_row_contiguous_matrix(w_pre, d, s),
            ensure_row_contiguous_matrix(inputs[base_size - 1], d, s));

  // Quantize activation.
  array x = quantize_dequantize_input(
      x_pre, global_scale_x, mode, group_size_, bits_, d, s);

  bool non_batched = w_q.ndim() == 2;
  int K = x.shape(-1);
  int M = non_batched ? x.size() / K : x.shape(-2);
  int N = out.shape(-1);
  dispatch_qmv(
      x,
      w_q,
      scales_w,
      std::nullopt,
      global_scale_w,
      out,
      group_size_,
      bits_,
      M,
      N,
      K,
      d,
      s,
      mode);
}

void GatherQQMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);

  const array& x_pre = inputs[0];
  const array& w_pre = inputs[1];
  const array& lhs_indices = ensure_row_contiguous(inputs[2], d, s);
  const array& rhs_indices = ensure_row_contiguous(inputs[3], d, s);
  auto mode = quantization_mode_to_string(mode_);

  out.set_data(allocator::malloc(out.nbytes()));

  // - 4 inputs: x, w (non-quantized w)
  // - 5 inputs: x, w, scales_w (quantized w)
  bool w_quantized = (inputs[1].dtype() == uint32);
  int base_size = w_quantized ? 5 : 4;
  // For nvfp4, global scales are optional but must be both present or both
  // absent If present, they add 2 more inputs (global_scale_x, global_scale_w)
  bool has_global_scales =
      mode_ == QuantizationMode::Nvfp4 && inputs.size() == base_size + 2;
  assert(inputs.size() == base_size || has_global_scales);

  std::optional<array> global_scale_x;
  std::optional<array> global_scale_w;
  if (has_global_scales) {
    global_scale_x = inputs[inputs.size() - 2];
    global_scale_w = inputs[inputs.size() - 1];
  }

  // Quantize weights.
  auto [w_q, scales_w] = !w_quantized
      ? quantize_input(w_pre, global_scale_w, mode_, group_size_, bits_, d, s)
      : std::make_tuple(
            ensure_row_contiguous_matrix(w_pre, d, s),
            ensure_row_contiguous_matrix(inputs[base_size - 1], d, s));

  // Quantize activation.
  array x = quantize_dequantize_input(
      x_pre, global_scale_x, mode, group_size_, bits_, d, s);

  bool non_batched = w_q.ndim() == 2;
  int K = x.shape(-1);
  int M = non_batched ? x.size() / K : x.shape(-2);
  int N = out.shape(-1);
  gather_qmv(
      x,
      w_q,
      scales_w,
      std::nullopt,
      global_scale_w,
      lhs_indices,
      rhs_indices,
      out,
      group_size_,
      bits_,
      M,
      N,
      K,
      d,
      s,
      mode);
}

void fast::Quantize::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  quantize_impl(
      inputs, outputs, mode_, group_size_, bits_, dequantize_, stream());
}

void fast::ConvertFP8::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& in = inputs[0];
  auto& out = outputs[0];
  unary_op_gpu(inputs, out, name(), stream());
}

} // namespace mlx::core
