// Copyright © 2024 Apple Inc.
#include <algorithm>
#include <sstream>

#include "mlx/backend/common/compiled.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/kernels.h"
#include "mlx/backend/metal/kernels/defines.h"
#include "mlx/backend/metal/kernels/steel/attn/params.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/fast_primitives.h"
#include "mlx/utils.h"

namespace mlx::core::fast {

namespace {

void sdpa_full_self_attention_nax(
    const Stream& s,
    metal::Device& d,
    const array& q,
    const array& k,
    const array& v,
    const float scale,
    array& o,
    bool do_causal_,
    const std::optional<array>& mask,
    const std::optional<array>& sinks) {
  using namespace mlx::steel;

  int wm = 4;
  int wn = 1;

  int bd = q.shape(-1);
  int bq = 64;
  int bk = 32;

  int B = q.shape(0);
  int H = q.shape(1);
  int D = q.shape(3);
  int gqa_factor = q.shape(1) / k.shape(1);

  int qL = q.shape(2);
  int kL = k.shape(2);

  const bool align_Q = (qL % bq) == 0;
  const bool align_K = (kL % bk) == 0;
  const bool has_mask = mask.has_value();
  const bool do_causal = do_causal_;
  const bool has_sinks = sinks.has_value();

  metal::MTLFCList func_consts = {
      {&align_Q, MTL::DataType::DataTypeBool, 200},
      {&align_K, MTL::DataType::DataTypeBool, 201},
      {&has_mask, MTL::DataType::DataTypeBool, 300},
      {&do_causal, MTL::DataType::DataTypeBool, 301},
      {&has_sinks, MTL::DataType::DataTypeBool, 302}};

  std::string base_name;
  concatenate(
      base_name,
      "steel_attention_",
      type_to_name(q),
      "_bq",
      bq,
      "_bk",
      bk,
      "_bd",
      bd,
      "_wm",
      wm,
      "_wn",
      wn,
      "_mask",
      type_to_name(has_mask ? *mask : q));

  std::string hash_name;
  concatenate(
      hash_name,
      base_name,
      "_align_Q_",
      (align_Q ? 't' : 'n'),
      "_align_K_",
      (align_K ? 't' : 'n'),
      "_has_mask_",
      (has_mask ? 't' : 'n'),
      "_do_causal_",
      (do_causal ? 't' : 'n'),
      "_has_sinks_",
      (has_sinks ? 't' : 'n'));

  auto& compute_encoder = metal::get_command_encoder(s);

  auto kernel = get_steel_attention_nax_kernel(
      d,
      base_name,
      hash_name,
      func_consts,
      q,
      bq,
      bk,
      bd,
      wm,
      wn,
      (has_mask ? *mask : q));

  compute_encoder.set_compute_pipeline_state(kernel);

  const int NQ = (qL + bq - 1) / bq;
  const int NK = (kL + bk - 1) / bk;

  const int NQ_aligned = qL / bq;
  const int NK_aligned = kL / bk;

  AttnParams params{
      /* int B = */ B,
      /* int H = */ H,
      /* int D = */ D,

      /* int qL = */ qL,
      /* int kL = */ kL,

      /* int gqa_factor = */ gqa_factor,
      /* float scale = */ scale,

      /* int NQ = */ NQ,
      /* int NK = */ NK,

      /* int NQ_aligned = */ NQ_aligned,
      /* int NK_aligned = */ NK_aligned,

      /* int qL_rem = */ (qL - NQ_aligned * bq),
      /* int kL_rem = */ (kL - NK_aligned * bk),
      /* int qL_off = */ (kL - qL),

      /* int64_t Q_strides[3] = */ {q.strides(0), q.strides(1), q.strides(2)},
      /* int64_t K_strides[3] = */ {k.strides(0), k.strides(1), k.strides(2)},
      /* int64_t V_strides[3] = */ {v.strides(0), v.strides(1), v.strides(2)},
      /* int64_t O_strides[3] = */ {o.strides(0), o.strides(1), o.strides(2)}};

  compute_encoder.set_input_array(q, 0);
  compute_encoder.set_input_array(k, 1);
  compute_encoder.set_input_array(v, 2);
  compute_encoder.set_output_array(o, 3);
  compute_encoder.set_bytes(params, 4);

  if (has_mask) {
    auto& m = *mask;

    AttnMaskParams mask_params{/* int64_t M_strides[3] = */ {
        m.strides(0), m.strides(1), m.strides(2)}};

    compute_encoder.set_bytes(mask_params, 5);
    compute_encoder.set_input_array(m, 6);
  }
  if (has_sinks) {
    compute_encoder.set_input_array(*sinks, 7);
  }

  MTL::Size grid_dims = MTL::Size(NQ, H, B);
  MTL::Size group_dims = MTL::Size(32, wm, wn);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void sdpa_full_self_attention_metal(
    const Stream& s,
    metal::Device& d,
    const array& q,
    const array& k,
    const array& v,
    const float scale,
    array& o,
    bool do_causal_,
    const std::optional<array>& mask,
    const std::optional<array>& sinks) {
  if (metal::is_nax_available() && q.shape(3) != 80 && q.shape(3) <= 128 &&
      (env::enable_tf32() || q.dtype() != float32)) {
    return sdpa_full_self_attention_nax(
        /* const Stream& s = */ s,
        /* metal::Device& d = */ d,
        /* const array& q = */ q,
        /* const array& k = */ k,
        /* const array& v = */ v,
        /* const float scale = */ scale,
        /* array& o = */ o,
        /* bool do_causal_ = */ do_causal_,
        /* const std::optional<array>& mask = */ mask,
        /* const std::optional<array>& sinks = */ sinks);
  }

  using namespace mlx::steel;

  int wm = 4;
  int wn = 1;

  int bd = q.shape(-1);
  int bq = 32;
  int bk = (bd < 128) ? 32 : (bd >= 512) ? 128 : 16;

  int B = q.shape(0);
  int H = q.shape(1);
  int D = q.shape(3);
  int gqa_factor = q.shape(1) / k.shape(1);

  int qL = q.shape(2);
  int kL = k.shape(2);

  const bool align_Q = (qL % bq) == 0;
  const bool align_K = (kL % bk) == 0;
  const bool has_mask = mask.has_value();
  const bool do_causal = do_causal_;
  const bool has_sinks = sinks.has_value();

  metal::MTLFCList func_consts = {
      {&align_Q, MTL::DataType::DataTypeBool, 200},
      {&align_K, MTL::DataType::DataTypeBool, 201},
      {&has_mask, MTL::DataType::DataTypeBool, 300},
      {&do_causal, MTL::DataType::DataTypeBool, 301},
      {&has_sinks, MTL::DataType::DataTypeBool, 302}};

  std::string base_name;
  concatenate(
      base_name,
      "steel_attention_",
      type_to_name(q),
      "_bq",
      bq,
      "_bk",
      bk,
      "_bd",
      bd,
      "_wm",
      wm,
      "_wn",
      wn,
      "_mask",
      type_to_name(has_mask ? *mask : q));

  std::string hash_name;
  concatenate(
      hash_name,
      base_name,
      "_align_Q_",
      (align_Q ? 't' : 'n'),
      "_align_K_",
      (align_K ? 't' : 'n'),
      "_has_mask_",
      (has_mask ? 't' : 'n'),
      "_do_causal_",
      (do_causal ? 't' : 'n'),
      "_has_sinks_",
      (has_sinks ? 't' : 'n'));

  auto& compute_encoder = metal::get_command_encoder(s);

  auto kernel = get_steel_attention_kernel(
      d,
      base_name,
      hash_name,
      func_consts,
      q,
      bq,
      bk,
      bd,
      wm,
      wn,
      (has_mask ? *mask : q));

  compute_encoder.set_compute_pipeline_state(kernel);

  const int NQ = (qL + bq - 1) / bq;
  const int NK = (kL + bk - 1) / bk;

  const int NQ_aligned = qL / bq;
  const int NK_aligned = kL / bk;

  AttnParams params{
      /* int B = */ B,
      /* int H = */ H,
      /* int D = */ D,

      /* int qL = */ qL,
      /* int kL = */ kL,

      /* int gqa_factor = */ gqa_factor,
      /* float scale = */ scale,

      /* int NQ = */ NQ,
      /* int NK = */ NK,

      /* int NQ_aligned = */ NQ_aligned,
      /* int NK_aligned = */ NK_aligned,

      /* int qL_rem = */ (qL - NQ_aligned * bq),
      /* int kL_rem = */ (kL - NK_aligned * bk),
      /* int qL_off = */ (kL - qL),

      /* int64_t Q_strides[3] = */ {q.strides(0), q.strides(1), q.strides(2)},
      /* int64_t K_strides[3] = */ {k.strides(0), k.strides(1), k.strides(2)},
      /* int64_t V_strides[3] = */ {v.strides(0), v.strides(1), v.strides(2)},
      /* int64_t O_strides[3] = */ {o.strides(0), o.strides(1), o.strides(2)}};

  compute_encoder.set_input_array(q, 0);
  compute_encoder.set_input_array(k, 1);
  compute_encoder.set_input_array(v, 2);
  compute_encoder.set_output_array(o, 3);
  compute_encoder.set_bytes(params, 4);

  if (has_mask) {
    auto& m = *mask;

    AttnMaskParams mask_params{/* int64_t M_strides[3] = */ {
        m.strides(0), m.strides(1), m.strides(2)}};

    compute_encoder.set_bytes(mask_params, 5);
    compute_encoder.set_input_array(m, 6);
  }
  if (has_sinks) {
    compute_encoder.set_input_array(*sinks, 7);
  }

  MTL::Size grid_dims = MTL::Size(NQ, H, B);
  MTL::Size group_dims = MTL::Size(32, wm, wn);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void factorized_sdpa_full_metal(
    const Stream& s,
    metal::Device& d,
    const array& q0,
    const array& k0,
    const array& v,
    const array& q1,
    const array& k1,
    float scale0,
    float scale1,
    array& o,
    bool do_causal,
    const std::optional<array>& mask) {
  using namespace mlx::steel;

  constexpr int bq = 32;
  constexpr int bk = 16;
  constexpr int bd0 = 128;
  constexpr int bd1 = 64;
  constexpr int bdv = 128;
  constexpr int wm = 4;
  constexpr int wn = 1;

  const int B = q0.shape(0);
  const int H = q0.shape(1);
  const int qL = q0.shape(2);
  const int kL = k0.shape(2);
  const int gqa_factor0 = H / k0.shape(1);
  const int gqa_factor1 = H / k1.shape(1);

  const bool align_Q = (qL % bq) == 0;
  const bool align_K = (kL % bk) == 0;
  const bool has_mask = mask.has_value();
  metal::MTLFCList func_consts = {
      {&align_Q, MTL::DataType::DataTypeBool, 200},
      {&align_K, MTL::DataType::DataTypeBool, 201},
      {&has_mask, MTL::DataType::DataTypeBool, 300},
      {&do_causal, MTL::DataType::DataTypeBool, 301}};

  std::string base_name;
  concatenate(
      base_name,
      "steel_factorized_attention_",
      type_to_name(q0),
      "_bq",
      bq,
      "_bk",
      bk,
      "_bd0",
      bd0,
      "_bd1",
      bd1,
      "_bdv",
      bdv,
      "_wm",
      wm,
      "_wn",
      wn,
      "_mask",
      type_to_name(has_mask ? *mask : q0));

  std::string hash_name;
  concatenate(
      hash_name,
      base_name,
      "_align_Q_",
      (align_Q ? 't' : 'n'),
      "_align_K_",
      (align_K ? 't' : 'n'),
      "_has_mask_",
      (has_mask ? 't' : 'n'),
      "_do_causal_",
      (do_causal ? 't' : 'n'));

  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_steel_factorized_attention_kernel(
      d,
      base_name,
      hash_name,
      func_consts,
      q0,
      bq,
      bk,
      bd0,
      bd1,
      bdv,
      wm,
      wn,
      (has_mask ? *mask : q0));
  compute_encoder.set_compute_pipeline_state(kernel);

  const int NQ = (qL + bq - 1) / bq;
  const int NK = (kL + bk - 1) / bk;
  const int NQ_aligned = qL / bq;
  const int NK_aligned = kL / bk;

  FactorizedAttnParams params{/* int B = */ B,
                              /* int H = */ H,
                              /* int D0 = */ bd0,
                              /* int D1 = */ bd1,
                              /* int Dv = */ bdv,
                              /* int qL = */ qL,
                              /* int kL = */ kL,
                              /* int gqa_factor0 = */ gqa_factor0,
                              /* int gqa_factor1 = */ gqa_factor1,
                              /* float scale0 = */ scale0,
                              /* float scale1 = */ scale1,
                              /* int NQ = */ NQ,
                              /* int NK = */ NK,
                              /* int NQ_aligned = */ NQ_aligned,
                              /* int NK_aligned = */ NK_aligned,
                              /* int qL_rem = */ (qL - NQ_aligned * bq),
                              /* int kL_rem = */ (kL - NK_aligned * bk),
                              /* int qL_off = */ (kL - qL),
                              /* int64_t Q0_strides[3] = */
                              {q0.strides(0), q0.strides(1), q0.strides(2)},
                              /* int64_t K0_strides[3] = */
                              {k0.strides(0), k0.strides(1), k0.strides(2)},
                              /* int64_t V_strides[3] = */
                              {v.strides(0), v.strides(1), v.strides(2)},
                              /* int64_t Q1_strides[3] = */
                              {q1.strides(0), q1.strides(1), q1.strides(2)},
                              /* int64_t K1_strides[3] = */
                              {k1.strides(0), k1.strides(1), k1.strides(2)},
                              /* int64_t O_strides[3] = */
                              {o.strides(0), o.strides(1), o.strides(2)}};

  compute_encoder.set_input_array(q0, 0);
  compute_encoder.set_input_array(k0, 1);
  compute_encoder.set_input_array(v, 2);
  compute_encoder.set_input_array(q1, 3);
  compute_encoder.set_input_array(k1, 4);
  compute_encoder.set_output_array(o, 5);
  compute_encoder.set_bytes(params, 6);

  if (has_mask) {
    const auto& m = *mask;
    AttnMaskParams mask_params{/* int64_t M_strides[3] = */ {
        m.strides(0), m.strides(1), m.strides(2)}};
    compute_encoder.set_bytes(mask_params, 7);
    compute_encoder.set_input_array(m, 8);
  }

  MTL::Size grid_dims = MTL::Size(NQ, H, B);
  MTL::Size group_dims = MTL::Size(32, wm, wn);
  check_kernel_threadgroup_size(kernel, group_dims, base_name);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void sdpa_vector(
    const Stream& s,
    metal::Device& d,
    const array& q,
    const array& k,
    const array& v,
    array& out,
    float scale,
    bool do_causal,
    const std::optional<array>& mask,
    const std::optional<array>& sinks) {
  // Set the kernel name
  std::string kname;
  kname.reserve(64);
  kname += "sdpa_vector_";
  kname += get_type_string(q.dtype());
  kname += "_";
  kname += std::to_string(q.shape(-1));
  kname += "_";
  kname += std::to_string(v.shape(-1));

  // Compute the necessary sizes
  int gqa_factor = q.shape(1) / k.shape(1);
  int N = k.shape(2);
  size_t k_head_stride = k.shape(1) == 1 ? k.strides(0) : k.strides(1);
  size_t k_seq_stride = k.strides()[2];
  size_t v_head_stride = v.shape(1) == 1 ? v.strides(0) : v.strides(1);
  size_t v_seq_stride = v.strides()[2];

  MTL::Size group_dims(1024, 1, 1);
  MTL::Size grid_dims(q.shape(0) * q.shape(1), q.shape(2), 1);

  bool has_mask = mask.has_value();
  bool bool_mask = has_mask && (*mask).dtype() == bool_;
  bool float_mask = has_mask && !bool_mask;
  bool query_transposed = !q.flags().row_contiguous;
  bool has_sinks = sinks.has_value();
  metal::MTLFCList func_consts = {
      {&has_mask, MTL::DataType::DataTypeBool, 20},
      {&query_transposed, MTL::DataType::DataTypeBool, 21},
      {&do_causal, MTL::DataType::DataTypeBool, 22},
      {&bool_mask, MTL::DataType::DataTypeBool, 23},
      {&float_mask, MTL::DataType::DataTypeBool, 24},
      {&has_sinks, MTL::DataType::DataTypeBool, 25},
  };
  std::string hash_name = kname;
  hash_name += has_mask ? (bool_mask ? "_boolmask" : "_floatmask") : "_nomask";
  hash_name += query_transposed ? "_qt" : "_qnt";
  hash_name += do_causal ? "_c" : "_nc";
  hash_name += has_sinks ? "_sinks" : "_nosinks";

  // Get the kernel
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = d.get_kernel(kname, hash_name, func_consts);
  compute_encoder.set_compute_pipeline_state(kernel);

  // Set its arguments
  compute_encoder.set_input_array(q, 0);
  compute_encoder.set_input_array(k, 1);
  compute_encoder.set_input_array(v, 2);
  compute_encoder.set_output_array(out, 3);
  compute_encoder.set_bytes(gqa_factor, 4);
  compute_encoder.set_bytes(N, 5);
  compute_encoder.set_bytes(k_head_stride, 6);
  compute_encoder.set_bytes(k_seq_stride, 7);
  compute_encoder.set_bytes(v_head_stride, 8);
  compute_encoder.set_bytes(v_seq_stride, 9);

  compute_encoder.set_bytes(scale, 10);
  if (has_mask) {
    auto& m = *mask;
    compute_encoder.set_input_array(m, 11 + float_mask);
    int32_t kv_seq_stride = m.shape(3) > 1 ? m.strides(3) : 0;
    int32_t q_seq_stride = m.shape(2) > 1 ? m.strides(2) : 0;
    int32_t head_stride =
        m.shape(1) > 1 ? m.strides(1) : (m.shape(0) > 1 ? m.strides(0) : 0);
    compute_encoder.set_bytes(kv_seq_stride, 13);
    compute_encoder.set_bytes(q_seq_stride, 14);
    compute_encoder.set_bytes(head_stride, 15);
  }
  if (has_sinks) {
    compute_encoder.set_input_array(*sinks, 16);
    compute_encoder.set_bytes(q.shape(1), 17);
  }

  // Launch
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void sdpa_vector_2pass(
    const Stream& s,
    metal::Device& d,
    const array& q,
    const array& k,
    const array& v,
    array& out,
    float scale,
    bool do_causal,
    const std::optional<array>& mask,
    const std::optional<array>& sinks) {
  // Set the kernel name
  std::string kname;
  kname.reserve(64);
  kname += "sdpa_vector_2pass_1_";
  kname += get_type_string(q.dtype());
  kname += "_";
  kname += std::to_string(q.shape(-1));
  kname += "_";
  kname += std::to_string(v.shape(-1));

  // Compute the necessary sizes
  int gqa_factor = q.shape(1) / k.shape(1);
  int n_simds = gqa_factor * q.shape(2);

  char devc = d.get_architecture().back();
  int N = k.shape(2);
  int blocks;
  if (devc == 's') {
    blocks = 64;
    if (N > 1024 && n_simds > 4) {
      if (N <= 8192) {
        blocks = 128;
      } else if (N <= 32768) {
        blocks = 256;
      } else if (N <= 65536) {
        blocks = 512;
      } else {
        blocks = 1024;
      }
    }
  } else if (devc == 'd') {
    blocks = 128;
    if (n_simds <= 2 && N > 8192) {
      blocks = 256;
    } else if (n_simds >= 6) {
      if (N >= 16384 && N < 65536) {
        blocks = 512;
      } else if (N >= 65536) {
        blocks = 1024;
      }
    }
  } else {
    if (n_simds >= 4) {
      blocks = 64;
    } else {
      blocks = 32;
    }
  }
  size_t k_head_stride = k.shape(1) == 1 ? k.strides(0) : k.strides(1);
  size_t k_seq_stride = k.strides()[2];
  size_t v_head_stride = v.shape(1) == 1 ? v.strides(0) : v.strides(1);
  size_t v_seq_stride = v.strides()[2];
  MTL::Size group_dims(32, gqa_factor, q.shape(2));
  MTL::Size grid_dims(k.shape(1), q.shape(0), blocks);

  // Allocate the intermediates
  Shape intermediate_shape;
  intermediate_shape.reserve(out.ndim() + 1);
  intermediate_shape.insert(
      intermediate_shape.end(), out.shape().begin(), out.shape().end() - 1);
  intermediate_shape.push_back(blocks);
  intermediate_shape.push_back(out.shape().back());
  array intermediate(intermediate_shape, q.dtype(), nullptr, {});
  intermediate_shape.pop_back();
  array sums(intermediate_shape, float32, nullptr, {});
  array maxs(std::move(intermediate_shape), float32, nullptr, {});
  intermediate.set_data(allocator::malloc(intermediate.nbytes()));
  sums.set_data(allocator::malloc(sums.nbytes()));
  maxs.set_data(allocator::malloc(maxs.nbytes()));
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.add_temporary(intermediate);
  compute_encoder.add_temporary(sums);
  compute_encoder.add_temporary(maxs);

  bool has_mask = mask.has_value();
  bool bool_mask = has_mask && (*mask).dtype() == bool_;
  bool float_mask = has_mask && !bool_mask;
  bool query_transposed = !q.flags().row_contiguous;
  bool has_sinks = sinks.has_value();
  metal::MTLFCList func_consts = {
      {&has_mask, MTL::DataType::DataTypeBool, 20},
      {&query_transposed, MTL::DataType::DataTypeBool, 21},
      {&do_causal, MTL::DataType::DataTypeBool, 22},
      {&bool_mask, MTL::DataType::DataTypeBool, 23},
      {&float_mask, MTL::DataType::DataTypeBool, 24},
      {&has_sinks, MTL::DataType::DataTypeBool, 25},
      {&blocks, MTL::DataType::DataTypeInt, 26},
  };
  std::string hash_name = kname;
  hash_name += has_mask ? (bool_mask ? "_boolmask" : "_floatmask") : "_nomask";
  hash_name += query_transposed ? "_qt" : "_qnt";
  hash_name += do_causal ? "_c" : "_nc";
  hash_name += has_sinks ? "_sinks_" : "_nosinks_";
  hash_name += std::to_string(blocks);

  // Get the kernel
  auto kernel = d.get_kernel(kname, hash_name, func_consts);
  check_kernel_threadgroup_size(kernel, group_dims, hash_name);

  compute_encoder.set_compute_pipeline_state(kernel);

  // Set its arguments
  compute_encoder.set_input_array(q, 0);
  compute_encoder.set_input_array(k, 1);
  compute_encoder.set_input_array(v, 2);
  compute_encoder.set_output_array(intermediate, 3);
  compute_encoder.set_output_array(sums, 4);
  compute_encoder.set_output_array(maxs, 5);
  compute_encoder.set_bytes(N, 7);
  compute_encoder.set_bytes(k_head_stride, 8);
  compute_encoder.set_bytes(k_seq_stride, 9);
  compute_encoder.set_bytes(v_head_stride, 10);
  compute_encoder.set_bytes(v_seq_stride, 11);
  compute_encoder.set_bytes(scale, 12);
  if (has_mask) {
    auto& m = *mask;
    compute_encoder.set_input_array(m, 13 + float_mask);
    int32_t kv_seq_stride = m.shape(3) > 1 ? m.strides(3) : 0;
    int32_t q_seq_stride = m.shape(2) > 1 ? m.strides(2) : 0;
    int32_t head_stride =
        m.shape(1) > 1 ? m.strides(1) : (m.shape(0) > 1 ? m.strides(0) : 0);
    compute_encoder.set_bytes(kv_seq_stride, 15);
    compute_encoder.set_bytes(q_seq_stride, 16);
    compute_encoder.set_bytes(head_stride, 17);
  }
  if (has_sinks) {
    compute_encoder.set_input_array(*sinks, 18);
  }

  // Launch
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

  // Final pass
  kname.clear();
  kname = "sdpa_vector_2pass_2_";
  kname += get_type_string(q.dtype());
  kname += "_";
  kname += std::to_string(v.shape(-1));

  // Get the kernel
  kernel = d.get_kernel(kname);
  compute_encoder.set_compute_pipeline_state(kernel);

  // Set its arguments
  compute_encoder.set_input_array(intermediate, 0);
  compute_encoder.set_input_array(sums, 1);
  compute_encoder.set_input_array(maxs, 2);
  compute_encoder.set_output_array(out, 3);
  compute_encoder.set_bytes(blocks, 4);

  // Launch
  group_dims = MTL::Size(1024, 1, 1);
  grid_dims = MTL::Size(q.shape(0) * q.shape(1), q.shape(2), 1);
  check_kernel_threadgroup_size(kernel, group_dims, kname);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

struct SegmentedSDPAParams {
  int32_t context_length;
  int32_t noise_length;
  size_t q_strides[3];
  size_t k0_strides[3];
  size_t v0_strides[3];
  size_t k1_strides[3];
  size_t v1_strides[3];
  float scale;
};

void segmented_sdpa_bounded_metal(
    const Stream& s,
    metal::Device& d,
    const array& q,
    const array& k0,
    const array& v0,
    const array& k1,
    const array& v1,
    float scale,
    array& out) {
  constexpr int splits = 4;
  constexpr int batch = 1;
  constexpr int query_heads = 64;
  constexpr int query_length = 7;
  constexpr int head_dim = 64;
  constexpr int kv_heads = 16;
  constexpr int gqa_factor = 4;

  array partial_out(
      Shape{splits, batch, query_heads, query_length, head_dim},
      float32,
      nullptr,
      {});
  array partial_sum(
      Shape{splits, batch, query_heads, query_length}, float32, nullptr, {});
  array partial_max(
      Shape{splits, batch, query_heads, query_length}, float32, nullptr, {});
  partial_out.set_data(allocator::malloc(partial_out.nbytes()));
  partial_sum.set_data(allocator::malloc(partial_sum.nbytes()));
  partial_max.set_data(allocator::malloc(partial_max.nbytes()));

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.add_temporary(partial_out);
  compute_encoder.add_temporary(partial_sum);
  compute_encoder.add_temporary(partial_max);

  const SegmentedSDPAParams params{
      static_cast<int32_t>(k0.shape(2)),
      static_cast<int32_t>(k1.shape(2)),
      {static_cast<size_t>(q.strides(0)),
       static_cast<size_t>(q.strides(1)),
       static_cast<size_t>(q.strides(2))},
      {static_cast<size_t>(k0.strides(0)),
       static_cast<size_t>(k0.strides(1)),
       static_cast<size_t>(k0.strides(2))},
      {static_cast<size_t>(v0.strides(0)),
       static_cast<size_t>(v0.strides(1)),
       static_cast<size_t>(v0.strides(2))},
      {static_cast<size_t>(k1.strides(0)),
       static_cast<size_t>(k1.strides(1)),
       static_cast<size_t>(k1.strides(2))},
      {static_cast<size_t>(v1.strides(0)),
       static_cast<size_t>(v1.strides(1)),
       static_cast<size_t>(v1.strides(2))},
      scale};

  std::string kernel_name = "segmented_sdpa_bf16_pass1";
  auto kernel = d.get_kernel(kernel_name);
  MTL::Size group_dims(32, gqa_factor, query_length);
  MTL::Size grid_dims(kv_heads, splits, batch);
  check_kernel_threadgroup_size(kernel, group_dims, kernel_name);
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.set_input_array(q, 0);
  compute_encoder.set_input_array(k0, 1);
  compute_encoder.set_input_array(v0, 2);
  compute_encoder.set_input_array(k1, 3);
  compute_encoder.set_input_array(v1, 4);
  compute_encoder.set_output_array(partial_out, 5);
  compute_encoder.set_output_array(partial_sum, 6);
  compute_encoder.set_output_array(partial_max, 7);
  compute_encoder.set_bytes(params, 8);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

  kernel_name = "segmented_sdpa_bf16_pass2";
  kernel = d.get_kernel(kernel_name);
  group_dims = MTL::Size(32, 1, 1);
  grid_dims = MTL::Size(query_heads, query_length, batch);
  check_kernel_threadgroup_size(kernel, group_dims, kernel_name);
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.set_input_array(partial_out, 0);
  compute_encoder.set_input_array(partial_sum, 1);
  compute_encoder.set_input_array(partial_max, 2);
  compute_encoder.set_output_array(out, 3);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

} // namespace

bool FactorizedScaledDotProductAttention::use_fallback(
    const array& q0,
    const array& k0,
    const array& v,
    const array& q1,
    const array& k1,
    bool has_arr_mask,
    bool do_causal,
    bool is_training,
    Stream s) {
  (void)has_arr_mask;
  if (is_training || s.device == Device::cpu) {
    return true;
  }

  const bool supported_dtype = q0.dtype() == float16 || q0.dtype() == bfloat16;
  const bool matching_dtypes = q0.dtype() == k0.dtype() &&
      q0.dtype() == v.dtype() && q0.dtype() == q1.dtype() &&
      q0.dtype() == k1.dtype();
  const bool supported_dims = q0.shape(-1) == 128 && k0.shape(-1) == 128 &&
      v.shape(-1) == 128 && q1.shape(-1) == 64 && k1.shape(-1) == 64;

  const int query_length = q0.shape(2);
  const int key_length = k0.shape(2);
  const int query_heads = q0.shape(1);
  const int primary_heads = k0.shape(1);
  const int secondary_heads = k1.shape(1);
  const bool supported_heads = (query_heads == 48 || query_heads == 96) &&
      secondary_heads == 1 && primary_heads > 0 &&
      query_heads % primary_heads == 0;
  const bool supported_lengths =
      query_length > 8 && (!do_causal || query_length <= key_length);

  return !(
      supported_dtype && matching_dtypes && supported_dims && supported_heads &&
      supported_lengths);
}

void FactorizedScaledDotProductAttention::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& s = stream();
  auto& d = metal::device(s.device);

  const auto& q0_pre = inputs[0];
  const auto& k0_pre = inputs[1];
  const auto& v_pre = inputs[2];
  const auto& q1_pre = inputs[3];
  const auto& k1_pre = inputs[4];
  auto& o = outputs[0];

  std::vector<array> copies;
  copies.reserve(inputs.size());
  auto copy_unless = [&copies, &s](const array& arr) -> const array& {
    if (arr.strides(-1) == 1) {
      return arr;
    }
    copies.push_back(contiguous_copy_gpu(arr, s));
    return copies.back();
  };

  const auto& q0 = copy_unless(q0_pre);
  const auto& k0 = copy_unless(k0_pre);
  const auto& v = copy_unless(v_pre);
  const auto& q1 = copy_unless(q1_pre);
  const auto& k1 = copy_unless(k1_pre);

  const int64_t str_oD = 1;
  const int64_t str_oH = o.shape(3);
  const int64_t str_oL = o.shape(1) * str_oH;
  const int64_t str_oB = o.shape(2) * str_oL;
  const size_t data_size = o.shape(0) * str_oB;
  array::Flags flags{
      /* bool contiguous = */ true,
      /* bool row_contiguous = */ false,
      /* bool col_contiguous = */ false,
  };
  o.set_data(
      allocator::malloc(o.nbytes()),
      data_size,
      {str_oB, str_oH, str_oL, str_oD},
      flags);

  std::optional<array> mask = std::nullopt;
  if (has_arr_mask_) {
    mask = copy_unless(inputs[5]);
  }

  factorized_sdpa_full_metal(
      s, d, q0, k0, v, q1, k1, scale0_, scale1_, o, do_causal_, mask);
}

bool SegmentedScaledDotProductAttention::use_fallback(
    const array& q,
    const array& k0,
    const array& v0,
    const array& k1,
    const array& v1,
    float scale,
    bool is_training,
    Stream s) {
  if (is_training || s.device == Device::cpu) {
    return true;
  }

  const bool matching_bfloat16 = q.dtype() == bfloat16 &&
      k0.dtype() == bfloat16 && v0.dtype() == bfloat16 &&
      k1.dtype() == bfloat16 && v1.dtype() == bfloat16;
  const bool query_geometry =
      q.shape() == Shape{1, 64, 7, 64} && scale == 0.125f;
  const bool context_geometry = k0.shape(0) == 1 && k0.shape(1) == 16 &&
      k0.shape(2) >= 1 && k0.shape(2) <= 1048569 && k0.shape(3) == 64 &&
      v0.shape() == k0.shape();
  const bool noise_geometry =
      k1.shape() == Shape{1, 16, 7, 64} && v1.shape() == k1.shape();
  return !(
      matching_bfloat16 && query_geometry && context_geometry &&
      noise_geometry);
}

void SegmentedScaledDotProductAttention::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& s = stream();
  auto& d = metal::device(s.device);

  // Dynamic traces use the composite fallback, but retain an execution-time
  // guard so stale or externally reconstructed graphs cannot launch the
  // fixed-geometry kernel with incompatible runtime inputs.
  if (inputs.size() != 5 ||
      std::any_of(
          inputs.begin(),
          inputs.end(),
          [](const array& input) { return input.ndim() != 4; }) ||
      use_fallback(
          inputs[0],
          inputs[1],
          inputs[2],
          inputs[3],
          inputs[4],
          scale_,
          false,
          s)) {
    throw std::invalid_argument(
        "[segmented_scaled_dot_product_attention] Runtime inputs do not "
        "satisfy the bounded-memory Metal kernel contract.");
  }

  std::vector<array> copies;
  copies.reserve(inputs.size());
  auto copy_unless_last_dimension_contiguous =
      [&copies, &s](const array& input) -> const array& {
    if (input.strides(-1) == 1) {
      return input;
    }
    copies.push_back(contiguous_copy_gpu(input, s));
    return copies.back();
  };

  const auto& q = copy_unless_last_dimension_contiguous(inputs[0]);
  const auto& k0 = copy_unless_last_dimension_contiguous(inputs[1]);
  const auto& v0 = copy_unless_last_dimension_contiguous(inputs[2]);
  const auto& k1 = copy_unless_last_dimension_contiguous(inputs[3]);
  const auto& v1 = copy_unless_last_dimension_contiguous(inputs[4]);
  auto& out = outputs[0];
  out.set_data(allocator::malloc(out.nbytes()));

  segmented_sdpa_bounded_metal(s, d, q, k0, v0, k1, v1, scale_, out);
  metal::get_command_encoder(s).add_temporaries(std::move(copies));
}

bool ScaledDotProductAttention::use_fallback(
    const array& q,
    const array& k,
    const array& v,
    bool has_mask,
    bool has_arr_mask,
    bool do_causal,
    bool is_training,
    bool output_logsumexp,
    Stream s) {
  if (is_training) {
    // It's faster for training on Metal to use the unfused SDPA for both
    // forward and backward.
    return true;
  }
  if (output_logsumexp) {
    return true;
  }
  if (s.device == Device::cpu) {
    return true;
  }

  const int value_head_dim = v.shape(-1);
  const int query_head_dim = q.shape(-1);
  const int query_sequence_length = q.shape(2);
  const int key_sequence_length = k.shape(2);
  const int num_query_heads = q.shape(1);
  const int num_kv_heads = k.shape(1);
  const int gqa_factor = num_query_heads / num_kv_heads;

  const bool sdpa_vector_supported_head_dim =
      query_head_dim == value_head_dim &&
      (query_head_dim == 64 || query_head_dim == 96 || query_head_dim == 128 ||
       query_head_dim == 256);
  const bool sdpa_full_supported_head_dim = query_head_dim == value_head_dim &&
      (query_head_dim == 64 || query_head_dim == 80 || query_head_dim == 128 ||
       query_head_dim == 256 || query_head_dim == 512);

  const bool sdpa_full_supported_mask = !has_mask || has_arr_mask ||
      (query_sequence_length <= key_sequence_length && do_causal);

  const bool supports_sdpa_full = query_sequence_length > 8 &&
      sdpa_full_supported_mask && sdpa_full_supported_head_dim;

  const bool supports_sdpa_vector = (query_sequence_length <= 8) &&
      (query_sequence_length <= key_sequence_length) &&
      sdpa_vector_supported_head_dim &&
      (query_sequence_length * gqa_factor) <= 32;

  return !(supports_sdpa_full || supports_sdpa_vector);
}

bool ScaledDotProductAttention::supports_bool_mask() {
  return true;
}

void ScaledDotProductAttention::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& s = stream();
  auto& d = metal::device(s.device);

  auto& q_pre = inputs[0];
  auto& k_pre = inputs[1];
  auto& v_pre = inputs[2];
  auto& o = outputs[0];

  std::vector<array> copies;

  // Define some copy functions to ensure the layout of the inputs is as
  // expected.
  copies.reserve(inputs.size());
  auto copy_unless = [&copies, &s](
                         auto predicate, const array& arr) -> const array& {
    if (!predicate(arr)) {
      array arr_copy = contiguous_copy_gpu(arr, s);
      copies.push_back(std::move(arr_copy));
      return copies.back();
    } else {
      return arr;
    }
  };

  // Checks that the headdim dimension has stride 1.
  auto is_matrix_contiguous = [](const array& arr) {
    return arr.strides(-1) == 1;
  };

  std::optional<array> sinks = std::nullopt;
  if (has_sinks_) {
    sinks = copy_unless(is_matrix_contiguous, inputs.back());
  }
  bool has_arr_mask = inputs.size() > (3 + has_sinks_);

  // We are in vector mode ie single query
  if (q_pre.shape(2) <= 8) {
    auto q_copy_unless = [](const array& arr) {
      if (arr.flags().row_contiguous) {
        return true;
      }
      auto& strides = arr.strides();
      auto& shape = arr.shape();
      if (shape[0] == 1 || shape[1] == 1) {
        // If either the batch or head dimension is a singleton, the other can
        // be transposed with the sequence dimension
        auto bidx = shape[0] == 1 ? 1 : 0;
        return (strides[3] == 1) && (strides[2] == shape[3] * shape[bidx]) &&
            (strides[bidx] == shape[3]);
      }
      return false;
    };

    auto kv_copy_unless = [](const array& arr) {
      // keys and values should be copied if:
      // - the last dimension is not contiguous
      // - the batch and head dim are not contiguous
      auto& strides = arr.strides();
      auto& shape = arr.shape();
      if (strides.back() != 1) {
        return false;
      }
      if (shape[0] == 1 || shape[1] == 1) {
        return true;
      }
      return (strides[0] == strides[1] * shape[1]);
    };

    bool q_copied = !q_copy_unless(q_pre);
    array q = (q_copied) ? contiguous_copy_gpu(q_pre, s) : q_pre;
    const auto& k = copy_unless(kv_copy_unless, k_pre);
    const auto& v = copy_unless(kv_copy_unless, v_pre);

    // Donate the query if possible
    if (q.is_donatable() && q.flags().row_contiguous && q.size() == o.size()) {
      o.copy_shared_buffer(q);
    } else {
      if (q_copied) {
        copies.push_back(q);
      }
      o.set_data(allocator::malloc(o.nbytes()));
    }

    auto mask_copy_unless = [&q](const array& arr) {
      auto& strides = arr.strides();
      auto& shape = arr.shape();
      return arr.flags().row_contiguous || q.shape(0) == 1 || q.shape(1) == 1 ||
          (strides[0] == strides[1] * shape[1]);
    };

    auto mask = has_arr_mask
        ? std::optional<array>{copy_unless(mask_copy_unless, inputs[3])}
        : std::nullopt;

    // We route to the 2 pass fused attention if
    // - The device is large and the sequence length long
    // - The sequence length is even longer and we have gqa
    bool do_causal = do_causal_ && q.shape(2) > 1;
    char devc = d.get_architecture().back();
    if (((devc == 'd' || devc == 's') && k.shape(2) >= 1024) ||
        (k.shape(1) < q.shape(1) && k.shape(2) >= 4096)) {
      sdpa_vector_2pass(s, d, q, k, v, o, scale_, do_causal, mask, sinks);
    } else {
      sdpa_vector(s, d, q, k, v, o, scale_, do_causal, mask, sinks);
    }
  }

  // Full attention mode
  else {
    const auto& q = copy_unless(is_matrix_contiguous, q_pre);
    const auto& k = copy_unless(is_matrix_contiguous, k_pre);
    const auto& v = copy_unless(is_matrix_contiguous, v_pre);

    int64_t str_oD = 1;
    int64_t str_oH = o.shape(3);
    int64_t str_oL = o.shape(1) * str_oH;
    int64_t str_oB = o.shape(2) * str_oL;
    size_t data_size = o.shape(0) * str_oB;

    array::Flags flags{
        /* bool contiguous = */ 1,
        /* bool row_contiguous = */ 0,
        /* bool col_contiguous = */ 0,
    };

    o.set_data(
        allocator::malloc(o.nbytes()),
        data_size,
        {str_oB, str_oH, str_oL, str_oD},
        flags);

    auto mask = has_arr_mask
        ? std::optional<array>{copy_unless(is_matrix_contiguous, inputs[3])}
        : std::nullopt;

    sdpa_full_self_attention_metal(
        s, d, q, k, v, scale_, o, do_causal_, mask, sinks);
  }

  metal::get_command_encoder(s).add_temporaries(std::move(copies));
}

bool ScaledDotProductAttentionVJP::use_fallback(const array& q, Stream s) {
  return true;
}

void ScaledDotProductAttentionVJP::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  throw std::runtime_error("NYI");
}

} // namespace mlx::core::fast
