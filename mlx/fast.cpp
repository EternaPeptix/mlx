// Copyright © 2023-2024 Apple Inc.
#include <cassert>
#include <numeric>

#include "mlx/fast.h"
#include "mlx/fast_primitives.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"
#include "mlx/transforms_impl.h"

namespace mlx::core::fast {

std::vector<array> Custom::vjp(
    const std::vector<array>& primals,
    const std::vector<array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<array>& outputs) {
  auto [_, vjps] = mlx::core::vjp(fallback_, primals, cotangents);
  std::vector<array> vjp_outs;
  for (int i = 0, j = 0; i < vjps.size(); ++i) {
    if (j < argnums.size() && i == argnums[j]) {
      vjp_outs.push_back(vjps[i]);
      j++;
    }
  }
  return vjp_outs;
}

std::vector<array> Custom::jvp(
    const std::vector<array>& primals,
    const std::vector<array>& tangents,
    const std::vector<int>& argnums) {
  std::vector<array> all_tangents;
  for (int i = 0, j = 0; i < primals.size(); i++) {
    if (j < argnums.size() && i == argnums[j]) {
      all_tangents.emplace_back(tangents[j++]);
    } else {
      all_tangents.emplace_back(zeros_like(primals[i]));
    }
  }
  auto [_, jvps] = mlx::core::jvp(fallback_, primals, all_tangents);
  return jvps;
}

std::pair<std::vector<array>, std::vector<int>> Custom::vmap(
    const std::vector<array>& inputs,
    const std::vector<int>& axes) {
  auto outputs = mlx::core::vmap(fallback_, axes)(inputs);
  auto out_axes = std::vector<int>(outputs.size(), 0);
  return {outputs, out_axes};
}

array rms_norm(
    const array& x,
    const std::optional<array>& weight,
    float eps,
    StreamOrDevice s_ /* = {} */) {
  bool has_weight = weight.has_value();

  if (x.ndim() == 0) {
    std::ostringstream msg;
    msg << "[rms_norm] Input must have at least 1 dimension but got input with "
           "0 dimensions.";
    throw std::invalid_argument(msg.str());
  }
  if (has_weight) {
    if ((*weight).ndim() != 1) {
      std::ostringstream msg;
      msg << "[rms_norm] (*weight) must have 1 dimension but has "
          << (*weight).ndim() << " dimensions.";
      throw std::invalid_argument(msg.str());
    }
    if ((*weight).size() != x.shape(-1)) {
      std::ostringstream msg;
      msg << "[rms_norm] (*weight) must have the same size as the last dimension of"
             " x but has "
          << (*weight).size() << " elements.";
      throw std::invalid_argument(msg.str());
    }
  }

  auto out_type = (weight.has_value()) ? result_type(x, (*weight)) : x.dtype();
  if (!issubdtype(out_type, floating)) {
    std::ostringstream msg;
    msg << "[rms_norm] Received unsupported type " << out_type << ".";
    throw std::invalid_argument(msg.str());
  }

  auto s = to_stream(s_);
  auto fallback =
      [has_weight, eps, out_type, s](const std::vector<array>& inputs) {
        auto x = astype(inputs[0], float32, s);
        x = multiply(
            x,
            rsqrt(
                add(mean(square(x, s), -1, /* keepdims */ true, s),
                    array(eps, float32),
                    s),
                s),
            s);
        x = astype(x, out_type, s);

        if (has_weight) {
          x = multiply(x, inputs[1], s);
        }

        return std::vector<array>{x};
      };

  auto passed_weight =
      (has_weight) ? astype(*weight, out_type, s) : array(1, out_type);

  if (!RMSNorm::use_fallback(s)) {
    return array(
        x.shape(),
        out_type,
        std::make_shared<RMSNorm>(s, fallback, eps),
        {astype(x, out_type, s), passed_weight});
  }
  return fallback({x, passed_weight})[0];
}

std::vector<array> RMSNorm::vjp(
    const std::vector<array>& primals,
    const std::vector<array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<array>& outputs) {
  assert(primals.size() == 2);
  assert(outputs.size() == 1);
  assert(cotangents.size() == 1);

  auto s = stream();
  auto fallback = [eps = eps_, s](const std::vector<array>& inputs) {
    auto& x = inputs[0];
    auto& w = inputs[1];
    auto& g = inputs[2];

    std::vector<array> vjps;

    auto n = rsqrt(
        add(mean(square(x, s), /* axis= */ -1, /* keepdims= */ true, s),
            array(eps, x.dtype()),
            s),
        s);
    auto n3 = power(n, array(3, x.dtype()), s);

    // df/dx
    auto gw = multiply(g, w, s);
    auto t = mean(multiply(gw, x, s), /* axis= */ -1, /* keepdims= */ true, s);
    t = multiply(multiply(x, t, s), n3, s);
    vjps.push_back(subtract(multiply(gw, n, s), t, s));

    // df/dw
    std::vector<int> axes(g.ndim() - 1);
    std::iota(axes.begin(), axes.end(), 0);
    if (w.ndim() == 0) {
      vjps.push_back(zeros_like(w, s));
    } else {
      vjps.push_back(sum(
          multiply(g, multiply(x, n, s), s), axes, /* keepdims= */ false, s));
    }

    return vjps;
  };

  auto vjps = array::make_arrays(
      {primals[0].shape(), primals[1].shape()},
      {primals[0].dtype(), primals[1].dtype()},
      std::make_shared<RMSNormVJP>(s, fallback, eps_),
      {primals[0], primals[1], cotangents[0]});

  std::vector<array> returned_vjps;
  for (auto& arg : argnums) {
    returned_vjps.push_back(std::move(vjps[arg]));
  }

  return returned_vjps;
}

bool RMSNorm::is_equivalent(const Primitive& other) const {
  const RMSNorm& a_other = static_cast<const RMSNorm&>(other);
  return eps_ == a_other.eps_;
}

bool RMSNormVJP::is_equivalent(const Primitive& other) const {
  const RMSNormVJP& a_other = static_cast<const RMSNormVJP&>(other);
  return eps_ == a_other.eps_;
}

array layer_norm(
    const array& x,
    const std::optional<array>& weight,
    const std::optional<array>& bias,
    float eps,
    StreamOrDevice s_ /* = {} */) {
  bool has_weight = weight.has_value();
  bool has_bias = bias.has_value();

  if (x.ndim() == 0) {
    std::ostringstream msg;
    msg << "[layer_norm] Input must have at least 1 dimension but got input with "
           "0 dimensions.";
    throw std::invalid_argument(msg.str());
  }
  if (has_weight) {
    if ((*weight).ndim() != 1) {
      std::ostringstream msg;
      msg << "[layer_norm] weight must have 1 dimension but has "
          << (*weight).ndim() << " dimensions.";
      throw std::invalid_argument(msg.str());
    }
    if ((*weight).size() != x.shape(-1)) {
      std::ostringstream msg;
      msg << "[layer_norm] weight must have the same size as the last dimension of"
             " x but has "
          << (*weight).size() << " elements.";
      throw std::invalid_argument(msg.str());
    }
  }
  if (has_bias) {
    if ((*bias).ndim() != 1) {
      std::ostringstream msg;
      msg << "[layer_norm] bias must have 1 dimension but has "
          << (*bias).ndim() << " dimensions.";
      throw std::invalid_argument(msg.str());
    }
    if ((*bias).size() != x.shape(-1)) {
      std::ostringstream msg;
      msg << "[layer_norm] bias must have the same size as the last dimension of"
             " x but has "
          << (*bias).size() << " elements.";
      throw std::invalid_argument(msg.str());
    }
  }

  auto out_type = (has_weight)
      ? ((has_bias) ? result_type(x, *weight, *bias) : result_type(x, *weight))
      : x.dtype();
  if (!issubdtype(out_type, floating)) {
    std::ostringstream msg;
    msg << "[layer_norm] Received unsupported type " << out_type << ".";
    throw std::invalid_argument(msg.str());
  }

  auto s = to_stream(s_);
  auto fallback = [has_weight, has_bias, eps, out_type, s](
                      const std::vector<array>& inputs) {
    auto x = astype(inputs[0], float32, s);

    auto mu = mean(x, /* axis= */ -1, /* keepdims= */ true, s);
    auto xc = subtract(x, mu, s);
    auto v = mean(square(xc, s), /* axis= */ -1, /* keepdims= */ true, s);

    x = multiply(xc, rsqrt(add(v, array(eps, float32), s), s));
    x = astype(x, out_type, s);

    // If the LN is affine then transform x according to the weight and bias
    if (has_weight) {
      x = multiply(x, inputs[1], s);
    }
    if (has_bias) {
      x = add(x, inputs[2], s);
    }

    return std::vector<array>{x};
  };

  auto passed_weight =
      (has_weight) ? astype(*weight, out_type, s) : array(1, out_type);
  auto passed_bias =
      (has_bias) ? astype(*bias, out_type, s) : array(0, out_type);

  if (!LayerNorm::use_fallback(s)) {
    return array(
        x.shape(),
        out_type,
        std::make_shared<LayerNorm>(s, fallback, eps),
        {astype(x, out_type, s), passed_weight, passed_bias});
  }
  return fallback({x, passed_weight, passed_bias})[0];
}

std::vector<array> LayerNorm::vjp(
    const std::vector<array>& primals,
    const std::vector<array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<array>& outputs) {
  assert(primals.size() == 3);
  assert(outputs.size() == 1);
  assert(cotangents.size() == 1);

  auto s = stream();
  auto fallback = [eps = eps_, s](const std::vector<array>& inputs) {
    auto& x = inputs[0];
    auto& w = inputs[1];
    auto& b = inputs[2];
    auto& g = inputs[3];

    std::vector<array> vjps;

    auto norm = number_of_elements(x, {-1}, true, x.dtype(), s);
    auto sumx = sum(x, /* axis= */ -1, /* keepdims= */ true, s);
    auto sumx2 = sum(square(x, s), /* axis= */ -1, /* keepdims= */ true, s);
    auto mu = multiply(sumx, norm, s);
    auto mu2 = multiply(sumx2, norm, s);
    auto var = subtract(mu2, square(mu, s), s);
    auto n = rsqrt(add(var, array(eps, x.dtype()), s));
    auto n3 = power(n, array(3, x.dtype()), s);
    auto x_c = subtract(x, mu, s);

    // df/dx
    auto wg = multiply(w, g, s);
    auto sumwg =
        multiply(sum(wg, /* axis= */ -1, /* keepdims= */ true, s), norm, s);
    auto sumwgxc = multiply(
        sum(multiply(wg, x_c, s), /* axis= */ -1, /* keepdims= */ true, s),
        norm,
        s);
    auto t1 = multiply(multiply(x_c, sumwgxc, s), n3, s);
    auto t2 = multiply(subtract(wg, sumwg, s), n, s);
    vjps.push_back(subtract(t2, t1, s));

    // df/dw
    std::vector<int> axes(g.ndim() - 1);
    std::iota(axes.begin(), axes.end(), 0);
    if (w.ndim() == 0) {
      vjps.push_back(zeros_like(w, s));
    } else {
      vjps.push_back(sum(
          multiply(g, multiply(x_c, n, s), s), axes, /* keepdims= */ false, s));
    }

    // df/db
    if (b.ndim() == 0) {
      vjps.push_back(zeros_like(b, s));
    } else {
      vjps.push_back(sum(g, axes, /* keepdims= */ false, s));
    }

    return vjps;
  };

  auto vjps = array::make_arrays(
      {primals[0].shape(), primals[1].shape(), primals[2].shape()},
      {primals[0].dtype(), primals[1].dtype(), primals[2].dtype()},
      std::make_shared<LayerNormVJP>(s, fallback, eps_),
      {primals[0], primals[1], primals[2], cotangents[0]});

  std::vector<array> returned_vjps;
  for (auto& arg : argnums) {
    returned_vjps.push_back(std::move(vjps[arg]));
  }

  return returned_vjps;
}

bool LayerNorm::is_equivalent(const Primitive& other) const {
  const LayerNorm& a_other = static_cast<const LayerNorm&>(other);
  return eps_ == a_other.eps_;
}

bool LayerNormVJP::is_equivalent(const Primitive& other) const {
  const LayerNormVJP& a_other = static_cast<const LayerNormVJP&>(other);
  return eps_ == a_other.eps_;
}

array rope(
    std::vector<array> inputs,
    int dims,
    bool traditional,
    float base,
    float scale,
    bool forward,
    StreamOrDevice s) {
  auto& x = inputs[0];
  auto& offset = inputs[1];
  if (x.ndim() < 3) {
    std::ostringstream msg;
    msg << "[rope] Input must have at least 3 dimensions but got input with "
        << x.ndim() << " dimensions.";
    throw std::invalid_argument(msg.str());
  }
  if (!issubdtype(x.dtype(), floating)) {
    std::ostringstream msg;
    msg << "[rope] Input must be a floating type but got " << x.dtype() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (offset.ndim() > 1) {
    std::ostringstream msg;
    msg << "[rope] offset must have at most one dimension but has shape "
        << offset.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (offset.size() != 1 && offset.size() != x.shape(0)) {
    std::ostringstream msg;
    msg << "[rope] offset must be a scalar or vector with " << x.shape(0)
        << " elements but has shape " << offset.shape() << ".";
    throw std::invalid_argument(msg.str());
  }
  if (!issubdtype(offset.dtype(), integer)) {
    std::ostringstream msg;
    msg << "[rope] offset must be an integer but got type " << offset.dtype()
        << ".";
    throw std::invalid_argument(msg.str());
  }
  if (offset.dtype().size() != 4) {
    inputs[1] = astype(offset, int32, s);
  }
  if (dims <= 0) {
    std::ostringstream msg;
    msg << "[rope] dims must be positive but got " << dims << ".";
    throw std::invalid_argument(msg.str());
  }
  if (dims % 2 != 0) {
    std::ostringstream msg;
    msg << "[rope] dims must be even but got " << dims << ".";
    throw std::invalid_argument(msg.str());
  }
  if (dims > x.shape(-1)) {
    std::ostringstream msg;
    msg << "[rope] dims must not exceed the input's last dimension ("
        << x.shape(-1) << ") but got " << dims << ".";
    throw std::invalid_argument(msg.str());
  }

  if (inputs.size() == 3 &&
      (inputs[2].ndim() != 1 || inputs[2].shape(0) != dims / 2)) {
    std::ostringstream msg;
    msg << "[rope] freqs must be one dimensional with size " << dims / 2
        << " but got shape " << inputs[2].shape() << ".";
    throw std::invalid_argument(msg.str());
  }

  auto fallback = [dims, traditional, base, scale, forward, s](
                      std::vector<array> inputs) {
    auto x = inputs[0];
    auto shape = x.shape();
    if (x.ndim() == 3) {
      x = expand_dims(x, 1, s);
    } else if (x.ndim() > 4) {
      x = flatten(x, 1, 1 + (x.ndim() - 4), s);
    }

    auto B = x.shape(0);
    auto N = x.shape(1);
    auto T = x.shape(2);
    auto t = x.dtype();
    // Compute sines and cosines
    auto half_dims = dims / 2;
    auto offset = inputs[1];
    if (offset.size() > 1) {
      offset = expand_dims(offset, {-1, -2}, s);
    }
    auto positions = multiply(
        add(arange(x.shape(2), float32, s), offset, s),
        array(scale, float32),
        s);

    auto default_inv_freqs = [&s, base, half_dims]() {
      return exp(
          multiply(
              arange(0, -half_dims, -1, float32, s),
              array(std::log(base) / half_dims, float32),
              s),
          s);
    };

    auto inv_freqs =
        inputs.size() == 3 ? reciprocal(inputs[2], s) : default_inv_freqs();
    auto theta = multiply(expand_dims(positions, -1, s), inv_freqs, s);
    auto coss = astype(cos(theta, s), t, s);
    auto sins = astype(sin(theta, s), t, s);

    auto apply_rope = [forward, s](
                          const array& x1,
                          const array& x2,
                          const array& coss,
                          const array& sins) {
      std::vector<array> outs;
      if (forward) {
        outs.push_back(
            subtract(multiply(x1, coss, s), multiply(x2, sins, s), s));
        outs.push_back(add(multiply(x1, sins, s), multiply(x2, coss, s), s));
      } else {
        outs.push_back(add(multiply(x2, sins, s), multiply(x1, coss, s), s));
        outs.push_back(
            subtract(multiply(x2, coss, s), multiply(x1, sins, s), s));
      }
      return outs;
    };

    if (traditional) {
      auto x1 = slice(x, {0, 0, 0, 0}, {B, N, T, dims}, {1, 1, 1, 2}, s);
      auto x2 = slice(x, {0, 0, 0, 1}, {B, N, T, dims}, {1, 1, 1, 2}, s);
      auto outs = apply_rope(x1, x2, coss, sins);
      for (auto& o : outs) {
        o = expand_dims(o, -1, s);
      }
      auto out = reshape(concatenate(outs, -1, s), {B, N, T, dims}, s);
      if (dims < x.shape(-1)) {
        out =
            concatenate({out, slice(x, {0, 0, 0, dims}, x.shape(), s)}, -1, s);
      }
      return std::vector<array>{reshape(out, shape, s)};
    } else {
      auto out_s = x.shape();
      out_s.back() = half_dims;
      auto x1 = slice(x, {0, 0, 0, 0}, out_s, s);
      out_s.back() = dims;
      auto x2 = slice(x, {0, 0, 0, half_dims}, out_s, s);

      auto outs = apply_rope(x1, x2, coss, sins);
      if (dims < x.shape(-1)) {
        outs.push_back(slice(x, {0, 0, 0, dims}, x.shape(), s));
      }
      return std::vector<array>{reshape(concatenate(outs, -1, s), shape, s)};
    }
  };
  auto stream = to_stream(s);
  if (!RoPE::use_fallback(stream)) {
    return array(
        x.shape(),
        x.dtype(),
        std::make_shared<RoPE>(
            stream, fallback, dims, traditional, base, scale, forward),
        std::move(inputs));
  }
  return fallback(std::move(inputs))[0];
}

array rope(
    const array& x,
    int dims,
    bool traditional,
    std::optional<float> base,
    float scale,
    const array& offset,
    const std::optional<array>& freqs /* = std::nullopt */,
    StreamOrDevice s /* = {} */) {
  std::vector<array> inputs = {x, offset};
  if (freqs) {
    inputs.push_back(astype(*freqs, float32, s));
    if (base) {
      throw std::invalid_argument(
          "[rope] Only one of base or freqs can have a value.");
    }
  } else if (!base) {
    throw std::invalid_argument("[rope] Neither base nor freqs has a value.");
  }
  return rope(
      std::move(inputs),
      dims,
      traditional,
      base.has_value() ? *base : 1.0,
      scale,
      true,
      s);
}

array rope(
    const array& x,
    int dims,
    bool traditional,
    std::optional<float> base,
    float scale,
    int offset,
    const std::optional<array>& freqs /* = std::nullopt */,
    StreamOrDevice s /* = {} */) {
  return rope(
      x, dims, traditional, base, scale, array(offset, int32), freqs, s);
}

std::vector<array> RoPE::vjp(
    const std::vector<array>& primals,
    const std::vector<array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<array>& outputs) {
  auto s = stream();
  auto fallback = [dims = dims_,
                   traditional = traditional_,
                   base = base_,
                   scale = scale_,
                   forward = forward_,
                   s](std::vector<array> inputs) {
    return std::vector<array>{
        rope(std::move(inputs), dims, traditional, base, scale, !forward, s)};
  };
  if (argnums.size() > 1 || argnums[0] != 0) {
    throw std::invalid_argument(
        "[RoPE::vjp] vjp for offset or frequencies not supported");
  }
  auto inputs = std::vector<array>{cotangents[0], primals[1]};
  if (primals.size() == 3) {
    inputs.push_back(primals[2]);
  }
  return {array(
      cotangents[0].shape(),
      cotangents[0].dtype(),
      std::make_shared<RoPE>(
          s, fallback, dims_, traditional_, base_, scale_, !forward_),
      std::move(inputs))};
}

bool RoPE::is_equivalent(const Primitive& other) const {
  const RoPE& a_other = static_cast<const RoPE&>(other);
  return (
      dims_ == a_other.dims_ && base_ == a_other.base_ &&
      scale_ == a_other.scale_ && traditional_ == a_other.traditional_ &&
      forward_ == a_other.forward_);
}

/** Computes: O = softmax(Q @ K.T) @ V **/
array scaled_dot_product_attention(
    const array& queries,
    const array& keys,
    const array& values,
    const float scale,
    const std::string& mask_mode /* = "" */,
    std::optional<array> mask_arr /* = {} */,
    const std::optional<array>& sinks /* = {} */,
    StreamOrDevice s /* = {}*/) {
  for (const auto& tensor : {queries, keys, values}) {
    if (tensor.ndim() != 4) {
      std::ostringstream msg;
      msg << "[scaled_dot_product_attention] input with shape "
          << tensor.shape() << " expected to be rank 4";
      throw std::invalid_argument(msg.str());
    }
  }
  // Check valid mask
  if (mask_mode != "" && mask_mode != "causal" && mask_mode != "array") {
    std::ostringstream msg;
    msg << "[scaled_dot_product_attention] Invalid mask_mode " << mask_mode
        << ". mask_mode must be 'causal', 'array' or ''.";
    throw std::invalid_argument(msg.str());
  }

  bool do_causal = false;
  bool has_mask = false;
  bool has_arr_mask = false;
  bool has_bool_mask = false;

  if (mask_mode == "causal") {
    has_mask = true;
    do_causal = true;

    if (mask_arr) {
      std::ostringstream msg;
      msg << "[scaled_dot_product_attention] Invalid mask_arr for mask_mode "
          << "'casusal'. No array mask should be passed.";
      throw std::invalid_argument(msg.str());
    }
  } else if (mask_arr) {
    has_mask = true;
    has_arr_mask = true;
    has_bool_mask = mask_arr->dtype() == bool_;
  }

  if (has_arr_mask && mask_arr->ndim() > 4) {
    std::ostringstream msg;
    msg << "[scaled_dot_product_attention] the mask with shape "
        << mask_arr->shape() << " expected to have at most rank 4.";
    throw std::invalid_argument(msg.str());
  }

  const size_t batch_dim = queries.shape(0);
  for (const auto& tensor : {keys, values}) {
    if (tensor.shape(0) != batch_dim) {
      std::ostringstream msg;
      msg << "[scaled_dot_product_attention] mismatching batch dimension for input with shape "
          << tensor.shape() << ".";
      throw std::invalid_argument(msg.str());
    }
  }

  // Q, K must have matching last dims (d_k aka 'head_dim');
  if (queries.shape(-1) != keys.shape(-1)) {
    std::ostringstream msg;
    msg << "[scaled_dot_product_attention] query, keys expected to have matching last dimension; found query shape "
        << queries.shape() << " for keys shape " << keys.shape() << ".";
    throw std::invalid_argument(msg.str());
  }

  // K, V must have matching number of heads (n_kv_heads);
  auto n_q_heads = queries.shape(-3);
  auto n_kv_heads = keys.shape(-3);

  if (keys.shape(-3) != values.shape(-3)) {
    std::ostringstream msg;
    msg << "[scaled_dot_product_attention] keys, values expected to have matching n_kv_heads; found keys with n_heads "
        << keys.shape(-3) << " for values with n_heads " << values.shape(-3)
        << ".";
    throw std::invalid_argument(msg.str());
  }

  // n_heads % n_kv_heads == 0; n_heads >= 1, n_kv_heads >= 1.
  if (n_q_heads % n_kv_heads != 0) {
    std::ostringstream msg;
    msg << "[scaled_dot_product_attention] n_heads must be a multiple of n_kv_heads, found n_heads "
        << n_q_heads << " for n_kv_heads " << n_kv_heads << ".";
    throw std::invalid_argument(msg.str());
  }

  auto final_type = result_type(queries, keys, values);
  if (!issubdtype(final_type, floating)) {
    std::ostringstream msg;
    msg << "[scaled_dot_product_attention] Received unsupported type "
        << final_type << ".";
    throw std::invalid_argument(msg.str());
  }
  bool has_sinks = sinks.has_value();

  auto q = astype(queries, final_type, s);
  auto k = astype(keys, final_type, s);
  auto v = astype(values, final_type, s);

  auto fallback = [scale,
                   n_q_heads,
                   n_kv_heads,
                   do_causal,
                   has_sinks,
                   has_arr_mask,
                   s](const std::vector<array>& inputs) {
    auto q = multiply(array(scale, inputs[0].dtype()), inputs[0], s);
    int n_repeats = n_q_heads / n_kv_heads;
    auto k = inputs[1];
    auto v = inputs[2];
    if (n_repeats > 1) {
      q = unflatten(q, 1, {n_kv_heads, n_repeats}, s);
      k = expand_dims(k, 2, s);
      v = expand_dims(v, 2, s);
    }
    auto scores = matmul(q, swapaxes(k, -1, -2, s), s);
    if (has_arr_mask || do_causal) {
      // Mask must be broadcast-compatible with [B, n_q_heads, L_q, L_kv]
      auto make_or_fetch_mask = [&]() {
        if (do_causal) {
          int kL = k.shape(-2);
          int qL = q.shape(-2);
          int offset = kL - qL;
          auto q_idx = arange(offset, qL + offset, s);
          auto k_idx = arange(0, kL, s);
          q_idx = expand_dims(q_idx, 1, s);
          k_idx = expand_dims(k_idx, 0, s);
          return greater_equal(q_idx, k_idx, s);
        }
        return inputs[3];
      };
      auto mask = make_or_fetch_mask();

      if (n_repeats > 1 && mask.ndim() >= 3) {
        if (mask.shape(-3) == 1) {
          mask = expand_dims(mask, -3, s);
        } else {
          mask = unflatten(mask, -3, {n_kv_heads, n_repeats}, s);
        }
      }
      if (mask.dtype() == bool_) {
        scores = where(
            mask, scores, array(finfo(scores.dtype()).min, scores.dtype()), s);
      } else {
        scores = add(scores, mask, s);
      }
    }
    if (has_sinks) {
      auto sinks = inputs.back();
      // scores has shape B N_q N_k L_q L_k
      sinks = expand_dims(sinks, {0, 2, 3}, s);
      if (scores.ndim() == 5) {
        sinks = unflatten(sinks, 1, {n_kv_heads, n_repeats}, s);
      }
      auto bsx_shape = scores.shape();
      bsx_shape.back() = 1;
      scores = concatenate({broadcast_to(sinks, bsx_shape, s), scores}, -1, s);
    }
    scores = softmax(scores, std::vector<int>{-1}, true, s);
    if (has_sinks) {
      // Slice off scores
      auto start = Shape(scores.ndim(), 0);
      start.back() = 1;
      auto stop = scores.shape();
      scores = slice(scores, std::move(start), std::move(stop), s);
    }
    auto out = matmul(scores, v, s);
    if (n_repeats > 1) {
      out = flatten(out, 1, 2, s);
    }
    return std::vector<array>{out};
  };

  auto stream = to_stream(s);
  std::vector<array> inputs = {q, k, v};
  if (has_arr_mask) {
    // Check type
    has_bool_mask = mask_arr->dtype() == bool_;
    if (promote_types(mask_arr->dtype(), final_type) != final_type) {
      std::ostringstream msg;
      msg << "[scaled_dot_product_attention] Mask type must promote to output type "
          << final_type << ".";
      throw std::invalid_argument(msg.str());
    } else if (!has_bool_mask) {
      mask_arr = astype(*mask_arr, final_type, stream);
    }
    // Broadcast mask
    auto mask_shape = queries.shape();
    mask_shape.back() = keys.shape(-2);
    inputs.push_back(broadcast_to(*mask_arr, mask_shape, stream));
  }
  if (has_sinks) {
    if (promote_types(sinks->dtype(), final_type) != final_type) {
      std::ostringstream msg;
      msg << "[scaled_dot_product_attention] Type of sinks must promote to output type "
          << final_type << ".";
      throw std::invalid_argument(msg.str());
    }
    if (sinks->ndim() != 1 || sinks->shape(0) != n_q_heads) {
      std::ostringstream msg;
      msg << "[scaled_dot_product_attention] Received invalid shape for sinks "
          << sinks->shape() << ".";
      throw std::invalid_argument(msg.str());
    }
    inputs.push_back(astype(*sinks, final_type, stream));
  }

  bool is_training = detail::in_grad_tracing();
  bool has_fast_vjp = !ScaledDotProductAttentionVJP::use_fallback(q, stream);
  bool output_logsumexp = is_training && has_fast_vjp;
  if (!ScaledDotProductAttention::use_fallback(
          q,
          k,
          v,
          has_mask,
          has_arr_mask,
          do_causal,
          is_training,
          output_logsumexp,
          stream)) {
    if (has_bool_mask && !ScaledDotProductAttention::supports_bool_mask()) {
      // Convert bool mask to additive mask.
      float inf = std::numeric_limits<float>::infinity();
      array& mask = inputs[3];
      mask = where(
          mask,
          full_like(mask, 0, final_type, s),
          full_like(mask, -inf, final_type, s));
    }
    Shape out_shape{q.shape(0), q.shape(1), q.shape(2), v.shape(-1)};
    auto primitive = std::make_shared<ScaledDotProductAttention>(
        stream, fallback, scale, do_causal, has_sinks, output_logsumexp);
    if (output_logsumexp) {
      return array::make_arrays(
          {std::move(out_shape), Shape{q.shape(0), q.shape(1), q.shape(2), 1}},
          {final_type, float32},
          primitive,
          std::move(inputs))[0];
    } else {
      return array(
          std::move(out_shape), final_type, primitive, std::move(inputs));
    }
  }
  return fallback(std::move(inputs))[0];
}

array factorized_scaled_dot_product_attention(
    const array& queries0,
    const array& keys0,
    const array& values,
    const array& queries1,
    const array& keys1,
    const float scale0,
    const float scale1,
    const std::string& mask_mode /* = "" */,
    std::optional<array> mask_arr /* = {} */,
    StreamOrDevice s /* = {}*/) {
  constexpr auto op = "[factorized_scaled_dot_product_attention]";
  for (const auto& tensor : {queries0, keys0, values, queries1, keys1}) {
    if (tensor.ndim() != 4) {
      std::ostringstream msg;
      msg << op << " input with shape " << tensor.shape()
          << " expected to be rank 4";
      throw std::invalid_argument(msg.str());
    }
  }

  if (mask_mode != "" && mask_mode != "causal" && mask_mode != "array") {
    std::ostringstream msg;
    msg << op << " invalid mask_mode " << mask_mode
        << ". mask_mode must be 'causal', 'array' or ''.";
    throw std::invalid_argument(msg.str());
  }
  const bool do_causal = mask_mode == "causal";
  const bool has_arr_mask = mask_arr.has_value();
  if (do_causal && has_arr_mask) {
    throw std::invalid_argument(
        std::string(op) +
        " mask_arr must be absent when mask_mode is 'causal'.");
  }
  if (mask_mode == "array" && !has_arr_mask) {
    throw std::invalid_argument(
        std::string(op) + " mask_mode 'array' requires a mask_arr.");
  }
  if (has_arr_mask && mask_arr->ndim() > 4) {
    std::ostringstream msg;
    msg << op << " mask with shape " << mask_arr->shape()
        << " expected to have at most rank 4";
    throw std::invalid_argument(msg.str());
  }

  const auto batch = queries0.shape(0);
  for (const auto& tensor : {keys0, values, queries1, keys1}) {
    if (tensor.shape(0) != batch) {
      std::ostringstream msg;
      msg << op << " mismatching batch dimension for input with shape "
          << tensor.shape();
      throw std::invalid_argument(msg.str());
    }
  }

  const auto n_q_heads = queries0.shape(-3);
  const auto query_length = queries0.shape(-2);
  const auto key_length = keys0.shape(-2);
  if (query_length == 0 || key_length == 0) {
    std::ostringstream msg;
    msg << op << " query and key sequence lengths must be positive; got "
        << query_length << " and " << key_length;
    throw std::invalid_argument(msg.str());
  }
  if (queries1.shape(-3) != n_q_heads || queries1.shape(-2) != query_length) {
    std::ostringstream msg;
    msg << op << " q0 and q1 must match in head and sequence dimensions; got "
        << queries0.shape() << " and " << queries1.shape();
    throw std::invalid_argument(msg.str());
  }
  if (keys1.shape(-2) != key_length || values.shape(-2) != key_length) {
    std::ostringstream msg;
    msg << op << " k0, k1 and v must have the same sequence length; got "
        << keys0.shape() << ", " << keys1.shape() << " and " << values.shape();
    throw std::invalid_argument(msg.str());
  }
  if (queries0.shape(-1) != keys0.shape(-1) ||
      queries1.shape(-1) != keys1.shape(-1)) {
    std::ostringstream msg;
    msg << op << " each query source must match its key feature dimension; got "
        << queries0.shape() << ", " << keys0.shape() << ", " << queries1.shape()
        << " and " << keys1.shape();
    throw std::invalid_argument(msg.str());
  }
  if (queries0.shape(-1) == 0 || queries1.shape(-1) == 0 ||
      values.shape(-1) == 0) {
    std::ostringstream msg;
    msg << op << " query, key and value feature dimensions must be positive; "
        << "got " << queries0.shape() << ", " << keys0.shape() << ", "
        << values.shape() << ", " << queries1.shape() << " and "
        << keys1.shape();
    throw std::invalid_argument(msg.str());
  }

  const auto n_kv_heads0 = keys0.shape(-3);
  const auto n_kv_heads1 = keys1.shape(-3);
  if (n_q_heads == 0 || n_kv_heads0 == 0 || n_kv_heads1 == 0) {
    std::ostringstream msg;
    msg << op << " query and key head counts must be positive; got "
        << n_q_heads << ", " << n_kv_heads0 << " and " << n_kv_heads1;
    throw std::invalid_argument(msg.str());
  }
  if (values.shape(-3) != n_kv_heads0) {
    std::ostringstream msg;
    msg << op << " k0 and v must have the same number of heads; got "
        << keys0.shape() << " and " << values.shape();
    throw std::invalid_argument(msg.str());
  }
  if (n_q_heads % n_kv_heads0 != 0 || n_q_heads % n_kv_heads1 != 0) {
    std::ostringstream msg;
    msg << op << " query heads must be divisible by both key head counts; got "
        << n_q_heads << ", " << n_kv_heads0 << " and " << n_kv_heads1;
    throw std::invalid_argument(msg.str());
  }

  auto final_type =
      result_type(std::vector<array>{queries0, keys0, values, queries1, keys1});
  if (!issubdtype(final_type, floating)) {
    std::ostringstream msg;
    msg << op << " received unsupported type " << final_type;
    throw std::invalid_argument(msg.str());
  }

  auto stream = to_stream(s);
  auto q0 = astype(queries0, final_type, stream);
  auto k0 = astype(keys0, final_type, stream);
  auto v = astype(values, final_type, stream);
  auto q1 = astype(queries1, final_type, stream);
  auto k1 = astype(keys1, final_type, stream);

  auto fallback = [scale0,
                   scale1,
                   n_q_heads,
                   n_kv_heads0,
                   n_kv_heads1,
                   do_causal,
                   has_arr_mask,
                   s = stream](const std::vector<array>& inputs) {
    auto source_scores =
        [n_q_heads, s](
            const array& query, const array& key, float scale, int n_kv_heads) {
          auto q = multiply(array(scale, query.dtype()), query, s);
          auto k = key;
          int n_repeats = n_q_heads / n_kv_heads;
          if (n_repeats > 1) {
            q = unflatten(q, 1, {n_kv_heads, n_repeats}, s);
            k = expand_dims(k, 2, s);
          }
          auto scores = matmul(q, swapaxes(k, -1, -2, s), s);
          if (n_repeats > 1) {
            scores = flatten(scores, 1, 2, s);
          }
          return scores;
        };

    auto scores0 = source_scores(inputs[0], inputs[1], scale0, n_kv_heads0);
    auto scores1 = source_scores(inputs[3], inputs[4], scale1, n_kv_heads1);
    auto scores = add(scores0, scores1, s);

    if (has_arr_mask || do_causal) {
      array mask = [&]() {
        if (!do_causal) {
          return inputs[5];
        }
        int key_length = inputs[1].shape(-2);
        int query_length = inputs[0].shape(-2);
        int offset = key_length - query_length;
        auto q_idx =
            expand_dims(arange(offset, query_length + offset, s), 1, s);
        auto k_idx = expand_dims(arange(0, key_length, s), 0, s);
        return greater_equal(q_idx, k_idx, s);
      }();
      if (mask.dtype() == bool_) {
        scores = where(
            mask, scores, array(finfo(scores.dtype()).min, scores.dtype()), s);
      } else {
        scores = add(scores, mask, s);
      }
    }

    scores = softmax(scores, std::vector<int>{-1}, true, s);
    int n_repeats = n_q_heads / n_kv_heads0;
    auto values = inputs[2];
    if (n_repeats > 1) {
      scores = unflatten(scores, 1, {n_kv_heads0, n_repeats}, s);
      values = expand_dims(values, 2, s);
    }
    auto out = matmul(scores, values, s);
    if (n_repeats > 1) {
      out = flatten(out, 1, 2, s);
    }
    return std::vector<array>{out};
  };

  std::vector<array> inputs = {q0, k0, v, q1, k1};
  if (has_arr_mask) {
    if (promote_types(mask_arr->dtype(), final_type) != final_type) {
      std::ostringstream msg;
      msg << op << " mask type must promote to output type " << final_type;
      throw std::invalid_argument(msg.str());
    }
    if (mask_arr->dtype() != bool_) {
      mask_arr = astype(*mask_arr, final_type, stream);
    }
    auto mask_shape = queries0.shape();
    mask_shape.back() = keys0.shape(-2);
    inputs.push_back(broadcast_to(*mask_arr, mask_shape, stream));
  }

  const bool is_training = detail::in_grad_tracing();
  if (!FactorizedScaledDotProductAttention::use_fallback(
          q0, k0, v, q1, k1, has_arr_mask, do_causal, is_training, stream)) {
    Shape out_shape{q0.shape(0), q0.shape(1), q0.shape(2), v.shape(-1)};
    auto primitive = std::make_shared<FactorizedScaledDotProductAttention>(
        stream, fallback, scale0, scale1, do_causal, has_arr_mask);
    return array(
        std::move(out_shape), final_type, primitive, std::move(inputs));
  }
  return fallback(std::move(inputs))[0];
}

array segmented_scaled_dot_product_attention(
    const array& queries,
    const array& keys0,
    const array& values0,
    const array& keys1,
    const array& values1,
    const float scale,
    StreamOrDevice s_ /* = {} */) {
  constexpr auto op = "[segmented_scaled_dot_product_attention]";
  for (const auto& tensor : {queries, keys0, values0, keys1, values1}) {
    if (tensor.ndim() != 4) {
      std::ostringstream msg;
      msg << op << " input with shape " << tensor.shape()
          << " expected to be rank 4";
      throw std::invalid_argument(msg.str());
    }
  }

  const auto batch = queries.shape(0);
  for (const auto& tensor : {keys0, values0, keys1, values1}) {
    if (tensor.shape(0) != batch) {
      std::ostringstream msg;
      msg << op << " mismatching batch dimension for input with shape "
          << tensor.shape();
      throw std::invalid_argument(msg.str());
    }
  }

  const auto n_q_heads = queries.shape(-3);
  const auto query_length = queries.shape(-2);
  const auto query_dim = queries.shape(-1);
  if (n_q_heads == 0 || query_length == 0 || query_dim == 0) {
    std::ostringstream msg;
    msg << op << " query head, sequence and feature dimensions must be "
        << "positive; got " << queries.shape();
    throw std::invalid_argument(msg.str());
  }

  auto validate_bank =
      [&](const array& keys, const array& values, const char* bank) {
        const auto n_kv_heads = keys.shape(-3);
        const auto key_length = keys.shape(-2);
        if (n_kv_heads == 0 || key_length == 0 || keys.shape(-1) == 0 ||
            values.shape(-1) == 0) {
          std::ostringstream msg;
          msg << op << " " << bank
              << " key/value head, sequence and feature dimensions must be "
              << "positive; got " << keys.shape() << " and " << values.shape();
          throw std::invalid_argument(msg.str());
        }
        if (keys.shape(-3) != values.shape(-3) ||
            keys.shape(-2) != values.shape(-2)) {
          std::ostringstream msg;
          msg << op << " " << bank
              << " keys and values must match in head and sequence dimensions; "
              << "got " << keys.shape() << " and " << values.shape();
          throw std::invalid_argument(msg.str());
        }
        if (query_dim != keys.shape(-1)) {
          std::ostringstream msg;
          msg << op << " query and " << bank
              << " keys must have the same feature dimension; got "
              << queries.shape() << " and " << keys.shape();
          throw std::invalid_argument(msg.str());
        }
        if (n_q_heads % n_kv_heads != 0) {
          std::ostringstream msg;
          msg << op << " query heads must be divisible by " << bank
              << " key/value heads; got " << n_q_heads << " and " << n_kv_heads;
          throw std::invalid_argument(msg.str());
        }
      };
  validate_bank(keys0, values0, "bank 0");
  validate_bank(keys1, values1, "bank 1");
  if (values0.shape(-1) != values1.shape(-1)) {
    std::ostringstream msg;
    msg << op << " both value banks must have the same feature dimension; got "
        << values0.shape() << " and " << values1.shape();
    throw std::invalid_argument(msg.str());
  }

  auto final_type =
      result_type(std::vector<array>{queries, keys0, values0, keys1, values1});
  if (!issubdtype(final_type, floating)) {
    std::ostringstream msg;
    msg << op << " received unsupported type " << final_type;
    throw std::invalid_argument(msg.str());
  }

  auto s = to_stream(s_);
  auto q = astype(queries, final_type, s);
  auto k0 = astype(keys0, final_type, s);
  auto v0 = astype(values0, final_type, s);
  auto k1 = astype(keys1, final_type, s);
  auto v1 = astype(values1, final_type, s);

  auto fallback = [scale, n_q_heads, final_type, s](
                      const std::vector<array>& inputs) {
    // Normalize each bank independently, then combine the two normalized
    // numerators with their exact partition functions. This is algebraically
    // identical to concatenating the banks before softmax, but never constructs
    // concatenated K or V arrays. Scores are float32 for precise softmax.
    auto bank_attention =
        [scale, n_q_heads, s](
            const array& query, const array& keys, const array& values) {
          const int n_kv_heads = keys.shape(-3);
          const int n_repeats = n_q_heads / n_kv_heads;
          auto q_bank = multiply(array(scale, query.dtype()), query, s);
          auto k_bank = keys;
          auto v_bank = values;
          if (n_repeats > 1) {
            q_bank = unflatten(q_bank, 1, {n_kv_heads, n_repeats}, s);
            k_bank = expand_dims(k_bank, 2, s);
            v_bank = expand_dims(v_bank, 2, s);
          }

          auto scores = matmul(q_bank, swapaxes(k_bank, -1, -2, s), s);
          scores = astype(scores, float32, s);
          auto log_partition = logsumexp(scores, -1, true, s);
          auto probabilities = exp(subtract(scores, log_partition, s), s);
          auto output = matmul(probabilities, astype(v_bank, float32, s), s);

          if (n_repeats > 1) {
            output = flatten(output, 1, 2, s);
            log_partition = flatten(log_partition, 1, 2, s);
          }
          return std::pair<array, array>{output, log_partition};
        };

    auto [output0, log_partition0] =
        bank_attention(inputs[0], inputs[1], inputs[2]);
    auto [output1, log_partition1] =
        bank_attention(inputs[0], inputs[3], inputs[4]);
    auto log_partition = logaddexp(log_partition0, log_partition1, s);
    auto weight0 = exp(subtract(log_partition0, log_partition, s), s);
    auto weight1 = exp(subtract(log_partition1, log_partition, s), s);
    auto output =
        add(multiply(weight0, output0, s), multiply(weight1, output1, s), s);
    return std::vector<array>{astype(output, final_type, s)};
  };

  std::vector<array> inputs = {q, k0, v0, k1, v1};
  const bool is_training = detail::in_grad_tracing();
  // The bounded-memory Metal kernel specializes batch, head, query/noise
  // length, feature, scale, and context-bound geometry. Shapeless compiled
  // graphs are reused for any dimensions with the same rank and dtype, so
  // tracing that primitive would allow unsupported runtime geometry to reuse
  // its hard-coded dispatch. Trace the shape-generic composite instead.
  const bool is_dynamic = detail::in_dynamic_tracing();
  if (!is_dynamic &&
      !SegmentedScaledDotProductAttention::use_fallback(
          q, k0, v0, k1, v1, scale, is_training, s)) {
    Shape out_shape{q.shape(0), q.shape(1), q.shape(2), v0.shape(-1)};
    auto primitive = std::make_shared<SegmentedScaledDotProductAttention>(
        s, fallback, scale);
    return array(
        std::move(out_shape), final_type, primitive, std::move(inputs));
  }
  return fallback(std::move(inputs))[0];
}

std::vector<array> ScaledDotProductAttention::vjp(
    const std::vector<array>& primals,
    const std::vector<array>& cotangents,
    const std::vector<int>& argnums,
    const std::vector<array>& outputs) {
  assert(primals.size() >= 3);
  assert(cotangents.size() == outputs.size());

  auto s = stream();
  if (ScaledDotProductAttentionVJP::use_fallback(primals[0], s)) {
    assert(outputs.size() == 1);
    return Custom::vjp(primals, cotangents, argnums, outputs);
  }

  auto fallback = [sdpa = fallback_, s](const std::vector<array>& inputs) {
    std::vector<array> primals(inputs.begin(), std::prev(inputs.end()));
    auto [_, vjps] = mlx::core::vjp(sdpa, primals, {inputs.back()});
    return vjps;
  };

  std::vector<Shape> shapes;
  std::vector<Dtype> dtypes;
  for (int i = 0; i < /* outputs size */ 3; ++i) {
    shapes.push_back(primals[i].shape());
    dtypes.push_back(primals[i].dtype());
  }
  auto primitive = std::make_shared<ScaledDotProductAttentionVJP>(
      s, fallback, scale_, do_causal_, has_sinks_);
  std::vector<array> inputs = primals;
  inputs.push_back(outputs[0]);
  inputs.push_back(outputs[1]);
  inputs.push_back(cotangents[0]);
  auto vjps = array::make_arrays(std::move(shapes), dtypes, primitive, inputs);

  std::vector<array> returned_vjps;
  for (int arg : argnums) {
    if (arg >= 3) {
      throw std::invalid_argument(
          "[scale_dot_product_attention] Does not support VJP with respect "
          " to mask or attention sinks.");
    }
    returned_vjps.push_back(std::move(vjps[arg]));
  }
  return returned_vjps;
}

bool ScaledDotProductAttention::is_equivalent(const Primitive& other) const {
  const ScaledDotProductAttention& a_other =
      static_cast<const ScaledDotProductAttention&>(other);
  return scale_ == a_other.scale_ && do_causal_ == a_other.do_causal_ &&
      has_sinks_ == a_other.has_sinks_ &&
      output_logsumexp_ == a_other.output_logsumexp_;
}

bool FactorizedScaledDotProductAttention::is_equivalent(
    const Primitive& other) const {
  const FactorizedScaledDotProductAttention& a_other =
      static_cast<const FactorizedScaledDotProductAttention&>(other);
  return scale0_ == a_other.scale0_ && scale1_ == a_other.scale1_ &&
      do_causal_ == a_other.do_causal_ &&
      has_arr_mask_ == a_other.has_arr_mask_;
}

bool SegmentedScaledDotProductAttention::is_equivalent(
    const Primitive& other) const {
  const SegmentedScaledDotProductAttention& a_other =
      static_cast<const SegmentedScaledDotProductAttention&>(other);
  return scale_ == a_other.scale_;
}

bool ScaledDotProductAttentionVJP::is_equivalent(const Primitive& other) const {
  const ScaledDotProductAttentionVJP& a_other =
      static_cast<const ScaledDotProductAttentionVJP&>(other);
  return scale_ == a_other.scale_ && do_causal_ == a_other.do_causal_ &&
      has_sinks_ == a_other.has_sinks_;
}

bool Quantize::is_equivalent(const Primitive& other) const {
  const Quantize& p_other = static_cast<const Quantize&>(other);
  return (
      p_other.group_size_ == group_size_ && p_other.bits_ == bits_ &&
      p_other.mode_ == mode_ && p_other.dequantize_ == dequantize_);
}

std::vector<Shape> Quantize::output_shapes(const std::vector<array>& inputs) {
  auto& w = inputs[0];
  if (dequantize_) {
    auto out_size = w.shape(-1) * 32 / bits_;
    auto out_shape = w.shape();
    out_shape.back() = out_size;
    return {std::move(out_shape)};
  } else {
    auto wq_shape = w.shape();
    wq_shape.back() = w.shape(-1) * bits_ / 32;
    auto sshape = w.shape();
    sshape.back() = w.shape(-1) / group_size_;
    if (inputs.size() == 2) {
      return {std::move(wq_shape), std::move(sshape)};
    } else {
      auto bshape = sshape;
      return {std::move(wq_shape), std::move(sshape), std::move(bshape)};
    }
  }
}

bool ConvertFP8::is_equivalent(const Primitive& other) const {
  const ConvertFP8& a_other = static_cast<const ConvertFP8&>(other);
  return to_fp8_ == a_other.to_fp8_;
}

} // namespace mlx::core::fast
