// Copyright © 2026 Apple Inc.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"

#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_factorized_attention.h"

#define instantiate_factorized_attn(tname, dtype, mname, mtype)             \
  instantiate_kernel(                                                       \
      "steel_factorized_attention_" #tname                                 \
      "_bq32_bk16_bd0128_bd164_bdv128_wm4_wn1_mask" #mname,               \
      factorized_attention,                                                 \
      dtype, 32, 16, 128, 64, 128, 4, 1, mtype, float)

#define instantiate_factorized_attn_masks(tname, dtype) \
  instantiate_factorized_attn(tname, dtype, tname, dtype) \
  instantiate_factorized_attn(tname, dtype, bool_, bool)

instantiate_factorized_attn_masks(float16, half);
instantiate_factorized_attn_masks(bfloat16, bfloat16_t);
// clang-format on
