// Copyright © 2026 Apple Inc.

#include "mlx/backend/metal/kernels/steel/attn/attn.h"

using namespace mlx::steel;

constant bool align_Q [[function_constant(200)]];
constant bool align_K [[function_constant(201)]];
constant bool has_mask [[function_constant(300)]];
constant bool do_causal [[function_constant(301)]];

struct FactorizedMaxOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return metal::max(x, y);
  }
};

struct FactorizedSumOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x + y;
  }
};

struct FactorizedMulOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x * y;
  }
};

struct FactorizedExpSubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return fast::exp2(x - y);
  }
};

struct FactorizedDivOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x / y;
  }
};

template <typename T>
struct FactorizedScaleOp {
  float scale;

  METAL_FUNC explicit FactorizedScaleOp(float scale_) : scale(scale_) {}

  METAL_FUNC T apply(T x) const {
    return T(float(x) * scale);
  }
};

// This specialization deliberately mirrors the non-NAX Steel D128 attention
// kernel. It keeps both score sources in registers and scans K/V tiles without
// ever writing a [B, H, Q, K] score tensor to device memory.
// clang-format off
template <
    typename T,
    int BQ,
    int BK,
    int BD0,
    int BD1,
    int BDV,
    int WM,
    int WN,
    typename MaskType = float,
    typename AccumType = float>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void factorized_attention(
    const device T* Q0 [[buffer(0)]],
    const device T* K0 [[buffer(1)]],
    const device T* V [[buffer(2)]],
    const device T* Q1 [[buffer(3)]],
    const device T* K1 [[buffer(4)]],
    device T* O [[buffer(5)]],
    const constant FactorizedAttnParams* params [[buffer(6)]],
    const constant AttnMaskParams* mask_params [[buffer(7), function_constant(has_mask)]],
    const device MaskType* mask [[buffer(8), function_constant(has_mask)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) { // clang-format on

  (void)lid;
  static_assert(BD0 == 128, "The first factorized specialization is D0=128");
  static_assert(BD1 == 64, "The first factorized specialization is D1=64");
  static_assert(BDV == 128, "The first factorized specialization is Dv=128");

  ulong3 tidl{tid.x, tid.y, tid.z};

  Q0 += tidl.z * params->Q0_strides[0] + tidl.y * params->Q0_strides[1] +
      tidl.x * BQ * params->Q0_strides[2];
  Q1 += tidl.z * params->Q1_strides[0] + tidl.y * params->Q1_strides[1] +
      tidl.x * BQ * params->Q1_strides[2];

  const ulong kv_head_idx0 = int(tid.y) / params->gqa_factor0;
  const ulong kv_head_idx1 = int(tid.y) / params->gqa_factor1;
  K0 += tidl.z * params->K0_strides[0] + kv_head_idx0 * params->K0_strides[1];
  V += tidl.z * params->V_strides[0] + kv_head_idx0 * params->V_strides[1];
  K1 += tidl.z * params->K1_strides[0] + kv_head_idx1 * params->K1_strides[1];

  O += tidl.z * params->O_strides[0] + tidl.y * params->O_strides[1] +
      tidl.x * BQ * params->O_strides[2];

  if (has_mask) {
    mask +=
        tidl.z * mask_params->M_strides[0] + tidl.y * mask_params->M_strides[1];
  }

  constexpr short padQ0 = 16 / sizeof(T);
  constexpr short padQ1 = 16 / sizeof(T);
  constexpr short padK0 = 16 / sizeof(T);
  constexpr short padK1 = 16 / sizeof(T);
  constexpr short padV = 16 / sizeof(T);

  constexpr short LDQ0_tgp = BD0 + padQ0;
  constexpr short LDQ1_tgp = BD1 + padQ1;
  constexpr short LDK0_tgp = BK + padK0;
  constexpr short LDK1_tgp = BK + padK1;
  constexpr short LDV_tgp = BDV + padV;

  constexpr short tgp_mem_k0 = (BK + padK0) * BD0;
  constexpr short tgp_mem_k1 = (BK + padK1) * BD1;
  constexpr short tgp_mem_v = BK * (BDV + padV);
  constexpr short tgp_mem_kmax =
      tgp_mem_k0 > tgp_mem_k1 ? tgp_mem_k0 : tgp_mem_k1;
  constexpr short tgp_mem_kv =
      tgp_mem_kmax > tgp_mem_v ? tgp_mem_kmax : tgp_mem_v;

  threadgroup T Q0_smem[BQ * (BD0 + padQ0)];
  threadgroup T Q1_smem[BQ * (BD1 + padQ1)];
  threadgroup T KV_smem[tgp_mem_kv];

  threadgroup T* Q0s = Q0_smem;
  threadgroup T* Q1s = Q1_smem;
  threadgroup T* K0s = KV_smem;
  threadgroup T* K1s = KV_smem;
  threadgroup T* Vs = KV_smem;

  constexpr short tgp_size = WM * WN * 32;
  using Q0BlockLoader = BlockLoaderT<T, BQ, BD0, LDQ0_tgp, 1, 1, tgp_size>;
  using Q1BlockLoader = BlockLoaderT<T, BQ, BD1, LDQ1_tgp, 1, 1, tgp_size>;

  constexpr short k0_n_reads = (BD0 * BK) / tgp_size;
  constexpr short k0_tcols = BD0 / k0_n_reads;
  constexpr short k0_trows = tgp_size / k0_tcols;
  using K0BlockLoader = BlockLoaderT<
      T,
      BK,
      BD0,
      1,
      LDK0_tgp,
      0,
      tgp_size,
      k0_n_reads,
      k0_tcols,
      k0_trows>;

  constexpr short k1_n_reads = (BD1 * BK) / tgp_size;
  constexpr short k1_tcols = BD1 / k1_n_reads;
  constexpr short k1_trows = tgp_size / k1_tcols;
  using K1BlockLoader = BlockLoaderT<
      T,
      BK,
      BD1,
      1,
      LDK1_tgp,
      0,
      tgp_size,
      k1_n_reads,
      k1_tcols,
      k1_trows>;

  constexpr short v_n_reads = (BDV * BK) / tgp_size;
  constexpr short v_tcols = BDV / v_n_reads;
  constexpr short v_trows = tgp_size / v_tcols;
  using VBlockLoader = BlockLoaderT<
      T,
      BK,
      BDV,
      LDV_tgp,
      1,
      0,
      tgp_size,
      v_n_reads,
      v_tcols,
      v_trows>;

  Q0BlockLoader loader_q0(
      Q0, params->Q0_strides[2], Q0s, simd_group_id, simd_lane_id);
  Q1BlockLoader loader_q1(
      Q1, params->Q1_strides[2], Q1s, simd_group_id, simd_lane_id);
  K0BlockLoader loader_k0(
      K0, params->K0_strides[2], K0s, simd_group_id, simd_lane_id);
  K1BlockLoader loader_k1(
      K1, params->K1_strides[2], K1s, simd_group_id, simd_lane_id);
  VBlockLoader loader_v(
      V, params->V_strides[2], Vs, simd_group_id, simd_lane_id);

  constexpr short kFragSize = 8;
  using MMAFrag = BaseMMAFrag<AccumType, kFragSize, kFragSize>;
  constexpr int kNWarps = WM * WN;
  static_assert(
      BQ >= (kNWarps * kFragSize) && BQ % (kNWarps * kFragSize) == 0,
      "Each simdgroup must host at least one query fragment");

  constexpr int TQ = BQ / (kNWarps * kFragSize);
  constexpr int TK = BK / kFragSize;
  constexpr int TD0 = BD0 / kFragSize;
  constexpr int TD1 = BD1 / kFragSize;
  constexpr int TDV = BDV / kFragSize;
  static_assert(TQ == 1, "Check TQ");

  MMATile<AccumType, TQ, 1, MMAFrag> Qtile;
  MMATile<AccumType, 1, TK, MMAFrag> Ktile;
  MMATile<AccumType, TQ, TK, MMAFrag> Stile;
  MMATile<AccumType, TQ, TK, MMAFrag> S1tile;
  MMATile<AccumType, 1, 1, MMAFrag> Vtile;
  MMATile<AccumType, TQ, TDV, MMAFrag> Otile;
  Otile.clear();

  const short2 simd_coord = MMAFrag::get_coord(simd_lane_id);
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;
  const short tm = kFragSize * TQ * simd_group_id;

  const short Q0s_offset = (tm + sm) * LDQ0_tgp + sn;
  const short Q1s_offset = (tm + sm) * LDQ1_tgp + sn;
  const short K0s_offset = sm * LDK0_tgp + sn;
  const short K1s_offset = sm * LDK1_tgp + sn;
  const short Vs_offset = sm * LDV_tgp + sn;

  constexpr short Qs_tile_stride = kFragSize;
  constexpr short K0s_tile_stride = kFragSize * LDK0_tgp;
  constexpr short K1s_tile_stride = kFragSize * LDK1_tgp;

  constexpr short kRowsPT = decltype(Stile)::kRowsPerThread;
  AccumType max_score[kRowsPT];
  AccumType sum_score[kRowsPT] = {0};
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = Limits<AccumType>::finite_min;
  }

  int kb_lim = params->NK;
  int kb_min_causal = params->NK;
  if (do_causal) {
    int q_max = (tid.x + 1) * BQ + params->qL_off;
    kb_lim = min(params->NK, (q_max + BK - 1) / BK);
    int q_min = max(0, int(tid.x) * BQ + params->qL_off);
    kb_min_causal = q_min / BK;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!align_Q && int(tid.x) == params->NQ_aligned) {
    loader_q0.load_safe(short2(BD0, params->qL_rem));
    loader_q1.load_safe(short2(BD1, params->qL_rem));
  } else {
    loader_q0.load_unsafe();
    loader_q1.load_unsafe();
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  loader_q1.apply_inplace_op(FactorizedScaleOp<T>(params->scale1));

  const AccumType scale0 = params->scale0 * M_LOG2E_F;
  const AccumType scale1_log2 = M_LOG2E_F;

  for (int kb = 0; kb < kb_lim; ++kb) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!align_K && kb == params->NK_aligned) {
      loader_k0.load_safe(short2(BD0, params->kL_rem));
    } else {
      loader_k0.load_unsafe();
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Stile.clear();
    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TD0; ++dd) {
      simdgroup_barrier(mem_flags::mem_none);
      Qtile.template load<T, 1, 1, LDQ0_tgp, 1>(
          &Q0s[Q0s_offset + dd * Qs_tile_stride]);
      Ktile.template load<T, 1, 1, LDK0_tgp, 1>(
          &K0s[K0s_offset + dd * K0s_tile_stride]);
      simdgroup_barrier(mem_flags::mem_none);
      tile_matmad(Stile, Qtile, Ktile, Stile);
    }
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Stile)::kElemsPerTile; ++i) {
      Stile.elems()[i] *= scale0;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!align_K && kb == params->NK_aligned) {
      loader_k1.load_safe(short2(BD1, params->kL_rem));
    } else {
      loader_k1.load_unsafe();
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    S1tile.clear();
    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TD1; ++dd) {
      simdgroup_barrier(mem_flags::mem_none);
      Qtile.template load<T, 1, 1, LDQ1_tgp, 1>(
          &Q1s[Q1s_offset + dd * Qs_tile_stride]);
      Ktile.template load<T, 1, 1, LDK1_tgp, 1>(
          &K1s[K1s_offset + dd * K1s_tile_stride]);
      simdgroup_barrier(mem_flags::mem_none);
      tile_matmad(S1tile, Qtile, Ktile, S1tile);
    }
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Stile)::kElemsPerTile; ++i) {
      Stile.elems()[i] += S1tile.elems()[i] * scale1_log2;
    }

    if (!align_K && kb == params->NK_aligned) {
      using STile = decltype(Stile);
      constexpr auto neg_inf = Limits<typename STile::elem_type>::finite_min;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < STile::kTileRows; ++i) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < STile::kTileCols; ++j) {
          const short col_pos = sn + j * STile::kFragCols;
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < STile::MMAFrag_t::kElemCols; ++jj) {
            if (col_pos + jj >= params->kL_rem) {
              Stile.frag_at(i, j)[jj] = neg_inf;
            }
          }
        }
      }
    }

    if (do_causal && kb >= kb_min_causal) {
      using STile = decltype(Stile);
      constexpr auto neg_inf = Limits<typename STile::elem_type>::finite_min;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < STile::kTileRows; ++i) {
        const int row_pos =
            int(tid.x) * BQ + params->qL_off + tm + sm + i * STile::kFragRows;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < STile::kTileCols; ++j) {
          const int col_pos = kb * BK + sn + j * STile::kFragCols;
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < STile::MMAFrag_t::kElemCols; ++jj) {
            if (row_pos < col_pos + jj) {
              Stile.frag_at(i, j)[jj] = neg_inf;
            }
          }
        }
      }
    }

    if (has_mask) {
      using STile = decltype(Stile);
      using ScoreType = typename STile::elem_type;
      constexpr auto neg_inf = Limits<ScoreType>::finite_min;
      constexpr bool is_bool = is_same_v<MaskType, bool>;
      using MaskElem = typename metal::conditional_t<is_bool, bool, ScoreType>;
      using MaskFrag = BaseMMAFrag<MaskElem, kFragSize, kFragSize>;
      using FragType = typename MaskFrag::frag_type;

      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < STile::kTileRows; ++i) {
        const int row_pos = int(tid.x) * BQ + tm + sm + i * STile::kFragRows;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < STile::kTileCols; ++j) {
          const int col_pos = kb * BK + sn + j * STile::kFragCols;
          FragType mask_frag;
          MaskFrag::load_safe(
              mask_frag,
              mask,
              int64_t(mask_params->M_strides[2]),
              Int<1>{},
              params->qL,
              params->kL,
              row_pos,
              col_pos);
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < STile::MMAFrag_t::kElemsPerFrag; ++jj) {
            if constexpr (is_bool) {
              Stile.frag_at(i, j)[jj] =
                  mask_frag[jj] ? Stile.frag_at(i, j)[jj] : neg_inf;
            } else {
              Stile.frag_at(i, j)[jj] += M_LOG2E_F * ScoreType(mask_frag[jj]);
            }
          }
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!align_K && kb == params->NK_aligned) {
      loader_v.load_safe(short2(BDV, params->kL_rem));
    } else {
      loader_v.load_unsafe();
    }

    AccumType new_max[kRowsPT];
    AccumType factor[kRowsPT];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      new_max[i] = max_score[i];
    }
    Stile.template row_reduce<FactorizedMaxOp>(new_max);
    Stile.template row_bin_op<FactorizedExpSubOp>(new_max);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }
    AccumType sum_score_tmp[kRowsPT] = {0};
    Stile.template row_reduce<FactorizedSumOp>(sum_score_tmp);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      sum_score[i] = sum_score[i] * factor[i] + sum_score_tmp[i];
    }
    Otile.template row_bin_op<FactorizedMulOp>(factor);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; ++iq) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDV; ++id) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ++ik) {
          simdgroup_barrier(mem_flags::mem_none);
          const short kk = ik * kFragSize;
          const short dd = id * kFragSize;
          Vtile.template load<T, 1, 1, LDV_tgp, 1>(
              &Vs[Vs_offset + kk * LDV_tgp + dd]);
          simdgroup_barrier(mem_flags::mem_none);
          MMAFrag::mma(
              Otile.frag_at(iq, id),
              Stile.frag_at(iq, ik),
              Vtile.frag_at(0, 0),
              Otile.frag_at(iq, id));
        }
      }
    }

    loader_k0.next();
    loader_k1.next();
    loader_v.next();
  }

  Otile.template row_bin_op<FactorizedDivOp>(sum_score);
  threadgroup_barrier(mem_flags::mem_none);
  O += (tm + sm) * params->O_strides[2] + sn;

  if (!align_Q && int(tid.x) == params->NQ_aligned) {
    const auto dst_tile_dims = short2(BDV - sn, params->qL_rem - (tm + sm));
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0) {
      return;
    }
    Otile.template store_safe<T, 1, 1>(O, params->O_strides[2], dst_tile_dims);
  } else {
    Otile.template store<T, 1, 1>(O, params->O_strides[2]);
  }
}
