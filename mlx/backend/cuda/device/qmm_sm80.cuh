// Copyright © 2026 Apple Inc.

#include "mlx/backend/cuda/device/cute_dequant.cuh"

#include <cuda/cmath>

// clang-format off

namespace mlx::core::cu {

using namespace cute;

template <typename Element,
          typename Quant,
          typename SmemLayoutA,
          typename SmemLayoutB,
          typename SmemLayoutC>
union SharedStorage {
  struct {
    ArrayEngine<Element, cosize_v<SmemLayoutA>> A;
    ArrayEngine<Quant,   cosize_v<SmemLayoutB>> B;
  } mainloop;
  struct {
    ArrayEngine<Element, cosize_v<SmemLayoutC>> C;
  } epilogue;
};

template <typename CtaTiler>
inline constexpr auto make_smem_layouts(CtaTiler cta_tiler) {
  // Note: Kernel launcher assumes cosize being same for all KMajor.
  auto [bM, bN, bK] = cta_tiler;

  // Define the A/B smem layouts (static).
  auto swizzle_ab = composition(Swizzle<3,3,3>{},
                                Layout<Shape <_8,Shape <_8, _8>>,
                                       Stride<_8,Stride<_1,_64>>>{});
  auto bP = Int<3>{}; // pipeline
  auto sA_layout = tile_to_shape(swizzle_ab, make_shape(bM, bK, bP));
  auto sB_layout = tile_to_shape(swizzle_ab, make_shape(bN, bK, bP));

  // Define the C smem layouts (static).
  // TODO: Find a better swizzle.
  auto sC_layout = tile_to_shape(swizzle_ab, make_shape(bM, bN));

  return cute::make_tuple(sA_layout, sB_layout, sC_layout);
}

template <typename Element = half_t, int TileM = 32, bool WideThreads = false>
inline constexpr auto make_tiled_mma() {
  // Note: Kernel launcher assumes num_threads being same for all parameters.
  using Atom = cuda::std::conditional_t<
      cuda::std::is_same_v<Element, half_t>,
      SM80_16x8x16_F32F16F16F32_TN,
      SM80_16x8x16_F32BF16BF16F32_TN>;
  if constexpr (TileM >= 32) {
    if constexpr (WideThreads) {
      return make_tiled_mma(
          Atom{}, Layout<Shape<_2,_4,_1>>{}, Tile<_32,_32,_16>{});
    } else {
      return make_tiled_mma(
          Atom{}, Layout<Shape<_2,_2,_1>>{}, Tile<_32,_32,_16>{});
    }
  } else {
    if constexpr (WideThreads) {
      return make_tiled_mma(
          Atom{}, Layout<Shape<_1,_8,_1>>{}, Tile<_16,_64,_16>{});
    } else {
      return make_tiled_mma(
          Atom{}, Layout<Shape<_1,_4,_1>>{}, Tile<_16,_32,_16>{});
    }
  }
}

template <typename T, int bits, template <typename U> typename Atom, typename NumThreads>
inline constexpr auto make_tiled_copy(NumThreads num_threads) {
  return make_tiled_copy(
      Copy_Atom<Atom<uint_bit_t<bits>>, T>{},
      make_layout(make_shape(Int<num_threads / 8>{}, Int<8>{}), LayoutRight{}),
      make_layout(make_shape(Int<1>{}, Int<bits / sizeof_bits_v<T>>{})));
}

template <int GroupSize,
          bool WideThreads = false,
          bool PackedB = false,
          typename CtaTiler,
          typename TensorA,
          typename TensorB,
          typename TensorS,
          typename TensorZ,
          typename TensorC>
CUTE_DEVICE void qmm_sm80_mainloop(
    CtaTiler cta_tiler,
    TensorA gA,
    TensorB gB,
    TensorS gS,
    TensorZ gZ,
    TensorC gC,
    int m_max_coord,
    int thread_idx,
    const uint8_t* packed_b = nullptr,
    const uint8_t* packed_s = nullptr) {
  // Get the types of operands.
  using Element = typename decltype(gA)::value_type;
  using Quant = typename decltype(gB)::value_type;
  using Scale = typename decltype(gS)::value_type;

  // Define smem layouts.
  auto [sA_layout, sB_layout, sC_layout] = make_smem_layouts(cta_tiler);

  // Shared memory buffer.
  extern __shared__ char smem_buf[];
  using SharedStorage = SharedStorage<Element, Quant,
                                      decltype(sA_layout),
                                      decltype(sB_layout),
                                      decltype(sC_layout)>;
  SharedStorage& smem = *reinterpret_cast<SharedStorage*>(smem_buf);
  Tensor sA = make_tensor(make_smem_ptr(smem.mainloop.A.begin()), sA_layout); // (BLK_M,BLK_K)
  Tensor sB = make_tensor(make_smem_ptr(smem.mainloop.B.begin()), sB_layout); // (BLK_N,BLK_K)
  Tensor sC = make_tensor(make_smem_ptr(smem.epilogue.C.begin()), sC_layout); // (BLK_M,BLK_N)
  auto scale_group_size = Int<GroupSize>{};
  auto scale_stages = Int<3>{};
  auto sS_layout = make_layout(
      make_shape(
          size<1>(cta_tiler),
          make_shape(scale_group_size, size<2>(cta_tiler) / scale_group_size),
          scale_stages),
      make_stride(
          size<2>(cta_tiler) / scale_group_size,
          Stride<_0, _1>{},
          size<1>(cta_tiler) * size<2>(cta_tiler) / scale_group_size));
  static_assert(sizeof(smem.mainloop.B) % 16 == 0);
  auto* smem_s_ptr = reinterpret_cast<Scale*>(
      reinterpret_cast<uint8_t*>(&smem.mainloop.B + 1));
  Tensor sS = make_tensor(make_smem_ptr(smem_s_ptr), sS_layout);

  // Define MMA.
  auto mma =
      make_tiled_mma<Element, size<0>(cta_tiler), WideThreads>();
  auto num_threads = size(mma);

  // Define copy atoms.
  constexpr int element_bits = sizeof_bits_v<Element>;
  constexpr int quant_bits = sizeof_bits_v<Quant>;
  constexpr int qload = 128 / (element_bits / quant_bits);
  TiledCopy g2s_copy_a = make_tiled_copy<Element, 128, SM80_CP_ASYNC_CACHEALWAYS>(num_threads);
  TiledCopy g2s_copy_b = make_tiled_copy<Quant, qload, SM80_CP_ASYNC_CACHEALWAYS>(num_threads);
  TiledCopy s2g_copy_c = make_tiled_copy<Element, 128, UniversalCopy>(num_threads);

  Copy_Atom<SM75_U32x4_LDSM_N, Element> s2r_atom_a;
  Copy_Atom<UniversalCopy<uint_bit_t<2 * quant_bits>>, Quant> s2r_atom_b;
  Copy_Atom<UniversalCopy<uint_bit_t<2 * element_bits>>, Element> r2s_atom_c;
  Copy_Atom<UniversalCopy<Scale>, Scale> g2r_atom_s;

  // Partition the copying of A/B/C tiles across the threads.
  ThrCopy g2s_thr_copy_a = g2s_copy_a.get_slice(thread_idx);
  Tensor tAgA = g2s_thr_copy_a.partition_S(gA); // (ACPY,ACPY_M,ACPY_K,k)
  Tensor tAsA = g2s_thr_copy_a.partition_D(sA); // (ACPY,ACPY_M,ACPY_K,PIPE)

  ThrCopy g2s_thr_copy_b = g2s_copy_b.get_slice(thread_idx);
  Tensor tBgB = g2s_thr_copy_b.partition_S(gB);  // (BCPY,BCPY_N,BCPY_K,k)
  Tensor tBsB = g2s_thr_copy_b.partition_D(sB);  // (BCPY,BCPY_N,BCPY_K,PIPE)

  ThrCopy s2g_thr_copy_c = s2g_copy_c.get_slice(thread_idx);
  Tensor s2g_tCsC = s2g_thr_copy_c.partition_S(sC); // (CCPY,CCPY_M,CCPY_N)
  Tensor s2g_tCgC = s2g_thr_copy_c.partition_D(gC); // (CCPY,CCPY_M,CCPY_N)

  // MMA.
  ThrMMA thr_mma = mma.get_slice(thread_idx);
  Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,0)); // (MMA,MMA_M,MMA_K)
  Tensor tCsB = thr_mma.partition_B(sB(_,_,0));          // (MMA,MMA_N,MMA_K)
  Tensor tCrB = make_fragment_like<Quant>(tCsB);         // (MMA,MMA_N,MMA_K)
  Tensor tCrB_dq = make_fragment_like<Element>(tCsB);    // (MMA,MMA_N,MMA_K)
  Tensor tCgC = thr_mma.partition_C(gC);                 // (MMA,MMA_M,MMA_N)
  Tensor tCrC_accu = make_fragment_like<float>(tCgC);    // (MMA,MMA_M,MMA_N)
  Tensor tCrC = make_fragment_like<Element>(tCgC);       // (MMA,MMA_M,MMA_N)

  Tensor tCgS = thr_mma.partition_B(gS);         // (MMA,MMA_N,MMA_K,k)
  Tensor tCrS = make_tensor_like(tCgS(_,_,_,0)); // (MMA,MMA_N,MMA_K)
  Tensor tCgZ = thr_mma.partition_B(gZ);         // (MMA,MMA_N,MMA_K,k)
  Tensor tCrZ = make_tensor_like(tCgZ(_,_,_,0)); // (MMA,MMA_N,MMA_K)

  // Copy Atom retiling.
  TiledCopy s2r_copy_a = make_tiled_copy_A(s2r_atom_a, mma);
  ThrCopy s2r_thr_copy_a = s2r_copy_a.get_slice(thread_idx);
  Tensor s2r_tCsA = s2r_thr_copy_a.partition_S(sA); // (ACPY,MMA_M,MMA_K,PIPE)
  Tensor s2r_tCrA = s2r_thr_copy_a.retile_D(tCrA);  // (ACPY,MMA_M,MMA_K)

  TiledCopy s2r_copy_b = make_tiled_copy_B(s2r_atom_b, mma);
  ThrCopy s2r_thr_copy_b = s2r_copy_b.get_slice(thread_idx);
  Tensor s2r_tCsB = s2r_thr_copy_b.partition_S(sB); // (BCPY,MMA_N,MMA_K,PIPE)
  Tensor s2r_tCrB = s2r_thr_copy_b.retile_D(tCrB);  // (BCPY,MMA_N,MMA_K)

  TiledCopy r2s_copy_c = make_tiled_copy_C(r2s_atom_c, mma);
  ThrCopy r2s_thr_copy_c = r2s_copy_c.get_slice(thread_idx);
  Tensor r2s_tCrC = r2s_thr_copy_c.retile_S(tCrC);  // (CCPY,MMA_M,MMA_N)
  Tensor r2s_tCsC = r2s_thr_copy_c.partition_D(sC); // (CCPY,MMA_M,MMA_N)

  TiledCopy g2r_copy_s = make_tiled_copy_B(g2r_atom_s, mma);
  ThrCopy g2r_thr_copy_s = g2r_copy_s.get_slice(thread_idx);
  Tensor g2r_tCgS = g2r_thr_copy_s.partition_S(gS); // (BCPY,MMA_N,MMA_K,k)
  Tensor g2r_tCrS = g2r_thr_copy_s.retile_D(tCrS);  // (BCPY,MMA_N,MMA_K)
  Tensor g2r_tCgZ = g2r_thr_copy_s.partition_S(gZ); // (BCPY,MMA_N,MMA_K,k)
  Tensor g2r_tCrZ = g2r_thr_copy_s.retile_D(tCrZ);  // (BCPY,MMA_N,MMA_K)
  Tensor g2r_tCsS = g2r_thr_copy_s.partition_S(sS); // (BCPY,MMA_N,MMA_K,PIPE)

  // Predicates for m bound.
  Tensor tApA = make_tensor<bool>(make_shape(size<1>(tAsA), size<2>(tAsA)), Stride<_1,_0>{});         // (CPY_M,CPY_K)
  Tensor tCpC = make_tensor<bool>(make_shape(size<1>(s2g_tCsC), size<2>(s2g_tCsC)), Stride<_1,_0>{}); // (CPY_M,CPY_N)
  Tensor cA = make_identity_tensor(make_shape(size<0>(sA), size<1>(sA))); // (BLK_M,BLK_K)
  Tensor cC = make_identity_tensor(make_shape(size<0>(sC), size<1>(sC))); // (BLK_M,BLK_N)
  Tensor tAcA = g2s_thr_copy_a.partition_D(cA); // (CPY,CPY_M,CPY_K)
  Tensor tCcC = s2g_thr_copy_c.partition_D(cC); // (CPY,CPY_M,CPY_N)
  CUTE_UNROLL
  for (int m = 0; m < size<0>(tApA); ++m) {
    tApA(m,0) = get<0>(tAcA(0,m,0)) < m_max_coord;
  }
  CUTE_UNROLL
  for (int m = 0; m < size<0>(tCpC); ++m) {
    tCpC(m,0) = get<0>(tCcC(0,m,0)) < m_max_coord;
  }

  auto K_PIPE_MAX = size<3>(tAsA);
  int smem_pipe_read = 0;
  int smem_pipe_write = 0;

  // Copy A/B: GMEM => SMEM.
  auto fetch_gmem = [&](int tile) {
    copy_if(g2s_copy_a, tApA, tAgA(_,_,_,tile), tAsA(_,_,_,smem_pipe_write));
    if constexpr (PackedB) {
      // Packed MXFP4 tiles already have the exact physical order expected by
      // the swizzled shared-memory layout. Copy them as aligned 128-bit
      // vectors instead of gathering one 32-bit word at a time through CUTE.
      constexpr int tile_bytes =
          int(size<1>(CtaTiler{})) * int(size<2>(CtaTiler{})) *
          quant_bits / 8;
      static_assert(tile_bytes % 16 == 0);
      auto* smem_b = reinterpret_cast<uint8_t*>(
          raw_pointer_cast(smem.mainloop.B.begin()));
      const uint8_t* tile_src = packed_b + int64_t(tile) * tile_bytes;
      uint8_t* tile_dst =
          smem_b + int64_t(smem_pipe_write) * tile_bytes;
      for (int byte = thread_idx * 16;
           byte < tile_bytes;
           byte += int(num_threads) * 16) {
        SM80_CP_ASYNC_CACHEALWAYS<uint4>::copy(
            *reinterpret_cast<const uint4*>(tile_src + byte),
            *reinterpret_cast<uint4*>(tile_dst + byte));
      }
      constexpr int scale_tile_bytes =
          int(size<1>(CtaTiler{})) * int(size<2>(CtaTiler{})) /
          GroupSize * int(sizeof_bits_v<Scale>) / 8;
      static_assert(scale_tile_bytes % 16 == 0);
      auto* smem_s = reinterpret_cast<uint8_t*>(smem_s_ptr);
      const uint8_t* scale_src =
          packed_s + int64_t(tile) * scale_tile_bytes;
      uint8_t* scale_dst =
          smem_s + int64_t(smem_pipe_write) * scale_tile_bytes;
      for (int byte = thread_idx * 16;
           byte < scale_tile_bytes;
           byte += int(num_threads) * 16) {
        SM80_CP_ASYNC_CACHEALWAYS<uint4>::copy(
            *reinterpret_cast<const uint4*>(scale_src + byte),
            *reinterpret_cast<uint4*>(scale_dst + byte));
      }
    } else {
      copy(g2s_copy_b, tBgB(_,_,_,tile), tBsB(_,_,_,smem_pipe_write));
    }
    cp_async_fence();
    smem_pipe_write = (smem_pipe_write + 1) % K_PIPE_MAX;
  };
  // Copy S/Z: GMEM => RMEM.
  auto fetch_scales = [&](int tile) {
    if constexpr (PackedB) {
      copy(
          g2r_copy_s,
          g2r_tCsS(_,_,_,smem_pipe_read),
          g2r_tCrS);
    } else {
      copy(g2r_copy_s, g2r_tCgS(_,_,_,tile), g2r_tCrS);
    }
    if constexpr (mlx::core::cu::quant_has_bias_v<Quant>) {
      copy(g2r_copy_s, g2r_tCgZ(_,_,_,tile), g2r_tCrZ);
    }
  };
  // Copy A/B: SMEM => RMEM.
  auto fetch_smem = [&](auto block) {
    copy(s2r_atom_a, s2r_tCsA(_,_,block,smem_pipe_read), s2r_tCrA(_,_,block));
    copy(s2r_atom_b, s2r_tCsB(_,_,block,smem_pipe_read), s2r_tCrB(_,_,block));
    CUTE_UNROLL
    for (int n = 0; n < size<1>(tCrB); ++n) {
      mlx::core::cu::cute_vectorized_dequant(
          tCrB(_,n,block),
          tCrS(_,n,block),
          tCrZ(_,n,block),
          tCrB_dq(_,n,block));
    }
  };

  auto K_TILE_MAX = size<3>(tAgA);
  auto K_BLOCK_MAX = size<2>(tCrA);

  // Prefetch beginning tiles.
  int tile_pipe = 0;
  CUTE_UNROLL
  for (; tile_pipe < K_PIPE_MAX - 1; ++tile_pipe) {
    fetch_gmem(tile_pipe);
  }

  // Clear accumulators.
  clear(tCrC_accu);

  // Prefetch first block.
  if constexpr (K_BLOCK_MAX > 1) {
    cp_async_wait<K_PIPE_MAX - 2>();
    __syncthreads();
    fetch_scales(0);
    fetch_smem(Int<0>{});
  }

  // Loop over CTA tiles.
  for (int tile = 0; tile < K_TILE_MAX; ++tile) {
    // Unroll MMA blocks.
    CUTE_UNROLL
    for (int block = 0; block < K_BLOCK_MAX; ++block) {
      // Wait for last tile.
      if (block == K_BLOCK_MAX - 1) {
        smem_pipe_read = (smem_pipe_read + 1) % K_PIPE_MAX;
        if constexpr (PackedB) {
          // Keep the future tile in flight while consuming the next tile.
          // Once no future tile is queued, drain the final group before
          // reading it and before the mainloop reuses shared memory for C.
          if (tile + 2 < K_TILE_MAX) {
            cp_async_wait<K_PIPE_MAX - 2>();
          } else {
            cp_async_wait<0>();
          }
        } else {
          cp_async_wait<K_PIPE_MAX - 2>();
        }
        __syncthreads();
        fetch_scales((tile + 1 < K_TILE_MAX) ? tile + 1 : tile);
      }
      // Prefetch next block.
      fetch_smem((block + 1) % K_BLOCK_MAX);
      // Prefetch next tile.
      if (block == 0) {
        if constexpr (PackedB) {
          // Avoid reloading the final tile after every remaining iteration.
          // A redundant async copy could otherwise still be writing into the
          // B portion of the shared union when the C epilogue begins.
          if (tile_pipe < K_TILE_MAX) {
            fetch_gmem(tile_pipe);
            ++tile_pipe;
          }
        } else {
          fetch_gmem(tile_pipe);
          tile_pipe =
              (tile_pipe + 1 < K_TILE_MAX) ? tile_pipe + 1 : tile_pipe;
        }
      }
      // MMA.
      gemm(mma, tCrA(_,_,block), tCrB_dq(_,_,block), tCrC_accu);
    }
  }

  // Epilogue.
  CUTE_UNROLL
  for (int i = 0; i < size(tCrC_accu); i++) {
    tCrC(i) = Element(tCrC_accu(i));
  }
  copy(r2s_copy_c, r2s_tCrC, r2s_tCsC);
  __syncthreads();
  copy_if(s2g_copy_c, tCpC, s2g_tCsC, s2g_tCgC);
}

template <int GroupSize>
inline constexpr auto make_scales_layout(int n, int k, int l) {
  auto group_size = Int<GroupSize>{};
  return make_layout(
      make_shape(n, make_shape(group_size, k / group_size), l),
      make_stride(k / group_size, Stride<_0,_1>{}, n * k / group_size));
}

template <int GroupSize,
          typename Element, typename Quant, typename Scale, typename CtaTiler>
__global__
__launch_bounds__(decltype(size(make_tiled_mma()))::value)
void qmm_sm80_kernel(
    const Element* A,
    const Quant* B,
    const Scale* S,
    const Element* Z,
    const uint32_t* lhs_indices,
    const uint32_t* rhs_indices,
    Element* C,
    int m, int n, int k, int l,
    bool broadcast_b) {
  int thread_idx = int(threadIdx.x);
  int m_coord = int(blockIdx.x);
  int n_coord = int(blockIdx.y);
  int l_coord = int(blockIdx.z);

  // Define layouts (mixed).
  auto dA = make_stride(k, Int<1>{}, m * k); // (dM,dK,dL)
  auto dB = make_stride(k, Int<1>{}, n * k); // (dN,dK,dL)
  auto dC = make_stride(n, Int<1>{}, m * n); // (dM,dN,dL)
  auto S_layout = make_scales_layout<GroupSize>(n, k, l);

  // Handle broadcasting.
  if (broadcast_b) {
    get<2>(dB) = 0;
    get<2>(stride(S_layout)) = 0;
  }

  // Represent the full tensors.
  Tensor mA_mkl = make_tensor(make_gmem_ptr(A),        make_shape(m, k, l), dA); // (M,K,L)
  Tensor mB_nkl = make_tensor(make_gmem_ptr<Quant>(B), make_shape(n, k, l), dB); // (N,K,L)
  Tensor mC_mnl = make_tensor(make_gmem_ptr(C),        make_shape(m, n, l), dC); // (M,N,L)

  Tensor mS_nkl = make_tensor(make_gmem_ptr(S), S_layout); // (N,(group_size,K/group_size),L)
  Tensor mZ_nkl = make_tensor(make_gmem_ptr(Z), S_layout); // (N,(group_size,K/group_size),L)

  // For gather, use index lookup for input batch slicing.
  uint32_t a_batch = lhs_indices ? lhs_indices[l_coord] : l_coord;
  uint32_t b_batch = rhs_indices ? rhs_indices[l_coord] : l_coord;

  // Get batch slice.
  Tensor mA = mA_mkl(_,_,a_batch); // (M,K)
  Tensor mB = mB_nkl(_,_,b_batch); // (N,K)
  Tensor mC = mC_mnl(_,_,l_coord); // (M,N)

  Tensor mS = mS_nkl(_,_,b_batch); // (N,(group_size,K/group_size))
  Tensor mZ = mZ_nkl(_,_,b_batch); // (N,(group_size,K/group_size))

  // Get the appropriate blocks for this thread block.
  auto cta_tiler = CtaTiler{};
  auto cta_coord = make_coord(m_coord, n_coord, _); // (m,n,k)
  Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1, X,_1>{}); // (BLK_M,BLK_K,k)
  Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step< X,_1,_1>{}); // (BLK_N,BLK_K,k)
  Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1,_1, X>{}); // (BLK_M,BLK_N)

  Tensor gS = local_tile(mS, cta_tiler, cta_coord, Step< X,_1,_1>{}); // (BLK_N,BLK_K,k)
  Tensor gZ = local_tile(mZ, cta_tiler, cta_coord, Step< X,_1,_1>{}); // (BLK_N,BLK_K,k)

  // Compute tile residues for predication.
  auto m_max_coord = m - size<0>(gA) * m_coord; // M - BLK_M * m_coord

  qmm_sm80_mainloop<GroupSize>(
      cta_tiler,
      gA,
      gB,
      gS,
      gZ,
      gC,
      m_max_coord,
      thread_idx);
}

// Locate expert boundaries in the already-sorted right-hand gather indices.
__device__ __forceinline__ int qmm_sorted_lower_bound(
    const uint32_t* sorted_indices,
    int assignments,
    uint32_t target) {
  int lo = 0;
  int hi = assignments;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (sorted_indices[mid] < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

__global__ void qmm_sm80_prepare_scheduler(
    const uint32_t* rhs_indices,
    uint32_t* scheduler_state,
    int assignments,
    int experts) {
  int thread_idx = int(threadIdx.x);
  if (thread_idx == 0) {
    scheduler_state[0] = 0;
    scheduler_state[1] = 0;
  }
  __syncthreads();

  int heavy_span =
      max(1, (4 * assignments + experts - 1) / experts);
  int sample_step = max(1, heavy_span / 2);
  for (int row = thread_idx * sample_step;
       row + heavy_span < assignments;
       row += int(blockDim.x) * sample_step) {
    if (rhs_indices[row] == rhs_indices[row + heavy_span]) {
      atomicExch(&scheduler_state[1], 1u);
    }
  }
}

// Map a bounded number of CTA row-tile slots directly onto each expert.
// Every CTA also samples the same spans of the sorted routing array. If an
// expert is more than four times the average size, all CTAs switch to direct
// row tiling so the hot expert is distributed across the whole grid. This
// keeps routing adaptation inside the QMM kernel and avoids temporary
// descriptor or dispatch-flag allocations in MLX's lazy graph.
template <int GroupSize,
          bool WideThreads,
          typename Element, typename Quant, typename Scale, typename CtaTiler,
          bool PackedB = false>
__global__
__launch_bounds__(WideThreads ? 256 : 128)
void qmm_sm80_sorted_adaptive_tiles_kernel(
    const Element* A,
    const Quant* B,
    const Scale* S,
    const Element* Z,
    const uint32_t* rhs_indices,
    Element* C,
    int assignments,
    int n,
    int k,
    int experts,
    int tile_slots) {
  int thread_idx = int(threadIdx.x);
  int n_coord = int(blockIdx.y);
  int work_idx = int(blockIdx.x);
  auto cta_tiler = CtaTiler{};
  int tile_rows = int(size<0>(cta_tiler));

  __shared__ int direct_dispatch;
  if (thread_idx == 0) {
    direct_dispatch = 0;
  }
  __syncthreads();
  int heavy_span =
      max(1, (4 * assignments + experts - 1) / experts);
  int sample_step = max(1, heavy_span / 2);
  for (int row = thread_idx * sample_step;
       row + heavy_span < assignments;
       row += int(blockDim.x) * sample_step) {
    if (rhs_indices[row] == rhs_indices[row + heavy_span]) {
      atomicExch(&direct_dispatch, 1);
    }
  }
  __syncthreads();

  int row_start;
  int row_end;
  if (direct_dispatch) {
    row_start = work_idx * tile_rows;
    row_end = min(row_start + tile_rows, assignments);
  } else {
    int expert = work_idx / tile_slots;
    int slot = work_idx - expert * tile_slots;
    if (expert >= experts) {
      return;
    }
    int expert_start =
        qmm_sorted_lower_bound(rhs_indices, assignments, uint32_t(expert));
    int expert_end =
        qmm_sorted_lower_bound(
            rhs_indices, assignments, uint32_t(expert + 1));
    row_start = expert_start + slot * tile_rows;
    row_end =
        (slot + 1 < tile_slots)
        ? min(row_start + tile_rows, expert_end)
        : expert_end;
  }
  if (row_start >= row_end) {
    return;
  }

  auto dB = make_stride(
      int64_t(k), Int<1>{}, int64_t(n) * int64_t(k));
  auto S_layout = make_scales_layout<GroupSize>(n, k, experts);
  Tensor mB_nke = make_tensor(
      make_gmem_ptr<Quant>(B), make_shape(n, k, experts), dB);
  Tensor mS_nke = make_tensor(make_gmem_ptr(S), S_layout);
  Tensor mZ_nke = make_tensor(make_gmem_ptr(Z), S_layout);

  while (row_start < row_end) {
    uint32_t expert = rhs_indices[row_start];
    int segment_limit = min(row_start + tile_rows, row_end);
    int lo = row_start + 1;
    int hi = segment_limit;
    while (lo < hi) {
      int mid = lo + (hi - lo) / 2;
      if (rhs_indices[mid] <= expert) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    int segment_end = lo;
    int rows = segment_end - row_start;

    Tensor mB = mB_nke(_,_,expert);
    Tensor mS = mS_nke(_,_,expert);
    Tensor mZ = mZ_nke(_,_,expert);
    Tensor mA = make_tensor(
        make_gmem_ptr(A + int64_t(row_start) * k),
        make_shape(rows, k),
        make_stride(k, Int<1>{}));
    Tensor mC = make_tensor(
        make_gmem_ptr(C + int64_t(row_start) * n),
        make_shape(rows, n),
        make_stride(n, Int<1>{}));

    auto cta_coord = make_coord(0, n_coord, _);
    Tensor gA =
        local_tile(mA, cta_tiler, cta_coord, Step<_1, X,_1>{});
    Tensor gB =
        local_tile(mB, cta_tiler, cta_coord, Step< X,_1,_1>{});
    Tensor gC =
        local_tile(mC, cta_tiler, cta_coord, Step<_1,_1, X>{});
    Tensor gS =
        local_tile(mS, cta_tiler, cta_coord, Step< X,_1,_1>{});
    Tensor gZ =
        local_tile(mZ, cta_tiler, cta_coord, Step< X,_1,_1>{});

    const uint8_t* packed_tile = nullptr;
    const uint8_t* packed_scale_tile = nullptr;
    if constexpr (PackedB) {
      constexpr int tile_n = int(size<1>(CtaTiler{}));
      constexpr int tile_k = int(size<2>(CtaTiler{}));
      constexpr int quant_bits = sizeof_bits_v<Quant>;
      constexpr int tile_bytes = tile_n * tile_k * quant_bits / 8;
      int k_tiles = k / tile_k;
      int64_t expert_bytes =
          int64_t(n) * int64_t(k) * quant_bits / 8;
      packed_tile = reinterpret_cast<const uint8_t*>(B) +
          int64_t(expert) * expert_bytes +
          int64_t(n_coord) * k_tiles * tile_bytes;
      constexpr int scale_tile_bytes =
          tile_n * tile_k / GroupSize * sizeof_bits_v<Scale> / 8;
      int64_t expert_scale_bytes =
          int64_t(n) * int64_t(k) / GroupSize * sizeof_bits_v<Scale> / 8;
      packed_scale_tile = reinterpret_cast<const uint8_t*>(S) +
          int64_t(expert) * expert_scale_bytes +
          int64_t(n_coord) * k_tiles * scale_tile_bytes;
    }
    qmm_sm80_mainloop<GroupSize, WideThreads, PackedB>(
        cta_tiler,
        gA,
        gB,
        gS,
        gZ,
        gC,
        rows,
        thread_idx,
        packed_tile,
        packed_scale_tile);
    if (segment_end < row_end) {
      cp_async_wait<0>();
      __syncthreads();
    }
    row_start = segment_end;
  }
}

// Keep up to two waves of CTAs queued and let each CTA consume multiple
// logical (expert-row-slot, N-tile) tasks. This mirrors Marlin's persistent
// schedule while preserving MLX's N256/K64 mainloop and descriptor-free
// sorted-route policy.
template <int GroupSize,
          bool WideThreads,
          typename Element, typename Quant, typename Scale, typename CtaTiler,
          bool PackedB = false>
__global__
__launch_bounds__(WideThreads ? 256 : 128)
void qmm_sm80_sorted_persistent_tiles_kernel(
    const Element* A,
    const Quant* B,
    const Scale* S,
    const Element* Z,
    const uint32_t* rhs_indices,
    uint32_t* scheduler_state,
    Element* C,
    int assignments,
    int n,
    int k,
    int experts,
    int tile_slots) {
  int thread_idx = int(threadIdx.x);
  auto cta_tiler = CtaTiler{};
  int tile_rows = int(size<0>(cta_tiler));
  int n_tiles = (n + int(size<1>(cta_tiler)) - 1) /
      int(size<1>(cta_tiler));
  int direct_dispatch = scheduler_state[1] != 0;
  int work_items =
      direct_dispatch
      ? (assignments + tile_rows - 1) / tile_rows
      : experts * tile_slots;
  int total_tasks = work_items * n_tiles;

  auto dB = make_stride(
      int64_t(k), Int<1>{}, int64_t(n) * int64_t(k));
  auto S_layout = make_scales_layout<GroupSize>(n, k, experts);
  Tensor mB_nke = make_tensor(
      make_gmem_ptr<Quant>(B), make_shape(n, k, experts), dB);
  Tensor mS_nke = make_tensor(make_gmem_ptr(S), S_layout);
  Tensor mZ_nke = make_tensor(make_gmem_ptr(Z), S_layout);

  __shared__ uint32_t next_task;
  while (true) {
    if (thread_idx == 0) {
      next_task = atomicAdd(&scheduler_state[0], 1u);
    }
    __syncthreads();
    int task = int(next_task);
    if (task >= total_tasks) {
      break;
    }
    int work_idx = task / n_tiles;
    int n_coord = task - work_idx * n_tiles;

    int row_start;
    int row_end;
    if (direct_dispatch) {
      row_start = work_idx * tile_rows;
      row_end = min(row_start + tile_rows, assignments);
    } else {
      int expert = work_idx / tile_slots;
      int slot = work_idx - expert * tile_slots;
      if (expert >= experts) {
        row_start = 0;
        row_end = 0;
      } else {
        int expert_start =
            qmm_sorted_lower_bound(
                rhs_indices, assignments, uint32_t(expert));
        int expert_end =
            qmm_sorted_lower_bound(
                rhs_indices, assignments, uint32_t(expert + 1));
        row_start = expert_start + slot * tile_rows;
        row_end =
            (slot + 1 < tile_slots)
            ? min(row_start + tile_rows, expert_end)
            : expert_end;
      }
    }

    while (row_start < row_end) {
      uint32_t expert = rhs_indices[row_start];
      int segment_limit = min(row_start + tile_rows, row_end);
      int lo = row_start + 1;
      int hi = segment_limit;
      while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (rhs_indices[mid] <= expert) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      int segment_end = lo;
      int rows = segment_end - row_start;

      Tensor mB = mB_nke(_,_,expert);
      Tensor mS = mS_nke(_,_,expert);
      Tensor mZ = mZ_nke(_,_,expert);
      Tensor mA = make_tensor(
          make_gmem_ptr(A + int64_t(row_start) * k),
          make_shape(rows, k),
          make_stride(k, Int<1>{}));
      Tensor mC = make_tensor(
          make_gmem_ptr(C + int64_t(row_start) * n),
          make_shape(rows, n),
          make_stride(n, Int<1>{}));

      auto cta_coord = make_coord(0, n_coord, _);
      Tensor gA =
          local_tile(mA, cta_tiler, cta_coord, Step<_1, X,_1>{});
      Tensor gB =
          local_tile(mB, cta_tiler, cta_coord, Step< X,_1,_1>{});
      Tensor gC =
          local_tile(mC, cta_tiler, cta_coord, Step<_1,_1, X>{});
      Tensor gS =
          local_tile(mS, cta_tiler, cta_coord, Step< X,_1,_1>{});
      Tensor gZ =
          local_tile(mZ, cta_tiler, cta_coord, Step< X,_1,_1>{});

      const uint8_t* packed_tile = nullptr;
      const uint8_t* packed_scale_tile = nullptr;
      if constexpr (PackedB) {
        constexpr int tile_n = int(size<1>(CtaTiler{}));
        constexpr int tile_k = int(size<2>(CtaTiler{}));
        constexpr int quant_bits = sizeof_bits_v<Quant>;
        constexpr int tile_bytes = tile_n * tile_k * quant_bits / 8;
        int k_tiles = k / tile_k;
        int64_t expert_bytes =
            int64_t(n) * int64_t(k) * quant_bits / 8;
        packed_tile = reinterpret_cast<const uint8_t*>(B) +
            int64_t(expert) * expert_bytes +
            int64_t(n_coord) * k_tiles * tile_bytes;
        constexpr int scale_tile_bytes =
            tile_n * tile_k / GroupSize * sizeof_bits_v<Scale> / 8;
        int64_t expert_scale_bytes =
            int64_t(n) * int64_t(k) / GroupSize *
            sizeof_bits_v<Scale> / 8;
        packed_scale_tile = reinterpret_cast<const uint8_t*>(S) +
            int64_t(expert) * expert_scale_bytes +
            int64_t(n_coord) * k_tiles * scale_tile_bytes;
      }
      qmm_sm80_mainloop<GroupSize, WideThreads, PackedB>(
          cta_tiler,
          gA,
          gB,
          gS,
          gZ,
          gC,
          rows,
          thread_idx,
          packed_tile,
          packed_scale_tile);
      cp_async_wait<0>();
      __syncthreads();
      row_start = segment_end;
    }
    // Empty logical tasks still need to rendezvous before the CTA reuses the
    // shared mainloop/epilogue union for its next persistent task.
    __syncthreads();
  }
}

// Direct row tiling retained for long prompts, where each expert already owns
// several full tiles and boundary fragments are a small fraction of the work.
template <int GroupSize,
          bool WideThreads,
          typename Element, typename Quant, typename Scale, typename CtaTiler,
          bool PackedB = false>
__global__
__launch_bounds__(WideThreads ? 256 : 128)
void qmm_sm80_sorted_rows_kernel(
    const Element* A,
    const Quant* B,
    const Scale* S,
    const Element* Z,
    const uint32_t* rhs_indices,
    Element* C,
    int assignments,
    int n,
    int k,
    int experts) {
  int thread_idx = int(threadIdx.x);
  int n_coord = int(blockIdx.y);
  auto cta_tiler = CtaTiler{};
  int tile_rows = int(size<0>(cta_tiler));
  int row_start = int(blockIdx.x) * tile_rows;
  int row_end = min(row_start + tile_rows, assignments);
  if (row_start >= assignments) {
    return;
  }

  auto dB = make_stride(
      int64_t(k), Int<1>{}, int64_t(n) * int64_t(k));
  auto S_layout = make_scales_layout<GroupSize>(n, k, experts);
  Tensor mB_nke = make_tensor(
      make_gmem_ptr<Quant>(B), make_shape(n, k, experts), dB);
  Tensor mS_nke = make_tensor(make_gmem_ptr(S), S_layout);
  Tensor mZ_nke = make_tensor(make_gmem_ptr(Z), S_layout);

  while (row_start < row_end) {
    uint32_t expert = rhs_indices[row_start];

    // Find the end of this expert within the direct CTA row tile. Every
    // thread performs the same small search, avoiding extra shared state.
    int lo = row_start + 1;
    int hi = row_end;
    while (lo < hi) {
      int mid = lo + (hi - lo) / 2;
      if (rhs_indices[mid] <= expert) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    int segment_end = lo;
    int rows = segment_end - row_start;

    Tensor mB = mB_nke(_,_,expert);
    Tensor mS = mS_nke(_,_,expert);
    Tensor mZ = mZ_nke(_,_,expert);

    Tensor mA = make_tensor(
        make_gmem_ptr(A + int64_t(row_start) * k),
        make_shape(rows, k),
        make_stride(k, Int<1>{}));
    Tensor mC = make_tensor(
        make_gmem_ptr(C + int64_t(row_start) * n),
        make_shape(rows, n),
        make_stride(n, Int<1>{}));

    auto cta_coord = make_coord(0, n_coord, _);
    Tensor gA =
        local_tile(mA, cta_tiler, cta_coord, Step<_1, X,_1>{});
    Tensor gB =
        local_tile(mB, cta_tiler, cta_coord, Step< X,_1,_1>{});
    Tensor gC =
        local_tile(mC, cta_tiler, cta_coord, Step<_1,_1, X>{});
    Tensor gS =
        local_tile(mS, cta_tiler, cta_coord, Step< X,_1,_1>{});
    Tensor gZ =
        local_tile(mZ, cta_tiler, cta_coord, Step< X,_1,_1>{});

    const uint8_t* packed_tile = nullptr;
    const uint8_t* packed_scale_tile = nullptr;
    if constexpr (PackedB) {
      constexpr int tile_n = int(size<1>(CtaTiler{}));
      constexpr int tile_k = int(size<2>(CtaTiler{}));
      constexpr int quant_bits = sizeof_bits_v<Quant>;
      constexpr int tile_bytes = tile_n * tile_k * quant_bits / 8;
      int k_tiles = k / tile_k;
      int64_t expert_bytes =
          int64_t(n) * int64_t(k) * quant_bits / 8;
      packed_tile = reinterpret_cast<const uint8_t*>(B) +
          int64_t(expert) * expert_bytes +
          int64_t(n_coord) * k_tiles * tile_bytes;
      constexpr int scale_tile_bytes =
          tile_n * tile_k / GroupSize * sizeof_bits_v<Scale> / 8;
      int64_t expert_scale_bytes =
          int64_t(n) * int64_t(k) / GroupSize * sizeof_bits_v<Scale> / 8;
      packed_scale_tile = reinterpret_cast<const uint8_t*>(S) +
          int64_t(expert) * expert_scale_bytes +
          int64_t(n_coord) * k_tiles * scale_tile_bytes;
    }
    qmm_sm80_mainloop<GroupSize, WideThreads, PackedB>(
        cta_tiler,
        gA,
        gB,
        gS,
        gZ,
        gC,
        rows,
        thread_idx,
        packed_tile,
        packed_scale_tile);
    cp_async_wait<0>();
    __syncthreads();
    row_start = segment_end;
  }
}

} // namespace mlx::core::cu
