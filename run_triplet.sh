#!/bin/zsh
OUT=/private/tmp/claude-501/-Users-jeweled/2edfb1bd-6633-4d38-b86c-aeabe3e2b898/scratchpad/triplet
mkdir -p $OUT
G="MLX_METAL_K3_AFFINE6_Q3_TRIPLET=1 MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V3=1"
for i in 1 2 3 4 5 6 7 8; do
  MLX_METAL_K3_AFFINE6_Q3_TRIPLET=1 MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V3=1 \
    python3 /tmp/k3-prefetch/bench_triplet.py best$i $OUT >> $OUT/log.txt 2>&1
  MLX_METAL_K3_AFFINE6_Q3_TRIPLET=1 MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V3=1 MLX_METAL_K3_QMV_PREFETCH=1 \
    python3 /tmp/k3-prefetch/bench_triplet.py prefetch$i $OUT >> $OUT/log.txt 2>&1
done
echo TRIPLET-DONE
