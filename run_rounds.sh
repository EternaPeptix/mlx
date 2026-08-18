#!/bin/zsh
# Interleaved A/B/C rounds. Env gates latch at static init, so each config
# must be a separate process; alternating rounds + min-across-rounds makes the
# comparison robust to transient GPU contention.
OUT=/private/tmp/claude-501/-Users-jeweled/2edfb1bd-6633-4d38-b86c-aeabe3e2b898/scratchpad/rounds
mkdir -p $OUT
for i in 1 2 3 4; do
  python3 /tmp/k3-prefetch/bench_qmv.py baseline$i $OUT > $OUT/log_baseline$i.txt 2>&1

  MLX_METAL_K3_AFFINE8_ROWPAIR=1 MLX_METAL_K3_AFFINE8_CROSSROW=1 \
  MLX_METAL_K3_AFFINE6_Q3_TRIPLET=1 MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V3=1 \
    python3 /tmp/k3-prefetch/bench_qmv.py best$i $OUT > $OUT/log_best$i.txt 2>&1

  MLX_METAL_K3_AFFINE8_ROWPAIR=1 MLX_METAL_K3_AFFINE8_CROSSROW=1 \
  MLX_METAL_K3_AFFINE6_Q3_TRIPLET=1 MLX_METAL_K3_AFFINE6_Q3_TRIPLET_V3=1 \
  MLX_METAL_K3_QMV_PREFETCH=1 \
    python3 /tmp/k3-prefetch/bench_qmv.py prefetch$i $OUT > $OUT/log_prefetch$i.txt 2>&1

  echo "round $i complete"
done
echo ALLDONE
