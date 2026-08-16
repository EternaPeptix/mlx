# K3 affine8 Q3 native dispatch receipt

Date: 2026-08-16

Status: **offline diagnostic prerequisite; strict default-off; no throughput
credit and no live action.**

## Frozen source identity

- Branch: `codex/k3-q3-native-dispatch-receipt-v1`
- Frozen parent: `c75c747067cb05735e4181d14afd21e4d362c4d2`
- Implementation commit: `b2948c83ef59b28afb6c40dc0fb79abcc30ab491`
- Implementation tree: `43b060375a325b1d5c57315f09569185172be819`
- `mlx/backend/metal/quantized.cpp` SHA-256:
  `0ce1cd142a49e8fff25eccd315cbb157d66daa5dc0997c86c94270269a84cb64`
- `mlx/backend/metal/k3_dispatch_receipt.h` SHA-256:
  `9a1d79787fc5a07d0eca4af54369f9b68624666d8f9b2bf50f2df8d00ec1b70f`
- source guard SHA-256:
  `47d9c82b1019f4753e267864ee138faaf7c7f4681d923d283ff05470adac1e2a`
- runtime guard SHA-256:
  `82c0ff1dc32dd5fe36d6d438bda4825d1eee0d0bc24bec211abebd152b31b1d4`

The implementation is an additive child of the frozen current packed-Q3
native prerequisite. It changes no Metal kernel or quantized-matmul arithmetic.

## Contract

`MLX_METAL_K3_AFFINE8_Q3_DISPATCH_RECEIPT` is cached on first eligible native
Q3 dispatch, accepts exactly `0` or `1`, defaults off, and is independent of
`MLX_METAL_K3_AFFINE8_Q3_TRIPLET`.

When both selectors and the existing affine/group/geometry guard admit the
native width-three branch, relaxed process-local atomics record:

- all affine8 Q3 triplet selections;
- the `N=4480` packed projection subset;
- the `N=6144` packed projection subset; and
- the canonical full packed front at `N=10624`.

The default-visible C ABI is:

```text
mlx_k3_affine8_q3_triplet_dispatch_count
mlx_k3_affine8_q3_triplet_dispatch_count_n4480
mlx_k3_affine8_q3_triplet_dispatch_count_n6144
mlx_k3_affine8_q3_triplet_dispatch_count_n10624
mlx_k3_affine8_q3_triplet_reset_dispatch_counts
```

The increment is inside the pre-existing `mode=affine`, bias-present,
group-size 64, bits 8, BF16, `B=1`, `M=3`, exact-shape, specialization-enabled
guard and immediately precedes the selected native helper. The receipt is not
consulted on generic or nonmatching paths. The inherited Q4 counter and all
other dispatch paths are unchanged.

## Offline verification

- Q3 source guards: **5/5 passed**.
- Inherited Q4 source guards: **4/4 passed**.
- Python compilation and Ruff checks passed for both new tests.
- `git diff --check` passed.
- `quantized.cpp` compiled with the existing Release C++ flags against the
  frozen local dependency set, without network access.
- A temporary local relink exported all five symbols under `nm -gU`.
- The focused Python test resolved the exact regular, non-symlink sibling
  `libmlx.dylib`, authenticated the loaded image path, resolved all five C
  symbols through `ctypes`, and passed reset/zero snapshots.
- Device-dependent dispatch, per-width increment, malformed-selector, and
  output-exactness cases were correctly skipped because this sandbox exposes no
  Metal device.

No cluster host, network, model, service, timing, or throughput action occurred.

## Non-authoritative verification binaries

The temporary relink reused the prior accepted CPython extension, default
metallib, and untouched objects solely to test C++ compilation, symbol export,
and the Python bridge. These hashes are recorded for audit, **not deployment**:

- verification-only `libmlx.dylib`:
  `d5a57fc7e6d897ea59b1e4c9880a05e027b8e5c836f920db6ff093b7bc4d234e`
- reused CPython 3.13 core:
  `deeb6e2322508fd2dd000273b804c7401d0d86e2c8f8120d3fb6b8cf061989af`
- reused default metallib:
  `f2ca75128f3c3ef05c10b846288bf2a2c9fd84009e0b3a5d78d639818848dbc0`
- compiled candidate `quantized.cpp.o`:
  `a45af1c0ba5a1c48d27fab284ab2a1dee0a3f7ef6eaf2d5ea1659b0c444730e0`

All copied/relinked runtime output was deleted after verification and is not in
the commit. A future sealed candidate must be freshly built, hashed, and staged.
EXO must fail closed on that final exact `libmlx.dylib` SHA-256; it must not pin
or silently accept any verification-only hash above.

## Causal and promotion boundary

The canonical combined packed front is the exact `K=7168`, `M=3`, `N=10624`
call. A diagnostic candidate receipt must therefore prove, per rank and over a
closed request interval:

```text
native_n10624_delta == packed_width3_hits
```

The aggregate counter alone is insufficient because other admitted affine8 Q3
shapes can increment it. EXO should expose all four deltas, authenticate the
loaded library before reset/snapshot, fail on missing symbols or decreasing
counters, and require cross-rank agreement at begin and finish.

The counters attest branch selection, not successful GPU completion. Reset and
snapshot are only a closed interval when no concurrent request can dispatch.
Terminal barriers, packed-source lifecycle receipts, request completion, token
and cache schedule evidence, and quality parity remain separate requirements.

This diagnostic source receives zero frontier credit. Once live work is
explicitly resumed, the device-dependent canary must pass on a final sealed
bundle before any telemetry-on causal bracket. Any performance A/B/A must then
use the same source and native bundle symmetrically, with receipt telemetry off,
and retain the established completion, quality, memory, topology, and rollback
gates.
