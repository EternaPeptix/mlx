# Current-lineage K3 packed affine8 Q3 widths

Date: 2026-08-16

Status: **offline exact native prerequisite; default-off; no throughput credit and
no live action.**

## Frozen implementation identity

- Native MLX parent: `b5e6d4896fcc83e1c7933b552a2d3d6f820a21c4`
- Implementation commit: `14a522c819d9ee9a8aa5d3c8298f4d94693aaca3`
- `mlx/backend/metal/quantized.cpp` SHA-256:
  `d827366f48d62cf1b99cd64f58761575b8cb79fefa2767b52178c11fdeecaa7a`
- `python/tests/test_k3_affine8_q3_packed.py` SHA-256:
  `2e2a099b972ea3c5e6370cb844e5ed0efae7d4df5e592f12ea2dda399684e65f`

The implementation is an additive semantic port of the previously exact
`287f5106f142dce82be83f228fe3f19e97c5344e` packed-width admission onto the
current native Q4-receipt lineage. It changes no Metal arithmetic. It extends
the existing strict `MLX_METAL_K3_AFFINE8_Q3_TRIPLET=1` shape gate for
`B=1, M=3, K=7168`, affine8/group64/U32 weights and BF16 input/metadata to the
authoritative packed output widths `4480`, `6144`, and `10624`.

Widths 1, 2, 4, and 8, flat M3, neighboring output dimensions, affine6, and all
other layouts remain on their prior path. The selector remains strict `0|1`
and default-off.

## Fresh local build and verification

The candidate was rebuilt from this exact source with CPython 3.13 and the
local Xcode 26.5 Metal toolchain. The test-only static binary identities were:

- CPython core SHA-256:
  `9874a14681b40806415f244382115b19dd09458aed56d030d2af23bc58dd36cb`
- metallib SHA-256:
  `b9977109c74d33eaa320c80a02319db456cdb21c577276bd27b0f6f69b2a302f`
- device: Apple M3 Max, `applegpu_g15s`

Results:

- complete `python/tests/test_k3_*.py` Metal set: **13/13 passed**;
- Q4 dispatch-receipt source tests: **4/4 passed**;
- the new packed test proves exact output digests with the selector unset,
  `0`, and `1`, and uses a malformed selector to prove all three new shapes
  reach the exact native guard;
- Python compilation and `git diff --check` passed.

The repository's pre-existing C++ formatting drift prevents a whole-file
`clang-format --dry-run --Werror` claim; the new hunk is byte-identical to the
previously reviewed `287f5106` implementation.

## Economic and promotion boundary

This commit only makes the already-screened authoritative packed source layout
eligible for the current native runtime. It does not itself install a packed
parent or prove a model-path hit. The prior source-derived screen measured the
full four-projection pack at `1.4321088 ms` saved per 92-layer Q3 round. Applied
to 45 full W3 calls in the current `5684.585742 ms` control, that is an
optimistic mechanical `64.444896 ms/request` ceiling, or approximately
`22.775 tok/s`. It is not a measured current-lineage result and receives zero
frontier credit here.

The next independent gate is the additive current MLX-LM source port from
`591e11093b55b3b03f7cbc5018cd3b7d47abba4f`, followed by exact model lifecycle,
source-view invalidation, MOK-overlap, and receipt tests. No live A/B/A is
authorized while live work remains paused.
