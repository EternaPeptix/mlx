CUDA
=====

.. currentmodule:: mlx.core.cuda

.. autosummary::
  :toctree: _autosummary

  is_available

Experimental CUDA controls
--------------------------

This branch includes experimental CUDA paths with conservative eligibility
checks. Set environment variables before the first affected operation. Shapes
outside the stated scope use an existing fallback unless noted otherwise.

cuDNN SDPA with head dimension 256
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Set ``MLX_CUDA_EXPERIMENTAL_CUDNN_SDPA_HD256=1`` to let the cuDNN scaled
dot-product-attention path attempt query/key and value head dimensions up to
256 instead of 128. Both head dimensions must remain multiples of 8, inputs
must use ``float16`` or ``bfloat16``, and the GPU must have CUDA compute
capability 8.0 or newer. The variable is read once, so set it before the first
SDPA eligibility check.

This opt-in only widens MLX's eligibility check. It does not guarantee that the
installed cuDNN, CUDA toolkit, and GPU support a given graph; graph construction
can still fail on an unsupported stack. Leave it unset unless that combination
has been validated.

Sorted gather QMM
^^^^^^^^^^^^^^^^^

The optimized sorted gather-QMM path is selected automatically on CUDA compute
capability 8.0 or newer for transposed 4-bit or 8-bit QMM when the right-hand
expert indices are declared sorted. Its current specialized shape is ``M=1``
with output width divisible by 256, ``float16`` or ``bfloat16`` activations,
compatible K/group-size alignment, row-contiguous weights and scales, and no
activation broadcast across the gathered batch. Other shapes use an existing
QMM fallback.

``MLX_CUDA_SORTED_QMM_PACKED`` is intentionally disabled. Setting it to a
nonzero value makes CUDA ``gather_qmm`` fail with an error instead of guessing
a weight layout. Packed and ordinary MXFP4 arrays currently have the same
public shape and dtype, so the legacy process-global flag cannot identify
which physical layout an individual array uses. Keep it unset. The packed path
must remain fail-closed until arrays carry an explicit, verifiable layout
marker.
