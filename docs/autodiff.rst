Differentiating Triton kernels with vtc
=======================================

This API supports forward and combined reverse modes through the Enzyme-JAX
Python bindings. The available operations depend on the Enzyme-JAX build.

``fwddiff`` adapts a ``triton.jit`` kernel at launch time. It returns a
callable kernel object that uses Triton's normal ``kernel[grid](...)`` launch
syntax, but compiles the kernel through Enzyme-JAX's forward-mode TTIR pass. The
original ``triton.jit`` kernel is unchanged and remains callable as the primal
kernel.

``fwddiff`` follows the same argument activity style as Enzyme:

* ``Duplicated(primal, tangent)`` marks an argument as active and supplies its
  tangent value.
* ``Const(value)`` marks an argument as constant.

The generated derivative kernel receives active arguments as primal/tangent
pairs. For a vector-add kernel, the derivative launch computes both the primal
output and the tangent output:

.. code-block:: python

   import torch
   import triton
   import triton.language as tl
   from vtc import Const, Duplicated, fwddiff

   @triton.jit
   def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
       pid = tl.program_id(axis=0)
       offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
       mask = offsets < n_elements
       x = tl.load(x_ptr + offsets, mask=mask)
       y = tl.load(y_ptr + offsets, mask=mask)
       tl.store(output_ptr + offsets, x + y, mask=mask)

   x = torch.randn(1024, device="cuda")
   y = torch.randn_like(x)
   dx = torch.randn_like(x)
   dy = torch.randn_like(y)
   output = torch.empty_like(x)
   doutput = torch.empty_like(output)
   grid = lambda meta: (triton.cdiv(output.numel(), meta["BLOCK_SIZE"]), )

   fwddiff(add_kernel)[grid](
       Duplicated(x, dx),
       Duplicated(y, dy),
       Duplicated(output, doutput),
       Const(output.numel()),
       BLOCK_SIZE=1024,
   )

   # output  == x + y
   # doutput == dx + dy

To launch the original primal kernel, call it directly:

.. code-block:: python

   add_kernel[grid](x, y, output, output.numel(), BLOCK_SIZE=1024)

Reverse mode
------------

``autodiff(kernel)`` uses ``"ReverseModeCombined"`` by default.
It creates a kernel that computes the primal result and its reverse derivative
in one launch. It uses the same launch syntax as ``fwddiff``.
The only accepted modes are ``"ForwardMode"`` and ``"ReverseModeCombined"``.
``fwddiff(kernel)`` is equivalent to ``autodiff(kernel, mode="ForwardMode")``.

Both functions also support decorator syntax. Put ``@autodiff`` or ``@fwddiff``
above ``@triton.jit``. To supply options, use parentheses, for example
``@fwddiff(tensor_shape=(1024,))``. The decorated object exposes the original
JIT kernel through its ``primal`` property.

Use ``Duplicated(primal, gradient)`` for each active pointer argument.
The derivative kernel adds input gradients to the supplied buffers.
Initialize these buffers to zero unless you want to add to existing gradients.
Set each output gradient buffer to the required seed before each launch.
The derivative kernel reads these seeds and clears them at stored addresses.
Masked stores leave the other seed values unchanged.

By default, Triton runs loop-invariant code motion
on the primal TTIR. For example, a dot product of two fixed vectors can move
outside a time loop before Enzyme builds its gradient. Common subexpression
elimination runs after the derivative cleanup.

Use ``Const(value)`` for inactive pointers and scalar arguments.
Reverse mode currently supports gradients in pointer buffers only.
It does not return scalar gradients or a separate backward kernel.
Use separate storage for primal values and gradient buffers.

For the vector-add kernel above:

.. code-block:: python

   from vtc import autodiff

   dx = torch.zeros_like(x)
   dy = torch.zeros_like(y)
   doutput = torch.ones_like(output)

   autodiff(add_kernel)[grid](
       Duplicated(x, dx),
       Duplicated(y, dy),
       Duplicated(output, doutput),
       Const(output.numel()),
       BLOCK_SIZE=1024,
   )

   # The kernel sets output to x + y.
   # The kernel adds one to dx and dy, then clears doutput.

Reverse mode differentiates the TTIR entry function directly.
It does not need ``tensor_shape``. The argument remains available for forward mode.
The Enzyme-JAX build must include the Triton reverse rules and the
``remove-unnecessary-enzyme-ops`` pass. Unsupported operations cause a compilation error.

Loop tapes in reverse mode
--------------------------

When the pullback needs values from earlier loop iterations, the default
reverse pipeline uses Enzyme-JAX's ``lower-enzyme-triton`` pass. The pass
reserves scratch space per Triton program for the loop's constant trip count
or a proven upper bound. Each program reads only the iterations it executed.
For example, a loop over ``range(tl.minimum(n, 4))`` that saves one 64-element
FP32 tile per iteration reserves 1 KiB per program, even if ``n`` is smaller.
Compilation fails when the pass cannot bound the tape.

Triton requests scratch at launch. vtc respects an allocator registered with
``triton.set_allocator``. Otherwise it uses PyTorch on the current device for
that launch only. Without PyTorch, register a Triton allocator before launch.
Warming up a kernel does not allocate the tape.

Choosing the AD pass pipeline
-----------------------------

``pass_pipeline`` replaces the complete Enzyme-JAX pass sequence for one
``autodiff`` or ``fwddiff`` kernel. Write the literal ``enzyme-wrap{...}``
where differentiation should happen. vtc fills in its options from the
specialized kernel signature and the activities supplied at launch. All other
text goes to the MLIR pass manager, including ordinary pass options in braces.

By default VTC runs Triton's TTIR optimizer on the primal before Enzyme and
on the extracted public derivative. It runs inlining, canonicalization, Triton
combine and broadcast reordering, CSE, sparse conditional constant propagation,
generic and Triton LICM, loop-aware CSE, annotated loop unrolling, a final
canonicalization and CSE, and dead symbol elimination. Triton's ordinary
backend TTIR stage precedes all four placements.

The pass placement ablation lives in the `vtc-bench TTIR study <https://github.com/vimarsh6739/vtc-bench/tree/main/benchmarks/ttir_study>`_. Its harness
uses the same optimizations and Enzyme cleanup for every measurement.
Supplying an explicit ``pass_pipeline`` replaces the default sequence with the
custom Enzyme pipeline. The default and custom versions use separate cache
entries. If a pass reads an external file, include its content hash in the
filename.

Inside Enzyme-JAX, both modes run ``enzyme-triton-opt`` before differentiation
and again on the cleaned-up derivative. Reverse mode runs the second pass
before lowering any remaining tapes to global scratch. The
default reverse pipeline is

.. code-block:: text

   enzyme-triton-opt,enzyme-wrap{...},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,enzyme-triton-opt,lower-enzyme-triton,canonicalize

The default forward pipeline is

.. code-block:: text

   enzyme-triton-opt,enzyme-wrap{...},canonicalize,enzyme-triton-opt

The optimizer folds sums along the unit axis created by ``tt.expand_dims``,
including the second reduction in a broadcast pullback. It preserves gradient accumulation,
the precision of dot products and all input snapshots by default.

For a reverse kernel with immutable inputs, you can replace the **second**
``enzyme-triton-opt`` in a custom pipeline with, for example,

.. code-block:: text

   enzyme-triton-opt{function=revdiffeattention_stream readonly-args=2,4}

This example refers to the generated signature
``(Q, dQ, K, dK, V, dV, O, dO)``. The zero-based indices designate K and V.
The compiler can replay matching loads from those arguments during the
reverse loop, eliminating the corresponding tapes. Only use this option
if the memory remains unchanged throughout the launch, including through
aliases or writes by other programs. The compiler rejects visible writes
through the designated arguments. The caller must rule out hidden aliases.
Unmatched loops keep their original tapes.

The experimental ``allow-fp16-dot=true`` option also requires a named function.
It permits rounding FP32 inputs of selected promoted dot products to FP16
while accumulating in FP32. This can change gradients, especially when the
cotangent is very small. Validate it on your workload before using it.

Use the pinned compiler wheel for both modes. A missing default pass fails
compilation even for kernels without a tape.

For a custom reverse pipeline that needs a tape, include the lowering and
cleanup explicitly. To run a custom Enzyme pass specifically on the primal
TTIR before forward AD, nest it inside
``enzymexla_tt_ext.module(builtin.module(...))`` to reach the Triton module
in the forward call wrapper. The `scheduled softmax benchmark <https://github.com/vimarsh6739/vtc-bench/blob/main/benchmarks/ttir_study/scheduled_softmax.py>`_ demonstrates both JVP and VJP.

vtc extracts the differentiated entry after running the pipeline. Custom
passes must leave it self-contained and preserve its launch signature.

Installation
------------

VTC requires the Triton-enabled Enzyme-JAX build pinned in
``pyproject.toml``. With Git and Bazel installed, activate your Python
environment and run from the VTC checkout.

.. code-block:: bash

   python scripts/install_enzyme.py
   python -m pip install .

Pass ``--uv`` to the script to install the compiler with uv. If you already
have the matching wheel, use ``python -m pip install --find-links /path/to/wheels .``
instead of building it.

vtc calls ``enzyme_ad.jax.enzyme_call.run_pass_pipeline`` to transform the
TTIR. Enzyme-JAX is loaded when you first use autodiff. The wheel's Python
package also imports JAX, but the transformation takes MLIR text, not JAX arrays.

When vtc cannot infer the tensor shape used by Enzyme's wrapper module, pass
``tensor_shape`` to the ``fwddiff`` adapter:

.. code-block:: python

   diff_kernel = fwddiff(kernel, tensor_shape=(1024,))
   diff_kernel[grid](...)
