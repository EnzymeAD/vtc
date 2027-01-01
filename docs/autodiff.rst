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
For fresh gradients, initialize the buffers to zero before each launch.
Set each output gradient buffer to the required seed before each launch.
An ordinary store consumes and clears the seed at the written address.
Masked stores leave the other seed values unchanged. An output named in
``saved_output_args`` keeps both its forward value and its incoming seed.

For a floating-point ``tl.atomic_add``, each participating value receives the
destination seed. The previous destination value also contributes to the
result, so its seed stays in the buffer. Reverse mode currently supports
atomic addition when the returned old value has no active uses. The order
of competing updates is unavailable to the reverse pass.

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

   autodiff(add_kernel, zeroed_grad_args=("x_ptr", "y_ptr"))[grid](
       Duplicated(x, dx),
       Duplicated(y, dy),
       Duplicated(output, doutput),
       Const(output.numel()),
       BLOCK_SIZE=1024,
   )

   # The kernel sets output to x + y.
   # The kernel adds one to dx and dy, then clears doutput.

Here ``zeroed_grad_args`` names the two inputs whose gradient buffers the
caller has already zeroed. Omit an input from this tuple when accumulating
into a prefilled buffer. A gradient that starts at zero on the first launch
may already contain contributions on the second. If you run a tuning
loop yourself, reset the buffers before every trial and the final launch.

When you need only gradients, use ``DuplicatedNoNeed(output, seed)`` for a
write-only output. This reverse-mode activity still supplies a pointer pair.
Enzyme omits the primal stores and preserves the ordinary seed semantics.
For example, to repeat the gradient calculation without writing ``output``,

.. code-block:: python

   from vtc import DuplicatedNoNeed

   dx.zero_()
   dy.zero_()
   doutput.fill_(1)
   autodiff(add_kernel)[grid](
       Duplicated(x, dx),
       Duplicated(y, dy),
       DuplicatedNoNeed(output, doutput),
       Const(output.numel()),
       BLOCK_SIZE=1024,
   )

VTC checks disjoint CUDA PyTorch storage for the no-need output against
all other pointers, including gradient buffers and seeds. It verifies that
the derivative TTIR has no uses of that primal pointer before launch.
Use ``Duplicated`` when the kernel still needs that storage or the caller
needs the primal result.

A sum written only by floating-point ``tl.atomic_add(..., sem="relaxed")``
also qualifies if the kernel discards every old value. Every contributor
receives the destination seed without clearing it. This can remove a
forward product entirely from the reverse launch. VTC rejects a readback,
an ordered atomic, an unsupported address calculation or an observed old
value through any view of the omitted pointer. See ``examples/atomic_reduction.py``.

For a raw reverse launch with a CUDA PyTorch cotangent, pass
``vtc.DuplicatedNoNeed.from_seed(doutput)`` to preserve the seed and omit
the primal output. A write-only tile stored through a descriptor built
from an active pointer with ``tl.make_tensor_descriptor`` also qualifies.
A single store can borrow the seed. Two assignments to the same tile
require a private copy to consume the seed only once.
VTC uses the seed's shape and dtype for binding and
provides a disjoint placeholder. The derivative must leave the placeholder
unused. VTC can borrow an aligned, read-only seed that is disjoint
from every live derivative argument. Otherwise it uses a private copy.
A seed must still be independent of any gradient
buffer that the caller explicitly asks the kernel to update.

For a PyTorch launcher, ``vtc.torch.autograd`` automatically tries this
activity for direct ``Duplicated(outputs[i], doutputs[i])`` pairs in a VTC
reverse rule. If every output qualifies it avoids allocating full primal
scratch buffers. Otherwise it uses ordinary output storage. The binder
may be called twice and must be pure. Explicit ``arg_activities`` disable
this inference.

For these direct pairs, VTC also tells Enzyme that the caller does not
observe the outgoing shadow. If the clear is unnecessary inside the
pullback, Enzyme can omit it and its associated barrier. A program may
return early before its only store, as when skipping padding. That store
can still qualify if no path leads back to it. A repeated store may need
the zero from a later iteration.

For a constant output column, reverse mode may see a clear without a
corresponding load. It can drop the clear after proving it misses every
seed read across all programs. To drop the accompanying synchronization
it also checks that no remaining memory accesses depend on the barrier.
Explicit user barriers stay in place.

VTC borrows a contiguous incoming cotangent only when the final
derivative TTIR uses its pointer exclusively for address calculations
and loads. Each launch checks alignment and storage overlap. An argument
with no uses in the derivative does not require separate storage. For
example, if a projection is linear in ``x``, you may pass its cotangent
in both ``Duplicated(dy, dx)`` and ``DuplicatedNoNeed.from_seed(dy)``
when ``x`` and ``dy`` have matching shape, layout and dtype. VTC can
skip the copy if ``x`` is absent from the derivative and no live
argument shares the seed. The caller's cotangent stays intact in either
case. Ordinary non-atomic output stores
must be race-free across the grid.

Inside a Triton kernel, ``vtc.stop_gradient(x)`` returns the same
floating-point value but gives this use zero derivative in both modes.
Other uses of ``x`` stay active. For example, ``a * vtc.stop_gradient(a)``
has derivative ``a``. Use ``Const`` when the entire argument is passive.

Use ``vtc.saved_value(expr, saved)`` when an equivalent value of a
specific expression is already available. The reverse kernel uses
``saved`` as the primal result and propagates the incoming gradient
through ``expr`` only. It can remove a reduction whose inputs are no
longer needed. With ``fast_math=True``, a saved FP32 ``rsqrt`` can also
supply the derivative in a loop, avoiding a separate variance history.
The annotation allocates no storage. An ordinary Triton
launch and a JVP evaluate ``expr``. Both arguments must have the same
floating-point type and shape. As with any function call, both argument
expressions must be valid for the executed path. In particular, guard
reads of optional buffers.

.. code-block:: python

   total = tl.sum(a, 0)
   if REVERSE:
       total = vtc.saved_value(total, tl.load(totals + row))
   else:
       tl.store(totals + row, total)
   weight = vtc.stop_gradient(tl.sigmoid(total))
   tl.store(out + row, weight * total * total)

The caller is responsible for matching the specialization, inputs and
precision of ``saved`` on every invocation. A stale cache or a rounded
lower-precision substitute can change gradients. See
``examples/saved_value.py`` for a two-call check against FP64. Both
annotations use the default VTC compiler pipeline.

If you have already run the forward kernel, the direct reverse launcher
can use its existing outputs. For example, suppose a kernel writes a
loss and an auxiliary normalizer, and only the loss receives a gradient.

.. code-block:: python

   kernel[grid](x, loss, normalizer, BLOCK=128)
   dx = torch.zeros_like(x)
   reverse = vtc.autodiff(
       kernel, fast_math=True, zeroed_grad_args=("x",),
       saved_output_args=("loss", "normalizer"),
   )
   reverse[grid](
       vtc.Duplicated(x, dx),
       vtc.Duplicated(loss, dloss),
       vtc.Const(normalizer),
       BLOCK=128,
   )

Names in ``saved_output_args`` promise that the forward has already filled
those outputs on every launch. Activity is independent. Use ``Duplicated``
for a result with a cotangent and ``Const`` for a passive result. The
derivative preserves the output and the incoming cotangent. Omit the name
for an ordinary reverse launch. A saved value must come from a real
output buffer, so ``DuplicatedNoNeed`` cannot supply it.

For a saved output with several column stores, the compiler can remove
clears of the incoming cotangent if the launch proves that no later read
observes a clear. A constant column may need no cotangent at all. When
the addresses overlap, the pullback can still use a private seed copy
to preserve the caller's tensor.

If an output is available only on some calls, use separate reverse launchers
with and without its name in ``saved_output_args``. For an output that has
only a seed, use ``DuplicatedNoNeed.from_seed(dy)``.

This is a tape-free form of split reverse. The launcher uses the default
combined reverse pipeline and removes stores to the declared outputs
after differentiation. Each unmasked store with a unique writer can
supply the exact stored value to the derivative. This includes distinct
rows stored by an unrolled program when the launch proves all stores
disjoint. Other required values are recomputed.
For instance a rounded BF16 output cannot replace an FP32 intermediate.
With ``fast_math=True``, a matching guarded FP32 log-sum-exp can replace
the row maximum as the normalization shift. VTC still sums the shifted
exponentials because the stored log-sum-exp can be rounded. No new
forward return, tape argument or cache policy is required.

Selected FP32 or FP64 log probabilities can share a shifted log
normalizer. With ``fast_math=True``, VTC can detach the shift in
each score and its normalization when the raw log is a passive
saved output. Use ``Duplicated`` to seed that output if its own
derivative is needed. VTC will then keep the shift active.

For normalization, an unrounded saved row mean can replace the scaled
sum even when centering occurs before the mean store. With
``fast_math=True``, a saved FP32 reciprocal standard deviation
``r = rsqrt(z)`` also lets the pullback use ``r * r`` for ``1 / z``.
This assumes finite, positive ``z`` and can change rounding. A matching
``1 / sqrt(z)`` can also reuse the saved inverse in the pullback. For
the guarded derivative, either sign of infinity in the saved inverse
selects the zero derivative at ``z == 0``. The derivative still reduces
the incoming gradient across the row.

The caller is responsible for matching the inputs, specialization, grid
and output contents of the forward. VTC cannot check for stale values.
Use separate CUDA PyTorch storage for each saved output and seed. Active saved
output pairs must be contiguous with matching shape and dtype. A saved argument
must be a write-only output of the primal. In-place updates, reads and
pointer escapes are unsupported. Use the direct launcher for this API.
``vtc.torch.autograd`` supplies output placeholders to its reverse binder.

Gradient precision
------------------

For a read-only CUDA PyTorch input in FP16 or BF16 you can provide
an FP32 destination directly. The default reverse pipeline infers the
gradient precision from the second tensor in ``Duplicated``.

.. code-block:: python

   dw = torch.zeros_like(w, dtype=torch.float32)
   reverse[grid](vtc.Duplicated(w, dw), vtc.DuplicatedNoNeed.from_seed(dy), width)
   grad = dw.to(w.dtype)  # only if the caller wants a narrow result

This keeps input loads in the original precision. Additive pointer and
tensor descriptor updates accumulate in FP32 across programs. The
compiler can also remove a final cast back to the input dtype on the way
to the update. With ``fast_math=True``, a matched local broadcast sum
can accumulate in FP32. The precision of other intermediate operations
still depends on the primal and its derivative.

Use the same shape and element strides for both tensors. The destination
must be 16-byte aligned in disjoint storage. VTC rejects unsupported
accesses such as reading a seed through the widened pointer, using an
atomic result, or passing the pointer to an unknown operation. JVPs,
output seeds and custom pipelines require matching types. The ordinary
accumulation and ``zeroed_grad_args`` rules apply. See
``examples/gradient_precision.py`` for an accumulation across two launches.

On CUDA, VTC checks PyTorch gradient buffers for disjoint storage before
specializing the post-AD ``enzyme-triton-opt`` pass. For a tuple grid, VTC
supplies upper bounds on all three program axes. With ``zeroed_grad_args``
or ``saved_output_args``, VTC resolves callable grids before specialization.
For dense rows with a runtime stride it can supply the exact row width and column tile
count. VTC also specializes on exact runtime i32 arguments matching
multidimensional gradient shapes or the outer strides of contiguous
gradients. For instance, a contiguous ``(2, 5, 32)`` tensor can supply
a batch stride of 160. A launch with stride 128 uses a different
specialization so the compiler can detect overlapping rows. The known
values can tighten a power-of-two grid bound. Launches with 10 or 11
programs on an axis can share a bound of 11 if the row stride 11 occurs
in the specialization key. A launch with 12 programs needs a larger
bound so the compiler can see possible overlaps. These facts let the
compiler reason about batch and sequence offsets. For example, if a scan visits
``min((T + 63) // 64, cap)`` tiles, a known sequence length ``T`` can
also establish the loop bound.

The same analysis can handle a clipped final tile. For instance,
``lane < min(64, length - start)`` bounds the lane by both the tile
width and the remaining row length. When those bounds exclude overlap
across rows, the compiler can use a masked store for the gradient. It
keeps the original mask and checks for overflow before using a bound.

Two successive top-level loops can update the same gradient tile without
atomics when one program owns every overlapping address. Within each loop,
the compiler checks that distinct sites, iterations and active lanes write
distinct elements. It inserts a program barrier before the later loop so
the lanes can safely read each other's stores. For a zeroed gradient, the
first write can skip the load. The later loop reads the partial gradient
and adds its contribution. For a prefilled gradient, both loops add to
the existing values.

For LayerNorm and RMSNorm, each row in a tile contributes to the same
FP32 weight gradient. When the pointer is broadcast and the mask is
uniform along that axis, the default reverse pipeline sums the rows
locally before the atomic add. For example, a program handling 32 rows
makes one update per feature. Other programs can still update the same
feature. The local sum changes rounding and may handle subnormal inputs
differently from CUDA global atomic additions.

In a causal loop, several programs can contribute to one FP16 or BF16
gradient tile. When the compiler proves a triangular access pattern, it
can give each tile to one program. That program recomputes the contributions,
accumulates them locally and writes the result once in the same launch.
This changes the summation order. All loads needed for recomputation must
be safe to repeat. For example, a seed that another program clears blocks
the rewrite. Use ``DuplicatedNoNeed.from_seed`` for a write-only output
when you want to preserve its seed. Unproven shared updates stay atomic.

For a weighted shift within a sequence, the program that owns an input
gradient can gather the next token's seed and apply the weight locally.
This requires a read-only seed and a weight that no program can modify.
A disjoint write-only output, including one in ``saved_output_args``, does
not interfere with the weight. A possible alias still blocks the gather.

For fresh, zeroed FP16, BF16, FP32 and FP64 gradients, one writer can
store the contribution directly. FP64 requires a single update per
element across the entire launch. The store preserves subnormals and
maps negative zero to positive zero, matching addition to positive zero.
Direct ``vtc.autodiff`` launches preserve existing
gradients by default. For disjoint FP16, BF16 (SM80 and newer) and FP32 buffers with
one writer, the compiler can replace an atomic with an ordinary load,
addition and store. The addition preserves the input rounding and the
subnormal behavior of CUDA global atomic adds for each type.
For a fresh row with a single owner, up to two earlier scalar updates
can be combined with the dense store. Each addition rounds in program
order even when the indices coincide. For a uniform FP16 or BF16
update with no bounds mask, VTC can check the column at runtime
and keep all atomic additions for an off-row index.
Both paths preserve the primal inputs. The single-writer proof covers
one launch. Synchronize other streams before accessing these gradient
buffers. If concurrent launches rely on atomic accumulation, use an
explicit pass pipeline without gradient specialization.

To keep seed consumption in the generated kernel while omitting the
primal output, bind ``DuplicatedNoNeed(outputs[i], doutputs[i])``
explicitly. The PyTorch wrapper supplies a private seed. Direct launches
with ``Duplicated`` or the two-argument ``DuplicatedNoNeed`` constructor
retain their ordinary seed-clearing semantics.

Reverse mode differentiates the TTIR entry function directly.
It does not need ``tensor_shape``. The argument remains available for forward mode.
The Enzyme-JAX build must include the Triton reverse rules and the
``remove-unnecessary-enzyme-ops`` pass. Unsupported operations cause a compilation error.

Autotuning
----------

Pass a Triton autotuner directly to ``autodiff`` or ``fwddiff``. Apply
``@triton.autotune`` immediately above ``@triton.jit``. For example,

.. code-block:: python

   @triton.autotune(configs=[triton.Config({"BLOCK": b}) for b in (128, 256)], key=["n"])
   @triton.jit
   def square(x, y, n, BLOCK: tl.constexpr):
       i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
       a = tl.load(x + i, mask=i < n, other=0.0)
       tl.store(y + i, a * a, mask=i < n)

   reverse = vtc.autodiff(square, fast_math=True)
   grid = lambda meta: (triton.cdiv(meta["n"], meta["BLOCK"]),)
   reverse[grid](vtc.Duplicated(x, dx), vtc.DuplicatedNoNeed.from_seed(dy), x.numel())

Triton tunes each derivative independently with its own key and
activity and dtype information. ``reverse.best_config`` gives the selected
configuration. To use a different search space, apply
``triton.autotune(configs=reverse_configs, key=["n"])(square.fn)`` and
pass that tuner to VTC. The callable grid sees the primal arguments and
each candidate's meta-parameters.

VTC uses private PyTorch derivative buffers during tuning and resets
them before each trial. This includes prefilled gradients and output
seeds that a store consumes. Temporary storage can be as large as the
original backing allocations, including for views. Only the selected
launch updates the caller's derivative buffers. As on a fixed launch,
the caller initializes any ``zeroed_grad_args`` and supplies seeds.
Triton's ``reset_to_zero``, ``restore_value`` and config hooks still apply
to the primal arguments. Use ``restore_value`` for in-place primal inputs
that must be restored between trials. A custom timer may switch streams,
so VTC synchronizes the caller's CUDA stream before each such timing
run on a cache miss. See ``examples/autotune.py`` for two consecutive
accumulations.

Strong zero
-----------

Both ``autodiff`` and ``fwddiff`` default to ``strong_zero=False``. Set
``strong_zero=True`` to ask Enzyme to preserve zero derivative contributions
when a local derivative is undefined.

For example, ``tl.where(x > 0, tl.sqrt(x), 0.0)`` evaluates the square root
even on negative lanes. The mask gives these lanes a zero seed in reverse
mode, but dividing that seed by ``2 * sqrt(x)`` still produces NaN.
With ``autodiff(kernel, strong_zero=True)``, the square root rule returns zero
on those lanes. Positive lanes keep their usual gradient.

This option leaves primal evaluation unchanged. To keep the square root
itself in its domain, guard its input with ``tl.where(x > 0, x, 1.0)``
and retain the outer mask.

The standard pure CUDA libdevice ``__nv_rsqrtf`` call is supported in
both modes. With ``y = rsqrt(x)``, its derivative is ``-0.5 * y**3``.
Use a positive input for a finite real derivative. Identically named
functions supplied by a custom library do not acquire this rule.

Loop tapes in reverse mode
--------------------------

The default reverse pipeline can reload a tile from an immutable input
when the pullback needs it. For example, a loop that sums squared tiles can
read each tile again in reverse order, avoiding a copy in global scratch.
This optimization is called replay. If the loop transposed the tile or
rounded it from FP32 to BF16, the reverse sweep repeats those operations
in the same order. A widened tile can also be centered on a mean loaded
from a second, independently verified immutable input. Replay supports
both ``tile - scalar`` and ``scalar - tile``, preserving operand order.
A read guarded
by a loop-invariant condition can be replayed inside the same branch
when forward and reverse have matching guards. Replay never turns such
a conditional read into an unconditional one.

On targets with tensor memory acceleration, reverse mode can also replay
tiles loaded through ``tl.make_tensor_descriptor``. Pass the ordinary
pointer and shadow to ``Duplicated`` and build the descriptor before
the loop. All views of that input must be read-only. Descriptors from
the host are unsupported as active arguments. Triton may still allocate
workspace for the descriptors themselves.

On each launch and warmup, VTC checks the CUDA storage ranges of all PyTorch
tensor arguments, including inactive pointers, gradient buffers and seeds.
Only inputs with disjoint storage qualify for automatic replay. The compiler
also checks for writes and pointer escapes and must be able to reconstruct
the original load. Views sharing storage keep their tapes even if the views
cover different elements. If VTC cannot inspect every pointer, it skips
automatic replay for that launch.

VTC specializes on the eligible argument positions. Replacing a tensor with
another allocation can reuse the same compiled kernel. Introducing an alias
can select a different specialization. Launch through the VTC wrapper to
repeat these checks. If you launch a compiled Triton kernel returned by
``warmup`` directly, preserve the grid, argument specialization and storage
guarantees used at warmup.

If the output is a view of the input, a forward store can change a tile
before the reverse sweep reloads it. VTC saves the original tile in this
case. A custom pipeline can omit replay when measuring the cost of the tape.
As with ordinary Triton launches, keep accesses within the supplied storage
and prevent concurrent writes to inputs during the launch.

For remaining tapes the reverse pipeline uses Enzyme-JAX's
``lower-enzyme-triton`` pass. The pass
reserves scratch space per Triton program for the loop's constant trip count
or a proven upper bound. Each program reads only the iterations it executed.
For example, a loop over ``range(tl.minimum(n, 4))`` that saves one 64-element
FP32 tile per iteration reserves 1 KiB per program, even if ``n`` is smaller.

For a rectangular loop nest, the pass multiplies the proven bounds to
reserve scratch. With at most four rows and three columns, the same tile
needs 3 KiB per program. Within each program, slot ``i * cols + j`` uses
the actual inner trip count ``cols``. The loops retain their runtime bounds.
Compilation fails for unbounded dimensions or a tape containing separate
allocations for individual rows.

Triton requests scratch at launch. vtc respects an allocator registered with
``triton.set_allocator``. Otherwise it uses PyTorch on the current device for
that launch only. Without PyTorch, register a Triton allocator before launch.
Warming up a kernel does not allocate the tape.

Choosing the AD pass pipeline
-----------------------------

By default VTC runs Triton's TTIR optimizer on the primal before Enzyme and
on the extracted public derivative. It runs inlining, canonicalization, Triton
combine and broadcast reordering, CSE, sparse conditional constant propagation,
generic and Triton LICM, loop-aware CSE, annotated loop unrolling, a final
canonicalization and CSE, and dead symbol elimination. Triton's ordinary
backend TTIR stage precedes all four placements.

The `vtc-bench TTIR study <https://github.com/vimarsh6739/vtc-bench/tree/main/benchmarks/ttir_study>`_
compares placing these native optimizations before AD, after AD, in both
places or in neither.

Inside Enzyme-JAX, both modes run ``enzyme-triton-opt`` before differentiation
and again on the cleaned-up derivative. Reverse mode runs the second pass
before lowering any remaining tapes to global scratch. For a derivative
named ``rev``, the default reverse pipeline without additional launch
facts is

.. code-block:: text

   enzyme-triton-opt,enzyme-wrap{...},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,enzyme-triton-opt{function=rev tensor-core-reduce=true},lower-enzyme-triton,canonicalize

If the default reverse pipeline leaves an Enzyme cache, VTC runs
``remove-unnecessary-enzyme-ops,canonicalize`` on that module once
more. For example, after two early exits merge, the reverse branch
can disappear while a pop of its branch index remains. This cleanup
only removes a cache when Enzyme proves it unnecessary. Live loop
storage still needs a static bound. A custom pipeline is unchanged.

The default forward pipeline is

.. code-block:: text

   enzyme-triton-opt,enzyme-wrap{...},canonicalize,enzyme-triton-opt

The optimizer folds sums along the unit axis created by ``tt.expand_dims``,
including the second reduction in a broadcast pullback. VTC passes any
disjoint argument positions to the post-AD ``enzyme-triton-opt`` invocation
as ``noalias-args``.

Before differentiation, ``CanonicalizePointerInduction`` rewrites
``p += stride`` into an address computed from ``base + i * stride``.
It matches tensor pointers with a constant scalar stride in a zero-based
loop with a signed 32-bit counter and a step of one. The final pointer
must be unused. The reverse loop can then reconstruct addresses without
saving the pointers at every iteration. Numerical recurrences still
carry their state.

Both pipelines also run ``ReduceLoopRows`` by default. If a loop accumulates
an FP32 matrix only to compute ``tl.sum(acc, axis=1)`` at the end, each
iteration can add ``tl.sum(tile, axis=1)`` to an FP32 vector. This keeps
fewer values live across iterations at the cost of more row reductions.
The matrix must start at zero and every update must allow reassociation.
The optimizer follows a carry across successive loops and requires 2 to
16 statically known iterations in total. This can change rounding even
with ``fast_math=False``. The rewrite also runs on FP32 accumulators exposed
by ``TensorCoreReduce``.

With a known launch grid and disjoint CUDA gradient buffers, VTC also
enables ``RemoveTritonAtomics`` by default after reverse AD. It replaces
atomic additions with ordinary updates for elements owned by one program,
including updates in successive loops. It also combines shared FP32
updates along a broadcast pointer axis. These rewrites work with
``fast_math=False`` and with prefilled gradients.

A differentiated in-place overwrite first reads its incoming gradient.
When each address has one writer, VTC can replace a clear followed by a
relaxed addition at the same address with a single store. The read, clear
and addition must share a mask, with no other accesses to the gradient.
Pass the incoming gradient as usual. It need not start at zero.

With ``fast_math=True``, the CUDA pipeline can also combine a rank-one
tile of FP32 gradient additions or FP64 additions to a fresh gradient
when every lane addresses the same element. For example, a flattened
gather from ``x[i // 256]`` can have 128 lanes per program. The compiler
checks the index over the full grid, including masked lanes. A program
with no active lanes skips the update. A local reduction can change
rounding. FP32 additions retain CUDA global atomic flush-to-zero behavior.

Transform schedules can use the same patterns in a single
``transform.apply_patterns`` block. For example, given a handle to the
derivative and a launch-wide disjointness guarantee for argument 0,

.. code-block:: text

   transform.apply_patterns to %derivative {
     transform.apply_patterns.enzyme_triton.fold_expanded_sum
     transform.apply_patterns.enzyme_triton.replay_immutable_load <function = "rev", noalias_args = [0]>
     transform.apply_patterns.enzyme_triton.tensor_core_reduce <function = "rev">
   } : !transform.any_op

The same prefix also provides ``detach_softmax_shift``,
``store_zeroed_gradient`` for dense rows and ``remove_atomics`` for general
tiles. A custom schedule must supply its own argument guarantees, including
the three grid bounds and the disjoint gradient pointers for ``remove_atomics``.
Only list gradients known to start at positive zero in ``zeroed_args``.
Supply exact i32 values as index and value pairs in ``gradient_constants``.

Per-kernel optimization options
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The default reverse pipeline runs ``TensorCoreReduce`` on the combined
kernel. It follows an FP16 or BF16 loop accumulator to its own yield.
For a matched update such as ``acc = alpha * acc + beta * dot(A, B)``,
the dot uses low-precision inputs and the scales and running sum use
FP32. The rewrite also handles a pair of dots, an FP32 gate and a
directly following lane sum. For a matched intermediate expression such
as ``dot(dO, V.T) + dZ``, the dot takes low-precision inputs and the
addition uses the FP32 result directly. A diagonal dot that initializes
a reduction also adds any existing gradient in FP32.

With the CUDA gradient information described above, the pass also
matches dot contributions to relaxed atomic adds and additive tensor
descriptor reductions before checking for single writers. It can follow
an inverse transpose on a weight gradient. For an FP32 destination,
one or two matched dots can
feed the update directly in FP32. For an FP16 or BF16 destination,
the final conversion stays in place. In a recurrent scan, two products
such as ``state @ V.T`` and ``scale * (K.T @ state)`` can use a rounded
copy of the same state for both dots. The loop still carries the state
in FP32. The scaled product can also be added to a seed. A second
pair can share the resulting adjoint between a gradient update and
the next state. External buffer types stay the same.

With ``fast_math=True``, the pass also recognizes the two pullbacks of
``A @ (B * scale)``. If one dot already uses a rounded copy of the FP32
seed, the second dot can use the same precision. A custom pipeline
enables this with ``narrow-paired-dot-inputs=true`` in addition to
``tensor-core-reduce=true``. Both derivatives of the scaled operand
use its FP32 accumulator. The same rule applies to
``A @ where(mask, B * scale1 * scale2, 0)`` if the masked product
feeds only supported gradient sums. The mask still zeros inactive lanes.
For a masked product such
as ``where(mask, dO @ X.T, 0)``, the pass can recover two promoted FP16
or BF16 inputs while keeping the original rounding before the mask.

This changes rounding. A genuinely FP32 operand rounded to FP16 can
underflow or overflow. A matching forward loop inside the combined kernel
can also change its result. Check the primal and cotangent ranges.
Omit ``tensor-core-reduce`` from a custom pipeline to avoid dot narrowing.
To also preserve the original row accumulation order, omit
``enzyme-triton-opt`` from that pipeline.

.. code-block:: python

   # VTC checks whether K and V can be reloaded on each launch.
   reverse = autodiff(attention_stream)
   fresh = autodiff(attention_stream, zeroed_grad_args=("Q", "K", "V"))
   softmax_vjp = autodiff(softmax, fast_math=True)

For ``attention_stream``, the default reverse pipeline can reload K and V
tiles when their CUDA allocations are disjoint from all other arguments
and the compiler verifies that the kernel only reads them. If K and V are
views into one packed allocation, VTC keeps their saved tiles. See
`Loop tapes in reverse mode`_.

* ``zeroed_grad_args`` promises that the gradient buffers of the named
  ``Duplicated`` inputs contain positive zero before every reverse launch.
  Use the primal argument names. In the example these identify dQ, dK
  and dV at positions 1, 3 and 5. VTC can skip loading the old value on
  the first proven exclusive write. Keep the zero initialization
  because shared updates can still use atomics and masks can leave elements
  unwritten. This option neither allocates nor clears memory.
* ``fast_math`` defaults to ``False``. It lets ``fwddiff`` and ``autodiff``
  treat the stabilizing maximum as constant when a softmax or log-softmax
  normalizes over the same axis. Use it for finite logits. For a matched
  FP32 or FP64 log-softmax, reverse mode computes ``dy - exp(y) * sum(dy)``
  from the normalized log probabilities ``y``. A matching ``exp2`` and
  ``log2`` pair uses ``exp2(y)``. In a loop this can save recomputation
  at the cost of storing a full tile per normalization. Both rewrites can
  change derivative rounding. Separate uses of the unnormalized weights
  prevent the match. For a row-wise online log-sum-exp without empty-row
  guards, the first tile must have a finite logit in every row. The
  running mass must only feed the normalization. A separately returned
  maximum keeps its own derivative.

  Fast math also recognizes a local FP32 log-sum-exp, including a
  single inlined tile, and independent row normalizations sharing a
  loop. For an elementwise FP32 or FP64 log-sum-exp, the addition
  tree must mirror the maxima over the same inputs and use a
  consistent exponential and logarithm base. A zero shift can guard
  an all-negative-infinity state. Mask unreachable states and use
  ``strong_zero=True`` when zero seeds must suppress undefined
  intermediate derivatives.

  In online attention, both modes can omit the derivative of the
  running maximum when it rescales the weighted sum and the mass by
  the same factor. The outputs must normalize by that mass, optionally
  also computing log-sum-exp. Empty tiles need a guard against subtracting
  two negative infinities. If a row mask replaces the denominator with
  one, the stores of the quotient and log-sum-exp must exclude the
  same rows. A separate active use of the maximum or mass prevents
  this optimization. In forward mode a write-only ``Const`` output
  can receive the raw mass. Use ``Duplicated`` to request its tangent.
  The value dot can consume FP16 or BF16 weights, or FP32 weights with
  ``ieee`` or ``tf32x3`` precision. Rounding can change the derivative.

  For a direct FP32 or FP64 tensor sigmoid, both modes can replace
  ``1 / (1 + exp(-x))`` with a bounded exponential before differentiation.
  This avoids an infinite intermediate for large negative inputs.
  For ``z = exp(-abs(x))``, the slope is ``z / (1 + z)**2``, even when
  the primal rounds to one. The exponential can serve both the value
  and the derivative. FP64 can also share the reciprocal. These
  transformations can change primal rounding.

  After forward AD, a matched RMS normalization that widens FP32
  inputs to FP64 can reduce the sum of squares and the tangent dot
  product together. The primal and tangent share the reciprocal of
  the integer width. For ``r = rsqrt(mean(x*x) + eps)``, the tangent
  is ``-mean(x*dx) * r**3`` when ``eps`` is constant. If this tangent
  only scales ``x``, the compiler can reuse ``x*r`` and multiply by
  ``-mean(x*dx) * r**2``. Requesting the tangent of ``r`` itself keeps
  all three factors of ``r``. Accumulation stays in FP64.
  The compiler can add matching row fragments
  before reduction, changing the summation order. Use finite inputs,
  positive widths, nonnegative epsilon and positive stabilized mean
  squares. Both the primal and tangent can round differently.

  Before forward AD, ``fast_math=True`` can expand an IEEE FP32 dot into
  outer products when both operands load the same one to four coordinates
  along the contraction axis and zero-mask at least three quarters of it.
  This avoids three padded dots in the product rule. The change in
  accumulation order can affect both primal and tangent rounding.

  In reverse mode, ``fast_math=True`` can tile a large IEEE FP32 dot over
  the contraction dimension. Each iteration loads 16 consecutive
  coordinates with their original masks and carries the FP32 accumulator.
  Two projections that share a weight tile can share that load in the
  loop. This reduces the number of straight-line multiply-add instructions
  and live registers. The compiler keeps the FP32 inputs and visits the
  coordinates in order. Splitting a dot can still change rounding on
  backends that regroup partial sums. This schedule skips volatile loads,
  intervening writes and TF32 dots.

  In a reverse loop, ``fast_math=True`` can reuse a strict forward
  exponential when the only use of a private slot is to compute that
  exponential again. The slot holds the result instead of the input.

  For two-term log-sum-exp recurrences, ``fast_math=True`` lets the
  reverse sweep reuse the two centered exponentials computed in the
  forward sweep. They replace the original arguments in private loop
  storage. A negative infinity in the first slot marks lanes where
  both terms were absent. This requires matching reads and writes in
  both sweeps and no reverse use of the original values outside the
  matched expression. It adds no scratch space or caller arguments.

  A uniformly scaled difference of two probability rows sums to zero
  in real arithmetic. With ``fast_math=True``, reverse mode can drop the
  corresponding log-softmax normalization correction. It checks both
  stable normalizations and requires a scalar scale across the full
  support of both rows. A seed mask must match both loads with negative
  infinity padding. This assumes finite active logits and permits
  different rounding. A partial-row loss still needs its correction.

  With ``fast_math=True``, the reverse CUDA pipeline can widen the
  final FP16 or BF16 sum feeding a shared FP32 gradient update. For
  example, when a parameter is cast to BF16 and broadcast over a tile,
  each BF16 contribution can be widened before summing the tile.
  This keeps the rounding of the individual contributions and improves
  accumulation precision. The pointer types stay the same.

  For an isolated pointwise gradient sum, fast math can also keep
  multiple FP32 contributions in FP32 through the product rule and
  round once at the final FP16 or BF16 update. The original low
  precision powers keep their rounding. For FP32 or FP64 products
  such as ``(x * c) * x``, reverse mode can reuse a common product or
  combine both derivative terms using ``2 * c``. Independent terms
  such as ``(s * x) * c`` and ``(s * y) * c`` can share ``s * c``.
  For successive powers, the derivative can reuse the existing powers
  of the input. For example, the pullback of ``(x * x) * x`` can add
  ``3 * (seed * (x * x))`` to a gradient. In a gradient sum, terms
  ``a * x`` and ``b * x`` can become ``(a + b) * x``, including when
  other terms separate them. These rewrites can change derivative
  rounding. Use inputs for which the intermediate sums and products
  stay in range.

  For several FP32 or FP64 homogeneous projections into
  ``DuplicatedNoNeed`` outputs, fast math also lets the compiler share
  monomials before reverse AD. For example, ``(a*x)*y*x*y`` and
  ``(b*y)*x*y*x`` can use the same ``(x*y)*(x*y)`` when ``a`` and
  ``b`` are constants. Reverse AD combines the scaled seeds before
  differentiating the product. This applies to the primal copy used
  for AD. The original forward kernel keeps its arithmetic. A projection
  may load FP16 or BF16 values, extend them to FP32 before the first
  product and round once per output on the final store. The compiler
  keeps those conversions and skips products with intermediate rounding.
  Distribution and multiplication order can change intermediate ranges
  and rounding.
  Use finite inputs with intermediate values in range. This optimization
  is disabled with ``strong_zero=True``.

  In reverse mode with CUDA gradient information, ``fast_math=True`` also
  lets ``TensorCoreReduce`` round an FP32 multiplicand carried by a loop
  or computed in its body. For example, given ``dO = dout * gate`` and a
  BF16 tile ``V``, a gradient dot ``bf16(dot(dO, fp32(V)))`` can use
  ``bf16(dot(bf16(dO), V))``. The same rule applies with the operands
  reversed or with FP16. The only use of the FP32 result must be the
  conversion back to the tile's type. The rounded product must feed a
  gradient addition, possibly through a later loop iteration.

  The dot accumulates in FP32. Other uses of ``dO``, including its use
  as an accumulator, keep the original FP32 value. The extra rounding
  can underflow or overflow, especially with FP16. Check the range of
  the multiplicand and the accuracy of the resulting gradients.

  With the same option, a rounded gradient dot can also use FP16 or BF16
  inputs when one is promoted and then negated. For example, given FP16
  tiles ``A`` and ``B``, the product ``dot(fp32(A), 0 - fp32(B))`` can use
  ``dot(A, fp16(0 - fp32(B)))``. The subtraction and accumulation stay in
  FP32. If the compiled kernel exceeds the device's shared memory limit,
  VTC retries compilation without this negated-input rewrite and caches
  the choice for that specialization. Only the selected kernel launches.

  In reverse mode, ``fast_math=True`` also enables load scheduling for recurrent
  loops when VTC can supply the CUDA grid and disjoint pointer arguments.
  For example, in ``h = exp(g[t]) * h + x[t]`` the next update depends on
  ``h``, but the loads of ``g`` and ``x`` can start early. The compiler groups
  as many iterations as Triton's ``num_stages`` setting requests. A loop's
  explicit ``tl.range(num_stages=...)`` takes precedence over the launch
  setting. One stage leaves the loop rolled. Tune ``num_stages`` in the
  backward kernel's ``triton.Config`` alongside ``num_warps``. The compiler
  preserves recurrence order and seed clears, but unrolling can change
  reduction rounding and increase register pressure.

  A matrix product after a reverse loop can also delay its immutable
  inputs until the loop finishes. This can avoid keeping entire tiles
  in registers throughout the loop.

Each configuration has a separate compilation cache entry.

Use the pinned compiler wheel for both modes. A missing default pass fails
compilation even for kernels without a tape.

Replacing the pipeline
~~~~~~~~~~~~~~~~~~~~~~

``pass_pipeline`` replaces the complete Enzyme-JAX pass sequence for one
``autodiff`` or ``fwddiff`` kernel and skips VTC's two extra native TTIR
optimization steps and automatic replay. Triton's ordinary backend TTIR stage
still runs.
An explicit pipeline cannot be combined with the ``enzyme-triton-opt`` options above.
Write the literal ``enzyme-wrap{...}`` where differentiation should happen.
VTC fills in the specialized kernel signature, launch activities and
``strong_zero`` setting.
All other text goes to the MLIR pass manager. If a pass reads an external
file, include its content hash in the filename for cache invalidation.

For a custom reverse pipeline that needs a tape, include the lowering and
cleanup explicitly. To run a custom Enzyme pass specifically on the primal
TTIR before forward AD, nest it inside
``enzymexla_tt_ext.module(builtin.module(...))`` to reach the Triton module
in the forward call wrapper.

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
