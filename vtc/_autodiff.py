"""Differentiate Triton IR with the Enzyme-JAX MLIR passes."""

from __future__ import annotations

import functools
import hashlib
import os
import re
import sys
import tempfile
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Iterable, Protocol, Sequence, TypedDict, Unpack, cast, overload

from triton import JITFunction, knobs
from triton.language import core
from triton.runtime.autotuner import Autotuner

__all__ = ["Const", "Duplicated", "DuplicatedNoNeed", "autodiff", "fwddiff", "saved_value", "stop_gradient"]

_FORWARD_MODE = "ForwardMode"
_REVERSE_MODE = "ReverseModeCombined"
_WRAP = "enzyme-wrap{...}"
_OPT = "enzyme-triton-opt"


# Ordinary Triton launches must also be able to compile annotated primals.
# Emit markers only while tracing this thread's derivative.
_trace_mode: ContextVar[str | None] = ContextVar("vtc_trace_mode", default=None)
_SAVED_VALUE = "__enzyme_triton_saved_value"


@core.builtin
def stop_gradient(value, _semantic=None):
    """Return a Triton value with zero derivative on this use in both AD modes."""
    if _trace_mode.get() is None:
        return value
    if not isinstance(value, core.tensor) or not value.dtype.is_floating():
        raise TypeError("stop_gradient expects a floating-point Triton value")
    symbols = {(value.dtype,): ("__enzyme_triton_stop_gradient", value.dtype)}
    return core.extern_elementwise("", "", [value], symbols, is_pure=True, _semantic=_semantic)


@core.builtin
def saved_value(value, saved, _semantic=None):
    """Use an equivalent primal value in reverse while differentiating only value.

    Both arguments must have the same floating-point Triton type and shape.
    The caller guarantees that saved corresponds to this invocation. Ordinary
    launches and JVPs use value. No storage or history is allocated.
    """
    if _trace_mode.get() != _REVERSE_MODE:
        return value
    if (not isinstance(value, core.tensor) or not isinstance(saved, core.tensor)
            or not value.dtype.is_floating() or value.type != saved.type):
        raise TypeError("saved_value expects floating-point Triton values with identical dtype and shape")
    symbols = {(value.dtype, saved.dtype): (_SAVED_VALUE, value.dtype)}
    return core.extern_elementwise("", "", [value, saved], symbols, is_pure=True, _semantic=_semantic)


def _enzyme_pipeline(mode: str, *, fast_math: bool = False, post_ad: str = _OPT,
                     polynomial_outputs: Sequence[int] = (), pack_columns: bool = False) -> str:
    pre_ad = _OPT
    if fast_math:
        options = "detach-softmax-shift=true"
        if mode == _FORWARD_MODE:
            options += " expand-padded-dots=true"
            post_ad += "{simplify-rms-jvp=true}"
        options += " detach-attention-shift=true"
        if mode == _REVERSE_MODE and pack_columns:
            options += " pack-wide-column-sums=true"
        if mode == _REVERSE_MODE and polynomial_outputs:
            options += f" polynomial-output-args={','.join(map(str, polynomial_outputs))}"
        pre_ad += f"{{{options}}}"
    # stop_gradient introduces enzyme.ignore_derivatives even in strict JVPs.
    passes = [pre_ad, _WRAP, "canonicalize", "remove-unnecessary-enzyme-ops", "canonicalize", post_ad]
    if mode == _REVERSE_MODE:
        passes.extend(("lower-enzyme-triton", "canonicalize"))
    return ",".join(passes)


@dataclass(frozen=True)
class Duplicated:
    val: Any
    dval: Any


@dataclass(frozen=True)
class DuplicatedNoNeed(Duplicated):
    """Disjoint write-only output or relaxed floating sum unused in reverse mode."""

    @staticmethod
    def from_seed(seed: Any) -> "DuplicatedNoNeed":
        """Omit a primal output and preserve its incoming PyTorch cotangent.

        The seed also supplies shape and dtype for binding. A private copy is
        used if VTC cannot safely borrow the caller's buffer.
        """
        seed = seed.resolve_neg().contiguous()
        return _InferredOutput(seed, seed, borrow_seed=True)


@dataclass(frozen=True)
class _ZeroedInput(Duplicated):
    """A direct input paired with its new zeroed gradient by the torch binder."""


@dataclass(frozen=True)
class _InferredOutput(DuplicatedNoNeed):
    """The torch binder has paired an output placeholder with its seed."""

    borrow_seed: bool


class _RequiredPrimal(RuntimeError):
    """VTC could not prove that a no-need output may be omitted."""


@dataclass(frozen=True)
class Const:
    val: Any


@dataclass(frozen=True)
class _GradientRows:
    zeroed_args: tuple[int, ...]
    width_args: tuple[int, ...]
    width: int
    tiles: int


@dataclass(frozen=True)
class _GradientGrid:
    args: tuple[int, ...]
    zeroed_args: tuple[int, ...]
    bounds: tuple[int, ...]
    constants: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class _TritonOpt:
    fast_math: bool = False
    zeroed_grad_args: tuple[str, ...] = ()
    noalias_args: tuple[int, ...] = ()
    saved_outputs: tuple[str, ...] = ()
    gradient_rows: _GradientRows | None = None
    gradient_grid: _GradientGrid | None = None
    num_stages: int = 0
    narrow_negated_dot_inputs: bool = True
    lower_saved_values: bool = False
    fp32_gradient_args: tuple[int, ...] = ()

    def post_ad(self, diff_name: str, runtime_names: Sequence[str], signature: Sequence[str],
                activities: Sequence[str]) -> str:
        # The derivative interleaves primal and shadow arguments. Triton drops
        # constexprs, including scalars specialized at launch.
        pointers = {}
        i32_args = set()
        index = 0
        for name, ty, activity in zip(runtime_names, signature, activities, strict=True):
            if _is_pointer_signature_type(ty):
                pointers[name] = str(index)
            elif ty == "i32":
                i32_args.add(index)
            index += 1 if activity == "enzyme_const" else 2

        options = [f"function={diff_name}"]
        if self.lower_saved_values:
            options.append("lower-saved-values=true")
        if self.fp32_gradient_args:
            options.append(f"fp32-gradient-args={','.join(map(str, self.fp32_gradient_args))}")
        if self.noalias_args:
            options.append(f"noalias-args={','.join(map(str, self.noalias_args))}")
        if self.saved_outputs:
            options.append(f"saved-output-args={','.join(pointers[name] for name in self.saved_outputs)}")
            if self.fast_math:
                options.append("reuse-saved-lse=true")
        if self.fast_math and (self.saved_outputs or self.lower_saved_values):
            options.append("reuse-saved-rsqrt=true")
        rows, grid = self.gradient_rows, self.gradient_grid
        if grid:
            options.append(f"gradient-args={','.join(map(str, grid.args))}")
            options.append(f"gradient-grid={','.join(map(str, grid.bounds))}")
            constants = [f"{i},{value}" for i, value in grid.constants if i in i32_args]
            if constants:
                options.append(f"gradient-constants={','.join(constants)}")
        if rows or grid:
            fresh = grid.zeroed_args if grid else rows.zeroed_args
            if fresh:
                options.append(f"zeroed-args={','.join(map(str, fresh))}")
            # CUDA global FP32 atomic adds flush subnormals in precise math mode.
            options.append("fp32-atomic-ftz=true")
        if grid:
            options.append("cuda-atomic-add=true")
            if self.fast_math:
                options.extend(("narrow-carried-dot-inputs=true", "narrow-paired-dot-inputs=true",
                                "widen-gradient-sums=true", "reduce-uniform-atomics=true"))
                if self.narrow_negated_dot_inputs:
                    options.append("narrow-negated-dot-inputs=true")
                if self.num_stages > 0:
                    options.append(f"schedule-loop-loads={self.num_stages}")
        if rows:
            widths = [str(i) for i in rows.width_args if i in i32_args]
            if widths:
                options.append(f"width-args={','.join(widths)}")
            options.extend((f"row-width={rows.width}", f"column-tiles={rows.tiles}"))
        if self.fast_math:
            options.extend(("roll-fp32-dots=true", "cache-primal-exp=true", "fold-zero-sum-projections=true",
                            "reassociate-gradient-products=true"))
        options.append("tensor-core-reduce=true")
        return f"{_OPT}{{{' '.join(options)}}}"


@dataclass(frozen=True)
class _DiffSpec:
    mode: str
    arg_names: tuple[str, ...]
    arg_activities: tuple[str, ...]
    runtime_arg_names: tuple[str, ...]
    enzyme_version: str
    tensor_shape: tuple[int, ...] | None
    keep_temps: bool
    pass_pipeline: str | None = None
    opt: _TritonOpt = _TritonOpt()
    strong_zero: bool = False
    dead_shadow_args: tuple[int, ...] = ()

    def output_args(self) -> dict[int, str]:
        """Map derivative ABI positions to primal output names after specialization."""
        outputs = {}
        if "enzyme_dupnoneed" not in self.arg_activities and not self.opt.saved_outputs:
            return outputs
        index = 0
        for name, activity in zip(self.arg_names, self.arg_activities, strict=True):
            if name not in self.runtime_arg_names:
                continue
            if activity == "enzyme_dupnoneed" or name in self.opt.saved_outputs:
                outputs[index] = name
            index += 1 if activity == "enzyme_const" else 2
        return outputs

    def pipeline(self, diff_name: str, signature: Sequence[str], activities: Sequence[str]) -> str:
        if self.pass_pipeline is not None:
            return self.pass_pipeline
        post_ad = _OPT
        if self.mode == _REVERSE_MODE:
            post_ad = self.opt.post_ad(diff_name, self.runtime_arg_names, signature, activities)
        # The pre-AD indices use the specialized primal signature. Only
        # regroup projections whose forward result the caller discards.
        outputs = () if self.strong_zero else tuple(
            i for i, activity in enumerate(activities) if activity == "enzyme_dupnoneed")
        return _enzyme_pipeline(self.mode, fast_math=self.opt.fast_math, post_ad=post_ad,
                                polynomial_outputs=outputs,
                                pack_columns=bool(self.opt.gradient_grid and self.opt.saved_outputs))


def _load_enzyme():
    try:
        return import_module("enzyme_ad.jax.enzyme_call")
    except ImportError as exc:
        raise RuntimeError("Triton autodiff requires VTC's pinned Enzyme-JAX wheel. "
                           "Run 'python scripts/install_enzyme.py' from the VTC checkout.") from exc


@functools.cache
def _enzyme_version() -> str:
    return version("enzyme-ad")


def _is_pointer_signature_type(ty: str) -> bool:
    return ty.startswith("*")


def _pointer_element_type(ty: str) -> str:
    if not _is_pointer_signature_type(ty):
        raise TypeError(f"Expected a pointer signature type, got {ty!r}")
    return ty[1:]


def _tensor_shape_text(shape: Sequence[int]) -> str:
    return "".join(f"{dim}x" for dim in shape)


def _infer_tensor_shape(ttir: str, element_ty: str, explicit_shape: tuple[int, ...] | None) -> tuple[int, ...]:
    if explicit_shape is not None:
        return explicit_shape

    pattern = re.compile(rf"tensor<([0-9]+(?:x[0-9]+)*)x{re.escape(element_ty)}>")
    if match := pattern.search(ttir):
        return tuple(int(dim) for dim in match.group(1).split("x"))

    raise RuntimeError(
        f"Unable to infer tensor shape for pointer element type {element_ty!r}; pass tensor_shape=... to fwddiff().")


def _stablehlo_type(signature_ty: str, ttir: str, tensor_shape: tuple[int, ...] | None) -> str:
    if _is_pointer_signature_type(signature_ty):
        element_ty = _pointer_element_type(signature_ty)
        shape = _infer_tensor_shape(ttir, element_ty, tensor_shape)
        return f"tensor<{_tensor_shape_text(shape)}{element_ty}>"
    return f"tensor<{signature_ty}>"


def _module_body(ttir: str) -> str:
    module_match = re.search(r"\bmodule\b[^{]*\{", ttir)
    if module_match is None:
        raise RuntimeError("Expected TTIR to contain a top-level module")

    open_brace = ttir.find("{", module_match.start())
    depth = 0
    for idx in range(open_brace, len(ttir)):
        char = ttir[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return ttir[open_brace + 1:idx]
    raise RuntimeError("Could not find the end of the top-level TTIR module")


def _build_enzyme_module(
    ttir: str,
    entry_name: str,
    signature: Sequence[str],
    spec: _DiffSpec,
    arg_activities: Sequence[str],
) -> tuple[str, str]:
    if len(arg_activities) != len(signature):
        raise RuntimeError("Triton autodiff activity/signature mismatch: "
                           f"got {len(arg_activities)} activities for {len(signature)} TTIR arguments")
    mode_options = f"mode={spec.mode}" + (" strongZero=true" if spec.strong_zero else "")
    if spec.mode == _REVERSE_MODE:
        for ty, activity in zip(signature, arg_activities):
            if activity != "enzyme_const" and not _is_pointer_signature_type(ty):
                raise TypeError("Triton reverse mode supports active arguments only for pointers. "
                                "Use Const for scalar arguments.")
        # Differentiate the TTIR entry directly. The call wrapper supports forward mode only.
        diff_name = _derivative_func_name(spec.mode, entry_name)
        pass_arg = f"infn={entry_name} outfn={diff_name} argTys={','.join(arg_activities)} {mode_options}"
        if spec.dead_shadow_args:
            pass_arg += f" dead-shadow-args={','.join(map(str, spec.dead_shadow_args))}"
        return ttir, pass_arg

    stablehlo_types = [_stablehlo_type(ty, ttir, spec.tensor_shape) for ty in signature]
    pointer_arg_indices = [idx for idx, ty in enumerate(signature) if _is_pointer_signature_type(ty)]
    if not pointer_arg_indices:
        raise RuntimeError("fwddiff expected at least one pointer argument to model Triton memory results")

    ret_activities = [arg_activities[idx] for idx in pointer_arg_indices]
    arg_activity_text = ",".join(arg_activities)
    ret_activity_text = ",".join(ret_activities)
    pass_arg = f"infn=main outfn= argTys={arg_activity_text} retTys={ret_activity_text} {mode_options}"

    args = ", ".join(f"%arg{idx}: {ty}" for idx, ty in enumerate(stablehlo_types))
    operands = ", ".join(f"%arg{idx}" for idx in range(len(signature)))
    result_types = [stablehlo_types[idx] for idx in pointer_arg_indices]
    result_type_text = ", ".join(result_types)
    result_bind = f"%0:{len(result_types)}" if len(result_types) != 1 else "%0"
    result_refs = ", ".join(f"%0#{idx}" for idx in range(len(result_types)))
    if len(result_types) == 1:
        result_refs = "%0"

    aliases = ", ".join("#stablehlo.output_operand_alias<"
                        f"output_tuple_indices = [{result_idx}], "
                        f"operand_index = {operand_idx}, operand_tuple_indices = []>"
                        for result_idx, operand_idx in enumerate(pointer_arg_indices))

    body = _module_body(ttir)
    wrapper = f"""module {{
  enzymexla_tt_ext.module @{entry_name}_tt {{
    builtin.module @{entry_name}_inner {{
{body}
    }}
  }}
  func.func @main({args}) -> ({result_type_text}) {{
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    {result_bind} = enzymexla_tt_ext.call @{entry_name}_tt::@{entry_name}_inner::@{entry_name} clusters in(%c1, %c1, %c1) blocks in(%c1, %c1, %c1) ({operands}) <{{output_operand_aliases = [{aliases}]}}> : ({", ".join(stablehlo_types)}) -> ({result_type_text})
    return {result_refs} : {result_type_text}
  }}
}}
"""
    return wrapper, pass_arg


def _find_tt_func(text: str, func_name: str) -> str:
    pattern = re.compile(rf"\btt\.func(?:\s+(?:public|private))?\s+@{re.escape(func_name)}\b")
    match = pattern.search(text)
    if match is None:
        raise RuntimeError(f"Enzyme output did not contain expected differentiated function @{func_name}")

    line_end = text.find("\n", match.start())
    if line_end == -1:
        raise RuntimeError(f"Could not parse differentiated function @{func_name}")
    body_open = text.rfind("{", match.start(), line_end)
    if body_open == -1:
        raise RuntimeError(f"Could not find body for differentiated function @{func_name}")

    depth = 0
    for idx in range(body_open, len(text)):
        char = text[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[match.start():idx + 1]
    raise RuntimeError(f"Could not find end of differentiated function @{func_name}")


def _make_public(func_text: str) -> str:
    first_line_end = func_text.find("\n")
    if first_line_end == -1:
        first_line_end = len(func_text)
    first_line = func_text[:first_line_end]
    rest = func_text[first_line_end:]
    first_line = re.sub(r"\btt\.func\s+private\s+@", "tt.func public @", first_line, count=1)
    first_line = re.sub(r"\btt\.func\s+@", "tt.func public @", first_line, count=1)
    return first_line + rest


def _derivative_func_name(mode: str, entry_name: str) -> str:
    if mode == _FORWARD_MODE:
        return f"fwddiffe{entry_name}"
    if mode == _REVERSE_MODE:
        return f"revdiffe{entry_name}"
    raise ValueError(f"Unsupported Triton autodiff mode {mode!r}")


def _write_temp_mlir(text: str, prefix: str) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".mlir", prefix=prefix, delete=False) as handle:
        handle.write(text)
        return handle.name


def _optimize_ttir(mod):
    from triton._C.libtriton import ir, passes

    pm = ir.pass_manager(mod.context)
    passes.common.add_inliner(pm)
    passes.common.add_canonicalizer(pm)
    passes.ttir.add_combine(pm)
    passes.ttir.add_reorder_broadcast(pm)
    passes.common.add_cse(pm)
    passes.common.add_sccp(pm)
    passes.common.add_licm(pm)
    passes.ttir.add_triton_licm(pm)
    passes.ttir.add_loop_aware_cse(pm)
    passes.ttir.add_loop_unroll(pm)
    passes.common.add_canonicalizer(pm)
    passes.common.add_cse(pm)
    passes.common.add_symbol_dce(pm)
    pm.run(mod, "ttir-ad-optimizations")


def _differentiate_ttir_module(mod, spec: _DiffSpec):
    if spec.pass_pipeline is not None:
        return _run_enzyme(mod, spec)
    _optimize_ttir(mod)
    derivative = _run_enzyme(mod, spec)
    # The extracted derivative is public, so symbol DCE preserves its entry.
    _optimize_ttir(derivative)
    return derivative


def _run_enzyme(mod, spec: _DiffSpec):
    from triton._C.libtriton import ir  # pyright: ignore[reportAttributeAccessIssue]

    entry_name = mod.get_entry_func_name()
    entry = mod.get_function(entry_name)
    signature = mod.get_function_signature(entry)
    activity_by_name = dict(zip(spec.arg_names, spec.arg_activities))
    try:
        arg_activities = tuple(activity_by_name[name] for name in spec.runtime_arg_names)
    except KeyError as exc:
        raise RuntimeError(f"Missing Triton autodiff activity for kernel argument {exc.args[0]!r}") from exc
    # The pre-AD pass runs before enzyme-wrap sees the activities. Mark
    # unobserved tangents and passive saved outputs. A separately seeded
    # normalizer still needs the derivative of the stabilization shift.
    if spec.pass_pipeline is None and spec.opt.fast_math:
        for i, (name, ty, activity) in enumerate(zip(spec.runtime_arg_names, signature, arg_activities, strict=True)):
            if (activity == "enzyme_const" and _is_pointer_signature_type(ty)
                    and (spec.mode == _FORWARD_MODE or name in spec.opt.saved_outputs)):
                entry.set_arg_attr(i, "enzymexla_tt_ext.primal_only", 1)
    wrapper, pass_arg = _build_enzyme_module(mod.str_nodebug(), entry_name, signature, spec, arg_activities)
    if spec.keep_temps:
        _write_temp_mlir(wrapper, "triton-enzyme-in-")
    if _SAVED_VALUE in wrapper:
        spec = replace(spec, opt=replace(spec.opt, lower_saved_values=True))
    enzyme_call = _load_enzyme()
    diff_name = _derivative_func_name(spec.mode, entry_name)
    pipeline = spec.pipeline(diff_name, signature, arg_activities).replace(_WRAP, f"enzyme-wrap{{{pass_arg}}}")
    try:
        _, output = enzyme_call.run_pass_pipeline([], wrapper, pipeline)
        # Canonicalization can merge early exits and leave a branch-history
        # pop unused. Run Enzyme's dead-cache proof on that residual IR
        # before handing it to Triton, which cannot parse Enzyme caches.
        if spec.pass_pipeline is None and spec.mode == _REVERSE_MODE and "!enzyme.Cache<" in output:
            _, output = enzyme_call.run_pass_pipeline([], output, "remove-unnecessary-enzyme-ops,canonicalize")
    except ValueError as exc:
        # Enzyme-JAX also wraps pass diagnostics in a generic parse error.
        detail = str(exc).split("Pipeline failed:", 1)[-1].strip()
        if spec.opt.saved_outputs and ("no such option saved-output-args" in detail
                                       or "no such option reuse-saved-lse" in detail):
            detail += "\nsaved_output_args requires an Enzyme-JAX build with Triton saved-output support."
        if spec.pass_pipeline is None and ("does not refer to a registered pass" in detail
                                           or "no such option" in detail):
            detail += ("\nInstall VTC's pinned Enzyme-JAX wheel by running "
                       "'python scripts/install_enzyme.py' from the VTC checkout.")
        raise RuntimeError(f"Enzyme-JAX failed while differentiating Triton TTIR:\n{detail}") from exc

    diff_func = _make_public(_find_tt_func(output, diff_name))
    # Keep the location aliases used by the extracted function.
    locations = "\n".join(line for line in output.splitlines() if line.startswith("#loc"))
    diff_module = f"module {{\n{diff_func}\n}}\n{locations}\n"
    out_path = _write_temp_mlir(diff_module, "triton-enzyme-out-")
    try:
        parsed = ir.parse_mlir_module(out_path, mod.context)
        parsed.context = mod.context
        if not parsed.verify():
            raise RuntimeError("Triton autodiff produced invalid TTIR")
        return parsed
    finally:
        if not spec.keep_temps:
            os.unlink(out_path)


def _pipeline_cache_key(spec: _DiffSpec) -> tuple[str, str]:
    source = Path(__file__).read_text()
    key = f"triton-autodiff:{spec!r}:{source}"
    return key, hashlib.sha256(key.encode("utf-8")).hexdigest()


_PipelineStages = dict[str, Callable[..., Any]]


class _PipelineStagesHook(Protocol):
    @overload
    def __call__(self, /) -> tuple[str, str]: ...

    @overload
    def __call__(self, backend: object, stages: _PipelineStages, options: Any, language: Any,
                 capability: Any, /) -> tuple[str, str] | None: ...


def _record_output_uses(mod, spec: _DiffSpec, metadata) -> None:
    """Cache proofs for the final derivative, including on disk cache hits."""
    outputs = spec.output_args()
    if not outputs:
        return
    fn = mod.get_function(mod.get_entry_func_name())
    num_shadows = sum(activity != "enzyme_const" for activity in spec.arg_activities)
    if fn.get_num_args() != len(spec.runtime_arg_names) + num_shadows:
        raise _RequiredPrimal("Unexpected reverse derivative signature")
    # Track exact derivative ABI indices. In a linear map an active
    # primal may be completely absent from the generated kernel.
    absent = {fn.args(i).id(): i for i in range(fn.get_num_args())}
    saved = {fn.args(i).id(): name for i, name in outputs.items() if name in spec.opt.saved_outputs}
    candidates = {spec.runtime_arg_names[i] for i in spec.dead_shadow_args}
    readonly = {fn.args(i + 1).id(): name for i, name in outputs.items() if name in candidates}
    parents = {}
    unsafe = set()

    def check_uses(op):
        for i in range(op.get_num_operands()):
            ptr = op.get_operand(i).id()
            absent.pop(ptr, None)
            if not (readonly or saved) or (i == 0 and op.get_name() in {"tt.load", "tt.descriptor_load"}):
                continue
            if i == 0 and op.get_name() in {
                    "tt.addptr", "tt.splat", "tt.broadcast", "tt.expand_dims", "tt.trans", "tt.reshape",
                    "tt.make_tensor_descriptor"}:
                parents[op.get_result(0).id()] = ptr
            else:
                unsafe.add(ptr)

    mod.walk(check_uses)
    # Trace every write, escape and unknown use back to its argument,
    # independently of the order in which nested regions were visited.
    for ptr in unsafe:
        while ptr in parents:
            ptr = parents[ptr]
        if ptr in saved:
            raise RuntimeError(f"Saved output {saved[ptr]!r} is not read-only in the derivative")
        readonly.pop(ptr, None)
    metadata["vtc_unused_args"] = list(absent.values())
    metadata["vtc_unused_outputs"] = [
        name for i, name in outputs.items() if name not in spec.opt.saved_outputs and fn.args(i).id() in absent
    ]
    metadata["vtc_readonly_seeds"] = list(readonly.values())


def _compose_pipeline_hook(previous_hook: _PipelineStagesHook | None, spec: _DiffSpec) -> _PipelineStagesHook:

    def autodiff_stages_hook(
        backend: object | None = None,
        stages: _PipelineStages | None = None,
        options: Any = None,
        language: Any = None,
        capability: Any = None,
    ) -> tuple[str, str]:
        key, digest = _pipeline_cache_key(spec)
        if stages is None:
            if not all(arg is None for arg in (options, language, capability)):
                raise TypeError("Triton autodiff stage hook expected stages when pipeline metadata is provided")
            if previous_hook is None:
                return key, digest
            previous_key, previous_digest = previous_hook()
            combined_key = previous_key + key
            combined_digest = hashlib.sha256((previous_digest + digest).encode("utf-8")).hexdigest()
            return combined_key, combined_digest

        if previous_hook is not None:
            previous_hook(backend, stages, options, language, capability)

        original_ttir = stages.get("ttir")
        if original_ttir is None:
            return key, digest

        def custom_ttir(src: Any, metadata: dict[str, Any]) -> Any:
            # Use Triton's resolved depth for this autotune candidate. Triton
            # already includes num_stages in the compilation cache key.
            active = spec
            if spec.opt.fast_math and spec.opt.gradient_grid:
                active = replace(spec, opt=replace(spec.opt, num_stages=options.num_stages))
            mod = _differentiate_ttir_module(original_ttir(src, metadata), active)
            _record_output_uses(mod, spec, metadata)
            return mod

        stages["ttir"] = custom_ttir
        return key, digest

    return autodiff_stages_hook


_pipeline_lock = RLock()


@contextmanager
def _autodiff_pipeline(spec: _DiffSpec):
    # Triton's hook is process-global. Keep the same launch's alias facts
    # installed from the cache lookup through compilation.
    with _pipeline_lock:
        previous_hook = knobs.runtime.add_stages_inspection_hook
        # Triton 3.9 calls this hook with zero or five arguments, but declares four.
        hook = _compose_pipeline_hook(cast(_PipelineStagesHook | None, previous_hook), spec)
        knobs.runtime.add_stages_inspection_hook = cast(knobs.PipelineStagesHook, hook)
        token = _trace_mode.set(spec.mode)
        try:
            yield
        finally:
            _trace_mode.reset(token)
            knobs.runtime.add_stages_inspection_hook = previous_hook


@contextmanager
def _scratch_allocator(device: int):
    # Triton 3.9 exposes set_allocator but no public getter or scoped override.
    from triton.runtime import _allocation

    allocators = _allocation._allocator
    if not isinstance(allocators.get(), _allocation.NullAllocator):
        yield
        return

    def allocate(size: int, alignment: int, stream: int | None):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("A reverse tape needs PyTorch or an allocator set with triton.set_allocator.") from exc
        # Allocate on the launch stream for safe reuse by PyTorch's caching allocator.
        launch = torch.cuda.current_stream(device)
        if stream is not None and stream != launch.cuda_stream:
            launch = torch.cuda.ExternalStream(stream, device=device) if stream else torch.cuda.default_stream(device)
        with torch.cuda.stream(launch):
            return torch.empty(size, dtype=torch.uint8, device=device)

    token = allocators.set(allocate)
    try:
        yield
    finally:
        allocators.reset(token)


def _flatten_arg(arg: Any, configured_activity: str | None) -> tuple[Any, tuple[Any, ...], str]:
    if isinstance(arg, _InferredOutput):
        # Preserve shape and strides through binding and Triton heuristics.
        # Use disjoint storage for the actual pointer passed to the kernel.
        output, seed = arg.val, arg.dval
        if (seed.device != output.device or seed.dtype != output.dtype or seed.shape != output.shape
                or not seed.is_contiguous()):
            raise _RequiredPrimal("Expected a contiguous cotangent matching the inferred output")
        placeholder = output.new_empty(())
        if not arg.borrow_seed:
            seed = seed.clone()
        return placeholder, (placeholder, seed), "enzyme_dupnoneed"
    if isinstance(arg, Duplicated):
        no_need = isinstance(arg, DuplicatedNoNeed) or configured_activity == "enzyme_dupnoneed"
        return arg.val, (arg.val, arg.dval), "enzyme_dupnoneed" if no_need else "enzyme_dup"
    if isinstance(arg, Const):
        return arg.val, (arg.val, ), "enzyme_const"

    if configured_activity == "enzyme_const":
        return arg, (arg, ), "enzyme_const"
    if configured_activity in ("enzyme_dup", "enzyme_dupnoneed"):
        raise TypeError("Active Triton autodiff arguments must be wrapped as "
                        "vtc.Duplicated(primal, derivative) or vtc.DuplicatedNoNeed(output, seed)")

    if hasattr(arg, "data_ptr") and hasattr(arg, "dtype"):
        raise TypeError("Tensor arguments to Triton autodiff must be wrapped as "
                        "vtc.Duplicated(primal, derivative) or vtc.Const(value)")
    return arg, (arg, ), "enzyme_const"


def _noalias_args(arg_names: Sequence[str], specialization, flat_args: dict[str, tuple[Any, ...]],
                  device: int, shadow_names: Sequence[str] = (),
                  seed_aliases: dict[int, tuple[int, ...]] | None = None) -> tuple[int, ...]:
    """Return disjoint indices. Record overlaps for seeds we can privatize."""
    torch = sys.modules.get("torch")
    if torch is None:
        return ()

    # A shadow, seed or inactive argument can alias an input. Compare entire
    # storage intervals because the TTIR may index outside a tensor view.
    spans = {}
    candidates = []
    index = 0
    for name, (ty, _) in zip(arg_names, specialization, strict=True):
        if ty == "constexpr":
            continue
        args = flat_args[name]
        if not isinstance(ty, str):
            return ()
        if not _is_pointer_signature_type(ty):
            if len(args) != 1 or type(args[0]) not in (int, float, bool):
                return ()
            index += 1
            continue
        candidates.append(index)
        if name in shadow_names:
            candidates.append(index + 1)
        for value in args:
            if (type(value) not in (torch.Tensor, torch.nn.Parameter) or value.device.type != "cuda"
                    or value.device.index != device or value.layout != torch.strided or value.is_nested):
                return ()
            storage = value.untyped_storage()
            start = storage.data_ptr()
            end = start + storage.nbytes()
            if not start or not start <= value.data_ptr() < end:
                return ()
            spans[index] = (start, end)
            index += 1

    # Only the indices enter the compilation cache. EnzymeTritonOpt still
    # has to prove the kernel never writes through a candidate.
    disjoint = []
    for i in candidates:
        start, end = spans[i]
        aliases = tuple(j for j, (lo, hi) in spans.items() if i != j and lo < end and start < hi)
        if aliases:
            if seed_aliases is None or i not in seed_aliases:
                continue
            # from_seed can always supply an independent copy. At launch
            # we must clone unless every overlapping argument is unused.
            seed_aliases[i] = aliases
        disjoint.append(i)
    return tuple(disjoint)


def _gradient_rows(grid, positions: dict[str, int], flat_args: dict[str, tuple[Any, ...]],
                   zeroed: tuple[str, ...], disjoint: tuple[int, ...]) -> _GradientRows | None:
    """Recheck launch facts before cache lookup. Row count need not specialize the kernel."""
    if (not isinstance(grid, tuple) or not 1 <= len(grid) <= 3
            or any(type(g) is not int or not 0 < g < 2**31 for g in grid)
            or (len(grid) == 3 and grid[2] != 1)):
        return None

    widths = {}
    for name in zeroed:
        index = positions[name] + 1
        dx = flat_args[name][1]
        if (index in disjoint and dx.ndim and dx.is_contiguous() and 0 < dx.shape[-1] < 2**31
                and dx.numel() == grid[0] * dx.shape[-1]):
            widths[index] = dx.shape[-1]
    if len(set(widths.values())) != 1:
        return None

    width = next(iter(widths.values()))
    width_args = tuple(i for name, i in positions.items()
                       if type(flat_args[name][0]) is int and flat_args[name][0] == width)
    if not width_args:
        return None
    return _GradientRows(tuple(widths), width_args, width, grid[1] if len(grid) > 1 else 1)


def _fp32_gradients(spec: _DiffSpec, flat_args: dict[str, tuple[Any, ...]]) -> tuple[int, ...]:
    """Identify explicit FP32 destinations in the specialized derivative ABI."""
    wide = []
    index = 0
    for name in spec.runtime_arg_names:
        pair = flat_args[name]
        if (len(pair) == 2 and hasattr(pair[0], "dtype") and hasattr(pair[1], "dtype")
                and pair[0].dtype != pair[1].dtype):
            import torch

            x, dx = pair
            if (spec.mode != _REVERSE_MODE or spec.pass_pipeline is not None
                    or not isinstance(x, torch.Tensor) or not isinstance(dx, torch.Tensor)
                    or x.dtype not in (torch.float16, torch.bfloat16) or dx.dtype != torch.float32
                    or index in spec.output_args()):
                raise TypeError(f"Unsupported derivative dtype for {name!r}. Only FP16 or BF16 reverse inputs "
                                "can use an FP32 gradient with the default pipeline")
            if x.shape != dx.shape or x.stride() != dx.stride():
                raise ValueError(f"FP32 gradient for {name!r} requires the same shape and element strides")
            wide.append(index + 1)
        index += len(pair)
    return tuple(wide)


def _gradient_options(opt: _TritonOpt, grid, positions: dict[str, int], flat_args: dict[str, tuple[Any, ...]],
                      zeroed: tuple[str, ...], shadows: set[int], *, capability: int = 80) -> _TritonOpt:
    """Specialize only on verified disjoint gradient pointers and launch facts."""
    import torch

    if (type(grid) is not tuple or not 1 <= len(grid) <= 3
            or any(type(g) is not int or not 0 < g < 2**31 for g in grid)):
        return opt

    candidates, fresh = [], []
    dimensions = set()
    for name, index in positions.items():
        shadow = index + 1
        if shadow not in shadows:
            continue
        x, dx = flat_args[name]
        # A widened pointer inherits the primal's alignment requirements.
        if (dx.dtype != x.dtype and shadow not in opt.fp32_gradient_args) or dx.data_ptr() % 16:
            continue
        if name in zeroed:
            # The TTIR can address storage outside the tensor view.
            if (not dx.is_contiguous() or dx.storage_offset() != 0
                    or dx.numel() * dx.element_size() != dx.untyped_storage().nbytes()):
                continue
            fresh.append(shadow)
        elif dx.dtype not in (torch.float64, torch.float32, torch.float16) and not (
                dx.dtype == torch.bfloat16 and capability >= 80):
            continue
        candidates.append(shadow)
        if dx.ndim > 1:
            dimensions.update(dx.shape)
        if dx.ndim > 2 and dx.is_contiguous():
            # A batch or chunk stride is often the product of several
            # dimensions. The inner row width is already in dx.shape.
            dimensions.update(stride for size, stride in zip(dx.shape[:-2], dx.stride()[:-2]) if size > 1)

    if not candidates:
        return opt
    args = tuple(candidates)
    # Preserve the runtime row proof even when another gradient uses a
    # different layout. Reuse the row-only specialization when sufficient.
    rows = _gradient_rows(grid, positions, flat_args, zeroed, tuple(fresh))
    if rows and rows.zeroed_args == args and not (opt.saved_outputs or opt.fp32_gradient_args):
        return replace(opt, gradient_rows=rows)

    # Specialize only on matching runtime integers. A change to the
    # launch stride must invalidate the proof even if dx is unchanged.
    # A zero stride can turn every lane into an update to the same
    # address. Remember the zero in the cache key even for scalar inputs.
    constants = tuple((i, value) for name, i in positions.items()
                      if type(value := flat_args[name][0]) is int and
                      ((opt.fast_math and value == 0) or (0 < value < 2**31 and value in dimensions)))

    # A power-of-two bound can invent overlap when one grid axis is
    # also a row stride. Split those buckets at dimensions already in
    # the key. Never assume that an axis fits an extent without checking.
    def bound(g: int) -> int:
        limit = min(1 << (g - 1).bit_length(), 2**31 - 1)
        return min((size for _, size in constants if g <= size < limit), default=limit)

    bounds = tuple(bound(g) for g in grid) + (1,) * (3 - len(grid))
    if rows:
        bounds = (bounds[0], rows.tiles, 1)
    return replace(opt, gradient_rows=rows, gradient_grid=_GradientGrid(args, tuple(fresh), bounds, constants))


def _normalize_activity(activity: str | None) -> str | None:
    if activity is None:
        return None
    aliases = {
        "dup": "enzyme_dup",
        "duplicated": "enzyme_dup",
        "active": "enzyme_dup",
        "enzyme_dup": "enzyme_dup",
        "dupnoneed": "enzyme_dupnoneed",
        "duplicatednoneed": "enzyme_dupnoneed",
        "enzyme_dupnoneed": "enzyme_dupnoneed",
        "const": "enzyme_const",
        "constant": "enzyme_const",
        "enzyme_const": "enzyme_const",
    }
    try:
        return aliases[activity]
    except KeyError as exc:
        raise ValueError(f"Unknown Triton autodiff activity {activity!r}") from exc


def _normalize_activities(arg_activities: Iterable[str | None] | None) -> tuple[str | None, ...] | None:
    if arg_activities is None:
        return None
    return tuple(_normalize_activity(activity) for activity in arg_activities)


class _AutodiffKernel:

    def __init__(self, kernel, *, mode: str, arg_activities: Iterable[str | None] | None,
                 tensor_shape: int | Sequence[int] | None, keep_temps: bool, pass_pipeline: str | None,
                 opt: _TritonOpt, strong_zero: bool):
        self._kernel = kernel
        if mode not in (_FORWARD_MODE, _REVERSE_MODE):
            raise ValueError(f"Unsupported Triton autodiff mode {mode!r}. "
                             "Use 'ForwardMode' or 'ReverseModeCombined'.")
        self._mode = mode
        if pass_pipeline is not None:
            if not isinstance(pass_pipeline, str):
                raise TypeError("pass_pipeline must be an MLIR pass pipeline string")
            if pass_pipeline.count(_WRAP) != 1:
                raise ValueError(f"pass_pipeline must contain exactly one {_WRAP}")
            if opt != _TritonOpt():
                raise ValueError("pass_pipeline replaces the default pipeline and cannot take EnzymeTritonOpt options")
        if opt.saved_outputs and mode != _REVERSE_MODE:
            raise ValueError("saved_output_args requires reverse mode")
        if opt.zeroed_grad_args and mode != _REVERSE_MODE:
            raise ValueError("zeroed_grad_args requires reverse mode")
        if set(opt.saved_outputs).intersection(opt.zeroed_grad_args):
            raise ValueError("saved_output_args and zeroed_grad_args must be disjoint")
        for name in (*opt.zeroed_grad_args, *opt.saved_outputs):
            if name not in kernel.arg_names:
                raise ValueError(f"Unknown Triton kernel argument {name!r} for EnzymeTritonOpt")
        if opt.saved_outputs:
            # Keep a single specialization for every ordering of the same names.
            opt = replace(opt, saved_outputs=tuple(name for name in kernel.arg_names if name in opt.saved_outputs))
        self._opt = opt
        self._strong_zero = strong_zero
        self._pass_pipeline = pass_pipeline
        self._configured_arg_activities = _normalize_activities(arg_activities)
        if mode != _REVERSE_MODE and "enzyme_dupnoneed" in (self._configured_arg_activities or ()):
            raise TypeError("DuplicatedNoNeed requires reverse mode")
        if isinstance(tensor_shape, int):
            self._tensor_shape = (tensor_shape, )
        elif tensor_shape is None:
            self._tensor_shape = None
        else:
            self._tensor_shape = tuple(tensor_shape)
        self._keep_temps = keep_temps
        functools.update_wrapper(self, kernel, updated=())  # pyright: ignore[reportArgumentType]

    @property
    def primal(self):
        return self._kernel

    def __getattr__(self, name):
        return getattr(self._kernel, name)

    def _flatten_args(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any], dict[str, Any], dict[str, tuple[Any, ...]], tuple[str, ...],
               tuple[str, ...]]:
        if self._configured_arg_activities is not None and len(self._configured_arg_activities) != len(args):
            raise TypeError(
                f"Expected {len(self._configured_arg_activities)} runtime arguments for configured autodiff "
                f"activities, got {len(args)}")

        arg_names = tuple(self._kernel.arg_names)
        kernel_arg_names = set(arg_names)
        kernel_kwargs = {name: value for name, value in kwargs.items() if name in kernel_arg_names}
        compile_kwargs = {name: value for name, value in kwargs.items() if name not in kernel_arg_names}
        bound = self._kernel.signature.bind(*args, **kernel_kwargs)
        bound.apply_defaults()

        flat_args_by_name = {}
        primal_bound_args = {}
        seed_names = []
        activities = []
        for idx, name in enumerate(arg_names):
            arg = bound.arguments[name]
            configured = None
            if self._configured_arg_activities is not None and idx < len(args):
                configured = self._configured_arg_activities[idx]
            compile_arg, flat_args, activity = _flatten_arg(arg, configured)
            if name in self._opt.saved_outputs:
                if activity == "enzyme_dupnoneed" or (configured is not None and configured != activity):
                    raise TypeError(f"Conflicting activity for saved output {name!r}")
                if not hasattr(compile_arg, "data_ptr"):
                    raise TypeError(f"Saved output {name!r} requires a tensor")
                if activity == "enzyme_dup":
                    output, seed = flat_args
                    if (not hasattr(seed, "data_ptr") or output.dtype != seed.dtype or output.shape != seed.shape
                            or output.device != seed.device or not output.is_contiguous() or not seed.is_contiguous()):
                        raise ValueError(f"Saved output {name!r} requires matching contiguous tensors")
                    seed_names.append(name)
            if name in self._opt.zeroed_grad_args and activity != "enzyme_dup":
                raise TypeError(f"zeroed_grad_args requires a Duplicated input, got {name!r}")
            if activity == "enzyme_dupnoneed":
                if self._mode != _REVERSE_MODE:
                    raise TypeError("DuplicatedNoNeed requires reverse mode")
                if isinstance(arg, _InferredOutput) and arg.borrow_seed:
                    seed_names.append(name)
            bound.arguments[name] = compile_arg
            # Launch metadata callbacks should see the original shape.
            primal_bound_args[name] = arg.val if isinstance(arg, _InferredOutput) else compile_arg
            flat_args_by_name[name] = flat_args
            activities.append(activity)
        compile_kwargs.update(bound.kwargs)
        return bound.args, compile_kwargs, primal_bound_args, flat_args_by_name, tuple(seed_names), tuple(activities)

    @staticmethod
    def _patch_launcher_signature(
        kernel,
        activity_by_name: dict[str, str],
        expected_runtime_arg_names: tuple[str, ...],
        fp32_gradient_args: tuple[int, ...] = (),
    ) -> tuple[str, ...]:
        primal_signature = getattr(kernel.src, "_triton_autodiff_primal_signature", None)
        if primal_signature is None:
            primal_signature = dict(kernel.src.signature)
            kernel.src._triton_autodiff_primal_signature = primal_signature

        expanded = []
        runtime_arg_names = []
        for name, ty in primal_signature.items():
            if ty == "constexpr":
                continue
            runtime_arg_names.append(name)
            activity = activity_by_name[name]
            expanded.append(ty)
            if activity != "enzyme_const":
                expanded.append("*fp32" if len(expanded) in fp32_gradient_args else ty)
        runtime_arg_names = tuple(runtime_arg_names)
        if runtime_arg_names != expected_runtime_arg_names:
            raise RuntimeError("Triton autodiff specialization mismatch between the JIT binder and compiled source: "
                               f"{expected_runtime_arg_names!r} != {runtime_arg_names!r}")
        kernel.src.signature = {idx: ty for idx, ty in enumerate(expanded)}
        return runtime_arg_names

    def _compile_derivative(self, spec: _DiffSpec, device, grid, args, kwargs):
        from triton.compiler.compiler import max_shared_mem

        with _autodiff_pipeline(spec):
            kernel = self._kernel.run(*args, grid=grid, warmup=True, **kwargs)
        # Triton chooses shared-memory layouts after TTIR. If converting the
        # signed products is too large, keep the other fast_math rewrites.
        # Cache the alternative on this device's specialization before launch.
        if (spec.opt.fast_math and spec.opt.gradient_grid and spec.opt.narrow_negated_dot_inputs
                and kernel.metadata.shared > max_shared_mem(device)):
            if not hasattr(kernel, "_vtc_without_negated_dots"):
                opt = replace(spec.opt, narrow_negated_dot_inputs=False)
                with _autodiff_pipeline(replace(spec, opt=opt)):
                    kernel._vtc_without_negated_dots = self._kernel.run(*args, grid=grid, warmup=True, **kwargs)
            return kernel._vtc_without_negated_dots
        return kernel

    def run(self, *args, grid, warmup, **kwargs):
        from triton.backends.driver import GPUDriver
        from triton.runtime.driver import driver

        _load_enzyme()
        arg_names = tuple(self._kernel.arg_names)
        compile_args, compile_kwargs, bound_args, flat_args_by_name, seed_names, activities = self._flatten_args(
            args, kwargs)
        saved_names = self._opt.saved_outputs
        device = cast(GPUDriver, driver.active).get_current_device()
        # Reuse the same binder as JITFunction.run so arguments specialized to
        # constexpr values are omitted from both Enzyme activities and launch arguments.
        *_, binder = self._kernel.device_caches[device]
        _, specialization, _ = binder(*compile_args, **compile_kwargs)
        runtime_arg_names = tuple(name for name, specialized in zip(arg_names, specialization)
                                  if specialized[0] != "constexpr")
        if self._mode == _REVERSE_MODE:
            for name, activity, (ty, _) in zip(arg_names, activities, specialization, strict=True):
                if name in saved_names and (not isinstance(ty, str) or not _is_pointer_signature_type(ty)):
                    raise TypeError(f"Saved output {name!r} requires a runtime pointer")
                if activity == "enzyme_const":
                    continue
                if ty == "constexpr":
                    raise TypeError(
                        f"Triton reverse mode cannot differentiate constexpr argument {name!r}. Use Const instead.")
                if not isinstance(ty, str) or not _is_pointer_signature_type(ty):
                    raise TypeError(f"Triton reverse mode cannot differentiate scalar {name!r}. Use Const instead.")
        spec = _DiffSpec(
            mode=self._mode,
            arg_names=arg_names,
            arg_activities=activities,
            runtime_arg_names=runtime_arg_names,
            enzyme_version=_enzyme_version(),
            tensor_shape=self._tensor_shape,
            keep_temps=self._keep_temps,
            pass_pipeline=self._pass_pipeline,
            opt=self._opt,
            strong_zero=self._strong_zero,
            # Enzyme indexes primal arguments after constexpr specialization.
            dead_shadow_args=tuple(i for i, name in enumerate(runtime_arg_names) if name in seed_names),
        )
        wide = _fp32_gradients(spec, flat_args_by_name)
        if wide:
            spec = replace(spec, opt=replace(spec.opt, fp32_gradient_args=wide))
        outputs = spec.output_args()
        unused = {i: name for i, name in outputs.items() if name not in saved_names}
        seeds = {i + 1: name for i, name in outputs.items() if name in seed_names}
        gradients = ()
        default_reverse = self._mode == _REVERSE_MODE and self._pass_pipeline is None
        if (self._opt.zeroed_grad_args or saved_names or wide) and callable(grid):
            # Use the same launch bounds for the single-writer proof and execution.
            grid = grid(bound_args)
        if default_reverse and type(grid) is tuple:
            # DuplicatedNoNeed omits the primal store. Gradient motion still
            # needs the seed index to check for races with the seed clear.
            gradients = tuple(name for name, activity in zip(arg_names, activities)
                              if activity in ("enzyme_dup", "enzyme_dupnoneed"))
        indices = ()
        # Only inferred write-only outputs permit a private copy to
        # establish disjointness. Saved outputs keep their strict checks.
        seed_aliases: dict[int, tuple[int, ...]] = {
            i: () for i, name in seeds.items() if default_reverse and name not in saved_names
        }
        if default_reverse or outputs:
            # A store through another argument can overwrite a saved tile
            # between the forward and reverse sweeps of the same launch.
            indices = _noalias_args(arg_names, specialization, flat_args_by_name, device, gradients or seed_names,
                                    seed_aliases)
            for index, name in outputs.items():
                if name in saved_names:
                    if index not in indices or (name in seed_names and index + 1 not in indices):
                        raise ValueError(f"Saved output {name!r} requires disjoint CUDA tensor storage")
                elif index not in indices:
                    raise _RequiredPrimal(f"DuplicatedNoNeed output {name!r} requires disjoint CUDA tensor storage")
            if gradients:
                positions = {}
                index = 0
                for name in runtime_arg_names:
                    positions[name] = index
                    index += len(flat_args_by_name[name])
                shadows = {positions[name] + 1 for name in gradients}.intersection(indices)
                target = driver.active.get_current_target() if shadows else None
                if target is not None and target.backend == "cuda":
                    zeroed = self._opt.zeroed_grad_args + tuple(
                        name for name, arg in zip(arg_names, args) if isinstance(arg, _ZeroedInput))
                    opt = _gradient_options(spec.opt, grid, positions, flat_args_by_name, zeroed, shadows,
                                            capability=int(target.arch))
                    spec = replace(spec, opt=opt)
                # Borrowable seeds also need the disjointness proof for replay and launch.
                indices = tuple(i for i in indices if i not in shadows or i in seeds)
            if default_reverse:
                # A split reduction can reread a disjoint seed in other
                # programs. Enzyme still rejects any visible seed clear.
                replay = tuple(i for i in indices if i not in unused)
                if replay:
                    spec = replace(spec, opt=replace(spec.opt, noalias_args=replay))

        if wide:
            proof = spec.opt.gradient_grid
            if proof is None or not set(wide).issubset(proof.args):
                raise ValueError("FP32 gradients require aligned, disjoint CUDA tensor storage and a valid grid")
        kernel = self._compile_derivative(spec, device, grid, compile_args, compile_kwargs)
        for name in unused.values():
            if name not in getattr(kernel.metadata, "vtc_unused_outputs", ()):
                raise _RequiredPrimal(f"DuplicatedNoNeed output {name!r} is still used by the derivative")
        activity_by_name = dict(zip(arg_names, activities))
        runtime_arg_names = self._patch_launcher_signature(kernel, activity_by_name, runtime_arg_names, wide)

        if warmup:
            return kernel

        absent = getattr(kernel.metadata, "vtc_unused_args", ())
        for index, name in seeds.items():
            # The shadow inherits the aligned placeholder's specialization.
            # A contiguous view can still have an unaligned storage offset.
            placeholder, seed = flat_args_by_name[name]
            if (index not in indices or seed.data_ptr() % 16
                    or name not in getattr(kernel.metadata, "vtc_readonly_seeds", ())
                    or any(i not in absent for i in seed_aliases.get(index, ()))):
                flat_args_by_name[name] = (placeholder, seed.clone())

        if callable(grid):
            grid = grid(bound_args)
        grid = cast(Sequence[int], grid)
        grid_size = len(grid)
        grid_0 = grid[0]
        grid_1 = grid[1] if grid_size > 1 else 1
        grid_2 = grid[2] if grid_size > 2 else 1

        active_driver = cast(GPUDriver, driver.active)
        device = active_driver.get_current_device()
        stream = active_driver.get_current_stream(device)
        launch_metadata = kernel.launch_metadata(grid, stream, *bound_args.values())
        launch_args = []
        for name in runtime_arg_names:
            launch_args.extend(flat_args_by_name[name])
        needs_scratch = self._mode == _REVERSE_MODE and getattr(kernel.metadata, "global_scratch_size", 0)
        with _scratch_allocator(device) if needs_scratch else nullcontext():
            kernel.run(grid_0, grid_1, grid_2, stream, kernel.function, kernel.packed_metadata, launch_metadata,
                       knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook, *launch_args)
        return kernel

    def warmup(self, *args, grid, **kwargs):
        return self.run(*args, grid=grid, warmup=True, **kwargs)

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.run(*args, grid=grid, warmup=False, **kwargs)


class _ForwardOptions(TypedDict, total=False):
    arg_activities: Iterable[str | None] | None
    tensor_shape: int | Sequence[int] | None
    keep_temps: bool
    pass_pipeline: str | None
    strong_zero: bool
    fast_math: bool


class _DiffOptions(_ForwardOptions, total=False):
    zeroed_grad_args: Sequence[str]
    saved_output_args: Sequence[str]


_KernelDecorator = Callable[[JITFunction[Any] | Autotuner], _AutodiffKernel]


@overload
def autodiff(kernel: JITFunction[Any] | Autotuner, *, mode: str = ..., **kwargs: Unpack[_DiffOptions]) -> _AutodiffKernel: ...


@overload
def autodiff(kernel: None = None, *, mode: str = ..., **kwargs: Unpack[_DiffOptions]) -> _KernelDecorator: ...


def autodiff(
    kernel: JITFunction[Any] | Autotuner | None = None,
    *,
    mode: str = _REVERSE_MODE,
    arg_activities: Iterable[str | None] | None = None,
    tensor_shape: int | Sequence[int] | None = None,
    keep_temps: bool = False,
    pass_pipeline: str | None = None,
    strong_zero: bool = False,
    fast_math: bool = False,
    zeroed_grad_args: Sequence[str] = (),
    saved_output_args: Sequence[str] = (),
) -> _AutodiffKernel | _KernelDecorator:
    """Differentiate a kernel. The default mode is ``ReverseModeCombined``.

    Use this function as a decorator or pass a JIT kernel directly.
    A Triton autotuner on a JIT kernel tunes the derivative separately.
    Trials use private PyTorch derivative buffers. Keep Triton reset and
    restore hooks for the primal arguments.
    The mode must be ``ForwardMode`` or ``ReverseModeCombined``.
    In reverse mode, use ``Duplicated(primal, gradient)`` for each active pointer.
    A CUDA PyTorch FP16 or BF16 input may have an FP32 gradient with
    matching shape and element strides in the default reverse pipeline.
    Use separate, aligned storage. Only additive updates are supported.
    Use ``DuplicatedNoNeed(output, seed)`` for a disjoint write-only output
    if you only need its gradient. The compiler omits its primal stores.
    A disjoint sum written exclusively with relaxed floating-point
    ``tl.atomic_add`` also qualifies if the kernel discards each old value.
    Use ``DuplicatedNoNeed.from_seed(seed)`` to preserve a CUDA PyTorch
    cotangent and let VTC supply the unused output placeholder.
    List outputs already computed by the forward in ``saved_output_args``.
    Bind each as ``Duplicated(output, seed)`` for an active result or
    ``Const(output)`` for a passive one. Each named output must have
    disjoint storage and be write-only in the primal. The derivative
    preserves the saved value and any incoming seed.
    Initialize input gradients to zero unless you want to add to existing gradients.
    Set output gradients to the required seeds before each launch.
    The kernel adds input gradients. For ordinary ``Duplicated`` outputs,
    stores clear the corresponding seeds unless the output is named in
    ``saved_output_args``. Floating-point atomic additions preserve those seeds.
    On CUDA, synchronize concurrent accesses to gradient buffers across
    launches. When one program owns a gradient tile, the default pipeline
    can replace atomic additions with ordinary updates, including across
    successive loops and for prefilled gradients.
    Use ``Const(value)`` for scalar arguments and inactive pointers in reverse mode.
    Set ``strong_zero=True`` to ask Enzyme to preserve zero derivative contributions
    through undefined arithmetic. This is off by default in both modes.
    By default Triton optimizes the primal and the public derivative TTIR.
    Within Enzyme-JAX, enzyme-triton-opt runs before and after differentiation.
    It can move FP32 row sums into short loops that allow reassociation.
    This can change rounding independently of ``fast_math``.
    Use ``fast_math=True`` for finite softmax or log-softmax inputs to
    detach a shared maximum and differentiate matched FP32 and FP64
    log-softmax from its normalized result. In online attention the
    common rescaling of a weighted sum and its mass can cancel in their
    quotient and in log-sum-exp. FP32 and FP64 tensor sigmoids can use
    a bounded exponential. FP64 can share a reciprocal with the derivative.
    These rewrites may change primal rounding. In reverse mode
    it can also round an FP32 loop variable to FP16 or BF16 when used as a
    gradient dot input, and recover negated FP16 or BF16 dot operands.
    The loop variable and dot accumulator stay FP32. Reverse mode can also
    schedule independent loads across iterations of eligible recurrent loops
    using Triton's ``num_stages``. These optimizations can change derivative
    rounding. With fast math, a saved FP32 reciprocal standard deviation
    can replace its variance in the derivative. A final FP16 or BF16 sum
    into a shared FP32 gradient buffer may accumulate in FP32.
    With fast math, FP32 and FP64 gradients can also combine repeated
    products, reuse powers and factor common operands out of sums.
    For homogeneous polynomial outputs passed as DuplicatedNoNeed,
    reverse mode can first share monomial products across columns of
    the primal copy used by AD. This includes FP32 products between
    explicit extensions and final FP16 or BF16 stores. This can change
    derivative rounding.
    Keep the intermediate sums and products within range.
    Reverse mode automatically reloads eligible read-only tiles from disjoint
    CUDA PyTorch tensors.
    Inputs sharing storage retain their saved tiles.
    ``zeroed_grad_args`` promises that the named Duplicated inputs' gradient
    buffers start at positive zero on every launch. The first exclusive
    write can skip the load. The caller still initializes the buffers.
    Matched FP16/BF16 dot reductions use low-precision operands and an
    FP32 accumulator. Rounding an FP32 operand can underflow or overflow.
    Check gradients for the kernel's input and cotangent ranges.
    To replace this sequence, pass an Enzyme-JAX MLIR pipeline
    string with ``enzyme-wrap{...}`` at the point where AD should run. Triton
    fills in the entry, mode and argument activities for each specialization.
    """

    if not isinstance(strong_zero, bool):
        raise TypeError("strong_zero must be a boolean")
    if not isinstance(fast_math, bool):
        raise TypeError("fast_math must be a boolean")

    def names(args: Sequence[str]) -> tuple[str, ...]:
        return (args,) if isinstance(args, str) else tuple(dict.fromkeys(args))

    opt = _TritonOpt(fast_math=fast_math, zeroed_grad_args=names(zeroed_grad_args),
                     saved_outputs=names(saved_output_args))

    def decorator(fn: JITFunction[Any] | Autotuner) -> _AutodiffKernel:
        factory = _AutodiffKernel
        if isinstance(fn, Autotuner):
            from ._autotune import _TunedAutodiff
            factory = _TunedAutodiff
        return factory(
            fn,
            mode=mode,
            arg_activities=arg_activities,
            tensor_shape=tensor_shape,
            keep_temps=keep_temps,
            pass_pipeline=pass_pipeline,
            opt=opt,
            strong_zero=strong_zero,
        )

    if kernel is None:
        return decorator
    return decorator(kernel)


@overload
def fwddiff(kernel: JITFunction[Any] | Autotuner, **kwargs: Unpack[_ForwardOptions]) -> _AutodiffKernel: ...


@overload
def fwddiff(kernel: None = None, **kwargs: Unpack[_ForwardOptions]) -> _KernelDecorator: ...


def fwddiff(kernel: JITFunction[Any] | Autotuner | None = None,
            **kwargs: Unpack[_ForwardOptions]) -> _AutodiffKernel | _KernelDecorator:
    """Differentiate a kernel in ``ForwardMode``.

    Use this function as a decorator or pass a JIT kernel directly.
    A Triton autotuner on a JIT kernel tunes the derivative separately.
    Trials use private PyTorch derivative buffers. Keep Triton reset and
    restore hooks for the primal arguments.
    Use ``Duplicated(primal, tangent)`` for each active argument.
    This accepts the same ``strong_zero``, ``fast_math`` and ``pass_pipeline``
    options as ``autodiff``. With ``fast_math=True``, short zero-padded FP32
    dots can expand into outer products before AD. Online attention can
    drop cancelling shift derivatives when the raw mass has no requested
    tangent. Widened FP64 RMS normalization can share a reciprocal width
    and combine reductions. Both the primal and tangent can round differently.
    """
    return autodiff(kernel, mode=_FORWARD_MODE, **kwargs)
