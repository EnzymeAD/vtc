"""Tune a derivative independently with the primal's Triton configurations."""

from __future__ import annotations

from dataclasses import replace

from triton import JITFunction
from triton.runtime.autotuner import Autotuner

from ._autodiff import Const, Duplicated, _AutodiffKernel, _InferredOutput, _ZeroedInput, _enzyme_version


def _value(arg):
    return arg.val if isinstance(arg, (Const, Duplicated)) else arg


class _Launch:
    """Let Triton see primal values. Rebind activities only at launch."""

    def __init__(self, diff, call, args, kwargs):
        self.fn = diff._kernel
        self.call = call
        self.names = self.fn.arg_names
        self.bindings = self.fn.signature.bind_partial(
            *args, **{k: v for k, v in kwargs.items() if k in self.names}).arguments
        self.activities = {name: arg for name, arg in self.bindings.items()
                           if isinstance(arg, (Const, Duplicated))}
        self.trials = None
        self.reset = []
        self.opt = diff._opt

    def prepare_trials(self):
        # A trial may accumulate into a prefilled gradient or consume a
        # seed. Keep the caller's buffers intact even if compilation fails.
        import torch

        # Key by backing allocation so two views keep their aliasing.
        buffers = {}
        for name, arg in self.activities.items():
            if (not isinstance(arg, Duplicated) or isinstance(arg, _InferredOutput)
                    or name in self.opt.saved_outputs):
                continue
            grad = arg.dval
            # Scalar JVP tangents are immutable launch parameters.
            if isinstance(grad, (int, float)) and not hasattr(arg.val, "data_ptr"):
                continue
            if not isinstance(grad, torch.Tensor):
                raise TypeError("Autotuning requires PyTorch derivative buffers")
            # Preserve element strides, storage offset and the addressable
            # extent of views. The kernel can index beyond the logical view.
            storage = grad.untyped_storage()
            if storage in buffers:
                continue
            src = torch.empty(0, device=grad.device, dtype=torch.uint8).set_(storage, 0, (storage.nbytes(),), (1,))
            dst = torch.empty_like(src)
            buffers[storage] = dst.untyped_storage()
            fresh = isinstance(arg, _ZeroedInput) or name in self.opt.zeroed_grad_args
            whole = grad.is_contiguous() and grad.nbytes == storage.nbytes()
            self.reset.append((dst, None if fresh and whole else src))

        def view(tensor):
            if isinstance(tensor, torch.Tensor) and (dst := buffers.get(tensor.untyped_storage())) is not None:
                return tensor.new_empty(0).set_(dst, tensor.storage_offset(), tensor.size(), tensor.stride())
            return tensor

        self.trials = {}
        for name, arg in self.bindings.items():
            if isinstance(arg, Duplicated):
                self.trials[name] = replace(arg, val=view(arg.val), dval=view(arg.dval))
            elif isinstance(arg, Const):
                self.trials[name] = Const(view(arg.val))
            else:
                self.trials[name] = view(arg)

    def run(self, *args, **kwargs):
        activities = self.activities
        if self.trials is not None:
            activities = self.trials
            for dst, src in self.reset:
                if src is None:
                    dst.zero_()
                else:
                    dst.copy_(src)
        args = tuple(activities.get(name, value) for name, value in zip(self.names, args))
        return self.call(*args, **{name: activities.get(name, value) for name, value in kwargs.items()})

    def warmup(self, *args, **kwargs):
        return self.run(*args, warmup=True, **kwargs)


class _Search(Autotuner):
    """One invocation. Only the selected configurations survive the call."""

    def __init__(self, source, launch, key, cache, do_bench):
        super().__init__(
            launch, source.arg_names, source.configs, source.keys, source.reset_to_zero, source.restore_value,
            pre_hook=source.pre_hook if source.user_defined_pre_hook else None,
            post_hook=source.post_hook if source.user_defined_post_hook else None,
            prune_configs_by=dict(perf_model=source.perf_model, top_k=source.configs_top_k,
                                  early_config_prune=source.early_config_prune),
            do_bench=do_bench, cache_results=source.cache_results)
        self.cache = cache
        self.signature = key

    def _bench(self, *args, config, **kwargs):
        self.fn.prepare_trials()
        try:
            return super()._bench(*args, config=config, **kwargs)
        finally:
            self.fn.trials = None
            self.fn.reset.clear()

    def check_disk_cache(self, tuning_key, configs, bench_fn):
        # A primal and its derivatives have the same JIT function. Triton's
        # disk key must distinguish their activity patterns and compiler.
        key = (*tuning_key, repr((self.signature, _enzyme_version())))
        hit = super().check_disk_cache(key, configs, bench_fn)
        if hit:
            self.cache[tuning_key] = self.cache.pop(key)
        return hit


class _TunedAutodiff(_AutodiffKernel):

    def __init__(self, kernel, **options):
        if not isinstance(kernel.fn, JITFunction):
            raise TypeError("Apply triton.autotune directly to the Triton JIT function before differentiation")
        super().__init__(kernel.fn, **options)
        self._source = kernel
        self.configs = kernel.configs
        self.cache = {}
        if set(self._opt.saved_outputs).intersection(kernel.reset_to_zero):
            raise ValueError("Cannot reset a saved output during autotuning")

    def do_bench(self, kernel_call, quantiles):
        # A custom timer such as do_bench_cudagraph can start its
        # warmup on a different stream. Order the work once per tuning
        # candidate, outside the timed region and never on cache hits.
        if self._source._do_bench is not None:
            import torch
            if torch.cuda.is_available():
                torch.cuda.current_stream().synchronize()
        return self._source.do_bench(kernel_call, quantiles=quantiles)

    @property
    def primal(self):
        return self._source

    def run(self, *args, grid, warmup, **kwargs):
        from triton.runtime.driver import driver

        launch = _Launch(self, super().run, args, kwargs)
        # Dtypes of ordinary primals also appear in Triton's own tuning key.
        roles = tuple((name, type(arg).__name__, str(getattr(arg.dval, "dtype", None)))
                      for name, arg in launch.activities.items() if isinstance(arg, Duplicated))
        key = (self._mode, self._opt, self._strong_zero, self._configured_arg_activities, self._pass_pipeline,
               self._tensor_shape, driver.active.get_current_device(), roles)
        tuner = _Search(self._source, launch, key, self.cache.setdefault(key, {}), self.do_bench)

        def primal(name, arg):
            # A reset hook must never see an omitted output as its seed.
            if (isinstance(arg, _InferredOutput) and
                    (name in tuner.reset_to_zero or tuner.user_defined_pre_hook or tuner.user_defined_post_hook
                     or any(config.pre_hook for config in self.configs))):
                return arg.val.new_empty(arg.val.shape)
            return _value(arg)

        raw = tuple(primal(name, arg) for name, arg in zip(launch.names, args))
        meta = {name: primal(name, arg) for name, arg in kwargs.items()}
        if warmup:
            return tuner.warmup(*raw, grid=grid, **meta)
        result = tuner.run(*raw, grid=grid, warmup=False, **meta)
        self.best_config = tuner.best_config
        if hasattr(tuner, "configs_timings"):
            self.configs_timings = tuner.configs_timings
        return result
