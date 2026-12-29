"""Automatic differentiation for Triton kernels."""

from ._autodiff import Const, Duplicated, DuplicatedNoNeed, autodiff, fwddiff, saved_value, stop_gradient

__all__ = ["Const", "Duplicated", "DuplicatedNoNeed", "autodiff", "fwddiff", "saved_value", "stop_gradient"]


def __getattr__(name):
    if name == "torch":
        from importlib import import_module
        return import_module(".torch", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
