"""Automatic differentiation for Triton kernels."""

from ._autodiff import Const, Duplicated, DuplicatedNoNeed, SavedOutput, autodiff, fwddiff

__all__ = ["Const", "Duplicated", "DuplicatedNoNeed", "SavedOutput", "autodiff", "fwddiff"]


def __getattr__(name):
    if name == "torch":
        from importlib import import_module
        return import_module(".torch", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
