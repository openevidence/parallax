"""Delay Numba until a portable fallback is actually called.

A Numba kernel can call other kernels in the same module. Publish all of
that module's dispatchers and prange together, before compiling any of them.
Previously imported references still call the same dispatcher. Numerical
reference implementations remain available through .py_func as usual.
"""
from __future__ import annotations

from functools import wraps
from threading import RLock

_lock = RLock()
prange = range


def njit(**options):
    def decorate(fn):
        @wraps(fn)
        def delayed(*args, **kwargs):
            return _dispatcher(delayed)(*args, **kwargs)

        delayed.py_func = fn
        delayed._jit_options = options
        delayed._compiled = None
        return delayed
    return decorate


def _dispatcher(kernel):
    with _lock:
        if kernel._compiled is None:
            import numba
            namespace = kernel.py_func.__globals__
            group = {name: value for name, value in namespace.items()
                     if type(value) is type(kernel) and hasattr(value, '_jit_options')
                     and value.py_func.__globals__ is namespace}
            compiled = {k: numba.njit(**k._jit_options)(k.py_func)
                        for k in set(group.values()) | {kernel}}
            namespace.update(prange=numba.prange, **{n: compiled[k] for n, k in group.items()})
            for k, dispatch in compiled.items():
                k._compiled = dispatch
        return kernel._compiled
