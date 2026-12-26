"""BF16 projections with a reduction order independent of packed row count.

cuBLAS may change how it rounds a long dot product when a batch gets shorter.
Ask cuBLASLt for its choice on a fixed length-derived capacity, then verify and
apply that same algorithm to the live rows without padding a matrix or altering
PyTorch backend flags. Per-device cuBLASLt handles persist for process lifetime
so async kernels never race handle destruction, and heuristic keys are memoized
per (device, model shape, capacity, workspace limit).
"""
from __future__ import annotations

import atexit
from contextlib import ExitStack, contextmanager
import ctypes as ct
import functools
import os
import threading

import torch

# Public CUDA / cuBLASLt ABI (cudaDataType_t, cublasComputeType_t,
# cublasLtMatmulDescAttributes_t and cublasLtMatmulPreferenceAttributes_t).
_F32, _BF16, _COMPUTE_F32 = 0, 14, 68
_TRANSA, _TRANSPOSE = 3, 1
_EPILOGUE, _RELU = 7, 2
_MAX_WORKSPACE_BYTES = 1
_REDUCTION_SCHEME_MASK = 3
_NO_REDUCTION = 0
_ALIGNMENT = 256  # cuBLASLt default minimum buffer alignment, bytes
_DEFAULT_WORKSPACE_BYTES = 32 << 20  # PyTorch standard 32 MiB cuBLASLt workspace fallback
_P, _I, _S, _U, _L = ct.c_void_p, ct.c_int, ct.c_size_t, ct.c_uint64, ct.c_int64

_HANDLE_LOCK = threading.Lock()
_DEVICE_HANDLES: dict[int, ct.c_void_p] = {}
_KEY_CACHE: dict[tuple[int, int, int, int, int, int], tuple[bytes, ...]] = {}


class _Result(ct.Structure):
    # cublasLtMatmulHeuristicResult_t; the first field is cublasLtMatmulAlgo_t.
    _fields_ = [("algo", _U * 8), ("workspace", _S), ("state", _I),
                ("waves", ct.c_float), ("reserved", _I * 4)]


@functools.lru_cache(maxsize=1)
def _api():
    # Bind only the library PyTorch already loaded, never search the cwd or
    # mix a system toolkit with a wheel's different CUDA runtime.
    lib = ct.CDLL(torch._C.__file__)
    for name, args in (
        ("Create", [_P]), ("Destroy", [_P]),
        ("MatrixLayoutCreate", [_P, _I, _U, _U, _L]), ("MatrixLayoutDestroy", [_P]),
        ("MatmulDescCreate", [_P, _I, _I]), ("MatmulDescDestroy", [_P]),
        ("MatmulDescSetAttribute", [_P, _I, _P, _S]),
        ("MatmulPreferenceCreate", [_P]), ("MatmulPreferenceDestroy", [_P]),
        ("MatmulPreferenceSetAttribute", [_P, _I, _P, _S]),
        ("MatmulAlgoGetHeuristic", [_P] * 7 + [_I, _P, _P]),
        ("MatmulAlgoCheck", [_P] * 8),
        ("Matmul", [_P] * 14 + [_S, _P]),
    ):
        fn = getattr(lib, "cublasLt" + name)
        fn.argtypes, fn.restype = args, _I
        setattr(lib, name, fn)
    return lib


def _check(status):
    if status:
        raise RuntimeError(f"cuBLASLt status {status}")


def _set(fn, obj, key, value):
    _check(fn(obj, key, ct.byref(value), ct.sizeof(value)))


def _make(stack, api, name, *args):
    handle = _P()
    _check(getattr(api, name + "Create")(ct.byref(handle), *args))
    stack.callback(getattr(api, name + "Destroy"), handle)
    return handle


def _workspace_limit_bytes() -> int:
    getter = getattr(torch.backends.cuda, "cublas_workspace_size", None)
    if getter is not None:
        return int(getter())
    cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "").strip()
    if cfg == ":0:0":
        return 0
    return _DEFAULT_WORKSPACE_BYTES


def _device_handle(api, device: torch.device) -> ct.c_void_p:
    dev_idx = int(device.index if device.index is not None else torch.cuda.current_device())
    with _HANDLE_LOCK:
        h = _DEVICE_HANDLES.get(dev_idx)
        if h is None:
            with torch.cuda.device(dev_idx):
                h = _P()
                _check(api.Create(ct.byref(h)))
            _DEVICE_HANDLES[dev_idx] = h
        return h


def _cleanup_handles() -> None:
    try:
        api = _api()
    except Exception:
        return
    with _HANDLE_LOCK:
        items = list(_DEVICE_HANDLES.items())
        _DEVICE_HANDLES.clear()
        _KEY_CACHE.clear()
    for dev_idx, h in items:
        try:
            with torch.cuda.device(dev_idx):
                api.Destroy(h)
        except Exception:
            pass


atexit.register(_cleanup_handles)


class _Projection:
    def __init__(self, owner, stack, rows, k, n, full, *, relu=False):
        self.owner = owner
        self.shapes = ((rows, k), (n, k), (rows, n))
        self.alpha, self.beta = ct.c_float(1), ct.c_float(0)
        api = owner.api
        self.desc = _make(stack, api, "MatmulDesc", _COMPUTE_F32, _F32)
        _set(api.MatmulDescSetAttribute, self.desc, _TRANSA, _I(_TRANSPOSE))
        if relu:
            _set(api.MatmulDescSetAttribute, self.desc, _EPILOGUE, _I(_RELU))

        # CUDA layouts are column-major; represent X @ W.T as W @ X.T.
        def layout(height, width):
            return _make(stack, api, "MatrixLayout", _BF16, height, width, height)

        self.a = layout(k, n)
        self.b, self.d = layout(k, rows), layout(n, rows)
        b, d = (self.b, self.d) if rows == full else (layout(k, full), layout(n, full))
        result = _Result()
        count = _I()
        _check(api.MatmulAlgoGetHeuristic(owner.handle, self.desc, self.a, b, d, d,
                                          owner.pref, 1, ct.byref(result), ct.byref(count)))
        if count.value != 1 or result.state:
            raise RuntimeError("No cuBLASLt projection for this layout")
        checked = _Result()
        _check(api.MatmulAlgoCheck(owner.handle, self.desc, self.a, self.b, self.d,
                                   self.d, ct.byref(result.algo), ct.byref(checked)))
        _check(checked.state)
        self.plan = result
        owner.required = max(owner.required, checked.workspace)

    def __call__(self, x, wt, out):
        owner = self.owner
        for t, shape in zip((x, wt.t(), out), self.shapes):
            if (t.shape != shape or t.dtype != torch.bfloat16 or t.device != owner.device
                    or not t.is_contiguous() or t.is_neg() or t.data_ptr() % _ALIGNMENT):
                raise RuntimeError("Unexpected packed BF16 projection layout")
        y = out.data_ptr()
        _check(owner.api.Matmul(
            owner.handle, self.desc, ct.byref(self.alpha), wt.data_ptr(), self.a,
            x.data_ptr(), self.b, ct.byref(self.beta), y, self.d, y, self.d,
            ct.byref(self.plan.algo), owner.ptr, owner.required, owner.stream,
        ))


class _PlanSet:
    def __init__(self, stack, api, x):
        self.api, self.device = api, x.device
        self.handle = _device_handle(api, self.device)
        self.pref = _make(stack, api, "MatmulPreference")
        self.stream = torch.cuda.current_stream(self.device).cuda_stream
        self.required = 0
        # The same algorithm descriptor can still choose a different
        # split-K tree at each row count. Keep each dot product local.
        _set(api.MatmulPreferenceSetAttribute, self.pref, _REDUCTION_SCHEME_MASK, _I(_NO_REDUCTION))
        ws_lim = _workspace_limit_bytes()
        _set(api.MatmulPreferenceSetAttribute, self.pref, _MAX_WORKSPACE_BYTES, _S(ws_lim))


@contextmanager
def _plans(x, config, rows, capacity):
    with torch.cuda.device(x.device), ExitStack() as stack:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("cuBLASLt plan creation requires an uncaptured CUDA stream")
        group = _PlanSet(stack, _api(), x)
        d = int(config.d_model)
        z = int(config.num_heads * config.d_kv)
        f = int(config.d_ff)
        plans = (
            _Projection(group, stack, rows, d, 3 * z, capacity),
            _Projection(group, stack, rows, z, d, capacity),
            _Projection(group, stack, rows, d, f, capacity, relu=True),
            _Projection(group, stack, rows, f, d, capacity),
        )
        yield group, plans


def projection_key(parameter, config, capacity):
    """Equality key only; memoized per (device, model dims, capacity, workspace limit)."""
    dev_idx = int(parameter.device.index if parameter.device.index is not None else torch.cuda.current_device())
    ck = (
        dev_idx,
        int(config.d_model),
        int(config.num_heads * config.d_kv),
        int(config.d_ff),
        int(capacity),
        _workspace_limit_bytes(),
    )
    cached = _KEY_CACHE.get(ck)
    if cached is not None:
        return cached
    with _plans(parameter, config, capacity, capacity) as (_, plans):
        key = tuple(bytes(p.plan.algo) for p in plans)
    _KEY_CACHE[ck] = key
    return key


def check_packed_plans(parameter, config, capacities: tuple[int, ...], rows_samples: tuple[int, ...]) -> None:
    """Verify every packed projection plan across representative capacities and row counts at load."""
    for cap in capacities:
        projection_key(parameter, config, cap)
        for rows in rows_samples:
            if 0 < rows <= cap:
                with _plans(parameter, config, rows, cap):
                    pass


@contextmanager
def packed_projections(x, config, capacity):
    """Yield four operations in encoder order, on the calling CUDA stream."""
    with _plans(x, config, int(x.shape[0]), capacity) as (group, plans):
        scratch = torch.empty(group.required, dtype=torch.uint8, device=x.device)
        group.ptr = scratch.data_ptr()
        yield plans
