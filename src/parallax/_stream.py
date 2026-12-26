"""Bound the live host pages of immutable targets; no index or arithmetic changes."""
from __future__ import annotations
import mmap
import numpy as np
import torch


def _mapping(source):
    if not isinstance(source, np.ndarray) or source.flags.writeable or source.ndim != 1:
        return None
    if not (source.flags.c_contiguous and hasattr(mmap, 'MADV_DONTNEED')):
        return None
    # A private *writable* copy-on-write mapping could lose genuine changes on discard.
    # Only index arrays opened read-only are eligible.
    while isinstance(source, np.ndarray):
        if isinstance(source, np.memmap):
            m = getattr(source, '_mmap', None)
            if source.mode == 'r' and isinstance(m, mmap.mmap) and hasattr(m, 'madvise'):
                return m
            return None
        source = source.base
    return None


def _forget(m):
    if m is not None:
        try:
            m.madvise(mmap.MADV_DONTNEED)
        except (OSError, ValueError):
            pass  # residency advice only


def upload(x, dev, budget):
    from .dp import _CUDA_LIB
    copy = getattr(_CUDA_LIB, "parallax_cuda_readonly_to_device", None)
    if hasattr(x, "parts"):
        result = torch.empty(len(x), device=dev, dtype=torch.from_numpy(np.empty(0, x.dtype)).dtype)
        base = 0
        for part in x.parts:
            n = max(1, budget // x.dtype.itemsize) if budget else max(1, len(part))
            m = _mapping(part)
            if copy is not None and result.is_cuda and m is not None:
                with torch.cuda.device(result.device):
                    stream = torch.cuda.current_stream(result.device).cuda_stream
                    for i in range(0, len(part), n):
                        chunk = part[i:i + n]
                        rc = copy(result[base + i:].data_ptr(), chunk.ctypes.data, chunk.nbytes, stream)
                        if rc:
                            raise RuntimeError(f"CUDA target transfer failed with error {rc}")
                        _forget(m)
            else:
                for i in range(0, len(part), n):
                    j = min(i + n, len(part))
                    result[base + i:base + j].copy_(torch.from_numpy(part[i:j].copy()))
                    _forget(m)
            _forget(m)
            base += len(part)
        return result
    m = _mapping(x)
    if m is None or budget <= 0 or x.nbytes <= budget:
        result = torch.tensor(x, device=dev)
    else:
        n = max(1, budget // x.itemsize)
        result = torch.empty(len(x), device=dev, dtype=torch.from_numpy(np.empty(0, x.dtype)).dtype)
        if copy is not None and result.is_cuda:
            with torch.cuda.device(result.device):
                stream = torch.cuda.current_stream(result.device).cuda_stream
                for start in range(0, len(x), n):
                    part = x[start:start + n]
                    rc = copy(result[start:].data_ptr(), part.ctypes.data, part.nbytes, stream)
                    if rc:
                        raise RuntimeError(f"CUDA target transfer failed with error {rc}")
                    _forget(m)
        else:
            for start in range(0, len(x), n):
                part = x[start:start + n].copy()
                result[start:start + n].copy_(torch.from_numpy(part))
                _forget(m)
    _forget(m)
    return result


def hardware_bytes(gpu):
    if gpu is None:
        return 0
    from .dp import _get_cuda_l2_sm
    return _get_cuda_l2_sm(gpu['t_aa'].device.index)[0]


def tiled(fn, budget, target_pos, n_columns, *args, **kwargs):
    # The result is a function of a *single* query window and a *single* target,
    # with no cardinality-dependent terms. All offsets, matrix arguments, order
    # of arithmetic on a row and query identities remain unchanged.
    pt = args[1]
    if not budget or len(pt) == 0:
        return fn(*args, **kwargs)
    offsets = args[target_pos]
    cols = [x for x in (*args[target_pos+1:target_pos+1+n_columns], kwargs.get('t_rvq_flat'), kwargs.get('t_3di_flat')) if x is not None and len(x)]
    maps = [_mapping(x) for x in cols]
    if not maps or any(m is None for m in maps):
        return fn(*args, **kwargs)
    size = sum(x.itemsize for x in cols)
    result = np.empty(len(pt), np.float32)
    # Never split a target. One large target may itself exceed this working set.
    block = max(1, budget // size)
    if offsets[-1] <= block:
        out = fn(*args, **kwargs)
        for m in maps:
            _forget(m)
        return out
    keys = offsets[pt] // block
    perm = np.argsort(keys, kind='stable')
    keys = keys[perm]
    bounds = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(pt)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        take = perm[a:b]
        result[take] = fn(*(x[take] for x in args[:4]), *args[4:], **kwargs)
        for m in maps:
            _forget(m)
    return result

def prefilter_with_statistics(launch, windows, width, extended, device, statistics, *args):
    """Overlap read-only host query statistics with independent posting traversal."""
    def retrieve():
        if device and width < extended <= 512 and len(windows[0]):
            try:
                all_ids = launch(*windows, extended, store=True)
                return all_ids[:, :width].cpu().numpy(), all_ids
            except torch.cuda.OutOfMemoryError:
                pass
        return launch(*windows, width)[0], None

    if not device:
        ids, extra = retrieve()
        return ids, extra, statistics(*args)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(statistics, *args)
        ids, extra = retrieve()
        return ids, extra, future.result()


def independent_slices(n, cache_rows, work):
    """Schedule elementwise work, not reductions. Keep scratch within one tile."""
    from concurrent.futures import ThreadPoolExecutor
    count = (n + cache_rows - 1) // cache_rows
    jobs = min(count, torch.get_num_threads()) if count > 1 else 1
    if jobs <= 1 or np.geterrcall() is not None:
        for start in range(0, n, cache_rows):
            work(slice(start, start + cache_rows))
        return
    policy = np.geterr()
    span = max(1, cache_rows // jobs)
    def part(lane):
        with np.errstate(**policy):
            for start in range(lane * span, n, jobs * span):
                work(slice(start, start + span))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(part, range(jobs)))


def unique_pairs(q, t, skip_keys, dev):
    keys = torch.from_numpy(q).to(dev, dtype=torch.int64, non_blocking=True)
    keys = keys << 32
    keys.bitwise_or_(torch.from_numpy(t).to(dev, dtype=torch.int64, non_blocking=True))
    unique = torch.unique(keys, sorted=True)
    del keys
    if skip_keys is not None and len(skip_keys):
        exclude = torch.from_numpy(skip_keys.astype(np.int64, copy=False)).to(dev)
        pos = torch.searchsorted(exclude, unique)
        pos.clamp_max_(len(exclude) - 1)
        unique = unique[exclude[pos] != unique]
    columns = torch.stack(((unique >> 32).int(), unique.int())).cpu().numpy()
    return columns[0], columns[1]
