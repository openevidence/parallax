"""Map immutable on-disk partitions to reproducible numerical work units.

A partition changes the shape of reductions (and the set/order of local
winners on a tie), even when the model outputs are identical. Use the
writer's sequence order *globally*, then cut that stream by the same
residue capacity regardless of the input files. The index the caller sees
is unchanged. Only record metadata scales with database size in RAM.
"""
from __future__ import annotations

import copy
import hashlib
import errno
import os
import tempfile

import numpy as np
from ._fallback import njit

from . import _stream
from ._defaults import DEFAULT_BLOCK_AA_LIMIT


_RESIDUES = ("t_aa", "t_3di", "t_rvq", "t_bias")


def _ranges(offsets, capacity):
    """Contiguous half-open row ranges. Never split an individual target."""
    i = 0
    while i < len(offsets) - 1:
        end = int(np.searchsorted(offsets, int(offsets[i]) + capacity, side="right")) - 1
        end = max(end, i + 1)
        yield i, end
        i = end


class _Slices:
    """An ordered span crossing file boundaries, without rewriting the database.

    The GPU loader walks physical slices in order. Only callers that really
    need a contiguous host buffer (e.g. CPU fallback) concatenate the span.
    """
    def __init__(self, parts):
        self.parts = tuple(parts)
        self.dtype = self.parts[0].dtype
        self.nbytes = sum(a.nbytes for a in parts)

    def __len__(self):
        return self.nbytes // self.dtype.itemsize

    def view(self, dtype):
        return _Slices(tuple(p.view(dtype) for p in self.parts))

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("Cannot expose disjoint arrays without a copy")
        flat = np.concatenate(self.parts, dtype=dtype)
        _drop(self)
        return flat


def _span(blocks, ends, key, lo, hi):
    parts = []
    i = int(np.searchsorted(ends, lo, side="right"))
    while lo < hi:
        block = blocks[i]
        right = min(hi, int(ends[i]))
        if right > lo:
            a, b = lo - block.global_t_offset, right - block.global_t_offset
            parts.append(getattr(block, key)[block.t_offsets[a]:block.t_offsets[b]])
        lo = right
        i += 1
    return parts[0] if len(parts) == 1 else _Slices(parts)


def _drop(array):
    for a in array.parts if isinstance(array, _Slices) else (array,):
        _stream._forget(_stream._mapping(a.reshape(-1)))


def _row_key(blocks, starts, k):
    # Only disambiguate rows with identical writer keys (duplicate identifiers
    # are allowed). Byte-identical occurrences can be freely interchanged.
    b = int(np.searchsorted(starts, k, side="right")) - 1
    block = blocks[b]
    i = k - starts[b]
    residues = slice(*block.t_offsets[i:i + 2])
    parts = [getattr(block, key)[residues].tobytes() for key in _RESIDUES]
    for key in ("t_pq", "t_emb_c"):
        field = getattr(block, key)
        if field is not None:
            parts.append(field[i].tobytes())
    return tuple(parts)


def _order(blocks, sizes, names):
    n = len(sizes)
    hashes = np.empty(n, dtype=">u8")
    starts = [b.global_t_offset for b in blocks]
    for blk, first in zip(blocks, starts):
        aa = memoryview(blk.t_aa)
        offsets = blk.t_offsets
        for lo, hi in _ranges(offsets, DEFAULT_BLOCK_AA_LIMIT):
            # Read in native writer order without making a bytes copy per target.
            hashes[first + lo:first + hi].view("V8")[:] = np.fromiter(
                (hashlib.blake2b(aa[a:b], digest_size=8).digest()
                 for a, b in zip(offsets[lo:hi], offsets[lo + 1:hi + 1])),
                dtype="V8", count=hi - lo,
            )
            _drop(blk.t_aa)
    order = (np.arange(n) if np.all(hashes[:-1] <= hashes[1:])
             else np.argsort(hashes, kind="stable"))
    h = hashes[order]
    links = h[1:] == h[:-1]
    if links.any():
        tied = np.flatnonzero(np.r_[links, False] | np.r_[False, links])
        ids = order[tied]
        labels = np.asarray(names, dtype=object)[ids]
        same = hashes[ids[1:]] == hashes[ids[:-1]]
        l, r = sizes[ids[:-1]], sizes[ids[1:]]
        # A preordered index may contain millions of repeated sequences.
        # Do not perform another global string sort on such databases.
        if (same & ((l > r) | ((l == r) & (labels[:-1] > labels[1:])))).any():
            ranks = np.lexsort((labels, sizes[ids], hashes[ids]))
            order[tied] = ids = ids[ranks]
            labels = labels[ranks]
        del l, r
        duplicate = ((labels[1:] == labels[:-1]) & (sizes[ids[1:]] == sizes[ids[:-1]])
                     & (hashes[ids[1:]] == hashes[ids[:-1]]))
        if duplicate.any():
            bounds = np.flatnonzero(np.diff(np.r_[False, duplicate, False]))
            for i, j in bounds.reshape(-1, 2):
                order[tied[i:j+1]] = sorted(ids[i:j+1], key=lambda k: _row_key(blocks, starts, k))
    return order


@njit(cache=True, nogil=True)
def _gather(src, dst, rows, old, new, dst_rows, base=0):
    for k in range(len(rows)):
        i = rows[k]
        source = old[i] - base
        length = old[i+1] - old[i]
        offset = new[dst_rows[k]]
        for j in range(length):
            dst[offset+j] = src[source+j]


def _call_with_models(fn, *args, models=None):
    if models is None:
        return fn(*args)
    try:
        return fn(*args, models=models)
    except TypeError:
        return fn(*args)


def selected_arrays(block, device, ids, *, models=None):
    """Pack only referenced rows for one operation, keeping the original ids.

    Unreferenced rows have length zero in both host and device copies. Never
    use these offsets for database statistics or full-block prefiltering.
    """
    if device is None:
        return block._target_views(), None
    if ids is None or block._gpu_dp is not None:
        return block._target_views(), _call_with_models(block.get_gpu_dp, device, models=models)
    ids = np.asarray(ids)
    if not ids.size:
        return block._target_views(), None
    if ids.min() < 0 or ids.max() >= block.n_targets:
        raise IndexError("Selected target outside its block")
    used = np.zeros(block.n_targets, dtype=bool)
    used[ids] = True
    rows = np.flatnonzero(used)
    if len(rows) == block.n_targets:
        return block._target_views(), _call_with_models(block.get_gpu_dp, device, models=models)
    old = block.t_offsets
    offsets = np.zeros_like(old)
    offsets[rows + 1] = old[rows + 1] - old[rows]
    np.cumsum(offsets, out=offsets)
    packed = {"t_offsets": offsets}
    for key in _RESIDUES:
        field = getattr(block, key)
        if not len(field):
            packed[key] = field
            continue
        if len(field) != old[-1]:
            raise ValueError("Incorrect target column length: " + key)
        out = np.empty(offsets[-1], dtype=field.dtype)
        start = left = 0
        for piece in field.parts if isinstance(field, _Slices) else (field,):
            stop = start + len(piece)
            # File boundaries always lie between records.
            end = np.searchsorted(old, stop, side="left")
            right = np.searchsorted(rows, end)
            selected = rows[left:right]
            _gather(piece, out, selected, old, offsets, selected, start)
            start, left = stop, right
        _drop(field)
        packed[key] = out
    return packed, _call_with_models(block._upload_store, device, packed, models=models)


def _materialize(shape, dtype, write, mapped):
    """Produce a read-only column; large working sets live on scratch disk."""
    if not mapped or not shape[0]:
        result = np.empty(shape, dtype)
        write(result)
        result.flags.writeable = False
        return result
    with tempfile.TemporaryFile() as file:
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        if hasattr(os, "posix_fallocate"):
            try:
                os.posix_fallocate(file.fileno(), 0, size)
            except OSError as exc:
                if exc.errno not in (errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS, errno.ENOTSUP):
                    raise
                file.truncate(size)
        else:
            file.truncate(size)
        writable = np.memmap(file, mode="r+", dtype=dtype, shape=shape)
        write(writable)
        writable.flush()
        del writable
        return np.memmap(file, mode="r", dtype=dtype, shape=shape)


def missing_bias(offsets, aa, structure, compute, matrix, partitioned):
    """Precomputed bias is absent in some v2 indexes. Each row is independent."""
    if len(aa) <= DEFAULT_BLOCK_AA_LIMIT and not partitioned:
        return compute(offsets, aa, structure, matrix)

    def write(out):
        for i, j in _ranges(offsets, DEFAULT_BLOCK_AA_LIMIT):
            s = slice(offsets[i], offsets[j])
            out[s] = compute(offsets[i:j+1] - offsets[i], aa[s], structure[s], matrix)
            _drop(aa)
            _drop(structure)
            _stream._forget(out._mmap)

    return _materialize(aa.shape, np.uint8, write, True)


def background(structure):
    # bincount converts its input to intp; account for that expansion.
    tile = max(1, DEFAULT_BLOCK_AA_LIMIT // np.dtype(np.intp).itemsize)
    total = np.zeros(20, dtype=np.int64)
    for i in range(0, len(structure), tile):
        total += np.bincount(structure[i:i+tile] & 31, minlength=20)[:20]
        _drop(structure)
    return total


def _row_moves(blocks, order, ranges):
    """Bucket rows once. Every target belongs to exactly one copy operation.

    Build the destination a slab at a time: flushing after each *input*
    block instead would dirty almost every output page once per block on
    interleaved data. Split long source files by the same residency bound.
    """
    sources, ends = [], []
    for block in blocks:
        for _, e in _ranges(block.t_offsets, DEFAULT_BLOCK_AA_LIMIT):
            sources.append(block)
            ends.append(block.global_t_offset + e)
    ends = np.asarray(ends)
    moves = []
    for i, j in ranges:
        chunk = np.searchsorted(ends, order[i:j], side="right")
        dest = i + np.argsort(chunk, kind="stable")
        chunks = chunk[dest-i]
        cuts = np.r_[0, np.flatnonzero(np.diff(chunks)) + 1, len(dest)]
        groups = []
        for a, b in zip(cuts, cuts[1:]):
            src = sources[chunks[a]]
            dst = dest[a:b]
            groups.append((src, order[dst] - src.global_t_offset, dst))
        moves.append(groups)
    return moves


def _column(blocks, key, offsets, moves, ranges):
    """Pack a canonical column, without keeping the full input or output hot."""
    per_residue = key in _RESIDUES
    exemplar = next(getattr(b, key) for b in blocks if b.n_targets)
    n = int(offsets[-1]) if per_residue else len(offsets) - 1
    if exemplar is None:
        raise ValueError("Missing index column: " + key)
    shape = (n, *exemplar.shape[1:])
    dtype = exemplar.dtype
    for block in blocks:
        if not block.n_targets:
            continue
        src = getattr(block, key)
        if src is None or src.shape[1:] != shape[1:] or src.dtype != dtype:
            raise ValueError("Incompatible index columns across partitions: " + key)
        if len(src) != (block.total_aa if per_residue else block.n_targets):
            raise ValueError("Incorrect target column length: " + key)

    def pieces():
        if moves is None:
            # Identity order: feed contiguous immutable file slices directly.
            for block in blocks:
                src, old = getattr(block, key), block.t_offsets
                for i, j in _ranges(old, DEFAULT_BLOCK_AA_LIMIT):
                    yield src[old[i]:old[j]] if per_residue else src[i:j]
                    _drop(src)
            return
        for (i, j), groups in zip(ranges, moves):
            # A scatter into file-backed pages repeatedly dirties nearly every
            # destination page. Gather one bounded slab, then write it once.
            count = offsets[j] - offsets[i] if per_residue else j - i
            work = np.empty((count, *shape[1:]), dtype=dtype)
            local = offsets[i:j+1] - offsets[i] if per_residue else None
            for block, rows, dest in groups:
                src = getattr(block, key)
                if per_residue:
                    _gather(src, work, rows, block.t_offsets, local, dest-i)
                else:
                    work[dest-i] = src[rows]
                _drop(src)
            yield work
            del work

    if not shape[0]:
        empty = np.empty(shape, dtype)
        empty.flags.writeable = False
        return empty
    # Even a single computation unit can span many on-disk files. Keep
    # assembled residues reclaimable between alignment and query encoding.
    with tempfile.TemporaryFile() as file:
        for part in pieces():
            part.tofile(file)
            del part
        file.flush()
        return np.memmap(file, mode="r", shape=shape, dtype=dtype)


def _release_dp_if_vram_tight(block):
    """Drop a retained GPU residue copy before encoding only when free CUDA memory is tight."""
    dp = getattr(block, "_gpu_dp", None)
    if dp is None:
        block._gpu_dp_tried = False
        return
    import torch
    if not torch.cuda.is_available():
        block._release_dp()
        return
    dev_idx = getattr(block, "_gpu_dp_dev", None)
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    need_bytes = sum(t.numel() * t.element_size() for t in dp.values()) if isinstance(dp, dict) else 0
    free_bytes, _ = torch.cuda.mem_get_info(dev_idx)
    if free_bytes < need_bytes + 2 * (1024 ** 3):
        block._release_dp()


def prepare_inputs(index, use_gpu, encode):
    """Overlap independent cold host ordering with the first GPU encode.

    Ordering a multi-unit database and encoding a full query can each need
    the entire host workspace. Keep these phases separate in that case.
    The encoder stays on the calling thread. A ready single-unit index keeps
    its GPU residue copy across repeat calls unless free VRAM is tight.
    """
    if (use_gpu and index.format_version == 2 and index.n_targets
            and index.total_aa <= DEFAULT_BLOCK_AA_LIMIT
            and not getattr(index, "_execution", None)):
        from concurrent.futures import ThreadPoolExecutor
        if len(index.blocks) == 1:
            _release_dp_if_vram_tight(index.blocks[0])
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(execution_index, index)
            encoded = encode()
            return pending.result(), encoded
    view = execution_index(index)
    if use_gpu and len(view.blocks) == 1:
        _release_dp_if_vram_tight(view.blocks[0])
    return view, encode()


def execution_index(index):
    """Keep public file boundaries intact; cache only as long as the index."""
    blocks = index.blocks
    if index.format_version == 1 or not index.n_targets:
        return index
    cache = getattr(index, "_execution", None)
    if cache:
        return cache[0] if cache[0] is not None else index
    for b in blocks:
        if not len(b.t_offsets) or b.t_offsets[0] != 0 or any(
            len(getattr(b, key)) != b.total_aa for key in _RESIDUES
        ):
            raise ValueError("Invalid target residue columns or offsets")
    sizes = np.concatenate([np.diff(b.t_offsets) for b in blocks])
    names = [s for b in blocks for s in b.names]
    if len(names) != len(sizes) or np.any(sizes < 0):
        raise ValueError("Invalid target names or offsets")
    order = _order(blocks, sizes, names)
    identity = bool(np.all(order[1:] > order[:-1]))
    offsets = np.empty(len(order)+1, np.int64)
    offsets[0] = 0
    np.cumsum(sizes[order], out=offsets[1:])
    ranges = list(_ranges(offsets, DEFAULT_BLOCK_AA_LIMIT))
    if identity and [b.n_targets for b in blocks] == [end-start for start, end in ranges]:
        index._execution = [None]
        return index
    moves = None if identity else _row_moves(blocks, order, ranges)
    if not identity:
        names = [names[i] for i in order]
    del order, sizes
    view = copy.copy(index)
    view.blocks = []
    view._global_ban_masks = None
    for i, (s, e) in enumerate(ranges):
        b = copy.copy(blocks[0])
        b._execution = None
        b._seq_digests_u64 = None
        b._clear_buffers()
        b.names = names[s:e]
        b.t_offsets = offsets[s:e+1] - offsets[s]
        b.n_targets, b.total_aa = e-s, int(b.t_offsets[-1])
        b.block_id, b.global_t_offset = i, s
        view.blocks.append(b)
    ends = np.cumsum([b.n_targets for b in blocks])
    def attach(key):
        if all(getattr(b, key) is None for b in blocks):
            return
        if identity and len(ranges) > 1 and key in _RESIDUES:
            for b, (s, e) in zip(view.blocks, ranges):
                setattr(b, key, _span(blocks, ends, key, s, e))
            return
        if identity and len(blocks) == 1:
            column = getattr(blocks[0], key)
        else:
            column = _column(blocks, key, offsets, moves, ranges)
        for b, (s, e) in zip(view.blocks, ranges):
            sl = slice(offsets[s], offsets[e]) if key in _RESIDUES else slice(s, e)
            setattr(b, key, column[sl])

    if identity and len(ranges) > 1:
        for key in _RESIDUES:
            attach(key)
    else:
        # Each column has its own input mappings, staging and scratch file.
        # Join and propagate exceptions before publishing the view.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=len(_RESIDUES)) as pool:
            list(pool.map(attach, _RESIDUES))
    for key in ("t_pq", "t_emb_c"):
        attach(key)
    # One invalidation severs the references to every derived block. A live
    # search still owns its view, including all its read-only mappings.
    index._execution = [view]
    view._execution = [None]
    for block in blocks:
        block._execution = index._execution
    return view
