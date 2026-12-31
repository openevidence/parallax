"""Collect independent row identities and global posting frequencies in one transfer."""
from __future__ import annotations
from ._device import backend, fetch as to_host, send as to_device

import ctypes
import numpy as np

from . import _host_arrays, _stream
from .dp import _CUDA_LIB, _get_cuda_l2_sm
from .prefilter import AA_TO_M11, _HAS_CUDA_CSR, _CUDA_COUNT_EXT, choose_block_seed_params, count_ext_block_seed_level, _make_ext_id_map, wrap_ext_seed_df


_keys = getattr(_CUDA_LIB, 'parallax_cuda_row_keys', None)
if _keys is not None:
    _keys.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4
    _keys.restype = ctypes.c_int


def _collect(blocks, n, params, device, ranges, capacity):
    wm, nm, w3, n3, max_df = params
    widths = (nm,) * 4 + (n3,) * 2
    xp = backend(device)
    stream = xp.cuda.current_stream().cuda_stream
    budget = _get_cuda_l2_sm(xp.cuda.current_device())[0]
    m11 = to_device(np.ascontiguousarray(AA_TO_M11, np.uint8), device)
    # Each individual count fits int32 because one key can occur at most
    # once per position in that table. The cross-slab sum needs int64.
    totals = [xp.zeros(k, dtype=xp.int64, device=device) for k in widths]
    scratch = xp.empty(max(widths), dtype=xp.int32, device=device)
    writer = np.empty(n, dtype='>u8')
    left, right = (np.empty(n, dtype=np.uint64) for _ in range(2))
    for b in blocks:
        for lo, hi in ranges(b.t_offsets, capacity):
            x, y = int(b.t_offsets[lo]), int(b.t_offsets[hi])
            na, nr = y - x, hi - lo
            if max(na, nr) >= (1 << 31):
                return None
            offs = to_device(b.t_offsets[lo:hi + 1] - x, device)
            aa = _stream.upload(b.t_aa[x:y], device, budget)
            state = _stream.upload(b.t_3di[x:y], device, budget)
            dev_keys = xp.empty((3, nr), dtype=xp.int64, device=device)
            rc = _keys(nr, offs.data_ptr(), aa.data_ptr(), dev_keys.data_ptr(), stream)
            if rc:
                raise RuntimeError(f'CUDA row identification failed with error {rc}')
            bits = min(31, (((1 << 32) - na) // nr).bit_length() - 1)
            pages = xp.empty((nr + (na >> bits), 4), device=device, dtype=xp.int32)
            for k, counter in enumerate(totals):
                freq = scratch[:widths[k]].zero_()
                rc = _CUDA_LIB.parallax_cuda_build_seed_table_paged(
                    nr, offs.data_ptr(), aa.data_ptr(), state.data_ptr(), m11.data_ptr(),
                    k, wm, nm, w3, n3, 1, freq.data_ptr(), 0, 0, pages.data_ptr(), bits, stream)
                if rc:
                    raise RuntimeError(f'CUDA posting count failed with error {rc}')
                counter.add_(freq)
            keys = to_host(dev_keys).view(np.uint64)
            first = int(b.global_t_offset) + lo
            sl = slice(first, first + nr)
            writer[sl] = keys[0].view('>u8')
            left[sl], right[sl] = keys[1:]
            del aa, state, dev_keys, pages, offs
    base_masks = [to_host(total).astype(np.int64, copy=False) for total in totals]
    if max_df > 0:
        empty_i32 = np.empty(0, dtype=np.int32)
        l1_maps = [_make_ext_id_map(base_masks[ti], max_df) for ti in range(6)]
        if any(m1 > 0 for _, m1 in l1_maps):
            def _gpu_ext_pass(level_i, l1_m, l2_m):
                outs_g = [
                    xp.zeros((l1_m[ti][1] if level_i == 1 else l2_m[ti][1]) * (12 if ti < 4 else 21), dtype=xp.int64, device=device)
                    if (l1_m[ti][1] if level_i == 1 else l2_m[ti][1]) > 0 else None
                    for ti in range(6)
                ]
                if _CUDA_COUNT_EXT is None:
                    res_cpu = [np.zeros(outs_g[ti].numel(), dtype=np.int64) if outs_g[ti] is not None else None for ti in range(6)]
                    for b in blocks:
                        for ti in range(6):
                            if res_cpu[ti] is not None:
                                res_cpu[ti] += count_ext_block_seed_level(
                                    b.t_offsets, b.t_aa, b.t_3di, params, ti,
                                    l1_m[ti][0], l1_m[ti][1], l2_m[ti][0], l2_m[ti][1], level_i,
                                )
                    return res_cpu
                l1_dev = [to_device(np.ascontiguousarray(l1_m[ti][0], np.int32), device) if l1_m[ti][1] > 0 else None for ti in range(6)]
                l2_dev = [to_device(np.ascontiguousarray(l2_m[ti][0], np.int32), device) if (level_i == 2 and l2_m[ti][1] > 0) else None for ti in range(6)]
                max_o = max((int(o.numel()) for o in outs_g if o is not None), default=0)
                if max_o <= 0:
                    return [None] * 6
                tmp_c = xp.empty(max_o, dtype=xp.int32, device=device)
                for b in blocks:
                    for lo, hi in ranges(b.t_offsets, capacity):
                        x, y = int(b.t_offsets[lo]), int(b.t_offsets[hi])
                        na, nr = y - x, hi - lo
                        offs = to_device(b.t_offsets[lo:hi + 1] - x, device)
                        aa = _stream.upload(b.t_aa[x:y], device, budget)
                        state = _stream.upload(b.t_3di[x:y], device, budget)
                        for ti in range(6):
                            if outs_g[ti] is None:
                                continue
                            cur = tmp_c[:outs_g[ti].numel()].zero_()
                            rc = _CUDA_COUNT_EXT(
                                nr, offs.data_ptr(), aa.data_ptr(), state.data_ptr(), m11.data_ptr(),
                                ti, wm, nm, w3, n3, 1,
                                l1_dev[ti].data_ptr(), l1_m[ti][1],
                                l2_dev[ti].data_ptr() if l2_dev[ti] is not None else 0,
                                l2_m[ti][1] if level_i == 2 else 0,
                                level_i, cur.data_ptr(), stream,
                            )
                            if rc:
                                raise RuntimeError(f'CUDA summary ext L{level_i} count failed with error {rc}')
                            outs_g[ti].add_(cur)
                        del aa, state, offs
                return [to_host(o).astype(np.int64, copy=False) if o is not None else None for o in outs_g]

            empty_l2 = [(empty_i32, 0)] * 6
            tot_l1 = _gpu_ext_pass(1, l1_maps, empty_l2)
            l2_maps = [(_make_ext_id_map(tot_l1[ti], max_df) if tot_l1[ti] is not None else (empty_i32, 0)) for ti in range(6)]
            tot_l2 = _gpu_ext_pass(2, l1_maps, l2_maps) if any(m2 > 0 for _, m2 in l2_maps) else [None] * 6
            out_m = []
            for ti in range(6):
                c0 = base_masks[ti]
                l1_id, m1 = l1_maps[ti]
                if m1 == 0:
                    out_m.append(c0)
                else:
                    l2_id, m2 = l2_maps[ti]
                    c0_eff = c0.copy(); c0_eff[l1_id >= 0] = 0
                    c1_eff = tot_l1[ti].copy()
                    if m2 > 0:
                        c1_eff[l2_id >= 0] = 0
                    parts = [c0_eff, c1_eff] + ([tot_l2[ti]] if m2 > 0 else [])
                    gdf_all = np.ascontiguousarray(np.concatenate(parts), dtype=np.int64)
                    out_m.append(wrap_ext_seed_df(c0, (gdf_all, l1_id, m1, l2_id, m2)))
            masks = tuple(out_m)
            return writer, (left, right), masks
    masks = tuple(base_masks)
    return writer, (left, right), masks


def summarize(index, device, ranges, capacity):
    # Host array extension uses different grouping words from the Python
    # fallback. Never substitute its order when the extension is missing.
    if _keys is None or not _HAS_CUDA_CSR or _host_arrays.lib is None:
        return None
    for b in index.blocks:
        if any(not isinstance(a, np.ndarray) or a.dtype != dt or a.ndim != 1 or not a.flags.c_contiguous
               for a, dt in ((b.t_offsets, np.int64), (b.t_aa, np.uint8), (b.t_3di, np.uint8))):
            return None
    params = choose_block_seed_params(index.total_aa)
    xp = backend(device)
    with xp.cuda.device(device):
        try:
            return _collect(index.blocks, index.n_targets, params, device, ranges, capacity)
        except xp.cuda.OutOfMemoryError:
            pass
        xp.cuda.empty_cache()
    return None


def publish(index, digests, masks):
    masks = tuple(
        wrap_ext_seed_df(np.frombuffer(x.tobytes(), dtype=x.dtype), getattr(x, "ext_meta", None), readonly=True)
        if getattr(x, "ext_meta", None) is not None else np.frombuffer(x.tobytes(), dtype=x.dtype)
        for x in masks
    )
    params = choose_block_seed_params(index.total_aa)
    for b in index.blocks:
        b._census = params, masks, b.t_offsets, b.t_aa, b.t_3di
        first = b.global_t_offset
        b._seq_digests_u64 = tuple(a[first:first + b.n_targets] for a in digests)
    if len(index.blocks) > 1:
        index._global_ban_masks = masks
