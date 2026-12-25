"""Stable candidate reduction without a window × block × rank work array."""
from __future__ import annotations

import numpy as np


class BlockTopK:
    """An exact fold: top-k(A + B) = top-k(top-k(A) + B).

    Ordinal ties use the global row in canonical order. Locus retrieval uses
    its existing quantized scores and 128-bit content order instead. Stable
    sorting preserves arrival order even for duplicate sequence digests.
    """

    def __init__(self, limit, offsets=None, digests=None):
        self.limit = int(limit)
        self.offsets = None if offsets is None else np.asarray(offsets, dtype=np.int64)
        self.digests = digests
        self.best = ()
        self.height = 0

    def add(self, block, targets, scores):
        t = np.asarray(targets, dtype=np.int32)
        s = np.asarray(scores, dtype=np.float32)
        self.height, width = t.shape
        if not width or not self.height or self.limit <= 0:
            return
        prev = self.best
        old_width = prev[0].shape[1] if prev else 0
        k = min(self.limit, old_width + width)
        dtypes = [np.int32, np.int32, np.float32]
        if self.digests is not None:
            dtypes.extend([np.uint64, np.uint64])
        if k > old_width:
            self.best = tuple(np.empty((self.height, k), dt) for dt in dtypes)
        # Stream independent rows. Size the temporary merged columns to fit
        # inside the byte footprint of this block's incoming id/score pair.
        row_bytes = (old_width + width) * sum(np.dtype(dt).itemsize for dt in dtypes)
        step = max(1, (t.nbytes + s.nbytes) // row_bytes)
        for start in range(0, self.height, step):
            part = slice(start, start+step)
            ti = t[part]
            cols = (np.full_like(ti, block), ti, s[part])
            if self.digests is not None:
                blk_h = self.digests[block]
                if len(blk_h[0]) == 0:
                    fill = np.full_like(ti, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
                    cols += (fill, fill)
                else:
                    valid_ids = np.maximum(ti, 0)
                    cols += tuple(h[valid_ids] for h in blk_h)
            if prev:
                cols = tuple(np.concatenate((a[part], b), axis=1) for a, b in zip(prev, cols))
            bi, local, value = cols[:3]
            invalid = local < 0
            if self.digests is not None:
                keys = (cols[4], cols[3], -np.round(value.astype(np.float64), 6))
            elif self.offsets is not None:
                keys = (self.offsets[bi] + local, -value)
            else:
                keys = (local, bi, -value)
            perm = np.lexsort((*keys, invalid), axis=1)[:, :k]
            for dest, column in zip(self.best, cols):
                dest[part] = np.take_along_axis(column, perm, axis=1)

    def result(self):
        if not self.best:
            return tuple(np.empty((self.height, 0), dtype=np.int32) for _ in range(2))
        block, target = self.best[:2]
        self.best = ()
        block[target < 0] = -1
        return block, target
