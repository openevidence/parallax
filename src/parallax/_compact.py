"""Columnar storage for per-window hits, with stable reference ordering."""
from __future__ import annotations
from typing import NamedTuple
import numpy as np

from .tables import BLOSUM62_NATS, CALIBRATED_GE, CALIBRATED_GE_J, MAT3DI_NATS

# Exact Gotoh positivity theorem (zero tuning constants): in any single positive-score local alignment
# (H > 0) covering t_span target residues, total substitution gain <= t_span * s_max (including BLOSUM62 +
# 4-stage RVQ codebook or 3Di) while query insertions beyond 3 * t_span bases pay >= ge_min per codon
# (frameshifts +4 nt cost fs with 3*fs/ge_min > 1). Thus H > 0 strictly bounds query span:
#   Delta_Q <= (3 + 3 * s_max / ge_min) * t_span + window_span.
_GE_MIN = float(min(CALIBRATED_GE, CALIBRATED_GE_J))
_RVQ_W_MAX_FALLBACK = 5.93  # exact upper bound for the released 4-stage RVQ codebook (W-W = 5.929 nats)


def gotoh_nt_per_target_aa(rvq_cb: np.ndarray | None = None) -> float:
    b62_max = float(np.max(BLOSUM62_NATS[:20, :20]))
    m3di_max = float(np.max(MAT3DI_NATS[:20, :20]))
    if rvq_cb is not None:
        cb = np.asarray(rvq_cb, dtype=np.float64)
        per_aa_rvq = np.sum(np.max(cb[:, :, :20], axis=1), axis=0)
        evo_max = float(np.max(np.max(BLOSUM62_NATS[:20, :20], axis=1) + per_aa_rvq))
    else:
        evo_max = max(b62_max, _RVQ_W_MAX_FALLBACK)
    return 3.0 + 3.0 * (max(evo_max, m3di_max) / _GE_MIN)


_GOTOH_NT_PER_TARGET_AA = gotoh_nt_per_target_aa(None)


def _starts(change):
    return np.r_[np.intp(0), np.flatnonzero(change) + 1]


def _within(query, maximum):
    """Indices within the per-query Python slice [:maximum], including negative ends."""
    if not len(query):
        return np.empty(0, dtype=np.intp)
    starts = _starts(query[1:] != query[:-1])
    size = np.diff(np.r_[starts, len(query)])
    limits = starts + (maximum if maximum >= 0 else size + maximum)
    return np.flatnonzero(np.arange(len(query)) < np.repeat(limits, size))


def rank_hits(survivors, passed, q, ev, bits, maximum, shift):
    """Preserve the reference stable sort on (E, -bits), including exact ties."""
    if len(passed) == 0 or maximum <= 0:
        return np.empty(0, dtype=np.int64)
    from ._host_arrays import rank_hits_topk_fast
    _fast_r = rank_hits_topk_fast(passed, survivors, q, int(shift), ev, bits, int(maximum))
    if _fast_r is not None:
        return _fast_r
    query = q[survivors[passed]] >> shift
    order = np.lexsort((-bits[passed], ev[passed], query))
    return passed[order[_within(query[order], maximum)]]


def reverse_scores(si, ti, off, span, strand_sizes, score, force_fp32, joint):
    """Each window belongs to one orbit of two reflected strand coordinates."""
    mirrored = strand_sizes[si] - off - span
    query = si >> 1
    canonical = np.where((si & 1) == 0, off, mirrored)
    order = np.lexsort((span, canonical, ti, query))
    left, right = order[:-1], order[1:]
    new = ((query[left] != query[right]) | (ti[left] != ti[right]) |
           (canonical[left] != canonical[right]) | (span[left] != span[right]))
    keep = order[_starts(new)]
    group = np.empty(len(order), dtype=np.intp)
    group[order] = np.r_[np.intp(0), np.cumsum(new)]
    strand = query[keep] << 1
    pos, length = canonical[keep], span[keep]
    rev = strand_sizes[strand] - pos - length
    both = np.concatenate((strand, strand + 1))
    twice = np.concatenate((ti[keep], ti[keep]))
    evo, jnt = score(both, twice, np.concatenate((pos, rev)),
                     np.concatenate((length, length)), True, force_fp32=force_fp32)
    n = len(keep)
    def pool(values):
        return np.maximum(values[:n], values[n:])[group]
    return pool(evo), pool(jnt) if joint else np.zeros(len(group), dtype=np.float32)


class Windows(NamedTuple):
    block: object
    si: np.ndarray
    target: np.ndarray
    off: np.ndarray
    span: np.ndarray
    ev: np.ndarray
    bits: np.ndarray
    joint: np.ndarray
    trace: np.ndarray


class Clusters(NamedTuple):
    winners: np.ndarray
    rank: np.ndarray
    multi: np.ndarray
    start: np.ndarray
    length: np.ndarray


def clusters(h, max_targets, rvq_cb=None):
    # Incoming windows are in stable ascending (query, E, -bits) order. A target's
    # first positive-length window sets its rank, including ties at the retention cut.
    valid = np.flatnonzero(h.trace[:, 4] > 0)
    if not len(valid):
        return None
    qi = h.si >> 1
    r = valid[np.lexsort((h.target[valid], qi[valid]))]
    a, b = r[:-1], r[1:]
    st = _starts((qi[a] != qi[b]) | (h.target[a] != h.target[b]))
    first = r[st]
    target_order = np.argsort(first, kind='stable')
    target_order = target_order[_within(qi[first[target_order]], max_targets)]
    if not len(target_order):
        return None
    group = np.full(len(first), -1, dtype=np.intp)
    group[target_order] = np.arange(len(target_order))
    rank = np.repeat(group, np.diff(np.r_[st, len(r)]))
    kept = rank >= 0
    r, rank = r[kept], rank[kept]
    lo = h.off[r].astype(np.int64) + h.trace[r, 0]
    hi = h.off[r].astype(np.int64) + h.trace[r, 1] + 3
    side = h.si[r] & 1
    order = np.lexsort((hi, lo, side, rank))
    r, rank, lo, hi, side = (v[order] for v in (r, rank, lo, hi, side))
    # The adjacency rule is unchanged. Span depends on the start of the *current*
    # chain, so evaluate that part recurrently only within adjacent runs.
    dq = lo[1:] - hi[:-1]
    ds = h.trace[r[1:], 2].astype(np.int64) - h.trace[r[:-1], 3]
    join = ((rank[1:] == rank[:-1]) & (side[1:] == side[:-1]) &
            (hi[1:] > hi[:-1]) & (h.trace[r[1:], 3] >= h.trace[r[:-1], 3]) &
            (((dq <= 360) & (ds >= -60) & (np.abs(dq / 3.0 - ds) <= 120.0)) |
             ((dq < 0) & (ds <= 60))))
    t_lo = h.trace[r, 2].astype(np.int64)
    t_hi = h.trace[r, 3].astype(np.int64)
    nt_per_aa = gotoh_nt_per_target_aa(rvq_cb)
    anchor = previous = -1
    t_min = 0
    for i in np.flatnonzero(join).tolist():
        if previous != i:
            anchor = i
            t_min = int(t_lo[i])
        t_min_next = min(t_min, int(t_lo[i + 1]))
        t_span = max(1, int(t_hi[i + 1]) - t_min_next + 1)
        if hi[i + 1] - lo[anchor] > int(nt_per_aa * t_span) + int(h.span[r[anchor]]):
            join[i] = False
            anchor = i + 1
            t_min = int(t_lo[i + 1])
        else:
            t_min = t_min_next
        previous = i + 1
    starts = _starts(~join)
    size = np.diff(np.r_[starts, len(r)])
    winners = r[starts].copy()
    multi = np.flatnonzero(size > 1)
    if len(multi):
        # On exact ties choose the first coordinate-sorted hit, not the first raw row.
        pos = np.repeat(np.arange(len(size)), size)
        order = np.lexsort((-h.bits[r], h.ev[r], pos))
        winners = r[order[starts]]
    offsets = h.off[r]
    lo_span = np.minimum.reduceat(offsets, starts)[multi]
    hi_span = np.maximum.reduceat(offsets + h.span[r], starts)[multi]
    return Clusters(winners, rank[starts], multi, lo_span, hi_span - lo_span)


def select_hsps(h, c, trace, offset, max_hsps, q_lengths):
    # Ordered by target rank, then initial window E/bit score. Traceback changes
    # coordinates and length, not the score. Stable ties keep strand/cluster order.
    i = c.winners
    order = np.lexsort((-h.bits[i], h.ev[i], c.rank))
    ranks = c.rank[order]
    starts = _starts(ranks[1:] != ranks[:-1])
    if max_hsps <= 1:
        return order[starts]
    size = np.diff(np.r_[starts, len(ranks)])
    keep = np.zeros(len(order), dtype=bool)
    keep[starts] = True
    # Use forward coordinates for interval overlap, also on reverse-strand hits.
    end1 = offset.astype(np.int64) + trace[:, 1] + 3
    start1 = offset.astype(np.int64) + trace[:, 0] + 1
    si = h.si[i]
    back = q_lengths[si >> 1].astype(np.int64) + 1
    a = np.where(si & 1, back - start1, start1)
    b = np.where(si & 1, back - end1, end1)
    lo = np.minimum(a, b)[order].tolist()
    hi = np.maximum(a, b)[order].tolist()
    for j in np.flatnonzero(size > 1).tolist():
        st = int(starts[j]); chosen = [(lo[st], hi[st])]
        for k in range(st + 1, st + int(size[j])):
            l, u = lo[k], hi[k]
            n = max(1, u - l + 1)
            if any(max(0, min(u, t) - max(l, s) + 1) >= 0.5 * min(n, max(1, t-s+1)) for s, t in chosen):
                continue
            chosen.append((l, u)); keep[k] = True
            if len(chosen) >= max_hsps:
                break
    return order[keep]


def rows(h, c, trace, offset, selected, qdata):
    # Re-expand only the final output for one query at a time. No rounding or
    # formatting before this step, and the standard line formatter is untouched.
    block = h.block
    i = c.winners[selected]
    ordered = np.lexsort((-h.bits[i], h.ev[i], h.si[i] >> 1))
    i, s = i[ordered], selected[ordered]
    nq = len(qdata['q_names'])
    limits = np.searchsorted(h.si[i] >> 1, np.arange(nq + 1))
    lengths = block.t_offsets
    for qi in range(nq):
        start, end = limits[qi], limits[qi + 1]
        out = []
        if end > start:
            ql = int(qdata['q_nt_lens'][qi]); qname = qdata['q_names'][qi]
            ix, sx = i[start:end], s[start:end]
            ti = h.target[ix]
            slab = (h.si[ix], ti, h.ev[ix], h.bits[ix], h.joint[ix], h.off[ix], h.span[ix],
                    trace[sx], offset[sx], lengths[ti + 1] - lengths[ti])
            for si, loc, ev, bits, ch, win_off, win_len, tb, base, sl in zip(*(v.tolist() for v in slab)):
                a, b, t0, t1, alen, n_id, n_mm, n_go, _ = tb
                q0, q1 = base + a, base + b + 3
                strand = si & 1
                qs, qe = (ql - q0, ql + 1 - q1) if strand else (q0 + 1, q1)
                out.append({'qseqid': qname, 'sseqid': block.names[loc],
                            'pident': 100.0 * n_id / max(1, alen), 'length': alen,
                            'mismatch': n_mm, 'gapopen': n_go, 'qstart': qs, 'qend': qe,
                            'sstart': t0 + 1, 'send': t1 + 1, 'evalue': ev, 'bitscore': bits,
                            'qlen': ql, 'slen': sl, 'qcovhsp': 100.0 * (q1 - q0) / max(1, ql),
                            'frames': str((q0 % 3 + 1) * (1 - 2 * strand)),
                            'g_ti': block.global_t_offset + loc, 'block_id': block.block_id, 'loc_ti': loc,
                            'si': si, 'strand': strand, 'ch_j': ch, 'win_off': win_off, 'win_len': win_len,
                            's_qstart': q0, 's_qend': q1})
        yield out
