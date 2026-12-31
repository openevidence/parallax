"""PARALLAX v0.8 Unified 1-Hit Dual-Alphabet Prefilter & Transient Per-Block Seed Builder.

Zero persistent 36 B/res CSR storage on disk: builds transient per-block seed CSR tables
on the fly in parallel C++ (or Numba fallback) directly from mmap'd (t_aa, t_3di), using
uint32 target positions (zero 65,535-AA clamp) and DB-size-derived seed weights (w_m11, w_3di)
so large databases never suffer posting-cap blackout.

GPU CUDA, CPU C++, and CPU Numba execute the EXACT same order-independent 2-pass algorithm
for both blastx (q_stride=3) and blastp (q_stride=1).
"""

from __future__ import annotations
from ._device import backend, driver, fetch as to_host, send as to_device
import ctypes
import math
import numpy as np
from ._fallback import njit, prange

from .dp import _CUDA_LIB, _default_stream_only, _ensure_cuda_tables, _get_cuda_l2_sm
from ._native_loader import load_native_cpu_lib as _load_cpu_lib

from .tables import AA_ALPHABET, NB_DROP_KA_INT8, NB_MIN_INFO_NATS

M11_GROUPS = ["LVIM", "C", "A", "G", "S", "T", "P", "FYW", "EDNQ", "KR", "H"]
AA2M11 = np.full(22, 11, dtype=np.uint8)
for _gi, _grp in enumerate(M11_GROUPS):
    for _ch in _grp:
        AA2M11[AA_ALPHABET.index(_ch)] = _gi
AA_TO_M11 = AA2M11
N_M11_6 = 11 ** 6          # 1,771,561 exact keys for w_m11 = 6
N_3DI_5 = 20 ** 5          # 3,200,000 exact keys for w_3di = 5

# Target expected uniform bucket load per seed position (1/16 of baseline 4,096 DF cap)
_TARGET_SEED_BUCKET_LOAD = 256


def choose_block_seed_params(block_total_aa: int) -> tuple[int, int, int, int, int]:
    """Derive (w_m11, n_m11_keys, w_3di, n_3di_keys, max_df) from a block's residue count.

    Uses one uniform bucket-load rule for both alphabets: pick the smallest integer weight w
    such that expected uniform postings per seed key n_aa / (|Sigma|^w) <= 256:
      - M11 (|Sigma|=11, w in [6, 8]): w=6 up to 453.5M AA (exact 11^6 keys),
        w=7 up to 4.99B AA (2^22 hashed buckets), w=8 above (2^23 hashed buckets).
      - 3Di (|Sigma|=20, w in [5, 6]): w=5 up to 819.2M AA (exact 20^5 keys),
        w=6 above (2^23 hashed buckets).
    `max_df` scales linearly with block size (n_aa // 40_000, floor 4,096, cap 2,000,000).
    """
    n_aa = max(1, int(block_total_aa))

    w_m11 = 6
    while w_m11 < 8 and n_aa > _TARGET_SEED_BUCKET_LOAD * (11 ** w_m11):
        w_m11 += 1
    n_m11_keys = N_M11_6 if w_m11 == 6 else (1 << (22 if w_m11 == 7 else 23))

    w_3di = 5
    while w_3di < 6 and n_aa > _TARGET_SEED_BUCKET_LOAD * (20 ** w_3di):
        w_3di += 1
    n_3di_keys = N_3DI_5 if w_3di == 5 else (1 << 23)

    max_df = min(2_000_000, max(4096, n_aa // 40_000))
    return w_m11, n_m11_keys, w_3di, n_3di_keys, max_df


_M11_OFFS = np.array([
    [0, 1, 2, 3, 4, 5, 6, 7],
    [0, 1, 3, 4, 5, 6, 7, 8],
    [0, 1, 2, 4, 5, 6, 7, 8],
    [0, 1, 3, 5, 6, 7, 8, 9],
], dtype=np.int32)

_T3D_OFFS = np.array([
    [0, 1, 2, 3, 4, 5],
    [0, 1, 3, 4, 5, 6],
], dtype=np.int32)


@njit(cache=True)
def _hash_seed_u64_nb(x, n_keys):
    x = np.uint64(x) + np.uint64(0x9e3779b97f4a7c15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    x = x ^ (x >> np.uint64(31))
    return np.int32(x % np.uint64(n_keys))


@njit(cache=True)
def _seed_key_aa_nb(aa, aa2m11, pos, length, step, tbl, w_m11, n_m11_keys, m11_offs):
    span = int(m11_offs[tbl, w_m11 - 1]) * step
    if pos + span >= length:
        return np.int32(-1)
    key = np.uint64(0)
    for c in range(w_m11):
        a = int(aa[pos + int(m11_offs[tbl, c]) * step])
        if a >= 20:
            return np.int32(-1)
        key = key * np.uint64(11) + np.uint64(aa2m11[a])
    if w_m11 == 6 and n_m11_keys == 1771561:
        return np.int32(key)
    return _hash_seed_u64_nb(key ^ (np.uint64(tbl) * np.uint64(0x517cc1b727220a95)), n_m11_keys)


@njit(cache=True)
def _seed_key_3di_nb(aa, s3d, pos, length, step, tbl, w_3di, n_3di_keys, t3d_offs):
    t3 = tbl - 4
    span = int(t3d_offs[t3, w_3di - 1]) * step
    if pos + span >= length:
        return np.int32(-1)
    key = np.uint64(0)
    for c in range(w_3di):
        p = pos + int(t3d_offs[t3, c]) * step
        s3_v = int(s3d[p]) & 0x1F
        if int(aa[p]) >= 20 or s3_v >= 20:
            return np.int32(-1)
        key = key * np.uint64(20) + np.uint64(s3_v)
    if w_3di == 5 and n_3di_keys == 3200000:
        return np.int32(key)
    return _hash_seed_u64_nb(key ^ (np.uint64(tbl) * np.uint64(0x9e3779b97f4a7c15)), n_3di_keys)


@njit(cache=True)
def _splitmix64_nb(x):
    x = np.uint64(x) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(cache=True)
def _target_digest64_nb(aa, s3, Lt):
    h = np.uint64(0xCBF29CE484222325) ^ np.uint64(np.uint32(Lt))
    for p in range(Lt):
        b = np.uint64(aa[p]) | (np.uint64(s3[p] & 0x1F) << np.uint64(8))
        h = (h ^ b) * np.uint64(0x100000001B3)
    return _splitmix64_nb(h)


@njit(cache=True)
def _inv_df_keep_u32_nb(c_glob, max_df):
    if max_df <= 0 or c_glob <= max_df:
        return np.uint32(0xFFFFFFFF)
    r = (np.uint64(max_df) << np.uint64(32)) // np.uint64(c_glob)
    if r >= np.uint64(0xFFFFFFFF):
        return np.uint32(0xFFFFFFFF)
    return np.uint32(1) if r == np.uint64(0) else np.uint32(r)


@njit(cache=True)
def _keep_over_df_occ_nb(seq_h, pos, key, thr_u32):
    if thr_u32 == np.uint32(0xFFFFFFFF):
        return True
    if thr_u32 == np.uint32(0):
        return False
    h = _splitmix64_nb(
        np.uint64(seq_h)
        ^ (np.uint64(np.uint32(pos)) * np.uint64(0x9E3779B97F4A7C15))
        ^ (np.uint64(np.uint32(key)) * np.uint64(0xBF58476D1CE4E5B9))
    )
    return np.uint32(h >> np.uint64(32)) < thr_u32


@njit(cache=True)
def _ext_flank_syms_nb(aa, s3d, aa2m11, pos, length, step, tbl, w_m11, w_3di, m11_offs, t3d_offs):
    p2 = pos - step
    if tbl < 4:
        p1 = pos + (int(m11_offs[tbl, w_m11 - 1]) + 1) * step
        e1 = int(aa2m11[int(aa[p1])]) if (p1 < length and int(aa[p1]) < 20) else 11
        e2 = int(aa2m11[int(aa[p2])]) if (p2 >= 0 and int(aa[p2]) < 20) else 11
        return e1, e2
    t3 = tbl - 4
    p1 = pos + (int(t3d_offs[t3, w_3di - 1]) + 1) * step
    s1 = (int(s3d[p1]) & 0x1F) if (p1 < length and int(aa[p1]) < 20) else 20
    s2 = (int(s3d[p2]) & 0x1F) if (p2 >= 0 and int(aa[p2]) < 20) else 20
    return (s1 if s1 < 20 else 20), (s2 if s2 < 20 else 20)


@njit(cache=True)
def _resolve_ext_key_nb(k0, e1, e2, n_base, alpha, l1_id, m1, l2_id, m2):
    if k0 < 0 or m1 <= 0 or l1_id.shape[0] == 0:
        return k0
    id1 = int(l1_id[k0])
    if id1 < 0:
        return k0
    u = id1 * alpha + e1
    if m2 > 0 and l2_id.shape[0] > 0:
        id2 = int(l2_id[u])
        if id2 >= 0:
            return n_base + m1 * alpha + id2 * alpha + e2
    return n_base + u


@njit(cache=True)
def _count_ext_seed_level_nb(
    t_offsets, t_aa, t_3di, aa2m11, tbl, w_m11, n_m11_keys, w_3di, n_3di_keys, stride,
    m11_offs, t3d_offs, l1_id, m1, l2_id, m2, level,
):
    alpha = 12 if tbl < 4 else 21
    out_n = (m1 * alpha) if level == 1 else (m2 * alpha)
    cnt = np.zeros(out_n, dtype=np.int64)
    if out_n <= 0 or m1 <= 0:
        return cnt
    n_t = t_offsets.shape[0] - 1
    st = stride if stride >= 1 else 1
    for ti in range(n_t):
        ts = int(t_offsets[ti]); te = int(t_offsets[ti + 1]); Lt = te - ts
        aa = t_aa[ts:te]; s3 = t_3di[ts:te]
        for pos in range(0, Lt, st):
            k0 = (
                _seed_key_aa_nb(aa, aa2m11, pos, Lt, 1, tbl, w_m11, n_m11_keys, m11_offs)
                if tbl < 4 else
                _seed_key_3di_nb(aa, s3, pos, Lt, 1, tbl, w_3di, n_3di_keys, t3d_offs)
            )
            if k0 < 0:
                continue
            id1 = int(l1_id[k0])
            if id1 < 0:
                continue
            e1, e2 = _ext_flank_syms_nb(aa, s3, aa2m11, pos, Lt, 1, tbl, w_m11, w_3di, m11_offs, t3d_offs)
            u = id1 * alpha + e1
            if level == 1:
                cnt[u] += 1
            elif l2_id.shape[0] > 0:
                id2 = int(l2_id[u])
                if id2 >= 0:
                    cnt[id2 * alpha + e2] += 1
    return cnt


@njit(cache=True)
def _build_single_table_ext_numba(
    t_offsets, t_aa, t_3di, aa2m11, tbl, w_m11, n_m11_keys, w_3di, n_3di_keys, stride, m11_offs, t3d_offs, max_df,
    global_df, l1_id, m1, l2_id, m2,
):
    n_t = t_offsets.shape[0] - 1
    n_base = n_m11_keys if tbl < 4 else n_3di_keys
    alpha = 12 if tbl < 4 else 21
    n_keys = n_base + (m1 * alpha if m1 > 0 else 0) + (m2 * alpha if m2 > 0 else 0)
    cnt = np.zeros(n_keys, dtype=np.int64)
    st = stride if stride >= 1 else 1
    has_ext = (m1 > 0 and l1_id.shape[0] == n_base)
    for ti in range(n_t):
        ts = int(t_offsets[ti]); te = int(t_offsets[ti + 1]); Lt = te - ts
        aa = t_aa[ts:te]; s3 = t_3di[ts:te]
        for pos in range(0, Lt, st):
            k = (
                _seed_key_aa_nb(aa, aa2m11, pos, Lt, 1, tbl, w_m11, n_m11_keys, m11_offs)
                if tbl < 4 else
                _seed_key_3di_nb(aa, s3, pos, Lt, 1, tbl, w_3di, n_3di_keys, t3d_offs)
            )
            if k >= 0:
                if has_ext and int(l1_id[k]) >= 0:
                    e1, e2 = _ext_flank_syms_nb(aa, s3, aa2m11, pos, Lt, 1, tbl, w_m11, w_3di, m11_offs, t3d_offs)
                    k = _resolve_ext_key_nb(k, e1, e2, n_base, alpha, l1_id, m1, l2_id, m2)
                cnt[k] += 1
    has_gdf = global_df.shape[0] == n_keys
    thr = np.full(n_keys, np.uint32(0xFFFFFFFF), dtype=np.uint32)
    any_over = False
    for i in range(n_keys):
        if has_ext:
            if i < n_base and int(l1_id[i]) >= 0:
                continue
            if m2 > 0 and l2_id.shape[0] > 0 and i >= n_base and i < n_base + m1 * alpha and int(l2_id[i - n_base]) >= 0:
                continue
        c = cnt[i]
        ce = global_df[i] if (has_gdf and global_df[i] > c) else c
        t_val = _inv_df_keep_u32_nb(ce, max_df)
        thr[i] = t_val
        if t_val != np.uint32(0xFFFFFFFF):
            any_over = True
    dh = np.zeros(n_t if any_over else 1, dtype=np.uint64)
    if any_over:
        for ti in range(n_t):
            ts = int(t_offsets[ti]); te = int(t_offsets[ti + 1]); Lt = te - ts
            dh[ti] = _target_digest64_nb(t_aa[ts:te], t_3di[ts:te], Lt)
        for i in range(n_keys):
            if thr[i] != np.uint32(0xFFFFFFFF):
                cnt[i] = 0
        for ti in range(n_t):
            ts = int(t_offsets[ti]); te = int(t_offsets[ti + 1]); Lt = te - ts
            aa = t_aa[ts:te]; s3 = t_3di[ts:te]
            sh = dh[ti]
            for pos in range(0, Lt, st):
                k = (
                    _seed_key_aa_nb(aa, aa2m11, pos, Lt, 1, tbl, w_m11, n_m11_keys, m11_offs)
                    if tbl < 4 else
                    _seed_key_3di_nb(aa, s3, pos, Lt, 1, tbl, w_3di, n_3di_keys, t3d_offs)
                )
                if k >= 0:
                    if has_ext and int(l1_id[k]) >= 0:
                        e1, e2 = _ext_flank_syms_nb(aa, s3, aa2m11, pos, Lt, 1, tbl, w_m11, w_3di, m11_offs, t3d_offs)
                        k = _resolve_ext_key_nb(k, e1, e2, n_base, alpha, l1_id, m1, l2_id, m2)
                    if thr[k] != np.uint32(0xFFFFFFFF) and _keep_over_df_occ_nb(sh, pos, k, thr[k]):
                        cnt[k] += 1
    ind = np.empty(n_keys + 1, dtype=np.int64)
    ind[0] = 0
    for i in range(n_keys):
        ind[i + 1] = ind[i] + cnt[i]
    tot = int(ind[n_keys])
    pt = np.empty(tot, dtype=np.uint32)
    pp = np.empty(tot, dtype=np.uint32)
    cur = ind[:-1].copy()
    for ti in range(n_t):
        ts = int(t_offsets[ti]); te = int(t_offsets[ti + 1]); Lt = te - ts
        aa = t_aa[ts:te]; s3 = t_3di[ts:te]
        sh = dh[ti] if any_over else np.uint64(0)
        for pos in range(0, Lt, st):
            k = (
                _seed_key_aa_nb(aa, aa2m11, pos, Lt, 1, tbl, w_m11, n_m11_keys, m11_offs)
                if tbl < 4 else
                _seed_key_3di_nb(aa, s3, pos, Lt, 1, tbl, w_3di, n_3di_keys, t3d_offs)
            )
            if k >= 0:
                if has_ext and int(l1_id[k]) >= 0:
                    e1, e2 = _ext_flank_syms_nb(aa, s3, aa2m11, pos, Lt, 1, tbl, w_m11, w_3di, m11_offs, t3d_offs)
                    k = _resolve_ext_key_nb(k, e1, e2, n_base, alpha, l1_id, m1, l2_id, m2)
                if ind[k + 1] > ind[k]:
                    if any_over and thr[k] != np.uint32(0xFFFFFFFF) and not _keep_over_df_occ_nb(sh, pos, k, thr[k]):
                        continue
                    idx = cur[k]
                    pt[idx] = np.uint32(ti); pp[idx] = np.uint32(pos)
                    cur[k] = idx + 1
    return ind, pt, pp


def _make_ext_id_map(counts: np.ndarray, max_df: int) -> tuple[np.ndarray, int]:
    """Deterministic ascending-key ID assignment for buckets strictly exceeding max_df."""
    if max_df <= 0 or counts.size == 0:
        return np.empty(0, dtype=np.int32), 0
    over = np.flatnonzero(counts > int(max_df))
    if len(over) == 0:
        return np.empty(0, dtype=np.int32), 0
    id_map = np.full(len(counts), -1, dtype=np.int32)
    id_map[over] = np.arange(len(over), dtype=np.int32)
    return id_map, int(len(over))


@njit(cache=True)
def _count_base_seed_nb(t_offsets, t_aa, t_3di, aa2m11, tbl, w_m11, n_m11_keys, w_3di, n_3di_keys, stride, m11_offs, t3d_offs):
    n_targets = t_offsets.shape[0] - 1
    n_base = n_m11_keys if tbl < 4 else n_3di_keys
    cnt = np.zeros(n_base, dtype=np.int64)
    st = stride if stride >= 1 else 1
    for ti in range(n_targets):
        ts = int(t_offsets[ti]); te = int(t_offsets[ti + 1]); Lt = te - ts
        aa = t_aa[ts:te]; s3 = t_3di[ts:te]
        for p in range(0, Lt, st):
            k0 = _seed_key_aa_nb(aa, aa2m11, p, Lt, 1, tbl, w_m11, n_m11_keys, m11_offs) if tbl < 4 else _seed_key_3di_nb(aa, s3, p, Lt, 1, tbl, w_3di, n_3di_keys, t3d_offs)
            if k0 >= 0:
                cnt[k0] += 1
    return cnt


def _build_single_table_numba(
    t_offsets, t_aa, t_3di, aa2m11, tbl, w_m11, n_m11_keys, w_3di, n_3di_keys, stride, m11_offs, t3d_offs, max_df=0,
    global_df=np.empty(0, dtype=np.int64),
):
    """Exact Numba CSR builder with (w+1)/(w+2) extended spaced-seed sub-keying for over-full buckets."""
    n_base = n_m11_keys if tbl < 4 else n_3di_keys
    e0 = np.empty(0, dtype=np.int32)
    if max_df <= 0:
        return _build_single_table_ext_numba(
            t_offsets, t_aa, t_3di, aa2m11, tbl, w_m11, n_m11_keys, w_3di, n_3di_keys, stride,
            m11_offs, t3d_offs, 0, global_df, e0, 0, e0, 0,
        )
    # Pass 0 count-only scan (zero wasted pt/pp allocation!) to discover over-full keys
    base_c = _count_base_seed_nb(
        t_offsets, t_aa, t_3di, aa2m11, tbl, w_m11, n_m11_keys, w_3di, n_3di_keys, stride, m11_offs, t3d_offs,
    )
    if global_df.shape[0] >= n_base:
        base_c = np.maximum(base_c, global_df[:n_base])
    l1_id, m1 = _make_ext_id_map(base_c, int(max_df))
    if m1 == 0:
        return _build_single_table_ext_numba(
            t_offsets, t_aa, t_3di, aa2m11, tbl, w_m11, n_m11_keys, w_3di, n_3di_keys, stride,
            m11_offs, t3d_offs, int(max_df), global_df, e0, 0, e0, 0,
        )
    alpha = 12 if tbl < 4 else 21
    c_l1 = _count_ext_seed_level_nb(
        t_offsets, t_aa, t_3di, aa2m11, tbl, w_m11, n_m11_keys, w_3di, n_3di_keys, stride,
        m11_offs, t3d_offs, l1_id, m1, e0, 0, 1,
    )
    if global_df.shape[0] >= n_base + m1 * alpha:
        c_l1 = np.maximum(c_l1, global_df[n_base : n_base + m1 * alpha])
    l2_id, m2 = _make_ext_id_map(c_l1, int(max_df))
    return _build_single_table_ext_numba(
        t_offsets, t_aa, t_3di, aa2m11, tbl, w_m11, n_m11_keys, w_3di, n_3di_keys, stride,
        m11_offs, t3d_offs, int(max_df), global_df, l1_id, m1, l2_id, m2,
    )


# Backward-compatible helpers (used by legacy tests & v1 index code paths)
def build_m11_6mer_csr(t_offsets, t_aa, aa2m11=AA_TO_M11, stride: int = 1, pattern: int = 0):
    return _build_single_table_numba(
        t_offsets, t_aa, np.empty_like(t_aa), aa2m11, int(pattern), 6, N_M11_6, 5, N_3DI_5, int(stride), _M11_OFFS, _T3D_OFFS
    )

build_6mer_m11_csr_numba = build_m11_6mer_csr


def build_5mer_3di_csr_numba(t_offsets, t_3di, stride: int = 1, spaced: bool = False):
    aa_valid = np.zeros_like(t_3di, dtype=np.uint8)
    tbl = 5 if spaced else 4
    return _build_single_table_numba(
        t_offsets, aa_valid, t_3di, AA_TO_M11, tbl, 6, N_M11_6, 5, N_3DI_5, int(stride), _M11_OFFS, _T3D_OFFS
    )


@njit(cache=True)
def _ungapped_diag_dual_numba(q_aa, q_3d, q_al, q_bi, q_len, q_pos, q_step, t_aa, t_3d, t_bi, has_tb, t_len, t_pos, b62, m3di):
    ble = np.float32(0.0); sce = np.float32(0.0); blj = np.float32(0.0); scj = np.float32(0.0)
    qi = q_pos; tj = t_pos
    while qi >= 0 and tj >= 0:
        qa = int(q_aa[qi]); ta = int(t_aa[tj])
        if qa >= 20 or ta >= 20:
            se = np.float32(-2.0); sj = np.float32(-2.0)
        else:
            se = b62[ta, qa]; al = q_al[qi]
            if al > 0.0:
                bv = np.float32(0.5) * (q_bi[qi] + np.float32(t_bi[tj]) * np.float32(0.02)) if has_tb else q_bi[qi]
                q3_s = int(q_3d[qi]) & 0x1F; t3_s = int(t_3d[tj]) & 0x1F
                s3_m = m3di[q3_s, t3_s] if (q3_s < 20 and t3_s < 20) else np.float32(0.0)
                sj = (np.float32(1.0) - al) * se + al * (s3_m - bv)
            else:
                sj = se
        sce += se; scj += sj
        if sce > ble: ble = sce
        if scj > blj: blj = scj
        if sce < ble - np.float32(5.5) and scj < blj - np.float32(5.5):
            break
        qi -= q_step; tj -= 1
    bre = np.float32(0.0); brj = np.float32(0.0); sce = np.float32(0.0); scj = np.float32(0.0)
    qi = q_pos + q_step; tj = t_pos + 1
    while qi < q_len and tj < t_len:
        qa = int(q_aa[qi]); ta = int(t_aa[tj])
        if qa >= 20 or ta >= 20:
            se = np.float32(-2.0); sj = np.float32(-2.0)
        else:
            se = b62[ta, qa]; al = q_al[qi]
            if al > 0.0:
                bv = np.float32(0.5) * (q_bi[qi] + np.float32(t_bi[tj]) * np.float32(0.02)) if has_tb else q_bi[qi]
                q3_s = int(q_3d[qi]) & 0x1F; t3_s = int(t_3d[tj]) & 0x1F
                s3_m = m3di[q3_s, t3_s] if (q3_s < 20 and t3_s < 20) else np.float32(0.0)
                sj = (np.float32(1.0) - al) * se + al * (s3_m - bv)
            else:
                sj = se
        sce += se; scj += sj
        if sce > bre: bre = sce
        if scj > brj: brj = scj
        if sce < bre - np.float32(5.5) and scj < brj - np.float32(5.5):
            break
        qi += q_step; tj += 1
    te = ble + bre; tjs = blj + brj
    return te if te > tjs else tjs


@njit(cache=True)
def _scan_list_pass0_numba(
    ls, le, pt_arr, pp_arr, q_aa_pos, q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, q_step,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, has_tb, b62, m3di,
    b1_sc, b1_dg, seen, touched, n_t,
):
    for p_idx in range(ls, le):
        tid = int(pt_arr[p_idx]); tpos = int(pp_arr[p_idx])
        diag = (pos - tpos) if q_step == 1 else (pos - 3 * tpos)
        ts = int(t_offsets[tid]); te = int(t_offsets[tid + 1])
        u = _ungapped_diag_dual_numba(
            q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, q_step,
            t_aa_flat[ts:te], t_3di_flat[ts:te],
            t_bias_flat[ts:te] if has_tb else t_bias_flat, has_tb, te - ts, tpos, b62, m3di,
        )
        if u < np.float32(2.0):
            continue
        if seen[tid] == 0:
            seen[tid] = 1; touched[n_t] = tid; n_t += 1
            b1_sc[tid] = u; b1_dg[tid] = diag
        elif u > b1_sc[tid] or (u == b1_sc[tid] and diag > b1_dg[tid]):
            b1_sc[tid] = u; b1_dg[tid] = diag
    return n_t


@njit(cache=True)
def _scan_list_pass1_numba(
    ls, le, pt_arr, pp_arr, q_aa_pos, q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, q_step,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, has_tb, b62, m3di,
    b1_sc, b1_dg, b2_sc, seen,
):
    for p_idx in range(ls, le):
        tid = int(pt_arr[p_idx])
        if seen[tid] == 0 or b1_sc[tid] < np.float32(2.8):
            continue
        tpos = int(pp_arr[p_idx])
        diag = (pos - tpos) if q_step == 1 else (pos - 3 * tpos)
        dd = abs(diag - int(b1_dg[tid]))
        if q_step == 1:
            if dd <= 3 or dd > 60:
                continue
        else:
            if dd == 0 or ((dd % 3) == 0 and dd <= 9) or dd > 180:
                continue
        ts = int(t_offsets[tid]); te = int(t_offsets[tid + 1])
        u = _ungapped_diag_dual_numba(
            q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, q_step,
            t_aa_flat[ts:te], t_3di_flat[ts:te],
            t_bias_flat[ts:te] if has_tb else t_bias_flat, has_tb, te - ts, tpos, b62, m3di,
        )
        if u >= np.float32(2.0) and u > b2_sc[tid]:
            b2_sc[tid] = u


@njit(parallel=True, cache=True)
def _prefilter_unified_numba_core(
    win_q_idx, win_q_off, win_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di, aa2m11,
    m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, m6a_ind, m6a_t, m6a_p, m6b_ind, m6b_t, m6b_p,
    d5_ind, d5_t, d5_p, d5s_ind, d5s_t, d5s_p,
    n_targets, top_k_out, max_df, min_u_score, use_aa, use_3di,
    w_m11, n_m11_keys, w_3di, n_3di_keys, q_stride, m11_offs, t3d_offs,
    l1_0, m1_0, l2_0, m2_0, l1_1, m1_1, l2_1, m2_1,
    l1_2, m1_2, l2_2, m2_2, l1_3, m1_3, l2_3, m2_3,
    l1_4, m1_4, l2_4, m2_4, l1_5, m1_5, l2_5, m2_5,
):
    W = win_q_idx.shape[0]
    cand_t = np.full((W, top_k_out), -1, dtype=np.int32)
    cand_s = np.zeros((W, top_k_out), dtype=np.float32)
    has_tb = t_bias_flat.shape[0] == t_3di_flat.shape[0]
    qs_step = 1 if q_stride == 1 else 3

    for wi in prange(W):
        qi = int(win_q_idx[wi]); qs = int(q_offsets[qi]) + int(win_q_off[wi]); q_len = int(win_q_len[wi])
        q_aa_w = q_aa_flat[qs:qs + q_len]; q_3d_w = q_3di_flat[qs:qs + q_len]
        q_al_w = q_alpha_flat[qs:qs + q_len]; q_bi_w = q_bias_flat[qs:qs + q_len]

        b1_sc = np.zeros(n_targets, dtype=np.float32); b2_sc = np.zeros(n_targets, dtype=np.float32)
        b1_dg = np.zeros(n_targets, dtype=np.int32); seen = np.zeros(n_targets, dtype=np.uint8)
        touched = np.empty(n_targets, dtype=np.int32); n_t = 0

        for pass_i in range(2):
            if use_aa:
                for pos in range(q_len):
                    q_aa_pos = pos if qs_step == 1 else (pos // 3)
                    for tbl in range(4):
                        key = _seed_key_aa_nb(q_aa_w, aa2m11, pos, q_len, qs_step, tbl, w_m11, n_m11_keys, m11_offs)
                        if key < 0: continue
                        if tbl == 0:
                            if m1_0 > 0 and int(l1_0[key]) >= 0:
                                e1, e2 = _ext_flank_syms_nb(q_aa_w, q_3d_w, aa2m11, pos, q_len, qs_step, tbl, w_m11, w_3di, m11_offs, t3d_offs)
                                key = _resolve_ext_key_nb(key, e1, e2, n_m11_keys, 12, l1_0, m1_0, l2_0, m2_0)
                            ls, le, pt_a, pp_a = int(m6_ind[key]), int(m6_ind[key + 1]), m6_t, m6_p
                        elif tbl == 1:
                            if m1_1 > 0 and int(l1_1[key]) >= 0:
                                e1, e2 = _ext_flank_syms_nb(q_aa_w, q_3d_w, aa2m11, pos, q_len, qs_step, tbl, w_m11, w_3di, m11_offs, t3d_offs)
                                key = _resolve_ext_key_nb(key, e1, e2, n_m11_keys, 12, l1_1, m1_1, l2_1, m2_1)
                            ls, le, pt_a, pp_a = int(m6s_ind[key]), int(m6s_ind[key + 1]), m6s_t, m6s_p
                        elif tbl == 2:
                            if m1_2 > 0 and int(l1_2[key]) >= 0:
                                e1, e2 = _ext_flank_syms_nb(q_aa_w, q_3d_w, aa2m11, pos, q_len, qs_step, tbl, w_m11, w_3di, m11_offs, t3d_offs)
                                key = _resolve_ext_key_nb(key, e1, e2, n_m11_keys, 12, l1_2, m1_2, l2_2, m2_2)
                            ls, le, pt_a, pp_a = int(m6a_ind[key]), int(m6a_ind[key + 1]), m6a_t, m6a_p
                        else:
                            if m1_3 > 0 and int(l1_3[key]) >= 0:
                                e1, e2 = _ext_flank_syms_nb(q_aa_w, q_3d_w, aa2m11, pos, q_len, qs_step, tbl, w_m11, w_3di, m11_offs, t3d_offs)
                                key = _resolve_ext_key_nb(key, e1, e2, n_m11_keys, 12, l1_3, m1_3, l2_3, m2_3)
                            ls, le, pt_a, pp_a = int(m6b_ind[key]), int(m6b_ind[key + 1]), m6b_t, m6b_p
                        df = le - ls
                        if df <= 0: continue
                        if pass_i == 0:
                            n_t = _scan_list_pass0_numba(ls, le, pt_a, pp_a, q_aa_pos, q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, qs_step,
                                                         t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, has_tb, b62, m3di, b1_sc, b1_dg, seen, touched, n_t)
                        else:
                            _scan_list_pass1_numba(ls, le, pt_a, pp_a, q_aa_pos, q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, qs_step,
                                                   t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, has_tb, b62, m3di, b1_sc, b1_dg, b2_sc, seen)
            if use_3di:
                for pos in range(q_len):
                    q_aa_pos = pos if qs_step == 1 else (pos // 3)
                    for tbl in range(4, 6):
                        key = _seed_key_3di_nb(q_aa_w, q_3d_w, pos, q_len, qs_step, tbl, w_3di, n_3di_keys, t3d_offs)
                        if key < 0: continue
                        if tbl == 4:
                            if m1_4 > 0 and int(l1_4[key]) >= 0:
                                e1, e2 = _ext_flank_syms_nb(q_aa_w, q_3d_w, aa2m11, pos, q_len, qs_step, tbl, w_m11, w_3di, m11_offs, t3d_offs)
                                key = _resolve_ext_key_nb(key, e1, e2, n_3di_keys, 21, l1_4, m1_4, l2_4, m2_4)
                            ls, le, pt_a, pp_a = int(d5_ind[key]), int(d5_ind[key + 1]), d5_t, d5_p
                        else:
                            if m1_5 > 0 and int(l1_5[key]) >= 0:
                                e1, e2 = _ext_flank_syms_nb(q_aa_w, q_3d_w, aa2m11, pos, q_len, qs_step, tbl, w_m11, w_3di, m11_offs, t3d_offs)
                                key = _resolve_ext_key_nb(key, e1, e2, n_3di_keys, 21, l1_5, m1_5, l2_5, m2_5)
                            ls, le, pt_a, pp_a = int(d5s_ind[key]), int(d5s_ind[key + 1]), d5s_t, d5s_p
                        df = le - ls
                        if df <= 0: continue
                        if pass_i == 0:
                            n_t = _scan_list_pass0_numba(ls, le, pt_a, pp_a, q_aa_pos, q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, qs_step,
                                                         t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, has_tb, b62, m3di, b1_sc, b1_dg, seen, touched, n_t)
                        else:
                            _scan_list_pass1_numba(ls, le, pt_a, pp_a, q_aa_pos, q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, qs_step,
                                                   t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, has_tb, b62, m3di, b1_sc, b1_dg, b2_sc, seen)

        if n_t == 0: continue
        scores_t = np.empty(n_t, dtype=np.float32)
        for i in range(n_t):
            tid = touched[i]; b2 = b2_sc[tid]
            scores_t[i] = b1_sc[tid] + np.float32(0.65) * (b2 * b2) / (b2 + np.float32(2.8))
        k_out = top_k_out if n_t >= top_k_out else n_t
        for k in range(k_out):
            best_i = -1; best_s = np.float32(min_u_score) - np.float32(1e-6); best_t = 2147483647
            for i in range(n_t):
                sc = scores_t[i]; tid = int(touched[i])
                if sc > best_s or (sc == best_s and tid < best_t):
                    best_s = sc; best_i = i; best_t = tid
            if best_i < 0 or best_s < np.float32(min_u_score): break
            cand_t[wi, k] = best_t; cand_s[wi, k] = best_s; scores_t[best_i] = np.float32(0.0)
    return cand_t, cand_s


_EMPTY_I32 = np.empty(0, dtype=np.int32)


class _ExtSeedDF(np.ndarray):
    """Base-level int64 DF ndarray carrying optional (w+1)/(w+2) global extended-seed metadata."""
    ext_meta: tuple | None = None

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.ext_meta = getattr(obj, "ext_meta", None)


def wrap_ext_seed_df(base_df: np.ndarray, ext_meta: tuple | None = None, *, readonly: bool = False) -> np.ndarray:
    """Wrap a 1-D int64 base DF array as _ExtSeedDF so .any()/shape/array_equal stay 100% numpy-native."""
    arr = np.ascontiguousarray(base_df, dtype=np.int64).view(_ExtSeedDF)
    arr.ext_meta = ext_meta
    if readonly:
        arr.flags.writeable = False
    return arr


def _extract_ext_meta(bm):
    """Extract (gdf_full, l1_id, m1, l2_id, m2) from _ExtSeedDF or legacy dict ban_masks entry, else None."""
    meta = getattr(bm, "ext_meta", None)
    if meta is not None:
        return meta
    if isinstance(bm, dict) and "gdf" in bm:
        return (bm["gdf"], bm["l1_id"], int(bm.get("m1", 0)), bm["l2_id"], int(bm.get("m2", 0)))
    return None


def prefilter_unified_numba(
    win_q_idx, win_q_off, win_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di, aa2m11,
    m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, m6a_ind, m6a_t, m6a_p, m6b_ind, m6b_t, m6b_p,
    d5_ind, d5_t, d5_p, d5s_ind, d5s_t, d5s_p,
    n_targets, top_k_out, max_df, min_u_score, use_aa, use_3di,
    w_m11=6, n_m11_keys=1771561, w_3di=5, n_3di_keys=3200000, q_stride=3, m11_offs=_M11_OFFS, t3d_offs=_T3D_OFFS,
    *, ext_maps=None,
):
    ext_args = []
    for t in range(6):
        em = ext_maps[t] if (ext_maps is not None and t < len(ext_maps) and ext_maps[t] is not None) else None
        if em is not None and int(em[1]) > 0:
            l1, m1, l2, m2 = em
            ext_args.extend((
                np.ascontiguousarray(l1, dtype=np.int32), int(m1),
                np.ascontiguousarray(l2, dtype=np.int32) if (l2 is not None and int(m2) > 0) else _EMPTY_I32, int(m2),
            ))
        else:
            ext_args.extend((_EMPTY_I32, 0, _EMPTY_I32, 0))
    return _prefilter_unified_numba_core(
        win_q_idx, win_q_off, win_q_len,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di, aa2m11,
        m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, m6a_ind, m6a_t, m6a_p, m6b_ind, m6b_t, m6b_p,
        d5_ind, d5_t, d5_p, d5s_ind, d5s_t, d5s_p,
        n_targets, top_k_out, max_df, min_u_score, use_aa, use_3di,
        w_m11, n_m11_keys, w_3di, n_3di_keys, q_stride, m11_offs, t3d_offs,
        *ext_args,
    )


def _prefilter_unified_numba_py_func(
    win_q_idx, win_q_off, win_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di, aa2m11,
    m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, m6a_ind, m6a_t, m6a_p, m6b_ind, m6b_t, m6b_p,
    d5_ind, d5_t, d5_p, d5s_ind, d5s_t, d5s_p,
    n_targets, top_k_out, max_df, min_u_score, use_aa, use_3di,
    w_m11=6, n_m11_keys=1771561, w_3di=5, n_3di_keys=3200000, q_stride=3, m11_offs=_M11_OFFS, t3d_offs=_T3D_OFFS,
):
    return _prefilter_unified_numba_core.py_func(
        win_q_idx, win_q_off, win_q_len,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di, aa2m11,
        m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, m6a_ind, m6a_t, m6a_p, m6b_ind, m6b_t, m6b_p,
        d5_ind, d5_t, d5_p, d5s_ind, d5s_t, d5s_p,
        n_targets, top_k_out, max_df, min_u_score, use_aa, use_3di,
        w_m11, n_m11_keys, w_3di, n_3di_keys, q_stride, m11_offs, t3d_offs,
        *(_EMPTY_I32, 0, _EMPTY_I32, 0) * 6,
    )


prefilter_unified_numba.py_func = _prefilter_unified_numba_py_func


_FAST_PREF_LIB = None
_lib = _load_cpu_lib()
if _lib is not None:
    try:
        if hasattr(_lib, "prefilter_unified_cpp") and hasattr(_lib, "build_block_seed_csr_cpp"):
            _lib.build_block_seed_csr_cpp.argtypes = [
                ctypes.c_int32,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int64, ctypes.c_int32,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
            ]
            _lib.build_block_seed_csr_cpp.restype = ctypes.c_int64
            _lib.prefilter_unified_cpp.argtypes = (
                [ctypes.c_int32] + [ctypes.c_void_p] * 33
                + [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_int32]
                + [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
                + [ctypes.c_void_p, ctypes.c_void_p]
            )
            _lib.prefilter_unified_cpp.restype = None
            if hasattr(_lib, 'prefilter_unified_prof_cpp'):
                _lib.prefilter_unified_prof_cpp.argtypes = _lib.prefilter_unified_cpp.argtypes + [ctypes.c_void_p, ctypes.c_int32, ctypes.c_float, ctypes.c_int32]
                _lib.prefilter_unified_prof_cpp.restype = None
            if hasattr(_lib, 'count_ext_seed_level_cpp'):
                _lib.count_ext_seed_level_cpp.argtypes = [
                    ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                    ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
                ]
                _lib.count_ext_seed_level_cpp.restype = None
            if hasattr(_lib, 'build_block_seed_csr_ext_cpp'):
                _lib.build_block_seed_csr_ext_cpp.argtypes = _lib.build_block_seed_csr_cpp.argtypes + [
                    ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
                ]
                _lib.build_block_seed_csr_ext_cpp.restype = ctypes.c_int64
            if hasattr(_lib, 'prefilter_unified_prof_ext_cpp'):
                _lib.prefilter_unified_prof_ext_cpp.argtypes = _lib.prefilter_unified_prof_cpp.argtypes + [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ]
                _lib.prefilter_unified_prof_ext_cpp.restype = None
            _FAST_PREF_LIB = _lib
    except (OSError, AttributeError):
        _FAST_PREF_LIB = None

_HAS_CUDA_PREF = False
if _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_prefilter_unified"):
    _CUDA_LIB.parallax_cuda_prefilter_unified.argtypes = (
        [ctypes.c_int32]
        + [ctypes.c_void_p] * 10 + [ctypes.c_int32] + [ctypes.c_void_p]
        + [ctypes.c_void_p] * 18
        + [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_int32]
        + [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        + [ctypes.c_int32] * 5
        + [ctypes.c_void_p] * 12
    )
    _CUDA_LIB.parallax_cuda_prefilter_unified.restype = ctypes.c_int
    _HAS_CUDA_PREF = True
    if hasattr(_CUDA_LIB, "parallax_cuda_pack_target_u32_stream"):
        _CUDA_LIB.parallax_cuda_pack_target_u32_stream.argtypes = [
            ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _CUDA_LIB.parallax_cuda_pack_target_u32_stream.restype = ctypes.c_int
        if hasattr(_CUDA_LIB, 'parallax_cuda_pack_target_packets'):
            _CUDA_LIB.parallax_cuda_pack_target_packets.argtypes = _CUDA_LIB.parallax_cuda_pack_target_u32_stream.argtypes
            _CUDA_LIB.parallax_cuda_pack_target_packets.restype = ctypes.c_int

_HAS_CUDA_CSR = _HAS_CUDA_PREF and hasattr(_CUDA_LIB, "parallax_cuda_build_seed_table_paged")
if _HAS_CUDA_CSR:
    _CUDA_LIB.parallax_cuda_build_seed_table_paged.argtypes = (
        [ctypes.c_int32] + [ctypes.c_void_p] * 4 + [ctypes.c_int32] * 6 + [ctypes.c_void_p] * 4 + [ctypes.c_int32, ctypes.c_void_p]
    )
    _CUDA_LIB.parallax_cuda_build_seed_table_paged.restype = ctypes.c_int
    _CUDA_LIB.parallax_cuda_prefilter_paged.argtypes = (
        _CUDA_LIB.parallax_cuda_prefilter_unified.argtypes + [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    )
    _CUDA_LIB.parallax_cuda_prefilter_paged.restype = ctypes.c_int
    if hasattr(_CUDA_LIB, 'parallax_cuda_prefilter_cache'):
        _CUDA_LIB.parallax_cuda_prefilter_cache.argtypes = _CUDA_LIB.parallax_cuda_prefilter_paged.argtypes + [ctypes.c_void_p, ctypes.c_int32]
        _CUDA_LIB.parallax_cuda_prefilter_cache.restype = ctypes.c_int
    if hasattr(_CUDA_LIB, 'parallax_cuda_prefilter_prof'):
        _CUDA_LIB.parallax_cuda_prefilter_prof.argtypes = _CUDA_LIB.parallax_cuda_prefilter_paged.argtypes + [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_float, ctypes.c_int32]
        _CUDA_LIB.parallax_cuda_prefilter_prof.restype = ctypes.c_int
    if hasattr(_CUDA_LIB, 'parallax_cuda_prefilter_prof_ext'):
        _CUDA_LIB.parallax_cuda_prefilter_prof_ext.argtypes = _CUDA_LIB.parallax_cuda_prefilter_prof.argtypes + [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _CUDA_LIB.parallax_cuda_prefilter_prof_ext.restype = ctypes.c_int


_MARK_QUERY = getattr(_CUDA_LIB, 'parallax_cuda_mark_query_ranks', None)
_MARK_QUERY_PROF = getattr(_CUDA_LIB, 'parallax_cuda_mark_query_ranks_prof', None)
_EMIT_IMAGE = getattr(_CUDA_LIB, 'parallax_cuda_build_seed_table_ranked', None)
if _HAS_CUDA_CSR and _MARK_QUERY is not None and _EMIT_IMAGE is not None:
    _MARK_QUERY.argtypes = (
        [ctypes.c_int32] + [ctypes.c_void_p]*7 + [ctypes.c_int32]*6 + [ctypes.c_void_p]*3
    )
    _MARK_QUERY.restype = ctypes.c_int
    if _MARK_QUERY_PROF is not None:
        _MARK_QUERY_PROF.argtypes = _MARK_QUERY.argtypes + [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_float, ctypes.c_int32]
        _MARK_QUERY_PROF.restype = ctypes.c_int
    _EMIT_IMAGE.argtypes = _CUDA_LIB.parallax_cuda_build_seed_table_paged.argtypes + [ctypes.c_void_p]
    _EMIT_IMAGE.restype = ctypes.c_int
_CUDA_DIGEST64 = getattr(_CUDA_LIB, 'parallax_cuda_target_digest64', None)
_CUDA_INV_DF_THR = getattr(_CUDA_LIB, 'parallax_cuda_inv_df_thr', None)
_CUDA_BUILD_THINNED = getattr(_CUDA_LIB, 'parallax_cuda_build_seed_table_thinned', None)
_CUDA_BUILD_EXT = getattr(_CUDA_LIB, 'parallax_cuda_build_seed_table_ext', None)
_CUDA_COUNT_EXT = getattr(_CUDA_LIB, 'parallax_cuda_count_ext_seed_level', None)
_MARK_QUERY_EXT = getattr(_CUDA_LIB, 'parallax_cuda_mark_query_ranks_ext', None)
_MARK_QUERY_PROF_EXT = getattr(_CUDA_LIB, 'parallax_cuda_mark_query_ranks_prof_ext', None)
if _HAS_CUDA_CSR and _CUDA_DIGEST64 is not None and _CUDA_INV_DF_THR is not None and _CUDA_BUILD_THINNED is not None:
    _CUDA_DIGEST64.argtypes = [ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    _CUDA_DIGEST64.restype = ctypes.c_int
    _CUDA_INV_DF_THR.argtypes = [ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    _CUDA_INV_DF_THR.restype = ctypes.c_int
    _CUDA_BUILD_THINNED.argtypes = (
        [ctypes.c_int32] + [ctypes.c_void_p] * 4 + [ctypes.c_int32] * 6 + [ctypes.c_void_p] * 4
        + [ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    )
    _CUDA_BUILD_THINNED.restype = ctypes.c_int
    if _CUDA_BUILD_EXT is not None:
        _CUDA_BUILD_EXT.argtypes = (
            [ctypes.c_int32] + [ctypes.c_void_p] * 4 + [ctypes.c_int32] * 6 + [ctypes.c_void_p] * 4
            + [ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            + [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
        )
        _CUDA_BUILD_EXT.restype = ctypes.c_int
    if _CUDA_COUNT_EXT is not None:
        _CUDA_COUNT_EXT.argtypes = (
            [ctypes.c_int32] + [ctypes.c_void_p] * 4 + [ctypes.c_int32] * 6
            + [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p]
        )
        _CUDA_COUNT_EXT.restype = ctypes.c_int
    if _MARK_QUERY_EXT is not None and _MARK_QUERY is not None:
        _MARK_QUERY_EXT.argtypes = _MARK_QUERY.argtypes + [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32]
        _MARK_QUERY_EXT.restype = ctypes.c_int
    if _MARK_QUERY_PROF_EXT is not None and _MARK_QUERY_PROF is not None:
        _MARK_QUERY_PROF_EXT.argtypes = _MARK_QUERY_PROF.argtypes + [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32]
        _MARK_QUERY_PROF_EXT.restype = ctypes.c_int


_RUN_HEADS = getattr(_CUDA_LIB, 'parallax_cuda_run_heads', None)
_RUN_COPY = getattr(_CUDA_LIB, 'parallax_cuda_run_copy', None)
_RUN_EXPAND = getattr(_CUDA_LIB, 'parallax_cuda_run_expand', None)
if _RUN_HEADS is not None and _RUN_COPY is not None and _RUN_EXPAND is not None:
    _RUN_HEADS.argtypes = [ctypes.c_int32] + [ctypes.c_void_p]*6
    _RUN_COPY.argtypes = [ctypes.c_int32] + [ctypes.c_void_p]*10
    _RUN_EXPAND.argtypes = [ctypes.c_int32]*3 + [ctypes.c_void_p]*6
    _RUN_HEADS.restype = _RUN_COPY.restype = _RUN_EXPAND.restype = ctypes.c_int


_TABLES = ('m6', 'm6s', 'm6a', 'm6b', 'd5', 'd5s')
_TASKS = 131072
_FINAL = 65536


def _posting_layout(residues, targets, keys):
    """Device bytes excluding posting words. Includes one minimum query lane."""
    bits = min(31, (((1 << 32) - residues) // max(1, targets)).bit_length() - 1)
    pages = targets + (residues >> bits)
    packets = 16 * ((residues + 6) // 7) if hasattr(_CUDA_LIB, 'parallax_cuda_pack_target_packets') else 4 * residues
    # Two diagonals, 16-byte tasks, finish arrays, histogram, counters,
    # a window triple and one (id, score). Wider batches are sized at use.
    scratch = 12 * targets + 16 * _TASKS + 8 * _FINAL + 4 * (256 + 5 + 3 + 2)
    directory = AA_TO_M11.size + 8 * (sum(keys) + len(keys)) + 16 * pages
    # The cursor and one exclusion mask die before the first lookup.
    return bits, pages, directory + max(5 * max(keys), packets + scratch)


def _posting_tiles(offsets, residues, keys, tile):
    """Cut only between records. A single giant target stays whole."""
    if not 0 < tile < residues:
        return (), 0
    starts = to_host(offsets)
    chunks = []
    peak = lo = 0
    while lo < len(starts) - 1:
        start = int(starts[lo])
        # Jump past a record spanning arbitrarily many tiles in one step.
        last = max(start + tile, int(starts[lo + 1]))
        hi = int(np.searchsorted(starts, last, side='right')) - 1
        end = int(starts[hi])
        rows, n = hi - lo, end - start
        fixed = _posting_layout(n, rows, keys)[2]
        peak = max(peak, fixed + n * len(keys) * 4 + (rows + 1) * 8)
        chunks.append((lo, hi, start, end))
        lo = hi
    return (tuple(chunks), peak) if len(chunks) > 1 else ((), 0)


def _mask_on_device(mask, device):
    xp = backend(device)
    if xp.cuda is driver:
        if isinstance(mask, xp.Buffer):
            if mask.device != device or mask.dtype != xp.bool:
                raise ValueError('Incompatible exclusion mask')
            return mask
        return to_device(np.ascontiguousarray(mask, dtype=bool), device)
    if not isinstance(mask, xp.Tensor):
        data = np.ascontiguousarray(mask, dtype=bool)
        mask = xp.from_numpy(data if data.flags.writeable else data.copy())
    return mask.to(device=device, dtype=xp.bool)


def build_block_seed_csr_cuda(t_gpu: dict, budget: int, stride: int = 1, seed_params=None, ban_masks=None, *, residue_tile=0, slab_bytes=None, _channels=(True, True), _images=None, _exclusions=None) -> dict | None:
    """Construct the exact transient CSR directly in device memory on the current stream."""
    offsets = t_gpu["t_offsets"]
    n_targets = offsets.numel() - 1
    n_aa = t_gpu["t_aa"].numel()
    if not _HAS_CUDA_CSR or n_targets < 0 or n_aa >= (1 << 31) or n_targets >= (1 << 31):
        return None
    if seed_params is None:
        seed_params = choose_block_seed_params(n_aa)
    wm, nm, w3, n3, max_df = seed_params
    if not (1 <= int(wm) <= 8 and 1 <= int(w3) <= 6):
        raise ValueError(f"Unsupported seed weights: w_m11={wm} (must be 1..8), w_3di={w3} (must be 1..6)")
    dev = offsets.device
    xp = backend(dev)
    names = _TABLES
    base_nkeys = (nm,) * 4 + (n3,) * 2
    full_widths = []
    for _ti, _nb in enumerate(base_nkeys):
        _bm = ban_masks[_ti] if (ban_masks is not None and _ti < len(ban_masks)) else None
        _em = _extract_ext_meta(_bm)
        if _em is not None:
            _a = 12 if _ti < 4 else 21
            full_widths.append(_nb + int(_em[2]) * _a + int(_em[4]) * _a)
        else:
            full_widths.append(_nb)
    nkeys = tuple(full_widths)
    arr_type = xp.Buffer if xp.cuda is driver else xp.Tensor
    if _images is not None and (_EMIT_IMAGE is None or len(_images) != len(nkeys) or any(
            not isinstance(x, arr_type) or x.device != dev or x.dtype != xp.int32
            or not x.is_contiguous() or x.numel() != 2*((width+31)//32)+1 or x.ndim != 1
            for x, width in zip(_images, nkeys))):
        raise ValueError('Invalid device image for posting table')
    if _images is not None:
        if residue_tile or slab_bytes is not None:
            raise ValueError('A ranked view must cover one complete, prefiltered interval')
        tails = [image[-1] for image in _images]
        occupied = tuple(xp.read_limits(tails) if xp.cuda is driver else xp.stack(tails).tolist())
        if any(not 0 <= a <= b for a, b in zip(occupied, nkeys)):
            raise ValueError('Invalid visible key count')
        nkeys = occupied
    page_bits, n_pages, need = _posting_layout(n_aa, n_targets, nkeys)
    with xp.cuda.device(dev):
        if slab_bytes is not None and need + n_aa * len(names) * 4 > min(slab_bytes, budget):
            # Every projected word can contribute one 32-bit posting. One
            # additional word covers a packed target residue, even on older
            # devices. The fixed directory is independent of this payload.
            room = min(slab_bytes, budget) - sum(nkeys) - _posting_layout(0, 0, nkeys)[2]
            if room <= 0:
                return None
            residue_tile = max(1, room // (4 * (len(names) + 1)))
        shards, shard_bytes = _posting_tiles(offsets, n_aa, nkeys, residue_tile)
        if shards:
            # Six global exclusion bitmaps remain live; pages and the count
            # cursor are transient. No query has to start to detect a deficit.
            peak = max(shard_bytes, n_pages * 16 + 5 * max(nkeys))
            if peak + sum(nkeys) + AA_TO_M11.size > budget:
                return None
        elif need > budget:
            return None
        aa2m11 = to_device(np.ascontiguousarray(AA_TO_M11, dtype=np.uint8), dev)
        counted = getattr(t_gpu, 'counted', None)
        def _is_int_df(m):
            if m is None:
                return False
            if _extract_ext_meta(m) is not None:
                return True
            if isinstance(m, arr_type):
                return m.dtype in (xp.int32, xp.int64)
            return isinstance(m, np.ndarray) and np.issubdtype(m.dtype, np.integer)

        def _gdf_on_device(m):
            _em_g = _extract_ext_meta(m)
            if _em_g is not None:
                m = _em_g[0]
            if xp.cuda is driver:
                if isinstance(m, xp.Buffer) and m.device == dev and m.dtype == xp.int64 and m.is_contiguous():
                    return m
                if isinstance(m, xp.Buffer):
                    m = to_host(m)
                return to_device(np.ascontiguousarray(m, dtype=np.int64), dev)
            if isinstance(m, xp.Tensor):
                return m.to(device=dev, dtype=xp.int64).contiguous()
            arr = np.ascontiguousarray(m, dtype=np.int64)
            return xp.from_numpy(arr if arr.flags.writeable else arr.copy()).to(device=dev, dtype=xp.int64)

        if (shards and counted is not None and ban_masks is not None and stride == 1
                and counted[0] == tuple(seed_params) and counted[1] is ban_masks):
            ex_list = []
            gdf_list = []
            ext_plan = [None] * len(names)
            widths_plan = list(base_nkeys)
            for ti, m in enumerate(ban_masks):
                _em_m = _extract_ext_meta(m)
                if _em_m is not None:
                    g_d = _gdf_on_device(_em_m[0])
                    l1_m, m1_v, l2_m, m2_v = _em_m[1], int(_em_m[2]), _em_m[3], int(_em_m[4])
                    if m1_v > 0:
                        l1_d = to_device(np.ascontiguousarray(l1_m, dtype=np.int32), dev)
                        l2_d = to_device(np.ascontiguousarray(l2_m, dtype=np.int32), dev) if m2_v > 0 else None
                        ext_plan[ti] = (l1_d, m1_v, l2_d, m2_v)
                    widths_plan[ti] = int(g_d.numel())
                    gdf_list.append(m)
                    ex_list.append(xp.zeros(g_d.numel(), dtype=xp.bool, device=dev))
                elif _is_int_df(m):
                    g_d = _gdf_on_device(m)
                    gdf_list.append(g_d)
                    ex_list.append(xp.zeros(g_d.numel(), dtype=xp.bool, device=dev))
                else:
                    gdf_list.append(None)
                    ex_list.append(_mask_on_device(m, dev))
            return dict(shards=shards, shard_bytes=shard_bytes, stride=stride,
                        parameters=tuple(seed_params), aa2m11=aa2m11,
                        exclusions=ex_list, global_df=gdf_list,
                        ext_maps_gpu=tuple(ext_plan) if any(x is not None for x in ext_plan) else None,
                        widths=tuple(widths_plan),
                        w_m11=wm, n_m11_keys=nm, w_3di=w3, n_3di_keys=n3, max_df=max_df)
        pages = xp.empty((n_pages, 4), dtype=xp.int32, device=dev)
        stream = xp.cuda.current_stream(dev).cuda_stream
        out = {
            "w_m11": wm, "n_m11_keys": nm, "w_3di": w3, "n_3di_keys": n3, "max_df": max_df,
            "aa2m11": aa2m11, "page_bits": page_bits, "pages": pages,
        }
        scratch = xp.empty(max(nkeys), dtype=xp.int32, device=dev)

        def launch(tbl, ind=None, pt=None, seq_h=None, key_thr=None, ext_t=None, cur_len=None):
            cl = int(cur_len) if cur_len is not None else int(nkeys[tbl])
            nonlocal scratch
            if scratch.numel() < cl:
                scratch = xp.empty(cl, dtype=xp.int32, device=dev)
            cursor = scratch[:cl].zero_()
            has_ext_t = (ext_t is not None and int(ext_t[1]) > 0)
            if (has_ext_t or (seq_h is not None and key_thr is not None)) and _CUDA_BUILD_EXT is not None:
                l1_p = ext_t[0].data_ptr() if has_ext_t else 0
                m1_v = int(ext_t[1]) if has_ext_t else 0
                l2_p = ext_t[2].data_ptr() if (has_ext_t and ext_t[2] is not None and int(ext_t[3]) > 0) else 0
                m2_v = int(ext_t[3]) if has_ext_t else 0
                rc = _CUDA_BUILD_EXT(
                    n_targets, offsets.data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
                    aa2m11.data_ptr(), tbl, wm, nm, w3, n3, max(1, int(stride)), cursor.data_ptr(),
                    ind.data_ptr() if ind is not None else 0, pt.data_ptr() if pt is not None else 0,
                    pages.data_ptr(), page_bits,
                    _images[tbl].data_ptr() if _images is not None else 0,
                    seq_h.data_ptr() if seq_h is not None else 0,
                    key_thr.data_ptr() if key_thr is not None else 0,
                    l1_p, m1_v, l2_p, m2_v, stream,
                )
            elif seq_h is not None and key_thr is not None and _CUDA_BUILD_THINNED is not None:
                rc = _CUDA_BUILD_THINNED(
                    n_targets, offsets.data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
                    aa2m11.data_ptr(), tbl, wm, nm, w3, n3, max(1, int(stride)), cursor.data_ptr(),
                    ind.data_ptr() if ind is not None else 0, pt.data_ptr() if pt is not None else 0,
                    pages.data_ptr(), page_bits,
                    _images[tbl].data_ptr() if _images is not None else 0,
                    seq_h.data_ptr(), key_thr.data_ptr(), stream,
                )
            else:
                kernel = _CUDA_LIB.parallax_cuda_build_seed_table_paged if _images is None else _EMIT_IMAGE
                option = () if _images is None else (_images[tbl].data_ptr(),)
                rc = kernel(
                    n_targets, offsets.data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
                    aa2m11.data_ptr(), tbl, wm, nm, w3, n3, max(1, int(stride)), cursor.data_ptr(),
                    ind.data_ptr() if ind is not None else 0, pt.data_ptr() if pt is not None else 0,
                    pages.data_ptr(), page_bits, *option, stream,
                )
            if rc:
                raise RuntimeError(f"CUDA posting-table kernel failed with error {rc}")
            return cursor

        if shards:
            masks = []
            gdf_list = []
            ext_plan = [None] * len(names)
            widths_plan = list(base_nkeys)
            for table in range(len(names)):
                bm_t = ban_masks[table] if (ban_masks is not None and ban_masks[table] is not None) else None
                alpha_t = 12 if table < 4 else 21
                _em_s = _extract_ext_meta(bm_t)
                if _em_s is not None:
                    g_d = _gdf_on_device(_em_s[0])
                    l1_s, m1_v, l2_s, m2_v = _em_s[1], int(_em_s[2]), _em_s[3], int(_em_s[4])
                    if m1_v > 0:
                        l1_d = to_device(np.ascontiguousarray(l1_s, dtype=np.int32), dev)
                        l2_d = to_device(np.ascontiguousarray(l2_s, dtype=np.int32), dev) if m2_v > 0 else None
                        ext_plan[table] = (l1_d, m1_v, l2_d, m2_v)
                    widths_plan[table] = int(g_d.numel())
                    masks.append(xp.zeros(g_d.numel(), dtype=xp.bool, device=dev))
                    gdf_list.append(bm_t)
                    continue
                counts = launch(table, cur_len=base_nkeys[table])
                c64_np = to_host(counts).astype(np.int64)
                if _is_int_df(bm_t):
                    bm_np = to_host(bm_t) if isinstance(bm_t, arr_type) else np.asarray(bm_t, dtype=np.int64)
                    c64_np = np.maximum(c64_np, bm_np[:len(c64_np)].astype(np.int64, copy=False))
                if max_df > 0 and _CUDA_BUILD_EXT is not None and _CUDA_COUNT_EXT is not None:
                    l1_np, m1_v = _make_ext_id_map(c64_np, int(max_df))
                    if m1_v > 0:
                        l1_d = to_device(l1_np, dev)
                        c1_d = xp.zeros(m1_v * alpha_t, dtype=xp.int32, device=dev)
                        rc_e1 = _CUDA_COUNT_EXT(
                            n_targets, offsets.data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
                            aa2m11.data_ptr(), table, wm, nm, w3, n3, max(1, int(stride)),
                            l1_d.data_ptr(), m1_v, 0, 0, 1, c1_d.data_ptr(), stream,
                        )
                        if rc_e1:
                            raise RuntimeError(f"CUDA shard count_ext L1 failed: {rc_e1}")
                        c1_np = to_host(c1_d).astype(np.int64)
                        l2_np, m2_v = _make_ext_id_map(c1_np, int(max_df))
                        l2_d = to_device(l2_np, dev) if m2_v > 0 else None
                        c2_np = np.zeros(m2_v * alpha_t, dtype=np.int64)
                        if m2_v > 0:
                            c2_d = xp.zeros(m2_v * alpha_t, dtype=xp.int32, device=dev)
                            rc_e2 = _CUDA_COUNT_EXT(
                                n_targets, offsets.data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
                                aa2m11.data_ptr(), table, wm, nm, w3, n3, max(1, int(stride)),
                                l1_d.data_ptr(), m1_v, l2_d.data_ptr(), m2_v, 2, c2_d.data_ptr(), stream,
                            )
                            if rc_e2:
                                raise RuntimeError(f"CUDA shard count_ext L2 failed: {rc_e2}")
                            c2_np = to_host(c2_d).astype(np.int64)
                        ext_plan[table] = (l1_d, m1_v, l2_d, m2_v)
                        c64_eff = c64_np.copy(); c64_eff[l1_np >= 0] = 0
                        c1_eff = c1_np.copy()
                        if m2_v > 0: c1_eff[l2_np >= 0] = 0
                        gdf_all_np = np.ascontiguousarray(np.concatenate([c64_eff, c1_eff, c2_np]), dtype=np.int64)
                        widths_plan[table] = int(len(gdf_all_np))
                        masks.append(xp.zeros(len(gdf_all_np), dtype=xp.bool, device=dev))
                        gdf_list.append({"gdf": gdf_all_np, "l1_id": l1_np, "m1": m1_v, "l2_id": l2_np, "m2": m2_v})
                        continue
                ban = xp.zeros(len(c64_np), dtype=xp.bool, device=dev) if (_is_int_df(bm_t) or bm_t is None) else _mask_on_device(bm_t, dev)
                c64 = to_device(np.ascontiguousarray(c64_np, dtype=np.int64), dev)
                if max_df > 0 and (_CUDA_INV_DF_THR is None or _CUDA_DIGEST64 is None):
                    ban.logical_or_(c64 > max_df)
                masks.append(ban)
                gdf_list.append(c64)
            out.pop('pages')
            out['shards'] = shards
            out['exclusions'] = masks
            out['global_df'] = gdf_list
            if any(x is not None for x in ext_plan):
                out['ext_maps_gpu'] = tuple(ext_plan)
            out['widths'] = tuple(widths_plan)
            out['stride'] = stride
            out['shard_bytes'] = shard_bytes
            out['parameters'] = tuple(seed_params)
            return out

        seq_hash_dev = None
        thr_by_tbl = [None] * len(names)
        ext_by_tbl = [None] * len(names)
        any_flag = xp.zeros(1, dtype=xp.int32, device=dev)
        full_nkeys = [nm, nm, nm, nm, n3, n3]
        eff_nkeys = list(nkeys)
        for table, name in enumerate(names):
            if not _channels[int(table >= 4)]:
                if table == 0:
                    launch(0)
                out[name + '_ind'] = xp.zeros(1, dtype=xp.int64, device=dev)
                continue
            bm_t = ban_masks[table] if (ban_masks is not None and ban_masks[table] is not None) else None
            _em_b = _extract_ext_meta(bm_t)
            alpha_t = 12 if table < 4 else 21
            if _em_b is not None:
                gdf_d = _gdf_on_device(_em_b[0])
                l1_b, m1_v, l2_b, m2_v = _em_b[1], int(_em_b[2]), _em_b[3], int(_em_b[4])
                if m1_v > 0:
                    l1_d = to_device(np.ascontiguousarray(l1_b, dtype=np.int32), dev)
                    l2_d = to_device(np.ascontiguousarray(l2_b, dtype=np.int32), dev) if m2_v > 0 else None
                    ext_by_tbl[table] = (l1_d, m1_v, l2_d, m2_v)
                    full_nkeys[table] = (nm if table < 4 else n3) + m1_v * alpha_t + m2_v * alpha_t
                    if _images is None:
                        eff_nkeys[table] = full_nkeys[table]
            else:
                gdf_d = _gdf_on_device(bm_t) if _is_int_df(bm_t) else None

            counts = launch(table, ext_t=ext_by_tbl[table], cur_len=eff_nkeys[table])
            if max_df > 0 and _CUDA_INV_DF_THR is not None and _CUDA_DIGEST64 is not None and _images is None:
                if ext_by_tbl[table] is None and _CUDA_BUILD_EXT is not None and _CUDA_COUNT_EXT is not None:
                    base_np = to_host(counts).astype(np.int64)
                    if gdf_d is not None:
                        gdf_np = to_host(gdf_d)
                        base_np = np.maximum(base_np, gdf_np[:len(base_np)])
                    else:
                        gdf_np = None
                    l1_np, m1_v = _make_ext_id_map(base_np, int(max_df))
                    if m1_v > 0:
                        l1_d = to_device(l1_np, dev)
                        c1_d = xp.zeros(m1_v * alpha_t, dtype=xp.int32, device=dev)
                        rc_e1 = _CUDA_COUNT_EXT(
                            n_targets, offsets.data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
                            aa2m11.data_ptr(), table, wm, nm, w3, n3, max(1, int(stride)),
                            l1_d.data_ptr(), m1_v, 0, 0, 1, c1_d.data_ptr(), stream,
                        )
                        if rc_e1:
                            raise RuntimeError(f"CUDA count_ext L1 failed: {rc_e1}")
                        c1_np = to_host(c1_d).astype(np.int64)
                        if gdf_np is not None and len(gdf_np) >= len(base_np) + m1_v * alpha_t:
                            c1_np = np.maximum(c1_np, gdf_np[len(base_np) : len(base_np) + m1_v * alpha_t])
                        l2_np, m2_v = _make_ext_id_map(c1_np, int(max_df))
                        l2_d = to_device(l2_np, dev) if m2_v > 0 else None
                        ext_by_tbl[table] = (l1_d, m1_v, l2_d, m2_v)
                        full_nkeys[table] = (nm if table < 4 else n3) + m1_v * alpha_t + m2_v * alpha_t
                        eff_nkeys[table] = full_nkeys[table]
                        if gdf_d is not None and gdf_d.numel() != full_nkeys[table]:
                            gdf_d = None
                        counts = launch(table, ext_t=ext_by_tbl[table], cur_len=eff_nkeys[table])
                thr_d = xp.empty(full_nkeys[table], dtype=xp.int32, device=dev)
                any_flag.zero_()
                rc = _CUDA_INV_DF_THR(
                    full_nkeys[table], counts.data_ptr(), gdf_d.data_ptr() if (gdf_d is not None and gdf_d.numel() == full_nkeys[table]) else 0,
                    int(max_df), thr_d.data_ptr(), any_flag.data_ptr(), stream,
                )
                if rc:
                    raise RuntimeError(f"CUDA inv_df_thr failed with error {rc}")
                if int(any_flag.item()):
                    if seq_hash_dev is None:
                        seq_hash_dev = xp.empty(n_targets, dtype=xp.int64, device=dev)
                        rc_h = _CUDA_DIGEST64(
                            n_targets, offsets.data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
                            seq_hash_dev.data_ptr(), stream,
                        )
                        if rc_h:
                            raise RuntimeError(f"CUDA target_digest64 failed with error {rc_h}")
                    thr_by_tbl[table] = thr_d
                    counts = launch(table, seq_h=seq_hash_dev, key_thr=thr_d, ext_t=ext_by_tbl[table], cur_len=eff_nkeys[table])
            elif max_df > 0 and _CUDA_INV_DF_THR is not None and _CUDA_DIGEST64 is not None and _images is not None:
                if gdf_d is not None:
                    full_cnt_ptr, gdf_ptr = 0, gdf_d.data_ptr()
                    check_thr = True
                elif counts.numel() > 0 and (int(to_host(counts).max()) if xp.cuda is driver else int(counts.max().item())) > max_df:
                    full_cnt = xp.zeros(full_nkeys[table], dtype=xp.int32, device=dev)
                    ext_fc = ext_by_tbl[table]
                    if ext_fc is not None and _CUDA_BUILD_EXT is not None:
                        _l1d_fc, _m1_fc, _l2d_fc, _m2_fc = ext_fc
                        rc_fc = _CUDA_BUILD_EXT(
                            n_targets, offsets.data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
                            aa2m11.data_ptr(), table, wm, nm, w3, n3, max(1, int(stride)), full_cnt.data_ptr(),
                            0, 0, pages.data_ptr(), page_bits, 0, 0, 0,
                            _l1d_fc.data_ptr(), int(_m1_fc), (_l2d_fc.data_ptr() if _l2d_fc is not None else 0), int(_m2_fc), stream,
                        )
                    else:
                        rc_fc = _CUDA_LIB.parallax_cuda_build_seed_table_paged(
                            n_targets, offsets.data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
                            aa2m11.data_ptr(), table, wm, nm, w3, n3, max(1, int(stride)), full_cnt.data_ptr(),
                            0, 0, pages.data_ptr(), page_bits, stream,
                        )
                    if rc_fc:
                        raise RuntimeError(f"CUDA full count pass failed with error {rc_fc}")
                    full_cnt_ptr, gdf_ptr = full_cnt.data_ptr(), 0
                    check_thr = True
                else:
                    full_cnt_ptr, gdf_ptr, check_thr = 0, 0, False
                if check_thr:
                    thr_d = xp.empty(full_nkeys[table], dtype=xp.int32, device=dev)
                    any_flag.zero_()
                    rc = _CUDA_INV_DF_THR(
                        full_nkeys[table], full_cnt_ptr, gdf_ptr, int(max_df), thr_d.data_ptr(), any_flag.data_ptr(), stream,
                    )
                    if rc:
                        raise RuntimeError(f"CUDA inv_df_thr failed with error {rc}")
                    if int(any_flag.item()):
                        if seq_hash_dev is None:
                            seq_hash_dev = xp.empty(n_targets, dtype=xp.int64, device=dev)
                            rc_h = _CUDA_DIGEST64(
                                n_targets, offsets.data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
                                seq_hash_dev.data_ptr(), stream,
                            )
                            if rc_h:
                                raise RuntimeError(f"CUDA target_digest64 failed with error {rc_h}")
                        thr_by_tbl[table] = thr_d
                        counts = launch(table, seq_h=seq_hash_dev, key_thr=thr_d, ext_t=ext_by_tbl[table], cur_len=eff_nkeys[table])
            elif max_df > 0:
                counts.masked_fill_(counts > max_df, 0)
            if bm_t is not None and not _is_int_df(bm_t):
                counts.masked_fill_(_mask_on_device(bm_t, dev), 0)
            if _exclusions is not None and _exclusions[table] is not None:
                counts.masked_fill_(_mask_on_device(_exclusions[table], dev), 0)
            ind = xp.empty(eff_nkeys[table] + 1, dtype=xp.int64, device=dev)
            ind[:1].zero_()
            xp.cumsum(counts, dim=0, dtype=xp.int64, out=ind[1:])
            out[name + "_ind"] = ind
        tails = [out[name + "_ind"][-1] for name in names]
        sizes = xp.read_limits(tails) if xp.cuda is driver else xp.stack(tails).tolist()
        extra_ind_b = sum(max(0, eff_nkeys[t] - nkeys[t]) * 8 for t in range(len(names)))
        if need + extra_ind_b + sum(sizes) * 4 > budget:
            del out, pages, scratch, aa2m11
            xp.cuda.empty_cache()
            return None
        for table, (name, n) in enumerate(zip(names, sizes)):
            pt = xp.empty(n, dtype=xp.int32, device=dev)
            if n:
                launch(table, out[name + "_ind"], pt, seq_h=seq_hash_dev, key_thr=thr_by_tbl[table], ext_t=ext_by_tbl[table], cur_len=eff_nkeys[table])
            out[name + "_t"] = pt
            out[name + "_p"] = (_images[table] if _images is not None else
                                xp.empty(0, dtype=xp.int32, device=dev))
        if any(em is not None for em in ext_by_tbl):
            out["ext_maps_gpu"] = tuple(ext_by_tbl)
        if _images is not None:
            out['ranked_bytes'] = need + extra_ind_b + sum(sizes) * 4
        return out


def build_block_seed_csr(
    t_offsets: np.ndarray, t_aa: np.ndarray, t_3di: np.ndarray,
    block_total_aa: int | None = None, stride: int = 1,
    seed_params: tuple[int, int, int, int, int] | None = None,
    ban_masks=None,
) -> dict:
    """Build transient 6-table CSR seed index for a DB block in parallel C++ (~1.5 s for 207M AA) or Numba."""
    n_targets = len(t_offsets) - 1
    tot_aa = int(t_offsets[-1]) if block_total_aa is None else int(block_total_aa)
    if seed_params is None:
        w_m11, n_m11_keys, w_3di, n_3di_keys, max_df = choose_block_seed_params(tot_aa)
    else:
        w_m11, n_m11_keys, w_3di, n_3di_keys, max_df = seed_params
    if not (1 <= int(w_m11) <= 8 and 1 <= int(w_3di) <= 6):
        raise ValueError(f"Unsupported seed weights: w_m11={w_m11} (must be 1..8), w_3di={w_3di} (must be 1..6)")

    to_c = np.ascontiguousarray(t_offsets, dtype=np.int64)
    ta_c = np.ascontiguousarray(t_aa, dtype=np.uint8)
    t3_c = np.ascontiguousarray(t_3di, dtype=np.uint8)
    m11_c = np.ascontiguousarray(AA_TO_M11, dtype=np.uint8)

    names = ("m6", "m6s", "m6a", "m6b", "d5", "d5s")
    out = {
        "w_m11": w_m11, "n_m11_keys": n_m11_keys,
        "w_3di": w_3di, "n_3di_keys": n_3di_keys, "max_df": max_df,
    }
    ext_maps: list[tuple[np.ndarray, int, np.ndarray, int] | None] = [None] * 6
    has_cpp_ext = (_FAST_PREF_LIB is not None and hasattr(_FAST_PREF_LIB, "build_block_seed_csr_ext_cpp")
                   and hasattr(_FAST_PREF_LIB, "count_ext_seed_level_cpp"))
    for tbl_i, nm in enumerate(names):
        n_base = n_m11_keys if tbl_i < 4 else n_3di_keys
        alpha = 12 if tbl_i < 4 else 21
        bm = ban_masks[tbl_i] if (ban_masks is not None and ban_masks[tbl_i] is not None) else None
        _em_c = _extract_ext_meta(bm)
        is_int_gdf = (_em_c is not None) or (isinstance(bm, np.ndarray) and np.issubdtype(bm.dtype, np.integer) and bm.ndim == 1 and len(bm) >= n_base)

        l1_id = _EMPTY_I32
        l2_id = _EMPTY_I32
        m1 = m2 = 0
        gdf_full = None

        if _em_c is not None:
            gdf_full = np.ascontiguousarray(_em_c[0], dtype=np.int64)
            l1_id = np.ascontiguousarray(_em_c[1], dtype=np.int32) if int(_em_c[2]) > 0 else _EMPTY_I32
            m1 = int(_em_c[2])
            l2_id = np.ascontiguousarray(_em_c[3], dtype=np.int32) if int(_em_c[4]) > 0 else _EMPTY_I32
            m2 = int(_em_c[4])
        elif max_df > 0:
            # Count exact base frequencies to promote any over-full bucket (df > max_df) to (w+1)/(w+2)
            gdf_in = np.ascontiguousarray(bm, dtype=np.int64) if is_int_gdf else None
            if has_cpp_ext:
                ind0 = np.empty(n_base + 1, dtype=np.int64)
                _FAST_PREF_LIB.build_block_seed_csr_ext_cpp(
                    int(n_targets), to_c.ctypes.data, ta_c.ctypes.data, t3_c.ctypes.data, m11_c.ctypes.data,
                    int(tbl_i), int(w_m11), int(n_m11_keys), int(w_3di), int(n_3di_keys), int(stride), 0, 0,
                    ind0.ctypes.data, 0, 0, 0, 0, 0, 0, 0, 0,
                )
                base_c = np.diff(ind0)
            else:
                base_c = _count_base_seed_nb(
                    to_c, ta_c, t3_c, m11_c, int(tbl_i), int(w_m11), int(n_m11_keys),
                    int(w_3di), int(n_3di_keys), int(stride), _M11_OFFS, _T3D_OFFS,
                )
            eff_base = np.maximum(base_c, gdf_in[:n_base]) if gdf_in is not None else base_c.copy()
            # Prevent boolean-banned base keys from promoting into L1/L2 extended buckets
            if bm is not None and not is_int_gdf:
                _bm_bool = np.asarray(bm, dtype=bool)
                eff_base[: min(n_base, len(_bm_bool))][_bm_bool[: min(n_base, len(_bm_bool))]] = 0
            l1_id, m1 = _make_ext_id_map(eff_base, int(max_df))
            if m1 > 0:
                if has_cpp_ext:
                    c_l1 = np.zeros(m1 * alpha, dtype=np.int64)
                    _FAST_PREF_LIB.count_ext_seed_level_cpp(
                        int(n_targets), to_c.ctypes.data, ta_c.ctypes.data, t3_c.ctypes.data, m11_c.ctypes.data,
                        int(tbl_i), int(w_m11), int(n_m11_keys), int(w_3di), int(n_3di_keys), int(stride),
                        l1_id.ctypes.data, int(m1), 0, 0, 1, c_l1.ctypes.data,
                    )
                else:
                    c_l1 = _count_ext_seed_level_nb(
                        to_c, ta_c, t3_c, m11_c, int(tbl_i), int(w_m11), int(n_m11_keys),
                        int(w_3di), int(n_3di_keys), int(stride), _M11_OFFS, _T3D_OFFS,
                        l1_id, int(m1), _EMPTY_I32, 0, 1,
                    )
                if gdf_in is not None and len(gdf_in) >= n_base + m1 * alpha:
                    c_l1 = np.maximum(c_l1, gdf_in[n_base : n_base + m1 * alpha])
                l2_id, m2 = _make_ext_id_map(c_l1, int(max_df))
                if gdf_in is not None and len(gdf_in) == n_base + m1 * alpha + m2 * alpha:
                    gdf_full = gdf_in
            elif gdf_in is not None:
                gdf_full = gdf_in[:n_base]
        elif is_int_gdf:
            gdf_full = np.ascontiguousarray(bm[:n_base], dtype=np.int64)

        n_tot = n_base + m1 * alpha + m2 * alpha
        if m1 > 0:
            ext_maps[tbl_i] = (l1_id, m1, l2_id, m2)

        if has_cpp_ext:
            ind = np.empty(n_tot + 1, dtype=np.int64)
            thr_buf = np.empty(n_tot, dtype=np.uint32)
            gdf_ptr = gdf_full.ctypes.data if (gdf_full is not None and len(gdf_full) == n_tot) else 0
            l1_ptr = l1_id.ctypes.data if m1 > 0 else 0
            l2_ptr = l2_id.ctypes.data if m2 > 0 else 0
            tot = int(_FAST_PREF_LIB.build_block_seed_csr_ext_cpp(
                int(n_targets), to_c.ctypes.data, ta_c.ctypes.data, t3_c.ctypes.data, m11_c.ctypes.data,
                int(tbl_i), int(w_m11), int(n_m11_keys), int(w_3di), int(n_3di_keys), int(stride), int(max_df), 0,
                ind.ctypes.data, 0, 0, gdf_ptr, thr_buf.ctypes.data,
                l1_ptr, int(m1), l2_ptr, int(m2),
            ))
            pt = np.empty(tot, dtype=np.uint32)
            pp = np.empty(tot, dtype=np.uint32)
            if tot > 0:
                _FAST_PREF_LIB.build_block_seed_csr_ext_cpp(
                    int(n_targets), to_c.ctypes.data, ta_c.ctypes.data, t3_c.ctypes.data, m11_c.ctypes.data,
                    int(tbl_i), int(w_m11), int(n_m11_keys), int(w_3di), int(n_3di_keys), int(stride), int(max_df), 1,
                    ind.ctypes.data, pt.ctypes.data, pp.ctypes.data,
                    gdf_ptr, thr_buf.ctypes.data,
                    l1_ptr, int(m1), l2_ptr, int(m2),
                )
        else:
            ind, pt, pp = _build_single_table_ext_numba(
                to_c, ta_c, t3_c, m11_c, int(tbl_i), int(w_m11), int(n_m11_keys),
                int(w_3di), int(n_3di_keys), int(stride), _M11_OFFS, _T3D_OFFS, int(max_df),
                gdf_full if (gdf_full is not None and len(gdf_full) == n_tot) else np.empty(0, dtype=np.int64),
                l1_id, int(m1), l2_id, int(m2),
            )
        if bm is not None and not is_int_gdf:
            if isinstance(bm, np.ndarray) and bm.any():
                lens = ind[1:] - ind[:-1]
                bm_pad = np.zeros(n_tot, dtype=bool); bm_pad[:len(bm)] = bm[:min(len(bm), n_tot)]; drop_k = np.nonzero(bm_pad & (lens > 0))[0]
                if len(drop_k) > 0:
                    keep_e = np.ones(len(pt), dtype=bool)
                    for dk in drop_k:
                        keep_e[int(ind[dk]) : int(ind[dk + 1])] = False
                    lens = lens.copy()
                    lens[drop_k] = 0
                    ind = np.empty(n_tot + 1, dtype=np.int64)
                    ind[0] = 0
                    np.cumsum(lens, out=ind[1:])
                    pt = np.ascontiguousarray(pt[keep_e], dtype=np.uint32)
                    pp = np.ascontiguousarray(pp[keep_e], dtype=np.uint32)
        out[f"{nm}_ind"] = ind
        out[f"{nm}_t"] = pt
        out[f"{nm}_p"] = pp
    if any(em is not None for em in ext_maps):
        out["ext_maps"] = tuple(ext_maps)
    return out


def _projected_csr(windows, q_gpu, t_gpu, plan, channels, q_stride, top_k_out, nb_only=False):
    """Drop whole posting lists with no consumer, not individual positions.

    The allocation is measured after counting. Over-sized joins still run
    on the original bounded whole-target intervals. Nothing here survives
    between calls: even unchanged query letters can have a new profile.
    """
    if _MARK_QUERY is None or _EMIT_IMAGE is None or q_stride not in (1, 3):
        return None
    _qp_g = q_gpu.get('q_3di_prof') if nb_only else None
    if nb_only and (_MARK_QUERY_PROF is None or _qp_g is None):
        return None
    wm, nm, w3, n3, _ = plan['parameters']
    dev = t_gpu['t_offsets'].device
    n = t_gpu['t_offsets'].numel()-1
    residues = t_gpu['t_aa'].numel()
    widths = plan.get('widths', (nm,)*4 + (n3,)*2)
    ext_plan = plan.get('ext_maps_gpu')
    nw = len(windows[0])
    marker_bytes = 4 * sum(2*((x+31)//32)+1 for x in widths)
    limit = plan['shard_bytes'] - marker_bytes - nw * (12 + 8 * top_k_out)
    _, _, base = _posting_layout(residues, n, (0,)*len(widths))
    if limit < base:
        return None
    xp = backend(dev)
    with xp.cuda.device(dev):
        meta = [to_device(np.ascontiguousarray(x, np.int32), dev) for x in windows]
        handles = [x.data_ptr() for x in (*meta, q_gpu['s_offsets'], q_gpu['q_aa'], q_gpu['q_3di'], plan['aa2m11'])]
        stream = xp.cuda.current_stream(dev).cuda_stream
        images = []
        for table, width in enumerate(widths):
            span = (width + 31) // 32
            words = xp.zeros(2*span+1, dtype=xp.int32, device=dev)
            images.append(words)
            if channels[int(table>=4)] and (not nb_only or table >= 4):
                excluded = plan['exclusions'][table].contiguous()
                if excluded.dtype != xp.bool or excluded.device != dev or excluded.numel() != width:
                    raise ValueError('Wrong exclusion map for query projection')
                em_t = ext_plan[table] if (ext_plan is not None and table < len(ext_plan)) else None
                has_em = (em_t is not None and int(em_t[1]) > 0)
                l1_p = int(em_t[0].data_ptr()) if has_em else 0
                m1_v = int(em_t[1]) if has_em else 0
                l2_p = int(em_t[2].data_ptr()) if (has_em and em_t[2] is not None and int(em_t[3]) > 0) else 0
                m2_v = int(em_t[3]) if has_em else 0
                if nb_only:
                    qbi_g = q_gpu.get('q_bias')
                    if has_em and _MARK_QUERY_PROF_EXT is not None:
                        rc = _MARK_QUERY_PROF_EXT(
                            nw, *handles, table, wm, nm, w3, n3, q_stride,
                            excluded.data_ptr(), words.data_ptr(), stream,
                            int(_qp_g.data_ptr()), int(qbi_g.data_ptr()) if qbi_g is not None else 0,
                            int(NB_DROP_KA_INT8), float(NB_MIN_INFO_NATS), 1,
                            l1_p, m1_v, l2_p, m2_v,
                        )
                    else:
                        rc = _MARK_QUERY_PROF(
                            nw, *handles, table, wm, nm, w3, n3, q_stride,
                            excluded.data_ptr(), words.data_ptr(), stream,
                            int(_qp_g.data_ptr()), int(qbi_g.data_ptr()) if qbi_g is not None else 0,
                            int(NB_DROP_KA_INT8), float(NB_MIN_INFO_NATS), 1,
                        )
                else:
                    if has_em and _MARK_QUERY_EXT is not None:
                        rc = _MARK_QUERY_EXT(
                            nw, *handles, table, wm, nm, w3, n3, q_stride,
                            excluded.data_ptr(), words.data_ptr(), stream,
                            l1_p, m1_v, l2_p, m2_v,
                        )
                    else:
                        rc = _MARK_QUERY(nw, *handles, table, wm, nm, w3, n3, q_stride,
                                         excluded.data_ptr(), words.data_ptr(), stream)
                if rc:
                    raise RuntimeError(f'CUDA query image failed with error {rc}')
                words[span:].cumsum_(dim=0)
        csr = build_block_seed_csr_cuda(t_gpu, limit, plan['stride'], plan['parameters'],
                                        ban_masks=plan.get('global_df'), _channels=channels, _images=images)
        if csr is None:
            return None
        # Use only the existing posting workspace for extra concurrent lanes.
        csr['parallel_bytes'] = limit - csr['ranked_bytes']
        return csr


def _posting_runs(target, plan, windows, top_k):
    """Prove a smaller representation can cover the entire posting interval."""
    if _RUN_HEADS is None or _RUN_COPY is None or _RUN_EXPAND is None:
        return None
    offsets = target['t_offsets']
    n = offsets.numel() - 1
    dev = offsets.device
    room = plan['shard_bytes']
    i8 = offsets.element_size()
    xp = backend(dev)
    if not (1 < n < 2**31 and 0 < windows < 2**31 and 0 < top_k < 2**31
            and offsets.dtype == xp.int64 and offsets.ndim == 1 and offsets.is_contiguous()
            and (n+1)*(1 + 5*i8) <= room):
        return None
    keys = ['t_aa', 't_3di']
    if target['t_bias'] is not None and target['t_bias'].numel():
        keys.append('t_bias')
    length = target['t_aa'].numel()
    if not length or any(x.dtype != xp.uint8 or x.device != dev or x.ndim != 1
                         or not x.is_contiguous() or x.numel() != length for x in (target[k] for k in keys)):
        return None
    def data(columns):
        return tuple(columns[k].data_ptr() if k in keys else 0 for k in ('t_aa', 't_3di', 't_bias'))
    stream = xp.cuda.current_stream(dev).cuda_stream
    flags = xp.empty(n+1, device=dev, dtype=xp.uint8)
    src = data(target)
    rc = _RUN_HEADS(n, offsets.data_ptr(), *src, flags.data_ptr(), stream)
    if rc:
        raise RuntimeError(f'CUDA posting comparison failed with error {rc}')
    if xp.cuda is driver:
        heads, compact = xp.posting_offsets(offsets, flags)
        if heads is None:
            return None
        rows = len(heads) - 1
        residues = int(compact[-1].item())
    else:
        heads = flags.nonzero().reshape(-1)
        rows = heads.numel() - 1
        if rows == n:
            return None
        compact = xp.empty_like(heads)
        compact[0] = 0
        compact[1:] = (offsets[heads[:-1]+1] - offsets[heads[:-1]]).cumsum(0)
        residues = int(compact[-1])
    del flags
    wm, nm, w3, n3, _ = plan['parameters']
    widths = (nm,)*4 + (n3,)*2
    required = _posting_layout(residues, rows, widths)[2] + 4 * residues * len(widths)
    marks = 4 * sum(2*((x+31)//32)+1 for x in widths)
    available = room - 2*i8*(rows+1) - len(keys)*residues - windows*8*top_k
    if required + marks + windows*(12 + 8*top_k) > available:
        return None
    sub = dict(t_offsets=compact, t_bias=None)
    for k in keys:
        sub[k] = xp.empty(residues, dtype=xp.uint8, device=dev)
    rc = _RUN_COPY(rows, heads.data_ptr(), offsets.data_ptr(), *src,
                   compact.data_ptr(), *data(sub), stream)
    if rc:
        raise RuntimeError(f'CUDA posting gather failed with error {rc}')
    return sub, heads, dict(plan, shard_bytes=available)


def _projected_search(windows, query, target, plan, rvq_cb, b62, m3di, top_k, max_df,
                      min_u_score, use_aa, use_3di, q_stride, on_device, nb_only=False):
    count = len(windows[0])
    xp = backend(target['t_offsets'].device)
    with xp.cuda.device(target['t_offsets'].device):
        runs = _posting_runs(target, plan, count, top_k)
        if runs is not None:
            target, heads, plan = runs
        csr = _projected_csr(windows, query, target, plan, (use_aa, use_3di), q_stride, top_k, nb_only=nb_only)
        if csr is None:
            return None
        wm, nm, w3, n3, _ = plan['parameters']
        n = target['t_offsets'].numel()-1
        width = min(n, top_k) if runs is not None else top_k
        result = prefilter_unified_cuda(
            *windows, query, target, csr, rvq_cb, b62, m3di, n, width, max_df, min_u_score,
            use_aa, use_3di, wm, nm, w3, n3, q_stride, keep_ids_on_device=on_device,
            _return_tensors=runs is not None, nb_only=nb_only,
        )
        if runs is None:
            return result
        ids, scores = result
        out = xp.full((count, top_k), -1, dtype=ids.dtype, device=ids.device)
        values = xp.zeros_like(out, dtype=scores.dtype)
        rc = _RUN_EXPAND(count, width, top_k, heads.data_ptr(), ids.data_ptr(), scores.data_ptr(),
                         out.data_ptr(), values.data_ptr(), xp.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f'CUDA posting expansion failed with error {rc}')
        return out if on_device else (to_host(out), to_host(values))


def _prefilter_shards(
    win_q_idx, win_q_off, win_q_len, q_gpu, t_gpu, plan, rvq_cb, b62, m3di,
    top_k_out, max_df, min_u_score, use_aa, use_3di, q_stride, on_device, nb_only=False,
):
    """Use the same total order on disjoint whole-target intervals."""
    wm, nm, w3, n3, _ = plan['parameters']
    device = t_gpu['t_offsets'].device
    n_windows = len(win_q_idx)
    xp = backend(device)
    if xp.cuda.mem_get_info(device)[0] < plan['shard_bytes']:
        xp.cuda.empty_cache()
        if xp.cuda.mem_get_info(device)[0] < plan['shard_bytes']:
            raise xp.cuda.OutOfMemoryError('No room for a target posting tile')
    try:
        result = _projected_search(
            (win_q_idx, win_q_off, win_q_len), q_gpu, t_gpu, plan, rvq_cb, b62, m3di,
            top_k_out, max_df, min_u_score, use_aa, use_3di, q_stride, on_device, nb_only=nb_only,
        )
        if result is not None:
            return result
    except xp.cuda.OutOfMemoryError:
        xp.cuda.empty_cache()
    rows = max(1, _get_cuda_l2_sm(device.index)[0] // (5 * 8 * top_k_out))
    merged = None if xp.cuda is driver else xp.empty((n_windows, top_k_out), dtype=xp.int64, device=device)
    for lo, hi, start, end in plan['shards']:
        room = xp.cuda.mem_get_info(device)[0]
        if room < plan['shard_bytes']:
            xp.cuda.empty_cache()
            room = xp.cuda.mem_get_info(device)[0]
        if room < plan['shard_bytes']:
            raise xp.cuda.OutOfMemoryError('No room for a target posting tile')
        chunk = {'t_offsets': t_gpu['t_offsets'][lo:hi + 1] - start}
        for key in ('t_aa', 't_3di', 't_bias'):
            chunk[key] = None if t_gpu[key] is None else t_gpu[key][start:end]
        csr = build_block_seed_csr_cuda(
            chunk, plan['shard_bytes'] - 8 * (hi-lo + 1), plan['stride'],
            plan['parameters'], plan.get('global_df'), _channels=(use_aa, use_3di),
            _exclusions=plan['exclusions'],
        )
        if csr is None:
            raise xp.cuda.OutOfMemoryError('Cannot allocate target posting tile')
        ids, scores = prefilter_unified_cuda(
            win_q_idx, win_q_off, win_q_len, q_gpu, chunk, csr, rvq_cb, b62, m3di,
            hi-lo, top_k_out, max_df, min_u_score, use_aa, use_3di, wm, nm, w3, n3,
            q_stride, _return_tensors=True, nb_only=nb_only,
        )
        del csr, chunk
        if xp.cuda is driver:
            merged = xp.merge_postings(merged, ids, scores, lo)
            del ids, scores
            continue
        for begin in range(0, n_windows, rows):
            sl = slice(begin, begin + rows)
            keys = scores[sl].view(xp.int32).long().bitwise_left_shift_(32)
            keys.bitwise_or_((~(ids[sl] + lo)).long().bitwise_and_(0xffffffff))
            keys.masked_fill_(ids[sl] < 0, 0)
            if lo:
                keys = xp.topk(xp.cat((merged[sl], keys), dim=1), top_k_out, dim=1).values
            merged[sl] = keys
            del keys
        del ids, scores
    if xp.cuda is driver:
        return xp.read_postings(merged, on_device)
    if on_device:
        return merged.int().bitwise_not_()
    ids = np.empty((n_windows, top_k_out), np.int32)
    scores = np.empty((n_windows, top_k_out), np.float32)
    for begin in range(0, n_windows, rows):
        sl = slice(begin, begin + rows)
        ids[sl] = to_host(merged[sl].int().bitwise_not_())
        scores[sl] = to_host((merged[sl] >> 32).int().view(xp.float32))
    return ids, scores


def prefilter_unified_cuda(
    win_q_idx, win_q_off, win_q_len,
    q_gpu: dict, t_gpu: dict, csr_gpu: dict,
    rvq_cb, b62, m3di,
    n_targets: int, top_k_out: int, max_df: int, min_u_score: float,
    use_aa: bool, use_3di: bool,
    w_m11: int = 6, n_m11_keys: int = N_M11_6, w_3di: int = 5, n_3di_keys: int = N_3DI_5,
    q_stride: int = 3,
    *,
    keep_ids_on_device: bool = False,
    _return_tensors: bool = False,
    nb_only: bool = False,
):
    """Multi-CTA L2-resident packed-target GPU prefilter (exact parity with C++ & Numba, multi-GPU safe!)."""
    W = len(win_q_idx)
    if W == 0 or n_targets <= 0 or top_k_out <= 0:
        return np.full((W, max(0, top_k_out)), -1, dtype=np.int32), np.zeros((W, max(0, top_k_out)), dtype=np.float32)

    dev = q_gpu["q_aa"].device
    xp = backend(dev)
    if 'shards' in csr_gpu:
        if (w_m11, n_m11_keys, w_3di, n_3di_keys, max_df) != csr_gpu['parameters']:
            raise ValueError('Posting tiles must use their global word parameters and frequency limit')
        if n_targets + 1 != t_gpu['t_offsets'].numel():
            raise ValueError('Posting tiles must cover the target block')
        xp.cuda.empty_cache()
        result = _prefilter_shards(
            win_q_idx, win_q_off, win_q_len, q_gpu, t_gpu, csr_gpu, rvq_cb, b62, m3di,
            top_k_out, max_df, min_u_score, use_aa, use_3di, q_stride, keep_ids_on_device, nb_only=nb_only,
        )
        xp.cuda.empty_cache()
        return result
    dev_idx = dev.index if dev.index is not None else xp.cuda.current_device()
    xp.cuda.set_device(dev_idx)
    _ensure_cuda_tables(rvq_cb, b62, m3di, device=dev)
    l2_bytes, sm_count = _get_cuda_l2_sm(dev_idx)

    has_tb = bool(t_gpu['t_bias'] is not None and t_gpu['t_bias'].numel() > 0)
    n_aa = int(t_gpu['t_aa'].numel())
    xp.cuda.empty_cache()
    packets = n_aa < (1 << 32) and hasattr(_CUDA_LIB, 'parallax_cuda_pack_target_packets')
    pack_key = 't_packets' if packets else 't_pack_u32'
    words = 4 * ((n_aa + 6) // 7) if packets else n_aa
    target = csr_gpu.get(pack_key)
    if target is None or target.numel() != words:
        target = xp.empty(words, dtype=xp.int32, device=dev)
        args = (n_aa, t_gpu['t_aa'].data_ptr(), t_gpu['t_3di'].data_ptr(),
                t_gpu['t_bias'].data_ptr() if has_tb else 0, target.data_ptr())
        if packets:
            rc = _CUDA_LIB.parallax_cuda_pack_target_packets(*args, xp.cuda.current_stream(dev).cuda_stream)
        elif hasattr(_CUDA_LIB, 'parallax_cuda_pack_target_u32_stream'):
            rc = _CUDA_LIB.parallax_cuda_pack_target_u32_stream(*args, xp.cuda.current_stream(dev).cuda_stream)
        else:
            rc = _default_stream_only(_CUDA_LIB.parallax_cuda_pack_target_u32, dev)(*args)
        if rc:
            raise RuntimeError(f'CUDA target packing failed with error {rc}')
        csr_gpu[pack_key] = target
    target_format = int(has_tb) | (2 if packets else 0) | (4 if "ranked_bytes" in csr_gpu else 0)
    wl_np = np.ascontiguousarray(win_q_len, dtype=np.int32)
    wq_t = to_device(np.ascontiguousarray(win_q_idx, dtype=np.int32), dev, non_blocking=True)
    wo_t = to_device(np.ascontiguousarray(win_q_off, dtype=np.int32), dev, non_blocking=True)
    wl_t = to_device(wl_np, dev, non_blocking=True)

    free_b, _ = xp.cuda.mem_get_info(dev_idx)
    per_win_b = max(1, int(n_targets) * 12)
    # Group consecutive windows to share reads of the same posting ranks.
    # The working set of a resident wave is the corresponding fraction
    # of the packed target stream, not one whole stream per window.
    cache = max(1, int(l2_bytes * 0.45))
    ranks = 1 << 8  # one unsigned byte in SeedTask
    resident = sm_count * 4
    packet_bytes = words * target.element_size()
    wave = (packet_bytes * resident + cache * ranks - 1) // (cache * ranks)
    s_win_l2 = max(1, cache // per_win_b)
    max_fin = _FINAL
    max_q_len = int(wl_np.max()) if W > 0 else 1
    cert = getattr(_CUDA_LIB, 'parallax_cuda_cert_span', None)
    nbytes = int(cert(max_q_len)) if (nb_only and cert and packets and 'pages' in csr_gpu and use_3di and q_gpu.get('q_3di_prof') is not None) else 0
    # Size task buffer generously (max_q_len * 96) so multi-domain proteins never trigger full-batch rc<0 replay!
    max_tpw = max(_TASKS, max_q_len * 96)
    task_b_per_win = max_tpw * 16 + max_fin * 8 + 4 * 1024 * 1024
    # Allow another target-sized array for score replay, in the same
    # quarter-of-free-memory budget as the other transient arrays.
    s_win_mem = max(1, (free_b // 4) // (2 * per_win_b + task_b_per_win))
    s_win = max(1, min(W, 64, max(s_win_l2, wave), s_win_mem))
    if 'parallel_bytes' in csr_gpu:
        n_extra = csr_gpu['parallel_bytes'] // (2 * per_win_b + task_b_per_win)
        s_win = min(s_win, 1 + n_extra)
    g_ctas = ranks
    g_tk = max(1, min(sm_count * 2, (int(n_targets) + 4095) // 4096))
    b1_scr = xp.zeros((s_win, n_targets), dtype=xp.int64, device=dev)
    b2_scr = xp.zeros((s_win, n_targets), dtype=xp.int32, device=dev)
    ntasks_g = xp.empty(s_win, dtype=xp.int32, device=dev)
    cursors_g = xp.empty(s_win * 2, dtype=xp.int32, device=dev)
    ghist_g = xp.empty((s_win, 256), dtype=xp.int32, device=dev)
    gnfin_g = xp.empty(s_win, dtype=xp.int32, device=dev)
    gft_g = xp.empty((s_win, max_fin), dtype=xp.int32, device=dev)
    gfs_g = xp.empty((s_win, max_fin), dtype=xp.float32, device=dev)
    ovf_g = xp.zeros(1, dtype=xp.int32, device=dev)
    cand_t_g = xp.empty((W, top_k_out), dtype=xp.int32, device=dev)
    cand_s_g = xp.empty((W, top_k_out), dtype=xp.float32, device=dev)

    _stream_cur = xp.cuda.current_stream(dev).cuda_stream
    while True:
        tasks_g = xp.empty((s_win, max_tpw, 2), dtype=xp.int64, device=dev)
        is_paged = "pages" in csr_gpu
        replay = None
        cached = getattr(_CUDA_LIB, "parallax_cuda_prefilter_cache", None)
        if nbytes:
            tiles = 0
            try:
                replay = xp.empty(s_win*(nbytes + 16*max_tpw) + 16*((n_aa+7)//8+4), dtype=xp.uint8, device=dev)
                target_format |= 8
                tiles = nbytes
            except xp.cuda.OutOfMemoryError:
                target_format &= ~8
        if is_paged and cached is not None and not nb_only:
            allowance = max(per_win_b, int(l2_bytes) // s_win)
            tiles = min(max_tpw, allowance // (4 * 128))
            if tiles > 0:
                try:
                    replay = xp.empty((s_win, tiles, 128), device=dev, dtype=xp.float32)
                except xp.cuda.OutOfMemoryError:
                    replay = None
        run_prefilter = (
            _CUDA_LIB.parallax_cuda_prefilter_paged if is_paged else
            _default_stream_only(_CUDA_LIB.parallax_cuda_prefilter_unified, dev)
        )
        page_args = (csr_gpu["pages"].data_ptr(), csr_gpu["page_bits"], _stream_cur) if is_paged else ()
        _qp_g = q_gpu.get('q_3di_prof') if use_3di else None
        if nb_only and (not is_paged or _qp_g is None or not hasattr(_CUDA_LIB, 'parallax_cuda_prefilter_prof')):
            raise RuntimeError("nb_only CUDA prefilter requires paged CSR and q_3di_prof")
        _em_g = csr_gpu.get("ext_maps_gpu")
        _has_em_g = bool(_em_g and any(em is not None and int(em[1]) > 0 for em in _em_g))
        _gpu_ext_refs = None
        if is_paged and (_has_em_g or _qp_g is not None) and hasattr(_CUDA_LIB, 'parallax_cuda_prefilter_prof_ext'):
            run_prefilter = _CUDA_LIB.parallax_cuda_prefilter_prof_ext
            _md = int(NB_DROP_KA_INT8) if (nb_only and _qp_g is not None) else 0
            if _has_em_g:
                l1_p = (ctypes.c_void_p * 6)()
                l2_p = (ctypes.c_void_p * 6)()
                m1_a = (ctypes.c_int32 * 6)()
                m2_a = (ctypes.c_int32 * 6)()
                for _ti in range(6):
                    _em_t = _em_g[_ti]
                    if _em_t is not None and int(_em_t[1]) > 0:
                        l1_p[_ti] = int(_em_t[0].data_ptr())
                        m1_a[_ti] = int(_em_t[1])
                        if _em_t[2] is not None and int(_em_t[3]) > 0:
                            l2_p[_ti] = int(_em_t[2].data_ptr())
                            m2_a[_ti] = int(_em_t[3])
                _gpu_ext_refs = (l1_p, m1_a, l2_p, m2_a)
                _e_args = (ctypes.addressof(l1_p), ctypes.addressof(m1_a), ctypes.addressof(l2_p), ctypes.addressof(m2_a))
            else:
                _e_args = (0, 0, 0, 0)
            page_args += (
                replay.data_ptr() if replay is not None else 0, tiles if replay is not None else 0,
                int(_qp_g.data_ptr()) if _qp_g is not None else 0, _md, float(NB_MIN_INFO_NATS), 1 if nb_only else 0,
                *_e_args,
            )
        elif is_paged and _qp_g is not None and hasattr(_CUDA_LIB, 'parallax_cuda_prefilter_prof'):
            run_prefilter = _CUDA_LIB.parallax_cuda_prefilter_prof
            _md = int(NB_DROP_KA_INT8) if nb_only else 0
            page_args += (replay.data_ptr() if replay is not None else 0, tiles if replay is not None else 0, int(_qp_g.data_ptr()), _md, float(NB_MIN_INFO_NATS), 1 if nb_only else 0)
        elif replay is not None:
            run_prefilter = cached
            page_args += (replay.data_ptr(), tiles)
        rc = run_prefilter(
            int(W), wq_t.data_ptr(), wo_t.data_ptr(), wl_t.data_ptr(),
            q_gpu["s_offsets"].data_ptr(), q_gpu["q_aa"].data_ptr(), q_gpu["q_3di"].data_ptr(),
            q_gpu["q_alpha"].data_ptr(), q_gpu["q_bias"].data_ptr(),
            t_gpu["t_offsets"].data_ptr(), target.data_ptr(), target_format,
            csr_gpu["aa2m11"].data_ptr(),
            csr_gpu["m6_ind"].data_ptr(), csr_gpu["m6_t"].data_ptr(), csr_gpu["m6_p"].data_ptr(),
            csr_gpu["m6s_ind"].data_ptr(), csr_gpu["m6s_t"].data_ptr(), csr_gpu["m6s_p"].data_ptr(),
            csr_gpu["m6a_ind"].data_ptr(), csr_gpu["m6a_t"].data_ptr(), csr_gpu["m6a_p"].data_ptr(),
            csr_gpu["m6b_ind"].data_ptr(), csr_gpu["m6b_t"].data_ptr(), csr_gpu["m6b_p"].data_ptr(),
            csr_gpu["d5_ind"].data_ptr(), csr_gpu["d5_t"].data_ptr(), csr_gpu["d5_p"].data_ptr(),
            csr_gpu["d5s_ind"].data_ptr(), csr_gpu["d5s_t"].data_ptr(), csr_gpu["d5s_p"].data_ptr(),
            int(n_targets), int(top_k_out), int(max_df), float(min_u_score),
            1 if use_aa else 0, 1 if use_3di else 0,
            int(w_m11), int(n_m11_keys), int(w_3di), int(n_3di_keys), int(q_stride),
            int(s_win), int(g_ctas), int(g_tk), int(max_tpw), int(max_fin),
            tasks_g.data_ptr(), ntasks_g.data_ptr(), cursors_g.data_ptr(),
            ghist_g.data_ptr(), gnfin_g.data_ptr(), gft_g.data_ptr(), gfs_g.data_ptr(), ovf_g.data_ptr(),
            b1_scr.data_ptr(), b2_scr.data_ptr(), cand_t_g.data_ptr(), cand_s_g.data_ptr(), *page_args,
        )
        if rc < 0:
            # Lossless task-buffer resize on overflow (e.g., ultra-long blastp query)
            max_tpw = max(max_tpw * 2, (-rc) + 4096)
            b1_scr.zero_(); b2_scr.zero_()
            del tasks_g, replay
            continue
        if rc != 0:
            raise RuntimeError(f"CUDA unified prefilter kernel launch failed with error {rc}")
        break
    if _return_tensors:
        return cand_t_g, cand_s_g
    if keep_ids_on_device:
        return cand_t_g
    return to_host(cand_t_g), to_host(cand_s_g)

def _pack_ext_c_args(ext_maps):
    """Pack optional 6-table ext_maps into ctypes pointer/count arrays (retaining numpy refs)."""
    if not ext_maps or not any(em is not None and int(em[1]) > 0 for em in ext_maps):
        return None
    l1_ptrs = (ctypes.c_void_p * 6)()
    l2_ptrs = (ctypes.c_void_p * 6)()
    m1_arr = (ctypes.c_int32 * 6)()
    m2_arr = (ctypes.c_int32 * 6)()
    keep = []
    for t in range(6):
        em = ext_maps[t] if t < len(ext_maps) else None
        if em is not None and int(em[1]) > 0:
            a1 = np.ascontiguousarray(em[0], dtype=np.int32)
            keep.append(a1)
            l1_ptrs[t] = a1.ctypes.data
            m1_arr[t] = int(em[1])
            if em[2] is not None and int(em[3]) > 0:
                a2 = np.ascontiguousarray(em[2], dtype=np.int32)
                keep.append(a2)
                l2_ptrs[t] = a2.ctypes.data
                m2_arr[t] = int(em[3])
    return l1_ptrs, m1_arr, l2_ptrs, m2_arr, keep


def prefilter_unified_fast(
    win_q_idx, win_q_off, win_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di, aa2m11,
    m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, m6a_ind, m6a_t, m6a_p, m6b_ind, m6b_t, m6b_p,
    d5_ind, d5_t, d5_p, d5s_ind, d5s_t, d5s_p,
    n_targets, top_k_out, max_df, min_u_score, use_aa, use_3di,
    w_m11: int = 6, n_m11_keys: int = N_M11_6, w_3di: int = 5, n_3di_keys: int = N_3DI_5,
    q_stride: int = 3,
    *,
    q_3di_prof_flat=None,
    nb_only: bool = False,
    ext_maps=None,
):
    """Unified CPU prefilter: C++ parallel backend when compiled, Numba fallback otherwise."""
    W = len(win_q_idx)
    if W == 0 or n_targets <= 0:
        return np.full((W, top_k_out), -1, dtype=np.int32), np.zeros((W, top_k_out), dtype=np.float32)

    m6_p_u32 = np.ascontiguousarray(m6_p, dtype=np.uint32)
    m6s_p_u32 = np.ascontiguousarray(m6s_p, dtype=np.uint32)
    m6a_p_u32 = np.ascontiguousarray(m6a_p, dtype=np.uint32)
    m6b_p_u32 = np.ascontiguousarray(m6b_p, dtype=np.uint32)
    d5_p_u32 = np.ascontiguousarray(d5_p, dtype=np.uint32)
    d5s_p_u32 = np.ascontiguousarray(d5s_p, dtype=np.uint32)

    if _FAST_PREF_LIB is not None:
        wq = np.ascontiguousarray(win_q_idx, dtype=np.int32)
        wo = np.ascontiguousarray(win_q_off, dtype=np.int32)
        wl = np.ascontiguousarray(win_q_len, dtype=np.int32)
        cand_t = np.full((W, top_k_out), -1, dtype=np.int32)
        cand_s = np.zeros((W, top_k_out), dtype=np.float32)
        tb_ptr = t_bias_flat.ctypes.data if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else 0
        packed_ext = _pack_ext_c_args(ext_maps)
        if hasattr(_FAST_PREF_LIB, 'prefilter_unified_prof_ext_cpp') and (packed_ext is not None or (use_3di and q_3di_prof_flat is not None)):
            if nb_only and (not use_3di or q_3di_prof_flat is None):
                return cand_t, cand_s
            qp_c = np.ascontiguousarray(q_3di_prof_flat, dtype=np.int8) if (use_3di and q_3di_prof_flat is not None) else None
            e_l1, e_m1, e_l2, e_m2 = (
                (ctypes.addressof(packed_ext[0]), ctypes.addressof(packed_ext[1]),
                 ctypes.addressof(packed_ext[2]), ctypes.addressof(packed_ext[3]))
                if packed_ext is not None else (0, 0, 0, 0)
            )
            _FAST_PREF_LIB.prefilter_unified_prof_ext_cpp(
                int(W), wq.ctypes.data, wo.ctypes.data, wl.ctypes.data,
                q_offsets.ctypes.data, q_aa_flat.ctypes.data, q_3di_flat.ctypes.data,
                q_alpha_flat.ctypes.data, q_bias_flat.ctypes.data,
                t_offsets.ctypes.data, t_aa_flat.ctypes.data, t_3di_flat.ctypes.data, tb_ptr,
                b62.ctypes.data, m3di.ctypes.data, aa2m11.ctypes.data,
                m6_ind.ctypes.data, m6_t.ctypes.data, m6_p_u32.ctypes.data,
                m6s_ind.ctypes.data, m6s_t.ctypes.data, m6s_p_u32.ctypes.data,
                m6a_ind.ctypes.data, m6a_t.ctypes.data, m6a_p_u32.ctypes.data,
                m6b_ind.ctypes.data, m6b_t.ctypes.data, m6b_p_u32.ctypes.data,
                d5_ind.ctypes.data, d5_t.ctypes.data, d5_p_u32.ctypes.data,
                d5s_ind.ctypes.data, d5s_t.ctypes.data, d5s_p_u32.ctypes.data,
                int(n_targets), int(top_k_out), int(max_df), float(min_u_score),
                1 if use_aa else 0, 1 if use_3di else 0,
                int(w_m11), int(n_m11_keys), int(w_3di), int(n_3di_keys), int(q_stride),
                cand_t.ctypes.data, cand_s.ctypes.data,
                qp_c.ctypes.data if qp_c is not None else 0,
                int(NB_DROP_KA_INT8) if nb_only else 0, float(NB_MIN_INFO_NATS), 1 if nb_only else 0,
                e_l1, e_m1, e_l2, e_m2,
            )
            return cand_t, cand_s
        if nb_only:
            return cand_t, cand_s
        _FAST_PREF_LIB.prefilter_unified_cpp(
            int(W), wq.ctypes.data, wo.ctypes.data, wl.ctypes.data,
            q_offsets.ctypes.data, q_aa_flat.ctypes.data, q_3di_flat.ctypes.data,
            q_alpha_flat.ctypes.data, q_bias_flat.ctypes.data,
            t_offsets.ctypes.data, t_aa_flat.ctypes.data, t_3di_flat.ctypes.data, tb_ptr,
            b62.ctypes.data, m3di.ctypes.data, aa2m11.ctypes.data,
            m6_ind.ctypes.data, m6_t.ctypes.data, m6_p_u32.ctypes.data,
            m6s_ind.ctypes.data, m6s_t.ctypes.data, m6s_p_u32.ctypes.data,
            m6a_ind.ctypes.data, m6a_t.ctypes.data, m6a_p_u32.ctypes.data,
            m6b_ind.ctypes.data, m6b_t.ctypes.data, m6b_p_u32.ctypes.data,
            d5_ind.ctypes.data, d5_t.ctypes.data, d5_p_u32.ctypes.data,
            d5s_ind.ctypes.data, d5s_t.ctypes.data, d5s_p_u32.ctypes.data,
            int(n_targets), int(top_k_out), int(max_df), float(min_u_score),
            1 if use_aa else 0, 1 if use_3di else 0,
            int(w_m11), int(n_m11_keys), int(w_3di), int(n_3di_keys), int(q_stride),
            cand_t.ctypes.data, cand_s.ctypes.data,
        )
        return cand_t, cand_s
    if nb_only:
        return np.full((W, top_k_out), -1, dtype=np.int32), np.zeros((W, top_k_out), dtype=np.float32)
    tb_arr = t_bias_flat if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else np.empty(0, dtype=np.uint8)
    return prefilter_unified_numba(
        win_q_idx, win_q_off, win_q_len,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, tb_arr, b62, m3di, aa2m11,
        m6_ind, m6_t, m6_p_u32, m6s_ind, m6s_t, m6s_p_u32, m6a_ind, m6a_t, m6a_p_u32, m6b_ind, m6b_t, m6b_p_u32,
        d5_ind, d5_t, d5_p_u32, d5s_ind, d5s_t, d5s_p_u32,
        int(n_targets), int(top_k_out), int(max_df), float(min_u_score), bool(use_aa), bool(use_3di),
        int(w_m11), int(n_m11_keys), int(w_3di), int(n_3di_keys), int(q_stride), _M11_OFFS, _T3D_OFFS,
        ext_maps=ext_maps,
    )


def count_block_seed_df(
    t_offsets: np.ndarray, t_aa: np.ndarray, t_3di: np.ndarray,
    seed_params: tuple[int, int, int, int, int],
    t_gpu: dict | None = None,
) -> tuple[np.ndarray, ...]:
    """Count exact per-key posting lengths across all 6 seed tables for a single block (for global max_df parity)."""
    wm, nm, w3, n3, _ = seed_params
    nkeys = (nm,) * 4 + (n3,) * 2
    if t_gpu is not None and _HAS_CUDA_PREF:
        offsets = t_gpu["t_offsets"]
        n_targets = offsets.numel() - 1
        n_aa = t_gpu["t_aa"].numel()
        if n_targets >= 0 and n_aa < (1 << 31) and n_targets < (1 << 31):
            dev = offsets.device
            xp = backend(dev)
            with xp.cuda.device(dev):
                stream = xp.cuda.current_stream(dev).cuda_stream
                aa2m11 = to_device(np.ascontiguousarray(AA_TO_M11, dtype=np.uint8), dev)
                page_bits = min(31, (((1 << 32) - n_aa) // max(1, n_targets)).bit_length() - 1)
                n_pages = n_targets + (n_aa >> page_bits)
                pages = xp.empty((n_pages, 4), dtype=xp.int32, device=dev)
                scratch = xp.empty(max(nkeys), dtype=xp.int32, device=dev)
                out_c = []
                for tbl in range(6):
                    cur = scratch[:nkeys[tbl]].zero_()
                    rc = _CUDA_LIB.parallax_cuda_build_seed_table_paged(
                        n_targets, offsets.data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
                        aa2m11.data_ptr(), tbl, wm, nm, w3, n3, 1, cur.data_ptr(), 0, 0, pages.data_ptr(), page_bits, stream,
                    )
                    if rc:
                        raise RuntimeError(f"CUDA count_block_seed_df failed with error {rc}")
                    out_c.append(to_host(cur).astype(np.int64))
                return tuple(out_c)
    # CPU fallback using build_block_seed_csr with max_df=0 (no per-block drop!)
    csr0 = build_block_seed_csr(t_offsets, t_aa, t_3di, seed_params=(wm, nm, w3, n3, 0))
    return tuple((csr0[f"{nm_t}_ind"][1:] - csr0[f"{nm_t}_ind"][:-1]).astype(np.int64) for nm_t in ("m6", "m6s", "m6a", "m6b", "d5", "d5s"))


def count_ext_block_seed_level(
    t_offsets: np.ndarray, t_aa: np.ndarray, t_3di: np.ndarray,
    seed_params: tuple[int, int, int, int, int],
    tbl: int, l1_id: np.ndarray, m1: int, l2_id: np.ndarray, m2: int, level: int,
    t_gpu: dict | None = None, stride: int = 1,
) -> np.ndarray:
    """Count exact Level-1 (w+1) or Level-2 (w+2) extended-seed frequencies for one block & table."""
    wm, nm, w3, n3, _ = seed_params
    alpha = 12 if tbl < 4 else 21
    out_n = (m1 * alpha) if level == 1 else (m2 * alpha)
    if out_n <= 0 or m1 <= 0:
        return np.zeros(0, dtype=np.int64)
    if t_gpu is not None and _CUDA_COUNT_EXT is not None:
        offsets = t_gpu["t_offsets"]
        n_targets = offsets.numel() - 1
        n_aa = t_gpu["t_aa"].numel()
        if n_targets > 0 and n_aa < (1 << 31) and n_targets < (1 << 31):
            dev = offsets.device
            xp = backend(dev)
            with xp.cuda.device(dev):
                stream = xp.cuda.current_stream(dev).cuda_stream
                aa2m11 = to_device(np.ascontiguousarray(AA_TO_M11, dtype=np.uint8), dev)
                l1_d = to_device(np.ascontiguousarray(l1_id, dtype=np.int32), dev)
                l2_d = to_device(np.ascontiguousarray(l2_id, dtype=np.int32), dev) if (m2 > 0 and l2_id is not None and len(l2_id) > 0) else None
                out_d = xp.zeros(out_n, dtype=xp.int32, device=dev)
                rc = _CUDA_COUNT_EXT(
                    n_targets, offsets.data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
                    aa2m11.data_ptr(), int(tbl), int(wm), int(nm), int(w3), int(n3), max(1, int(stride)),
                    l1_d.data_ptr(), int(m1), l2_d.data_ptr() if l2_d is not None else 0, int(m2),
                    int(level), out_d.data_ptr(), stream,
                )
                if rc:
                    raise RuntimeError(f"CUDA count_ext_seed_level failed with error {rc}")
                return to_host(out_d).astype(np.int64)
    to_c = np.ascontiguousarray(t_offsets, dtype=np.int64)
    ta_c = np.ascontiguousarray(t_aa, dtype=np.uint8)
    t3_c = np.ascontiguousarray(t_3di, dtype=np.uint8)
    m11_c = np.ascontiguousarray(AA_TO_M11, dtype=np.uint8)
    l1_c = np.ascontiguousarray(l1_id, dtype=np.int32)
    l2_c = np.ascontiguousarray(l2_id, dtype=np.int32) if (m2 > 0 and l2_id is not None and len(l2_id) > 0) else _EMPTY_I32
    if _FAST_PREF_LIB is not None and hasattr(_FAST_PREF_LIB, "count_ext_seed_level_cpp"):
        out_c = np.zeros(out_n, dtype=np.int64)
        _FAST_PREF_LIB.count_ext_seed_level_cpp(
            int(len(to_c) - 1), to_c.ctypes.data, ta_c.ctypes.data, t3_c.ctypes.data, m11_c.ctypes.data,
            int(tbl), int(wm), int(nm), int(w3), int(n3), max(1, int(stride)),
            l1_c.ctypes.data, int(m1), l2_c.ctypes.data if m2 > 0 else 0, int(m2), int(level), out_c.ctypes.data,
        )
        return out_c
    return _count_ext_seed_level_nb(
        to_c, ta_c, t3_c, m11_c, int(tbl), int(wm), int(nm), int(w3), int(n3), max(1, int(stride)),
        _M11_OFFS, _T3D_OFFS, l1_c, int(m1), l2_c, int(m2), int(level),
    )


def count_global_seed_df_blocks(
    blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    seed_params: tuple[int, int, int, int, int],
) -> tuple:
    """Compute exact global multi-level (base + w+1 + w+2) seed DF maps across split blocks (1b == Nb == shufNb)."""
    wm, nm, w3, n3, max_df = seed_params
    tot_base = None
    for bo, ba, b3 in blocks:
        c_b = count_block_seed_df(bo, ba, b3, seed_params, t_gpu=None)
        if tot_base is None:
            tot_base = [c.copy() for c in c_b]
        else:
            for ti in range(6):
                tot_base[ti] += c_b[ti]
    if tot_base is None:
        return tuple(np.zeros(nm if i < 4 else n3, dtype=np.int64) for i in range(6))
    if max_df <= 0:
        return tuple(np.ascontiguousarray(c, dtype=np.int64) for c in tot_base)

    out_maps = []
    for tbl in range(6):
        c0 = np.ascontiguousarray(tot_base[tbl], dtype=np.int64)
        l1_id, m1 = _make_ext_id_map(c0, int(max_df))
        if m1 == 0:
            out_maps.append(c0)
            continue
        alpha = 12 if tbl < 4 else 21
        c1 = np.zeros(m1 * alpha, dtype=np.int64)
        for bo, ba, b3 in blocks:
            c1 += count_ext_block_seed_level(bo, ba, b3, seed_params, tbl, l1_id, m1, _EMPTY_I32, 0, 1)
        l2_id, m2 = _make_ext_id_map(c1, int(max_df))
        c2 = np.zeros(m2 * alpha, dtype=np.int64)
        if m2 > 0:
            for bo, ba, b3 in blocks:
                c2 += count_ext_block_seed_level(bo, ba, b3, seed_params, tbl, l1_id, m1, l2_id, m2, 2)
        c0_eff = c0.copy()
        c0_eff[l1_id >= 0] = 0
        c1_eff = c1.copy()
        if m2 > 0:
            c1_eff[l2_id >= 0] = 0
        gdf_all = np.ascontiguousarray(np.concatenate([c0_eff, c1_eff, c2]), dtype=np.int64)
        out_maps.append(wrap_ext_seed_df(c0, (gdf_all, l1_id, m1, l2_id, m2)))
    return tuple(out_maps)
