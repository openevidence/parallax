"""PARALLAX v0.8 Unified 1-Hit Dual-Alphabet Prefilter & Transient Per-Block Seed Builder.

Zero persistent 36 B/res CSR storage on disk: builds transient per-block seed CSR tables
on the fly in parallel C++ (or Numba fallback) directly from mmap'd (t_aa, t_3di), using
uint32 target positions (zero 65,535-AA clamp) and DB-size-derived seed weights (w_m11, w_3di)
so large databases never suffer posting-cap blackout.

GPU CUDA, CPU C++, and CPU Numba execute the EXACT same order-independent 2-pass algorithm
for both blastx (q_stride=3) and blastp (q_stride=1).
"""

from __future__ import annotations
import ctypes
import math
import numpy as np
from ._fallback import njit, prange

from .dp import _CUDA_LIB, _default_stream_only, _ensure_cuda_tables, _get_cuda_l2_sm
from ._native_loader import load_native_cpu_lib as _load_cpu_lib

from .tables import AA_ALPHABET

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
def _build_single_table_numba(
    t_offsets, t_aa, t_3di, aa2m11, tbl, w_m11, n_m11_keys, w_3di, n_3di_keys, stride, m11_offs, t3d_offs, max_df=0
):
    n_t = t_offsets.shape[0] - 1
    n_keys = n_m11_keys if tbl < 4 else n_3di_keys
    cnt = np.zeros(n_keys, dtype=np.int64)
    st = stride if stride >= 1 else 1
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
                cnt[k] += 1
    ind = np.empty(n_keys + 1, dtype=np.int64)
    ind[0] = 0
    for i in range(n_keys):
        c = cnt[i]
        if max_df > 0 and c > max_df:
            c = 0
        ind[i + 1] = ind[i] + c
    tot = int(ind[n_keys])
    pt = np.empty(tot, dtype=np.uint32)
    pp = np.empty(tot, dtype=np.uint32)
    cur = ind[:-1].copy()
    for ti in range(n_t):
        ts = int(t_offsets[ti]); te = int(t_offsets[ti + 1]); Lt = te - ts
        aa = t_aa[ts:te]; s3 = t_3di[ts:te]
        for pos in range(0, Lt, st):
            k = (
                _seed_key_aa_nb(aa, aa2m11, pos, Lt, 1, tbl, w_m11, n_m11_keys, m11_offs)
                if tbl < 4 else
                _seed_key_3di_nb(aa, s3, pos, Lt, 1, tbl, w_3di, n_3di_keys, t3d_offs)
            )
            if k >= 0 and ind[k + 1] > ind[k]:
                idx = cur[k]; pt[idx] = ti; pp[idx] = pos; cur[k] = idx + 1
    return ind, pt, pp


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
def prefilter_unified_numba(
    win_q_idx, win_q_off, win_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di, aa2m11,
    m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, m6a_ind, m6a_t, m6a_p, m6b_ind, m6b_t, m6b_p,
    d5_ind, d5_t, d5_p, d5s_ind, d5s_t, d5s_p,
    n_targets, top_k_out, max_df, min_u_score, use_aa, use_3di,
    w_m11=6, n_m11_keys=1771561, w_3di=5, n_3di_keys=3200000, q_stride=3, m11_offs=_M11_OFFS, t3d_offs=_T3D_OFFS,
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
                        if tbl == 0: ls, le, pt_a, pp_a = int(m6_ind[key]), int(m6_ind[key + 1]), m6_t, m6_p
                        elif tbl == 1: ls, le, pt_a, pp_a = int(m6s_ind[key]), int(m6s_ind[key + 1]), m6s_t, m6s_p
                        elif tbl == 2: ls, le, pt_a, pp_a = int(m6a_ind[key]), int(m6a_ind[key + 1]), m6a_t, m6a_p
                        else: ls, le, pt_a, pp_a = int(m6b_ind[key]), int(m6b_ind[key + 1]), m6b_t, m6b_p
                        df = le - ls
                        if df <= 0 or df > max_df: continue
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
                        if tbl == 4: ls, le, pt_a, pp_a = int(d5_ind[key]), int(d5_ind[key + 1]), d5_t, d5_p
                        else: ls, le, pt_a, pp_a = int(d5s_ind[key]), int(d5s_ind[key + 1]), d5s_t, d5s_p
                        df = le - ls
                        if df <= 0 or df > max_df: continue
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
            ]
            _lib.build_block_seed_csr_cpp.restype = ctypes.c_int64
            _lib.prefilter_unified_cpp.argtypes = (
                [ctypes.c_int32] + [ctypes.c_void_p] * 33
                + [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_int32]
                + [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
                + [ctypes.c_void_p, ctypes.c_void_p]
            )
            _lib.prefilter_unified_cpp.restype = None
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
    starts = offsets.cpu().numpy()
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
    import torch
    if not isinstance(mask, torch.Tensor):
        data = np.ascontiguousarray(mask, dtype=bool)
        mask = torch.from_numpy(data if data.flags.writeable else data.copy())
    return mask.to(device=device, dtype=torch.bool)


def build_block_seed_csr_cuda(t_gpu: dict, budget: int, stride: int = 1, seed_params=None, ban_masks=None, *, residue_tile=0, slab_bytes=None, _channels=(True, True)) -> dict | None:
    """Construct the exact transient CSR directly in device memory on the current stream."""
    import torch
    offsets = t_gpu["t_offsets"]
    n_targets = offsets.numel() - 1
    n_aa = t_gpu["t_aa"].numel()
    if not _HAS_CUDA_CSR or n_targets < 0 or n_aa >= (1 << 31) or n_targets >= (1 << 31):
        return None
    if seed_params is None:
        seed_params = choose_block_seed_params(n_aa)
    wm, nm, w3, n3, max_df = seed_params
    dev = offsets.device
    names = _TABLES
    nkeys = (nm,) * 4 + (n3,) * 2
    page_bits, n_pages, need = _posting_layout(n_aa, n_targets, nkeys)
    with torch.cuda.device(dev):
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
        pages = torch.empty((n_pages, 4), dtype=torch.int32, device=dev)
        stream = torch.cuda.current_stream(dev).cuda_stream
        aa2m11 = torch.from_numpy(np.ascontiguousarray(AA_TO_M11, dtype=np.uint8)).to(dev)
        out = {
            "w_m11": wm, "n_m11_keys": nm, "w_3di": w3, "n_3di_keys": n3, "max_df": max_df,
            "aa2m11": aa2m11, "page_bits": page_bits, "pages": pages,
        }
        scratch = torch.empty(max(nkeys), dtype=torch.int32, device=dev)

        def launch(tbl, ind=None, pt=None):
            cursor = scratch[:nkeys[tbl]].zero_()
            rc = _CUDA_LIB.parallax_cuda_build_seed_table_paged(
                n_targets, offsets.data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
                aa2m11.data_ptr(), tbl, wm, nm, w3, n3, max(1, int(stride)), cursor.data_ptr(),
                ind.data_ptr() if ind is not None else 0, pt.data_ptr() if pt is not None else 0,
                pages.data_ptr(), page_bits, stream,
            )
            if rc:
                raise RuntimeError(f"CUDA posting-table kernel failed with error {rc}")
            return cursor

        if shards:
            # A local target score depends on occurrences within that target,
            # but eligibility depends on the frequency over the entire block.
            # Retain just the six global exclusion bitmaps between windows.
            masks = []
            for table in range(len(names)):
                counts = launch(table)
                ban = counts > max_df if max_df > 0 else torch.zeros_like(counts, dtype=torch.bool)
                if ban_masks is not None and ban_masks[table] is not None:
                    ban.logical_or_(_mask_on_device(ban_masks[table], dev))
                masks.append(ban)
            out.pop('pages')
            out['shards'] = shards
            out['exclusions'] = masks
            out['stride'] = stride
            out['shard_bytes'] = shard_bytes
            out['parameters'] = tuple(seed_params)
            return out

        for table, name in enumerate(names):
            if not _channels[int(table >= 4)]:
                if table == 0:
                    launch(0)  # The first count kernel also writes the page directory.
                # A disabled channel generates no tasks; the native interface
                # needs addresses for the unused columns, not full tables.
                out[name + '_ind'] = torch.zeros(1, dtype=torch.int64, device=dev)
                continue
            counts = launch(table)
            if max_df > 0:
                counts.masked_fill_(counts > max_df, 0)
            if ban_masks is not None and ban_masks[table] is not None:
                counts.masked_fill_(_mask_on_device(ban_masks[table], dev), 0)
            ind = torch.empty(nkeys[table] + 1, dtype=torch.int64, device=dev)
            ind[0] = 0
            torch.cumsum(counts, dim=0, dtype=torch.int64, out=ind[1:])
            out[name + "_ind"] = ind
        sizes = torch.stack([out[name + "_ind"][-1] for name in names]).tolist()
        if need + sum(sizes) * 4 > budget:
            del out, pages, scratch, aa2m11
            torch.cuda.empty_cache()
            return None
        for table, (name, n) in enumerate(zip(names, sizes)):
            pt = torch.empty(n, dtype=torch.int32, device=dev)
            if n:
                launch(table, out[name + "_ind"], pt)
            out[name + "_t"] = pt
            out[name + "_p"] = torch.empty(0, dtype=torch.int32, device=dev)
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

    to_c = np.ascontiguousarray(t_offsets, dtype=np.int64)
    ta_c = np.ascontiguousarray(t_aa, dtype=np.uint8)
    t3_c = np.ascontiguousarray(t_3di, dtype=np.uint8)
    m11_c = np.ascontiguousarray(AA_TO_M11, dtype=np.uint8)

    names = ("m6", "m6s", "m6a", "m6b", "d5", "d5s")
    out = {
        "w_m11": w_m11, "n_m11_keys": n_m11_keys,
        "w_3di": w_3di, "n_3di_keys": n_3di_keys, "max_df": max_df,
    }
    for tbl_i, nm in enumerate(names):
        n_keys = n_m11_keys if tbl_i < 4 else n_3di_keys
        if _FAST_PREF_LIB is not None:
            ind = np.empty(n_keys + 1, dtype=np.int64)
            tot = int(_FAST_PREF_LIB.build_block_seed_csr_cpp(
                int(n_targets), to_c.ctypes.data, ta_c.ctypes.data, t3_c.ctypes.data, m11_c.ctypes.data,
                int(tbl_i), int(w_m11), int(n_m11_keys), int(w_3di), int(n_3di_keys), int(stride), int(max_df), 0,
                ind.ctypes.data, 0, 0,
            ))
            pt = np.empty(tot, dtype=np.uint32)
            pp = np.empty(tot, dtype=np.uint32)
            if tot > 0:
                _FAST_PREF_LIB.build_block_seed_csr_cpp(
                    int(n_targets), to_c.ctypes.data, ta_c.ctypes.data, t3_c.ctypes.data, m11_c.ctypes.data,
                    int(tbl_i), int(w_m11), int(n_m11_keys), int(w_3di), int(n_3di_keys), int(stride), int(max_df), 1,
                    ind.ctypes.data, pt.ctypes.data, pp.ctypes.data,
                )
        else:
            ind, pt, pp = _build_single_table_numba(
                to_c, ta_c, t3_c, m11_c, int(tbl_i), int(w_m11), int(n_m11_keys),
                int(w_3di), int(n_3di_keys), int(stride), _M11_OFFS, _T3D_OFFS, int(max_df),
            )
        if ban_masks is not None and ban_masks[tbl_i] is not None:
            bm = ban_masks[tbl_i]
            if isinstance(bm, np.ndarray) and bm.any():
                lens = ind[1:] - ind[:-1]
                drop_k = np.nonzero(bm & (lens > 0))[0]
                if len(drop_k) > 0:
                    keep_e = np.ones(len(pt), dtype=bool)
                    for dk in drop_k:
                        keep_e[int(ind[dk]) : int(ind[dk + 1])] = False
                    lens = lens.copy()
                    lens[drop_k] = 0
                    ind = np.empty(n_keys + 1, dtype=np.int64)
                    ind[0] = 0
                    np.cumsum(lens, out=ind[1:])
                    pt = np.ascontiguousarray(pt[keep_e], dtype=np.uint32)
                    pp = np.ascontiguousarray(pp[keep_e], dtype=np.uint32)
        out[f"{nm}_ind"] = ind
        out[f"{nm}_t"] = pt
        out[f"{nm}_p"] = pp
    return out


def _prefilter_shards(
    win_q_idx, win_q_off, win_q_len, q_gpu, t_gpu, plan, rvq_cb, b62, m3di,
    top_k_out, max_df, min_u_score, use_aa, use_3di, q_stride, on_device,
):
    """Use the same total order on disjoint whole-target intervals."""
    import torch
    wm, nm, w3, n3, _ = plan['parameters']
    device = t_gpu['t_offsets'].device
    n_windows = len(win_q_idx)
    # At most one cacheful of extra keys: current slice, concatenation and
    # top-k values/indices. The survivors themselves are eight bytes per hit.
    rows = max(1, _get_cuda_l2_sm(device.index)[0] // (5 * 8 * top_k_out))
    merged = torch.empty((n_windows, top_k_out), dtype=torch.int64, device=device)
    for lo, hi, start, end in plan['shards']:
        # The encoder may have reloaded, or the device may have a new tenant.
        # The caller handles an allocation failure exactly like a failed upload.
        room = torch.cuda.mem_get_info(device)[0]
        if room < plan['shard_bytes']:
            torch.cuda.empty_cache()
            room = torch.cuda.mem_get_info(device)[0]
        if room < plan['shard_bytes']:
            raise torch.cuda.OutOfMemoryError('No room for a target posting tile')
        chunk = {'t_offsets': t_gpu['t_offsets'][lo:hi + 1] - start}
        for key in ('t_aa', 't_3di', 't_bias'):
            chunk[key] = None if t_gpu[key] is None else t_gpu[key][start:end]
        csr = build_block_seed_csr_cuda(
            chunk, plan['shard_bytes'] - 8 * (hi-lo + 1), plan['stride'],
            plan['parameters'], plan['exclusions'], _channels=(use_aa, use_3di),
        )
        if csr is None:
            raise torch.cuda.OutOfMemoryError('Cannot allocate target posting tile')
        ids, scores = prefilter_unified_cuda(
            win_q_idx, win_q_off, win_q_len, q_gpu, chunk, csr, rvq_cb, b62, m3di,
            hi-lo, top_k_out, max_df, min_u_score, use_aa, use_3di, wm, nm, w3, n3,
            q_stride, _return_tensors=True,
        )
        del csr, chunk
        for begin in range(0, n_windows, rows):
            sl = slice(begin, begin + rows)
            # The high word orders positive scores by their exact bits. The
            # low word orders tied hits by ascending global ID. Zero is empty.
            keys = scores[sl].view(torch.int32).long().bitwise_left_shift_(32)
            keys.bitwise_or_((~(ids[sl] + lo)).long().bitwise_and_(0xffffffff))
            keys.masked_fill_(ids[sl] < 0, 0)
            if lo:
                keys = torch.topk(torch.cat((merged[sl], keys), dim=1), top_k_out, dim=1).values
            merged[sl] = keys
            del keys
        del ids, scores
    if on_device:
        return merged.int().bitwise_not_()
    ids = np.empty((n_windows, top_k_out), np.int32)
    scores = np.empty((n_windows, top_k_out), np.float32)
    for begin in range(0, n_windows, rows):
        sl = slice(begin, begin + rows)
        ids[sl] = merged[sl].int().bitwise_not_().cpu().numpy()
        scores[sl] = (merged[sl] >> 32).int().view(torch.float32).cpu().numpy()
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
):
    """Multi-CTA L2-resident packed-target GPU prefilter (exact parity with C++ & Numba, multi-GPU safe!)."""
    import torch
    W = len(win_q_idx)
    if W == 0 or n_targets <= 0 or top_k_out <= 0:
        return np.full((W, max(0, top_k_out)), -1, dtype=np.int32), np.zeros((W, max(0, top_k_out)), dtype=np.float32)

    if 'shards' in csr_gpu:
        if (w_m11, n_m11_keys, w_3di, n_3di_keys, max_df) != csr_gpu['parameters']:
            raise ValueError('Posting tiles must use their global word parameters and frequency limit')
        if n_targets + 1 != t_gpu['t_offsets'].numel():
            raise ValueError('Posting tiles must cover the target block')
        return _prefilter_shards(
            win_q_idx, win_q_off, win_q_len, q_gpu, t_gpu, csr_gpu, rvq_cb, b62, m3di,
            top_k_out, max_df, min_u_score, use_aa, use_3di, q_stride, keep_ids_on_device,
        )
    dev = q_gpu["q_aa"].device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    torch.cuda.set_device(dev_idx)
    _ensure_cuda_tables(rvq_cb, b62, m3di, device=dev)
    l2_bytes, sm_count = _get_cuda_l2_sm(dev_idx)

    # Seven 18-bit residues per 16-byte aligned packet, including the
    # full target composition bias. Old libraries accept only plain words.
    has_tb = bool(t_gpu['t_bias'] is not None and t_gpu['t_bias'].numel() > 0)
    n_aa = int(t_gpu['t_aa'].numel())
    packets = n_aa < (1 << 32) and hasattr(_CUDA_LIB, 'parallax_cuda_pack_target_packets')
    pack_key = 't_packets' if packets else 't_pack_u32'
    words = 4 * ((n_aa + 6) // 7) if packets else n_aa
    target = csr_gpu.get(pack_key)
    if target is None or target.numel() != words:
        target = torch.empty(words, dtype=torch.int32, device=dev)
        args = (n_aa, t_gpu['t_aa'].data_ptr(), t_gpu['t_3di'].data_ptr(),
                t_gpu['t_bias'].data_ptr() if has_tb else 0, target.data_ptr())
        if packets:
            rc = _CUDA_LIB.parallax_cuda_pack_target_packets(*args, torch.cuda.current_stream(dev).cuda_stream)
        elif hasattr(_CUDA_LIB, 'parallax_cuda_pack_target_u32_stream'):
            rc = _CUDA_LIB.parallax_cuda_pack_target_u32_stream(*args, torch.cuda.current_stream(dev).cuda_stream)
        else:
            rc = _default_stream_only(_CUDA_LIB.parallax_cuda_pack_target_u32, dev)(*args)
        if rc:
            raise RuntimeError(f'CUDA target packing failed with error {rc}')
        csr_gpu[pack_key] = target
    target_format = int(has_tb) | (2 if packets else 0)
    wl_np = np.ascontiguousarray(win_q_len, dtype=np.int32)
    wq_t = torch.from_numpy(np.ascontiguousarray(win_q_idx, dtype=np.int32)).to(dev, non_blocking=True)
    wo_t = torch.from_numpy(np.ascontiguousarray(win_q_off, dtype=np.int32)).to(dev, non_blocking=True)
    wl_t = torch.from_numpy(wl_np).to(dev, non_blocking=True)

    free_b, _ = torch.cuda.mem_get_info(dev_idx)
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
    # Size task buffer generously (max_q_len * 96) so multi-domain proteins never trigger full-batch rc<0 replay!
    max_tpw = max(_TASKS, max_q_len * 96)
    task_b_per_win = max_tpw * 16 + max_fin * 8 + 4 * 1024 * 1024
    # Allow another target-sized array for score replay, in the same
    # quarter-of-free-memory budget as the other transient arrays.
    s_win_mem = max(1, (free_b // 4) // (2 * per_win_b + task_b_per_win))
    s_win = max(1, min(W, 64, max(s_win_l2, wave), s_win_mem))
    g_ctas = ranks
    g_tk = max(1, min(sm_count * 2, (int(n_targets) + 4095) // 4096))
    b1_scr = torch.zeros((s_win, n_targets), dtype=torch.int64, device=dev)
    b2_scr = torch.zeros((s_win, n_targets), dtype=torch.int32, device=dev)
    ntasks_g = torch.empty(s_win, dtype=torch.int32, device=dev)
    cursors_g = torch.empty(s_win * 2, dtype=torch.int32, device=dev)
    ghist_g = torch.empty((s_win, 256), dtype=torch.int32, device=dev)
    gnfin_g = torch.empty(s_win, dtype=torch.int32, device=dev)
    gft_g = torch.empty((s_win, max_fin), dtype=torch.int32, device=dev)
    gfs_g = torch.empty((s_win, max_fin), dtype=torch.float32, device=dev)
    ovf_g = torch.zeros(1, dtype=torch.int32, device=dev)
    cand_t_g = torch.empty((W, top_k_out), dtype=torch.int32, device=dev)
    cand_s_g = torch.empty((W, top_k_out), dtype=torch.float32, device=dev)

    _stream_cur = torch.cuda.current_stream(dev).cuda_stream
    while True:
        tasks_g = torch.empty((s_win, max_tpw, 2), dtype=torch.int64, device=dev)
        is_paged = "pages" in csr_gpu
        replay = None
        cached = getattr(_CUDA_LIB, "parallax_cuda_prefilter_cache", None)
        if is_paged and cached is not None:
            allowance = max(per_win_b, int(l2_bytes) // s_win)
            tiles = min(max_tpw, allowance // (4 * 128))
            if tiles > 0:
                try:
                    replay = torch.empty((s_win, tiles, 128), device=dev, dtype=torch.float32)
                except torch.cuda.OutOfMemoryError:
                    replay = None
        run_prefilter = (
            _CUDA_LIB.parallax_cuda_prefilter_paged if is_paged else
            _default_stream_only(_CUDA_LIB.parallax_cuda_prefilter_unified, dev)
        )
        page_args = (csr_gpu["pages"].data_ptr(), csr_gpu["page_bits"], _stream_cur) if is_paged else ()
        if replay is not None:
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
    return cand_t_g.cpu().numpy(), cand_s_g.cpu().numpy()

def prefilter_unified_fast(
    win_q_idx, win_q_off, win_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di, aa2m11,
    m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p, m6a_ind, m6a_t, m6a_p, m6b_ind, m6b_t, m6b_p,
    d5_ind, d5_t, d5_p, d5s_ind, d5s_t, d5s_p,
    n_targets, top_k_out, max_df, min_u_score, use_aa, use_3di,
    w_m11: int = 6, n_m11_keys: int = N_M11_6, w_3di: int = 5, n_3di_keys: int = N_3DI_5,
    q_stride: int = 3,
):
    """Unified CPU prefilter: C++ parallel backend when compiled (ABI v8), Numba fallback otherwise."""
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
    tb_arr = t_bias_flat if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else np.empty(0, dtype=np.uint8)
    return prefilter_unified_numba(
        win_q_idx, win_q_off, win_q_len,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, tb_arr, b62, m3di, aa2m11,
        m6_ind, m6_t, m6_p_u32, m6s_ind, m6s_t, m6s_p_u32, m6a_ind, m6a_t, m6a_p_u32, m6b_ind, m6b_t, m6b_p_u32,
        d5_ind, d5_t, d5_p_u32, d5s_ind, d5s_t, d5s_p_u32,
        int(n_targets), int(top_k_out), int(max_df), float(min_u_score), bool(use_aa), bool(use_3di),
        int(w_m11), int(n_m11_keys), int(w_3di), int(n_3di_keys), int(q_stride), _M11_OFFS, _T3D_OFFS,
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
        import torch
        offsets = t_gpu["t_offsets"]
        n_targets = offsets.numel() - 1
        n_aa = t_gpu["t_aa"].numel()
        if n_targets >= 0 and n_aa < (1 << 31) and n_targets < (1 << 31):
            dev = offsets.device
            with torch.cuda.device(dev):
                stream = torch.cuda.current_stream(dev).cuda_stream
                aa2m11 = torch.from_numpy(np.ascontiguousarray(AA_TO_M11, dtype=np.uint8)).to(dev)
                page_bits = min(31, (((1 << 32) - n_aa) // max(1, n_targets)).bit_length() - 1)
                n_pages = n_targets + (n_aa >> page_bits)
                pages = torch.empty((n_pages, 4), dtype=torch.int32, device=dev)
                scratch = torch.empty(max(nkeys), dtype=torch.int32, device=dev)
                out_c = []
                for tbl in range(6):
                    cur = scratch[:nkeys[tbl]].zero_()
                    rc = _CUDA_LIB.parallax_cuda_build_seed_table_paged(
                        n_targets, offsets.data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
                        aa2m11.data_ptr(), tbl, wm, nm, w3, n3, 1, cur.data_ptr(), 0, 0, pages.data_ptr(), page_bits, stream,
                    )
                    if rc:
                        raise RuntimeError(f"CUDA count_block_seed_df failed with error {rc}")
                    out_c.append(cur.cpu().numpy().astype(np.int64))
                return tuple(out_c)
    # CPU fallback using build_block_seed_csr with max_df=0 (no per-block drop!)
    csr0 = build_block_seed_csr(t_offsets, t_aa, t_3di, seed_params=(wm, nm, w3, n3, 0))
    return tuple((csr0[f"{nm_t}_ind"][1:] - csr0[f"{nm_t}_ind"][:-1]).astype(np.int64) for nm_t in ("m6", "m6s", "m6a", "m6b", "d5", "d5s"))
