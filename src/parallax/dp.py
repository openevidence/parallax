"""PARALLAX v0.8 Unified 2-Strand Native 3-Phase Frameshift + Stop-Codon-Tolerant Smith-Waterman DP.
Supports bidirectional 3Di compositional bias (query + target, 1 B/res) across:
  1) __half2 packed CUDA warp-shuffle dual-channel kernel (`libparallax_cuda.so`) on NVIDIA GPUs
  2) 32-wide AVX-512 int16 OpenMP dual-channel kernel (`libparallax_fast.{so,dylib}`) with portable OpenMP fallback
  3) Portable Numba parallel CPU fallback
"""

from __future__ import annotations

import math
from .tables import PROF_3DI_SCALE
import ctypes
from pathlib import Path
from typing import NamedTuple
import numpy as np

_TCONF_SQRT_LUT = np.array([1.0, 0.0, 0.40824829, 0.57735027, 0.70710678, 0.81649658, 0.91287093, 1.0], dtype=np.float32)
import torch
from ._fallback import njit, prange


_KA_3DI_EQ_CACHE: dict[bytes, tuple[np.ndarray, float, int]] = {}


def derive_3di_ka_equilibrium(m3di: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Solve the unique Karlin-Altschul stationary equilibrium pi0 of a 20x20 structural
    substitution matrix M via exp(lambda0 * M) @ pi0 = 1, pi0 > 0, sum(pi0) = 1.
    Returns (pi0_f64, mu0 = pi0^T M pi0, half_w = round(2 * exp(H(pi0)))).
    100% matrix-intrinsic (zero database or block dependence -> exact 1b == Nb invariance
    and zero self-cancellation on 1-protein tblastn or homogeneous coiled-coil targets).
    """
    m_f32 = np.ascontiguousarray(m3di[:20, :20], dtype=np.float32)
    key = m_f32.tobytes()
    cached = _KA_3DI_EQ_CACHE.get(key)
    if cached is not None:
        return cached

    m64 = m_f32.astype(np.float64)
    ones = np.ones(20, dtype=np.float64)
    pi0 = None
    if float(np.min(m64)) < 0.0 < float(np.max(np.diag(m64))):
        # Near lambda -> 0, exp(lambda * M) -> 1 1^T is singular; scan positive-cone grid to bracket sum(p(lam)) = 1
        lo_b = None
        hi_b = None
        for g_lam in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0):
            try:
                pg = np.linalg.solve(np.exp(np.clip(g_lam * m64, -50.0, 50.0)), ones)
                pos_g = bool(np.all(pg > 0.0))
                s_g = float(np.sum(pg)) if pos_g else -1.0
            except np.linalg.LinAlgError:
                pos_g = False
                s_g = -1.0
            if pos_g and s_g > 1.0:
                lo_b = g_lam
            elif lo_b is not None and pos_g and s_g <= 1.0:
                hi_b = g_lam
                break
        if lo_b is not None and hi_b is not None:
            lo, hi = lo_b, hi_b
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                try:
                    p_try = np.linalg.solve(np.exp(np.clip(mid * m64, -50.0, 50.0)), ones)
                    if np.all(p_try > 0.0) and float(np.sum(p_try)) > 1.0:
                        lo = mid
                    else:
                        hi = mid
                except np.linalg.LinAlgError:
                    hi = mid
            try:
                p_sol = np.linalg.solve(np.exp(np.clip(0.5 * (lo + hi) * m64, -50.0, 50.0)), ones)
                if np.all(p_sol > 0.0) and abs(float(np.sum(p_sol)) - 1.0) < 1e-6:
                    pi0 = p_sol / float(np.sum(p_sol))
            except np.linalg.LinAlgError:
                pi0 = None

    if pi0 is None:
        pi0 = np.full(20, 0.05, dtype=np.float64)

    pi0_c = np.ascontiguousarray(pi0, dtype=np.float64)
    mu0 = float(pi0_c @ m64 @ pi0_c)
    n_eff = math.exp(-float(np.sum(pi0_c * np.log(np.maximum(1e-15, pi0_c)))))
    half_w = max(3, int(round(2.0 * n_eff)))
    res = (pi0_c, mu0, half_w)
    if len(_KA_3DI_EQ_CACHE) < 16:
        _KA_3DI_EQ_CACHE[key] = res
    return res

# Prior total concentration alpha0 = sum(pi0) = 1.0 under unit-sample Dirichlet(1 * pi0) prior
_COMP_BIAS_PRIOR_MASS = 1.0


@njit(parallel=True, cache=True)
def _comp_bias_hard_nb(
    q_offsets: np.ndarray, q_aa_flat: np.ndarray, q_3di_flat: np.ndarray,
    m3di: np.ndarray, mu_glob: float, alpha0: float, half_win: int, q_stride: int,
) -> np.ndarray:
    Ns = q_offsets.shape[0] - 1
    bias = np.zeros(q_3di_flat.shape[0], dtype=np.float32)
    step = 1 if q_stride == 1 else 3
    n_ph = 1 if step == 1 else 3
    min_l = 6 if step == 1 else 15
    for si in prange(Ns):
        qs = q_offsets[si]; qe = q_offsets[si + 1]; L = qe - qs
        if L < min_l: continue
        for ph in range(n_ph):
            n_f = L if step == 1 else ((L - ph + 2) // 3)
            if n_f < 6: continue
            for idx in range(n_f):
                pos = qs + ph + step * idx
                if q_aa_flat[pos] >= 20: continue
                s_i = int(q_3di_flat[pos])
                if s_i >= 20: continue
                lo = max(0, idx - half_win); hi = min(n_f, idx + half_win + 1)
                acc = 0.0; cnt = 0
                for k in range(lo, hi):
                    if k == idx: continue
                    pk = qs + ph + step * k
                    s_k = int(q_3di_flat[pk])
                    if q_aa_flat[pk] < 20 and s_k < 20:
                        acc += float(m3di[s_i, s_k]); cnt += 1
                if cnt >= 4:
                    excess = acc / float(cnt) - mu_glob
                    if excess > 1e-12:
                        bias[pos] = np.float32((float(cnt) / (float(cnt) + alpha0)) * excess)
    return bias


@njit(parallel=True, cache=True)
def _comp_bias_prof_nb(
    q_offsets: np.ndarray, q_aa_flat: np.ndarray, q_3di_flat: np.ndarray,
    q_prof_flat: np.ndarray, pi0_f64: np.ndarray, mu_glob: float,
    inv_prof_scale: float, alpha0: float, half_win: int, q_stride: int,
) -> np.ndarray:
    Ns = q_offsets.shape[0] - 1
    bias = np.zeros(q_3di_flat.shape[0], dtype=np.float32)
    step = 1 if q_stride == 1 else 3
    n_ph = 1 if step == 1 else 3
    min_l = 6 if step == 1 else 15
    for si in prange(Ns):
        qs = q_offsets[si]; qe = q_offsets[si + 1]; L = qe - qs
        if L < min_l: continue
        for ph in range(n_ph):
            n_f = L if step == 1 else ((L - ph + 2) // 3)
            if n_f < 6: continue
            for idx in range(n_f):
                pos = qs + ph + step * idx
                if q_aa_flat[pos] >= 20: continue
                s_i = int(q_3di_flat[pos])
                if s_i >= 20: continue
                lo = max(0, idx - half_win); hi = min(n_f, idx + half_win + 1)
                acc = 0.0; cnt = 0
                for k in range(lo, hi):
                    if k == idx: continue
                    pk = qs + ph + step * k
                    s_k = int(q_3di_flat[pk])
                    if q_aa_flat[pk] < 20 and s_k < 20:
                        acc += float(q_prof_flat[pos, s_k]) * inv_prof_scale
                        cnt += 1
                if cnt >= 4:
                    row_bg = 0.0
                    for b in range(20):
                        row_bg += pi0_f64[b] * (float(q_prof_flat[pos, b]) * inv_prof_scale)
                    mu0 = row_bg if row_bg > mu_glob else mu_glob
                    excess = acc / float(cnt) - mu0
                    if excess > 1e-12:
                        bias[pos] = np.float32((float(cnt) / (float(cnt) + alpha0)) * excess)
    return bias


@njit(parallel=True, cache=True)
def _comp_target_bias_u8_nb(
    t_offsets: np.ndarray, t_aa_flat: np.ndarray, t_3di_flat: np.ndarray,
    m3di: np.ndarray, mu_glob: float, alpha0: float, half_win: int,
) -> np.ndarray:
    Nt = t_offsets.shape[0] - 1
    out = np.zeros(t_3di_flat.shape[0], dtype=np.uint8)
    for ti in prange(Nt):
        ts = t_offsets[ti]; te = t_offsets[ti + 1]; L = te - ts
        if L < 6: continue
        for idx in range(L):
            pos = ts + idx
            if t_aa_flat[pos] >= 20: continue
            s_i = int(t_3di_flat[pos]) & 0x1F
            if s_i >= 20: continue
            lo = max(0, idx - half_win); hi = min(L, idx + half_win + 1)
            acc = 0.0; cnt = 0
            for k in range(lo, hi):
                if k == idx: continue
                pk = ts + k
                s_k = int(t_3di_flat[pk]) & 0x1F
                if t_aa_flat[pk] < 20 and s_k < 20:
                    acc += float(m3di[s_i, s_k]); cnt += 1
            if cnt >= 4:
                excess = acc / float(cnt) - mu_glob
                if excess > 1e-12:
                    shrink = float(cnt) / (float(cnt) + alpha0)
                    q = int(np.rint(shrink * excess * 50.0))
                    out[pos] = 255 if q > 255 else q
    return out


def compute_3di_comp_bias_cpu(
    q_offsets: np.ndarray,
    q_aa_flat: np.ndarray,
    q_3di_flat: np.ndarray,
    m3di: np.ndarray,
    q_stride: int = 3,
    q_3di_prof_flat: np.ndarray | None = None,
) -> np.ndarray:
    """Matrix-intrinsic Karlin-Altschul equilibrium local 3Di compositional bias."""
    pi0_f64, mu_glob, half_w = derive_3di_ka_equilibrium(m3di)
    alpha0 = float(_COMP_BIAS_PRIOR_MASS)
    if (
        q_3di_prof_flat is not None
        and q_3di_prof_flat.ndim == 2
        and q_3di_prof_flat.shape == (len(q_3di_flat), 20)
    ):
        return _comp_bias_prof_nb(
            q_offsets, q_aa_flat, q_3di_flat,
            np.ascontiguousarray(q_3di_prof_flat, dtype=np.int8),
            pi0_f64, mu_glob, 1.0 / float(PROF_3DI_SCALE), alpha0, half_w, q_stride,
        )
    return _comp_bias_hard_nb(q_offsets, q_aa_flat, q_3di_flat, m3di, mu_glob, alpha0, half_w, q_stride)


def compute_target_3di_bias_u8(
    t_offsets: np.ndarray,
    t_aa_flat: np.ndarray,
    t_3di_flat: np.ndarray,
    m3di: np.ndarray,
) -> np.ndarray:
    """Target-side matrix-intrinsic Karlin-Altschul equilibrium local 3Di compositional bias (uint8, 0.02 nats/unit)."""
    _, mu_glob, half_w = derive_3di_ka_equilibrium(m3di)
    return _comp_target_bias_u8_nb(t_offsets, t_aa_flat, t_3di_flat, m3di, mu_glob, float(_COMP_BIAS_PRIOR_MASS), half_w)


_ONES_8 = np.ones(8, dtype=np.float32)
_EMPTY_PROF = np.empty((0, 20), dtype=np.int8)


@njit(fastmath=False, cache=True)
def fsw3_score_pair_numba(
    q_aa, q_3di, q_alpha, q_bias, t_aa, t_3di, t_rvq, t_bias_u8, rvq_cb, b62, m3di,
    go, ge, fs, stop_pen, reverse_target, q_stride=3, q_3di_prof=_EMPTY_PROF, rvq_lut=_ONES_8,
) -> float:
    Lq = q_aa.shape[0]; Lt = t_aa.shape[0]
    qs_step = 1 if q_stride == 1 else 3
    if Lq < qs_step or Lt < 1: return 0.0
    has_tb = t_bias_u8.shape[0] == Lt
    H = np.zeros((8, Lt + 1), dtype=np.float32)
    I_buf = np.full((8, Lt + 1), -1e9, dtype=np.float32)
    best = 0.0

    taa = np.empty(Lt, dtype=np.uint8); t3d = np.empty(Lt, dtype=np.uint8); tbi = np.zeros(Lt, dtype=np.float32)
    r0 = np.empty(Lt, dtype=np.uint8); r1 = np.empty(Lt, dtype=np.uint8)
    r2 = np.empty(Lt, dtype=np.uint8); r3 = np.empty(Lt, dtype=np.uint8)
    for j in range(Lt):
        tj = (Lt - 1 - j) if reverse_target else j
        taa[j] = t_aa[tj]; t3d[j] = t_3di[tj]
        if has_tb: tbi[j] = float(t_bias_u8[tj]) * 0.02
        rc = int(t_rvq[tj])
        r0[j] = rc & 15; r1[j] = (rc >> 4) & 15; r2[j] = (rc >> 8) & 15; r3[j] = (rc >> 12) & 15

    for i in range(Lq):
        cur = i & 7; im2 = (i - 2) & 7; im3 = (i - qs_step) & 7; im4 = (i - 4) & 7
        has_m2 = (qs_step == 3 and i >= 2); has_m3 = (i >= qs_step); has_m4 = (qs_step == 3 and i >= 4)
        aa = int(q_aa[i]); q3 = int(q_3di[i]) & 0x1F
        al = q_alpha[i]; one_m_al = 1.0 - al; qbi = q_bias[i]
        has_prof = q_3di_prof.shape[0] == Lq
        E = -1e9; H[cur, 0] = 0.0; I_buf[cur, 0] = -1e9
        for j in range(1, Lt + 1):
            jm1 = j - 1
            ta = int(taa[jm1])
            if aa == 20 or ta == 20:
                s_ij = stop_pen
            elif aa >= 20 or ta >= 20:
                s_ij = -0.25
            else:
                rg = float(rvq_lut[(int(t3d[jm1]) >> 5) & 7])
                s_evo = b62[ta, aa] + rg * (
                    rvq_cb[0, r0[jm1], aa] + rvq_cb[1, r1[jm1], aa]
                    + rvq_cb[2, r2[jm1], aa] + rvq_cb[3, r3[jm1], aa]
                )
                if al > 0.0:
                    t3_raw = int(t3d[jm1]); t3_s = t3_raw & 0x1F
                    al_eff = min(1.0, al * float(_TCONF_SQRT_LUT[(t3_raw >> 5) & 7]))
                    s3_v = ((float(q_3di_prof[i, t3_s]) * 0.0625) if has_prof else (float(m3di[q3, t3_s]) if q3 < 20 else 0.0)) if t3_s < 20 else 0.0
                    bi = (0.5 * (qbi + tbi[jm1])) if has_tb else qbi
                    s_ij = (1.0 - al_eff) * s_evo + al_eff * (s3_v - bi)
                else:
                    s_ij = s_evo

            prev_m = 0.0
            if has_m3 and H[im3, jm1] > prev_m: prev_m = H[im3, jm1]
            if has_m2 and H[im2, jm1] - fs > prev_m: prev_m = H[im2, jm1] - fs
            if has_m4 and H[im4, jm1] - fs > prev_m: prev_m = H[im4, jm1] - fs
            m_val = prev_m + s_ij
            e_open = H[cur, jm1] - go; e_ext = E - ge
            E = e_open if e_open > e_ext else e_ext
            if has_m3:
                i_open = H[im3, j] - go; i_ext = I_buf[im3, j] - ge
                i_val = i_open if i_open > i_ext else i_ext
            else: i_val = -1e9
            I_buf[cur, j] = i_val
            h_val = 0.0
            if m_val > h_val: h_val = m_val
            if E > h_val: h_val = E
            if i_val > h_val: h_val = i_val
            H[cur, j] = h_val
            if h_val > best: best = h_val
    return best


@njit(parallel=True, fastmath=False, cache=True)
def fsw3_score_batch_numba(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di,
    go, ge, fs, stop_pen, reverse_target, q_stride=3, q_3di_prof_flat=_EMPTY_PROF, rvq_lut=_ONES_8,
) -> np.ndarray:
    P = pair_q_idx.shape[0]
    scores = np.empty(P, dtype=np.float32)
    has_tb = t_bias_flat.shape[0] == t_aa_flat.shape[0]
    has_prof = q_3di_prof_flat.shape[0] == q_aa_flat.shape[0]
    empty_tb = np.empty(0, dtype=np.uint8)
    empty_pr = np.empty((0, 20), dtype=np.int8)
    for k in prange(P):
        qi = pair_q_idx[k]; ti = pair_t_idx[k]
        qs = q_offsets[qi] + pair_q_off[k]; qe = qs + pair_q_len[k]
        ts = t_offsets[ti]; te = t_offsets[ti + 1]
        tb_s = t_bias_flat[ts:te] if has_tb else empty_tb
        pr_s = q_3di_prof_flat[qs:qe] if has_prof else empty_pr
        scores[k] = fsw3_score_pair_numba(
            q_aa_flat[qs:qe], q_3di_flat[qs:qe], q_alpha_flat[qs:qe], q_bias_flat[qs:qe],
            t_aa_flat[ts:te], t_3di_flat[ts:te], t_rvq_flat[ts:te], tb_s,
            rvq_cb, b62, m3di, go, ge, fs, stop_pen, reverse_target, q_stride, pr_s, rvq_lut,
        )
    return scores


@njit(fastmath=False, cache=True)
def _fsw3_tb_forward_range_numba(
    i_begin, i_end, Lt, qs_step,
    q_aa, q_3di, q_alpha, q_bias, t_aa, t_3di, r0, r1, r2, r3, t_bias_u8, has_tb,
    rvq_cb, b62, m3di, go, ge, fs, stop_pen, q_3di_prof, has_prof, rvq_lut, _tconf_lut,
    H_ring, I_ring, write_bt, bt_strip, ckpt_stride, ckpt_H, ckpt_I, track_best, best_in, bi_in, bj_in,
):
    best = best_in; bi = bi_in; bj = bj_in
    for i in range(i_begin, i_end):
        if ckpt_stride > 0 and ((i - i_begin) % ckpt_stride) == 0:
            slot = (i - i_begin) // ckpt_stride
            ckpt_H[slot, :, :] = H_ring
            ckpt_I[slot, :, :] = I_ring
        cur = i & 7; im2 = (i - 2) & 7; im3 = (i - qs_step) & 7; im4 = (i - 4) & 7
        H_ring[cur, 0] = 0.0; I_ring[cur, 0] = -1e9
        if write_bt:
            bt_strip[i - i_begin, 0] = 0
        E_prev = np.float32(-1e9)
        H_prev = np.float32(0.0)
        aa = int(q_aa[i]); q3 = int(q_3di[i]) & 0x1F
        al = q_alpha[i]; qbi = q_bias[i]
        for j in range(1, Lt + 1):
            jm1 = j - 1
            ta = int(t_aa[jm1])
            if aa == 20 or ta == 20:
                s_ij = np.float32(stop_pen)
            elif aa >= 20 or ta >= 20:
                s_ij = np.float32(-0.25)
            else:
                rg = np.float32(rvq_lut[(int(t_3di[jm1]) >> 5) & 7])
                s_evo = np.float32(b62[ta, aa]) + rg * (
                    np.float32(rvq_cb[0, r0[jm1], aa]) + np.float32(rvq_cb[1, r1[jm1], aa])
                    + np.float32(rvq_cb[2, r2[jm1], aa]) + np.float32(rvq_cb[3, r3[jm1], aa])
                )
                if al > 0.0:
                    t3_raw = int(t_3di[jm1]); t3_s = t3_raw & 0x1F
                    al_eff = min(np.float32(1.0), np.float32(al) * np.float32(_tconf_lut[(t3_raw >> 5) & 7]))
                    s3_v = (np.float32(float(q_3di_prof[i, t3_s]) * 0.0625) if has_prof else (np.float32(m3di[q3, t3_s]) if q3 < 20 else np.float32(0.0))) if t3_s < 20 else np.float32(0.0)
                    bi_v = np.float32(0.5) * (np.float32(qbi) + np.float32(t_bias_u8[jm1]) * np.float32(0.02)) if has_tb else np.float32(qbi)
                    s_ij = (np.float32(1.0) - al_eff) * s_evo + al_eff * (s3_v - bi_v)
                else:
                    s_ij = s_evo
            prev_m = np.float32(0.0); m_src = 1
            if i >= qs_step and H_ring[im3, jm1] > prev_m:
                prev_m = H_ring[im3, jm1]; m_src = 1
            if qs_step == 3 and i >= 2:
                v2 = H_ring[im2, jm1] - np.float32(fs)
                if v2 > prev_m:
                    prev_m = v2; m_src = 2
            if qs_step == 3 and i >= 4:
                v4 = H_ring[im4, jm1] - np.float32(fs)
                if v4 > prev_m:
                    prev_m = v4; m_src = 3
            m_val = prev_m + s_ij
            e_open = H_prev - np.float32(go); e_ext = E_prev - np.float32(ge)
            if e_ext > e_open:
                e_val = e_ext; e_ext_bit = 0x08
            else:
                e_val = e_open; e_ext_bit = 0x00
            E_prev = e_val
            i_ext_bit = 0x00
            if i >= qs_step:
                i_open = H_ring[im3, j] - np.float32(go); i_ext = I_ring[im3, j] - np.float32(ge)
                if i_ext > i_open:
                    i_val = i_ext; i_ext_bit = 0x10
                else:
                    i_val = i_open
            else:
                i_val = np.float32(-1e9)
            I_ring[cur, j] = i_val
            h_val = np.float32(0.0); code = 0
            if m_val > h_val:
                h_val = m_val; code = m_src
            if e_val > h_val:
                h_val = e_val; code = 4
            if i_val > h_val:
                h_val = i_val; code = 5
            H_ring[cur, j] = h_val; H_prev = h_val
            if write_bt:
                bt_strip[i - i_begin, j] = np.uint8(code | e_ext_bit | i_ext_bit)
            if track_best and h_val > best:
                best = h_val; bi = i; bj = j
    return best, bi, bj


@njit(fastmath=False, cache=True)
def fsw3_traceback_pair_numba(
    q_aa, q_3di, q_alpha, q_bias, t_aa, t_3di, t_rvq, t_bias_u8, rvq_cb, b62, m3di, go, ge, fs, stop_pen, q_stride=3, q_3di_prof=_EMPTY_PROF, rvq_lut=_ONES_8,
):
    Lq = q_aa.shape[0]; Lt = t_aa.shape[0]
    qs_step = 1 if q_stride == 1 else 3
    if Lq < qs_step or Lt < 1:
        return 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    has_tb = t_bias_u8.shape[0] == Lt
    has_prof = q_3di_prof.shape[0] == Lq
    r0 = (t_rvq & 0xF).astype(np.uint8); r1 = ((t_rvq >> 4) & 0xF).astype(np.uint8)
    r2 = ((t_rvq >> 8) & 0xF).astype(np.uint8); r3 = ((t_rvq >> 12) & 0xF).astype(np.uint8)

    TB_STRIP = 128
    TB_SUPER = 4096
    H_ring = np.zeros((8, Lt + 1), dtype=np.float32)
    I_ring = np.full((8, Lt + 1), -1e9, dtype=np.float32)
    single = Lq <= (TB_SUPER // TB_STRIP) * 64  # plain byte table while it is no larger than the inner checkpoints
    strip_rows = Lq if single else TB_STRIP
    bt_strip = np.zeros((strip_rows, Lt + 1), dtype=np.uint8)

    if single:
        dummy_ck = np.empty((1, 8, Lt + 1), dtype=np.float32)
        best, bi, bj = _fsw3_tb_forward_range_numba(
            0, Lq, Lt, qs_step, q_aa, q_3di, q_alpha, q_bias, t_aa, t_3di, r0, r1, r2, r3, t_bias_u8, has_tb,
            rvq_cb, b62, m3di, go, ge, fs, stop_pen, q_3di_prof, has_prof, rvq_lut, _TCONF_SQRT_LUT,
            H_ring, I_ring, True, bt_strip, 0, dummy_ck, dummy_ck, True, np.float32(0.0), 0, 0,
        )
        outer_H = dummy_ck; outer_I = dummy_ck
    else:
        n_outer = (Lq + TB_SUPER - 1) // TB_SUPER
        outer_H = np.empty((n_outer, 8, Lt + 1), dtype=np.float32)
        outer_I = np.empty((n_outer, 8, Lt + 1), dtype=np.float32)
        best, bi, bj = _fsw3_tb_forward_range_numba(
            0, Lq, Lt, qs_step, q_aa, q_3di, q_alpha, q_bias, t_aa, t_3di, r0, r1, r2, r3, t_bias_u8, has_tb,
            rvq_cb, b62, m3di, go, ge, fs, stop_pen, q_3di_prof, has_prof, rvq_lut, _TCONF_SQRT_LUT,
            H_ring, I_ring, False, bt_strip, TB_SUPER, outer_H, outer_I, True, np.float32(0.0), 0, 0,
        )
    if best <= 0.0 or bj == 0:
        return 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0

    n_in_alloc = 1 if single else min(TB_SUPER // TB_STRIP, (Lq + TB_STRIP - 1) // TB_STRIP)
    inner_H = np.empty((n_in_alloc, 8, Lt + 1), dtype=np.float32)
    inner_I = np.empty((n_in_alloc, 8, Lt + 1), dtype=np.float32)
    loaded_super = 0 if single else -1
    loaded_strip = 0 if single else -1
    strip_i0 = 0

    ci, cj = bi, bj
    q_end = bi; t_end = bj - 1; q_start = bi; t_start = bj - 1
    alen = 0; n_ident = 0; n_mismatch = 0; n_gapopen = 0; n_fs = 0; state = 0
    while ci >= 0 and cj >= 1:
        if not single:
            sup = ci // TB_SUPER
            stp = (ci - sup * TB_SUPER) // TB_STRIP
            if sup != loaded_super:
                sup_i0 = sup * TB_SUPER
                sup_i1 = min(bi + 1, sup_i0 + TB_SUPER)
                H_ring[:, :] = outer_H[sup, :, :]
                I_ring[:, :] = outer_I[sup, :, :]
                _fsw3_tb_forward_range_numba(
                    sup_i0, sup_i1, cj, qs_step, q_aa, q_3di, q_alpha, q_bias, t_aa, t_3di, r0, r1, r2, r3, t_bias_u8, has_tb,
                    rvq_cb, b62, m3di, go, ge, fs, stop_pen, q_3di_prof, has_prof, rvq_lut, _TCONF_SQRT_LUT,
                    H_ring, I_ring, False, bt_strip, TB_STRIP, inner_H, inner_I, False, np.float32(0.0), 0, 0,
                )
                loaded_super = sup
                loaded_strip = -1
            if stp != loaded_strip:
                strip_i0 = sup * TB_SUPER + stp * TB_STRIP
                strip_i1 = min(bi + 1, strip_i0 + TB_STRIP)
                H_ring[:, :] = inner_H[stp, :, :]
                I_ring[:, :] = inner_I[stp, :, :]
                _fsw3_tb_forward_range_numba(
                    strip_i0, strip_i1, cj, qs_step, q_aa, q_3di, q_alpha, q_bias, t_aa, t_3di, r0, r1, r2, r3, t_bias_u8, has_tb,
                    rvq_cb, b62, m3di, go, ge, fs, stop_pen, q_3di_prof, has_prof, rvq_lut, _TCONF_SQRT_LUT,
                    H_ring, I_ring, True, bt_strip, 0, inner_H, inner_I, False, np.float32(0.0), 0, 0,
                )
                loaded_strip = stp
        packed = int(bt_strip[ci - strip_i0, cj])
        if state == 0:
            code = packed & 0x07
            if code == 0:
                break
            if code <= 3:
                q_start = ci; t_start = cj - 1; alen += 1
                if q_aa[ci] == t_aa[cj - 1] and q_aa[ci] < 20:
                    n_ident += 1
                else:
                    n_mismatch += 1
                if code == 2 or code == 3:
                    n_fs += 1; n_gapopen += 1
                step_i = qs_step if code == 1 else (2 if code == 2 else 4)
                if ci < step_i or cj == 1:
                    break
                ci -= step_i; cj -= 1
            elif code == 4:
                n_gapopen += 1; state = 4
            else:
                n_gapopen += 1; state = 5
        elif state == 4:
            q_start = ci; t_start = cj - 1; alen += 1
            keep_e = (packed & 0x08) != 0
            if cj <= 1:
                break
            cj -= 1; state = 4 if keep_e else 0
        else:
            q_start = ci; t_start = cj - 1; alen += 1
            keep_i = (packed & 0x10) != 0
            if ci < qs_step:
                break
            ci -= qs_step; state = 5 if keep_i else 0
    return float(best), q_start, q_end, t_start, t_end, alen, n_ident, n_mismatch, n_gapopen, n_fs


@njit(parallel=True, fastmath=False, cache=True)
def fsw3_traceback_batch_numba(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di, go, ge, fs, stop_pen, q_stride=3, q_3di_prof_flat=_EMPTY_PROF, rvq_lut=_ONES_8,
):
    P = pair_q_idx.shape[0]
    out = np.zeros((P, 9), dtype=np.int32)
    has_tb = t_bias_flat.shape[0] == t_aa_flat.shape[0]
    has_prof = q_3di_prof_flat.shape[0] == q_aa_flat.shape[0]
    empty_tb = np.empty(0, dtype=np.uint8)
    empty_pr = np.empty((0, 20), dtype=np.int8)
    for k in prange(P):
        qi = pair_q_idx[k]; ti = pair_t_idx[k]
        qs = q_offsets[qi] + pair_q_off[k]; qe = qs + pair_q_len[k]
        ts = t_offsets[ti]; te = t_offsets[ti + 1]
        tb_s = t_bias_flat[ts:te] if has_tb else empty_tb
        pr_s = q_3di_prof_flat[qs:qe] if has_prof else empty_pr
        _, a_qs, a_qe, a_ts, a_te, alen, n_id, n_mm, n_go, n_fs = fsw3_traceback_pair_numba(
            q_aa_flat[qs:qe], q_3di_flat[qs:qe], q_alpha_flat[qs:qe], q_bias_flat[qs:qe],
            t_aa_flat[ts:te], t_3di_flat[ts:te], t_rvq_flat[ts:te], tb_s,
            rvq_cb, b62, m3di, go, ge, fs, stop_pen, q_stride, pr_s, rvq_lut,
        )
        out[k, 0] = a_qs; out[k, 1] = a_qe; out[k, 2] = a_ts; out[k, 3] = a_te
        out[k, 4] = alen; out[k, 5] = n_id; out[k, 6] = n_mm; out[k, 7] = n_go; out[k, 8] = n_fs
    return out


from ._native_loader import NATIVE_ABI_VERSION as _NATIVE_ABI_VERSION, check_native_abi as _check_abi, load_native_cpu_lib as _load_cpu_lib, load_native_cuda_lib as _load_cuda_lib

_DUAL_LIB = None
_HAS_CPP_TB = False
_HAS_CPP_FP32 = False
_CPU_DP_IS_INT16 = False
_cand = _load_cpu_lib()
if _cand is not None:
    try:
        _DUAL_LIB = _cand
        _DUAL_LIB.fsw3_dual_int16_avx512.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _DUAL_LIB.fsw3_dual_fp32_scalar_cpp.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _DUAL_LIB.fsw3_v2_traceback_batch_cpp.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _HAS_CPP_TB = True
        _HAS_CPP_FP32 = True
        if hasattr(_DUAL_LIB, "fsw3_trace_box_columns_batch_cpp"):
            _DUAL_LIB.fsw3_trace_box_columns_batch_cpp.argtypes = [
                ctypes.c_int32,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_int32, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            _DUAL_LIB.fsw3_trace_box_columns_batch_cpp.restype = None
        if hasattr(_DUAL_LIB, "parallax_cpu_set_rvq_conf_lut"):
            _DUAL_LIB.parallax_cpu_set_rvq_conf_lut.argtypes = [ctypes.c_void_p]
            _DUAL_LIB.parallax_cpu_set_rvq_conf_lut.restype = None
        _is_i16_fn = getattr(_DUAL_LIB, 'parallax_cpu_dp_is_int16', None)
        if _is_i16_fn is not None:
            _is_i16_fn.restype = ctypes.c_int32
            _CPU_DP_IS_INT16 = bool(_is_i16_fn())
        else:
            _CPU_DP_IS_INT16 = True
    except (OSError, AttributeError):
        _DUAL_LIB = None; _HAS_CPP_TB = False; _HAS_CPP_FP32 = False; _CPU_DP_IS_INT16 = False

_CUDA_LIB = None
_CUDA_TABLES_KEY = {}
_CUDA_SO = Path(__file__).with_name("libparallax_cuda.so")
_cand_cu = _load_cuda_lib()
if _cand_cu is not None:
    try:
        _CUDA_LIB = _cand_cu
        _CUDA_LIB.parallax_cuda_target_bias.argtypes = (
            [ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_double] * 2
            + [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p])
        _CUDA_LIB.parallax_cuda_target_bias.restype = ctypes.c_int
        _CUDA_LIB.parallax_cuda_readonly_to_device.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        _CUDA_LIB.parallax_cuda_readonly_to_device.restype = ctypes.c_int
        _CUDA_LIB.parallax_cuda_upload_tables.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        _CUDA_LIB.parallax_cuda_upload_tables.restype = ctypes.c_int
        if hasattr(_CUDA_LIB, "parallax_cuda_set_rvq_conf_lut"):
            _CUDA_LIB.parallax_cuda_set_rvq_conf_lut.argtypes = [ctypes.c_void_p]
            _CUDA_LIB.parallax_cuda_set_rvq_conf_lut.restype = ctypes.c_int
        if hasattr(_CUDA_LIB, "parallax_cuda_device_l2_sm"):
            _CUDA_LIB.parallax_cuda_device_l2_sm.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            _CUDA_LIB.parallax_cuda_device_l2_sm.restype = ctypes.c_int
        if hasattr(_CUDA_LIB, "parallax_cuda_pack_target_u32"):
            _CUDA_LIB.parallax_cuda_pack_target_u32.argtypes = [
                ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            _CUDA_LIB.parallax_cuda_pack_target_u32.restype = ctypes.c_int
        _CUDA_LIB.parallax_cuda_fsw3_dual.argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _CUDA_LIB.parallax_cuda_fsw3_dual.restype = ctypes.c_int
        if hasattr(_CUDA_LIB, "parallax_cuda_fsw3_transposed"):
            _CUDA_LIB.parallax_cuda_fsw3_transposed.argtypes = _CUDA_LIB.parallax_cuda_fsw3_dual.argtypes + [ctypes.c_void_p]
            _CUDA_LIB.parallax_cuda_fsw3_transposed.restype = ctypes.c_int
        if hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback"):
            _CUDA_LIB.parallax_cuda_fsw3_traceback.argtypes = [
                ctypes.c_int32,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
                ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
            ]
            _CUDA_LIB.parallax_cuda_fsw3_traceback.restype = ctypes.c_int
            if hasattr(_CUDA_LIB, "parallax_cuda_trace_box_columns"):
                _CUDA_LIB.parallax_cuda_trace_box_columns.argtypes = [
                    ctypes.c_int32,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
                    ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ]
                _CUDA_LIB.parallax_cuda_trace_box_columns.restype = ctypes.c_int
            if hasattr(_CUDA_LIB, "parallax_cuda_fsw3_walk"):
                _walk = _CUDA_LIB.parallax_cuda_fsw3_walk
                _walk.argtypes = _CUDA_LIB.parallax_cuda_fsw3_traceback.argtypes + [ctypes.c_void_p]
                _walk.restype = ctypes.c_int
            if hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback_intervals"):
                _intervals = _CUDA_LIB.parallax_cuda_fsw3_traceback_intervals
                _intervals.argtypes = _CUDA_LIB.parallax_cuda_fsw3_traceback.argtypes + [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p,
                ]
                _intervals.restype = ctypes.c_int
            if hasattr(_CUDA_LIB, "parallax_cuda_fold_pairs"):
                _fp_fn = _CUDA_LIB.parallax_cuda_fold_pairs
                _fp_fn.argtypes = [ctypes.c_int64, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 14 + [ctypes.c_double] * 6 + [ctypes.c_void_p] * 4
                _fp_fn.restype = ctypes.c_int
            if hasattr(_CUDA_LIB, "parallax_cuda_pack_profile"):
                _pp_fn = _CUDA_LIB.parallax_cuda_pack_profile
                _pp_fn.argtypes = [ctypes.c_int32] + [ctypes.c_void_p] * 16
                _pp_fn.restype = ctypes.c_int32
            if hasattr(_CUDA_LIB, "parallax_cuda_evo_screen"):
                _es_fn = _CUDA_LIB.parallax_cuda_evo_screen
                _es_fn.argtypes = (
                    [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32]
                    + [ctypes.c_void_p] * 12 + [ctypes.c_int32] + [ctypes.c_void_p] * 9
                    + [ctypes.c_double, ctypes.c_int32] + [ctypes.c_void_p] * 5
                )
                _es_fn.restype = ctypes.c_int32
    except (OSError, AttributeError):
        _CUDA_LIB = None


def _rescore_fp32_subset(
    sat_idx, pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di,
    go, ge, fs, stop_pen, reverse_target, compute_jnt, q_stride,
    q_3di_prof_flat=None,
    go_j: float | None = None, ge_j: float | None = None, fs_j: float | None = None,
):
    pq_s = np.ascontiguousarray(pair_q_idx[sat_idx], dtype=np.int32)
    pt_s = np.ascontiguousarray(pair_t_idx[sat_idx], dtype=np.int32)
    po_s = np.ascontiguousarray(pair_q_off[sat_idx], dtype=np.int32)
    pl_s = np.ascontiguousarray(pair_q_len[sat_idx], dtype=np.int32)
    P_s = len(pq_s)
    g_oj = float(go if go_j is None else go_j)
    g_ej = float(ge if ge_j is None else ge_j)
    f_sj = float(fs if fs_j is None else fs_j)
    if _DUAL_LIB is not None and _HAS_CPP_FP32:
        cb_c = np.ascontiguousarray(rvq_cb, dtype=np.float32)
        b62_c = np.ascontiguousarray(b62, dtype=np.float32)
        m3d_c = np.ascontiguousarray(m3di, dtype=np.float32)
        out_e = np.empty(P_s, dtype=np.float32)
        out_j = np.empty(P_s, dtype=np.float32) if compute_jnt else np.empty(1, dtype=np.float32)
        tb_ptr = t_bias_flat.ctypes.data if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else 0
        pr_c = np.ascontiguousarray(q_3di_prof_flat, dtype=np.int8) if q_3di_prof_flat is not None else None
        pr_ptr = pr_c.ctypes.data if pr_c is not None else 0
        _DUAL_LIB.fsw3_dual_fp32_scalar_cpp(
            int(P_s), pq_s.ctypes.data, pt_s.ctypes.data, po_s.ctypes.data, pl_s.ctypes.data,
            q_offsets.ctypes.data, q_aa_flat.ctypes.data, q_3di_flat.ctypes.data,
            q_alpha_flat.ctypes.data, q_bias_flat.ctypes.data,
            t_offsets.ctypes.data, t_aa_flat.ctypes.data, t_3di_flat.ctypes.data,
            t_rvq_flat.ctypes.data, tb_ptr,
            cb_c.ctypes.data, b62_c.ctypes.data, m3d_c.ctypes.data,
            float(go), float(ge), float(fs), float(stop_pen),
            g_oj, g_ej, f_sj,
            1 if reverse_target else 0, 1 if compute_jnt else 0, int(q_stride),
            pr_ptr, out_e.ctypes.data, out_j.ctypes.data,
        )
        return out_e, (out_j if compute_jnt else np.zeros(P_s, dtype=np.float32))
    tb_arr = t_bias_flat if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else np.empty(0, dtype=np.uint8)
    pr_arr = q_3di_prof_flat if q_3di_prof_flat is not None else _EMPTY_PROF
    z = np.zeros_like(q_alpha_flat)
    se = fsw3_score_batch_numba(
        pq_s, pt_s, po_s, pl_s, q_offsets, q_aa_flat, q_3di_flat, z, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, tb_arr, rvq_cb, b62, m3di,
        go, ge, fs, stop_pen, reverse_target, int(q_stride), _EMPTY_PROF, _ACTIVE_RVQ_CONF_LUT,
    )
    sj = (
        fsw3_score_batch_numba(
            pq_s, pt_s, po_s, pl_s, q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
            t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, tb_arr, rvq_cb, b62, m3di,
            g_oj, g_ej, f_sj, stop_pen, reverse_target, int(q_stride), pr_arr, _ACTIVE_RVQ_CONF_LUT,
        )
        if compute_jnt else np.zeros(P_s, dtype=np.float32)
    )
    return se, sj


def fsw3_dual_score_batch_cpu(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di,
    go, ge, fs, stop_pen, reverse_target, compute_jnt, q_stride: int = 3,
    q_3di_prof_flat=None,
    go_j: float | None = None, ge_j: float | None = None, fs_j: float | None = None,
    force_fp32: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    P = len(pair_q_idx)
    if P == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    g_oj = float(go if go_j is None else go_j)
    g_ej = float(ge if ge_j is None else ge_j)
    f_sj = float(fs if fs_j is None else fs_j)

    if q_stride == 1 or force_fp32:
        return _rescore_fp32_subset(
            np.arange(P, dtype=np.int64), pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
            q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
            t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di,
            go, ge, fs, stop_pen, reverse_target, compute_jnt, int(q_stride), q_3di_prof_flat, g_oj, g_ej, f_sj,
        )

    if _DUAL_LIB is not None:
        rvq_T = np.ascontiguousarray(rvq_cb.reshape(64, 20).T, dtype=np.float32)
        b62_T = np.ascontiguousarray(b62.T, dtype=np.float32)
        m3d_c = np.ascontiguousarray(m3di, dtype=np.float32)
        pq = np.ascontiguousarray(pair_q_idx, dtype=np.int32)
        pt = np.ascontiguousarray(pair_t_idx, dtype=np.int32)
        po = np.ascontiguousarray(pair_q_off, dtype=np.int32)
        pl = np.ascontiguousarray(pair_q_len, dtype=np.int32)
        out_e = np.empty(P, dtype=np.float32)
        out_j = np.empty(P, dtype=np.float32) if compute_jnt else np.empty(1, dtype=np.float32)
        tb_ptr = t_bias_flat.ctypes.data if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else 0
        pr_c = np.ascontiguousarray(q_3di_prof_flat, dtype=np.int8) if q_3di_prof_flat is not None else None
        pr_ptr = pr_c.ctypes.data if pr_c is not None else 0
        _DUAL_LIB.fsw3_dual_int16_avx512(
            int(P), pq.ctypes.data, pt.ctypes.data, po.ctypes.data, pl.ctypes.data,
            q_offsets.ctypes.data, q_aa_flat.ctypes.data, q_3di_flat.ctypes.data,
            q_alpha_flat.ctypes.data, q_bias_flat.ctypes.data,
            t_offsets.ctypes.data, t_aa_flat.ctypes.data, t_3di_flat.ctypes.data,
            t_rvq_flat.ctypes.data, tb_ptr,
            rvq_T.ctypes.data, b62_T.ctypes.data, m3d_c.ctypes.data,
            float(go), float(ge), float(fs), float(stop_pen),
            g_oj, g_ej, f_sj,
            1 if reverse_target else 0, 1 if compute_jnt else 0, pr_ptr,
            out_e.ctypes.data, out_j.ctypes.data,
        )
        out_j_fin = out_j if compute_jnt else np.zeros(P, dtype=np.float32)
        sat = np.nonzero((out_e >= 900.0) | (out_j_fin >= 900.0))[0]
        if len(sat) > 0:
            se_s, sj_s = _rescore_fp32_subset(
                sat, pq, pt, po, pl,
                q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
                t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di,
                go, ge, fs, stop_pen, reverse_target, compute_jnt, 3, pr_c, g_oj, g_ej, f_sj,
            )
            out_e[sat] = se_s
            if compute_jnt:
                out_j_fin[sat] = sj_s
        return out_e, out_j_fin

    tb_arr = t_bias_flat if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else np.empty(0, dtype=np.uint8)
    pr_arr = q_3di_prof_flat if q_3di_prof_flat is not None else _EMPTY_PROF
    z = np.zeros_like(q_alpha_flat)
    se = fsw3_score_batch_numba(
        pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, q_3di_flat, z, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, tb_arr, rvq_cb, b62, m3di,
        go, ge, fs, stop_pen, reverse_target, 3, _EMPTY_PROF, _ACTIVE_RVQ_CONF_LUT,
    )
    sj = (
        fsw3_score_batch_numba(
            pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
            q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
            t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, tb_arr, rvq_cb, b62, m3di,
            g_oj, g_ej, f_sj, stop_pen, reverse_target, 3, pr_arr, _ACTIVE_RVQ_CONF_LUT,
        )
        if compute_jnt else np.zeros(P, dtype=np.float32)
    )
    return se, sj



_ACTIVE_RVQ_CONF_LUT = np.ones(8, dtype=np.float32)
_CUDA_RVQ_LUT_KEY: dict[int, tuple] = {}


def set_rvq_conf_lut(lut8: np.ndarray | None, device=None) -> np.ndarray:
    """Upload the 8-entry target-confidence RVQ shrinkage table to CPU C++ and CUDA."""
    global _ACTIVE_RVQ_CONF_LUT
    arr = np.ones(8, dtype=np.float32) if lut8 is None else np.ascontiguousarray(lut8, dtype=np.float32).reshape(8)
    _ACTIVE_RVQ_CONF_LUT = arr
    if _DUAL_LIB is not None and hasattr(_DUAL_LIB, "parallax_cpu_set_rvq_conf_lut"):
        _DUAL_LIB.parallax_cpu_set_rvq_conf_lut(arr.ctypes.data)
    if _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_set_rvq_conf_lut") and device is not None:
        import torch
        _td = torch.device(device)
        dev_idx = _td.index if _td.index is not None else torch.cuda.current_device()
        key = tuple(float(x) for x in arr)
        if _CUDA_RVQ_LUT_KEY.get(dev_idx) != key:
            with torch.cuda.device(dev_idx):
                rc = _default_stream_only(_CUDA_LIB.parallax_cuda_set_rvq_conf_lut, dev_idx)(arr.ctypes.data)
            if rc != 0:
                raise RuntimeError(f"CUDA rvq_conf_lut upload failed with error {rc}")
            _CUDA_RVQ_LUT_KEY[dev_idx] = key
    return arr

def _ensure_cuda_tables(rvq_cb: np.ndarray, b62: np.ndarray, m3di: np.ndarray, device=None):
    global _CUDA_TABLES_KEY
    dev_idx = torch.cuda.current_device() if device is None else torch.device(device).index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    torch.cuda.set_device(dev_idx)
    key = (rvq_cb.ctypes.data, float(rvq_cb.sum()), float(rvq_cb.flat[0]), b62.ctypes.data, m3di.ctypes.data)
    if _CUDA_TABLES_KEY.get(dev_idx) == key:
        set_rvq_conf_lut(_ACTIVE_RVQ_CONF_LUT, device=dev_idx)
        return
    rvq_T = np.ascontiguousarray(rvq_cb.reshape(64, 20).T, dtype=np.float32)
    b62_T = np.ascontiguousarray(b62.T, dtype=np.float32)
    m3d_c = np.ascontiguousarray(m3di, dtype=np.float32)
    upload = _default_stream_only(_CUDA_LIB.parallax_cuda_upload_tables, dev_idx)
    rc = upload(rvq_T.ctypes.data, b62_T.ctypes.data, m3d_c.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"CUDA constant-table upload failed with error {rc}")
    _CUDA_TABLES_KEY[dev_idx] = key
    set_rvq_conf_lut(_ACTIVE_RVQ_CONF_LUT, device=dev_idx)


_CUDA_DEV_PROPS = {}


def _get_cuda_l2_sm(dev_idx: int) -> tuple[int, int]:
    v = _CUDA_DEV_PROPS.get(dev_idx)
    if v is not None:
        return v
    l2 = ctypes.c_int32(0)
    sm = ctypes.c_int32(0)
    if _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_device_l2_sm"):
        _CUDA_LIB.parallax_cuda_device_l2_sm(ctypes.byref(l2), ctypes.byref(sm))
    res = (max(4 * 1024 * 1024, int(l2.value)), max(1, int(sm.value)))
    _CUDA_DEV_PROPS[dev_idx] = res
    return res


def _get_cuda_cursor(dev_idx: int, dev) -> torch.Tensor:
    return torch.zeros(1, dtype=torch.int32, device=dev)


def _default_stream_only(fn, device):
    """Order a legacy CUDA entry point between its producer and consumer.

    These entry points enqueue work on stream zero. Other kernels accept the
    current stream as an argument. A permutation or output scatter on a
    nonblocking stream is not implicitly synchronized with legacy work.
    """
    stream = torch.cuda.current_stream(device)
    if stream.cuda_stream == 0:
        return fn
    default = torch.cuda.default_stream(device)

    def ordered(*args):
        default.wait_stream(stream)
        try:
            return fn(*args)
        finally:
            stream.wait_stream(default)

    return ordered


def _score_plan(fields, offsets, transpose):
    """Order independent matrices by solver, border storage, then work.

    The two most significant bits distinguish three disjoint classes.
    The remaining 62 suffice for the product of two signed int32 lengths.
    A permutation changes neither arithmetic nor the order returned.
    """
    pq, pt, po, pl = fields
    idx = pt.long()
    lt = offsets.index_select(0, idx + 1) - offsets.index_select(0, idx)
    del idx
    cta = lt > 4096
    crosses = (pl > 9 * 32) & ~cta if transpose else torch.zeros_like(cta)
    wide = crosses & (lt > 1024)
    narrow = ~(wide | cta)
    params = torch.stack((narrow.sum(), wide.sum(),
                          torch.where(crosses & narrow, lt, 0).amax(),
                          torch.where(wide, lt, 0).amax(), torch.where(cta, pl, 0).amax() if transpose else pl.amax()))
    work = lt * pl
    work.add_(narrow, alpha=1 << 62).add_(cta, alpha=-(1 << 62))
    del lt, cta, wide, narrow, crosses
    order = torch.argsort(work, descending=True, stable=True)
    a, b, nx, wx, nq = params.tolist()
    layout = [(0, a, False, nx), (a, a+b, False, wx), (a+b, len(pl), True, 0)]
    return order, [(start, end, big, max(16, nq + 4) if big or not transpose else max(1, nt))
                   for start, end, big, nt in layout if end > start]


def _score_plan_host(fields, offsets, transpose):
    _, pt, _, pl = fields
    lt = offsets[pt + 1] - offsets[pt]
    cta = lt > 4096
    crosses = (pl > 9 * 32) & ~cta if transpose else np.zeros_like(cta)
    wide = crosses & (lt > 1024)
    cells = pl * lt
    for mask, big in ((~(wide | cta), False), (wide, False), (cta, True)):
        rows = np.flatnonzero(mask)
        if len(rows):
            extent = (int(lt[mask & crosses].max(initial=1)) if transpose and not big
                      else max(16, int(pl[rows].max()) + 4))
            yield rows[np.argsort(-cells[rows], kind='stable')], big, extent


def fsw3_dual_score_batch_cuda(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_gpu: dict, t_gpu: dict, rvq_cb, b62, m3di,
    go, ge, fs, stop_pen, reverse_target, compute_jnt,
    q_stride: int = 3, cpu_arrays: dict | None = None,
    t_offsets_cpu: np.ndarray | None = None,
    go_j: float | None = None, ge_j: float | None = None, fs_j: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    P = len(pair_q_idx)
    if P == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    g_oj = float(go if go_j is None else go_j)
    g_ej = float(ge if ge_j is None else ge_j)
    f_sj = float(fs if fs_j is None else fs_j)
    dev = q_gpu["q_aa"].device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    torch.cuda.set_device(dev_idx)
    _ensure_cuda_tables(rvq_cb, b62, m3di, device=dev)
    _, sm_count = _get_cuda_l2_sm(dev_idx)
    cursor = _get_cuda_cursor(dev_idx, dev)

    pq_np = np.ascontiguousarray(pair_q_idx, dtype=np.int32)
    pt_np = np.ascontiguousarray(pair_t_idx, dtype=np.int32)
    po_np = np.ascontiguousarray(pair_q_off, dtype=np.int32)
    pl_np = np.ascontiguousarray(pair_q_len, dtype=np.int32)

    tb_ptr = t_gpu["t_bias"].data_ptr() if (t_gpu["t_bias"] is not None and t_gpu["t_bias"].numel() > 0) else 0
    qp_t = q_gpu.get("q_3di_prof")
    qp_ptr = qp_t.data_ptr() if (qp_t is not None and qp_t.numel() > 0) else 0

    if not (go >= ge and g_oj >= g_ej):
        raise ValueError(f"CUDA affine gap scan requires go >= ge (got evo=({go},{ge}), joint=({g_oj},{g_ej}))")
    # Only the host fallback needs a host copy of target offsets. For
    # large batches the matrix labels and permutation stay on the device.
    _can_tr = (hasattr(_CUDA_LIB, "parallax_cuda_fsw3_transposed")
               and q_stride in (1, 3) and min(ge, g_ej, fs, f_sj) >= 0 and stop_pen <= 0 and qp_ptr % 4 == 0)
    fields = pq_np, pt_np, po_np, pl_np
    def send(x):
        return torch.from_numpy(x).to(dev, non_blocking=True)
    resident = None
    if P >= 65536:
        try:
            device_fields = tuple(map(send, fields))
            perm, slabs = _score_plan(device_fields, t_gpu['t_offsets'], _can_tr)
            resident = (device_fields, perm)
        except torch.cuda.OutOfMemoryError:
            device_fields = None
    if resident is not None:
        plans = ((perm[a:b], big, extent) for a, b, big, extent in slabs)
        oe_all = torch.empty(P, dtype=torch.float32, device=dev)
        oj_all = torch.empty_like(oe_all) if compute_jnt else None
    else:
        if t_offsets_cpu is None and cpu_arrays is not None:
            t_offsets_cpu = cpu_arrays.get('t_offsets')
        if t_offsets_cpu is None:
            t_offsets_cpu = t_gpu['t_offsets'].cpu().numpy()
        plans = _score_plan_host(fields, t_offsets_cpu, _can_tr)
        out_e = np.empty(P, dtype=np.float32)
        if compute_jnt:
            out_j = np.empty_like(out_e)
    for order, use_cta, max_lq in plans:
        use_transpose = _can_tr and not use_cta
        Ps = len(order)
        if resident is not None:
            pq_s, pt_s, po_s, pl_s = (x.index_select(0, order) for x in device_fields)
        else:
            pq_s, pt_s, po_s, pl_s = (send(x[order]) for x in fields)
        if use_cta:
            n_blocks = min(sm_count * 2, Ps)
            bnd_buf = torch.empty((n_blocks, max_lq * 2, 2), dtype=torch.float32, device=dev)
        else:
            n_blocks = min(sm_count * 8, max(32, (Ps + 7) // 8))
            if use_transpose:
                need = (4 if q_stride != 1 else 1) * max_lq
                free_b, _ = torch.cuda.mem_get_info(dev_idx)
                budget_b = min(256 * 1024 * 1024, max(32 * 1024 * 1024, int(free_b // 6)))
                per_row = 8 * 16 * (4 if q_stride != 1 else 1)
                budget_b = min(budget_b, n_blocks * 1024 * per_row)
                max_nb = max(1, budget_b // max(1, 8 * need * 16))
                n_blocks = min(n_blocks, max_nb)
                max_lq = need
            bnd_buf = torch.empty((n_blocks * 8, max_lq * 2, 2), dtype=torch.float32, device=dev)
        oe_g = torch.empty(Ps, dtype=torch.float32, device=dev)
        oj_g = torch.empty(Ps, dtype=torch.float32, device=dev) if compute_jnt else torch.empty(1, dtype=torch.float32, device=dev)
        score = (_CUDA_LIB.parallax_cuda_fsw3_transposed if use_transpose else
                 _default_stream_only(_CUDA_LIB.parallax_cuda_fsw3_dual, dev))
        rc = score(
            int(Ps), pq_s.data_ptr(), pt_s.data_ptr(), po_s.data_ptr(), pl_s.data_ptr(),
            q_gpu["s_offsets"].data_ptr(), q_gpu["q_aa"].data_ptr(), q_gpu["q_3di"].data_ptr(),
            q_gpu["q_alpha"].data_ptr(), q_gpu["q_bias"].data_ptr(),
            t_gpu["t_offsets"].data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
            t_gpu["t_rvq"].data_ptr(), tb_ptr,
            bnd_buf.data_ptr(), int(max_lq), int(n_blocks), cursor.data_ptr(), 1 if use_cta else 0,
            float(go), float(ge), float(fs), float(stop_pen),
            g_oj, g_ej, f_sj,
            1 if reverse_target else 0, 1 if compute_jnt else 0, int(q_stride),
            qp_ptr, oe_g.data_ptr(), oj_g.data_ptr(),
            *((torch.cuda.current_stream(dev).cuda_stream,) if use_transpose else ()),
        )
        if rc != 0:
            raise RuntimeError(f"CUDA fsw3_dual kernel launch failed with error {rc}")
        del bnd_buf, pq_s, pt_s, po_s, pl_s
        if resident is not None:
            oe_all.scatter_(0, order, oe_g)
            if compute_jnt:
                oj_all.scatter_(0, order, oj_g)
        else:
            out_e[order] = oe_g.cpu().numpy()
            if compute_jnt:
                out_j[order] = oj_g.cpu().numpy()
        del oe_g, oj_g
    if resident is not None:
        out_e = oe_all.cpu().numpy()
        if compute_jnt:
            out_j = oj_all.cpu().numpy()
    if not compute_jnt:
        out_j = np.zeros(P, dtype=np.float32)

    if cpu_arrays is not None:
        sat = np.nonzero(~np.isfinite(out_e) | ~np.isfinite(out_j))[0]
        if len(sat) > 0:
            se_s, sj_s = _rescore_fp32_subset(
                sat, pq_np, pt_np, po_np, pl_np,
                cpu_arrays["q_offsets"], cpu_arrays["q_aa"], cpu_arrays["q_3di"],
                cpu_arrays["q_alpha"], cpu_arrays["q_bias"],
                cpu_arrays["t_offsets"], cpu_arrays["t_aa"], cpu_arrays["t_3di"],
                cpu_arrays["t_rvq"], cpu_arrays["t_bias"], rvq_cb, b62, m3di,
                go, ge, fs, stop_pen, reverse_target, compute_jnt, q_stride,
                cpu_arrays.get("q_3di_prof"), g_oj, g_ej, f_sj,
            )
            out_e[sat] = se_s
            if compute_jnt:
                out_j[sat] = sj_s
    return out_e, out_j

def fsw3_traceback_batch_fast(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat, rvq_cb, b62, m3di,
    go, ge, fs, stop_pen, q_stride: int = 3, q_3di_prof_flat=None,
) -> np.ndarray:
    P = len(pair_q_idx)
    if P == 0:
        return np.zeros((0, 9), dtype=np.int32)
    if _DUAL_LIB is not None and _HAS_CPP_TB:
        rvq_T = np.ascontiguousarray(rvq_cb.reshape(64, 20).T, dtype=np.float32)
        b62_T = np.ascontiguousarray(b62.T, dtype=np.float32)
        m3d_c = np.ascontiguousarray(m3di, dtype=np.float32)
        pq = np.ascontiguousarray(pair_q_idx, dtype=np.int32)
        pt = np.ascontiguousarray(pair_t_idx, dtype=np.int32)
        po = np.ascontiguousarray(pair_q_off, dtype=np.int32)
        pl = np.ascontiguousarray(pair_q_len, dtype=np.int32)
        out_tb = np.zeros((P, 9), dtype=np.int32)
        tb_ptr = t_bias_flat.ctypes.data if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else 0
        pr_c = np.ascontiguousarray(q_3di_prof_flat, dtype=np.int8) if q_3di_prof_flat is not None else None
        pr_ptr = pr_c.ctypes.data if pr_c is not None else 0
        _DUAL_LIB.fsw3_v2_traceback_batch_cpp(
            int(P), pq.ctypes.data, pt.ctypes.data, po.ctypes.data, pl.ctypes.data,
            q_offsets.ctypes.data, q_aa_flat.ctypes.data, q_3di_flat.ctypes.data,
            q_alpha_flat.ctypes.data, q_bias_flat.ctypes.data,
            t_offsets.ctypes.data, t_aa_flat.ctypes.data, t_3di_flat.ctypes.data,
            t_rvq_flat.ctypes.data, tb_ptr,
            rvq_T.ctypes.data, b62_T.ctypes.data, m3d_c.ctypes.data,
            float(go), float(ge), float(fs), float(stop_pen), int(q_stride),
            pr_ptr, out_tb.ctypes.data,
        )
        return out_tb
    tb_arr = t_bias_flat if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else np.empty(0, dtype=np.uint8)
    pr_arr = q_3di_prof_flat if q_3di_prof_flat is not None else _EMPTY_PROF
    return fsw3_traceback_batch_numba(
        pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, tb_arr, rvq_cb, b62, m3di,
        go, ge, fs, stop_pen, int(q_stride), pr_arr, _ACTIVE_RVQ_CONF_LUT,
    )


def _trace_plan(order, pl, lt, workers, use_cta, s_chk_strips, step):
    # One first-wave pair per active worker; the entire tail fits every slot so workers drain it safely.
    q, t = pl[order].astype(np.int64), lt[order]
    limit = np.iinfo(np.int32).max
    if len(order) > limit or q.max() > limit - 31 or t.max() > limit - 1023:
        raise OverflowError("CUDA traceback requires 32-bit task and strip indices")
    span = 1024 if use_cta else s_chk_strips * 32
    tape = span if use_cta else np.minimum(span, ((t + 63) // 64) * 64)
    checks = np.maximum(0, (t - 1) // span)
    rows = checks + (0 if use_cta else 1)
    size = np.where((q >= step) & (t > 0), q * (tape + 8 * rows), 0)
    active = min(workers, len(order))
    if active < len(order):
        cut = len(order) - active
        pivot = np.partition(size, cut)[cut]
        first = size > pivot
        first[np.flatnonzero(size == pivot)[:active - int(first.sum())]] = True
        order = np.concatenate((order[first], order[~first]))
        size = size[first]
    starts = np.empty(active + 1, dtype=np.int64)
    starts[0] = 0
    np.cumsum(size, out=starts[1:])
    if np.any(starts[1:] < starts[:-1]):
        raise OverflowError("CUDA traceback scratch size overflow")
    return order, starts


def fsw3_traceback_batch_cuda(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_gpu: dict, t_gpu: dict, t_offsets_cpu: np.ndarray, rvq_cb, b62, m3di,
    go, ge, fs, stop_pen, use_jnt: bool, q_stride: int = 3,
) -> np.ndarray:
    import math
    P = len(pair_q_idx)
    if P == 0:
        return np.zeros((0, 9), dtype=np.int32)
    dev = q_gpu["q_aa"].device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    torch.cuda.set_device(dev_idx)
    _ensure_cuda_tables(rvq_cb, b62, m3di, device=dev)
    _, sm_count = _get_cuda_l2_sm(dev_idx)
    cursor = _get_cuda_cursor(dev_idx, dev)

    pq_np = np.ascontiguousarray(pair_q_idx, dtype=np.int32)
    pt_np = np.ascontiguousarray(pair_t_idx, dtype=np.int32)
    po_np = np.ascontiguousarray(pair_q_off, dtype=np.int32)
    pl_np = np.ascontiguousarray(pair_q_len, dtype=np.int32)
    lt_np = (t_offsets_cpu[pt_np + 1] - t_offsets_cpu[pt_np]).astype(np.int64)
    cells = pl_np.astype(np.int64) * lt_np

    out_tb = np.zeros((P, 9), dtype=np.int32)
    tb_ptr = t_gpu["t_bias"].data_ptr() if (t_gpu["t_bias"] is not None and t_gpu["t_bias"].numel() > 0) else 0
    qp_t = q_gpu.get("q_3di_prof")
    qp_ptr = qp_t.data_ptr() if (qp_t is not None and qp_t.numel() > 0) else 0
    free_b, _ = torch.cuda.mem_get_info(dev_idx)
    budget_b = max(64 * 1024 * 1024, min(free_b // 4, 1536 * 1024 * 1024))

    if not (go >= ge):
        raise ValueError(f"CUDA affine gap scan requires go >= ge (got ({go},{ge}))")
    cta_mask = lt_np > 4096
    walk = getattr(_CUDA_LIB, "parallax_cuda_fsw3_walk", None)
    # A unit-step local path fits the two-word summary if both spans are at
    # most 4096. Other lengths and translated inputs retain the same tiled
    # pointer walk. Both walk the exact tie-broken path, not a score proxy.
    eligible = (walk is not None and q_stride == 1 and ge >= 0 and stop_pen <= 0 and qp_ptr % 4 == 0)
    compact = (pl_np <= 4096) & ~cta_mask if eligible else np.zeros(P, dtype=bool)
    for use_walk, use_cta, subset in ((True, False, compact), (False, False, ~compact & ~cta_mask), (False, True, cta_mask)):
        idx_sub = np.flatnonzero(subset)
        Ps = len(idx_sub)
        if Ps == 0:
            continue
        order = idx_sub[torch.argsort(torch.from_numpy(cells[idx_sub]).to(dev), descending=True, stable=True).cpu().numpy()] if Ps >= 65536 else idx_sub[np.argsort(-cells[idx_sub], kind="mergesort")]
        max_lq = max(16, int(pl_np[order].max()) + 4)
        max_lt = max(1, int(lt_np[order].max()))

        if use_walk:
            max_lq = max_lt
            s_chk_strips = max_ckpts = 0
            # Two 12-byte path records per target coordinate in each warp.
            work_bytes = 24 * max_lt
            n_blocks = max(1, min(sm_count * 4, budget_b // (8 * work_bytes), (Ps + 7) // 8))
        elif use_cta:
            s_chk_strips = 32
            max_ckpts = max(1, (max_lt - 1) // 1024)
            per_blk_b = max_lq * (max_ckpts * 8 + 1024)
            n_blocks = max(1, min(sm_count * 2, Ps, budget_b // max(1, per_blk_b)))
        else:
            # Memory-optimal O(sqrt(Lt)) Griewank checkpoint stride; widen to single-pass (up to 32 strips = 1024 AA)
            # when ample VRAM is free so 95%+ of Swiss-Prot targets avoid a 2nd recompute pass (100% bit-exact!).
            s_chk_strips = max(8, int(math.ceil(math.sqrt(max_lt * 8.0) / 32.0)))
            s_one = min(32, max(s_chk_strips, (min(max_lt, 1024) + 31) // 32))
            if s_one > s_chk_strips:
                _s_chk_try = s_one * 32
                _mc_try = max(1, (max_lt - 1) // _s_chk_try)
                _pw_try = max_lq * (8 + _mc_try * 8 + _s_chk_try)
                if budget_b // max(1, _pw_try * 8) >= sm_count * 4:
                    s_chk_strips = s_one
            s_chk = s_chk_strips * 32
            max_ckpts = max(1, (max_lt - 1) // s_chk)
            per_warp_b = max_lq * (8 + max_ckpts * 8 + s_chk)
            max_blocks = max(1, budget_b // max(1, per_warp_b * 8))
            n_blocks = max(1, min(sm_count * 4, max_blocks, (Ps + 7) // 8))

        workers = n_blocks if use_cta else n_blocks * 8
        intervals = getattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback_intervals", None)
        if use_walk:
            scratch = torch.empty(workers * work_bytes, dtype=torch.uint8, device=dev)
            offsets = None
            buffers = (scratch.data_ptr(), 0, 0)
            extra = (torch.cuda.current_stream(dev).cuda_stream,)
            launch_trace = walk
        elif intervals is not None:
            # With per-pair interval scratch, widen to single-pass (up to 24 strips = 768 AA) whenever actual scratch fits budget_b!
            if (not use_cta) and s_chk_strips < 24 and max_lt > s_chk_strips * 32:
                s_try = min(24, max(s_chk_strips, (min(max_lt, 768) + 31) // 32))
                ord_try, st_try = _trace_plan(order, pl_np, lt_np, workers, False, s_try, 1 if q_stride == 1 else 3)
                if int(st_try[-1]) <= budget_b:
                    s_chk_strips = s_try
                    max_ckpts = max(1, (max_lt - 1) // (s_chk_strips * 32))
                    order, starts = ord_try, st_try
                else:
                    order, starts = _trace_plan(order, pl_np, lt_np, workers, False, s_chk_strips, 1 if q_stride == 1 else 3)
            else:
                order, starts = _trace_plan(order, pl_np, lt_np, workers, use_cta, s_chk_strips, 1 if q_stride == 1 else 3)
            scratch = torch.empty(int(starts[-1]), dtype=torch.uint8, device=dev)
            offsets = torch.from_numpy(starts).to(dev, non_blocking=True)
            buffers = (0, 0, 0)
            extra = (scratch.data_ptr(), offsets.data_ptr(), int(len(starts) - 1), int(scratch.numel()), torch.cuda.current_stream(dev).cuda_stream)
            launch_trace = intervals
        else:
            bnd_buf = (torch.empty(1, dtype=torch.float32, device=dev) if use_cta else
                       torch.empty((workers, max_lq, 2), dtype=torch.float32, device=dev))
            ckpt_buf = torch.empty((workers, max_ckpts, max_lq, 2), dtype=torch.float32, device=dev)
            bt_buf = torch.empty((workers, max_lq, s_chk_strips * 32), dtype=torch.uint8, device=dev)
            buffers = (bnd_buf.data_ptr(), ckpt_buf.data_ptr(), bt_buf.data_ptr())
            extra = ()
            launch_trace = _default_stream_only(_CUDA_LIB.parallax_cuda_fsw3_traceback, dev)
        if Ps >= 65536:
            ord_g = torch.from_numpy(order).to(dev, dtype=torch.int64, non_blocking=True)
            pq_g = torch.from_numpy(pq_np).to(dev, non_blocking=True).index_select(0, ord_g)
            pt_g = torch.from_numpy(pt_np).to(dev, non_blocking=True).index_select(0, ord_g)
            po_g = torch.from_numpy(po_np).to(dev, non_blocking=True).index_select(0, ord_g)
            pl_g = torch.from_numpy(pl_np).to(dev, non_blocking=True).index_select(0, ord_g)
        else:
            ord_g = None
            pq_g = torch.from_numpy(pq_np[order]).to(dev, non_blocking=True)
            pt_g = torch.from_numpy(pt_np[order]).to(dev, non_blocking=True)
            po_g = torch.from_numpy(po_np[order]).to(dev, non_blocking=True)
            pl_g = torch.from_numpy(pl_np[order]).to(dev, non_blocking=True)
        out_g = torch.empty((Ps, 9), dtype=torch.int32, device=dev)
        rc = launch_trace(
            int(Ps), pq_g.data_ptr(), pt_g.data_ptr(), po_g.data_ptr(), pl_g.data_ptr(),
            q_gpu["s_offsets"].data_ptr(), q_gpu["q_aa"].data_ptr(), q_gpu["q_3di"].data_ptr(),
            q_gpu["q_alpha"].data_ptr(), q_gpu["q_bias"].data_ptr(),
            t_gpu["t_offsets"].data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
            t_gpu["t_rvq"].data_ptr(), tb_ptr,
            *buffers,
            int(max_lq), int(s_chk_strips), int(max_ckpts), int(n_blocks),
            cursor.data_ptr(), 1 if use_cta else 0,
            float(go), float(ge), float(fs), float(stop_pen),
            1 if use_jnt else 0, int(q_stride), qp_ptr, out_g.data_ptr(), *extra,
        )
        if rc != 0:
            raise RuntimeError(f"CUDA traceback kernel launch failed with error {rc}")
        if ord_g is not None and Ps == P:
            if use_walk or intervals is not None:
                if bool((out_g[:, 4] < 0).any().item()):
                    del scratch, offsets
                    raise RuntimeError("CUDA traceback scratch size mismatch")
                del scratch, offsets
            else:
                del bnd_buf, ckpt_buf, bt_buf
            out_uns = torch.empty((P, 9), dtype=torch.int32, device=dev)
            out_uns.scatter_(0, ord_g.unsqueeze(1).expand(-1, 9), out_g)
            out_tb = out_uns.cpu().numpy()
        else:
            host = out_g.cpu().numpy()
            if use_walk or intervals is not None:
                del scratch, offsets
                if (host[:, 4] < 0).any():
                    raise RuntimeError("CUDA traceback scratch size mismatch")
            else:
                del bnd_buf, ckpt_buf, bt_buf
            out_tb[order] = host
    return out_tb


def fsw3_trace_box_columns_batch_fast(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len, pair_t_off, pair_t_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat,
    rvq_cb, b62, m3di, go: float, ge: float, fs: float, stop_pen: float,
    q_stride: int = 1, q_3di_prof_flat=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """OpenMP C++ batch bounding-box column aligner with vectorized bounds validation."""
    pq = np.ascontiguousarray(pair_q_idx, dtype=np.int32)
    pt = np.ascontiguousarray(pair_t_idx, dtype=np.int32)
    pqo = np.ascontiguousarray(pair_q_off, dtype=np.int32)
    pql = np.ascontiguousarray(pair_q_len, dtype=np.int32)
    pto = np.ascontiguousarray(pair_t_off, dtype=np.int32)
    ptl = np.ascontiguousarray(pair_t_len, dtype=np.int32)
    P = int(len(pq))
    if not (len(pt) == P and len(pqo) == P and len(pql) == P and len(pto) == P and len(ptl) == P):
        raise ValueError("Box traceback pair arrays must all have equal length P.")
    if P == 0:
        z64 = np.zeros(1, dtype=np.int64)
        z32 = np.empty(0, dtype=np.int32)
        return z64, z32, z32, z32

    qo = np.ascontiguousarray(q_offsets, dtype=np.int64)
    ha_toff = t_offsets if (t_offsets.dtype == np.int64 and t_offsets.flags.c_contiguous) else np.ascontiguousarray(t_offsets, dtype=np.int64)
    n_q_seqs = int(len(qo)) - 1
    n_t_seqs = int(len(ha_toff)) - 1
    if n_q_seqs <= 0 or n_t_seqs <= 0:
        raise ValueError("Empty q_offsets or t_offsets in fsw3_trace_box_columns_batch_fast.")
    if np.any(pq < 0) or np.any(pq >= n_q_seqs) or np.any(pt < 0) or np.any(pt >= n_t_seqs):
        raise ValueError("Out-of-range query or target index in fsw3_trace_box_columns_batch_fast.")
    if np.any(pqo < 0) or np.any(pql < 0) or np.any(pto < 0) or np.any(ptl < 0):
        raise ValueError("Negative box offset or length in fsw3_trace_box_columns_batch_fast.")
    q_seq_lens = qo[pq + 1] - qo[pq]
    t_seq_lens = ha_toff[pt + 1] - ha_toff[pt]
    if np.any(pqo.astype(np.int64) + pql.astype(np.int64) > q_seq_lens):
        raise ValueError("Query bounding box exceeds query sequence bounds.")
    if np.any(pto.astype(np.int64) + ptl.astype(np.int64) > t_seq_lens):
        raise ValueError("Target bounding box exceeds target sequence bounds.")

    qa = np.ascontiguousarray(q_aa_flat, dtype=np.uint8)
    q3 = np.ascontiguousarray(q_3di_flat, dtype=np.uint8)
    qal = np.ascontiguousarray(q_alpha_flat, dtype=np.float32)
    qbi = np.ascontiguousarray(q_bias_flat, dtype=np.float32)
    ta = t_aa_flat if (t_aa_flat.dtype == np.uint8 and t_aa_flat.flags.c_contiguous) else np.ascontiguousarray(t_aa_flat, dtype=np.uint8)
    t3 = t_3di_flat if (t_3di_flat.dtype == np.uint8 and t_3di_flat.flags.c_contiguous) else np.ascontiguousarray(t_3di_flat, dtype=np.uint8)
    tr = t_rvq_flat if (t_rvq_flat.dtype == np.uint16 and t_rvq_flat.flags.c_contiguous) else np.ascontiguousarray(t_rvq_flat, dtype=np.uint16)
    if int(qo[-1]) > len(qa) or int(qo[-1]) > len(q3) or int(qo[-1]) > len(qal) or int(qo[-1]) > len(qbi):
        raise ValueError("q_offsets[-1] exceeds flat query buffer length.")
    if int(ha_toff[-1]) > len(ta) or int(ha_toff[-1]) > len(t3) or int(ha_toff[-1]) > len(tr):
        raise ValueError("t_offsets[-1] exceeds flat target buffer length.")

    if not (_HAS_CPP_TB and _DUAL_LIB is not None and hasattr(_DUAL_LIB, "fsw3_trace_box_columns_batch_cpp")):
        return None

    has_tb = (t_bias_flat is not None and len(t_bias_flat) == len(t3))
    tb_ptr = ctypes.c_void_p(0)
    tb_keep = None
    if has_tb:
        tb_keep = t_bias_flat if (t_bias_flat.dtype == np.uint8 and t_bias_flat.flags.c_contiguous) else np.ascontiguousarray(t_bias_flat, dtype=np.uint8)
        tb_ptr = ctypes.c_void_p(tb_keep.ctypes.data)

    rvq_T = np.ascontiguousarray(rvq_cb.reshape(64, 20).T, dtype=np.float32)
    b62_T = np.ascontiguousarray(b62[:20, :20].T, dtype=np.float32)
    m3di_c = np.ascontiguousarray(m3di[:20, :20], dtype=np.float32)
    qp_ptr = ctypes.c_void_p(0)
    qp_keep = None
    if q_3di_prof_flat is not None and len(q_3di_prof_flat) == len(qa):
        qp_keep = q_3di_prof_flat if (q_3di_prof_flat.dtype == np.int8 and q_3di_prof_flat.flags.c_contiguous) else np.ascontiguousarray(q_3di_prof_flat, dtype=np.int8)
        qp_ptr = ctypes.c_void_p(qp_keep.ctypes.data)

    caps = np.maximum(1, np.minimum(pql, ptl)).astype(np.int64)
    col_off = np.zeros(P + 1, dtype=np.int64)
    np.cumsum(caps, out=col_off[1:])
    tot_cap = int(col_off[-1])
    col_cnt = np.zeros(P, dtype=np.int32)
    out_qp = np.empty(tot_cap, dtype=np.int32)
    out_tp = np.empty(tot_cap, dtype=np.int32)

    _DUAL_LIB.fsw3_trace_box_columns_batch_cpp(
        int(P),
        pq.ctypes.data, pt.ctypes.data, pqo.ctypes.data, pql.ctypes.data, pto.ctypes.data, ptl.ctypes.data,
        qo.ctypes.data, qa.ctypes.data, q3.ctypes.data, qal.ctypes.data, qbi.ctypes.data,
        ha_toff.ctypes.data, ta.ctypes.data, t3.ctypes.data, tr.ctypes.data, tb_ptr,
        rvq_T.ctypes.data, b62_T.ctypes.data, m3di_c.ctypes.data,
        float(go), float(ge), float(fs), float(stop_pen),
        int(q_stride), qp_ptr,
        col_off.ctypes.data, col_cnt.ctypes.data, out_qp.ctypes.data, out_tp.ctypes.data,
    )
    return col_off, col_cnt, out_qp, out_tp


class _ProfileColumns(NamedTuple):
    offsets: np.ndarray
    columns: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _pack_profile(fn, pt, off, gpu_counts, q, t, targets, confidence, order, counts):
    """Restore seed order, gathering only aligned residues, not the whole DB."""
    dev = pt.device
    new_off = np.zeros(len(counts)+1, np.int64)
    new_off[order+1] = np.maximum(counts, 0)
    np.cumsum(new_off, out=new_off)
    n = int(new_off[-1])
    dst = torch.from_numpy(new_off[order]).to(dev)
    lut = torch.from_numpy(confidence).to(dev)
    result = tuple(torch.empty(n, device=dev, dtype=dt)
                   for dt in (torch.int32, torch.uint8, torch.uint8, torch.float32))
    bad = torch.zeros(1, device=dev, dtype=torch.int32)
    args = (pt, off, gpu_counts, dst, q, t, targets['t_offsets'], targets['t_aa'], targets['t_3di'], lut, *result, bad)
    # argtypes/restype bound once at _CUDA_LIB init
    rc = fn(len(counts), *(a.data_ptr() for a in args), torch.cuda.current_stream(dev).cuda_stream)
    if rc or int(bad.item()):
        raise RuntimeError(f'Invalid GPU profile gather ({rc})')
    return _ProfileColumns(new_off, tuple(a.cpu().numpy() for a in result))


def _box_schedule(cells, lengths, sm_count, budget):
    """Group sorted boxes until the reusable wavefront arena saturates the device.

    A percentile cut forces some alignments back to the host in almost every
    batch, paging in the whole target index even if the device has ample room.
    Dispatch disjoint size classes instead. Each worker needs a byte per cell
    and two border rows of 8 FP32 values per target position. A single box
    exceeding a block's entire budget still uses the exact CPU implementation.
    """
    strides = lengths.astype(np.int64) + 1
    required = cells + strides * 64
    order = np.argsort(-required, kind="stable")
    sizes = required[order]
    jobs = []
    first, n = 0, len(order)
    while first < n:
        bound = int(sizes[first])
        if 4 * bound > budget or strides[order[first]] >= 2**31:
            first += 1
            continue
        floor = max(bound // 2, budget // (16 * sm_count))
        end = n if bound <= floor else int(np.searchsorted(-sizes, -floor))
        while True:
            rows = order[first:end]
            stride = int(strides[rows].max())
            cap = int(cells[rows].max())
            block_bytes = 4 * (cap + 64 * stride)
            if block_bytes <= budget:
                break
            # The two maxima can belong to distinct boxes. A singleton fits
            # by construction; no alignment is split across launches.
            end = first + (end - first) // 2
        blocks = min(4 * sm_count, (end - first + 3) // 4, budget // block_bytes)
        jobs.append((first, end, stride, cap, blocks, blocks * block_bytes))
        first = end
    return order, jobs


def fsw3_trace_box_columns_batch_cuda(
    pair_q_idx: np.ndarray, pair_t_idx: np.ndarray,
    pair_q_off: np.ndarray, pair_q_len: np.ndarray,
    pair_t_off: np.ndarray, pair_t_len: np.ndarray,
    q_gpu: dict, t_gpu: dict,
    rvq_cb: np.ndarray, b62: np.ndarray, m3di: np.ndarray,
    go: float, ge: float, fs: float, stop_pen: float,
    q_stride: int = 3,
    cpu_fallback_args: tuple | None = None,
    pack_confidence: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | _ProfileColumns | None:
    """GPU warp-parallel bounding-box aligned-column traceback (bit-exact twin of fsw3_trace_box_columns_batch_fast)."""
    if _CUDA_LIB is None or not hasattr(_CUDA_LIB, "parallax_cuda_trace_box_columns"):
        return None
    if go < ge or ge <= 0.0:
        return None
    P = len(pair_q_idx)
    if P == 0:
        return (
            np.zeros(1, dtype=np.int64), np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32),
        )
    pq = np.ascontiguousarray(pair_q_idx, dtype=np.int32)
    pt = np.ascontiguousarray(pair_t_idx, dtype=np.int32)
    pqo = np.ascontiguousarray(pair_q_off, dtype=np.int32)
    pql = np.ascontiguousarray(pair_q_len, dtype=np.int32)
    pto = np.ascontiguousarray(pair_t_off, dtype=np.int32)
    ptl = np.ascontiguousarray(pair_t_len, dtype=np.int32)

    qs_step = 1 if int(q_stride) == 1 else 3
    caps = np.minimum(pql, ptl).clip(min=0).astype(np.int64)
    col_off = np.zeros(P + 1, dtype=np.int64)
    np.cumsum(caps, out=col_off[1:])
    tot_cap = int(col_off[-1])
    if tot_cap == 0:
        return col_off, np.zeros(P, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    dev = q_gpu["q_aa"].device
    torch.cuda.set_device(dev.index if dev.index is not None else torch.cuda.current_device())
    _ensure_cuda_tables(rvq_cb, b62, m3di, device=dev)

    cells = pql.astype(np.int64) * (ptl.astype(np.int64) + 1)
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    free_b, _ = torch.cuda.mem_get_info(dev)
    scratch_budget = min(256 * 1024 * 1024, max(32 * 1024 * 1024, int(free_b * 0.15)))
    order, jobs = _box_schedule(cells, ptl, sm_count, scratch_budget)
    pq_s = pq[order]; pt_s = pt[order]; pqo_s = pqo[order]; pql_s = pql[order]; pto_s = pto[order]; ptl_s = ptl[order]
    caps_s = caps[order]
    off_s = np.zeros(P + 1, dtype=np.int64)
    np.cumsum(caps_s, out=off_s[1:])

    pq_g = torch.from_numpy(pq_s).to(dev)
    pt_g = torch.from_numpy(pt_s).to(dev)
    pqo_g = torch.from_numpy(pqo_s).to(dev)
    pql_g = torch.from_numpy(pql_s).to(dev)
    pto_g = torch.from_numpy(pto_s).to(dev)
    ptl_g = torch.from_numpy(ptl_s).to(dev)
    off_g = torch.from_numpy(off_s).to(dev)
    cnt_g = torch.full((P,), -1, dtype=torch.int32, device=dev)
    oqp_g = torch.empty(tot_cap, dtype=torch.int32, device=dev)
    otp_g = torch.empty(tot_cap, dtype=torch.int32, device=dev)
    scratch = torch.empty(max((j[-1] for j in jobs), default=0), dtype=torch.uint8, device=dev)
    cur_g = torch.zeros(len(jobs), dtype=torch.int32, device=dev)

    qp_t = q_gpu.get("q_3di_prof")
    qp_ptr = int(qp_t.data_ptr()) if qp_t is not None else 0
    tb_t = t_gpu.get("t_bias")
    tb_ptr = int(tb_t.data_ptr()) if tb_t is not None else 0

    launch = _default_stream_only(_CUDA_LIB.parallax_cuda_trace_box_columns, dev)
    for job, (begin, end, max_stride, bt_cap, n_blocks, _) in enumerate(jobs):
        rc = launch(
            int(end - begin),
            pq_g[begin:].data_ptr(), pt_g[begin:].data_ptr(), pqo_g[begin:].data_ptr(), pql_g[begin:].data_ptr(), pto_g[begin:].data_ptr(), ptl_g[begin:].data_ptr(),
            q_gpu["s_offsets"].data_ptr(), q_gpu["q_aa"].data_ptr(), q_gpu["q_3di"].data_ptr(),
            q_gpu["q_alpha"].data_ptr(), q_gpu["q_bias"].data_ptr(),
            t_gpu["t_offsets"].data_ptr(), t_gpu["t_aa"].data_ptr(), t_gpu["t_3di"].data_ptr(),
            t_gpu["t_rvq"].data_ptr(), tb_ptr,
            float(go), float(ge), float(fs), float(stop_pen), int(qs_step),
            qp_ptr,
            int(n_blocks), scratch.data_ptr(), int(max_stride),
            scratch.data_ptr() + n_blocks * 4 * max_stride * 64, int(bt_cap), cur_g[job:].data_ptr(),
            off_g[begin:].data_ptr(), cnt_g[begin:].data_ptr(), oqp_g.data_ptr(), otp_g.data_ptr(),
        )
        if rc != 0:
            return None

    cnt_s = cnt_g.cpu().numpy()
    del pq_g, pqo_g, pql_g, pto_g, ptl_g, scratch, cur_g

    ov_idx = np.nonzero(cnt_s < 0)[0]
    if len(ov_idx) > 0:
        if cpu_fallback_args is None:
            return None
        q_off_c, q_aa_c, q_3di_c, q_al_c, q_bi_c, t_off_c, t_aa_c, t_3di_c, t_rvq_c, t_bi_c, q_prof_c = cpu_fallback_args
        fb = fsw3_trace_box_columns_batch_fast(
            pq_s[ov_idx], pt_s[ov_idx], pqo_s[ov_idx], pql_s[ov_idx], pto_s[ov_idx], ptl_s[ov_idx],
            q_off_c, q_aa_c, q_3di_c, q_al_c, q_bi_c,
            t_off_c, t_aa_c, t_3di_c, t_rvq_c, t_bi_c,
            rvq_cb, b62, m3di, go, ge, fs, stop_pen, q_stride=qs_step, q_3di_prof_flat=q_prof_c,
        )
        if fb is None:
            return None
        fb_off, fb_cnt, fb_qp, fb_tp = fb
        cnt_s[ov_idx] = fb_cnt
    pack = getattr(_CUDA_LIB, 'parallax_cuda_pack_profile', None)
    if (pack is not None and pack_confidence is not None and pack_confidence.shape == (8,)
            and pack_confidence.dtype == np.float32 and pack_confidence.flags.c_contiguous):
        if np.any(cnt_s > caps_s):
            raise RuntimeError('Invalid profile box width')
        packed = _pack_profile(pack, pt_g, off_g, cnt_g, oqp_g, otp_g, t_gpu,
                               pack_confidence, order, cnt_s)
        # Only the oversized boxes used host traceback; fill those spans here.
        qp, ta, ts, tc = packed.columns
        for i, s in enumerate(ov_idx.tolist()):
            count = int(cnt_s[s])
            if count <= 0:
                continue
            a = int(fb_off[i]); b = int(packed.offsets[order[s]])
            use = slice(b, b+count)
            pos = int(t_off_c[pt_s[s]]) + fb_tp[a:a+count].astype(np.int64)
            raw = t_3di_c[pos]
            qp[use] = fb_qp[a:a+count]; ta[use] = t_aa_c[pos]
            ts[use] = raw & 31; tc[use] = pack_confidence[raw >> 5]
        return packed

    oqp_s = oqp_g.cpu().numpy()
    otp_s = otp_g.cpu().numpy()
    if len(ov_idx) > 0:
        for j_i, si_k in enumerate(ov_idx.tolist()):
            c_k = int(fb_cnt[j_i])
            cnt_s[si_k] = c_k
            if c_k > 0:
                o_dst = int(off_s[si_k]); o_src = int(fb_off[j_i])
                oqp_s[o_dst : o_dst + c_k] = fb_qp[o_src : o_src + c_k]
                otp_s[o_dst : o_dst + c_k] = fb_tp[o_src : o_src + c_k]

    col_cnt = np.empty(P, dtype=np.int32)
    col_cnt[order] = cnt_s
    orig_off = np.empty(P + 1, dtype=np.int64)
    orig_off[order] = off_s[:-1]
    orig_off[P] = tot_cap
    return orig_off, col_cnt, oqp_s, otp_s
