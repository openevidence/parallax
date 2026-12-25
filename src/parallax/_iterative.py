"""Zero-Knob Aligned-Footprint Amino-Acid-Henikoff 3Di Profile Conditioning.

Mathematical formulation:
  1. Scale-law seed inclusion boundary: E_inc = 1 / sqrt(max(1, N_db_aa, N_targets)).
  2. Byte-exact sequence-content skip: a target whose AA sequence has the exact same 128-bit
     content digest as the query (or an uninterrupted translated frame) carries no new structural
     information beyond q_3di_prof(q_aa) and is skipped as a profile member (avoiding wasted
     Pass-2 work on singleton queries) while still reported at its untouched Round-1 score.
  3. True Henikoff & Henikoff (1994) AA sequence weights (averaged over aligned columns) with
     MGF-calibrated Bayesian log-odds mixing at beta = LAM_REF_JOINT (derived from BLOSUM62_NATS
     and MAT3DI_NATS) and posterior-mode argmax(p_mix) state selection.
  4. Calibrated q_conf invariance: ProstT5-encoded residues preserve q_conf_orig; unencoded
     shadow/frameshift codons (q_3di == 20) restore structural confidence from aligned homologs.
  5. Per-locus isolation, smooth weight-aware seed floor, and full multiplicity charging:
     - Seeds retain untouched Round-1 out-of-sample scores.
     - Non-seed, non-self hits on refined loci pay n_rounds multiplicity on BOTH looks:
       E_out = min(n_rounds * E_1, max(n_rounds * E_2, g_floor_locus)),
       where g_floor_locus = n_rounds * sum_s(w_s * E_1(s)) / sum_s(w_s).
  6. OpenMP C++ batch execution (target_seq_digests_u64_cpp + fsw3_trace_box_columns_batch_cpp
     + henikoff_3di_profiles_batch_cpp) with seed targets excluded from Pass-2 re-alignment.
"""
from __future__ import annotations

import hashlib
import math
import numpy as np

from ._host_arrays import henikoff_3di_profiles_batch_fast, target_seq_digests_u64
from .dp import _TCONF_SQRT_LUT, fsw3_trace_box_columns_batch_cuda, fsw3_trace_box_columns_batch_fast, set_rvq_conf_lut
from .tables import (
    BLOSUM62_NATS,
    CALIBRATED_FS_J,
    CALIBRATED_GE_J,
    CALIBRATED_GO_J,
    CALIBRATED_STOP_PEN,
    EXP_LAM_REF_MAT3DI_NATS,
    LAM_3DI_JOINT,
    MAT3DI_NATS,
    PROF_3DI_SCALE,
    rvq_conf_scale_lut,
)

MAX_PROFILE_SEEDS = 32
_BLASTP_STOP_PEN = -500.0
# Internal test/audit-only hook for dual strict-non-self measurement (never exposed on CLI or public API).
_TEST_EXCLUDE_SELF_SEEDS_FLAG = False


def _merge_digest_tiebreak_topk(
    per_blk_ids: list[np.ndarray],
    per_blk_scores: list[np.ndarray],
    top_k: int,
    blk_digs: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Merge per-block top-K Fold-Manifold candidates globally across all blocks (including 1-block),
    breaking 6-decimal quantized score ties strictly by full 128-bit target sequence digest (h0, h1)
    for exact 1b == Nb and target-row permutation invariance.
    """
    n_b = len(per_blk_ids)
    if n_b == 0:
        return np.empty((0, 0), dtype=np.int32), np.empty((0, 0), dtype=np.int32)
    Q = int(per_blk_ids[0].shape[0])
    if Q == 0 or top_k <= 0:
        return np.empty((Q, 0), dtype=np.int32), np.empty((Q, 0), dtype=np.int32)
    b_parts, t_parts, s_parts, h0_parts, h1_parts = [], [], [], [], []
    for bi, (ti_m, sc_m) in enumerate(zip(per_blk_ids, per_blk_scores)):
        if ti_m.shape[1] == 0:
            continue
        b_parts.append(np.where(ti_m >= 0, np.int32(bi), np.int32(-1)))
        t_parts.append(ti_m.astype(np.int32, copy=False))
        s_parts.append(sc_m.astype(np.float32, copy=False))
        safe_t = np.where(ti_m >= 0, ti_m, 0)
        h0_parts.append(np.where(ti_m >= 0, blk_digs[bi][0][safe_t], np.uint64(0xFFFFFFFFFFFFFFFF)))
        h1_parts.append(np.where(ti_m >= 0, blk_digs[bi][1][safe_t], np.uint64(0xFFFFFFFFFFFFFFFF)))
    if not t_parts:
        return np.empty((Q, 0), dtype=np.int32), np.empty((Q, 0), dtype=np.int32)
    all_b = np.concatenate(b_parts, axis=1)
    all_t = np.concatenate(t_parts, axis=1)
    all_s = np.concatenate(s_parts, axis=1)
    all_h0 = np.concatenate(h0_parts, axis=1)
    all_h1 = np.concatenate(h1_parts, axis=1)
    k_out = min(int(top_k), int(all_t.shape[1]))
    out_b = np.full((Q, k_out), -1, dtype=np.int32)
    out_t = np.full((Q, k_out), -1, dtype=np.int32)
    for r in range(Q):
        val = all_t[r] >= 0
        if not np.any(val):
            continue
        vi = np.nonzero(val)[0]
        ord_r = vi[np.lexsort((all_h1[r, vi], all_h0[r, vi], -np.round(all_s[r, vi].astype(np.float64), 6)))]
        sel = ord_r[:k_out]
        m = len(sel)
        out_b[r, :m] = all_b[r, sel]
        out_t[r, :m] = all_t[r, sel]
    return out_b, out_t


def _retrieve_locus_fm_barycenters(
    bary_seed_lists: list[list[tuple[int, int, float]]],
    idx,
    models,
    blk_digs: list[tuple[np.ndarray, np.ndarray]],
    use_dense_prefilter: bool = True,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute whitened Fisher-Rao seed barycenters on S^{d-1} from .pxdb t_pq and retrieve global
    top-(2*SPARSE_TOP_K) via exact asymmetric whitened PQ-LUT in block-outer order (0 ProstT5 calls,
    0 Channel-3 B_fold change, bounded multi-block VRAM).
    """
    if not use_dense_prefilter or not bary_seed_lists:
        return None
    fm = getattr(models, "fold_manifold", None)
    if fm is None or not all(fm.supports_block(b) for b in idx.blocks):
        return None
    dev = models.device if str(getattr(models, "device", "cpu")).startswith("cuda") else "cpu"
    req_by_bi: dict[int, list[int]] = {}
    for sl in bary_seed_lists:
        for bi_r, lti_r, _ in sl:
            req_by_bi.setdefault(bi_r, []).append(lti_r)
    wt_lookup: dict[tuple[int, int], np.ndarray] = {}
    for bi_r, ltis in req_by_bi.items():
        u_lti = sorted(set(ltis))
        wt_mat = fm.whiten_targets_by_idx(idx.blocks[bi_r], u_lti, device=dev)
        for u_i, v_i in zip(u_lti, wt_mat):
            wt_lookup[(bi_r, u_i)] = v_i
    M = len(bary_seed_lists)
    bary_wq = np.zeros((M, fm.dim), dtype=np.float32)
    for m_i, sl in enumerate(bary_seed_lists):
        acc = np.zeros(fm.dim, dtype=np.float64)
        w_sum = 0.0
        for bi_r, lti_r, w_s in sl:
            v = wt_lookup.get((bi_r, lti_r))
            if v is not None and w_s > 1e-8:
                acc += float(w_s) * v.astype(np.float64)
                w_sum += float(w_s)
        if w_sum > 1e-8:
            nrm = float(np.linalg.norm(acc))
            if nrm > 1e-8:
                bary_wq[m_i] = (acc / nrm).astype(np.float32)
    from .engine import SPARSE_TOP_K
    k_bary = min(int(idx.n_targets), 2 * int(SPARSE_TOP_K))
    if k_bary <= 0:
        return None
    multi_blk = len(idx.blocks) > 1
    ids_l, sc_l = [], []
    for bi, blk in enumerate(idx.blocks):
        if blk.n_targets <= 0:
            ids_l.append(np.empty((M, 0), dtype=np.int32))
            sc_l.append(np.empty((M, 0), dtype=np.float32))
            continue
        di_b, ds_b = fm.dense_topk_whitened(
            bary_wq, blk, min(blk.n_targets, k_bary), device=dev, return_scores=True, blk_digs=blk_digs[bi],
        )
        ids_l.append(di_b); sc_l.append(ds_b)
        if multi_blk:
            blk.release_transient()
    return _merge_digest_tiebreak_topk(ids_l, sc_l, k_bary, blk_digs)


def default_inclusion_evalue(total_aa: int | float, total_targets: int = 1) -> float:
    """Scale-law database residue-space inclusion boundary E_inc = 1 / sqrt(max(1, N_aa, N_t))."""
    denom = max(1.0, float(total_aa), float(total_targets))
    return 1.0 / math.sqrt(denom)


def _smooth_seed_weight(ev_h: float, inclusion_evalue: float) -> float:
    inc = max(1e-300, float(inclusion_evalue))
    ev = max(0.0, float(ev_h))
    if ev >= inc:
        return 0.0
    r = ev / inc
    return max(0.0, (1.0 - r) / (1.0 + r))


def get_block_digests(blk) -> tuple[np.ndarray, np.ndarray]:
    """Return cached OpenMP C++ 128-bit (h0, h1) uint64 content digests for all targets in blk."""
    cached = getattr(blk, "_seq_digests_u64", None)
    if cached is not None and len(cached[0]) == blk.n_targets:
        return cached
    ha = blk._target_views()
    digs = target_seq_digests_u64(ha["t_offsets"], ha["t_aa"])
    blk._seq_digests_u64 = digs
    return digs


def seq_digests_for_arrays(offsets: np.ndarray, aa_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute 128-bit (h0, h1) uint64 content digests for a flat query array."""
    return target_seq_digests_u64(offsets, aa_flat)


def _trace_aligned_pairs_box_py_fallback(
    q_aa: np.ndarray, q_3di: np.ndarray, q_alpha: np.ndarray, q_bias: np.ndarray, q_3di_prof: np.ndarray,
    t_aa: np.ndarray, t_3di: np.ndarray, t_rvq: np.ndarray, t_bias_u8: np.ndarray,
    rvq_cb: np.ndarray, b62: np.ndarray, m3di: np.ndarray,
    go: float, ge: float, fs: float, stop_pen: float, q_stride: int, rvq_lut: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    Lq = len(q_aa)
    Lt = len(t_aa)
    qs_step = 1 if q_stride == 1 else 3
    if Lq < qs_step or Lt < 1:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    has_tb = len(t_bias_u8) == Lt
    has_prof = len(q_3di_prof) == Lq
    H = np.zeros((Lq, Lt + 1), dtype=np.float32)
    I_m = np.full((Lq, Lt + 1), -1e9, dtype=np.float32)
    bt = np.zeros((Lq, Lt + 1), dtype=np.uint8)
    r0 = (t_rvq & 0xF).astype(np.int32)
    r1 = ((t_rvq >> 4) & 0xF).astype(np.int32)
    r2 = ((t_rvq >> 8) & 0xF).astype(np.int32)
    r3 = ((t_rvq >> 12) & 0xF).astype(np.int32)
    f32 = np.float32
    best = f32(0.0); bi = 0; bj = 0
    for i in range(Lq):
        aa = int(q_aa[i]); q3 = int(q_3di[i]) & 0x1F
        al = f32(q_alpha[i]); qbi = f32(q_bias[i])
        E_prev = f32(-1e9); H_prev = f32(0.0)
        for j in range(1, Lt + 1):
            jm1 = j - 1; ta = int(t_aa[jm1])
            if aa == 20 or ta == 20:
                s_ij = f32(stop_pen)
            elif aa >= 20 or ta >= 20:
                s_ij = f32(-0.25)
            else:
                t3_raw = int(t_3di[jm1])
                rg = f32(rvq_lut[(t3_raw >> 5) & 7])
                s_evo = f32(b62[ta, aa]) + rg * (
                    f32(rvq_cb[0, r0[jm1], aa]) + f32(rvq_cb[1, r1[jm1], aa])
                    + f32(rvq_cb[2, r2[jm1], aa]) + f32(rvq_cb[3, r3[jm1], aa])
                )
                if al > 0.0:
                    t3_s = t3_raw & 0x1F
                    al_eff = min(f32(1.0), al * f32(_TCONF_SQRT_LUT[(t3_raw >> 5) & 7]))
                    if t3_s < 20:
                        s3_v = f32(float(q_3di_prof[i, t3_s]) * 0.0625) if has_prof else (f32(m3di[q3, t3_s]) if q3 < 20 else f32(0.0))
                    else:
                        s3_v = f32(0.0)
                    bi_v = f32(0.5) * (qbi + f32(t_bias_u8[jm1]) * f32(0.02)) if has_tb else qbi
                    s_ij = (f32(1.0) - al_eff) * s_evo + al_eff * (s3_v - bi_v)
                else:
                    s_ij = s_evo
            prev_m = f32(0.0); m_src = 1
            if i >= qs_step and H[i - qs_step, jm1] > prev_m:
                prev_m = H[i - qs_step, jm1]; m_src = 1
            if qs_step == 3 and i >= 2 and H[i - 2, jm1] - f32(fs) > prev_m:
                prev_m = H[i - 2, jm1] - f32(fs); m_src = 2
            if qs_step == 3 and i >= 4 and H[i - 4, jm1] - f32(fs) > prev_m:
                prev_m = H[i - 4, jm1] - f32(fs); m_src = 3
            m_val = prev_m + s_ij
            eo = H_prev - f32(go); ee = E_prev - f32(ge)
            e_val = ee if ee > eo else eo
            e_bit = 0x08 if ee > eo else 0x00
            E_prev = e_val
            i_bit = 0x00
            if i >= qs_step:
                io = H[i - qs_step, j] - f32(go); ie = I_m[i - qs_step, j] - f32(ge)
                i_val = ie if ie > io else io
                if ie > io:
                    i_bit = 0x10
            else:
                i_val = f32(-1e9)
            I_m[i, j] = i_val
            h_val = f32(0.0); code = 0
            if m_val > h_val:
                h_val = m_val; code = m_src
            if e_val > h_val:
                h_val = e_val; code = 4
            if i_val > h_val:
                h_val = i_val; code = 5
            H[i, j] = h_val; H_prev = h_val; bt[i, j] = code | e_bit | i_bit
            if h_val > best:
                best = h_val; bi = i; bj = j
    if best <= 0.0 or bj == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    qc_l, tc_l = [], []
    ci, cj = bi, bj; state = 0
    while ci >= 0 and cj >= 1:
        pk = int(bt[ci, cj])
        if state == 0:
            cd = pk & 0x07
            if cd == 0:
                break
            if cd <= 3:
                qc_l.append(ci); tc_l.append(cj - 1)
                si = qs_step if cd == 1 else (2 if cd == 2 else 4)
                if ci < si or cj == 1:
                    break
                ci -= si; cj -= 1
            elif cd == 4:
                state = 4
            else:
                state = 5
        elif state == 4:
            if cj <= 1:
                break
            cj -= 1; state = 4 if (pk & 0x08) else 0
        else:
            if ci < qs_step:
                break
            ci -= qs_step; state = 5 if (pk & 0x10) else 0
    return np.array(qc_l[::-1], dtype=np.int32), np.array(tc_l[::-1], dtype=np.int32)


def _henikoff_sparse_3di_profile_np(
    q_aa_orig: np.ndarray,
    q_3di_orig: np.ndarray,
    q_prof_orig: np.ndarray,
    q_conf_orig: np.ndarray,
    seed_intervals: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    exp_beta_m3di: np.ndarray = EXP_LAM_REF_MAT3DI_NATS,
    prof_scale: float = float(PROF_3DI_SCALE),
    beta: float = LAM_3DI_JOINT,
    copy_full: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reference NumPy implementation of True Henikoff (1994) + beta=LAM_REF_JOINT 3Di profile update."""
    L_q = len(q_aa_orig)
    empty_c = np.empty(0, dtype=np.int32)
    if not seed_intervals or L_q == 0:
        if copy_full:
            return q_3di_orig.copy(), q_prof_orig.copy(), q_conf_orig.copy(), empty_c
        return empty_c, np.empty(0, dtype=np.uint8), np.empty((0, 20), dtype=np.int8), np.empty(0, dtype=np.float32)

    filtered = []
    for qp, ta, ts, cp, tc in seed_intervals:
        if len(qp) == 0:
            continue
        ok = (qp >= 0) & (qp < L_q) & (ta >= 0) & (ta < 20) & (ts >= 0) & (ts < 20) & (cp > 1e-6)
        if np.any(ok):
            qp_ok = qp[ok]
            ok2 = q_aa_orig[qp_ok] < 20
            if np.any(ok2):
                filtered.append((
                    qp_ok[ok2],
                    ta[ok][ok2].astype(np.int32),
                    ts[ok][ok2].astype(np.int32),
                    cp[ok][ok2].astype(np.float64),
                    tc[ok][ok2].astype(np.float64),
                ))
    if not filtered:
        if copy_full:
            return q_3di_orig.copy(), q_prof_orig.copy(), q_conf_orig.copy(), empty_c
        return empty_c, np.empty(0, dtype=np.uint8), np.empty((0, 20), dtype=np.int8), np.empty(0, dtype=np.float32)

    act_cols = np.unique(np.concatenate([x[0] for x in filtered]))
    C = len(act_cols)
    M_s = len(filtered)
    msa_aa_c = np.full((M_s, C), -1, dtype=np.int32)
    msa_st_c = np.full((M_s, C), -1, dtype=np.int32)
    cp_c = np.zeros((M_s, C), dtype=np.float64)
    tc_c = np.zeros((M_s, C), dtype=np.float64)
    vh_c = np.zeros((M_s, C), dtype=bool)
    for m_i, (qp_m, ta_m, ts_m, cp_m, tc_m) in enumerate(filtered):
        ci = np.searchsorted(act_cols, qp_m)
        msa_aa_c[m_i, ci] = ta_m; msa_st_c[m_i, ci] = ts_m
        cp_c[m_i, ci] = cp_m; tc_c[m_i, ci] = tc_m; vh_c[m_i, ci] = True

    q_aa_c = np.where(q_aa_orig[act_cols] < 20, q_aa_orig[act_cols].astype(np.int32), 0)
    q_has_3di = ((q_3di_orig[act_cols].astype(np.int32) & 0x1F) < 20) & (q_conf_orig[act_cols] > 0.0)
    aa_grid = np.arange(20, dtype=np.int32)[:, None]
    aa_counts = (q_aa_c[None, :] == aa_grid).astype(np.int32) + ((msa_aa_c[:, None, :] == aa_grid[None, :, :]) & vh_c[:, None, :]).sum(axis=0)
    k_aa = np.maximum(1, (aa_counts > 0).sum(axis=0)).astype(np.float64)
    c_idx = np.arange(C)
    u0_raw = 1.0 / (k_aa * np.maximum(1, aa_counts[q_aa_c, c_idx]).astype(np.float64))
    u0 = np.where(q_has_3di, float(u0_raw.mean()), 0.0)
    cnt_h = np.take_along_axis(aa_counts, np.where(vh_c, msa_aa_c, 0), axis=0).astype(np.float64)
    uh_col = np.where(vh_c, 1.0 / (k_aa[None, :] * np.maximum(1.0, cnt_h)), 0.0)
    uh = np.where(vh_c, uh_col.sum(axis=1, keepdims=True) / np.maximum(1.0, vh_c.sum(axis=1, keepdims=True)), 0.0)

    wh_eff = uh * cp_c
    fam_sum = wh_eff.sum(axis=0)
    ok_u = fam_sum > 1e-9
    if not np.any(ok_u):
        if copy_full:
            return q_3di_orig.copy(), q_prof_orig.copy(), q_conf_orig.copy(), empty_c
        return empty_c, np.empty(0, dtype=np.uint8), np.empty((0, 20), dtype=np.int8), np.empty(0, dtype=np.float32)

    w_tot = np.maximum(1e-12, u0 + fam_sum)
    inv_wtot = 1.0 / w_tot
    theta_0 = (u0 * inv_wtot)[:, None]
    st_grid = np.arange(20, dtype=np.int32)[None, :, None]
    state_w = (wh_eff[:, None, :] * ((msa_st_c[:, None, :] == st_grid) & vh_c[:, None, :])).sum(axis=0).T
    s_q0 = q_prof_orig[act_cols].astype(np.float64) / float(prof_scale)

    q_st_oh = np.zeros((C, 20), dtype=np.float64)
    q_st_oh[c_idx, np.clip(q_3di_orig[act_cols].astype(np.int32) & 0x1F, 0, 19)] = q_has_3di.astype(np.float64)
    p_mix = theta_0 * q_st_oh + (state_w * inv_wtot[:, None])
    l_q0 = np.where(q_has_3di[:, None], np.exp(float(beta) * s_q0), 1.0)
    l_mix = np.maximum(1e-6, theta_0 * l_q0 + (state_w * inv_wtot[:, None]) @ exp_beta_m3di)
    s_new = np.log(l_mix) / float(beta)
    prof_new_c = np.clip(np.rint(s_new * float(prof_scale)), -127.0, 127.0).astype(np.int8)
    best_t_c = np.argmax(p_mix, axis=1).astype(np.uint8)
    fam_conf = np.clip((wh_eff * tc_c).sum(axis=0) / np.maximum(1e-12, fam_sum), 0.0, 1.0)
    conf_new_c = np.where(q_has_3di, q_conf_orig[act_cols].astype(np.float64), fam_conf).astype(np.float32)

    upd_cols = act_cols[ok_u]
    if copy_full:
        out_3di = q_3di_orig.copy(); out_prof = q_prof_orig.copy(); out_conf = q_conf_orig.copy()
        out_3di[upd_cols] = best_t_c[ok_u]; out_prof[upd_cols] = prof_new_c[ok_u]; out_conf[upd_cols] = conf_new_c[ok_u]
        return out_3di, out_prof, out_conf, upd_cols
    return upd_cols, best_t_c[ok_u], prof_new_c[ok_u], conf_new_c[ok_u]


def _smooth_floor(evs: list[float], inclusion_evalue: float, n_rounds_total: int) -> float:
    """Smooth, continuous weight-aware seed floor (zero discontinuous cliff at E_inc)."""
    if not evs:
        return 0.0
    ws = [_smooth_seed_weight(e, inclusion_evalue) for e in evs]
    wsum = sum(ws)
    if wsum <= 1e-12:
        return float(n_rounds_total) * min(evs)
    eff_ev = sum(w * e for w, e in zip(ws, evs)) / wsum
    return float(n_rounds_total) * eff_ev


def _run_box_tracebacks_by_block(
    boxes_by_bi: dict[int, list[tuple]],
    idx,
    models,
    s_offsets_orig: np.ndarray,
    q_aa_orig: np.ndarray,
    q_3di_cur: np.ndarray,
    q_alpha_orig: np.ndarray,
    q_bias_cur: np.ndarray,
    q_prof_cur: np.ndarray,
    go_j: float,
    ge_j: float,
    fs_j: float,
    stop_pen: float,
    q_stride: int,
    rvq_lut: np.ndarray,
    q_gpu: dict | None = None,
    use_gpu: bool = False,
) -> tuple[dict[tuple[int, int], tuple[int, int, int]], list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Run GPU/C++ box-column traceback per block with ONE vectorized flat gather per block (zero per-box allocs)."""
    tconf_sq_f32 = ((_TCONF_SQRT_LUT.astype(np.float64)) ** 2).astype(np.float32)
    index_map: dict[tuple[int, int], tuple[int, int, int]] = {}
    flat_pools: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for bi_r, blist in boxes_by_bi.items():
        blk = idx.blocks[bi_r]
        ha = blk._target_views()
        pq_b = np.array([x[2] for x in blist], dtype=np.int32)
        pt_b = np.array([x[3] for x in blist], dtype=np.int32)
        pqo_b = np.array([x[4] for x in blist], dtype=np.int32)
        pql_b = np.array([x[5] for x in blist], dtype=np.int32)
        pto_b = np.array([x[6] for x in blist], dtype=np.int32)
        ptl_b = np.array([x[7] for x in blist], dtype=np.int32)
        cpp_res = None
        if use_gpu and q_gpu is not None:
            dev_b = q_gpu["q_aa"].device
            t_gpu_b = blk.get_gpu_dp(dev_b)
            if t_gpu_b is not None:
                set_rvq_conf_lut(rvq_lut, device=dev_b)
                cpp_res = fsw3_trace_box_columns_batch_cuda(
                    pq_b, pt_b, pqo_b, pql_b, pto_b, ptl_b,
                    q_gpu, t_gpu_b,
                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                    go_j, ge_j, fs_j, stop_pen, q_stride=q_stride,
                    cpu_fallback_args=(
                        s_offsets_orig, q_aa_orig, q_3di_cur, q_alpha_orig, q_bias_cur,
                        ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"], q_prof_cur,
                    ),
                )
        if cpp_res is None:
            cpp_res = fsw3_trace_box_columns_batch_fast(
                pq_b, pt_b, pqo_b, pql_b, pto_b, ptl_b,
                s_offsets_orig, q_aa_orig, q_3di_cur, q_alpha_orig, q_bias_cur,
                ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"],
                models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                go_j, ge_j, fs_j, stop_pen,
                q_stride=q_stride, q_3di_prof_flat=q_prof_cur,
            )
        t_off = ha["t_offsets"]
        t_aa_all = ha["t_aa"]
        t_3d_all = ha["t_3di"]
        pool_id = len(flat_pools)
        if cpp_res is not None:
            col_off, col_cnt, out_qp, out_tp = cpp_res
            # Compact ONLY valid slices (cnt > 0) into one flat array and do ONE vectorized gather!
            cnt_pos = np.maximum(0, col_cnt).astype(np.int64)
            tot_c = int(cnt_pos.sum())
            if tot_c > 0:
                if len(blist) > 0 and int(col_off[0]) == 0 and int(col_off[-1]) == tot_c and np.all(col_cnt >= 0) and bool(np.all(col_off[1:] - col_off[:-1] == cnt_pos)):
                    # Fast zero-copy path: col_off is already tightly packed!
                    qp_pk = out_qp[:tot_c]
                    tp_rel = out_tp[:tot_c]
                    new_off = col_off
                else:
                    new_off = np.zeros(len(blist) + 1, dtype=np.int64)
                    np.cumsum(cnt_pos, out=new_off[1:])
                    qp_pk = np.empty(tot_c, dtype=np.int32)
                    tp_rel = np.empty(tot_c, dtype=np.int32)
                    # Copy per-box only for positive counts using flat indices
                    for k_i in np.nonzero(cnt_pos > 0)[0].tolist():
                        c_k = int(cnt_pos[k_i])
                        s0 = int(col_off[k_i]); d0 = int(new_off[k_i])
                        qp_pk[d0 : d0 + c_k] = out_qp[s0 : s0 + c_k]
                        tp_rel[d0 : d0 + c_k] = out_tp[s0 : s0 + c_k]
                tp_abs = np.repeat(t_off[pt_b], cnt_pos) + tp_rel.astype(np.int64)
                t3_r = t_3d_all[tp_abs]
                flat_pools.append((
                    np.ascontiguousarray(qp_pk, dtype=np.int32),
                    np.ascontiguousarray(t_aa_all[tp_abs], dtype=np.uint8),
                    np.ascontiguousarray(t3_r & 0x1F, dtype=np.uint8),
                    np.ascontiguousarray(tconf_sq_f32[(t3_r >> 5) & 0x07], dtype=np.float32),
                ))
                for k_i, (ai_k, hi_k, _, _, _, _, _, _) in enumerate(blist):
                    c_k = int(cnt_pos[k_i])
                    if c_k > 0:
                        d0 = int(new_off[k_i])
                        index_map[(ai_k, hi_k)] = (pool_id, d0, d0 + c_k)
            else:
                flat_pools.append((np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.float32)))
        else:
            qpl, tal, tsl, tcl = [], [], [], []
            cur_o = 0
            for ai_k, hi_k, qi_k, lti_k, qb0, qbl, tb0, tbl in blist:
                qs0 = int(s_offsets_orig[qi_k]); ts0 = int(t_off[lti_k])
                t_bi_sl = ha["t_bias"][ts0 + tb0 : ts0 + tb0 + tbl] if len(ha["t_bias"]) == len(t_3d_all) else np.empty(0, dtype=np.uint8)
                qc_f, tc_f = _trace_aligned_pairs_box_py_fallback(
                    q_aa_orig[qs0 + qb0 : qs0 + qb0 + qbl], q_3di_cur[qs0 + qb0 : qs0 + qb0 + qbl],
                    q_alpha_orig[qs0 + qb0 : qs0 + qb0 + qbl], q_bias_cur[qs0 + qb0 : qs0 + qb0 + qbl],
                    q_prof_cur[qs0 + qb0 : qs0 + qb0 + qbl],
                    t_aa_all[ts0 + tb0 : ts0 + tb0 + tbl], t_3d_all[ts0 + tb0 : ts0 + tb0 + tbl],
                    ha["t_rvq"][ts0 + tb0 : ts0 + tb0 + tbl], t_bi_sl,
                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                    go_j, ge_j, fs_j, stop_pen, q_stride, rvq_lut,
                )
                if len(qc_f) > 0:
                    tp_abs = ts0 + tb0 + tc_f
                    t3_r = t_3d_all[tp_abs]
                    qpl.append((qc_f + qb0).astype(np.int32))
                    tal.append(t_aa_all[tp_abs].astype(np.uint8))
                    tsl.append((t3_r & 0x1F).astype(np.uint8))
                    tcl.append(tconf_sq_f32[(t3_r >> 5) & 0x07])
                    index_map[(ai_k, hi_k)] = (pool_id, cur_o, cur_o + len(qc_f))
                    cur_o += len(qc_f)
            flat_pools.append((
                np.concatenate(qpl) if qpl else np.empty(0, dtype=np.int32),
                np.concatenate(tal) if tal else np.empty(0, dtype=np.uint8),
                np.concatenate(tsl) if tsl else np.empty(0, dtype=np.uint8),
                np.concatenate(tcl) if tcl else np.empty(0, dtype=np.float32),
            ))
    return index_map, flat_pools


def build_blastp_round_profiles_columnar(
    active_q_indices: list[int],
    q_names_all: list[str],
    fpq: np.ndarray,
    b_ids_arr: np.ndarray,
    fpt: np.ndarray,
    f_ev: np.ndarray,
    f_bits: np.ndarray,
    tb_all: np.ndarray,
    all_names: tuple,
    max_target_seqs_user: int,
    prev_seed_sigs: list[bytes],
    s_offsets_orig: np.ndarray,
    q_aa_orig: np.ndarray,
    q_3di_orig: np.ndarray,
    q_prof_orig: np.ndarray,
    q_conf_orig: np.ndarray,
    q_alpha_orig: np.ndarray,
    q_bias_cur: np.ndarray,
    q_prof_cur: np.ndarray,
    q_3di_cur: np.ndarray,
    idx,
    models,
    inclusion_evalue: float,
    n_rounds_total: int,
    rvq_lut: np.ndarray,
    seed_guar_by_q: list[dict[tuple[int, int], float]],
    q_digests_u64: tuple[np.ndarray, np.ndarray],
    q_gpu: dict | None = None,
    use_gpu: bool = False,
    use_dense_prefilter: bool = True,
) -> dict | None:
    """OpenMP C++ accelerated, per-locus isolated blastp Pass-2 profile builder (excluding seed targets from Pass-2 DP!)."""
    Nq = len(q_names_all)
    if not active_q_indices or len(fpq) == 0:
        return None
    set_rvq_conf_lut(rvq_lut, device="cpu")
    excl_self_name = bool(_TEST_EXCLUDE_SELF_SEEDS_FLAG)

    # Pre-fetch OpenMP C++ 128-bit target digests per block (O(1) array indexing!)
    blk_digs = [get_block_digests(b) for b in idx.blocks]
    blk_toff = [b._target_views()["t_offsets"] for b in idx.blocks]
    qh0_all, qh1_all = q_digests_u64

    ord_q = np.argsort(fpq, kind="mergesort")
    fpq_s = fpq[ord_q]
    q_starts = np.searchsorted(fpq_s, np.arange(Nq, dtype=np.int32), side="left")
    q_ends = np.searchsorted(fpq_s, np.arange(Nq, dtype=np.int32), side="right")

    query_plans = []
    boxes_by_bi: dict[int, list[tuple]] = {}
    prev_surv_by_bi: dict[int, list[tuple[int, int]]] = {bi_0: [] for bi_0 in range(len(idx.blocks))}

    for qi in active_q_indices:
        qs_r, qe_r = int(q_starts[qi]), int(q_ends[qi])
        if qs_r >= qe_r:
            continue
        rows_q = ord_q[qs_r:qe_r]
        evs_q = f_ev[rows_q]
        seed_mask = evs_q < float(inclusion_evalue)
        if not np.any(seed_mask):
            continue
        seed_rows = rows_q[seed_mask]
        qnm = str(q_names_all[qi])
        qs0, qs1 = int(s_offsets_orig[qi]), int(s_offsets_orig[qi + 1])
        Lq = qs1 - qs0
        if Lq <= 0:
            continue
        q_self_dig = (int(qh0_all[qi]), int(qh1_all[qi]))

        # Fast exact tie-tier seed scan: sort numeric (ev, -bits) once, collect until we have
        # MAX_PROFILE_SEEDS unique digests AND strictly exit the 32nd seed's (log10_ev, bits) tie tier!
        if len(seed_rows) > MAX_PROFILE_SEEDS:
            sr_ord = np.lexsort((-f_bits[seed_rows], f_ev[seed_rows]))
            seed_rows_s = seed_rows[sr_ord]
        else:
            seed_rows_s = seed_rows
        keyed_seeds = []
        seen_dig_pre: set[tuple[int, int]] = set()
        cutoff_tier: tuple[float, float] | None = None
        for ri in seed_rows_s.tolist():
            ev_f = max(0.0, float(f_ev[ri]))
            tier = (round(math.log10(max(1e-300, ev_f)), 6), -round(float(f_bits[ri]), 5))
            if cutoff_tier is not None and tier > cutoff_tier:
                break
            bi_r = int(b_ids_arr[ri])
            lti = int(fpt[ri])
            sname = str(all_names[bi_r][lti])
            if excl_self_name and sname == qnm:
                continue
            dig = (int(blk_digs[bi_r][0][lti]), int(blk_digs[bi_r][1][lti]))
            if dig == q_self_dig:
                continue
            qb0 = max(0, int(tb_all[ri, 0]) - 8)
            qb1 = min(Lq, int(tb_all[ri, 1]) + 1 + 8)
            sort_k = (tier[0], tier[1], dig[0], dig[1], sname)
            keyed_seeds.append((sort_k, dig, bi_r, lti, ri, ev_f, qb0, qb1))
            if dig not in seen_dig_pre:
                seen_dig_pre.add(dig)
                if len(seen_dig_pre) == MAX_PROFILE_SEEDS and cutoff_tier is None:
                    cutoff_tier = tier
        if not keyed_seeds:
            continue
        keyed_seeds.sort(key=lambda x: x[0])

        seen_dig: set[tuple[int, int]] = set()
        seeds = []
        for item in keyed_seeds:
            if item[1] in seen_dig:
                continue
            seen_dig.add(item[1])
            seeds.append(item)
            if len(seeds) >= MAX_PROFILE_SEEDS:
                break

        # Partition blastp seeds into connected overlapping query-coordinate loci (isolates multi-domain A-B proteins!)
        gmap = seed_guar_by_q[qi]
        for _, dig_s, _, _, _, ev_s, _, _ in seeds:
            if dig_s not in gmap:
                gmap[dig_s] = ev_s

        idx_sorted = sorted(range(len(seeds)), key=lambda i: (seeds[i][6], seeds[i][7]))
        raw_comps: list[tuple[int, int, list[int]]] = []
        c_lo, c_hi, c_ids = seeds[idx_sorted[0]][6], seeds[idx_sorted[0]][7], [idx_sorted[0]]
        for si_k in idx_sorted[1:]:
            b0_e, b1_e = seeds[si_k][6], seeds[si_k][7]
            if b0_e <= c_hi:
                c_hi = max(c_hi, b1_e)
                c_ids.append(si_k)
            else:
                raw_comps.append((c_lo, c_hi, c_ids))
                c_lo, c_hi, c_ids = b0_e, b1_e, [si_k]
        raw_comps.append((c_lo, c_hi, c_ids))

        loci_info = []
        for c_lo, c_hi, c_ids in raw_comps:
            c_evs = [float(gmap[seeds[i][1]]) for i in c_ids]
            c_digs = {seeds[i][1] for i in c_ids}
            loci_info.append({
                "q_lo": c_lo,
                "q_hi": c_hi,
                "seed_indices": c_ids,
                "seed_digests": c_digs,
                "guarantor_floor": _smooth_floor(c_evs, inclusion_evalue, n_rounds_total),
            })

        # Always refine every seeded query regardless of -k so Pass-2 profiles and Bonferroni charges stay -k invariant.

        sig_b = b"".join(x[1][0].to_bytes(8, "little") + x[1][1].to_bytes(8, "little") for x in seeds)
        sig = hashlib.blake2b(sig_b, digest_size=16).digest()
        if sig == prev_seed_sigs[qi]:
            continue
        prev_seed_sigs[qi] = sig

        ai = len(query_plans)
        # Pass-2 relies strictly on profile-conditioned retrieval (prev_surv_by_bi empty for speed & -e invariance).

        for hi, (_, _, bi_r, lti, ri, _, qb0, qb1) in enumerate(seeds):
            ts0 = int(blk_toff[bi_r][lti]); ts1 = int(blk_toff[bi_r][lti + 1])
            Lt_full = max(1, ts1 - ts0)
            tb0 = max(0, int(tb_all[ri, 2]) - 8)
            tb1 = min(Lt_full, int(tb_all[ri, 3]) + 1 + 8)
            boxes_by_bi.setdefault(bi_r, []).append((ai, hi, qi, lti, qb0, max(0, qb1 - qb0), tb0, max(0, tb1 - tb0)))
        query_plans.append((ai, qi, q_self_dig, seeds, loci_info))

    if not query_plans:
        return None

    traced_idx, flat_pools = _run_box_tracebacks_by_block(
        boxes_by_bi, idx, models,
        s_offsets_orig, q_aa_orig, q_3di_cur, q_alpha_orig, q_bias_cur, q_prof_cur,
        CALIBRATED_GO_J, CALIBRATED_GE_J, 500.0, _BLASTP_STOP_PEN, 1, rvq_lut,
        q_gpu=q_gpu, use_gpu=use_gpu,
    )

    # Assemble ONE flat CSR batch across ALL refined queries & run OpenMP C++ True-Henikoff + beta=LAM_REF_JOINT!
    Na = len(query_plans)
    act_lens = np.array([int(s_offsets_orig[qi + 1] - s_offsets_orig[qi]) for _, qi, _, _, _ in query_plans], dtype=np.int32)
    act_off = np.zeros(Na + 1, dtype=np.int64)
    np.cumsum(act_lens, out=act_off[1:])
    tot_act = int(act_off[-1])

    out_3di = np.empty(tot_act, dtype=np.uint8)
    out_prof = np.empty((tot_act, 20), dtype=np.int8)
    out_conf = np.empty(tot_act, dtype=np.float32)

    # One C++ job per (query, locus) — for single-locus proteins, 1 job == 1 query!
    # For multi-locus proteins, first initialize output with original query arrays, then apply each locus cleanly!
    for ai, qi, _, _, _ in query_plans:
        qs0, qs1 = int(s_offsets_orig[qi]), int(s_offsets_orig[qi + 1])
        ao0, ao1 = int(act_off[ai]), int(act_off[ai + 1])
        out_3di[ao0:ao1] = q_3di_orig[qs0:qs1]
        out_prof[ao0:ao1] = q_prof_orig[qs0:qs1]
        out_conf[ao0:ao1] = q_conf_orig[qs0:qs1]

    # Single-locus queries go straight into one zero-copy C++ OpenMP batch!
    # Multi-locus queries (rare) run per-locus on disjoint column spans cleanly.
    j_qbase, j_qlen, j_obase = [], [], []
    j_seed_off = [0]
    s_col_off = [0]
    sl_items: list[tuple[int, int, int, float]] = []
    multi_locus_jobs = []
    single_pool_in_order = (len(flat_pools) == 1)
    expected_pos = 0
    for ai, qi, _, seeds, loci_info in query_plans:
        qs0, qs1 = int(s_offsets_orig[qi]), int(s_offsets_orig[qi + 1])
        Lq = qs1 - qs0
        if len(loci_info) == 1:
            j_qbase.append(qs0); j_qlen.append(Lq); j_obase.append(int(act_off[ai]))
            for hi in loci_info[0]["seed_indices"]:
                p_h = float(_smooth_seed_weight(seeds[hi][5], inclusion_evalue))
                tr = traced_idx.get((ai, hi))
                if tr is not None and p_h > 1e-6:
                    pid, d0, d1 = tr
                    if single_pool_in_order and (pid != 0 or d0 != expected_pos):
                        single_pool_in_order = False
                    expected_pos = d1
                    sl_items.append((pid, d0, d1, p_h))
                    s_col_off.append(s_col_off[-1] + (d1 - d0))
            j_seed_off.append(len(s_col_off) - 1)
        else:
            single_pool_in_order = False
            multi_locus_jobs.append((ai, qi, seeds, loci_info))

    if j_qbase:
        tot_cols = s_col_off[-1]
        if single_pool_in_order and tot_cols > 0 and tot_cols == len(flat_pools[0][0]):
            c_qp, c_ta, c_ts, c_tc = flat_pools[0]
            w_each = np.array([x[3] for x in sl_items], dtype=np.float32)
            lens_each = np.array([x[2] - x[1] for x in sl_items], dtype=np.int64)
            c_cp = (np.repeat(w_each, lens_each) * c_tc).astype(np.float32, copy=False)
        else:
            c_qp = np.empty(tot_cols, dtype=np.int32)
            c_ta = np.empty(tot_cols, dtype=np.uint8)
            c_ts = np.empty(tot_cols, dtype=np.uint8)
            c_tc = np.empty(tot_cols, dtype=np.float32)
            c_cp = np.empty(tot_cols, dtype=np.float32)
            cur = 0
            for pid, d0, d1, p_h in sl_items:
                n_c = d1 - d0
                p_qp, p_ta, p_ts, p_tc = flat_pools[pid]
                c_qp[cur : cur + n_c] = p_qp[d0:d1]
                c_ta[cur : cur + n_c] = p_ta[d0:d1]
                c_ts[cur : cur + n_c] = p_ts[d0:d1]
                tc_s = p_tc[d0:d1]
                c_tc[cur : cur + n_c] = tc_s
                c_cp[cur : cur + n_c] = tc_s * np.float32(p_h)
                cur += n_c
        ok_cpp = henikoff_3di_profiles_batch_fast(
            np.array(j_qbase, dtype=np.int64), np.array(j_qlen, dtype=np.int32), np.array(j_obase, dtype=np.int64),
            np.array(j_seed_off, dtype=np.int32), np.array(s_col_off, dtype=np.int64),
            c_qp, c_ta, c_ts, c_cp, c_tc,
            q_aa_orig, q_3di_orig, q_prof_orig, q_conf_orig,
            EXP_LAM_REF_MAT3DI_NATS, float(LAM_3DI_JOINT), float(PROF_3DI_SCALE),
            out_3di, out_prof, out_conf, None,
        )
        if not ok_cpp:
            for ai, qi, _, seeds, loci_info in query_plans:
                if len(loci_info) != 1:
                    continue
                qs0, qs1 = int(s_offsets_orig[qi]), int(s_offsets_orig[qi + 1])
                ao0, ao1 = int(act_off[ai]), int(act_off[ai + 1])
                ivs = []
                for hi in loci_info[0]["seed_indices"]:
                    p_h = float(_smooth_seed_weight(seeds[hi][5], inclusion_evalue))
                    tr = traced_idx.get((ai, hi))
                    if tr is not None and p_h > 1e-6:
                        pid, d0, d1 = tr
                        p_qp, p_ta, p_ts, p_tc = flat_pools[pid]
                        tc_a = p_tc[d0:d1]
                        ivs.append((p_qp[d0:d1], p_ta[d0:d1].astype(np.int32), p_ts[d0:d1].astype(np.int32), (p_h * tc_a).astype(np.float64), tc_a.astype(np.float64)))
                u3, up, uc, _ = _henikoff_sparse_3di_profile_np(q_aa_orig[qs0:qs1], q_3di_orig[qs0:qs1], q_prof_orig[qs0:qs1], q_conf_orig[qs0:qs1], ivs, copy_full=True)
                out_3di[ao0:ao1] = u3; out_prof[ao0:ao1] = up; out_conf[ao0:ao1] = uc

    for ai, qi, seeds, loci_info in multi_locus_jobs:
        qs0, qs1 = int(s_offsets_orig[qi]), int(s_offsets_orig[qi + 1])
        ao0, ao1 = int(act_off[ai]), int(act_off[ai + 1])
        for loc in loci_info:
            ivs = []
            for hi in loc["seed_indices"]:
                p_h = float(_smooth_seed_weight(seeds[hi][5], inclusion_evalue))
                tr = traced_idx.get((ai, hi))
                if tr is not None and p_h > 1e-6:
                    pid, d0, d1 = tr
                    p_qp, p_ta, p_ts, p_tc = flat_pools[pid]
                    tc_a = p_tc[d0:d1]
                    ivs.append((p_qp[d0:d1], p_ta[d0:d1].astype(np.int32), p_ts[d0:d1].astype(np.int32), (p_h * tc_a).astype(np.float64), tc_a.astype(np.float64)))
            uc_idx, u3, up, uc = _henikoff_sparse_3di_profile_np(q_aa_orig[qs0:qs1], q_3di_orig[qs0:qs1], q_prof_orig[qs0:qs1], q_conf_orig[qs0:qs1], ivs, copy_full=False)
            if len(uc_idx) > 0:
                out_3di[ao0 + uc_idx] = u3; out_prof[ao0 + uc_idx] = up; out_conf[ao0 + uc_idx] = uc

    # Exact unbeatable-pair skip set per block: (ai << 32) | ti for any seed OR single-locus pair with n_rounds*E_1 <= g_floor!
    skip_keys_by_bi: dict[int, np.ndarray] = {}
    qi_to_ai_s = np.full(Nq, -1, dtype=np.int32)
    qi_to_ai_s[[qp[1] for qp in query_plans]] = np.arange(Na, dtype=np.int32)
    single_gfl = np.full(Na, -1.0, dtype=np.float64)
    for ai_s, _, _, _, linfo in query_plans:
        if len(linfo) == 1:
            single_gfl[ai_s] = float(linfo[0]["guarantor_floor"])
    row_ai = qi_to_ai_s[fpq]
    r_idx = np.nonzero(row_ai >= 0)[0]
    if len(r_idx) > 0:
        r_ai = row_ai[r_idx]
        gfl_r = single_gfl[r_ai]
        unbeat = (gfl_r >= 0.0) & (float(n_rounds_total) * f_ev[r_idx] <= gfl_r)
        u_idx = r_idx[unbeat]
        u_bi = b_ids_arr[u_idx]; u_ai = row_ai[u_idx]; u_ti = fpt[u_idx]
        seed_bi_l, seed_ai_l, seed_ti_l = [], [], []
        for ai_s, _, _, sds, _ in query_plans:
            for s_it in sds:
                seed_bi_l.append(s_it[2]); seed_ai_l.append(ai_s); seed_ti_l.append(s_it[3])
        if seed_bi_l:
            all_bi = np.concatenate([u_bi, np.array(seed_bi_l, dtype=np.int32)])
            all_ai = np.concatenate([u_ai, np.array(seed_ai_l, dtype=np.int32)])
            all_ti = np.concatenate([u_ti, np.array(seed_ti_l, dtype=np.int32)])
        else:
            all_bi, all_ai, all_ti = u_bi, u_ai, u_ti
        for bi_u in range(len(idx.blocks)):
            mb = (all_bi == bi_u)
            if np.any(mb):
                k64 = (all_ai[mb].astype(np.uint64) << np.uint64(32)) | all_ti[mb].astype(np.uint64)
                skip_keys_by_bi[bi_u] = np.unique(k64)

    # Per-locus whitened Fisher-Rao seed-barycenter candidate retrieval (0 ProstT5 calls, 0 Channel-3 B_fold change)
    if use_dense_prefilter:
        bp_bary_seeds: list[list[tuple[int, int, float]]] = []
        bp_bary_ai: list[int] = []
        for ai_b, _, _, sds_b, linfo_b in query_plans:
            for loc_b in linfo_b:
                sl_b = []
                for hi_b in loc_b["seed_indices"]:
                    _, _, bi_b, lti_b, _, ev_b, _, _ = sds_b[hi_b]
                    w_b = float(_smooth_seed_weight(float(ev_b), inclusion_evalue))
                    if w_b > 1e-6:
                        sl_b.append((int(bi_b), int(lti_b), w_b))
                if sl_b:
                    bp_bary_seeds.append(sl_b)
                    bp_bary_ai.append(int(ai_b))
        bp_bary_merged = _retrieve_locus_fm_barycenters(
            bp_bary_seeds, idx, models, blk_digs, use_dense_prefilter=use_dense_prefilter,
        )
        if bp_bary_merged is not None:
            gb_b, gt_b = bp_bary_merged
            for m_i, ai_b in enumerate(bp_bary_ai):
                for c_j in range(gt_b.shape[1]):
                    bi_c = int(gb_b[m_i, c_j]); ti_c = int(gt_b[m_i, c_j])
                    if bi_c >= 0 and ti_c >= 0:
                        prev_surv_by_bi[bi_c].append((ai_b, ti_c))

    return {
        "refined_q": [qi for _, qi, _, _, _ in query_plans],
        "self_dig_by_ai": [sd for _, _, sd, _, _ in query_plans],
        "loci_by_ai": [li for _, _, _, _, li in query_plans],
        "act_off": act_off,
        "act_lens": act_lens,
        "act_3di": out_3di,
        "act_prof": out_prof,
        "act_conf": out_conf,
        "prev_surv_by_bi": prev_surv_by_bi,
        "skip_keys_by_bi": skip_keys_by_bi,
    }


def build_blastx_round_profiles(
    active_q_indices: list[int],
    merged_hits: list[list[dict]],
    max_target_seqs_user: int,
    prev_seed_sigs: list[bytes],
    qdata_orig: dict,
    q_alpha_orig: np.ndarray,
    q_3di_cur: np.ndarray,
    q_prof_cur: np.ndarray,
    q_bias_cur: np.ndarray,
    idx,
    models,
    inclusion_evalue: float,
    n_rounds_total: int,
    seed_guar_by_q_locus: list[list[tuple[int, int, int, tuple[int, int], float]]],
    q_gpu: dict | None = None,
    use_gpu: bool = False,
    use_dense_prefilter: bool = True,
    defer_barycenter: bool = False,
) -> dict | None:
    """OpenMP C++ accelerated, per-locus isolated 6-frame blastx Pass-2 profile builder (active windows only)."""
    blocks_by_id = {b.block_id: (bi, b) for bi, b in enumerate(idx.blocks)}
    blk_digs = [get_block_digests(b) for b in idx.blocks]
    blk_toff = [b._target_views()["t_offsets"] for b in idx.blocks]
    rvq_lut_bx = rvq_conf_scale_lut(getattr(models, "c_cal", None), getattr(idx, "t_conf_packed", False))
    set_rvq_conf_lut(rvq_lut_bx, device="cpu")
    excl_self_name = bool(_TEST_EXCLUDE_SELF_SEEDS_FLAG)

    s_off_0 = qdata_orig["s_offsets"]
    q_aa_0 = qdata_orig["q_aa"]
    q_3di_0 = qdata_orig["q_3di"]
    q_prof_0 = qdata_orig["q_3di_prof"]
    q_conf_0 = qdata_orig["q_conf"] if "q_conf" in qdata_orig else np.ones(len(q_aa_0), dtype=np.float32)
    q_enc_0 = qdata_orig["q_encoded_mask"] if "q_encoded_mask" in qdata_orig else np.ones(len(q_aa_0), dtype=np.uint8)
    wq_i_0 = qdata_orig["win_q_idx"]
    wq_o_0 = qdata_orig["win_q_off"]
    wq_l_0 = qdata_orig["win_q_len"]

    query_plans = []
    boxes_by_bi: dict[int, list[tuple]] = {}
    prev_surv_by_bi: dict[int, list[tuple[int, int, int, int]]] = {bi_0: [] for bi_0 in range(len(idx.blocks))}

    # Pre-index windows by strand index once (O(W) instead of O(Q*W))
    win_slots_by_si: dict[int, list[int]] = {}
    for wi_0, si_0 in enumerate(wq_i_0.tolist()):
        win_slots_by_si.setdefault(si_0, []).append(wi_0)

    for qi in active_q_indices:
        hits_q = merged_hits[qi]
        if not hits_q:
            continue
        qnm = str(qdata_orig["q_names"][qi])

        # Exact translated self-frame 128-bit digests across all 6 full-span frames (with & without trailing stop)
        fr_seqs = []
        for sb_chk in (0, 1):
            osi_c = (qi << 1) | sb_chk
            a_st_c = q_aa_0[int(s_off_0[osi_c]) : int(s_off_0[osi_c + 1])]
            for ph_c in range(3):
                fa_c = a_st_c[ph_c::3]
                if len(fa_c) > 0:
                    fr_seqs.append(np.ascontiguousarray(fa_c, dtype=np.uint8))
                    if fa_c[-1] == 20 and len(fa_c) > 1:
                        fr_seqs.append(np.ascontiguousarray(fa_c[:-1], dtype=np.uint8))
        self_frame_digs: set[tuple[int, int]] = set()
        if fr_seqs:
            f_off = np.zeros(len(fr_seqs) + 1, dtype=np.int64)
            np.cumsum([len(x) for x in fr_seqs], out=f_off[1:])
            fh0, fh1 = target_seq_digests_u64(f_off, np.concatenate(fr_seqs))
            for k_f in range(len(fr_seqs)):
                self_frame_digs.add((int(fh0[k_f]), int(fh1[k_f])))

        raw_seeds = [
            h for h in hits_q
            if float(h["evalue"]) < float(inclusion_evalue)
            and "block_id" in h
            and not (excl_self_name and str(h["sseqid"]) == qnm)
        ]
        if not raw_seeds:
            continue

        seeds: list[tuple] = []
        for st_bit in (0, 1):
            orig_si = (qi << 1) | st_bit
            Ls = int(s_off_0[orig_si + 1] - s_off_0[orig_si])
            st_raw = [h for h in raw_seeds if int(h.get("strand", 0)) == st_bit]
            if not st_raw or Ls <= 0:
                continue
            if len(st_raw) > MAX_PROFILE_SEEDS:
                st_raw.sort(key=lambda h: (float(h["evalue"]), -float(h["bitscore"])))
            keyed_st = []
            seen_d_bx: set[tuple[int, int]] = set()
            cut_bx: tuple[float, float] | None = None
            for h in st_raw:
                ev_f = max(0.0, float(h["evalue"]))
                tier = (round(math.log10(max(1e-300, ev_f)), 6), -round(float(h["bitscore"]), 5))
                if cut_bx is not None and tier > cut_bx:
                    break
                bi_r, _ = blocks_by_id[int(h["block_id"])]
                lti = int(h["loc_ti"])
                dig = (int(blk_digs[bi_r][0][lti]), int(blk_digs[bi_r][1][lti]))
                if dig in self_frame_digs:
                    continue
                qb0 = max(0, int(h.get("s_qstart", 0)) - 24)
                qb1 = min(Ls, int(h.get("s_qend", Ls)) + 24)
                sort_k = (tier[0], tier[1], dig[0], dig[1], str(h["sseqid"]), qb0, qb1)
                keyed_st.append((sort_k, dig, bi_r, lti, h, st_bit, qb0, qb1))
                if dig not in seen_d_bx:
                    seen_d_bx.add(dig)
                    if len(seen_d_bx) == MAX_PROFILE_SEEDS and cut_bx is None:
                        cut_bx = tier
            keyed_st.sort(key=lambda x: x[0])

            kept_st = []
            for item in keyed_st:
                _, dig_i, _, _, _, _, b0_i, b1_i = item
                dup_same_locus = False
                span_i = max(1, b1_i - b0_i)
                for prev_it in kept_st:
                    if prev_it[1] == dig_i:
                        ov = max(0, min(b1_i, prev_it[7]) - max(b0_i, prev_it[6]))
                        if 2 * ov >= min(span_i, max(1, prev_it[7] - prev_it[6])):
                            dup_same_locus = True
                            break
                if dup_same_locus:
                    continue
                kept_st.append(item)
                if len(kept_st) >= MAX_PROFILE_SEEDS:
                    break
            seeds.extend(kept_st)

        if not seeds:
            continue

        # Build connected loci on BOTH strands FIRST so Top-K saturation uses MIN across per-locus floors (multi-gene contig invariant)
        guar_records = seed_guar_by_q_locus[qi]
        loci_plan: list[tuple[int, int, int, list[int], set[tuple[int, int]], float]] = []
        for strand_bit in (0, 1):
            st_ids = [hi for hi, it in enumerate(seeds) if it[5] == strand_bit]
            if not st_ids:
                continue
            st_ids.sort(key=lambda i: (seeds[i][6], seeds[i][7]))
            c_lo, c_hi, c_list = seeds[st_ids[0]][6], seeds[st_ids[0]][7], [st_ids[0]]
            raw_c = []
            for hi_e in st_ids[1:]:
                b0_e, b1_e = seeds[hi_e][6], seeds[hi_e][7]
                if b0_e <= c_hi:
                    c_hi = max(c_hi, b1_e); c_list.append(hi_e)
                else:
                    raw_c.append((c_lo, c_hi, c_list))
                    c_lo, c_hi, c_list = b0_e, b1_e, [hi_e]
            raw_c.append((c_lo, c_hi, c_list))
            for comp_lo, comp_hi, comp_ids in raw_c:
                comp_ids.sort(key=lambda i: seeds[i][0])
                seen_c_dig: set[tuple[int, int]] = set()
                kept_ids: list[int] = []
                loc_evs: list[float] = []
                for hi_g in comp_ids:
                    _, dig_s, _, _, h, _, b0_s, b1_s = seeds[hi_g]
                    if dig_s in seen_c_dig:
                        continue
                    seen_c_dig.add(dig_s)
                    kept_ids.append(hi_g)
                    g_ev = None
                    for rec_sb, rec_lo, rec_hi, rec_dig, rec_ev in guar_records:
                        if rec_sb == strand_bit and rec_dig == dig_s and min(b1_s, rec_hi) > max(b0_s, rec_lo):
                            g_ev = rec_ev
                            break
                    if g_ev is None:
                        g_ev = max(0.0, float(h["evalue"]))
                        guar_records.append((strand_bit, b0_s, b1_s, dig_s, g_ev))
                    loc_evs.append(float(g_ev))
                g_fl_c = _smooth_floor(loc_evs, inclusion_evalue, n_rounds_total)
                loci_plan.append((strand_bit, comp_lo, comp_hi, kept_ids, seen_c_dig, g_fl_c))

        if not loci_plan:
            continue

        # Always refine every seeded query regardless of -k so Pass-2 profiles and Bonferroni charges stay -k invariant.

        sig_parts = sorted(
            bytes([it[5]]) + it[1][0].to_bytes(8, "little") + it[1][1].to_bytes(8, "little")
            + int(it[6]).to_bytes(4, "little") + int(it[7]).to_bytes(4, "little")
            for it in seeds
        )
        sig = hashlib.blake2b(b"".join(sig_parts), digest_size=16).digest()
        if sig == prev_seed_sigs[qi]:
            continue
        prev_seed_sigs[qi] = sig

        ai = len(query_plans)
        # Pass-2 relies strictly on profile-conditioned retrieval (prev_surv_by_bi empty for speed & -e invariance).

        for hi, (_, _, bi_r, lti, h, st_bit, qb0, qb1) in enumerate(seeds):
            orig_si = (qi << 1) | st_bit
            ts0 = int(blk_toff[bi_r][lti]); ts1 = int(blk_toff[bi_r][lti + 1])
            Lt_f = max(1, ts1 - ts0)
            tb0 = max(0, int(h["sstart"]) - 1 - 8)
            tb1 = min(Lt_f, int(h["send"]) + 8)
            boxes_by_bi.setdefault(bi_r, []).append((ai, hi, orig_si, lti, qb0, max(0, qb1 - qb0), tb0, max(0, tb1 - tb0)))
        query_plans.append((ai, qi, self_frame_digs, seeds, loci_plan))

    if not query_plans:
        return None

    traced_bx_idx, flat_pools_bx = _run_box_tracebacks_by_block(
        boxes_by_bi, idx, models,
        s_off_0, q_aa_0, q_3di_cur, q_alpha_orig, q_bias_cur, q_prof_cur,
        CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_FS_J, CALIBRATED_STOP_PEN, 3, rvq_lut_bx,
        q_gpu=q_gpu, use_gpu=use_gpu,
    )

    strand_lens = [
        int(s_off_0[((qi_p << 1) | sb_p) + 1] - s_off_0[(qi_p << 1) | sb_p])
        for _, qi_p, _, _, _ in query_plans
        for sb_p in (0, 1)
    ]
    s_lens_act = np.array(strand_lens, dtype=np.int32)
    s_off_act = np.zeros(len(s_lens_act) + 1, dtype=np.int64)
    np.cumsum(s_lens_act, out=s_off_act[1:])
    tot_act_nt = int(s_off_act[-1])
    act_aa_flat = np.empty(tot_act_nt, dtype=np.uint8)
    act_3di_flat = np.empty(tot_act_nt, dtype=np.uint8)
    act_prof_flat = np.empty((tot_act_nt, 20), dtype=np.int8)
    act_conf_flat = np.empty(tot_act_nt, dtype=np.float32)
    act_enc_mask = np.empty(tot_act_nt, dtype=np.uint8)
    act_upd_mask = np.zeros(tot_act_nt, dtype=np.uint8)

    for ai, qi, _, _, _ in query_plans:
        for sb in (0, 1):
            osi = (qi << 1) | sb; nsi = (ai << 1) | sb
            ss0, ss1 = int(s_off_0[osi]), int(s_off_0[osi + 1])
            as0, as1 = int(s_off_act[nsi]), int(s_off_act[nsi + 1])
            act_aa_flat[as0:as1] = q_aa_0[ss0:ss1]
            act_3di_flat[as0:as1] = q_3di_0[ss0:ss1]
            act_prof_flat[as0:as1] = q_prof_0[ss0:ss1]
            act_conf_flat[as0:as1] = q_conf_0[ss0:ss1]
            act_enc_mask[as0:as1] = q_enc_0[ss0:ss1]

    # Batch single-locus strands straight into OpenMP C++ henikoff_3di_profiles_batch_fast (flat pool, zero concat)!
    j_qbase, j_qlen, j_obase = [], [], []
    j_seed_off = [0]
    s_col_off = [0]
    sl_items_x: list[tuple[int, int, int, float]] = []
    multi_locus_strands = []
    for ai, qi, _, seeds, loci_plan in query_plans:
        for sb in (0, 1):
            sb_loci = [lp for lp in loci_plan if lp[0] == sb]
            if not sb_loci:
                continue
            osi = (qi << 1) | sb; nsi = (ai << 1) | sb
            ss0, ss1 = int(s_off_0[osi]), int(s_off_0[osi + 1])
            as0 = int(s_off_act[nsi])
            if len(sb_loci) == 1:
                j_qbase.append(ss0); j_qlen.append(ss1 - ss0); j_obase.append(as0)
                for hi_g in sb_loci[0][3]:
                    p_h = float(_smooth_seed_weight(float(seeds[hi_g][4]["evalue"]), inclusion_evalue))
                    tr = traced_bx_idx.get((ai, hi_g))
                    if tr is not None and p_h > 1e-6:
                        pid, d0, d1 = tr
                        sl_items_x.append((pid, d0, d1, p_h))
                        s_col_off.append(s_col_off[-1] + (d1 - d0))
                j_seed_off.append(len(s_col_off) - 1)
            else:
                multi_locus_strands.append((ai, qi, sb, seeds, sb_loci))

    if j_qbase:
        tot_cx = s_col_off[-1]
        c_qp = np.empty(tot_cx, dtype=np.int32)
        c_ta = np.empty(tot_cx, dtype=np.uint8)
        c_ts = np.empty(tot_cx, dtype=np.uint8)
        c_tc = np.empty(tot_cx, dtype=np.float32)
        c_cp = np.empty(tot_cx, dtype=np.float32)
        cur = 0
        for pid, d0, d1, p_h in sl_items_x:
            n_c = d1 - d0
            p_qp, p_ta, p_ts, p_tc = flat_pools_bx[pid]
            c_qp[cur : cur + n_c] = p_qp[d0:d1]
            c_ta[cur : cur + n_c] = p_ta[d0:d1]
            c_ts[cur : cur + n_c] = p_ts[d0:d1]
            tc_s = p_tc[d0:d1]
            c_tc[cur : cur + n_c] = tc_s
            c_cp[cur : cur + n_c] = tc_s * np.float32(p_h)
            cur += n_c
        ok_cpp = henikoff_3di_profiles_batch_fast(
            np.array(j_qbase, dtype=np.int64), np.array(j_qlen, dtype=np.int32), np.array(j_obase, dtype=np.int64),
            np.array(j_seed_off, dtype=np.int32), np.array(s_col_off, dtype=np.int64),
            c_qp, c_ta, c_ts, c_cp, c_tc,
            q_aa_0, q_3di_0, q_prof_0, q_conf_0,
            EXP_LAM_REF_MAT3DI_NATS, float(LAM_3DI_JOINT), float(PROF_3DI_SCALE),
            act_3di_flat, act_prof_flat, act_conf_flat, act_upd_mask,
        )
        if not ok_cpp:
            for ai, qi, _, seeds, loci_plan in query_plans:
                for sb in (0, 1):
                    sb_loci = [lp for lp in loci_plan if lp[0] == sb]
                    if len(sb_loci) != 1:
                        continue
                    osi = (qi << 1) | sb; nsi = (ai << 1) | sb
                    ss0, ss1 = int(s_off_0[osi]), int(s_off_0[osi + 1])
                    as0 = int(s_off_act[nsi])
                    ivs = []
                    for hi_g in sb_loci[0][3]:
                        p_h = float(_smooth_seed_weight(float(seeds[hi_g][4]["evalue"]), inclusion_evalue))
                        tr = traced_bx_idx.get((ai, hi_g))
                        if tr is not None and p_h > 1e-6:
                            pid, d0, d1 = tr
                            p_qp, p_ta, p_ts, p_tc = flat_pools_bx[pid]
                            tc_a = p_tc[d0:d1]
                            ivs.append((p_qp[d0:d1], p_ta[d0:d1].astype(np.int32), p_ts[d0:d1].astype(np.int32), (p_h * tc_a).astype(np.float64), tc_a.astype(np.float64)))
                    uc_i, u3, up, uc = _henikoff_sparse_3di_profile_np(q_aa_0[ss0:ss1], q_3di_0[ss0:ss1], q_prof_0[ss0:ss1], q_conf_0[ss0:ss1], ivs, copy_full=False)
                    if len(uc_i) > 0:
                        act_3di_flat[as0 + uc_i] = u3; act_prof_flat[as0 + uc_i] = up
                        act_conf_flat[as0 + uc_i] = uc; act_upd_mask[as0 + uc_i] = 1

    for ai, qi, sb, seeds, sb_loci in multi_locus_strands:
        osi = (qi << 1) | sb; nsi = (ai << 1) | sb
        ss0, ss1 = int(s_off_0[osi]), int(s_off_0[osi + 1])
        as0 = int(s_off_act[nsi])
        for lp in sb_loci:
            ivs = []
            for hi_g in lp[3]:
                p_h = float(_smooth_seed_weight(float(seeds[hi_g][4]["evalue"]), inclusion_evalue))
                tr = traced_bx_idx.get((ai, hi_g))
                if tr is not None and p_h > 1e-6:
                    pid, d0, d1 = tr
                    p_qp, p_ta, p_ts, p_tc = flat_pools_bx[pid]
                    tc_a = p_tc[d0:d1]
                    ivs.append((p_qp[d0:d1], p_ta[d0:d1].astype(np.int32), p_ts[d0:d1].astype(np.int32), (p_h * tc_a).astype(np.float64), tc_a.astype(np.float64)))
            uc_i, u3, up, uc = _henikoff_sparse_3di_profile_np(q_aa_0[ss0:ss1], q_3di_0[ss0:ss1], q_prof_0[ss0:ss1], q_conf_0[ss0:ss1], ivs, copy_full=False)
            if len(uc_i) > 0:
                act_3di_flat[as0 + uc_i] = u3; act_prof_flat[as0 + uc_i] = up
                act_conf_flat[as0 + uc_i] = uc; act_upd_mask[as0 + uc_i] = 1

    # Exact unbeatable-pair skip set per block for blastx: ((ai << 1) | sb) << 32 | ti
    bx_skip_lists: dict[int, list[int]] = {}
    for ai_s, qi_s, _, sds_s, lplan_s in query_plans:
        for sb_s in (0, 1):
            sb_l = [lp for lp in lplan_s if lp[0] == sb_s]
            if len(sb_l) != 1:
                continue
            gfl_s = float(sb_l[0][5])
            nsi_s = (ai_s << 1) | sb_s
            hi_prefix = nsi_s << 32
            for s_it in sds_s:
                if s_it[5] == sb_s:
                    bx_skip_lists.setdefault(s_it[2], []).append(hi_prefix | int(s_it[3]))
            for h_s in merged_hits[qi_s]:
                if "block_id" in h_s and int(h_s.get("strand", 0)) == sb_s:
                    if float(n_rounds_total) * float(h_s["evalue"]) <= gfl_s:
                        bi_h, _ = blocks_by_id[int(h_s["block_id"])]
                        bx_skip_lists.setdefault(bi_h, []).append(hi_prefix | int(h_s["loc_ti"]))
    skip_keys_bx_by_bi = {bi_u: np.unique(np.array(vals, dtype=np.uint64)) for bi_u, vals in bx_skip_lists.items() if vals}

    act_enc_mask |= act_upd_mask

    refined_q: list[int] = []
    act_q_names: list[str] = []
    act_q_nt_lens: list[int] = []
    act_win_si: list[int] = []
    act_win_off: list[int] = []
    act_win_len: list[int] = []
    act_win_pool_list: list[np.ndarray] = []
    act_win_fconf_list: list[np.ndarray] = []
    loci_by_ai: list[list[dict]] = []
    self_digs_by_ai: list[set[tuple[int, int]]] = []

    for ai, qi, sf_digs, _, loci_plan in query_plans:
        refined_q.append(qi)
        self_digs_by_ai.append(sf_digs)
        act_q_names.append(qdata_orig["q_names"][qi])
        act_q_nt_lens.append(int(qdata_orig["q_nt_lens"][qi]))
        q_loci = [
            {"strand": sb, "s_lo": clo, "s_hi": chi, "seed_digests": sdigs, "guarantor_floor": gfl}
            for sb, clo, chi, _, sdigs, gfl in loci_plan
        ]
        loci_by_ai.append(q_loci)
        for sb in (0, 1):
            osi = (qi << 1) | sb; nsi = (ai << 1) | sb
            as0, as1 = int(s_off_act[nsi]), int(s_off_act[nsi + 1])
            upd_st = act_upd_mask[as0:as1]
            if not np.any(upd_st):
                continue
            for wi_orig in win_slots_by_si.get(osi, ()):
                wo = int(wq_o_0[wi_orig]); wl = int(wq_l_0[wi_orig])
                if np.any(upd_st[wo : wo + wl]):
                    act_win_si.append(nsi); act_win_off.append(wo); act_win_len.append(wl)
                    if len(qdata_orig.get("win_pooled", ())) > wi_orig:
                        act_win_pool_list.append(qdata_orig["win_pooled"][wi_orig])
                    if len(qdata_orig.get("win_frame_conf", ())) > wi_orig:
                        act_win_fconf_list.append(qdata_orig["win_frame_conf"][wi_orig])

    if not act_win_si:
        return None

    qdata_act = {
        "q_names": act_q_names,
        "q_nt_lens": np.array(act_q_nt_lens, dtype=np.int32),
        "s_lens": s_lens_act,
        "s_offsets": s_off_act,
        "q_aa": act_aa_flat,
        "q_3di": act_3di_flat,
        "q_conf": act_conf_flat,
        "q_encoded_mask": act_enc_mask,
        "q_3di_prof": act_prof_flat if tot_act_nt > 0 else None,
        "win_q_idx": np.array(act_win_si, dtype=np.int32),
        "win_q_off": np.array(act_win_off, dtype=np.int32),
        "win_q_len": np.array(act_win_len, dtype=np.int32),
        "win_pooled": np.stack(act_win_pool_list, axis=0) if act_win_pool_list else np.empty((0, 3, 1), dtype=np.float32),
        "win_frame_conf": np.stack(act_win_fconf_list, axis=0) if act_win_fconf_list else np.empty((0, 3), dtype=np.float32),
    }

    # Per-locus whitened Fisher-Rao seed-barycenter candidate retrieval for active blastx windows
    bx_bary_seeds: list[list[tuple[int, int, float]]] = []
    bx_bary_wins: list[list[tuple[int, int, int]]] = []
    if use_dense_prefilter:
        win_by_nsi: dict[int, list[tuple[int, int]]] = {}
        for nsi_w, wo_w, wl_w in zip(act_win_si, act_win_off, act_win_len):
            win_by_nsi.setdefault(int(nsi_w), []).append((int(wo_w), int(wl_w)))
        for ai_b, _, _, sds_b, lplan_b in query_plans:
            if not sds_b:
                continue
            for sb_b, clo_b, chi_b, hids_b, _, _ in lplan_b:
                if not hids_b:
                    continue
                nsi_b = (ai_b << 1) | sb_b
                ov_wins = [(nsi_b, wo_w, wl_w) for wo_w, wl_w in win_by_nsi.get(nsi_b, ()) if int(chi_b) > wo_w and int(clo_b) < wo_w + wl_w]
                if not ov_wins:
                    continue
                sl_x = []
                for hi_b in hids_b:
                    _, _, bi_b, lti_b, h_b, _, _, _ = sds_b[hi_b]
                    w_b = float(_smooth_seed_weight(float(h_b["evalue"]), inclusion_evalue))
                    if w_b > 1e-6:
                        sl_x.append((int(bi_b), int(lti_b), w_b))
                if sl_x:
                    bx_bary_seeds.append(sl_x)
                    bx_bary_wins.append(ov_wins)
        if not defer_barycenter and bx_bary_seeds:
            bx_bary_merged = _retrieve_locus_fm_barycenters(
                bx_bary_seeds, idx, models, blk_digs, use_dense_prefilter=use_dense_prefilter,
            )
            if bx_bary_merged is not None:
                gb_x, gt_x = bx_bary_merged
                for m_i, ov_wins in enumerate(bx_bary_wins):
                    for c_j in range(gt_x.shape[1]):
                        bi_c = int(gb_x[m_i, c_j]); ti_c = int(gt_x[m_i, c_j])
                        if bi_c >= 0 and ti_c >= 0:
                            for nsi_w, wo_w, wl_w in ov_wins:
                                prev_surv_by_bi[bi_c].append((nsi_w, ti_c, wo_w, wl_w))

    ret_bx = {
        "refined_q": refined_q,
        "self_digs_by_ai": self_digs_by_ai,
        "qdata_act": qdata_act,
        "loci_by_ai": loci_by_ai,
        "prev_surv_by_bi": prev_surv_by_bi,
        "skip_keys_by_bi": skip_keys_bx_by_bi,
    }
    if defer_barycenter:
        ret_bx["bary_seeds"] = bx_bary_seeds
        ret_bx["bary_wins"] = bx_bary_wins
        ret_bx["blk_digs"] = blk_digs
    return ret_bx
