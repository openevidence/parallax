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
from ._device import backend, driver, send as to_device

import hashlib
import math
import numpy as np

from ._host_arrays import compute_3di_comp_bias_cpu, gather_aligned_dual_columns_fast, henikoff_3di_profiles_batch_fast, henikoff_dual_profiles_batch_fast, target_seq_digests_u64
from ._topk import BlockTopK
from .dp import _ProfileColumns, _TCONF_SQRT_LUT, fsw3_trace_box_columns_batch_cuda, fsw3_trace_box_columns_batch_fast, set_rvq_conf_lut
from .tables import (
    BLOSUM62_NATS,
    EXP_KA_MAT3DI_NATS,
    LAM_3DI_KA_ROOT,
    CALIBRATED_W_3DI_MAX,
    STOP_IDX,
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
    if len(per_blk_ids) == 1:
        t = per_blk_ids[0]
        s = per_blk_scores[0]
        if (t.dtype == np.int32 and s.dtype == np.float32 and t.shape == s.shape
                and t.shape[1] and np.all(t >= 0) and np.all(np.isfinite(s))):
            score = np.round(s.astype(np.float64), 6)
            if np.all(score[:, :-1] >= score[:, 1:]):
                i, j = np.nonzero(score[:, :-1] == score[:, 1:])
                a, b = t[i, j], t[i, j + 1]
                h0, h1 = blk_digs[0]
                if np.all((h0[a] < h0[b]) | ((h0[a] == h0[b]) & (h1[a] <= h1[b]))):
                    ids = t[:, :top_k].copy()
                    return np.zeros_like(ids), ids
    acc = BlockTopK(top_k, digests=blk_digs)
    for bi, (ti, scores) in enumerate(zip(per_blk_ids, per_blk_scores)):
        acc.add(bi, ti, scores)
    return acc.result()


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
    sizes = np.fromiter(map(len, bary_seed_lists), dtype=np.int64, count=len(bary_seed_lists))
    starts = np.r_[np.int64(0), np.cumsum(sizes)]
    flat = np.fromiter((s for locus in bary_seed_lists for s in locus),
                       dtype=[("b", "i4"), ("t", "i8"), ("w", "f8")], count=int(starts[-1]))
    return _retrieve_seed_columns(starts, flat["b"], flat["t"], flat["w"], idx, models, blk_digs)


def _retrieve_seed_columns_for_manifold(starts, blocks, targets, weights, blks_list, n_targets_tot, fm, dev, blk_digs):
    if len(starts) < 2 or fm is None or not blks_list or not all(b is not None and fm.supports_block(b) for b in blks_list):
        return None
    M = len(starts) - 1
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    if len(blks_list) == 1 and np.all(blocks == 0) and targets.dtype == np.int32:
        from ._host_arrays import fast_unique_int32_inverse
        ids, inverse = fast_unique_int32_inverse(targets)
        mats = [fm.whiten_targets_by_idx(blks_list[0], ids, device=dev)]
    else:
        rank = np.lexsort((targets, blocks))
        b, t = blocks[rank], targets[rank]
        new = np.r_[True, (b[1:] != b[:-1]) | (t[1:] != t[:-1])][:len(rank)]
        inverse = np.empty(len(rank), dtype=np.int64)
        inverse[rank] = np.cumsum(new, dtype=np.int64) - 1
        mats = [fm.whiten_targets_by_idx(blks_list[bi], t[new & (b == bi)], device=dev)
                for bi in np.unique(b)]
    bary_wq = np.zeros((M, fm.dim), dtype=np.float32)
    u_dig0 = np.empty(0, dtype=np.uint64)
    u_dig1 = np.empty(0, dtype=np.uint64)
    mat_keep = None
    if mats:
        from ._host_arrays import locus_sums
        mat = mats[0] if len(mats) == 1 else np.concatenate(mats)
        del mats
        if len(blks_list) == 1 and np.all(blocks == 0) and targets.dtype == np.int32:
            u_dig0 = blk_digs[0][0][ids]
            u_dig1 = blk_digs[0][1][ids]
        else:
            u_b = b[new]
            u_t = t[new]
            u_dig0 = np.array([int(blk_digs[int(bi_u)][0][int(ti_u)]) for bi_u, ti_u in zip(u_b, u_t)], dtype=np.uint64)
            u_dig1 = np.array([int(blk_digs[int(bi_u)][1][int(ti_u)]) for bi_u, ti_u in zip(u_b, u_t)], dtype=np.uint64)
        inverse = np.ascontiguousarray(inverse, dtype=np.int64).reshape(-1)
        sums = locus_sums(starts, inverse, weights, mat)
        if sums is None:
            sums = np.zeros((M, fm.dim), dtype=np.float64)
            for i in range(M):
                for j in range(starts[i], starts[i + 1]):
                    if weights[j] > 1e-8:
                        sums[i] += float(weights[j]) * mat[inverse[j]].astype(np.float64)
        mat_keep = mat
        for i, acc in enumerate(sums):
            nrm = float(np.linalg.norm(acc))
            if nrm > 1e-8:
                bary_wq[i] = (acc / nrm).astype(np.float32)
        del sums
    from .engine import SPARSE_TOP_K
    k_bary = min(int(n_targets_tot), 2 * int(SPARSE_TOP_K))
    if k_bary <= 0:
        return None

    # Build Spherical-Henikoff de-clumped multi-clade prototype rows [barycenter, seed_1, ..., seed_16]
    # sorted strictly by (w_hen descending, 128-bit digest ascending) for exact 1b == 4b == shuf4b invariance!
    bank, stack_sc, source, P_num = bary_wq, None, None, 1
    if mat_keep is not None and M > 0:
        MAX_S = 16
        from ._spherical import prototypes, query_rows
        indices, charges = prototypes(starts, weights, inverse, u_dig0, u_dig1, mat_keep, MAX_S)
        bank, stack_sc, source = query_rows(bary_wq, mat_keep, indices, charges)
        P_num += len(indices)
    del mat_keep
    _mu_rev_cos = float(getattr(fm, "mu_rev_cos", 0.0))

    def _query_stack_block(blk, K_blk: int, digs_b):
        from ._host_arrays import prototype_union
        ids, scores = fm.dense_topk_whitened(bank, blk, K_blk, device=dev, return_scores=True, blk_digs=digs_b)
        if P_num == 1:
            return ids, scores
        result = prototype_union(ids, scores, source, stack_sc, _mu_rev_cos, M, digs_b)
        if result is not None:
            return result
        di_all = np.full((len(source), K_blk), -1, dtype=np.int32)
        ds_all = np.full((len(source), K_blk), -1e9, dtype=np.float32)
        active = source >= 0
        di_all[active] = ids[source[active]]
        ds_all[active] = scores[source[active]]
        return _collapse_proto_per_block(di_all, ds_all, K_blk, digs_b)

    def _collapse_proto_per_block(di_all: np.ndarray, ds_all: np.ndarray, K_blk: int, digs_b: tuple[np.ndarray, np.ndarray]):
        if P_num == 1:
            return di_all, ds_all
        # Scale strictly positive cosine excess above mu_rev_cos (never inverts negative cosines!)
        _excess = np.maximum(0.0, ds_all - _mu_rev_cos)
        ds_scaled = np.where(di_all >= 0, _mu_rev_cos + _excess * stack_sc[:, None], -1e9).astype(np.float32)
        di_3d = di_all.reshape(P_num, M, K_blk).transpose(1, 0, 2).reshape(M, P_num * K_blk)
        ds_3d = ds_scaled.reshape(P_num, M, K_blk).transpose(1, 0, 2).reshape(M, P_num * K_blk)
        out_i = np.full((M, K_blk), -1, dtype=np.int32)
        out_s = np.full((M, K_blk), -1e9, dtype=np.float32)
        h0_b, h1_b = digs_b
        W_c = P_num * K_blk
        row_flat = np.repeat(np.arange(M, dtype=np.int32), W_c)
        ti_flat = di_3d.ravel()
        sc_flat = ds_3d.ravel()
        ok_m = ti_flat >= 0
        if not np.any(ok_m):
            return out_i, out_s
        rf = row_flat[ok_m]; tf = ti_flat[ok_m]; sf = sc_flat[ok_m]
        ord1 = np.lexsort((-sf, tf, rf))
        rf1 = rf[ord1]; tf1 = tf[ord1]; sf1 = sf[ord1]
        keep1 = np.empty(len(rf1), dtype=bool)
        keep1[0] = True
        if len(rf1) > 1:
            keep1[1:] = (rf1[1:] != rf1[:-1]) | (tf1[1:] != tf1[:-1])
        rf_u = rf1[keep1]; tf_u = tf1[keep1]; sf_u = sf1[keep1]
        q_sc = np.rint(sf_u.astype(np.float64) * 1e6)
        ord2 = np.lexsort((h1_b[tf_u], h0_b[tf_u], -q_sc, rf_u))
        rf_f = rf_u[ord2]; tf_f = tf_u[ord2]; sf_f = sf_u[ord2]
        starts = np.searchsorted(rf_f, np.arange(M, dtype=np.int32), side="left")
        ends = np.searchsorted(rf_f, np.arange(M, dtype=np.int32), side="right")
        cnts = np.minimum(K_blk, ends - starts)
        for i_l in np.flatnonzero(cnts > 0):
            n_k = int(cnts[i_l]); s_i = int(starts[i_l])
            out_i[i_l, :n_k] = tf_f[s_i : s_i + n_k]
            out_s[i_l, :n_k] = sf_f[s_i : s_i + n_k]
        return out_i, out_s

    if len(blks_list) == 1:
        blk = blks_list[0]
        if blk.n_targets <= 0:
            return np.full((M, 0), -1, dtype=np.int32), np.full((M, 0), -1, dtype=np.int32)
        K_b0 = min(blk.n_targets, k_bary)
        di_b, ds_b = _query_stack_block(blk, K_b0, blk_digs[0])
        return _merge_digest_tiebreak_topk([di_b], [ds_b], k_bary, blk_digs)
    best = BlockTopK(k_bary, digests=blk_digs)
    for bi, blk in enumerate(blks_list):
        if blk.n_targets <= 0:
            continue
        K_bi = min(blk.n_targets, k_bary)
        di_b, ds_b = _query_stack_block(blk, K_bi, blk_digs[bi])
        best.add(bi, di_b, ds_b)
        del di_b, ds_b
        if hasattr(blk, "release_transient"):
            blk.release_transient()
    return best.result()


def _retrieve_seed_columns(starts, blocks, targets, weights, idx, models, blk_digs):
    """Whiten each (block, target) once and retrieve Dual-Depth (L24 U L12) seed barycenters."""
    fm = getattr(models, "fold_manifold", None)
    if fm is None or len(starts) < 2:
        return None
    n_tot = int(getattr(idx, "n_targets", sum(int(getattr(b, "n_targets", 0)) for b in idx.blocks)))
    dev = models.device if str(getattr(models, "device", "cpu")).startswith("cuda") else "cpu"
    res_top = _retrieve_seed_columns_for_manifold(
        starts, blocks, targets, weights, idx.blocks, n_tot, fm, dev, blk_digs,
    )
    if res_top is None:
        return None
    fmm = getattr(models, "fold_manifold_mid", None)
    if fmm is not None:
        mid_blks = [b.get_mid_view(fmm) if hasattr(b, "get_mid_view") else None for b in idx.blocks]
        if mid_blks and all(mb is not None for mb in mid_blks):
            res_mid = _retrieve_seed_columns_for_manifold(
                starts, blocks, targets, weights, mid_blks, n_tot, fmm, dev, blk_digs,
            )
            if res_mid is not None and res_mid[0].size > 0:
                return (
                    np.concatenate([res_top[0], res_mid[0]], axis=1),
                    np.concatenate([res_top[1], res_mid[1]], axis=1),
                )
    return res_top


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
    aa = np.ascontiguousarray(blk.t_aa)
    digs = target_seq_digests_u64(blk.t_offsets, aa)
    # The digest scan can precede any device upload. Do not leave the
    # entire database resident while preparing the first query chunk.
    from . import _stream
    _stream._forget(_stream._mapping(aa))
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




def _decode_pq4_unit_np(pq4_arr: np.ndarray, pq_cb: np.ndarray) -> np.ndarray:
    u = pq4_arr.view(np.uint32)
    c0 = (u & 0xFF).astype(np.intp)
    c1 = ((u >> 8) & 0xFF).astype(np.intp)
    c2 = ((u >> 16) & 0xFF).astype(np.intp)
    c3 = ((u >> 24) & 0xFF).astype(np.intp)
    z = np.concatenate([pq_cb[0, c0], pq_cb[1, c1], pq_cb[2, c2], pq_cb[3, c3]], axis=1)
    nrm = np.linalg.norm(z, axis=1, keepdims=True)
    return (z / np.maximum(1e-8, nrm)).astype(np.float64)


def _henikoff_sparse_dual_profile_np(
    q_aa_sl: np.ndarray,
    q_3di_sl: np.ndarray,
    q_prof_sl: np.ndarray,
    q_conf_sl: np.ndarray,
    seed_intervals_ext: list[tuple],
    *,
    q_z_sl: np.ndarray | None = None,
    q_tok_enc_sl: np.ndarray | None = None,
    c256_f32: np.ndarray | None = None,
    pq_cb_f32: np.ndarray | None = None,
    mu_conf_rev: float = 0.454634,
    c_cal_val: float = 0.72,
    beta: float = LAM_3DI_KA_ROOT,
    prof_scale: float = PROF_3DI_SCALE,
    exp_beta_m3di: np.ndarray = EXP_KA_MAT3DI_NATS,
):
    """Exact NumPy twin of `henikoff_dual_profiles_batch_cpp` for multi-locus queries."""
    L_q = len(q_aa_sl)
    empty_c = np.empty(0, dtype=np.int32)
    if not seed_intervals_ext or L_q == 0:
        return empty_c, np.empty(0, np.uint8), np.empty((0, 20), np.int8), np.empty(0, np.float32), None, None, None
    filtered = []
    for item in seed_intervals_ext:
        qp, ta, ts, cp, tc, vq, pq4, hts = item
        if len(qp) == 0:
            continue
        ok = (qp >= 0) & (qp < L_q) & (ta >= 0) & (ta < 20) & (ts >= 0) & (ts < 20) & (cp > 1e-6)
        if np.any(ok):
            qp_ok = qp[ok]
            ok2 = q_aa_sl[qp_ok] < 20
            if np.any(ok2):
                filtered.append((
                    qp_ok[ok2], ta[ok][ok2].astype(np.int32), ts[ok][ok2].astype(np.int32),
                    cp[ok][ok2].astype(np.float64), tc[ok][ok2].astype(np.float64),
                    vq[ok][ok2].astype(np.int32), pq4[ok][ok2], hts[ok][ok2],
                ))
    if not filtered:
        return empty_c, np.empty(0, np.uint8), np.empty((0, 20), np.int8), np.empty(0, np.float32), None, None, None

    act_cols = np.unique(np.concatenate([x[0] for x in filtered]))
    C = len(act_cols); M_s = len(filtered)
    msa_aa_c = np.full((M_s, C), -1, dtype=np.int32)
    msa_st_c = np.full((M_s, C), -1, dtype=np.int32)
    msa_vq_c = np.zeros((M_s, C), dtype=np.int32)
    msa_pq4_c = np.zeros((M_s, C), dtype=np.int32)
    msa_hts_c = np.zeros((M_s, C), dtype=bool)
    cp_c = np.zeros((M_s, C), dtype=np.float64)
    tc_c = np.zeros((M_s, C), dtype=np.float64)
    vh_c = np.zeros((M_s, C), dtype=bool)
    for m_i, (qp_m, ta_m, ts_m, cp_m, tc_m, vq_m, pq4_m, hts_m) in enumerate(filtered):
        ci = np.searchsorted(act_cols, qp_m)
        msa_aa_c[m_i, ci] = ta_m; msa_st_c[m_i, ci] = ts_m
        msa_vq_c[m_i, ci] = vq_m; msa_pq4_c[m_i, ci] = pq4_m; msa_hts_c[m_i, ci] = (hts_m > 0)
        cp_c[m_i, ci] = cp_m; tc_c[m_i, ci] = tc_m; vh_c[m_i, ci] = True

    q_aa_c = np.where(q_aa_sl[act_cols] < 20, q_aa_sl[act_cols].astype(np.int32), 0)
    q_has_3di = ((q_3di_sl[act_cols].astype(np.int32) & 0x1F) < 20) & (q_conf_sl[act_cols] > 0.0)
    aa_grid = np.arange(20, dtype=np.int32)[:, None]
    aa_counts = (q_aa_c[None, :] == aa_grid).astype(np.int32) + ((msa_aa_c[:, None, :] == aa_grid[None, :, :]) & vh_c[:, None, :]).sum(axis=0)
    k_aa = np.maximum(1, (aa_counts > 0).sum(axis=0)).astype(np.float64)
    c_idx = np.arange(C)
    u0_seq = float((1.0 / (k_aa * np.maximum(1, aa_counts[q_aa_c, c_idx]).astype(np.float64))).mean())
    u0 = np.where(q_has_3di, u0_seq, 0.0)
    cnt_h = np.take_along_axis(aa_counts, np.where(vh_c, msa_aa_c, 0), axis=0).astype(np.float64)
    uh_col = np.where(vh_c, 1.0 / (k_aa[None, :] * np.maximum(1.0, cnt_h)), 0.0)
    uh = np.where(vh_c, uh_col.sum(axis=1, keepdims=True) / np.maximum(1.0, vh_c.sum(axis=1, keepdims=True)), 0.0)

    wh_eff = uh * cp_c
    fam_sum = wh_eff.sum(axis=0)
    ok_u = fam_sum > 1e-9
    if not np.any(ok_u):
        return empty_c, np.empty(0, np.uint8), np.empty((0, 20), np.int8), np.empty(0, np.float32), None, None, None

    w_tot = np.maximum(1e-12, u0 + fam_sum)
    inv_wtot = 1.0 / w_tot
    theta_0 = (u0 * inv_wtot)[:, None]

    if c256_f32 is not None:
        c256_64 = c256_f32.astype(np.float64)
        oh_fallback = np.eye(20, dtype=np.float64)[np.clip(msa_st_c, 0, 19)]
        seed_p20 = np.where(msa_hts_c[:, :, None], c256_64[np.clip(msa_vq_c, 0, 255)], oh_fallback)
        state_w = (wh_eff[:, :, None] * seed_p20 * vh_c[:, :, None]).sum(axis=0)
    else:
        st_grid = np.arange(20, dtype=np.int32)[None, :, None]
        state_w = (wh_eff[:, None, :] * ((msa_st_c[:, None, :] == st_grid) & vh_c[:, None, :])).sum(axis=0).T

    s_q0 = q_prof_sl[act_cols].astype(np.float64) / float(prof_scale)
    q_st_oh = np.zeros((C, 20), dtype=np.float64)
    q_st_oh[c_idx, np.clip(q_3di_sl[act_cols].astype(np.int32) & 0x1F, 0, 19)] = q_has_3di.astype(np.float64)
    p_mix = theta_0 * q_st_oh + (state_w * inv_wtot[:, None])
    l_q0 = np.where(q_has_3di[:, None], np.exp(float(beta) * s_q0), 1.0)
    l_mix = np.maximum(1e-6, theta_0 * l_q0 + (state_w * inv_wtot[:, None]) @ exp_beta_m3di)
    s_new = np.log(l_mix) / float(beta)
    prof_new_c = np.clip(np.rint(s_new * float(prof_scale)), -127.0, 127.0).astype(np.int8)
    best_t_c = np.argmax(p_mix, axis=1).astype(np.uint8)
    fam_conf = np.clip((wh_eff * tc_c).sum(axis=0) / np.maximum(1e-12, fam_sum), 0.0, 1.0)
    conf_new_c = np.where(q_has_3di, q_conf_sl[act_cols].astype(np.float64), fam_conf).astype(np.float32)

    z_new_u, conf_tok_u = None, None
    if q_z_sl is not None and pq_cb_f32 is not None:
        qz_f = q_z_sl[act_cols].astype(np.float64)
        qz_n = np.linalg.norm(qz_f, axis=1, keepdims=True)
        q_enc_ok = (q_tok_enc_sl[act_cols] > 0) if q_tok_enc_sl is not None else q_has_3di
        q_has_tok = q_enc_ok & (qz_n[:, 0] > 1.0)
        u0_t = np.where(q_has_tok, u0_seq, 0.0)
        wh_tok = wh_eff * msa_hts_c
        fam_tok_sum = wh_tok.sum(axis=0)
        wt_t = np.maximum(1e-12, u0_t + fam_tok_sum)
        th0_t = (u0_t / wt_t)[:, None]
        thk_t = wh_tok / wt_t[None, :]
        zq_unit = np.where(q_has_tok[:, None] & (qz_n > 1e-6), qz_f / np.maximum(1e-6, qz_n), 0.0)
        z_seeds = _decode_pq4_unit_np(msa_pq4_c.reshape(-1), pq_cb_f32).reshape(M_s, C, 64)
        R_vec = th0_t * zq_unit + (thk_t[:, :, None] * z_seeds).sum(axis=0)
        r_coh = np.linalg.norm(R_vec, axis=1)
        u_hat = R_vec / np.maximum(1e-8, r_coh[:, None])
        z_i8_all = np.clip(np.rint(u_hat * 127.0), -127.0, 127.0).astype(np.int8)
        denom_phi = max(0.05, float(c_cal_val) - float(mu_conf_rev))
        phi_q0 = np.where(q_has_tok, np.clip((q_conf_sl[act_cols].astype(np.float64) - float(mu_conf_rev)) / denom_phi, 0.0, 1.0), 0.0)
        phi_seeds = np.clip((tc_c - float(mu_conf_rev)) / denom_phi, 0.0, 1.0)
        bar_phi = th0_t[:, 0] * phi_q0 + (thk_t * phi_seeds).sum(axis=0)
        eff_phi = np.clip(bar_phi * r_coh, 0.0, 1.0)
        eff_conf_all = (float(mu_conf_rev) + eff_phi * denom_phi).astype(np.float32)
        has_ft = (fam_tok_sum > 1e-9)[ok_u]
        z_new_u = np.where(has_ft[:, None], z_i8_all[ok_u], q_z_sl[act_cols[ok_u]])
        conf_tok_u = np.where(has_ft, eff_conf_all[ok_u], q_conf_sl[act_cols[ok_u]])
    else:
        has_ft = None

    return act_cols[ok_u], best_t_c[ok_u], prof_new_c[ok_u], conf_new_c[ok_u], z_new_u, conf_tok_u, has_ft


def _smooth_floor(evs: list[float], inclusion_evalue: float, n_rounds_total: int) -> float:
    """Smooth, continuous weight-aware seed floor (zero discontinuous cliff at E_inc)."""
    if not evs:
        return 0.0
    ws = [_smooth_seed_weight(e, inclusion_evalue) for e in evs]
    return _weighted_floor(evs, ws, n_rounds_total)


def _weighted_floor(evs, ws, n_rounds_total):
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
    return_columns: bool = False,
    q_tok_p3: dict | None = None,
) -> tuple[dict, list] | _ProfileColumns:
    """Run GPU/C++ box-column traceback per block with ONE vectorized flat gather per block (zero per-box allocs)."""
    tconf_sq_f32 = ((_TCONF_SQRT_LUT.astype(np.float64)) ** 2).astype(np.float32)
    index_map: dict[tuple[int, int], tuple[int, int, int]] = {}
    flat_pools: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for bi_r, blist in boxes_by_bi.items():
        blk = idx.blocks[bi_r]
        # Existing translated jobs are tuples; protein jobs already have
        # compact columns. Preserve input order for the reverse mapping.
        coords = np.asfortranarray(blist, dtype=np.int32)
        pq_b, pt_b, pqo_b, pql_b, pto_b, ptl_b = coords[:,2:].T
        from ._execution import selected_arrays
        dev_b = q_gpu["q_aa"].device if use_gpu and q_gpu is not None else None
        ha, t_gpu_b = selected_arrays(blk, dev_b, pt_b if len(idx.blocks) > 1 else None, models=models)
        cpp_res = None
        if use_gpu and q_gpu is not None:
            if t_gpu_b is not None:
                if getattr(blk, 'has_tok_store', False):
                    t_gpu_b = {**t_gpu_b, '_host_tok': ha}
                set_rvq_conf_lut(rvq_lut, device=dev_b)
                cpp_res = fsw3_trace_box_columns_batch_cuda(
                    pq_b, pt_b, pqo_b, pql_b, pto_b, ptl_b,
                    q_gpu, t_gpu_b,
                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                    go_j, ge_j, fs_j, stop_pen, q_stride=q_stride,
                    pack_confidence=tconf_sq_f32,
                    cpu_fallback_args=(
                        s_offsets_orig, q_aa_orig, q_3di_cur, q_alpha_orig, q_bias_cur,
                        ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"], q_prof_cur,
                    ),
                )
            # The gathered columns own their output. Keep a single working
            # store across many blocks instead of pinning all traced targets.
            if len(idx.blocks) > 1:
                del t_gpu_b
                blk.release_transient()
        if cpp_res is None:
            cpp_res = fsw3_trace_box_columns_batch_fast(
                pq_b, pt_b, pqo_b, pql_b, pto_b, ptl_b,
                s_offsets_orig, q_aa_orig, q_3di_cur, q_alpha_orig, q_bias_cur,
                ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"],
                models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                go_j, ge_j, fs_j, stop_pen,
                q_stride=q_stride, q_3di_prof_flat=q_prof_cur,
                q_tok_p3=(q_tok_p3 if q_tok_p3 is not None else (q_gpu.get('_host_tok') if q_gpu is not None else None)),
                t_tok_p3=(ha if getattr(blk, 'has_tok_store', False) else None),
            )
        t_off = ha["t_offsets"]
        t_aa_all = ha["t_aa"]
        t_3d_all = ha["t_3di"]
        pool_id = len(flat_pools)
        if isinstance(cpp_res, _ProfileColumns):
            if return_columns and len(boxes_by_bi) == 1:
                return cpp_res
            flat_pools.append(cpp_res.columns)
            for k, (ai, hi, *_) in enumerate(blist):
                a, b = int(cpp_res.offsets[k]), int(cpp_res.offsets[k+1])
                if b > a:
                    index_map[(ai, hi)] = (pool_id, a, b)
        elif cpp_res is not None:
            col_off, col_cnt, out_qp, out_tp = cpp_res
            # Compact ONLY valid slices (cnt > 0) into one flat array and do ONE vectorized gather!
            cnt_pos = np.maximum(0, col_cnt).astype(np.int64)
            tot_c = int(cnt_pos.sum())
            if tot_c > 0:
                has_ts = bool(getattr(blk, 'has_tok_store', False) and 't_p3_vq' in ha and 't_tok_pq4' in ha)
                new_off = np.zeros(len(blist) + 1, dtype=np.int64)
                np.cumsum(cnt_pos, out=new_off[1:])
                packed = gather_aligned_dual_columns_fast(
                    pt_b, t_off, t_aa_all, t_3d_all, tconf_sq_f32,
                    ha['t_p3_vq'] if has_ts else None, ha['t_tok_pq4'] if has_ts else None,
                    col_off, new_off, out_qp, out_tp,
                )
                if packed is None:
                    qp_pk = np.empty(tot_c, dtype=np.int32)
                    tp_rel = np.empty(tot_c, dtype=np.int32)
                    for k_i in np.nonzero(cnt_pos > 0)[0].tolist():
                        c_k = int(cnt_pos[k_i])
                        s0 = int(col_off[k_i]); d0 = int(new_off[k_i])
                        qp_pk[d0 : d0 + c_k] = out_qp[s0 : s0 + c_k]
                        tp_rel[d0 : d0 + c_k] = out_tp[s0 : s0 + c_k]
                    tp_abs = np.repeat(t_off[pt_b], cnt_pos) + tp_rel.astype(np.int64)
                    t3_r = t_3d_all[tp_abs]
                    vq_pk = ha['t_p3_vq'][tp_abs] if has_ts else (t3_r & 0x1F)
                    pq4_pk = ha['t_tok_pq4'][tp_abs] if has_ts else np.zeros(tot_c, dtype=np.int32)
                    hts_pk = np.full(tot_c, 1 if has_ts else 0, dtype=np.uint8)
                    packed = (qp_pk, t_aa_all[tp_abs], t3_r & 0x1F, tconf_sq_f32[t3_r >> 5], vq_pk, pq4_pk, hts_pk)
                flat_pools.append(packed)
                for k_i, (ai_k, hi_k, _, _, _, _, _, _) in enumerate(blist):
                    c_k = int(cnt_pos[k_i])
                    if c_k > 0:
                        d0 = int(new_off[k_i])
                        index_map[(ai_k, hi_k)] = (pool_id, d0, d0 + c_k)
            else:
                flat_pools.append((
                    np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.uint8),
                    np.empty(0, dtype=np.float32), np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint8),
                ))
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


def _profile_groups(plans, boxes, q_gpu):
    """Bound transient traceback coordinates by the device cache size.

    Profile weights are normalized per locus, so no job may be split across
    batches, even if one query alone exceeds the scratch target. Boxes for a
    block arrive in active-query order, not necessarily by target length.
    """
    if q_gpu is None:
        yield plans, boxes
        return
    from .dp import _get_cuda_l2_sm
    l2 = _get_cuda_l2_sm(q_gpu['q_aa'].device.index)[0]
    position = np.dtype(np.int32).itemsize
    payload = 2 * position + np.dtype(np.float32).itemsize + 4 * np.dtype(np.uint8).itemsize
    pair = 2 * position
    live = pair + 2 * payload if driver.owns(q_gpu['q_aa'].device) else pair
    capacity = max(1, l2 // live)
    costs = np.zeros(len(plans)+1, dtype=np.int64)
    starts = {}
    for b, spans in boxes.items():
        coords = np.asarray(spans, dtype=np.int64)
        ai = coords[:, 0]
        np.add.at(costs[1:], ai, np.minimum(coords[:, 5], coords[:, 7]))
        starts[b] = np.searchsorted(ai, np.arange(len(plans)+1))
    np.cumsum(costs, out=costs)
    start = 0
    while start < len(plans):
        limit = np.searchsorted(costs, costs[start] + capacity, side='right') - 1
        stop = max(int(limit), start+1)
        batch = {b: boxes[b][s[start]:s[stop]] for b,s in starts.items() if s[start] < s[stop]}
        yield plans[start:stop], batch
        start = stop


def _write_footprints(jobs, traced, pools, original, output, *, tok_ctx: dict | None = None):
    """Apply traced footprints to output arrays in query order (Dual-Scale KA-Root 256-VQ 3Di + 64-D vMF Token)."""
    q_aa, q_3di, q_prof, q_conf = original
    out_3di, out_prof, out_conf, updated = output
    tm = tok_ctx.get("tm") if tok_ctx is not None else None
    c256_f32 = tm.c256_f32 if tm is not None else None
    pq_cb_f32 = tm.pq_cb if tm is not None else None
    mu_rev = float(tm.mu_conf_rev) if tm is not None else 0.454634
    c_cal_v = float(tok_ctx.get("c_cal", 0.72)) if tok_ctx is not None else 0.72
    q_z_orig = tok_ctx.get("q_z_orig") if tok_ctx is not None else None
    q_tok_enc_orig = tok_ctx.get("q_tok_enc_orig") if tok_ctx is not None else None
    rep_mask = tok_ctx.get("rep_mask") if tok_ctx is not None else None
    out_z = tok_ctx.get("out_z") if tok_ctx is not None else None
    out_tok_conf = tok_ctx.get("out_tok_conf") if tok_ctx is not None else None
    out_tok_enc = tok_ctx.get("out_tok_enc") if tok_ctx is not None else None

    singles, multi = [], []
    for job in jobs:
        (singles if len(job[3]) == 1 else multi).append(job)
    if singles:
        seed_offsets = [0]
        col_offsets = [0]
        intervals = []
        in_order = len(pools) == 1
        for qb, length, dest, loci in singles:
            for key, weight in loci[0]:
                tr = traced.get(key)
                if tr is None or weight <= 1e-6:
                    continue
                pid, a, b = tr
                if a != col_offsets[-1]:
                    in_order = False
                intervals.append((pid, a, b, weight))
                col_offsets.append(col_offsets[-1] + b - a)
            seed_offsets.append(len(intervals))
        n = col_offsets[-1]
        if in_order and len(pools) == 1 and n == len(pools[0][0]):
            p0 = pools[0]
            if len(p0) == 7:
                qp, ta, ts, tc, tvq, tpq4, thts = p0
            else:
                qp, ta, ts, tc = p0
                tvq, tpq4, thts = ts, np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.uint8)
            w = np.asarray([x[3] for x in intervals], dtype=np.float32)
            cp = np.repeat(w, np.diff(col_offsets)) * tc
        else:
            qp, ta, ts, tc, cp, tvq, tpq4, thts = (
                np.empty(n, dtype=dt) for dt in ('i4', 'u1', 'u1', 'f4', 'f4', 'u1', 'i4', 'u1')
            )
            for dst, (pid, a, b, weight) in zip(col_offsets, intervals):
                end = dst + b - a
                p_cur = pools[pid]
                qp[dst:end] = p_cur[0][a:b]
                ta[dst:end] = p_cur[1][a:b]
                ts[dst:end] = p_cur[2][a:b]
                tc[dst:end] = p_cur[3][a:b]
                if len(p_cur) == 7:
                    tvq[dst:end] = p_cur[4][a:b]
                    tpq4[dst:end] = p_cur[5][a:b]
                    thts[dst:end] = p_cur[6][a:b]
                else:
                    tvq[dst:end] = p_cur[2][a:b]
                    tpq4[dst:end] = 0
                    thts[dst:end] = 0
                cp[dst:end] = tc[dst:end] * np.float32(weight)
        native = henikoff_dual_profiles_batch_fast(
            np.array([j[0] for j in singles], dtype=np.int64),
            np.array([j[1] for j in singles], dtype=np.int32),
            np.array([j[2] for j in singles], dtype=np.int64),
            np.asarray(seed_offsets, dtype=np.int32), np.asarray(col_offsets, dtype=np.int64),
            qp, ta, ts, cp, tc, tvq, tpq4, thts, *original,
            EXP_KA_MAT3DI_NATS, float(LAM_3DI_KA_ROOT), float(PROF_3DI_SCALE), *output,
            q_z=q_z_orig, q_tok_enc=q_tok_enc_orig, rep_mask=rep_mask,
            c256_f32=c256_f32, pq_cb_f32=pq_cb_f32,
            mu_conf_rev=mu_rev, c_cal_val=c_cal_v,
            out_z=out_z, out_tok_conf=out_tok_conf, out_tok_enc=out_tok_enc,
        )
        if not native:
            multi.extend(singles)
    for qb, length, dest, loci in multi:
        source = slice(qb, qb + length)
        qz_sl = q_z_orig[source] if q_z_orig is not None else None
        qte_sl = q_tok_enc_orig[source] if q_tok_enc_orig is not None else None
        for locus in loci:
            intervals = []
            for key, weight in locus:
                tr = traced.get(key)
                if tr is not None and weight > 1e-6:
                    pid, a, b = tr
                    p_cur = pools[pid]
                    if len(p_cur) == 7:
                        qp, ta, ts, tc, tvq, tpq4, thts = p_cur
                        vq_s, pq_s, hts_s = tvq[a:b], tpq4[a:b], thts[a:b]
                    else:
                        qp, ta, ts, tc = p_cur
                        vq_s = ts[a:b]
                        pq_s = np.zeros(b - a, dtype=np.int32)
                        hts_s = np.zeros(b - a, dtype=np.uint8)
                    intervals.append((
                        qp[a:b], ta[a:b].astype(np.int32), ts[a:b].astype(np.int32),
                        (weight * tc[a:b]).astype(np.float64), tc[a:b].astype(np.float64),
                        vq_s, pq_s, hts_s,
                    ))
            pos, states, scores, conf, z_u, tc_u, has_ft_u = _henikoff_sparse_dual_profile_np(
                q_aa[source], q_3di[source], q_prof[source], q_conf[source], intervals,
                q_z_sl=qz_sl, q_tok_enc_sl=qte_sl,
                c256_f32=c256_f32, pq_cb_f32=pq_cb_f32,
                mu_conf_rev=mu_rev, c_cal_val=c_cal_v,
            )
            if len(pos):
                ix = dest + pos
                out_3di[ix], out_prof[ix], out_conf[ix] = states, scores, conf
                if updated is not None:
                    updated[ix] = 1
                if z_u is not None and out_z is not None:
                    if rep_mask is not None:
                        keep_rep = rep_mask[ix] > 0
                        out_z[ix[~keep_rep]] = z_u[~keep_rep]
                        if out_tok_conf is not None and tc_u is not None:
                            out_tok_conf[ix[~keep_rep]] = tc_u[~keep_rep]
                    else:
                        out_z[ix] = z_u
                        if out_tok_conf is not None and tc_u is not None:
                            out_tok_conf[ix] = tc_u
                    if out_tok_enc is not None and has_ft_u is not None:
                        out_tok_enc[ix[has_ft_u]] = 1


class _ProteinLoci:
    """Columnar profile metadata. Expand only loci needed by portable paths."""
    def __init__(self, ptr, starts, bounds, floors, indices, digests):
        self.offsets = np.searchsorted(starts, ptr).astype(np.int64)
        self.counts = np.diff(self.offsets)
        self.bounds = bounds
        self.floors = floors
        self.starts = starts
        self.indices = indices
        self.digests = digests
        self.ptr = ptr

    def native(self, own):
        seed_off = self.ptr + np.arange(len(self.ptr), dtype=np.int64)
        hashes = np.empty((int(seed_off[-1]), 2), dtype=np.uint64)
        mask = np.ones(len(hashes), dtype=bool)
        mask[seed_off[:-1]] = False
        hashes[~mask] = own
        hashes[mask] = self.digests
        return seed_off, hashes, self.offsets, self.bounds, self.floors

    def rows(self, i):
        out = []
        for j in range(self.offsets[i], self.offsets[i + 1]):
            a, b = self.starts[j:j + 2]
            out.append({"q_lo": int(self.bounds[j, 0]), "q_hi": int(self.bounds[j, 1]),
                        "seed_indices": self.indices[a:b].tolist(),
                        "seed_digests": set(map(tuple, self.digests[a:b].tolist())),
                        "guarantor_floor": float(self.floors[j])})
        return out


def _plan_protein_columns(selected, q_offsets, t_offsets, query_digests, target_digests,
                          blocks, targets, ev, trace, signatures, guarantee, inclusion, rounds, requests=None):
    """Flat (query, locus, seed) order used by both traceback and weighting.

    Sort the padded intervals by left and then right end. A break occurs
    exactly at a query boundary or where a left end exceeds every right end
    in that query so far. Concatenated query offsets make that prefix maximum
    independent of all preceding queries. Ties preserve the incoming order.
    """
    if not selected:
        return None
    active = np.asarray([q for q, _ in selected], dtype=np.int32)
    if np.any(active[1:] <= active[:-1]):
        raise ValueError('Profile query rows must be strictly increasing')
    rows = np.concatenate([r for _, r in selected])
    ptr = np.r_[0, np.cumsum([len(r) for _, r in selected])]
    digest = np.empty((len(rows), 2), dtype='<u8')
    lengths = np.empty(len(rows), dtype=np.int64)
    for b, (h0, h1) in enumerate(target_digests):
        s = np.flatnonzero(blocks[rows] == b)
        t = targets[rows[s]]
        digest[s, 0], digest[s, 1] = h0[t], h1[t]
        lengths[s] = t_offsets[b][t+1] - t_offsets[b][t]
    counts = np.diff(ptr)
    if signatures is not None:
        packed = np.ascontiguousarray(digest).tobytes()
        keep = np.ones(len(active), dtype=bool)
        for i, q in enumerate(active.tolist()):
            sig = hashlib.blake2b(packed[16 * ptr[i]:16 * ptr[i + 1]], digest_size=16).digest()
            keep[i] = sig != signatures[q]
            signatures[q] = sig
        if not np.any(keep):
            return None
        if not np.all(keep):
            mask = np.repeat(keep, counts)
            active, counts = active[keep], counts[keep]
            digest, lengths, rows = digest[mask], lengths[mask], rows[mask]
        ptr = np.r_[0, np.cumsum(counts)]
    qi = np.repeat(active, counts)
    seq = np.arange(len(qi)) - np.repeat(ptr[:-1], counts)
    boxes = requests.expand(trace[rows]) if requests is not None else trace[rows]
    lo = np.maximum(0, boxes[:,0] - 8)
    hi = np.minimum(np.diff(q_offsets)[qi], boxes[:,1].astype(np.int64) + 9)
    rank = np.lexsort((hi, lo, qi))
    loc_q = qi[rank]
    origin = q_offsets[loc_q]
    end = np.maximum.accumulate(origin + hi[rank])
    cut = (loc_q[1:] != loc_q[:-1]) | (origin[1:] + lo[rank[1:]] > end[:-1])
    starts = np.r_[0, np.flatnonzero(cut)+1, len(rows)]
    active_num = np.repeat(np.arange(len(active), dtype=np.int32), counts)
    first_ev = np.maximum(ev[rows], 0.)
    if guarantee is not None:
        first_ev = first_ev.tolist()
        hashes = list(zip(*[d.tolist() for d in digest.T]))
        for i, q in enumerate(active.tolist()):
            gmap = guarantee[q]
            for j in range(ptr[i], ptr[i + 1]):
                first_ev[j] = gmap.setdefault(hashes[j], first_ev[j])

    def seed_weights(values):
        ratio = np.maximum(0., values) / max(1e-300, inclusion)
        return np.maximum(0., (1. - ratio) / (1. + ratio))

    first = np.asarray(first_ev)[rank]
    first_weights = seed_weights(np.minimum(np.fmax(0., first), max(1e-300, inclusion))).tolist()
    first = first.tolist()
    floors = np.array([_weighted_floor(first[a:b], first_weights[a:b], rounds)
                       for a, b in zip(starts[:-1], starts[1:])], dtype=np.float64)
    bounds = np.column_stack((lo[rank[starts[:-1]]], (end - origin)[starts[1:] - 1])).astype(np.int32)
    loci = _ProteinLoci(ptr, starts, bounds, floors, seq[rank], digest[rank])
    # Each block uses contiguous columns in the same order as the seed jobs.
    target_lo = np.maximum(0, boxes[:, 2] - 8)
    target_hi = np.minimum(np.maximum(1, lengths), boxes[:, 3].astype(np.int64) + 9)
    boxes = {}
    for b in range(len(target_digests)):
        r = rank[blocks[rows[rank]] == b]
        if len(r):
            boxes[b] = np.asfortranarray(np.column_stack((
                active_num[r], seq[r], qi[r], targets[rows[r]], lo[r], np.maximum(0, hi[r]-lo[r]),
                target_lo[r], np.maximum(0, target_hi[r]-target_lo[r]),
            )), dtype=np.int32)
    own = list(zip(*[h[active].tolist() for h in query_digests]))
    return active, own, loci, boxes, ptr, seed_weights(ev[rows]), rank, rows, starts



def _decode_target_unit_centered_emb(blk, lti_arr: np.ndarray) -> np.ndarray | None:
    """Decode unit-centered 1,024-D fold embeddings x_b in S^{d-1} from blk.t_pq & blk.pq_centroids."""
    if getattr(blk, "t_pq", None) is None or getattr(blk, "pq_centroids", None) is None or len(lti_arr) == 0:
        return None
    cb = np.ascontiguousarray(blk.pq_centroids, dtype=np.float32)
    M, K, ds = cb.shape
    codes = np.ascontiguousarray(blk.t_pq[lti_arr], dtype=np.int64)
    m_off = (np.arange(M, dtype=np.int64) * K)[None, :]
    xb = cb.reshape(M * K, ds)[(codes + m_off).reshape(-1)].reshape(len(lti_arr), M * ds).astype(np.float64)
    return xb / np.maximum(1e-8, np.linalg.norm(xb, axis=1, keepdims=True))


def _spherical_fold_barycenter(
    q_raw_1d: np.ndarray | None,
    q_len_aa: float,
    q_conf_raw: float,
    seed_records: list[tuple[tuple[int, int], int, int, float]],
    idx,
    fm,
    c_cal: float,
    mu_rev: float,
    return_whitened: bool = False,
    prewhitened_q: tuple[np.ndarray, bool] | None = None,
    prewhitened_seed_map: dict[tuple[int, int], tuple[np.ndarray, float, float]] | None = None,
) -> tuple[np.ndarray | None, float, float]:
    """Zero-constant spherical resultant barycenter on S^{d-1} for Pass-2 Channel-3 B_fold.

    Uses the identical posterior resultant law as 64-D vMF token propagation:
      theta_0 = phi_Q0 / (phi_Q0 + sum_k w_k * phi_Tk),
      R_fold  = theta_0 * q_c0 + sum_k theta_k * x_{b,k},
      u_hat   = R_fold / ||R_fold||_2,
      phi_new = ||R_fold||_2 * (theta_0 * phi_Q0 + sum_k theta_k * phi_Tk),
      L_eff   = L_q + ||R_fold||_2 * (1 - theta_0) * max(0, L_seeds - L_q).
    Accumulates strictly in canonical 128-bit target-digest order so 1b == 4b == shuf4b is bit-exact.
    """
    if fm is None:
        return q_raw_1d, q_len_aa, q_conf_raw
    if return_whitened:
        denom_w = max(1e-6, float(c_cal) - float(mu_rev))
        if prewhitened_q is not None:
            wq0_1d, has_qw = prewhitened_q
        else:
            has_qw = (
                q_raw_1d is not None and len(q_raw_1d) == fm.dim
                and bool(np.isfinite(q_raw_1d).all())
                and float(np.linalg.norm(q_raw_1d.astype(np.float64))) > 1e-6
            )
            if has_qw:
                if hasattr(fm, "whiten_queries_np"):
                    wq0_t, vq0_t = fm.whiten_queries_np(q_raw_1d[None, :])
                else:
                    from ._device import fetch as _to_host
                    wq0_t, vq0_t = fm.whiten_queries(q_raw_1d[None, :], "cpu")
                    wq0_t, vq0_t = _to_host(wq0_t), _to_host(vq0_t)
                wq0_1d = wq0_t[0]
                has_qw = bool(vq0_t[0])
            else:
                wq0_1d = np.zeros(fm.dim, dtype=np.float32)
        phi_q0w = float(np.clip((float(q_conf_raw) - float(mu_rev)) / denom_w, 0.0, 1.0)) if has_qw else 0.0
        if not seed_records:
            return wq0_1d, q_len_aa, q_conf_raw
        ded_w = {}
        for dk, bik, ltik, wk in seed_records:
            wf = float(wk)
            if math.isfinite(wf) and wf > 1e-9 and (dk not in ded_w or wf > ded_w[dk][2]):
                ded_w[dk] = (int(bik), int(ltik), wf)
        if not ded_w:
            return wq0_1d, q_len_aa, q_conf_raw
        ord_dks = sorted(ded_w.keys())
        local_map = prewhitened_seed_map
        if local_map is None:
            local_map = {}
            by_bi_w: dict[int, list[int]] = {}
            for dk in ord_dks:
                bik, ltik, _ = ded_w[dk]
                by_bi_w.setdefault(bik, []).append(ltik)
            for bik, lti_l in by_bi_w.items():
                u_lti = sorted(set(lti_l))
                blk_b = idx.blocks[bik]
                wt_b = fm.whiten_targets_by_idx(blk_b, u_lti, device="cpu")
                tg_b = blk_b.get_target_fold_gate(c_cal) if getattr(blk_b, "has_tok_store", False) else None
                toff_b = blk_b.t_offsets
                for pos_i, lti_v in enumerate(u_lti):
                    pt_v = float(tg_b[lti_v]) if tg_b is not None else 1.0
                    lt_v = float(toff_b[lti_v + 1] - toff_b[lti_v])
                    local_map[(bik, lti_v)] = (wt_b[pos_i], pt_v, lt_v)
        if not (math.isfinite(float(q_len_aa)) and math.isfinite(float(q_conf_raw))
                and math.isfinite(float(c_cal)) and math.isfinite(float(mu_rev))):
            return wq0_1d, float(q_len_aa) if math.isfinite(float(q_len_aa)) else 0.0, float(mu_rev)
        s_items = []
        for dk in ord_dks:
            bik, ltik, wf = ded_w[dk]
            ent = local_map.get((bik, ltik))
            if ent is None:
                continue
            wt_1, pt_k, lt_k = ent
            if (not math.isfinite(pt_k)) or (not math.isfinite(lt_k)) or (not bool(np.isfinite(wt_1).all())):
                continue
            if float(np.linalg.norm(wt_1.astype(np.float64))) <= 1e-6:
                continue
            ew = wf * pt_k
            if math.isfinite(ew) and ew > 1e-12:
                s_items.append((ew, wt_1, pt_k, lt_k))
        if not s_items:
            return wq0_1d, q_len_aa, q_conf_raw
        U_m = np.stack([z[1] for z in s_items], axis=0).astype(np.float64)
        sim_p = np.maximum(0.0, U_m @ U_m.T)
        red_v = np.maximum(1.0, np.sum(sim_p * sim_p, axis=1))
        wh_v = [s_items[i_s][0] / float(red_v[i_s]) for i_s in range(len(s_items))]
        w_sum = sum(wh_v)
        w_p2 = sum(wh_v[i_s] * s_items[i_s][2] for i_s in range(len(s_items)))
        w_ln = sum(wh_v[i_s] * s_items[i_s][3] for i_s in range(len(s_items)))
        tot_m = phi_q0w + w_sum
        if tot_m <= 1e-9 or w_sum <= 1e-9:
            return wq0_1d, q_len_aa, q_conf_raw
        th0w = phi_q0w / tot_m
        th_sq_w = (th0w * th0w) if has_qw else 0.0
        Rw = (th0w * wq0_1d.astype(np.float64)) if has_qw else np.zeros(fm.dim, dtype=np.float64)
        for i_s, z in enumerate(s_items):
            th_s_w = wh_v[i_s] / tot_m
            th_sq_w += th_s_w * th_s_w
            Rw += th_s_w * z[1].astype(np.float64)
        rnw = float(np.linalg.norm(Rw))
        if not math.isfinite(rnw) or rnw <= 1e-12 or th_sq_w <= 1e-18:
            return np.zeros(fm.dim, dtype=np.float32), float(q_len_aa), float(mu_rev)
        rcw = min(1.0, rnw)
        gamma_w = min(1.0, rnw / math.sqrt(th_sq_w))
        uw_hat = (Rw / rnw).astype(np.float32)
        bar_pw = (phi_q0w * phi_q0w + w_p2) / tot_m
        c_nw = float(mu_rev + min(1.0, gamma_w * bar_pw) * denom_w)
        l_nw = float(q_len_aa + rcw * (1.0 - th0w) * max(0.0, (w_ln / w_sum) - q_len_aa))
        return uw_hat, l_nw, c_nw
    if not seed_records:
        return q_raw_1d, q_len_aa, q_conf_raw
    if not (math.isfinite(float(q_len_aa)) and math.isfinite(float(q_conf_raw))
            and math.isfinite(float(c_cal)) and math.isfinite(float(mu_rev))):
        return q_raw_1d, q_len_aa, q_conf_raw
    mu_raw = np.asarray(fm.mu_raw_np, dtype=np.float64)
    if not np.isfinite(mu_raw).all():
        return q_raw_1d, q_len_aa, q_conf_raw
    d = len(mu_raw)
    denom_phi = max(1e-6, float(c_cal) - float(mu_rev))
    has_q = (
        q_raw_1d is not None and len(q_raw_1d) == d
        and bool(np.isfinite(q_raw_1d).all())
        and float(np.linalg.norm(q_raw_1d.astype(np.float64))) > 1e-6
    )
    phi_q0 = float(np.clip((float(q_conf_raw) - float(mu_rev)) / denom_phi, 0.0, 1.0)) if has_q else 0.0
    if has_q:
        qc0 = q_raw_1d.astype(np.float64) - mu_raw
        n0 = float(np.linalg.norm(qc0))
        qc0 = (qc0 / n0) if (math.isfinite(n0) and n0 > 1e-8) else np.zeros(d, dtype=np.float64)
    else:
        qc0 = np.zeros(d, dtype=np.float64)

    # Deduplicate by 128-bit sequence digest (keeping max weight) and sort canonically by digest
    dedup_by_dig: dict[tuple[int, int], tuple[int, int, float]] = {}
    for dig_k, bi_k, lti_k, w_k in seed_records:
        wf = float(w_k)
        if not (math.isfinite(wf) and wf > 1e-9):
            continue
        prev = dedup_by_dig.get(dig_k)
        if prev is None or wf > prev[2]:
            dedup_by_dig[dig_k] = (int(bi_k), int(lti_k), wf)
    if not dedup_by_dig:
        return q_raw_1d, q_len_aa, q_conf_raw

    ordered_keys = sorted(dedup_by_dig.keys())
    by_bi: dict[int, list[int]] = {}
    slot_of_ord: list[tuple[int, int, float]] = []
    for dk in ordered_keys:
        bi_k, lti_k, wf = dedup_by_dig[dk]
        lst = by_bi.setdefault(bi_k, [])
        slot_of_ord.append((bi_k, len(lst), wf))
        lst.append(lti_k)

    decoded_by_bi: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for bi_k, lti_list in by_bi.items():
        blk_b = idx.blocks[bi_k]
        ltis = np.asarray(lti_list, dtype=np.int64)
        xb = _decode_target_unit_centered_emb(blk_b, ltis)
        if xb is None:
            continue
        tg_b = blk_b.get_target_fold_gate(c_cal) if getattr(blk_b, "has_tok_store", False) else None
        phi_t = tg_b[ltis].astype(np.float64) if tg_b is not None else np.ones(len(ltis), dtype=np.float64)
        toff_b = blk_b.t_offsets
        lt_arr = (toff_b[ltis + 1] - toff_b[ltis]).astype(np.float64)
        decoded_by_bi[bi_k] = (xb, phi_t, lt_arr)

    seed_vec_acc = np.zeros(d, dtype=np.float64)
    wt_phi_sum = 0.0
    wt_sq_sum = 0.0
    wt_phi2_sum = 0.0
    wt_len_sum = 0.0
    for bi_k, pos_k, wf in slot_of_ord:
        dec = decoded_by_bi.get(bi_k)
        if dec is None:
            continue
        xb_k = dec[0][pos_k]
        pt_k = float(dec[1][pos_k])
        lt_k = float(dec[2][pos_k])
        eff_w = wf * pt_k
        if not (math.isfinite(eff_w) and eff_w > 1e-12 and math.isfinite(lt_k) and bool(np.isfinite(xb_k).all())):
            continue
        seed_vec_acc += eff_w * xb_k
        wt_phi_sum += eff_w
        wt_sq_sum += eff_w * eff_w
        wt_phi2_sum += eff_w * pt_k
        wt_len_sum += eff_w * lt_k

    tot_mass = phi_q0 + wt_phi_sum
    if not (math.isfinite(tot_mass) and tot_mass > 1e-9 and math.isfinite(wt_phi_sum) and wt_phi_sum > 1e-9):
        return q_raw_1d, q_len_aa, q_conf_raw

    th0 = phi_q0 / tot_mass
    if has_q:
        R_vec = th0 * qc0 + seed_vec_acc / tot_mass
        th_sq_raw = th0 * th0 + wt_sq_sum / (tot_mass * tot_mass)
    else:
        R_vec = seed_vec_acc / wt_phi_sum
        th_sq_raw = wt_sq_sum / (wt_phi_sum * wt_phi_sum)
    r_norm = float(np.linalg.norm(R_vec))
    if not math.isfinite(r_norm):
        return q_raw_1d, q_len_aa, q_conf_raw
    if r_norm <= 1e-12 or th_sq_raw <= 1e-18:
        # Antipodal seed cancellation: phi_fold -> 0 continuously (c_out -> mu_rev)
        return q_raw_1d, float(q_len_aa), float(mu_rev)
    r_coh = min(1.0, r_norm)
    gamma_raw = min(1.0, r_norm / math.sqrt(th_sq_raw))

    u_hat = R_vec / r_norm
    bar_phi = (phi_q0 * phi_q0 + wt_phi2_sum) / tot_mass
    eff_phi_new = min(1.0, gamma_raw * bar_phi)
    c_new = float(mu_rev + eff_phi_new * denom_phi)
    l_seeds_mean = wt_len_sum / wt_phi_sum
    l_eff_aa = float(q_len_aa + r_coh * (1.0 - th0) * max(0.0, l_seeds_mean - q_len_aa))
    if not (math.isfinite(c_new) and math.isfinite(l_eff_aa) and bool(np.isfinite(u_hat).all())):
        return q_raw_1d, q_len_aa, q_conf_raw
    return (mu_raw + u_hat).astype(np.float32), l_eff_aa, c_new


def _build_whitened_stouffer_info_blastp(
    active_list: list[int],
    s_offsets_orig: np.ndarray,
    q_conf_orig: np.ndarray,
    q_pooled_orig: np.ndarray,
    q_mid_pooled_orig: np.ndarray | None,
    sel_map: dict,
    b_ids_arr: np.ndarray,
    fpt: np.ndarray,
    f_ev: np.ndarray,
    inclusion_evalue: float,
    idx,
    mid_idx_bp,
    fm,
    fmm,
    blk_digs: list,
    c_cal: float,
    mu_rev: float,
    plan=None,
) -> dict:
    """Spherical-Henikoff de-clumped Whitened-Stouffer ensemble barycenter on S^{d-1}_whiten."""
    wq0_top_np, val0_np = fm.whiten_queries_np(q_pooled_orig[active_list])
    has_mid = (fmm is not None and mid_idx_bp is not None and q_mid_pooled_orig is not None and len(q_mid_pooled_orig) > max(active_list, default=-1))
    if has_mid:
        wq0_mid_np, _ = fmm.whiten_queries_np(q_mid_pooled_orig[active_list])
    else:
        wq0_mid_np = None

    from . import _spherical as geometry
    if plan is None:
        grouped = [sel_map.get(int(q), ()) for q in active_list]
        ptr = np.r_[np.int64(0), np.cumsum(list(map(len, grouped)), dtype=np.int64)]
        rows = np.fromiter((t for g in grouped for t in g), np.int64, count=ptr[-1])
        weight = np.fromiter((_smooth_seed_weight(float(e), inclusion_evalue) for e in f_ev[rows]),
                             np.float64, count=len(rows))
        plan = geometry.profile(ptr, b_ids_arr[rows], fpt[rows], weight, blk_digs)
    dbs = [idx, mid_idx_bp] if has_mid else [idx]
    models = [fm, fmm] if has_mid else [fm]
    queries = [wq0_top_np, wq0_mid_np] if has_mid else [wq0_top_np]
    matrices, inverse, phi, sizes = geometry.layers(plan, dbs, models, c_cal)
    starts, ends = s_offsets_orig[active_list], s_offsets_orig[np.asarray(active_list)+1]
    conf = np.fromiter((float(np.mean(q_conf_orig[a:b])) if b>a else 0. for a,b in zip(starts, ends)),
                       dtype=np.float64, count=len(active_list))
    directions, reliability, extent, _, _ = geometry.whitened(
        plan[0], plan[-1], inverse, phi, sizes, matrices, queries, val0_np,
        conf, (ends-starts).astype(np.float64), float(mu_rev), float(c_cal),
    )
    return {
        "is_whitened_stouffer": True,
        "bary_wq_top": directions[0],
        "bary_wq_mid": directions[1] if has_mid else None,
        "bary_lens": np.rint(extent).astype(np.int32),
        "bary_phi": reliability,
    }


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
    prev_seed_sigs: list[bytes] | None,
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
    seed_guar_by_q: list[dict[tuple[int, int], float]] | None,
    q_digests_u64: tuple[np.ndarray, np.ndarray],
    q_gpu: dict | None = None,
    use_gpu: bool = False,
    use_dense_prefilter: bool = True,
    requests=None,
    q_tok_p3: dict | None = None,
    q_tok_orig: dict | None = None,
    q_pooled_orig: np.ndarray | None = None,
    q_mid_pooled_orig: np.ndarray | None = None,
) -> dict | None:
    """OpenMP C++ accelerated, per-locus isolated blastp Pass-2 profile builder (excluding seed targets from Pass-2 DP!)."""
    Nq = len(q_names_all)
    if not active_q_indices or len(fpq) == 0:
        return None
    set_rvq_conf_lut(rvq_lut, device="cpu")
    excl_self_name = bool(_TEST_EXCLUDE_SELF_SEEDS_FLAG)

    # Pre-fetch OpenMP C++ 128-bit target digests per block (O(1) array indexing!)
    blk_digs = [get_block_digests(b) for b in idx.blocks]
    blk_toff = [np.ascontiguousarray(b.t_offsets, dtype=np.int64) for b in idx.blocks]
    qh0_all, qh1_all = q_digests_u64

    # No traceback is used for seed ranking. Only unsupported or ambiguous
    # decimal tiers need to run through the Python resolver below.
    from ._host_arrays import profile_seed_rows
    picked = (profile_seed_rows(fpq, fpt, f_ev, f_bits, blk_digs, q_digests_u64,
                                MAX_PROFILE_SEEDS, inclusion_evalue, all_names, b_ids_arr)
              if not excl_self_name else None)
    ord_q = np.argsort(fpq, kind="mergesort") if picked is None else None
    fpq_s = fpq[ord_q] if ord_q is not None else fpq
    limits = np.searchsorted(fpq_s, np.arange(Nq+1, dtype=np.int32))
    q_starts, q_ends = limits[:-1], limits[1:]

    def resolve(qi):
        qs_r, qe_r = int(q_starts[qi]), int(q_ends[qi])
        if qs_r >= qe_r:
            return []
        rows_q = ord_q[qs_r:qe_r] if ord_q is not None else np.arange(qs_r, qe_r)
        evs_q = f_ev[rows_q]
        seed_mask = evs_q < float(inclusion_evalue)
        if not np.any(seed_mask):
            return []
        seed_rows = rows_q[seed_mask]
        qnm = str(q_names_all[qi])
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
            # Raw E is monotone, not bits within one rounded log10 tier.
            if cutoff_tier is not None and tier[0] > cutoff_tier[0]:
                break
            bi_r = int(b_ids_arr[ri])
            lti = int(fpt[ri])
            sname = str(all_names[bi_r][lti])
            if excl_self_name and sname == qnm:
                continue
            dig = (int(blk_digs[bi_r][0][lti]), int(blk_digs[bi_r][1][lti]))
            if dig == q_self_dig:
                continue
            sort_k = (tier[0], tier[1], dig[0], dig[1], sname)
            keyed_seeds.append((sort_k, dig, ri))
            if dig not in seen_dig_pre:
                seen_dig_pre.add(dig)
                if len(seen_dig_pre) == MAX_PROFILE_SEEDS and cutoff_tier is None:
                    cutoff_tier = tier
        if not keyed_seeds:
            return []
        keyed_seeds.sort(key=lambda x: x[0])

        seen_dig: set[tuple[int, int]] = set()
        seeds = []
        for item in keyed_seeds:
            if item[1] in seen_dig:
                continue
            seen_dig.add(item[1])
            seeds.append(item[2])
            if len(seeds) >= MAX_PROFILE_SEEDS:
                break
        return seeds

    prev_surv_by_bi: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    selected = []
    for qi in active_q_indices:
        if picked is not None and picked[1][qi] >= 0:
            take = picked[0][qi, :picked[1][qi]]
        else:
            take = np.asarray(resolve(qi), dtype=np.int64)
        if len(take):
            selected.append((qi, take))
    if selected and requests is not None:
        requests.fill(tb_all, np.concatenate([r for _, r in selected]))
    info = _plan_protein_columns(
        selected, s_offsets_orig, blk_toff, q_digests_u64, blk_digs, b_ids_arr, fpt, f_ev, tb_all,
        prev_seed_sigs, seed_guar_by_q, inclusion_evalue, n_rounds_total, requests,
    )
    if info is None:
        return None
    active, own, loci, boxes_by_bi, ptr, weights, order, plan_rows, locus_offsets = info
    Na = len(active)
    act_lens = np.diff(s_offsets_orig)[active].astype(np.int32)
    act_off = np.r_[np.int64(0), np.cumsum(act_lens, dtype=np.int64)]
    tot_act = int(act_off[-1])

    out_3di = np.empty(tot_act, dtype=np.uint8)
    out_prof = np.empty((tot_act, 20), dtype=np.int8)
    out_conf = np.empty(tot_act, dtype=np.float32)
    _tm_bp_r = models.tok_manifold_for_index(idx) if hasattr(models, "tok_manifold_for_index") else getattr(models, "tok_manifold", None)
    _cc_bp_r = max(0.1, float(getattr(models, "c_cal", None) or 0.72))
    q_tok_base = q_tok_orig if q_tok_orig is not None else q_tok_p3
    out_z = np.empty((tot_act, 64), dtype=np.int8) if (q_tok_base is not None and _tm_bp_r is not None) else None
    out_tok_conf = np.empty(tot_act, dtype=np.float32) if out_z is not None else None

    original = (q_aa_orig, q_3di_orig, q_prof_orig, q_conf_orig)
    output = (out_3di, out_prof, out_conf, None)
    for ai, qi in enumerate(active.tolist()):
        start, stop = int(s_offsets_orig[qi]), int(s_offsets_orig[qi + 1])
        target = slice(act_off[ai], act_off[ai+1])
        for src, dest in zip(original[1:], output):
            dest[target] = src[start:stop]
        if out_z is not None and out_tok_conf is not None:
            out_z[target] = q_tok_base["q_z_i8"][start:stop]
            out_tok_conf[target] = q_conf_orig[start:stop]

    bp_tok_ctx = {
        "tm": _tm_bp_r,
        "c_cal": _cc_bp_r,
        "q_z_orig": q_tok_base["q_z_i8"] if out_z is not None else None,
        "q_tok_enc_orig": None,
        "rep_mask": None,
        "out_z": out_z,
        "out_tok_conf": out_tok_conf,
        "out_tok_enc": None,
    } if _tm_bp_r is not None else None

    one_locus = loci.counts == 1
    def project(group, boxes, result):
        a, z = group.start, group.stop
        if isinstance(result, _ProfileColumns):
            begin = ptr[a:z+1] - ptr[a]
            job_weights = weights[order[ptr[a]:ptr[z]]]
            job_weights = np.where(job_weights > 1e-6, job_weights, 0.).astype(np.float32)
            p_cols = result.columns
            if len(p_cols) == 7:
                qp, ta, ts, tc, tvq, tpq4, thts = p_cols
            else:
                qp, ta, ts, tc = p_cols
                tvq, tpq4, thts = ts, np.zeros(len(qp), dtype=np.int32), np.zeros(len(qp), dtype=np.uint8)
            cp = np.repeat(job_weights, np.diff(result.offsets)) * tc
            ok = henikoff_dual_profiles_batch_fast(
                s_offsets_orig[active[a:z]], act_lens[a:z], act_off[a:z], begin.astype(np.int32),
                result.offsets, qp, ta, ts, cp, tc, tvq, tpq4, thts, *original,
                EXP_KA_MAT3DI_NATS, float(LAM_3DI_KA_ROOT), float(PROF_3DI_SCALE), *output,
                q_z=(q_tok_base["q_z_i8"] if out_z is not None else None),
                c256_f32=(_tm_bp_r.c256_f32 if _tm_bp_r is not None else None),
                pq_cb_f32=(_tm_bp_r.pq_cb if _tm_bp_r is not None else None),
                mu_conf_rev=(float(_tm_bp_r.mu_conf_rev) if _tm_bp_r is not None else 0.454634),
                c_cal_val=_cc_bp_r,
                out_z=out_z, out_tok_conf=out_tok_conf,
            )
            del qp, ta, ts, tc, cp, tvq, tpq4, thts
            if ok:
                return
            traced = {}
            for i, (ai, hi) in enumerate(next(iter(boxes.values()))[:, :2]):
                lo, end = result.offsets[i:i+2]
                if lo < end:
                    traced[(ai, hi)] = (0, lo, end)
            pools = [result.columns]
        else:
            traced, pools = result
        jobs = []
        for ai in group:
            jobs.append((int(s_offsets_orig[active[ai]]), int(act_lens[ai]), int(act_off[ai]), [
                [((ai, h), float(weights[ptr[ai] + h])) for h in loc['seed_indices']] for loc in loci.rows(ai)
            ]))
        _write_footprints(jobs, traced, pools, original, output, tok_ctx=bp_tok_ctx)
        del jobs, traced, pools, result

    # The projection writes exactly the query range that owns these
    # columns. Stage one subsequent trace while the host projects it;
    # never submit a new job until the previous projection completed.
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    with (ThreadPoolExecutor(max_workers=1) if use_gpu else nullcontext()) as pool:
        pending = None
        for group, boxes in _profile_groups(range(Na), boxes_by_bi, q_gpu if use_gpu else None):
            a, z = group.start, group.stop
            linear = len(boxes) == 1 and one_locus[a:z].all()
            result = _run_box_tracebacks_by_block(
                boxes, idx, models, s_offsets_orig, q_aa_orig, q_3di_cur, q_alpha_orig, q_bias_cur, q_prof_cur,
                CALIBRATED_GO_J, CALIBRATED_GE_J, 500.0, _BLASTP_STOP_PEN, 1, rvq_lut,
                q_gpu=q_gpu, use_gpu=use_gpu, return_columns=linear, q_tok_p3=q_tok_p3,
            )
            if pending is not None:
                pending.result()
            if pool is None:
                project(group, boxes, result)
            else:
                pending = pool.submit(project, group, boxes, result)
            del result
        if pending is not None:
            pending.result()

    # Retain precisely the seed targets and unbeatable single-locus hits.
    # -1 denotes an inactive query; no multi-locus hit uses a single floor.
    mapped = np.full(Nq, -1, dtype=np.int32)
    mapped[active] = np.arange(Na, dtype=np.int32)
    row_ai = mapped[fpq]
    floors = np.full(Na + 1, -1., dtype=np.float64)
    floors[:-1][one_locus] = loci.floors[loci.offsets[:-1][one_locus]]
    unbeatable = np.flatnonzero((f_ev * float(n_rounds_total)) <= floors[row_ai])
    skip = {}
    for b in range(len(idx.blocks)):
        bb = boxes_by_bi.get(b, np.empty((0,8), dtype=np.int32))
        use = unbeatable[b_ids_arr[unbeatable] == b]
        if not len(bb) and not len(use):
            continue
        ai = np.concatenate((bb[:, 0], row_ai[use]))
        ti = np.concatenate((bb[:, 3], fpt[use]))
        skip[b] = np.unique((ai.astype(np.uint64) << np.uint64(32)) | ti.astype(np.uint64))

    # Per-locus whitened Fisher-Rao seed-barycenter candidate retrieval (0 ProstT5 calls, 0 Channel-3 B_fold change)
    if use_dense_prefilter:
        keep = weights[order] > 1e-6
        prefix = np.r_[np.int64(0), np.cumsum(keep, dtype=np.int64)]
        bounds = prefix[locus_offsets]
        nonempty = bounds[:-1] != bounds[1:]
        kept = order[keep]
        rows = plan_rows[kept]
        bp_bary_merged = _retrieve_seed_columns(
            np.r_[bounds[:-1][nonempty], bounds[-1]], b_ids_arr[rows], fpt[rows], weights[kept],
            idx, models, blk_digs,
        )
        if bp_bary_merged is not None:
            gb_b, gt_b = bp_bary_merged
            aq = np.repeat(np.arange(Na, dtype=np.int32), loci.counts)[nonempty]
            for bi in range(len(idx.blocks)):
                rows_b, cols_b = np.nonzero((gb_b == bi) & (gt_b >= 0))
                if len(rows_b):
                    prev_surv_by_bi[bi] = aq[rows_b], gt_b[rows_b, cols_b]
    act_tok_out = None
    if out_z is not None and out_tok_conf is not None and _tm_bp_r is not None and tot_act > 0:
        act_aa_tmp = np.concatenate([q_aa_orig[s_offsets_orig[qi]:s_offsets_orig[qi + 1]] for qi in active.tolist()])
        _all_act = (len(active) == len(s_offsets_orig) - 1)
        _dm_act_bp = (q_tok_base["q_dm_i8"] if _all_act else np.concatenate([q_tok_base["q_dm_i8"][s_offsets_orig[qi]:s_offsets_orig[qi + 1]] for qi in active.tolist()], axis=0)) if (q_tok_base is not None and "q_dm_i8" in q_tok_base) else None
        _dp_act_bp = (q_tok_base["q_dp_i8"] if _all_act else np.concatenate([q_tok_base["q_dp_i8"][s_offsets_orig[qi]:s_offsets_orig[qi + 1]] for qi in active.tolist()], axis=0)) if (q_tok_base is not None and "q_dp_i8" in q_tok_base) else None
        _dmr_act_bp = (q_tok_base["q_dm_raw_i8"] if _all_act else np.concatenate([q_tok_base["q_dm_raw_i8"][s_offsets_orig[qi]:s_offsets_orig[qi + 1]] for qi in active.tolist()], axis=0)) if (q_tok_base is not None and "q_dm_raw_i8" in q_tok_base) else None
        _dpr_act_bp = (q_tok_base["q_dp_raw_i8"] if _all_act else np.concatenate([q_tok_base["q_dp_raw_i8"][s_offsets_orig[qi]:s_offsets_orig[qi + 1]] for qi in active.tolist()], axis=0)) if (q_tok_base is not None and "q_dp_raw_i8" in q_tok_base) else None
        act_tok_out = _tm_bp_r.build_query_buffers(act_off, act_aa_tmp, out_tok_conf, out_z, _cc_bp_r, q_stride=1, q_dm_i8_flat=_dm_act_bp, q_dp_i8_flat=_dp_act_bp, damp_pssm_by_mol_fold=False, q_dm_raw_i8_flat=_dmr_act_bp, q_dp_raw_i8_flat=_dpr_act_bp)
    act_pooled_out = None
    act_mid_pooled_out = None
    act_fold_aa_len = None
    act_fold_conf = None
    _fm_bp_r = getattr(models, "fold_manifold", None)
    _fmm_bp_r = getattr(models, "fold_manifold_mid", None)
    _mid_blks_bp = [b.get_mid_view(_fmm_bp_r) if hasattr(b, "get_mid_view") else None for b in idx.blocks] if _fmm_bp_r is not None else []
    _has_mid_bp = bool(_fmm_bp_r is not None and q_mid_pooled_orig is not None and len(q_mid_pooled_orig) == Nq and _mid_blks_bp and all(mb is not None for mb in _mid_blks_bp))
    if _fm_bp_r is not None and q_pooled_orig is not None and len(q_pooled_orig) == Nq and Na > 0:
        class _MidIdxProxy:
            blocks = _mid_blks_bp
        _mid_idx_bp = _MidIdxProxy() if _has_mid_bp else None
        _mu_rev_bp = float(_tm_bp_r.mu_conf_rev) if _tm_bp_r is not None else 0.454634
        _sel_map = {int(q_s): tk_s for q_s, tk_s in selected}
        from . import _spherical as geometry
        plan = geometry.profile(ptr, b_ids_arr[plan_rows], fpt[plan_rows], weights, blk_digs)
        left, right = s_offsets_orig[active], s_offsets_orig[active+1]
        cf = np.fromiter((float(np.mean(q_conf_orig[i:j])) if i<j else 0. for i,j in zip(left, right)),
                         np.float64, count=Na)
        size = np.maximum(1, right-left).astype(np.float64)
        def centers(db, model, query):
            return geometry.raw(plan, db, model, query[active], size, cf, _cc_bp_r, _mu_rev_bp)
        top = centers(idx, _fm_bp_r, q_pooled_orig)
        mid = centers(_mid_idx_bp, _fmm_bp_r, q_mid_pooled_orig) if _has_mid_bp else None
        if top is not None and (not _has_mid_bp or mid is not None):
            act_pooled_out, extent, reliability = top
            act_mid_pooled_out = mid[0] if _has_mid_bp else None
            act_fold_aa_len = np.rint(extent).astype(np.int32)
            act_fold_conf = reliability.astype(np.float32)
        else:
            _ap_l: list[np.ndarray] = []
            _amp_l: list[np.ndarray] = []
            _al_l: list[int] = []
            _ac_l: list[float] = []
            for qi_p in active.tolist():
                s0_p, s1_p = int(s_offsets_orig[qi_p]), int(s_offsets_orig[qi_p + 1])
                lq_p = float(max(1, s1_p - s0_p))
                qc_p = float(np.mean(q_conf_orig[s0_p:s1_p])) if s1_p > s0_p else 0.0
                tk_p = _sel_map.get(int(qi_p), ())
                srecs_p = []
                for ri in tk_p:
                    bi_p = int(b_ids_arr[ri]); lti_p = int(fpt[ri])
                    dig_p = (int(blk_digs[bi_p][0][lti_p]), int(blk_digs[bi_p][1][lti_p]))
                    srecs_p.append((dig_p, bi_p, lti_p, _smooth_seed_weight(float(f_ev[ri]), inclusion_evalue)))
                vp_new, lp_new, cp_new = _spherical_fold_barycenter(
                    q_pooled_orig[qi_p], lq_p, qc_p, srecs_p, idx, _fm_bp_r, _cc_bp_r, _mu_rev_bp,
                )
                _ap_l.append(vp_new)
                _al_l.append(int(round(lp_new)))
                _ac_l.append(cp_new)
                if _mid_idx_bp is not None:
                    vmp_new, _, _ = _spherical_fold_barycenter(
                        q_mid_pooled_orig[qi_p], lq_p, qc_p, srecs_p, _mid_idx_bp, _fmm_bp_r, _cc_bp_r, _mu_rev_bp,
                    )
                    _amp_l.append(vmp_new)
            act_pooled_out = np.stack(_ap_l, axis=0)
            if _amp_l:
                act_mid_pooled_out = np.stack(_amp_l, axis=0)
            act_fold_aa_len = np.asarray(_al_l, dtype=np.int32)
            act_fold_conf = np.asarray(_ac_l, dtype=np.float32)
        act_step_info = _build_whitened_stouffer_info_blastp(
            active.tolist(), s_offsets_orig, q_conf_orig, q_pooled_orig, q_mid_pooled_orig,
            _sel_map, b_ids_arr, fpt, f_ev, inclusion_evalue, idx, _mid_idx_bp,
            _fm_bp_r, _fmm_bp_r, blk_digs, _cc_bp_r, _mu_rev_bp, plan,
        )
    else:
        act_step_info = None

    return {
        "refined_q": active.tolist(), "self_dig_by_ai": own, "loci_by_ai": loci,
        "act_off": act_off, "act_lens": act_lens, "act_3di": out_3di,
        "act_prof": out_prof, "act_conf": out_conf, "act_tok": act_tok_out,
        "act_pooled": act_pooled_out, "act_mid_pooled": act_mid_pooled_out, "act_fold_aa_len": act_fold_aa_len, "act_fold_conf": act_fold_conf,
        "act_step_info": act_step_info,
        "prev_surv_by_bi": prev_surv_by_bi, "skip_keys_by_bi": skip,
    }


_MIN_REPAIR_CODONS = 12


def _stitch_frameshifted_locus_codons(
    p_qp_sub: np.ndarray, q_aa_strand: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Reconstruct a stop-free frameshift-repaired peptide strictly from traced codon
    offsets `p_qp_sub` on `q_aa_strand`:
    - Requires >= _MIN_REPAIR_CODONS codons across >= 2 distinct reading phases;
    - Zero terminal flank extension beyond `[p_qp_sub[0], p_qp_sub[-1]]`;
    - Walks unaligned gaps in non-overlapping nucleotide triplets (`p + 3 <= qp_cur`)
      so `+1` phase transitions never emit duplicate overlapping residues, while
      retaining the final aligned codon up to `Ls - 1`.
    """
    if len(p_qp_sub) < _MIN_REPAIR_CODONS:
        return None
    Ls = len(q_aa_strand)
    out_qpos: list[int] = []
    out_aa: list[int] = []
    qp_prev = -4
    for raw_qp in p_qp_sub.tolist():
        qp = int(raw_qp)
        if qp < 0 or qp >= Ls:
            continue
        if qp_prev >= 0:
            if qp <= qp_prev:
                continue
            p_gap = qp_prev + 3
            while p_gap + 3 <= qp:
                aa_g = int(q_aa_strand[p_gap])
                if aa_g == int(STOP_IDX):
                    break
                if aa_g < 20:
                    out_qpos.append(p_gap)
                    out_aa.append(aa_g)
                p_gap += 3
        aa_c = int(q_aa_strand[qp])
        if aa_c < 20:
            out_qpos.append(qp)
            out_aa.append(aa_c)
            qp_prev = qp
    if len(out_aa) < _MIN_REPAIR_CODONS:
        return None
    qpos_arr = np.array(out_qpos, dtype=np.int32)
    if len(np.unique(qpos_arr % 3)) < 2:
        return None
    return qpos_arr, np.array(out_aa, dtype=np.uint8)


def _best_single_frame_mean_conf(
    q_aa_st: np.ndarray, q_enc_st: np.ndarray, q_conf_st: np.ndarray, qp_lo: int, qp_hi: int,
) -> float:
    """Best single-phase mean ProstT5 confidence across `[qp_lo, qp_hi]` on one strand.

    Stop codons and unencoded positions contribute 0.0 confidence so intact genes
    retain high baseline confidence while GC-rich frameshifted genes whose wrong
    frame happens to lack stop codons remain repairable without a stop-codon cliff.
    """
    best_cf = 0.0
    for ph in (0, 1, 2):
        c_lo = qp_lo + ((ph - (qp_lo % 3)) % 3)
        c_hi = qp_hi - ((qp_hi - ph) % 3)
        if c_hi < c_lo:
            continue
        sl = slice(c_lo, c_hi + 1, 3)
        ok = (q_aa_st[sl] < 20) & (q_enc_st[sl] != 0)
        if np.any(ok):
            ph_cf = float(np.mean(np.where(ok, q_conf_st[sl], 0.0)))
            if ph_cf > best_cf:
                best_cf = ph_cf
    return best_cf

def _selected_strands(off, rows):
    rows = np.asarray(sorted(rows), dtype=np.int64)
    starts = np.zeros_like(off)
    if not len(rows):
        return starts, np.empty(0, dtype=np.int64)
    count = off[rows + 1] - off[rows]
    starts[rows + 1] = count
    np.cumsum(starts, out=starts)
    source = np.arange(starts[-1], dtype=np.int64) + np.repeat(off[rows] - starts[rows], count)
    return starts, source


def _trace_repairs(boxes, idx, models, off, aa, structure, alpha, bias, profiles,
                   rvq_lut, q_gpu, use_gpu, tokens):
    """A repaired strand is needed only while its group is retraced."""
    if use_gpu and q_gpu is not None:
        starts, source = _selected_strands(off, {box[2] for block in boxes.values() for box in block})
        off, aa, structure = starts, aa[source], structure[source]
        alpha, bias, profiles = alpha[source], bias[source], profiles[source]
        dev = q_gpu['q_aa'].device
        columns = {'s_offsets': off, 'q_aa': aa, 'q_3di': structure,
                   'q_alpha': alpha, 'q_bias': bias, 'q_3di_prof': profiles}
        if tokens is not None:
            _tk_keys = ('q_z_i8', 'q_phi_u8', 'q_tok_bias_u8') + (('q_dm_i8', 'q_dp_i8') if ('q_dm_i8' in tokens and 'q_dp_i8' in tokens) else ()) + (('q_dm_raw_i8', 'q_dp_raw_i8') if ('q_dm_raw_i8' in tokens and 'q_dp_raw_i8' in tokens) else ())
            selected = {key: tokens[key][source] for key in _tk_keys}
            tokens = {**tokens, **selected}
            if 'q_z_i8' in q_gpu:
                columns.update(selected)
        q_gpu = {**q_gpu, **{name: to_device(np.ascontiguousarray(array), dev)
                            for name, array in columns.items()}, '_host_tok': tokens}
    return _run_box_tracebacks_by_block(
        boxes, idx, models, off, aa, structure, alpha, bias, profiles,
        CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_FS_J, CALIBRATED_STOP_PEN, 3, rvq_lut,
        q_gpu=q_gpu, use_gpu=use_gpu, q_tok_p3=tokens,
    )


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
    allow_lazy_runner: bool = False,
    q_tok_cur: dict | None = None,
) -> dict | None:
    """OpenMP C++ accelerated, per-locus isolated 6-frame blastx Pass-2 profile builder (active windows only)."""
    blocks_by_id = {b.block_id: (bi, b) for bi, b in enumerate(idx.blocks)}
    blk_digs = [get_block_digests(b) for b in idx.blocks]
    blk_toff = [np.ascontiguousarray(b.t_offsets, dtype=np.int64) for b in idx.blocks]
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

    from ._compact import frame_digests, profile_rows
    self_sets = frame_digests(active_q_indices, s_off_0, q_aa_0)
    for qi, self_frame_digs in zip(active_q_indices, self_sets):
        qnm = str(qdata_orig["q_names"][qi])
        by_strand = profile_rows(merged_hits, qi, inclusion_evalue, MAX_PROFILE_SEEDS,
                                 qnm if excl_self_name else None)
        if by_strand is None:
            hits_q = (merged_hits.expand(qi, inclusion_evalue) if hasattr(merged_hits, 'expand')
                      else merged_hits[qi])
            raw_seeds = [h for h in hits_q
                         if float(h["evalue"]) < float(inclusion_evalue) and "block_id" in h
                         and not (excl_self_name and str(h["sseqid"]) == qnm)]
            by_strand = [[h for h in raw_seeds if int(h.get("strand", 0)) == bit] for bit in (0, 1)]
            for group in by_strand:
                if len(group) > MAX_PROFILE_SEEDS:
                    group.sort(key=lambda h: (float(h["evalue"]), -float(h["bitscore"])))

        seeds: list[tuple] = []
        for st_bit, st_raw in enumerate(by_strand):
            orig_si = (qi << 1) | st_bit
            Ls = int(s_off_0[orig_si + 1] - s_off_0[orig_si])
            if Ls <= 0:
                continue
            keyed_st = []
            seen_d_bx: set[tuple[int, int]] = set()
            cut_bx: tuple[float, float] | None = None
            for h in st_raw:
                ev_f = max(0.0, float(h["evalue"]))
                tier = (round(math.log10(max(1e-300, ev_f)), 6), -round(float(h["bitscore"]), 5))
                if cut_bx is not None and tier[0] > cut_bx[0]:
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

        for hi in (j for loc in loci_plan for j in loc[3]):
            _, _, bi_r, lti, h, st_bit, qb0, qb1 = seeds[hi]
            orig_si = (qi << 1) | st_bit
            ts0 = int(blk_toff[bi_r][lti]); ts1 = int(blk_toff[bi_r][lti + 1])
            Lt_f = max(1, ts1 - ts0)
            tb0 = max(0, int(h["sstart"]) - 1 - 8)
            tb1 = min(Lt_f, int(h["send"]) + 8)
            boxes_by_bi.setdefault(bi_r, []).append((ai, hi, orig_si, lti, qb0, max(0, qb1 - qb0), tb0, max(0, tb1 - tb0)))
        query_plans.append((ai, qi, self_frame_digs, seeds, loci_plan))

    if not query_plans:
        return None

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
    q_tok_0 = qdata_orig.get("_q_tok_p3")
    q_tok_tb = q_tok_cur if q_tok_cur is not None else q_tok_0
    _tm_bx_r = (models.tok_manifold_for_index(idx) if hasattr(models, "tok_manifold_for_index") else getattr(models, "tok_manifold", None)) if q_tok_tb is not None else None
    act_z_i8 = np.zeros((tot_act_nt, 64), dtype=np.int8) if q_tok_tb is not None else None
    _has_dm0 = bool(q_tok_tb is not None and "q_dm_i8" in q_tok_tb and "q_dp_i8" in q_tok_tb)
    _has_dm_raw0 = bool(q_tok_tb is not None and "q_dm_raw_i8" in q_tok_tb and "q_dp_raw_i8" in q_tok_tb)
    act_dm_i8 = np.zeros((tot_act_nt, 20), dtype=np.int8) if _has_dm0 else None
    act_dp_i8 = np.zeros((tot_act_nt, 20), dtype=np.int8) if _has_dm0 else None
    act_dm_raw_i8 = np.zeros((tot_act_nt, 20), dtype=np.int8) if _has_dm0 else None
    act_dp_raw_i8 = np.zeros((tot_act_nt, 20), dtype=np.int8) if _has_dm0 else None
    act_tok_conf_flat = np.empty(tot_act_nt, dtype=np.float32) if q_tok_tb is not None else None
    act_tok_enc_mask = np.empty(tot_act_nt, dtype=np.uint8) if q_tok_tb is not None else None

    for ai, qi, _, _, _ in query_plans:
        for sb in (0, 1):
            osi = (qi << 1) | sb; nsi = (ai << 1) | sb
            ss0, ss1 = int(s_off_0[osi]), int(s_off_0[osi + 1])
            as0, as1 = int(s_off_act[nsi]), int(s_off_act[nsi + 1])
            act_aa_flat[as0:as1] = q_aa_0[ss0:ss1]
            act_3di_flat[as0:as1] = q_3di_0[ss0:ss1]
            act_prof_flat[as0:as1] = q_prof_0[ss0:ss1]
            act_conf_flat[as0:as1] = q_conf_0[ss0:ss1]
            if act_tok_conf_flat is not None:
                act_tok_conf_flat[as0:as1] = q_conf_0[ss0:ss1]
            act_enc_mask[as0:as1] = q_enc_0[ss0:ss1]
            if act_z_i8 is not None and act_tok_enc_mask is not None:
                act_z_i8[as0:as1] = q_tok_tb["q_z_i8"][ss0:ss1]
                act_tok_enc_mask[as0:as1] = q_enc_0[ss0:ss1]
                if act_dm_i8 is not None and act_dp_i8 is not None:
                    act_dm_i8[as0:as1] = q_tok_tb["q_dm_i8"][ss0:ss1]
                    act_dp_i8[as0:as1] = q_tok_tb["q_dp_i8"][ss0:ss1]
                    act_dm_raw_i8[as0:as1] = q_tok_tb["q_dm_raw_i8" if _has_dm_raw0 else "q_dm_i8"][ss0:ss1]
                    act_dp_raw_i8[as0:as1] = q_tok_tb["q_dp_raw_i8" if _has_dm_raw0 else "q_dp_i8"][ss0:ss1]

    q_3di_base = q_3di_0
    q_prof_base = q_prof_0
    q_conf_base = q_conf_0
    q_enc_base = q_enc_0
    q_alpha_rep = None
    q_bias_rep = None
    q_tok_rep = None
    base_copied = False
    can_repair = (
        q_prof_0 is not None
        and (getattr(models, "runner", None) is not None or (allow_lazy_runner and hasattr(models, "acquire_runner")))
    )
    _w3_r = float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX))
    _cc_r = max(0.1, float(getattr(models, "c_cal", 0.6826)))
    t_packed_r = bool(getattr(idx, "t_conf_packed", False))

    for group, boxes in _profile_groups(query_plans, boxes_by_bi, q_gpu if use_gpu else None):
        traced, pools = _run_box_tracebacks_by_block(
            boxes, idx, models, s_off_0, q_aa_0, q_3di_cur, q_alpha_orig, q_bias_cur, q_prof_cur,
            CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_FS_J, CALIBRATED_STOP_PEN, 3, rvq_lut_bx,
            q_gpu=q_gpu, use_gpu=use_gpu, q_tok_p3=q_tok_tb,
        )
        wave_rep_pos: dict[int, np.ndarray] = {}

        if can_repair:
            rep_candidates: list[tuple[int, int, int, list[int], np.ndarray, np.ndarray, float]] = []
            for ai_f, qi_f, _, _, plan_f in group:
                for sb_f, _, _, kept_ids_f, _, _ in plan_f:
                    if not kept_ids_f:
                        continue
                    osi_f = (qi_f << 1) | sb_f
                    ss0_f, ss1_f = int(s_off_0[osi_f]), int(s_off_0[osi_f + 1])
                    q_aa_st = q_aa_0[ss0_f:ss1_f]
                    q_enc_st = q_enc_0[ss0_f:ss1_f]
                    q_conf_st = q_conf_0[ss0_f:ss1_f]
                    covered_spans: list[tuple[int, int]] = []
                    for hi_g in kept_ids_f:
                        tr_g = traced.get((ai_f, hi_g))
                        if tr_g is None:
                            continue
                        pid_t, d0_t, d1_t = tr_g
                        p_qp_t = pools[pid_t][0][d0_t:d1_t]
                        if len(p_qp_t) == 0:
                            continue
                        lo_g, hi_g_end = int(p_qp_t[0]), int(p_qp_t[-1])
                        if any(min(hi_g_end, p_hi) >= max(lo_g, p_lo) for p_lo, p_hi in covered_spans):
                            continue
                        covered_spans.append((lo_g, hi_g_end))
                        if len(p_qp_t) < _MIN_REPAIR_CODONS or len(np.unique(p_qp_t % 3)) < 2:
                            continue
                        stitched = _stitch_frameshifted_locus_codons(p_qp_t, q_aa_st)
                        if stitched is None:
                            continue
                        st_qpos, st_aa = stitched
                        cf_old_mean = float(np.mean(q_conf_st[st_qpos]))
                        best_sf_cf = _best_single_frame_mean_conf(q_aa_st, q_enc_st, q_conf_st, int(st_qpos[0]), int(st_qpos[-1]))
                        rep_candidates.append((ai_f, qi_f, sb_f, kept_ids_f, st_qpos, st_aa, max(cf_old_mean, best_sf_cf)))

            if rep_candidates:
                lazy_loaded = getattr(models, "runner", None) is None
                if use_gpu and (lazy_loaded or len(getattr(idx, "blocks", ())) == 1):
                    for _b in getattr(idx, "blocks", ()):
                        if hasattr(_b, "_gpu_dp"):
                            _b._gpu_dp = None
                            _b._gpu_dp_tried = False
                        if lazy_loaded and hasattr(_b, "_gpu_csr"):
                            _b._gpu_csr = None
                            _b._gpu_csr_tried = False
                        if lazy_loaded and hasattr(_b, "_fm_cache"):
                            _b._fm_cache = None
                    backend(models.device).cuda.empty_cache()
                runner = models.acquire_runner() if lazy_loaded else models.runner
                rep_seqs = [it_r[5] for it_r in rep_candidates]
                _rep_tok_out: dict = {}
                _use_tm_rep = (_tm_bx_r is not None and _tm_bx_r.supports_runner(runner))
                _rep_tok_kw = {"tok_manifold": _tm_bx_r, "tok_out": _rep_tok_out, "need_tok_query_z": True, "need_tok_codes": False} if _use_tm_rep else {}
                _want_rep_pool = len(qdata_orig.get("win_pooled", ())) > 0
                s3_r, _, cf_r, _, rep_pool_r, prof_r = runner.encode_aa_list(
                    rep_seqs, need_pssm=False, need_pooled=_want_rep_pool,
                    need_3di_prof=True, need_top2_conf=True, single_seq_batches=True,
                    **_rep_tok_kw,
                )
                rep_z_list = _rep_tok_out.get("z_i8") if _use_tm_rep else None
                rep_dm_list = _rep_tok_out.get("q_dm_i8") if _use_tm_rep else None
                rep_dp_list = _rep_tok_out.get("q_dp_i8") if _use_tm_rep else None
                rep_mid_pool_r = _rep_tok_out.get("mid_pooled") if (_use_tm_rep and _want_rep_pool) else None
                if lazy_loaded:
                    models.runner = None
                    del runner
                    if use_gpu:
                        backend(models.device).cuda.empty_cache()
                accepted_rep = []
                for k_r, (ai_f, qi_f, sb_f, kept_ids_f, st_qpos, _, cf_bar) in enumerate(rep_candidates):
                    cf_new = cf_r[k_r]
                    if float(np.mean(cf_new)) <= cf_bar:
                        continue
                    _rp_vec = rep_pool_r[k_r] if (_want_rep_pool and rep_pool_r is not None) else None
                    _rmp_vec = rep_mid_pool_r[k_r] if (rep_mid_pool_r is not None) else None
                    accepted_rep.append((ai_f, qi_f, sb_f, kept_ids_f, st_qpos, s3_r[k_r], cf_new, prof_r[k_r], rep_z_list[k_r] if rep_z_list is not None else None, _rp_vec, _rmp_vec, rep_dm_list[k_r] if rep_dm_list is not None else None, rep_dp_list[k_r] if rep_dp_list is not None else None))

                if accepted_rep:
                    if not base_copied:
                        q_3di_base = q_3di_0.copy()
                        q_prof_base = q_prof_0.copy()
                        q_conf_base = q_conf_0.copy()
                        q_enc_base = q_enc_0.copy()
                        q_alpha_rep = q_alpha_orig.copy()
                        q_bias_rep = q_bias_cur.copy()
                        base_copied = True
                        if q_tok_tb is not None:
                            q_tok_rep = {
                                **q_tok_tb,
                                "q_z_i8": q_tok_tb["q_z_i8"].copy(),
                                "q_phi_u8": q_tok_tb["q_phi_u8"].copy(),
                                "q_tok_bias_u8": q_tok_tb["q_tok_bias_u8"].copy(),
                                **({
                                    "q_dm_i8": q_tok_tb["q_dm_i8"].copy(),
                                    "q_dp_i8": q_tok_tb["q_dp_i8"].copy(),
                                    "q_dm_raw_i8": q_tok_tb["q_dm_raw_i8" if _has_dm_raw0 else "q_dm_i8"].copy(),
                                    "q_dp_raw_i8": q_tok_tb["q_dp_raw_i8" if _has_dm_raw0 else "q_dp_i8"].copy(),
                                } if _has_dm0 else {}),
                            }
                    dirty_osis: dict[int, int] = {}
                    retrace_ai_his: set[tuple[int, int]] = set()
                    if '_rep_win_by_osi' not in locals():
                        _rep_win_by_osi: dict[int, list[tuple[int, int, np.ndarray, np.ndarray | None, float]]] = {}
                    for ai_f, qi_f, sb_f, kept_ids_f, st_qpos, s3_k, cf_k, pr_k, z_k, rp_vec_k, rmp_vec_k, dm_k, dp_k in accepted_rep:
                        if rp_vec_k is not None and len(st_qpos) > 0:
                            _rep_win_by_osi.setdefault((qi_f << 1) | sb_f, []).append((int(st_qpos[0]), int(st_qpos[-1]) + 3, rp_vec_k, rmp_vec_k, float(np.mean(cf_k))))
                        osi_f = (qi_f << 1) | sb_f
                        nsi_f = (ai_f << 1) | sb_f
                        ss0_f = int(s_off_0[osi_f])
                        as0_f = int(s_off_act[nsi_f])
                        g_pos = ss0_f + st_qpos
                        a_pos = as0_f + st_qpos
                        q_3di_base[g_pos] = s3_k
                        q_prof_base[g_pos] = pr_k
                        q_conf_base[g_pos] = cf_k
                        q_enc_base[g_pos] = 1
                        q_alpha_rep[g_pos] = (
                            ((_w3_r / _cc_r) * np.sqrt(np.clip(cf_k, 0.0, 1.0))).astype(np.float32)
                            if t_packed_r else np.full(len(g_pos), _w3_r, dtype=np.float32)
                        )
                        act_3di_flat[a_pos] = s3_k
                        act_prof_flat[a_pos] = pr_k
                        act_conf_flat[a_pos] = cf_k
                        if act_tok_conf_flat is not None:
                            act_tok_conf_flat[a_pos] = cf_k
                        act_enc_mask[a_pos] = 1
                        if z_k is not None and q_tok_rep is not None and act_z_i8 is not None and act_tok_enc_mask is not None:
                            q_tok_rep["q_z_i8"][g_pos] = z_k
                            act_z_i8[a_pos] = z_k
                            act_tok_enc_mask[a_pos] = 1
                            if dm_k is not None and dp_k is not None and act_dm_raw_i8 is not None and act_dp_raw_i8 is not None and "q_dm_raw_i8" in q_tok_rep:
                                q_tok_rep["q_dm_raw_i8"][g_pos] = dm_k
                                q_tok_rep["q_dp_raw_i8"][g_pos] = dp_k
                                act_dm_raw_i8[a_pos] = dm_k
                                act_dp_raw_i8[a_pos] = dp_k
                        dirty_osis[osi_f] = nsi_f
                        prev_rp = wave_rep_pos.get(nsi_f)
                        wave_rep_pos[nsi_f] = st_qpos if prev_rp is None else np.unique(np.concatenate([prev_rp, st_qpos]))
                        for hi_k in kept_ids_f:
                            retrace_ai_his.add((ai_f, hi_k))

                    for osi_d in sorted(dirty_osis):
                        ss0_d, ss1_d = int(s_off_0[osi_d]), int(s_off_0[osi_d + 1])
                        sub_off = np.array([0, ss1_d - ss0_d], dtype=np.int64)
                        sub_b = compute_3di_comp_bias_cpu(
                            sub_off, q_aa_0[ss0_d:ss1_d], q_3di_base[ss0_d:ss1_d], MAT3DI_NATS,
                            q_stride=3, q_3di_prof_flat=q_prof_base[ss0_d:ss1_d],
                        )
                        q_bias_rep[ss0_d:ss1_d] = q_enc_base[ss0_d:ss1_d].astype(np.float32) * sub_b
                        if q_tok_rep is not None and _tm_bx_r is not None:
                            _has_dm_rep = ("q_dm_raw_i8" in q_tok_rep and "q_dp_raw_i8" in q_tok_rep)
                            sub_tok = _tm_bx_r.build_query_buffers(
                                sub_off, q_aa_0[ss0_d:ss1_d], q_conf_base[ss0_d:ss1_d],
                                q_tok_rep["q_z_i8"][ss0_d:ss1_d], _cc_r, q_stride=3, q_enc_mask=q_enc_base[ss0_d:ss1_d],
                                q_dm_i8_flat=(q_tok_rep["q_dm_raw_i8"][ss0_d:ss1_d] if _has_dm_rep else None),
                                q_dp_i8_flat=(q_tok_rep["q_dp_raw_i8"][ss0_d:ss1_d] if _has_dm_rep else None),
                                damp_pssm_by_mol_fold=True,
                            )
                            q_tok_rep["q_phi_u8"][ss0_d:ss1_d] = sub_tok["q_phi_u8"]
                            q_tok_rep["q_tok_bias_u8"][ss0_d:ss1_d] = sub_tok["q_tok_bias_u8"]
                            if _has_dm_rep and "q_dm_i8" in sub_tok:
                                q_tok_rep["q_dm_i8"][ss0_d:ss1_d] = sub_tok["q_dm_i8"]
                                q_tok_rep["q_dp_i8"][ss0_d:ss1_d] = sub_tok["q_dp_i8"]
                                if act_dm_i8 is not None and act_dp_i8 is not None:
                                    nsi_d = dirty_osis[osi_d]
                                    as0_d, as1_d = int(s_off_act[nsi_d]), int(s_off_act[nsi_d + 1])
                                    act_dm_i8[as0_d:as1_d] = sub_tok["q_dm_i8"]
                                    act_dp_i8[as0_d:as1_d] = sub_tok["q_dp_i8"]

                    sub_boxes_by_bi: dict[int, list[tuple]] = {}
                    for bi_k, blist in boxes.items():
                        sub_l = [bx for bx in blist if (bx[0], bx[1]) in retrace_ai_his]
                        if sub_l:
                            sub_boxes_by_bi[bi_k] = sub_l
                    if sub_boxes_by_bi:
                        tr_rep_idx, fp_rep = _trace_repairs(
                            sub_boxes_by_bi, idx, models, s_off_0, q_aa_0, q_3di_base, q_alpha_rep,
                            q_bias_rep, q_prof_base, rvq_lut_bx, q_gpu, use_gpu, q_tok_rep,
                        )
                        base_p_off = len(pools)
                        pools.extend(fp_rep)
                        for k_tr, (pid_r, d0_r, d1_r) in tr_rep_idx.items():
                            traced[k_tr] = (base_p_off + pid_r, d0_r, d1_r)

        jobs = []
        for ai, qi, _, seeds, plan in group:
            for strand in (0, 1):
                old, new = qi*2 + strand, ai*2 + strand
                loci = [[((ai, h), _smooth_seed_weight(float(seeds[h][4]['evalue']), inclusion_evalue))
                         for h in lp[3]] for lp in plan if lp[0] == strand]
                if loci:
                    jobs.append((int(s_off_0[old]), int(s_lens_act[new]), int(s_off_act[new]), loci))
        bx_rep_mask = None
        if wave_rep_pos and act_z_i8 is not None:
            bx_rep_mask = np.zeros(tot_act_nt, dtype=np.uint8)
            for nsi_r, rp_pos in wave_rep_pos.items():
                bx_rep_mask[int(s_off_act[nsi_r]) + rp_pos] = 1
        bx_tok_ctx = {
            "tm": _tm_bx_r,
            "c_cal": _cc_r,
            "q_z_orig": (q_tok_rep["q_z_i8"] if q_tok_rep is not None else (q_tok_0["q_z_i8"] if q_tok_0 is not None else None)),
            "q_tok_enc_orig": q_enc_base,
            "rep_mask": bx_rep_mask,
            "out_z": act_z_i8,
            "out_tok_conf": act_tok_conf_flat,
            "out_tok_enc": act_tok_enc_mask,
        }
        _write_footprints(jobs, traced, pools, (q_aa_0, q_3di_base, q_prof_base, q_conf_base),
                          (act_3di_flat, act_prof_flat, act_conf_flat, act_upd_mask), tok_ctx=bx_tok_ctx)
        for nsi_r, rp_pos in wave_rep_pos.items():
            act_upd_mask[int(s_off_act[nsi_r]) + rp_pos] = 1
        del jobs, traced, pools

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
            if hasattr(merged_hits, 'skip_groups'):
                groups = merged_hits.skip_groups(qi_s, sb_s, float(n_rounds_total), gfl_s)
                if groups is not None:
                    for block_id, skip in groups:
                        bi_h = blocks_by_id[int(block_id)][0]
                        bx_skip_lists.setdefault(bi_h, []).extend(hi_prefix | t for t in skip.tolist())
                    continue
            if hasattr(merged_hits, 'skip_targets'):
                skip = merged_hits.skip_targets(qi_s, sb_s, float(n_rounds_total), gfl_s)
                bx_skip_lists.setdefault(0, []).extend(hi_prefix | t for t in skip.tolist())
                continue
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
    act_win_mid_pool_list: list[np.ndarray] = []
    act_win_wq_top_list: list[np.ndarray] = []
    act_win_wq_mid_list: list[np.ndarray] = []
    act_win_fconf_list: list[np.ndarray] = []
    act_win_fold_nt_len: list[int] = []
    loci_by_ai: list[list[dict]] = []
    self_digs_by_ai: list[set[tuple[int, int]]] = []
    _fm_bx_r = getattr(models, "fold_manifold", None)
    _fmm_bx_r = getattr(models, "fold_manifold_mid", None)
    _mid_blks_bx = [b.get_mid_view(_fmm_bx_r) if hasattr(b, "get_mid_view") else None for b in idx.blocks] if _fmm_bx_r is not None else []
    _wmp_0 = qdata_orig.get("win_mid_pooled")
    _has_mid_bx = bool(_fmm_bx_r is not None and _wmp_0 is not None and len(_wmp_0) == len(qdata_orig.get("win_pooled", ())) and _mid_blks_bx and all(mb is not None for mb in _mid_blks_bx))
    class _MidIdxBxProxy:
        blocks = _mid_blks_bx
    _mid_idx_bx = _MidIdxBxProxy() if _has_mid_bx else None
    _mu_rev_bx = float(_tm_bx_r.mu_conf_rev) if _tm_bx_r is not None else 0.454634
    _rwo_by_osi = locals().get("_rep_win_by_osi", {})
    _wp_orig = qdata_orig.get("win_pooled")
    _bx_fm_ok = bool(
        _fm_bx_r is not None
        and _wp_orig is not None
        and len(_wp_orig) > 0
        and _wp_orig.ndim == 3
        and _wp_orig.shape[2] == _fm_bx_r.dim
        and all(_fm_bx_r.supports_block(b0) for b0 in idx.blocks)
    )
    _bx_wq_top_all = None
    _bx_vq_top_all = None
    _bx_wq_mid_all = None
    _bx_vq_mid_all = None
    frame_jobs = []
    _bx_seed_top_map: dict[tuple[int, int], tuple[np.ndarray, float, float]] = {}
    _bx_seed_mid_map: dict[tuple[int, int], tuple[np.ndarray, float, float]] = {}
    if _bx_fm_ok:
        _Wp_o = len(_wp_orig)
        _wqt_f, _vqt_f = _fm_bx_r.whiten_queries_np(_wp_orig.reshape(_Wp_o * 3, _fm_bx_r.dim))
        _bx_wq_top_all = _wqt_f.reshape(_Wp_o, 3, _fm_bx_r.dim)
        _bx_vq_top_all = _vqt_f.reshape(_Wp_o, 3)
        if _has_mid_bx and _fmm_bx_r is not None and _wmp_0.shape[2] == _fmm_bx_r.dim:
            _wqm_f, _vqm_f = _fmm_bx_r.whiten_queries_np(_wmp_0.reshape(_Wp_o * 3, _fmm_bx_r.dim))
            _bx_wq_mid_all = _wqm_f.reshape(_Wp_o, 3, _fmm_bx_r.dim)
            _bx_vq_mid_all = _vqm_f.reshape(_Wp_o, 3)
        _ub_bx: dict[int, set[int]] = {}
        for _, _, _, _sds_q, _ in query_plans:
            for _, _, _bi_s, _lti_s, _, _, _, _ in _sds_q:
                _ub_bx.setdefault(int(_bi_s), set()).add(int(_lti_s))
        for _bi_k, _lt_s in _ub_bx.items():
            _u_l = sorted(_lt_s)
            _blk_b = idx.blocks[_bi_k]
            _wt_t = _fm_bx_r.whiten_targets_by_idx(_blk_b, _u_l, device="cpu")
            _tg_b = _blk_b.get_target_fold_gate(_cc_r) if getattr(_blk_b, "has_tok_store", False) else None
            _toff_b = _blk_b.t_offsets
            for _pi, _lv in enumerate(_u_l):
                _pt_v = float(_tg_b[_lv]) if _tg_b is not None else 1.0
                _lt_v = float(_toff_b[_lv + 1] - _toff_b[_lv])
                _bx_seed_top_map[(_bi_k, _lv)] = (_wt_t[_pi], _pt_v, _lt_v)
            if _has_mid_bx and _fmm_bx_r is not None and _mid_idx_bx is not None:
                _wt_m = _fmm_bx_r.whiten_targets_by_idx(_mid_idx_bx.blocks[_bi_k], _u_l, device="cpu")
                for _pi, _lv in enumerate(_u_l):
                    _, _pt_v, _lt_v = _bx_seed_top_map[(_bi_k, _lv)]
                    _bx_seed_mid_map[(_bi_k, _lv)] = (_wt_m[_pi], _pt_v, _lt_v)

    for ai, qi, sf_digs, _seeds_q, loci_plan in query_plans:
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
                    eff_wlen = wl
                    has_wp0 = len(qdata_orig.get("win_pooled", ())) > wi_orig
                    has_wf0 = len(qdata_orig.get("win_frame_conf", ())) > wi_orig
                    if has_wp0:
                        wp_cur = qdata_orig["win_pooled"][wi_orig].copy()
                        wmp_cur = _wmp_0[wi_orig].copy() if _has_mid_bx else None
                        wf_cur = qdata_orig["win_frame_conf"][wi_orig].copy() if has_wf0 else np.zeros(3, dtype=np.float32)
                        dom_f = int(np.argmax(wf_cur))
                        _rep_dom = False
                        _wp_dom_raw0 = wp_cur[dom_f].copy()
                        _wmp_dom_raw0 = wmp_cur[dom_f].copy() if wmp_cur is not None else None
                        _cf_dom_raw0 = float(wf_cur[dom_f])
                        for r_lo, r_hi, rp_v, rmp_v, rp_cf in _rwo_by_osi.get(osi, ()):
                            if min(wo + wl, r_hi) > max(wo, r_lo) and rp_cf > float(wf_cur[dom_f]):
                                wp_cur[dom_f] = rp_v
                                if wmp_cur is not None and rmp_v is not None:
                                    wmp_cur[dom_f] = rmp_v
                                wf_cur[dom_f] = rp_cf
                                _wp_dom_raw0 = rp_v.copy()
                                if rmp_v is not None:
                                    _wmp_dom_raw0 = rmp_v.copy()
                                _cf_dom_raw0 = float(rp_cf)
                                _rep_dom = True
                        srecs_w = []
                        _pw_q_t = _pw_q_m = wqt_np = wqm_np = None
                        if _fm_bx_r is not None:
                            for lp_w in loci_plan:
                                if lp_w[0] == sb and min(wo + wl, lp_w[2]) > max(wo, lp_w[1]):
                                    for hi_w in lp_w[3]:
                                        s_it_w = _seeds_q[hi_w]
                                        srecs_w.append((
                                            s_it_w[1], int(s_it_w[2]), int(s_it_w[3]),
                                            _smooth_seed_weight(float(s_it_w[4]["evalue"]), inclusion_evalue),
                                        ))
                        if _bx_fm_ok and _bx_wq_top_all is not None and _bx_vq_top_all is not None:
                            wqt_np = np.where(_bx_vq_top_all[wi_orig][:, None], _bx_wq_top_all[wi_orig], 0.0).astype(np.float32)
                            wqm_np = (
                                np.where(_bx_vq_mid_all[wi_orig][:, None], _bx_wq_mid_all[wi_orig], 0.0).astype(np.float32)
                                if (_bx_wq_mid_all is not None and _bx_vq_mid_all is not None) else None
                            )
                            _pw_q_t = (_bx_wq_top_all[wi_orig][dom_f], bool(_bx_vq_top_all[wi_orig][dom_f]))
                            _pw_q_m = (
                                (_bx_wq_mid_all[wi_orig][dom_f], bool(_bx_vq_mid_all[wi_orig][dom_f]))
                                if (_bx_wq_mid_all is not None and _bx_vq_mid_all is not None) else None
                            )
                            if _rep_dom:
                                _rw_t, _rv_t = _fm_bx_r.whiten_queries_np(_wp_dom_raw0[None, :])
                                _pw_q_t = (_rw_t[0], bool(_rv_t[0]))
                                wqt_np[dom_f] = _pw_q_t[0] if _pw_q_t[1] else np.zeros(_fm_bx_r.dim, dtype=np.float32)
                                if wqm_np is not None and _fmm_bx_r is not None and _wmp_dom_raw0 is not None:
                                    _rw_m, _rv_m = _fmm_bx_r.whiten_queries_np(_wmp_dom_raw0[None, :])
                                    _pw_q_m = (_rw_m[0], bool(_rv_m[0]))
                                    wqm_np[dom_f] = _pw_q_m[0] if _pw_q_m[1] else np.zeros(_fmm_bx_r.dim, dtype=np.float32)
                            act_win_wq_top_list.append(wqt_np)
                            if wqm_np is not None:
                                act_win_wq_mid_list.append(wqm_np)
                        if srecs_w:
                            frame_jobs.append((len(act_win_fold_nt_len), dom_f, float(wf_cur[dom_f]),
                                               _cf_dom_raw0 if has_wf0 else float(_cc_r),
                                               srecs_w, (wp_cur, wmp_cur), (wqt_np, wqm_np),
                                               (_pw_q_t, _pw_q_m), wf_cur))
                        act_win_pool_list.append(wp_cur)
                        if wmp_cur is not None:
                            act_win_mid_pool_list.append(wmp_cur)
                        if has_wf0:
                            act_win_fconf_list.append(wf_cur)
                    elif has_wf0:
                        act_win_fconf_list.append(qdata_orig["win_frame_conf"][wi_orig])
                    act_win_fold_nt_len.append(eff_wlen)

    if not act_win_si:
        return None
    from ._spherical import update_frames
    update_frames(frame_jobs, act_win_fold_nt_len, blk_digs,
                  ((idx, _fm_bx_r), (_mid_idx_bx, _fmm_bx_r)),
                  (_bx_seed_top_map, _bx_seed_mid_map), float(_cc_r), _mu_rev_bx,
                  _spherical_fold_barycenter)
    del frame_jobs

    act_q_tok = None
    if act_z_i8 is not None and act_tok_enc_mask is not None and _tm_bx_r is not None and tot_act_nt > 0:
        _bx_tcf = act_tok_conf_flat if act_tok_conf_flat is not None else act_conf_flat
        act_q_tok = _tm_bx_r.build_query_buffers(
            s_off_act, act_aa_flat, _bx_tcf, act_z_i8, _cc_r, q_stride=3, q_enc_mask=act_tok_enc_mask,
            q_dm_i8_flat=act_dm_i8, q_dp_i8_flat=act_dp_i8, damp_pssm_by_mol_fold=False, q_dm_raw_i8_flat=act_dm_raw_i8, q_dp_raw_i8_flat=act_dp_raw_i8,
        )
    _dna_f0 = qdata_orig.get("q_dna_flat")
    _dna_o0 = qdata_orig.get("q_dna_offsets")
    _act_dna_off = None
    _act_dna_flat = None
    if _dna_f0 is not None and _dna_o0 is not None:
        _act_dna_off = np.zeros(len(refined_q) + 1, dtype=np.int64)
        _dna_parts = []
        for _ai_d, _qi_d in enumerate(refined_q):
            _ds0, _ds1 = int(_dna_o0[_qi_d]), int(_dna_o0[_qi_d + 1])
            _dna_parts.append(_dna_f0[_ds0:_ds1])
            _act_dna_off[_ai_d + 1] = _act_dna_off[_ai_d] + (_ds1 - _ds0)
        _act_dna_flat = np.concatenate(_dna_parts) if _dna_parts else np.empty(0, dtype=np.uint8)
    qdata_act = {
        "q_names": act_q_names,
        "q_nt_lens": np.array(act_q_nt_lens, dtype=np.int32),
        **({"q_dna_offsets": _act_dna_off, "q_dna_flat": _act_dna_flat} if _act_dna_flat is not None else {}),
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
        "win_mid_pooled": np.stack(act_win_mid_pool_list, axis=0) if act_win_mid_pool_list else None,
        "win_frame_conf": np.stack(act_win_fconf_list, axis=0) if act_win_fconf_list else np.empty((0, 3), dtype=np.float32),
        "_prewhitened_3f_top": np.stack(act_win_wq_top_list, axis=0) if act_win_wq_top_list else None,
        "_prewhitened_3f_mid": np.stack(act_win_wq_mid_list, axis=0) if act_win_wq_mid_list else None,
        "win_fold_nt_len": np.asarray(act_win_fold_nt_len, dtype=np.int32),
    }
    if act_q_tok is not None:
        qdata_act["_q_tok_p3"] = act_q_tok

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
