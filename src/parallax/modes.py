"""PARALLAX v0.8 Additional Alignment Modes: blastp, tblastn, and tblastx.

- `blastp` (protein -> protein): native stride-1 protein DP, traceback, and prefilter (3x fewer
  DP/TB cells than stride-3 padding!), dedicated protein-mode EVD calibration `(cal_evo_blastp,
  cal_joint_blastp)`, streaming query chunks, block-sharded mmap DBs, and exact fp32 rescore.
- `tblastn` (protein -> DNA/RNA): multi-copy non-overlapping HSP retention, optional persistent
  `subject_db` index (no per-call temp rebuilds!), NCBI genetic codes, and exact Altschul-Gish
  search-space area (no linear rescale or 1e6 inner cap).
- `tblastx` (DNA/RNA -> DNA/RNA): symmetric bidirectional frameshift & stop-codon bridging across
  both strands with genetic-code support, persistent subject index option, and exact E-values.
"""

from __future__ import annotations
import json
import math
import os
import stat
import sys
import tempfile
import time
from pathlib import Path

from . import _stream, _compact
import numpy as np
import torch

from .tables import (
    rvq_conf_scale_lut,
    AA_ALPHABET, AA_BG_PROBS, BLOSUM62_NATS, MAT3DI_NATS,
    CALIBRATED_W_3DI_MAX, CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_STOP_PEN,
    STOP_IDX, protein_to_aa_idx,
)
from .prefilter import choose_block_seed_params, AA_TO_M11, prefilter_unified_fast, prefilter_unified_cuda
from .dp import (
    fsw3_dual_score_batch_cpu, set_rvq_conf_lut, fsw3_dual_score_batch_cuda,
    fsw3_traceback_batch_fast, fsw3_traceback_batch_cuda, _CUDA_LIB,
)
from ._fold_manifold import build_blastp_subwindow_spans, harmonic_upper_bound, merge_corroborated_channel
from .evalue import (
    edge_corrected_area, pair_edge_corrected_area,
    compute_evo_prescreen_lam_need, prescreen_evo_mgf_survivors, set_mgf_rvq_conf_lut, solve_yu_altschul_batch_fast, solve_joint_product_mgf_ya_fast, solve_yu_altschul_batch_cuda, solve_joint_product_mgf_ya_cuda, _mgf_root_20x20_exact,
    clamped_exp_evalue,
)
from ._host_arrays import (
    dna_to_2strand_codons, compute_3di_comp_bias_cpu, compute_tau_batch_cpu,
    compute_pair_areas_batch_numba, score_survivors_batch_numba,
)
from .engine import (
    _apply_multiblock_adaptive_extension,
    _merge_multiblock_topk,
    ParallaxIndex, ParallaxModels, ParallaxBlock, index, search,
    iter_sequence_chunks as iter_sequence_chunks, _sequence_chunks, read_sequences, _open_text_out,
    parse_outfmt, format_hit_line, _block_fingerprint,
    SPARSE_TOP_K, MIN_UNGAPPED_SCORE, DEFAULT_CHUNK_NT,
)


def _blastp_chunk_against_block(
    q_names, q_aa_lens, s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias,
    q_pooled,
    blk: ParallaxBlock, idx: ParallaxIndex, models: ParallaxModels,
    evalue: float, max_target_seqs: int,
    use_joint_channel: bool, use_dense_prefilter: bool,
    use_layer2_comp: bool, use_layer3_rev: bool,
    q_gpu: dict | None, use_gpu: bool, t_accum: dict,
    q_3di_prof: np.ndarray | None = None,
    sub_info: dict | None = None,
    preselected: tuple[np.ndarray, np.ndarray] | None = None,
    prev_survivors: tuple[np.ndarray, np.ndarray] | None = None,
    cached_dense: tuple[np.ndarray, np.ndarray] | None = None,
    dense_out_cache: list | None = None,
    pass2_joint_only: bool = False,
    skip_keys: np.ndarray | None = None,
):
    Nq = len(q_names)
    win_q_idx = np.nonzero(q_aa_lens >= 3)[0].astype(np.int32)
    W = len(win_q_idx)
    if W == 0 or blk.n_targets == 0:
        return None

    win_q_off = np.zeros(W, dtype=np.int32)
    win_q_len = q_aa_lens[win_q_idx].astype(np.int32)
    dev = models.device
    ha = blk._target_views()
    _rvq_lut = rvq_conf_scale_lut(getattr(models, 'c_cal', None), getattr(idx, 't_conf_packed', False))
    set_rvq_conf_lut(_rvq_lut, device=dev if use_gpu else None)
    set_mgf_rvq_conf_lut(_rvq_lut)
    t_gpu = blk.get_gpu_dp(dev) if use_gpu else None
    use_gpu_blk = use_gpu and (t_gpu is not None) and (q_gpu is not None)

    t1 = time.perf_counter()
    _fm_raw = getattr(models, "fold_manifold", None)
    fm = _fm_raw if (use_joint_channel and use_dense_prefilter and _fm_raw is not None and _fm_raw.supports_block(blk)) else None
    k_init = SPARSE_TOP_K
    k_cap = min(blk.n_targets, max(SPARSE_TOP_K, max_target_seqs))
    stored_ids = None
    if preselected is not None:
        pair_q, pair_t = preselected
        if skip_keys is not None and len(skip_keys) > 0 and len(pair_q) > 0:
            pk64 = (pair_q.astype(np.uint64) << np.uint64(32)) | pair_t.astype(np.uint64)
            pos_s = np.searchsorted(skip_keys, pk64)
            in_sk = (pos_s < len(skip_keys)) & (skip_keys[np.minimum(pos_s, len(skip_keys) - 1)] == pk64)
            if np.any(in_sk):
                keep_sk = ~in_sk
                pair_q = pair_q[keep_sk]; pair_t = pair_t[keep_sk]
        pair_off = np.zeros(len(pair_q), dtype=np.int32)
        pair_len = q_aa_lens[pair_q].astype(np.int32) if len(pair_q) else np.empty(0, dtype=np.int32)
        t_accum["t_prefilter_s"] += time.perf_counter() - t1
        if len(pair_q) == 0:
            return None
    else:
        csr_gpu = blk.get_gpu_csr(dev) if use_gpu_blk else None
        csr = csr_gpu if csr_gpu is not None else blk.get_transient_csr()


        q_gpu_pref = {**q_gpu, "q_alpha": q_gpu["q_alpha_pref"]} if (q_gpu is not None and "q_alpha_pref" in q_gpu) else q_gpu
        def _run_pref(wq_i, wq_o, wq_l, top_k, store=False):
            if csr_gpu is not None:
                return prefilter_unified_cuda(
                    wq_i, wq_o, wq_l, q_gpu_pref, t_gpu, csr_gpu,
                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                    blk.n_targets, top_k, csr["max_df"], MIN_UNGAPPED_SCORE,
                    (not pass2_joint_only), use_joint_channel,
                    csr["w_m11"], csr["n_m11_keys"], csr["w_3di"], csr["n_3di_keys"], 1,
                    keep_ids_on_device=store,
                )
            return prefilter_unified_fast(
                wq_i, wq_o, wq_l, s_offsets, q_aa_flat, q_3di_flat,
                q_alpha_pref if use_joint_channel else q_alpha_zero, q_bias,
                ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_bias"],
                BLOSUM62_NATS, MAT3DI_NATS, AA_TO_M11,
                csr["m6_ind"], csr["m6_t"], csr["m6_p"],
                csr["m6s_ind"], csr["m6s_t"], csr["m6s_p"],
                csr["m6a_ind"], csr["m6a_t"], csr["m6a_p"],
                csr["m6b_ind"], csr["m6b_t"], csr["m6b_p"],
                csr["d5_ind"], csr["d5_t"], csr["d5_p"],
                csr["d5s_ind"], csr["d5s_t"], csr["d5s_p"],
                blk.n_targets, top_k, csr["max_df"], MIN_UNGAPPED_SCORE,
                (not pass2_joint_only), use_joint_channel,
                csr["w_m11"], csr["n_m11_keys"], csr["w_3di"], csr["n_3di_keys"], 1,
            )

        if csr_gpu is not None and k_init < k_cap <= 512 and W:
            try:
                stored_ids = _run_pref(win_q_idx, win_q_off, win_q_len, k_cap, store=True)
                cand_t = stored_ids[:, :k_init].cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                stored_ids = None
        if stored_ids is None:
            cand_t, _ = _run_pref(win_q_idx, win_q_off, win_q_len, k_init)
        valid_m = cand_t >= 0
        w_ids, _ = np.nonzero(valid_m)
        pair_q = win_q_idx[w_ids].astype(np.int32)
        pair_t = cand_t[valid_m].astype(np.int32)

        if cached_dense is not None:
            cd_q, cd_t = cached_dense
            if len(cd_q) > 0:
                pair_q = np.concatenate([pair_q, cd_q])
                pair_t = np.concatenate([pair_t, cd_t])
        elif use_dense_prefilter and use_joint_channel and q_pooled is not None and blk.n_targets > 0:
            dn_q_parts, dn_t_parts = [], []
            wn = np.linalg.norm(q_pooled, axis=1)
            valid_f = wn > 1e-6
            if valid_f.any():
                vf = np.nonzero(valid_f)[0]
                k_dense = min(blk.n_targets, max(SPARSE_TOP_K, min(256, max_target_seqs // 2)))
                if fm is not None:
                    top_idx = fm.dense_topk_blastp(q_pooled[vf], blk, k_dense, device=dev)
                else:
                    q_sub = q_pooled[vf] - blk.t_emb_mean[None, :]
                    q_sub /= np.maximum(1e-8, np.linalg.norm(q_sub, axis=1, keepdims=True))
                    top_idx = blk.dense_topk(q_sub, k_dense, device=dev)
                k_eff = top_idx.shape[1]
                if k_eff > 0:
                    d_q = np.repeat(vf.astype(np.int32), k_eff)
                    d_t = top_idx.reshape(-1).astype(np.int32)
                    ok_d = d_t >= 0
                    if np.any(ok_d):
                        dn_q_parts.append(d_q[ok_d]); dn_t_parts.append(d_t[ok_d])
            if fm is not None and sub_info is not None and len(sub_info.get("sub_pooled", ())) > 0:
                sub_q_arr = sub_info["sub_q_idx"].astype(np.int32)
                _, inv_q, sw_counts = np.unique(sub_q_arr, return_inverse=True, return_counts=True)
                k_per_q = np.minimum(
                    blk.n_targets,
                    np.maximum(8, np.minimum(SPARSE_TOP_K, (2 * SPARSE_TOP_K) // np.maximum(1, sw_counts))),
                )
                k_per_sub = k_per_q[inv_q]
                k_sw_max = int(k_per_sub.max()) if len(k_per_sub) else 0
                if k_sw_max > 0:
                    sw_top = fm.dense_topk_blastp(sub_info["sub_pooled"], blk, k_sw_max, device=dev)
                    k_got = sw_top.shape[1]
                    if k_got > 0:
                        col_idx = np.arange(k_got, dtype=np.int32)[None, :]
                        keep_sw = (sw_top >= 0) & (col_idx < k_per_sub[:, None])
                        if np.any(keep_sw):
                            sw_q = np.broadcast_to(sub_q_arr[:, None], sw_top.shape)[keep_sw]
                            sw_t = sw_top[keep_sw].astype(np.int32)
                            dn_q_parts.append(sw_q); dn_t_parts.append(sw_t)
            if dn_q_parts:
                dq_all = np.concatenate(dn_q_parts); dt_all = np.concatenate(dn_t_parts)
                pair_q = np.concatenate([pair_q, dq_all])
                pair_t = np.concatenate([pair_t, dt_all])
                if dense_out_cache is not None:
                    dense_out_cache.append((dq_all, dt_all))
        if prev_survivors is not None and len(prev_survivors[0]) > 0:
            pair_q = np.concatenate([pair_q, prev_survivors[0]])
            pair_t = np.concatenate([pair_t, prev_survivors[1]])

        if len(pair_q) > 0:
            if use_gpu_blk and len(pair_q) >= 65536:
                keys_g = (torch.from_numpy(pair_q.astype(np.int64)).to(dev, non_blocking=True) << 32) | torch.from_numpy(pair_t.astype(np.int64)).to(dev, non_blocking=True)
                u_g = torch.unique(keys_g, sorted=True)
                u_np = u_g.cpu().numpy()
                pair_q = (u_np >> 32).astype(np.int32)
                pair_t = (u_np & 0xFFFFFFFF).astype(np.int32)
            else:
                ord_d = np.lexsort((pair_t, pair_q))
                pair_q = pair_q[ord_d]; pair_t = pair_t[ord_d]
                keep = np.empty(len(pair_q), dtype=bool); keep[0] = True
                keep[1:] = (pair_q[1:] != pair_q[:-1]) | (pair_t[1:] != pair_t[:-1])
                pair_q = pair_q[keep]; pair_t = pair_t[keep]
        if skip_keys is not None and len(skip_keys) > 0 and len(pair_q) > 0:
            pk64 = (pair_q.astype(np.uint64) << np.uint64(32)) | pair_t.astype(np.uint64)
            pos_s = np.searchsorted(skip_keys, pk64)
            in_sk = (pos_s < len(skip_keys)) & (skip_keys[np.minimum(pos_s, len(skip_keys) - 1)] == pk64)
            if np.any(in_sk):
                keep_sk = ~in_sk
                pair_q = pair_q[keep_sk]; pair_t = pair_t[keep_sk]
        pair_off = np.zeros(len(pair_q), dtype=np.int32)
        pair_len = q_aa_lens[pair_q].astype(np.int32) if len(pair_q) else np.empty(0, dtype=np.int32)
        t_accum["t_prefilter_s"] += time.perf_counter() - t1

    if len(pair_q) == 0 and not (preselected is None and k_cap > k_init and W > 0 and np.any(cand_t[:, k_init - 1] >= 0)):
        return None

    # Native stride-1 protein DP (3x fewer cells than stride-3; exact fp32 rescore above 480 nats!)
    t2 = time.perf_counter()
    cpu_arrs = {
        "q_offsets": s_offsets, "q_aa": q_aa_flat, "q_3di": q_3di_flat,
        "q_alpha": q_alpha_joint, "q_bias": q_bias, "q_3di_prof": q_3di_prof,
        "t_offsets": ha["t_offsets"], "t_aa": ha["t_aa"], "t_3di": ha["t_3di"],
        "t_rvq": ha["t_rvq"], "t_bias": ha["t_bias"],
    }
    def _score_p(pq, pt, po, pl, rev_t: bool):
        if use_gpu_blk:
            return fsw3_dual_score_batch_cuda(
                pq, pt, po, pl, q_gpu, t_gpu, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, rev_t, use_joint_channel,
                q_stride=1, cpu_arrays=cpu_arrs,
                go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0,
            )
        return fsw3_dual_score_batch_cpu(
            pq, pt, po, pl, s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_bias,
            ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"],
            models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, rev_t, use_joint_channel, q_stride=1,
            q_3di_prof_flat=q_3di_prof, go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0,
        )

    sc_evo, sc_jnt = _score_p(pair_q, pair_t, pair_off, pair_len, False)
    t_accum["n_dp_pairs"] += len(pair_q)

    q_tau = compute_tau_batch_cpu(s_offsets, q_aa_flat, True)
    cal_e, cal_j = models.cal_evo_blastp, models.cal_joint_blastp
    w3_cur = float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX))
    if fm is not None:
        lam_c_p, K_c_p, bonf = fm.corrob_cal(True)
    else:
        lam_c_p, K_c_p = 0.0, 0.0
        m_eff_cur = float(getattr(models, "m_eff_blastp", 2.0)) if use_joint_channel else 1.0
        bonf = max(1.0, min(2.0, m_eff_cur))
    if preselected is None and k_cap > k_init and W > 0:
        sat_w = np.nonzero(cand_t[:, k_init - 1] >= 0)[0]
        if len(sat_w) > 0:
            lt = cand_t[sat_w, k_init - 1].astype(np.int32); lq = win_q_idx[sat_w].astype(np.int32)
            all_k = (pair_q.astype(np.int64) << 32) | pair_t.astype(np.int64)
            qry_k = (lq.astype(np.int64) << 32) | lt.astype(np.int64)
            l_pos = np.searchsorted(all_k, qry_k)
            in_all = (l_pos < len(all_k)) & (all_k[np.minimum(l_pos, max(0, len(all_k) - 1))] == qry_k) if len(all_k) > 0 else np.zeros(len(qry_k), dtype=bool)
            lse = np.empty(len(qry_k), dtype=np.float32)
            lsj = np.empty(len(qry_k), dtype=np.float32)
            if np.any(in_all):
                lse[in_all] = sc_evo[l_pos[in_all]]
                lsj[in_all] = sc_jnt[l_pos[in_all]]
            if not np.all(in_all):
                miss = ~in_all
                mq = lq[miss]; mt_m = lt[miss]
                mo = np.zeros(len(mq), dtype=np.int32); ml = q_aa_lens[mq].astype(np.int32)
                mse, msj = _score_p(mq, mt_m, mo, ml, False)
                lse[miss] = mse; lsj[miss] = msj
            ltau = q_tau[lq]
            linv = 1.0 / np.sqrt(np.maximum(1.0, ltau))
            lae = compute_pair_areas_batch_numba(lq, lt, q_aa_lens, ha["t_offsets"], float(idx.total_aa), idx.n_targets, cal_e.K0, cal_e.h_entropy, True)
            lev = clamped_exp_evalue(bonf * cal_e.K0 * lae, (cal_e.lam0 * linv) * lse)
            if use_joint_channel:
                laj = compute_pair_areas_batch_numba(lq, lt, q_aa_lens, ha["t_offsets"], float(idx.total_aa), idx.n_targets, cal_j.K0, cal_j.h_entropy, True)
                lev = np.minimum(lev, clamped_exp_evalue(bonf * cal_j.K0 * laj, (cal_j.lam0 * linv) * lsj))
            need_ext = sat_w[lev <= min(evalue, 1e-3)]
            if len(need_ext) > 0:
                if stored_ids is not None:
                    rows = torch.as_tensor(need_ext, dtype=torch.long, device=stored_ids.device)
                    ext_t = stored_ids.index_select(0, rows).cpu().numpy()
                else:
                    ext_t, _ = _run_pref(win_q_idx[need_ext], win_q_off[need_ext], win_q_len[need_ext], k_cap)
                ext_new = ext_t[:, k_init:]
                em = ext_new >= 0; ew, _ = np.nonzero(em)
                if len(ew) > 0:
                    epq = win_q_idx[need_ext[ew]].astype(np.int32)
                    ept = ext_new[em].astype(np.int32)
                    if skip_keys is not None and len(skip_keys) > 0 and len(epq) > 0:
                        epk = (epq.astype(np.uint64) << np.uint64(32)) | ept.astype(np.uint64)
                        eps = np.searchsorted(skip_keys, epk)
                        esk = (eps < len(skip_keys)) & (skip_keys[np.minimum(eps, len(skip_keys) - 1)] == epk)
                        if np.any(esk):
                            epq = epq[~esk]; ept = ept[~esk]
                else:
                    epq = np.empty(0, dtype=np.int32); ept = np.empty(0, dtype=np.int32)
                if len(epq) > 0:
                    epo = np.zeros(len(epq), dtype=np.int32); epl = q_aa_lens[epq].astype(np.int32)
                    ese, esj = _score_p(epq, ept, epo, epl, False)
                    t_accum["n_dp_pairs"] += len(epq)
                    pair_q = np.concatenate([pair_q, epq]); pair_t = np.concatenate([pair_t, ept])
                    sc_evo = np.concatenate([sc_evo, ese]); sc_jnt = np.concatenate([sc_jnt, esj])
                    pk64 = (pair_q.astype(np.int64) << 32) | pair_t.astype(np.int64)
                    if use_gpu_blk and len(pk64) >= 65536:
                        ord_d = torch.argsort(torch.from_numpy(pk64).to(dev), stable=True).cpu().numpy()
                    else:
                        ord_d = np.argsort(pk64, kind="mergesort")
                    pk64 = pk64[ord_d]
                    keep = np.empty(len(pk64), dtype=bool); keep[0] = True
                    keep[1:] = pk64[1:] != pk64[:-1]
                    sel_k = ord_d[keep]
                    pair_q = pair_q[sel_k]; pair_t = pair_t[sel_k]; sc_evo = sc_evo[sel_k]; sc_jnt = sc_jnt[sel_k]
                    pair_off = np.zeros(len(pair_q), dtype=np.int32); pair_len = q_aa_lens[pair_q].astype(np.int32)
    del stored_ids
    t_accum["t_align_s"] += time.perf_counter() - t2
    if len(pair_q) == 0:
        return None

    t3 = time.perf_counter()
    tau_per_pair = q_tau[pair_q]
    inv_sq_tau = 1.0 / np.sqrt(np.maximum(1.0, tau_per_pair))
    p_areas_e = compute_pair_areas_batch_numba(pair_q, pair_t, q_aa_lens, ha["t_offsets"], float(idx.total_aa), idx.n_targets, cal_e.K0, cal_e.h_entropy, True)
    _LAM_E_UB = 2.41
    _LAM_J_UB = 1.00
    ev_nm_e = clamped_exp_evalue(bonf * cal_e.K0 * p_areas_e, (_LAM_E_UB * cal_e.lam0 * inv_sq_tau) * sc_evo)
    b_fold = np.zeros(len(pair_q), dtype=np.float64)
    p_areas_c = None
    if use_joint_channel:
        p_areas_j = compute_pair_areas_batch_numba(pair_q, pair_t, q_aa_lens, ha["t_offsets"], float(idx.total_aa), idx.n_targets, cal_j.K0, cal_j.h_entropy, True)
        ev_nm_j_loc = clamped_exp_evalue(bonf * cal_j.K0 * p_areas_j, (_LAM_J_UB * cal_j.lam0 * inv_sq_tau) * sc_jnt)
        if fm is not None:
            p_areas_c = p_areas_j if abs(K_c_p - cal_j.K0) <= 1e-12 * max(1.0, abs(cal_j.K0)) else compute_pair_areas_batch_numba(pair_q, pair_t, q_aa_lens, ha["t_offsets"], float(idx.total_aa), idx.n_targets, K_c_p, cal_j.h_entropy, True)
            x_nm_c = (_LAM_J_UB * lam_c_p * inv_sq_tau) * sc_jnt
            ev_ceil = clamped_exp_evalue(bonf * K_c_p * p_areas_c, harmonic_upper_bound(x_nm_c, fm.b_max))
            cand_b = np.nonzero(ev_ceil <= evalue)[0]
            if len(cand_b) > 0:
                w3_den = max(1e-6, float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX)))
                q_fconf = np.array([float(np.mean(np.square(q_alpha_pref[s_offsets[qi_m]:s_offsets[qi_m+1]] / w3_den))) if s_offsets[qi_m+1] > s_offsets[qi_m] else 0.0 for qi_m in range(Nq)], dtype=np.float32)
                b_fold[cand_b] = fm.compute_pair_b_nats_blastp(
                    pair_q[cand_b], pair_t[cand_b], pair_len[cand_b], ha["t_offsets"], q_pooled, blk,
                    q_fold_conf=q_fconf, c_cal=models.c_cal, sub_info=sub_info, device=dev,
                )
            ev_nm_c = clamped_exp_evalue(bonf * K_c_p * p_areas_c, harmonic_upper_bound(x_nm_c, b_fold))
            ev_nm_j = np.minimum(ev_nm_j_loc, ev_nm_c)
        else:
            ev_nm_j = ev_nm_j_loc
        if pass2_joint_only:
            ev_nm_e[:] = float(evalue) + 1.0
        ev_nm = np.minimum(ev_nm_e, ev_nm_j)
    else:
        p_areas_j = p_areas_e
        ev_nm_j = None
        ev_nm = ev_nm_e
    if use_layer2_comp:
        e_only_m = (ev_nm_e <= evalue) & ((ev_nm_j > evalue) if ev_nm_j is not None else True)
        e_only_i = np.nonzero(e_only_m)[0]
        del e_only_m
        if len(e_only_i) > 0:
            lam_ref_e0 = float(_mgf_root_20x20_exact(np.ascontiguousarray(models.aa_bg, dtype=np.float64), np.ascontiguousarray(models.aa_bg, dtype=np.float64), np.ascontiguousarray(BLOSUM62_NATS, dtype=np.float64)))
            den_e0 = np.maximum(1e-12, np.float64(cal_e.lam0) * inv_sq_tau[e_only_i] * sc_evo[e_only_i].astype(np.float64))
            lam_need_e0 = compute_evo_prescreen_lam_need(bonf * cal_e.K0 * p_areas_e[e_only_i], evalue, den_e0, lam_ref_e0)
            ck_e0 = prescreen_evo_mgf_survivors(
                pair_q[e_only_i], pair_t[e_only_i], pair_off[e_only_i], pair_len[e_only_i], lam_need_e0,
                s_offsets, q_aa_flat, ha["t_offsets"], ha["t_aa"], ha["t_rvq"],
                models.rvq_cb, BLOSUM62_NATS, models.aa_bg, True, t_3di_flat=ha["t_3di"],
            )
            drop_e0 = e_only_i[~ck_e0]
            if len(drop_e0) > 0:
                ev_nm_e[drop_e0] = float(evalue) + 1.0
                ev_nm[drop_e0] = ev_nm_j[drop_e0] if ev_nm_j is not None else ev_nm_e[drop_e0]
    nom_idx = np.nonzero(ev_nm <= evalue)[0].astype(np.int64)
    t_accum["n_nom_survivors"] += len(nom_idx)
    if len(nom_idx) == 0:
        t_accum["t_evalue_s"] += time.perf_counter() - t3
        return None

    # Exact monotone 2-stage cascade: Layer-2 compositional adjustment (lambda_final <= lam0)
    # first, dropping pairs with E_L2 > evalue before running Layer-3 reverse DP (delta_rev >= 0).
    s_pq = pair_q[nom_idx]; s_pt = pair_t[nom_idx]; s_po = pair_off[nom_idx]; s_pl = pair_len[nom_idx]
    if use_layer2_comp:
        s_inv = inv_sq_tau[nom_idx]
        e_need = np.nonzero(ev_nm_e[nom_idx] <= evalue)[0]
        j_need_pre = np.nonzero(ev_nm_j[nom_idx] <= evalue)[0] if use_joint_channel else np.empty(0, dtype=np.int64)
        lam_ya_ratio = np.full(len(nom_idx), 0.05, dtype=np.float32)
        gpu_j_pre = None
        if use_gpu_blk and use_joint_channel and len(e_need) >= 65536 and len(j_need_pre) >= 65536:
            # Exact concurrent 2-stream GPU overlap: j_need_pre is algebraically identical to j_need after keep1!
            from concurrent.futures import ThreadPoolExecutor
            st_j = torch.cuda.Stream(device=dev)
            def _run_j_stream():
                with torch.cuda.stream(st_j):
                    return solve_joint_product_mgf_ya_cuda(
                        s_pq[j_need_pre], s_pt[j_need_pre], s_po[j_need_pre], s_pl[j_need_pre],
                        s_offsets, ha["t_offsets"], q_gpu, t_gpu,
                        models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), idx.bg3, True, w_3di=w3_cur,
                    )
            with ThreadPoolExecutor(max_workers=1) as _ex:
                _fj = _ex.submit(_run_j_stream)
                gpu_e = solve_yu_altschul_batch_cuda(
                    s_pq[e_need], s_pt[e_need], s_po[e_need], s_pl[e_need],
                    q_gpu, t_gpu, models.rvq_cb, BLOSUM62_NATS, models.aa_bg, 1.0, True,
                )
                gpu_j_pre = _fj.result()
            if gpu_e is not None:
                lam_ya_ratio[e_need] = gpu_e
        elif len(e_need) > 0:
            gpu_e = solve_yu_altschul_batch_cuda(
                s_pq[e_need], s_pt[e_need], s_po[e_need], s_pl[e_need],
                q_gpu, t_gpu, models.rvq_cb, BLOSUM62_NATS, models.aa_bg, 1.0, True,
            ) if use_gpu_blk else None
            if gpu_e is not None:
                lam_ya_ratio[e_need] = gpu_e
            else:
                lam_ref_e = float(_mgf_root_20x20_exact(np.ascontiguousarray(models.aa_bg, dtype=np.float64), np.ascontiguousarray(models.aa_bg, dtype=np.float64), np.ascontiguousarray(BLOSUM62_NATS, dtype=np.float64)))
                en_idx = nom_idx[e_need]
                den = np.maximum(1e-12, np.float64(cal_e.lam0) * inv_sq_tau[en_idx] * sc_evo[en_idx].astype(np.float64))
                lam_need_e = compute_evo_prescreen_lam_need(
                    bonf * cal_e.K0 * p_areas_e[en_idx], evalue, den, lam_ref_e,
                )
                ck_mask = prescreen_evo_mgf_survivors(
                    s_pq[e_need], s_pt[e_need], s_po[e_need], s_pl[e_need], lam_need_e,
                    s_offsets, q_aa_flat, ha["t_offsets"], ha["t_aa"], ha["t_rvq"],
                    models.rvq_cb, BLOSUM62_NATS, models.aa_bg, True, t_3di_flat=ha["t_3di"],
                )
                e_full = e_need[ck_mask]
                if len(e_full) > 0:
                    lam_ya_ratio[e_full] = _stream.tiled(
                        solve_yu_altschul_batch_fast, _stream.hardware_bytes(t_gpu), 6, 2,
                        s_pq[e_full], s_pt[e_full], s_po[e_full], s_pl[e_full], s_offsets, q_aa_flat,
                        ha["t_offsets"], ha["t_aa"], ha["t_rvq"], models.rvq_cb,
                        BLOSUM62_NATS, models.aa_bg, 1.0, True, t_3di_flat=ha["t_3di"],
                    )
        ev_l2_e = clamped_exp_evalue(bonf * cal_e.K0 * p_areas_e[nom_idx], np.float64(cal_e.lam0) * s_inv * lam_ya_ratio.astype(np.float64) * sc_evo[nom_idx].astype(np.float64))
        if use_joint_channel:
            keep1 = np.nonzero((ev_l2_e <= evalue) | (ev_nm_j[nom_idx] <= evalue))[0]
            if len(keep1) == 0:
                t_accum["t_evalue_s"] += time.perf_counter() - t3
                return None
            nom_idx = nom_idx[keep1]; s_pq = s_pq[keep1]; s_pt = s_pt[keep1]; s_po = s_po[keep1]; s_pl = s_pl[keep1]
            lam_ya_ratio = lam_ya_ratio[keep1]; ev_l2_e = ev_l2_e[keep1]; s_inv = s_inv[keep1]
            lam_3d_ratio = np.ones(len(nom_idx), dtype=np.float32)
            j_need = np.nonzero(ev_nm_j[nom_idx] <= evalue)[0]
            if len(j_need) > 0:
                gpu_j = gpu_j_pre if (gpu_j_pre is not None and len(gpu_j_pre) == len(j_need)) else (solve_joint_product_mgf_ya_cuda(
                    s_pq[j_need], s_pt[j_need], s_po[j_need], s_pl[j_need],
                    s_offsets, ha["t_offsets"], q_gpu, t_gpu,
                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), idx.bg3, True, w_3di=w3_cur,
                ) if use_gpu_blk else None)
                if gpu_j is not None:
                    lam_3d_ratio[j_need] = gpu_j
                else:
                    lam_3d_ratio[j_need] = solve_joint_product_mgf_ya_fast(
                        s_pq[j_need], s_pt[j_need], s_po[j_need], s_pl[j_need], s_offsets, q_aa_flat, q_3di_flat,
                        q_alpha_joint, q_bias, ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_bias"],
                        BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), idx.bg3, True,
                        q_3di_prof_flat=q_3di_prof, t_rvq_flat=ha["t_rvq"], rvq_cb=models.rvq_cb, w_3di=w3_cur,
                        target_budget_bytes=_stream.hardware_bytes(t_gpu),
                    )
            ev_l2_j_loc = clamped_exp_evalue(bonf * cal_j.K0 * p_areas_j[nom_idx], np.float64(cal_j.lam0) * s_inv * lam_3d_ratio.astype(np.float64) * sc_jnt[nom_idx].astype(np.float64))
            if fm is not None and p_areas_c is not None:
                x_l2_c = np.float64(lam_c_p) * s_inv * lam_3d_ratio.astype(np.float64) * sc_jnt[nom_idx].astype(np.float64)
                ev_l2_c = clamped_exp_evalue(bonf * K_c_p * p_areas_c[nom_idx], harmonic_upper_bound(x_l2_c, b_fold[nom_idx]))
                ev_l2_j = np.minimum(ev_l2_j_loc, ev_l2_c)
            else:
                ev_l2_j = ev_l2_j_loc
            l2_keep = np.nonzero(np.minimum(ev_l2_e, ev_l2_j) <= evalue)[0]
        else:
            lam_3d_ratio = np.ones(len(nom_idx), dtype=np.float32)
            l2_keep = np.nonzero(ev_l2_e <= evalue)[0]
        if len(l2_keep) == 0:
            t_accum["t_evalue_s"] += time.perf_counter() - t3
            return None
        ev_l2_min = (np.minimum(ev_l2_e[l2_keep], ev_l2_j[l2_keep]) if use_joint_channel else ev_l2_e[l2_keep])
        nom_idx = nom_idx[l2_keep]
        s_pq = s_pq[l2_keep]; s_pt = s_pt[l2_keep]; s_po = s_po[l2_keep]; s_pl = s_pl[l2_keep]
        lam_ya_ratio = lam_ya_ratio[l2_keep]; lam_3d_ratio = lam_3d_ratio[l2_keep]
    else:
        ev_l2_min = None
        lam_ya_ratio = np.ones(len(nom_idx), dtype=np.float32)
        lam_3d_ratio = np.ones(len(nom_idx), dtype=np.float32)

    def _finish_l3(idx_sub):
        ni_s = nom_idx[idx_sub]
        re_s, rj_s = _score_p(s_pq[idx_sub], s_pt[idx_sub], s_po[idx_sub], s_pl[idx_sub], True)
        ev_s, bt_s, cj_s = score_survivors_batch_numba(
            ni_s, pair_q, pair_t, pair_len, ha["t_offsets"],
            sc_evo, sc_jnt, re_s, rj_s, tau_per_pair,
            lam_ya_ratio[idx_sub], lam_3d_ratio[idx_sub], p_areas_e, p_areas_j,
            cal_e.lam0, cal_e.K0, cal_e.h_entropy, cal_e.lam_rev, cal_e.K_rev,
            cal_j.lam0, cal_j.K0, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev,
            use_joint_channel, True, bonf,
        )
        if use_joint_channel and fm is not None and p_areas_c is not None:
            ev_s, bt_s, cj_s = merge_corroborated_channel(
                ev_s, bt_s, cj_s, ni_s, pair_len, ha["t_offsets"], pair_t,
                sc_jnt, rj_s, tau_per_pair, lam_3d_ratio[idx_sub], b_fold[ni_s], p_areas_c[ni_s],
                lam_c_p, K_c_p, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev, bonf, True, edge_corrected_area,
            )
        return ev_s, bt_s, cj_s

    # Exact monotone branch-and-bound top-K Layer-3 wave pruning (ev_final >= ev_l2_min always -> 100% bit-exact!).
    # Note: ONLY active on single-block indexes (on multi-block, global top-K merge happens across blocks!).
    if (
        use_layer3_rev
        and ev_l2_min is not None
        and len(idx.blocks) == 1
        and max_target_seqs > 0
        and len(nom_idx) >= max_target_seqs + 16384
    ):
        q_cnt = np.bincount(s_pq, minlength=Nq)
        if int(q_cnt.max()) > max_target_seqs:
            # Rank each query's survivors by ev_l2_min ascending (Wave 1 = top-K per query!)
            ord_l2 = np.lexsort((ev_l2_min, s_pq))
            q_s = s_pq[ord_l2]
            starts_q = np.empty(Nq + 1, dtype=np.int64)
            starts_q[0] = 0
            np.cumsum(q_cnt, out=starts_q[1:])
            rk_in_q = np.arange(len(ord_l2), dtype=np.int64) - starts_q[q_s]
            m_w1 = rk_in_q < max_target_seqs
            if not np.all(m_w1):
                w1_idx = ord_l2[m_w1]
                w2_cand = ord_l2[~m_w1]
                ev_w1, bt_w1, cj_w1 = _finish_l3(w1_idx)
                # Compute exact K-th final E-value cap per query from Wave 1 (only for queries with >= K passing hits!)
                e_cap_q = np.full(Nq, float(evalue), dtype=np.float64)
                p1_m = ev_w1 <= evalue
                if np.any(p1_m):
                    p1_q = s_pq[w1_idx[p1_m]]
                    p1_e = ev_w1[p1_m]
                    p1_cnt = np.bincount(p1_q, minlength=Nq)
                    full_q = p1_cnt >= max_target_seqs
                    if np.any(full_q):
                        # Since every query in Wave 1 has <= max_target_seqs items, full_q means ALL K items passed!
                        # The K-th final E-value for each full_q is simply the max(p1_e) for that query!
                        q_max_e = np.full(Nq, -1.0, dtype=np.float64)
                        np.maximum.at(q_max_e, p1_q, p1_e)
                        e_cap_q = np.where(full_q, q_max_e, e_cap_q)
                # Wave 2: ONLY evaluate tail pairs whose exact lower bound ev_l2_min <= e_cap_q[q] (non-strict <= preserves exact ties!)
                w2_keep = w2_cand[ev_l2_min[w2_cand] <= e_cap_q[s_pq[w2_cand]]]
                if len(w2_keep) > 0:
                    ev_w2, bt_w2, cj_w2 = _finish_l3(w2_keep)
                    keep_sub = np.concatenate([w1_idx, w2_keep])
                    nom_idx = nom_idx[keep_sub]
                    ev_arr = np.concatenate([ev_w1, ev_w2])
                    bits_arr = np.concatenate([bt_w1, bt_w2])
                    chj_arr = np.concatenate([cj_w1, cj_w2])
                else:
                    nom_idx = nom_idx[w1_idx]
                    ev_arr, bits_arr, chj_arr = ev_w1, bt_w1, cj_w1
                _did_bnb = True
            else:
                _did_bnb = False
        else:
            _did_bnb = False
    else:
        _did_bnb = False

    if not _did_bnb:
        if use_layer3_rev:
            rev_evo_s, rev_jnt_s = _score_p(s_pq, s_pt, s_po, s_pl, True)
        else:
            rev_evo_s = np.zeros(len(nom_idx), dtype=np.float32)
            rev_jnt_s = np.zeros(len(nom_idx), dtype=np.float32)

        ev_arr, bits_arr, chj_arr = score_survivors_batch_numba(
            nom_idx, pair_q, pair_t, pair_len, ha["t_offsets"],
            sc_evo, sc_jnt, rev_evo_s, rev_jnt_s, tau_per_pair,
            lam_ya_ratio, lam_3d_ratio, p_areas_e, p_areas_j,
            cal_e.lam0, cal_e.K0, cal_e.h_entropy, cal_e.lam_rev, cal_e.K_rev,
            cal_j.lam0, cal_j.K0, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev,
            use_joint_channel, True, bonf,
        )
        if use_joint_channel and fm is not None and p_areas_c is not None:
            ev_arr, bits_arr, chj_arr = merge_corroborated_channel(
                ev_arr, bits_arr, chj_arr, nom_idx, pair_len, ha["t_offsets"], pair_t,
                sc_jnt, rev_jnt_s, tau_per_pair, lam_3d_ratio, b_fold[nom_idx], p_areas_c[nom_idx],
                lam_c_p, K_c_p, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev, bonf, True, edge_corrected_area,
            )

    pass_i = np.nonzero(ev_arr <= evalue)[0]
    if len(pass_i) == 0:
        t_accum["t_evalue_s"] += time.perf_counter() - t3
        return None

    selected = _compact.rank_hits(nom_idx, pass_i, pair_q, ev_arr, bits_arr, max_target_seqs, 0)
    if len(selected) == 0:
        t_accum["t_evalue_s"] += time.perf_counter() - t3
        return None

    fk = nom_idx[selected]
    fpq = pair_q[fk]; fpt = pair_t[fk]; fpo = pair_off[fk]; fpl = pair_len[fk]
    f_ev = ev_arr[selected]; f_bits = bits_arr[selected]
    f_chj = chj_arr[selected].astype(bool)
    tb_all = np.zeros((len(fk), 9), dtype=np.int32)
    for is_j in (False, True):
        m = f_chj if is_j else (~f_chj)
        if not m.any():
            continue
        tb_go, tb_ge = (CALIBRATED_GO_J, CALIBRATED_GE_J) if is_j else (CALIBRATED_GO, CALIBRATED_GE)
        if use_gpu_blk and _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback"):
            tb_all[m] = fsw3_traceback_batch_cuda(
                fpq[m], fpt[m], fpo[m], fpl[m], q_gpu, t_gpu, ha["t_offsets"],
                models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                tb_go, tb_ge, 500.0, -500.0, is_j, q_stride=1,
            )
        else:
            qa_use = q_alpha_joint if is_j else q_alpha_zero
            tb_all[m] = fsw3_traceback_batch_fast(
                fpq[m], fpt[m], fpo[m], fpl[m], s_offsets, q_aa_flat, q_3di_flat, qa_use, q_bias,
                ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"],
                models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                tb_go, tb_ge, 500.0, -500.0, q_stride=1,
                q_3di_prof_flat=q_3di_prof,
            )
    valid = tb_all[:, 4] > 0
    if not np.all(valid):
        fpq = fpq[valid]; fpt = fpt[valid]; f_ev = f_ev[valid]; f_bits = f_bits[valid]; tb_all = tb_all[valid]
    if len(fpq) == 0:
        t_accum["t_evalue_s"] += time.perf_counter() - t3
        return None
    f_sl = (ha["t_offsets"][fpt + 1] - ha["t_offsets"][fpt]).astype(np.int32)
    t_accum["t_evalue_s"] += time.perf_counter() - t3
    return (fpq, fpt, f_ev, f_bits, tb_all, f_sl, blk.names)


def blastp(
    query_fasta: str | Path,
    target_index: str | Path | ParallaxIndex,
    out_tsv: str | Path | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    models: ParallaxModels | None = None,
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    outfmt: str | list[str] | tuple[str, ...] | None = None,
    chunk_aa: int = DEFAULT_CHUNK_NT // 3,
    use_joint_channel: bool = True,
    use_dense_prefilter: bool = True,
    use_layer2_comp: bool = True,
    use_layer3_rev: bool = True,
    num_iterations: int = 2,
    return_hits: bool = True,
    quiet: bool = False,
    return_stats: bool = False,
):
    """Streaming, block-sharded protein-to-protein PARALLAX blastp using native stride-1 DP/TB."""
    if isinstance(num_iterations, bool) or not isinstance(num_iterations, (int, np.integer)) or int(num_iterations) not in (1, 2):
        raise ValueError(f"num_iterations must be 1 or 2 (got {num_iterations!r})")
    t0 = time.perf_counter()
    own_model = models is None
    if own_model:
        models = ParallaxModels(model_dir=model_dir, device=device, quiet=quiet)
    idx = target_index if isinstance(target_index, ParallaxIndex) else ParallaxIndex(target_index)
    idx.check_model_compatibility(models)
    cols = parse_outfmt(outfmt)

    use_gpu = models.device.startswith("cuda") and torch.cuda.is_available() and (_CUDA_LIB is not None)
    dev = torch.device(models.device if use_gpu else "cpu")
    cal_e, cal_j = models.cal_evo_blastp, models.cal_joint_blastp

    out_fh = None; close_out = False
    if out_tsv is not None:
        out_fh, close_out = _open_text_out(out_tsv)

    keep_lines_in_mem = bool(return_hits) or (out_tsv is None)
    out_lines: list[str] = []
    n_hits_written = 0; n_queries_total = 0
    t_accum = {"t_encode_s": 0.0, "t_prefilter_s": 0.0, "t_align_s": 0.0, "t_evalue_s": 0.0, "n_dp_pairs": 0, "n_nom_survivors": 0}

    try:
        for recs, exhausted in _sequence_chunks(query_fasta, chunk_aa):
            Nq = len(recs); n_queries_total += Nq
            q_names = [nm for nm, _ in recs]
            aa_list = [protein_to_aa_idx(seq) for _, seq in recs]
            q_aa_lens = np.array([len(a) for a in aa_list], dtype=np.int32)

            te0 = time.perf_counter()
            want_pool = bool(use_dense_prefilter and use_joint_channel)
            sub_spans_bp, n_sub_bp, sq_i, sq_0, sq_1 = build_blastp_subwindow_spans(q_aa_lens) if (want_pool and getattr(models, "fold_manifold", None) is not None) else (None, 0, None, None, None)
            if use_joint_channel:
                s3_t1, _, cf_l, _, pool_ret, prof_l = models.runner.encode_aa_list(
                    aa_list, need_pssm=False, need_pooled=want_pool, sub_spans=sub_spans_bp, n_sub_out=n_sub_bp, need_3di_prof=True, need_top2_conf=True,
                )
            else:
                s3_t1, _, cf_l, _, pool_ret = models.runner.encode_aa_list(aa_list, need_pssm=False, need_pooled=want_pool, need_top2_conf=False)
                prof_l = None
            sub_info_bp = None
            if isinstance(pool_ret, tuple):
                q_pooled, sub_p_arr, _ = pool_ret
                if n_sub_bp > 0 and sub_p_arr is not None and len(sub_p_arr) == n_sub_bp:
                    sub_cf_arr = np.array([
                        float(cf_l[int(sq_i[wi_s])][int(sq_0[wi_s]):int(sq_1[wi_s])].mean()) if int(sq_1[wi_s]) > int(sq_0[wi_s]) else 0.0
                        for wi_s in range(n_sub_bp)
                    ], dtype=np.float32)
                    sub_info_bp = {
                        "sub_pooled": sub_p_arr,
                        "sub_q_idx": sq_i,
                        "sub_lens": (sq_1 - sq_0).astype(np.int32),
                        "sub_conf": sub_cf_arr,
                    }
            else:
                q_pooled = pool_ret
            if own_model and exhausted:
                models.runner = None
            s_offsets = np.zeros(Nq + 1, dtype=np.int64)
            if Nq > 0:
                np.cumsum(q_aa_lens, out=s_offsets[1:])
            q_aa_flat = np.concatenate(aa_list) if Nq else np.empty(0, dtype=np.uint8)
            q_3di_flat = np.concatenate(s3_t1) if Nq else np.empty(0, dtype=np.uint8)
            q_3di_prof = np.ascontiguousarray(np.concatenate(prof_l, axis=0), dtype=np.int8) if (prof_l is not None and len(q_aa_flat) > 0) else None
            q_conf_flat = np.concatenate(cf_l) if (use_joint_channel and Nq and len(q_aa_flat) > 0) else np.zeros(len(q_aa_flat), dtype=np.float32)
            _w3_bp = float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX))
            _cc_bp = max(0.1, float(getattr(models, "c_cal", 0.6826)))
            q_alpha_joint = (
                (((_w3_bp / _cc_bp) * np.sqrt(np.clip(q_conf_flat, 0.0, 1.0))).astype(np.float32) if getattr(idx, "t_conf_packed", False) else np.full(len(q_aa_flat), _w3_bp, dtype=np.float32))
                if use_joint_channel else np.zeros(len(q_aa_flat), dtype=np.float32)
            )
            q_alpha_pref = (
                (_w3_bp * np.sqrt(np.clip(q_conf_flat, 0.0, 1.0))).astype(np.float32)
                if use_joint_channel else np.zeros(len(q_aa_flat), dtype=np.float32)
            )
            q_alpha_zero = np.zeros_like(q_alpha_joint)
            q_bias = compute_3di_comp_bias_cpu(s_offsets, q_aa_flat, q_3di_flat, MAT3DI_NATS, q_stride=1, q_3di_prof_flat=q_3di_prof)
            t_accum["t_encode_s"] += time.perf_counter() - te0


            q_gpu = None
            if use_gpu and len(q_aa_flat) > 0:
                torch.cuda.set_device(dev.index if dev.index is not None else torch.cuda.current_device())
                q_gpu = {
                    "s_offsets": torch.from_numpy(s_offsets).to(dev),
                    "q_aa": torch.from_numpy(q_aa_flat).to(dev),
                    "q_3di": torch.from_numpy(q_3di_flat).to(dev),
                    "q_alpha": torch.from_numpy(q_alpha_joint).to(dev),
                    "q_alpha_pref": torch.from_numpy(q_alpha_pref).to(dev),
                    "q_bias": torch.from_numpy(q_bias).to(dev),
                }
                if q_3di_prof is not None:
                    q_gpu["q_3di_prof"] = torch.from_numpy(q_3di_prof).to(dev)

            from ._iterative import (
                MAX_PROFILE_SEEDS,
                build_blastp_round_profiles_columnar,
                default_inclusion_evalue,
                get_block_digests,
                seq_digests_for_arrays,
            )

            n_iters = int(num_iterations)
            inc_ev_eff = default_inclusion_evalue(idx.total_aa, idx.n_targets)
            # Strict -e / -k invariance: when n_iters > 1, Pass 1 retains internal candidates at
            # e_work = max(evalue, inc_ev_eff) and k_work = max(max_target_seqs, 500) so seed selection,
            # profiles, floors, and every shared hit's E-value are 100% independent of -e and -k!
            e_work = max(float(evalue), 1e-3, float(inc_ev_eff)) if (n_iters > 1 and use_joint_channel and q_3di_prof is not None) else float(evalue)
            k_work = max(int(max_target_seqs), 500) if (n_iters > 1 and use_joint_channel and q_3di_prof is not None) else int(max_target_seqs)
            multi_block = len(idx.blocks) > 1
            all_nm_full = tuple(b.names for b in idx.blocks)
            dense_cache_p1: dict[int, tuple[np.ndarray, np.ndarray]] = {}

            def _exec_bp_pass(
                p_names, p_lens, p_off, p_aa, p_3di, p_al_j, p_al_p, p_al_z, p_bias,
                p_pooled, p_gpu, p_prof, p_sub_info, prev_by_bi=None, dense_by_bi=None, save_dense: bool = False, pass2_joint_only: bool = False, skip_by_bi=None,
            ):
                p_parts = []
                if not multi_block:
                    p_prev = None
                    if prev_by_bi is not None and prev_by_bi.get(0):
                        p_prev = (
                            np.array([x[0] for x in prev_by_bi[0]], dtype=np.int32),
                            np.array([x[1] for x in prev_by_bi[0]], dtype=np.int32),
                        )
                    d_out = [] if save_dense else None
                    bh = _blastp_chunk_against_block(
                        p_names, p_lens, p_off, p_aa, p_3di, p_al_j, p_al_p, p_al_z, p_bias,
                        p_pooled, idx.blocks[0], idx, models, e_work, k_work,
                        use_joint_channel, use_dense_prefilter, use_layer2_comp, use_layer3_rev, p_gpu, use_gpu, t_accum,
                        q_3di_prof=p_prof, sub_info=p_sub_info,
                        prev_survivors=p_prev,
                        cached_dense=(dense_by_bi.get(0) if dense_by_bi is not None else None),
                        dense_out_cache=d_out,
                        pass2_joint_only=pass2_joint_only,
                        skip_keys=(skip_by_bi.get(0) if skip_by_bi is not None else None),
                    )
                    if save_dense and d_out:
                        dense_cache_p1[0] = d_out[0]
                    if bh is not None:
                        p_parts.append((0, bh))
                else:
                    t_mp0 = time.perf_counter()
                    win_q_idx = np.nonzero(p_lens >= 3)[0].astype(np.int32)
                    W_bp = len(win_q_idx)
                    win_q_off = np.zeros(W_bp, dtype=np.int32)
                    win_q_len = p_lens[win_q_idx].astype(np.int32)
                    k_sp_init = min(idx.n_targets, SPARSE_TOP_K)
                    k_sp_g = min(idx.n_targets, max(SPARSE_TOP_K, k_work))
                    k_dn_g = min(idx.n_targets, max(SPARSE_TOP_K, min(256, k_work // 2)))
                    _blk_offs_bp = []
                    _acc_bp = 0
                    for _b0 in idx.blocks:
                        _blk_offs_bp.append(_acc_bp); _acc_bp += int(_b0.n_targets)
                    sp_ids_l, sp_sc_l = [], []
                    dn_ids_l, dn_sc_l = [], []
                    sw_ids_l, sw_sc_l = [], []
                    vf = np.nonzero(np.linalg.norm(p_pooled, axis=1) > 1e-6)[0] if (dense_by_bi is None and use_dense_prefilter and use_joint_channel and p_pooled is not None and len(p_pooled) > 0) else np.empty(0, dtype=np.int64)
                    has_sw = bool(dense_by_bi is None and use_dense_prefilter and use_joint_channel and getattr(models, "fold_manifold", None) is not None and p_sub_info is not None and len(p_sub_info.get("sub_pooled", ())) > 0)
                    if has_sw:
                        sub_q_arr = p_sub_info["sub_q_idx"].astype(np.int32)
                        _, inv_q, sw_counts = np.unique(sub_q_arr, return_inverse=True, return_counts=True)
                        k_per_q = np.minimum(idx.n_targets, np.maximum(8, np.minimum(SPARSE_TOP_K, (2 * SPARSE_TOP_K) // np.maximum(1, sw_counts))))
                        k_per_sub = k_per_q[inv_q]
                        k_sw_max = int(k_per_sub.max()) if len(k_per_sub) else 0
                    else:
                        sub_q_arr = None; k_per_sub = None; k_sw_max = 0
                    p_gpu_pref = {**p_gpu, "q_alpha": p_gpu["q_alpha_pref"]} if (p_gpu is not None and "q_alpha_pref" in p_gpu) else p_gpu
                    _sp_g = choose_block_seed_params(idx.total_aa)
                    _max_df_g = _sp_g[4]
                    _ban_g = idx.get_global_seed_ban_masks(dev if use_gpu else None)
                    for blk in idx.blocks:
                        ha_b = blk._target_views()
                        t_gpu_b = blk.get_gpu_dp(dev) if use_gpu else None
                        ugb = use_gpu and (t_gpu_b is not None) and (p_gpu is not None)
                        csr_g_b = blk.get_gpu_csr(dev, seed_params=_sp_g, ban_masks=_ban_g) if ugb else None
                        csr_b = csr_g_b if csr_g_b is not None else blk.get_transient_csr(seed_params=_sp_g, ban_masks=_ban_g)
                        if W_bp > 0 and blk.n_targets > 0:
                            if csr_g_b is not None:
                                ct_b, cs_b = prefilter_unified_cuda(
                                    win_q_idx, win_q_off, win_q_len, p_gpu_pref, t_gpu_b, csr_g_b,
                                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                                    blk.n_targets, min(blk.n_targets, k_sp_g), _max_df_g, MIN_UNGAPPED_SCORE,
                                    (not pass2_joint_only), use_joint_channel, csr_b["w_m11"], csr_b["n_m11_keys"], csr_b["w_3di"], csr_b["n_3di_keys"], 1,
                                )
                            else:
                                ct_b, cs_b = prefilter_unified_fast(
                                    win_q_idx, win_q_off, win_q_len, p_off, p_aa, p_3di,
                                    p_al_p if use_joint_channel else p_al_z, p_bias,
                                    ha_b["t_offsets"], ha_b["t_aa"], ha_b["t_3di"], ha_b["t_bias"],
                                    BLOSUM62_NATS, MAT3DI_NATS, AA_TO_M11,
                                    csr_b["m6_ind"], csr_b["m6_t"], csr_b["m6_p"], csr_b["m6s_ind"], csr_b["m6s_t"], csr_b["m6s_p"],
                                    csr_b["m6a_ind"], csr_b["m6a_t"], csr_b["m6a_p"], csr_b["m6b_ind"], csr_b["m6b_t"], csr_b["m6b_p"],
                                    csr_b["d5_ind"], csr_b["d5_t"], csr_b["d5_p"], csr_b["d5s_ind"], csr_b["d5s_t"], csr_b["d5s_p"],
                                    blk.n_targets, min(blk.n_targets, k_sp_g), _max_df_g, MIN_UNGAPPED_SCORE,
                                    (not pass2_joint_only), use_joint_channel, csr_b["w_m11"], csr_b["n_m11_keys"], csr_b["w_3di"], csr_b["n_3di_keys"], 1,
                                )
                            sp_ids_l.append(ct_b); sp_sc_l.append(cs_b)
                        _fm_raw = getattr(models, "fold_manifold", None)
                        fm_b = _fm_raw if (use_joint_channel and use_dense_prefilter and _fm_raw is not None and _fm_raw.supports_block(blk)) else None
                        if len(vf) > 0 and blk.n_targets > 0:
                            if fm_b is not None:
                                di_b, ds_b = fm_b.dense_topk_blastp(p_pooled[vf], blk, min(blk.n_targets, k_dn_g), device=dev, return_scores=True)
                            else:
                                q_sub = p_pooled[vf] - blk.t_emb_mean[None, :]
                                q_sub /= np.maximum(1e-8, np.linalg.norm(q_sub, axis=1, keepdims=True))
                                di_b, ds_b = blk.dense_topk(q_sub, min(blk.n_targets, k_dn_g), device=dev, return_scores=True)
                            dn_ids_l.append(di_b); dn_sc_l.append(ds_b)
                        if has_sw and fm_b is not None and k_sw_max > 0 and blk.n_targets > 0:
                            si_b, ss_b = fm_b.dense_topk_blastp(p_sub_info["sub_pooled"], blk, min(blk.n_targets, k_sw_max), device=dev, return_scores=True)
                            sw_ids_l.append(si_b); sw_sc_l.append(ss_b)
                        blk.release_transient()
                    g_sp_b, g_sp_t = _merge_multiblock_topk(sp_ids_l, sp_sc_l, k_sp_g, blk_offsets=_blk_offs_bp) if sp_ids_l else (np.empty((0, 0), dtype=np.int32), np.empty((0, 0), dtype=np.int32))
                    g_dn_b, g_dn_t = _merge_multiblock_topk(dn_ids_l, dn_sc_l, k_dn_g, blk_offsets=_blk_offs_bp) if dn_ids_l else (np.empty((0, 0), dtype=np.int32), np.empty((0, 0), dtype=np.int32))
                    g_sw_b, g_sw_t = _merge_multiblock_topk(sw_ids_l, sw_sc_l, k_sw_max, blk_offsets=_blk_offs_bp) if sw_ids_l else (np.empty((0, 0), dtype=np.int32), np.empty((0, 0), dtype=np.int32))
                    if g_sp_t.size > 0 and g_sp_t.shape[1] > k_sp_init and np.any(g_sp_t[:, k_sp_init - 1] >= 0):
                        _q_tau_g = compute_tau_batch_cpu(p_off, p_aa, True)
                        _ce_p, _cj_p = models.cal_evo_blastp, models.cal_joint_blastp
                        _fm_p = getattr(models, "fold_manifold", None)
                        _hfm_p = bool(use_joint_channel and use_dense_prefilter and _fm_p is not None and all(_fm_p.supports_block(_b0) for _b0 in idx.blocks))
                        _bonf_p = _fm_p.corrob_cal(True)[2] if _hfm_p else max(1.0, min(2.0, float(getattr(models, "m_eff_blastp", 2.0)) if use_joint_channel else 1.0))
                        _ext_thr_p = min(e_work, 1e-3)
                        def _eval_sat_bp(sat_w, sat_b, sat_t):
                            out_n = np.zeros(len(sat_w), dtype=bool)
                            for _bi in np.unique(sat_b):
                                _bi_i = int(_bi)
                                if _bi_i < 0: continue
                                _sel = np.nonzero(sat_b == _bi_i)[0]
                                _w_s = sat_w[_sel]; _t_s = sat_t[_sel].astype(np.int32)
                                _q_s = win_q_idx[_w_s].astype(np.int32)
                                _o_s = np.zeros(len(_q_s), dtype=np.int32)
                                _l_s = p_lens[_q_s].astype(np.int32)
                                _blk_s = idx.blocks[_bi_i]
                                _ha_s = _blk_s._target_views()
                                _tg_s = _blk_s.get_gpu_dp(dev) if use_gpu else None
                                if use_gpu and (_tg_s is not None) and (p_gpu is not None):
                                    _se_s, _sj_s = fsw3_dual_score_batch_cuda(
                                        _q_s, _t_s, _o_s, _l_s, p_gpu, _tg_s, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                                        CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, use_joint_channel,
                                        go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0, q_stride=1,
                                    )
                                else:
                                    _se_s, _sj_s = fsw3_dual_score_batch_cpu(
                                        _q_s, _t_s, _o_s, _l_s, p_off, p_aa, p_3di,
                                        p_al_j if use_joint_channel else p_al_z, p_bias,
                                        _ha_s["t_offsets"], _ha_s["t_aa"], _ha_s["t_3di"], _ha_s["t_rvq"], _ha_s["t_bias"],
                                        models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                                        CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, use_joint_channel,
                                        q_stride=1, q_3di_prof_flat=p_prof, go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0,
                                    )
                                _inv_s = 1.0 / np.sqrt(np.maximum(1.0, _q_tau_g[_q_s]))
                                _ae_s = compute_pair_areas_batch_numba(_q_s, _t_s, p_lens, _ha_s["t_offsets"], float(idx.total_aa), idx.n_targets, _ce_p.K0, _ce_p.h_entropy, True)
                                _ev_s = clamped_exp_evalue(_bonf_p * _ce_p.K0 * _ae_s, (_ce_p.lam0 * _inv_s) * _se_s)
                                if use_joint_channel:
                                    _aj_s = compute_pair_areas_batch_numba(_q_s, _t_s, p_lens, _ha_s["t_offsets"], float(idx.total_aa), idx.n_targets, _cj_p.K0, _cj_p.h_entropy, True)
                                    _ev_s = np.minimum(_ev_s, clamped_exp_evalue(_bonf_p * _cj_p.K0 * _aj_s, (_cj_p.lam0 * _inv_s) * _sj_s))
                                out_n[_sel] = _ev_s <= _ext_thr_p
                                _blk_s.release_transient()
                            return out_n
                        g_sp_b, g_sp_t = _apply_multiblock_adaptive_extension(g_sp_b, g_sp_t, k_sp_init, _eval_sat_bp)
                    t_accum["t_prefilter_s"] += time.perf_counter() - t_mp0
                    for bi, blk in enumerate(idx.blocks):
                        pq_l, pt_l = [], []
                        dn_q_b, dn_t_b = [], []
                        if g_sp_b.size > 0:
                            m_sp = (g_sp_b == bi) & (g_sp_t >= 0)
                            if m_sp.any():
                                wi_s, _ = np.nonzero(m_sp)
                                pq_l.append(win_q_idx[wi_s].astype(np.int32)); pt_l.append(g_sp_t[m_sp].astype(np.int32))
                        if dense_by_bi is not None:
                            cd_b = dense_by_bi.get(bi)
                            if cd_b is not None and len(cd_b[0]) > 0:
                                pq_l.append(cd_b[0]); pt_l.append(cd_b[1])
                        else:
                            if g_dn_b.size > 0:
                                m_dn = (g_dn_b == bi) & (g_dn_t >= 0)
                                if m_dn.any():
                                    wi_d, _ = np.nonzero(m_dn)
                                    dq_v = vf[wi_d].astype(np.int32); dt_v = g_dn_t[m_dn].astype(np.int32)
                                    pq_l.append(dq_v); pt_l.append(dt_v)
                                    if save_dense:
                                        dn_q_b.append(dq_v); dn_t_b.append(dt_v)
                            if g_sw_b.size > 0:
                                col_idx = np.arange(g_sw_b.shape[1], dtype=np.int32)[None, :]
                                m_sw = (g_sw_b == bi) & (g_sw_t >= 0) & (col_idx < k_per_sub[:, None])
                                if m_sw.any():
                                    wi_w, _ = np.nonzero(m_sw)
                                    sq_v = sub_q_arr[wi_w].astype(np.int32); st_v = g_sw_t[m_sw].astype(np.int32)
                                    pq_l.append(sq_v); pt_l.append(st_v)
                                    if save_dense:
                                        dn_q_b.append(sq_v); dn_t_b.append(st_v)
                            if save_dense and dn_q_b:
                                dense_cache_p1[bi] = (np.concatenate(dn_q_b), np.concatenate(dn_t_b))
                        if prev_by_bi is not None and prev_by_bi.get(bi):
                            pq_l.append(np.array([x[0] for x in prev_by_bi[bi]], dtype=np.int32))
                            pt_l.append(np.array([x[1] for x in prev_by_bi[bi]], dtype=np.int32))
                        if not pq_l:
                            continue
                        pq_b = np.concatenate(pq_l); pt_b = np.concatenate(pt_l)
                        ord_d = np.lexsort((pt_b, pq_b))
                        pq_b = pq_b[ord_d]; pt_b = pt_b[ord_d]
                        keep = np.empty(len(pq_b), dtype=bool); keep[0] = True
                        keep[1:] = (pq_b[1:] != pq_b[:-1]) | (pt_b[1:] != pt_b[:-1])
                        bh = _blastp_chunk_against_block(
                            p_names, p_lens, p_off, p_aa, p_3di, p_al_j, p_al_p, p_al_z, p_bias,
                            p_pooled, blk, idx, models, e_work, k_work,
                            use_joint_channel, use_dense_prefilter, use_layer2_comp, use_layer3_rev, p_gpu, use_gpu, t_accum,
                            q_3di_prof=p_prof, sub_info=p_sub_info,
                            preselected=(pq_b[keep], pt_b[keep]),
                            pass2_joint_only=pass2_joint_only,
                            skip_keys=(skip_by_bi.get(bi) if skip_by_bi is not None else None),
                        )
                        if bh is not None:
                            p_parts.append((bi, bh))
                        blk.release_transient()
                if not p_parts:
                    return None
                if len(p_parts) == 1:
                    bi0, (fpq_r, fpt_r, fev_r, fbs_r, tb_r, fsl_r, nm0) = p_parts[0]
                    bid_r = np.full(len(fpq_r), bi0, dtype=np.int32)
                    return fpq_r, bid_r, fpt_r, fev_r, fbs_r, tb_r, fsl_r, all_nm_full
                fpq_m = np.concatenate([p[1][0] for p in p_parts])
                fpt_m = np.concatenate([p[1][1] for p in p_parts])
                fev_m = np.concatenate([p[1][2] for p in p_parts])
                fbs_m = np.concatenate([p[1][3] for p in p_parts])
                tb_m = np.concatenate([p[1][4] for p in p_parts], axis=0)
                fsl_m = np.concatenate([p[1][5] for p in p_parts])
                bid_m = np.concatenate([np.full(len(p[1][0]), p[0], dtype=np.int32) for p in p_parts])
                snm_m = np.array([all_nm_full[int(b_i)][int(t_i)] for b_i, t_i in zip(bid_m.tolist(), fpt_m.tolist())], dtype=object)
                ord_m = np.lexsort((snm_m, -fbs_m, fev_m, fpq_m))
                keep_m = ord_m[_compact._within(fpq_m[ord_m], k_work)]
                return fpq_m[keep_m], bid_m[keep_m], fpt_m[keep_m], fev_m[keep_m], fbs_m[keep_m], tb_m[keep_m], fsl_m[keep_m], all_nm_full

            pass1_res = _exec_bp_pass(
                q_names, q_aa_lens, s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias,
                q_pooled, q_gpu, q_3di_prof, sub_info_bp, save_dense=(n_iters > 1),
            )
            if pass1_res is not None:
                fpq, b_ids_arr, fpt, f_ev, f_bits, tb_all, f_sl, all_names = pass1_res
                if n_iters > 1 and use_joint_channel and q_3di_prof is not None and len(fpq) > 0:
                    blk_digs = [get_block_digests(b) for b in idx.blocks]
                    q_digs_u64 = seq_digests_for_arrays(s_offsets, q_aa_flat)
                    r1_fpq, r1_bid, r1_fpt, r1_ev, r1_bs, r1_tb, r1_sl = (
                        fpq.copy(), b_ids_arr.copy(), fpt.copy(), f_ev.copy(), f_bits.copy(), tb_all.copy(), f_sl.copy()
                    )
                    cur_fpq, cur_bid, cur_fpt, cur_ev, cur_bs, cur_tb, cur_sl = (
                        fpq, b_ids_arr, fpt, f_ev, f_bits, tb_all, f_sl
                    )
                    seed_guar_by_q: list[dict[tuple[int, int], float]] = [{} for _ in range(Nq)]
                    q_3di_cur = q_3di_flat.copy()
                    q_prof_cur = q_3di_prof.copy()
                    q_bias_cur = q_bias.copy()
                    prev_seed_sigs = [b"" for _ in range(Nq)]
                    active_cand = list(range(Nq))
                    _rvq_lut_it = rvq_conf_scale_lut(getattr(models, "c_cal", None), getattr(idx, "t_conf_packed", False))

                    def _match_bp_locus(tb_row, q_loci):
                        if len(q_loci) == 1:
                            return 0
                        lo_h, hi_h = int(tb_row[0]), int(tb_row[1]) + 1
                        best_li = -1; best_ov = 0
                        for li_m, loc_m in enumerate(q_loci):
                            ov = min(hi_h, int(loc_m["q_hi"])) - max(lo_h, int(loc_m["q_lo"]))
                            if ov > best_ov:
                                best_ov = ov; best_li = li_m
                        return best_li

                    q_gpu_cur = q_gpu
                    for _it in range(2, n_iters + 1):
                        prof_round = build_blastp_round_profiles_columnar(
                            active_cand, q_names, cur_fpq, cur_bid, cur_fpt, cur_ev, cur_bs, cur_tb, all_nm_full,
                            k_work, prev_seed_sigs,
                            s_offsets, q_aa_flat, q_3di_flat, q_3di_prof, q_conf_flat, q_alpha_joint,
                            q_bias_cur, q_prof_cur, q_3di_cur,
                            idx, models, inc_ev_eff, n_iters, _rvq_lut_it, seed_guar_by_q, q_digs_u64,
                            q_gpu=q_gpu_cur, use_gpu=use_gpu, use_dense_prefilter=use_dense_prefilter,
                        )
                        if prof_round is None:
                            break
                        ref_q = prof_round["refined_q"]
                        Na = len(ref_q)
                        act_names = [q_names[qi] for qi in ref_q]
                        act_lens = prof_round["act_lens"]
                        act_off = prof_round["act_off"]
                        act_aa = np.concatenate([q_aa_flat[s_offsets[qi]:s_offsets[qi + 1]] for qi in ref_q])
                        act_3di = prof_round["act_3di"]
                        act_prof = prof_round["act_prof"]
                        act_al_j = np.concatenate([q_alpha_joint[s_offsets[qi]:s_offsets[qi + 1]] for qi in ref_q])
                        act_al_p = np.concatenate([q_alpha_pref[s_offsets[qi]:s_offsets[qi + 1]] for qi in ref_q])
                        act_al_z = np.zeros_like(act_al_j)
                        act_bias = compute_3di_comp_bias_cpu(act_off, act_aa, act_3di, MAT3DI_NATS, q_stride=1, q_3di_prof_flat=act_prof)

                        for ai_u, qi_u in enumerate(ref_q):
                            s0_u, s1_u = int(s_offsets[qi_u]), int(s_offsets[qi_u + 1])
                            a0_u, a1_u = int(act_off[ai_u]), int(act_off[ai_u + 1])
                            q_3di_cur[s0_u:s1_u] = act_3di[a0_u:a1_u]
                            q_prof_cur[s0_u:s1_u] = act_prof[a0_u:a1_u]
                            q_bias_cur[s0_u:s1_u] = act_bias[a0_u:a1_u]
                        if _it < n_iters and use_gpu and q_gpu_cur is not None:
                            q_gpu_cur = {
                                **q_gpu_cur,
                                "q_3di": torch.from_numpy(q_3di_cur).to(dev),
                                "q_3di_prof": torch.from_numpy(q_prof_cur).to(dev),
                                "q_bias": torch.from_numpy(q_bias_cur).to(dev),
                            }

                        qi_to_ai_arr = np.full(Nq, -1, dtype=np.int32)
                        for ai_m, qi_m in enumerate(ref_q):
                            qi_to_ai_arr[qi_m] = ai_m
                        act_dense_by_bi: dict[int, tuple[np.ndarray, np.ndarray]] = {}
                        for bi_d, (dq_d, dt_d) in dense_cache_p1.items():
                            ai_mapped = qi_to_ai_arr[dq_d]
                            m_keep = ai_mapped >= 0
                            if np.any(m_keep):
                                act_dense_by_bi[bi_d] = (ai_mapped[m_keep], dt_d[m_keep])

                        act_gpu = None
                        if use_gpu and len(act_aa) > 0:
                            act_gpu = {
                                "s_offsets": torch.from_numpy(act_off).to(dev),
                                "q_aa": torch.from_numpy(act_aa).to(dev),
                                "q_3di": torch.from_numpy(act_3di).to(dev),
                                "q_alpha": torch.from_numpy(act_al_j).to(dev),
                                "q_alpha_pref": torch.from_numpy(act_al_p).to(dev),
                                "q_bias": torch.from_numpy(act_bias).to(dev),
                                "q_3di_prof": torch.from_numpy(act_prof).to(dev),
                            }
                        act_pooled = q_pooled[ref_q] if (q_pooled is not None and len(q_pooled) == Nq) else None
                        pr_res = _exec_bp_pass(
                            act_names, act_lens, act_off, act_aa, act_3di, act_al_j, act_al_p, act_al_z, act_bias,
                            act_pooled, act_gpu, act_prof, None,
                            prev_by_bi=prof_round["prev_surv_by_bi"],
                            dense_by_bi=act_dense_by_bi,
                            save_dense=False,
                            pass2_joint_only=True,
                            skip_by_bi=prof_round.get("skip_keys_by_bi"),
                        )
                        del act_gpu

                        # Fast vectorized columnar Pass-1 + Pass-2 merge (0 Python per-row dicts, <0.3s on 3.2M rows!)
                        loci_by_ai = prof_round["loci_by_ai"]
                        self_dig_by_ai = prof_round["self_dig_by_ai"]
                        n_rd_f = float(n_iters)
                        ref_q_arr = np.array(ref_q, dtype=np.int32)
                        qi_to_ai_m = np.full(Nq, -1, dtype=np.int32)
                        qi_to_ai_m[ref_q_arr] = np.arange(Na, dtype=np.int32)

                        n_loci_ai = np.array([len(ql) for ql in loci_by_ai], dtype=np.int32)
                        gfl0_ai = np.array([float(ql[0]["guarantor_floor"]) for ql in loci_by_ai], dtype=np.float64)
                        all_sdigs_by_ai = [set().union(*(loc["seed_digests"] for loc in ql)) | {sd} for ql, sd in zip(loci_by_ai, self_dig_by_ai)]
                        blk_h0 = [d[0] for d in blk_digs]; blk_h1 = [d[1] for d in blk_digs]

                        # Vectorized O((N+S) log S) seed/self digest check via packed (ai, h0_low32) pre-filter + exact 128-bit verification!
                        s_ai_l, s_h0_l, s_h1_l = [], [], []
                        for ai_s, sset in enumerate(all_sdigs_by_ai):
                            for h0_v, h1_v in sset:
                                s_ai_l.append(ai_s); s_h0_l.append(h0_v); s_h1_l.append(h1_v)
                        s_ai_arr = np.array(s_ai_l, dtype=np.uint64)
                        s_h0_arr = np.array(s_h0_l, dtype=np.uint64)
                        s_h1_arr = np.array(s_h1_l, dtype=np.uint64)
                        s_key64 = (s_ai_arr << np.uint64(40)) ^ (s_h0_arr & np.uint64(0xFFFFFFFFFF))
                        s_ord = np.argsort(s_key64)
                        s_key64_s = s_key64[s_ord]; s_h0_s = s_h0_arr[s_ord]; s_h1_s = s_h1_arr[s_ord]
                        n_sk = len(s_key64_s)

                        def _vec_is_seed_or_self(ai_vec: np.ndarray, bid_vec: np.ndarray, tid_vec: np.ndarray) -> np.ndarray:
                            out_m = np.zeros(len(ai_vec), dtype=bool)
                            if n_sk == 0 or len(ai_vec) == 0:
                                return out_m
                            if len(blk_h0) == 1:
                                h0_v = blk_h0[0][tid_vec]; h1_v = blk_h1[0][tid_vec]
                            else:
                                h0_v = np.empty(len(ai_vec), dtype=np.uint64); h1_v = np.empty(len(ai_vec), dtype=np.uint64)
                                for bi_x in range(len(blk_h0)):
                                    mb = (bid_vec == bi_x)
                                    if np.any(mb):
                                        h0_v[mb] = blk_h0[bi_x][tid_vec[mb]]; h1_v[mb] = blk_h1[bi_x][tid_vec[mb]]
                            q_k64 = (ai_vec.astype(np.uint64) << np.uint64(40)) ^ (h0_v & np.uint64(0xFFFFFFFFFF))
                            pos = np.searchsorted(s_key64_s, q_k64)
                            cand = (pos < n_sk) & (s_key64_s[np.minimum(pos, n_sk - 1)] == q_k64)
                            if np.any(cand):
                                ci_idx = np.nonzero(cand)[0]
                                for r_i in ci_idx.tolist():
                                    if (int(h0_v[r_i]), int(h1_v[r_i])) in all_sdigs_by_ai[int(ai_vec[r_i])]:
                                        out_m[r_i] = True
                            return out_m

                        # Keep converged queries' current-round rows untouched; rebuild ONLY refined queries from r1 + this round!
                        conv_mask = (qi_to_ai_m[cur_fpq] < 0)
                        cv_q = cur_fpq[conv_mask]; cv_b = cur_bid[conv_mask]; cv_t = cur_fpt[conv_mask]
                        cv_e = cur_ev[conv_mask]; cv_s = cur_bs[conv_mask]; cv_tb = cur_tb[conv_mask]; cv_sl = cur_sl[conv_mask]

                        r1_ai = qi_to_ai_m[r1_fpq]
                        r1_ref_idx = np.nonzero(r1_ai >= 0)[0]
                        if len(r1_ref_idx) > 0:
                            r1_keep_ref = np.ones(len(r1_ref_idx), dtype=bool)
                            r1_ev_ref = r1_ev[r1_ref_idx].copy()
                            ref_ai_v = r1_ai[r1_ref_idx]
                            is_ss_r1 = _vec_is_seed_or_self(ref_ai_v, r1_bid[r1_ref_idx], r1_fpt[r1_ref_idx])
                            non_ss_loc = np.nonzero(~is_ss_r1)[0]
                            if len(non_ss_loc) > 0:
                                single_loc = (n_loci_ai[ref_ai_v[non_ss_loc]] == 1)
                                sl_loc = non_ss_loc[single_loc]
                                if len(sl_loc) > 0:
                                    ev1_sl = np.minimum(1e300, r1_ev_ref[sl_loc] * n_rd_f)
                                    ok_sl = ev1_sl <= e_work
                                    r1_ev_ref[sl_loc[ok_sl]] = ev1_sl[ok_sl]
                                    r1_keep_ref[sl_loc[~ok_sl]] = False
                                ml_loc = non_ss_loc[~single_loc]
                                for li_loc in ml_loc.tolist():
                                    ri_1 = int(r1_ref_idx[li_loc])
                                    ai_1 = int(ref_ai_v[li_loc])
                                    if _match_bp_locus(r1_tb[ri_1], loci_by_ai[ai_1]) >= 0:
                                        ev1_a = min(1e300, float(r1_ev_ref[li_loc]) * n_rd_f)
                                        if ev1_a <= e_work:
                                            r1_ev_ref[li_loc] = ev1_a
                                        else:
                                            r1_keep_ref[li_loc] = False
                            rk_idx = r1_ref_idx[r1_keep_ref]
                            if len(cv_q) > 0 and len(rk_idx) > 0:
                                p1_q = np.concatenate([cv_q, r1_fpq[rk_idx]])
                                p1_b = np.concatenate([cv_b, r1_bid[rk_idx]])
                                p1_t = np.concatenate([cv_t, r1_fpt[rk_idx]])
                                p1_e = np.concatenate([cv_e, r1_ev_ref[r1_keep_ref]])
                                p1_s = np.concatenate([cv_s, r1_bs[rk_idx]])
                                p1_tb = np.concatenate([cv_tb, r1_tb[rk_idx]], axis=0)
                                p1_sl = np.concatenate([cv_sl, r1_sl[rk_idx]])
                            elif len(rk_idx) > 0:
                                p1_q = r1_fpq[rk_idx]; p1_b = r1_bid[rk_idx]; p1_t = r1_fpt[rk_idx]
                                p1_e = r1_ev_ref[r1_keep_ref]; p1_s = r1_bs[rk_idx]; p1_tb = r1_tb[rk_idx]; p1_sl = r1_sl[rk_idx]
                            else:
                                p1_q, p1_b, p1_t, p1_e, p1_s, p1_tb, p1_sl = cv_q, cv_b, cv_t, cv_e, cv_s, cv_tb, cv_sl
                        else:
                            p1_q, p1_b, p1_t, p1_e, p1_s, p1_tb, p1_sl = cv_q, cv_b, cv_t, cv_e, cv_s, cv_tb, cv_sl

                        if pr_res is not None and len(pr_res[0]) > 0:
                            n_pq, n_bid, n_pt, n_ev, n_bs, n_tb, n_sl, _ = pr_res
                            is_ss_n = _vec_is_seed_or_self(n_pq, n_bid, n_pt)
                            n_keep = np.zeros(len(n_pq), dtype=bool)
                            n_ev_adj = np.empty(len(n_pq), dtype=np.float64)
                            cand_n = np.nonzero(~is_ss_n)[0]
                            if len(cand_n) > 0:
                                sl_n = (n_loci_ai[n_pq[cand_n]] == 1)
                                sl_i = cand_n[sl_n]
                                if len(sl_i) > 0:
                                    ev_sl = np.maximum(np.minimum(1e300, n_ev[sl_i] * n_rd_f), gfl0_ai[n_pq[sl_i]])
                                    ok_sl = ev_sl <= e_work
                                    n_keep[sl_i[ok_sl]] = True
                                    n_ev_adj[sl_i[ok_sl]] = ev_sl[ok_sl]
                                for ri_n in cand_n[~sl_n].tolist():
                                    ai_n = int(n_pq[ri_n])
                                    li_n = _match_bp_locus(n_tb[ri_n], loci_by_ai[ai_n])
                                    if li_n >= 0:
                                        ev_a = max(min(1e300, float(n_ev[ri_n]) * n_rd_f), float(loci_by_ai[ai_n][li_n]["guarantor_floor"]))
                                        if ev_a <= e_work:
                                            n_keep[ri_n] = True; n_ev_adj[ri_n] = ev_a
                            if np.any(n_keep):
                                c_q = np.concatenate([p1_q, ref_q_arr[n_pq[n_keep]]])
                                c_b = np.concatenate([p1_b, n_bid[n_keep]])
                                c_t = np.concatenate([p1_t, n_pt[n_keep]])
                                c_e = np.concatenate([p1_e, n_ev_adj[n_keep]])
                                c_s = np.concatenate([p1_s, n_bs[n_keep]])
                                c_tb = np.concatenate([p1_tb, n_tb[n_keep]], axis=0)
                                c_sl = np.concatenate([p1_sl, n_sl[n_keep]])
                            else:
                                c_q, c_b, c_t, c_e, c_s, c_tb, c_sl = p1_q, p1_b, p1_t, p1_e, p1_s, p1_tb, p1_sl
                        else:
                            c_q, c_b, c_t, c_e, c_s, c_tb, c_sl = p1_q, p1_b, p1_t, p1_e, p1_s, p1_tb, p1_sl

                        if len(c_q) > 0:
                            ord_ded = np.lexsort((-c_s, c_e, c_t, c_b, c_q))
                            c_q = c_q[ord_ded]; c_b = c_b[ord_ded]; c_t = c_t[ord_ded]
                            c_e = c_e[ord_ded]; c_s = c_s[ord_ded]; c_tb = c_tb[ord_ded]; c_sl = c_sl[ord_ded]
                            k_ded = np.empty(len(c_q), dtype=bool); k_ded[0] = True
                            k_ded[1:] = (c_q[1:] != c_q[:-1]) | (c_b[1:] != c_b[:-1]) | (c_t[1:] != c_t[:-1])
                            c_q = c_q[k_ded]; c_b = c_b[k_ded]; c_t = c_t[k_ded]
                            c_e = c_e[k_ded]; c_s = c_s[k_ded]; c_tb = c_tb[k_ded]; c_sl = c_sl[k_ded]
                            ord_rk = np.lexsort((-c_s, c_e, c_q))
                            keep_k = ord_rk[_compact._within(c_q[ord_rk], k_work)]
                            cur_fpq = c_q[keep_k]; cur_bid = c_b[keep_k]; cur_fpt = c_t[keep_k]
                            cur_ev = c_e[keep_k]; cur_bs = c_s[keep_k]; cur_tb = c_tb[keep_k]; cur_sl = c_sl[keep_k]
                        else:
                            cur_fpq, cur_bid, cur_fpt, cur_ev, cur_bs, cur_tb, cur_sl = c_q, c_b, c_t, c_e, c_s, c_tb, c_sl
                        active_cand = ref_q

                    del q_gpu_cur
                    fpq, b_ids_arr, fpt, f_ev, f_bits, tb_all, f_sl = (
                        cur_fpq, cur_bid, cur_fpt, cur_ev, cur_bs, cur_tb, cur_sl
                    )

                if len(fpq) > 0:
                    if float(evalue) < e_work:
                        ok_e = f_ev <= float(evalue)
                        fpq = fpq[ok_e]; b_ids_arr = b_ids_arr[ok_e]; fpt = fpt[ok_e]
                        f_ev = f_ev[ok_e]; f_bits = f_bits[ok_e]; tb_all = tb_all[ok_e]; f_sl = f_sl[ok_e]
                    if len(fpq) > 0:
                        ord_f = np.lexsort((-f_bits, f_ev, fpq))
                        if len(ord_f) > 1:
                            q_o = fpq[ord_f]; e_o = f_ev[ord_f]; b_o = f_bits[ord_f]
                            tied = (q_o[1:] == q_o[:-1]) & (e_o[1:] == e_o[:-1]) & (b_o[1:] == b_o[:-1])
                            if np.any(tied):
                                t_pos = np.nonzero(tied)[0]
                                s_run = int(t_pos[0])
                                for k_t in range(1, len(t_pos) + 1):
                                    if k_t == len(t_pos) or int(t_pos[k_t]) != int(t_pos[k_t - 1]) + 1:
                                        e_run = int(t_pos[k_t - 1]) + 2
                                        sub = ord_f[s_run:e_run].tolist()
                                        sub.sort(key=lambda r_i: all_names[int(b_ids_arr[r_i])][int(fpt[r_i])])
                                        ord_f[s_run:e_run] = sub
                                        if k_t < len(t_pos):
                                            s_run = int(t_pos[k_t])
                        keep_f = ord_f[_compact._within(fpq[ord_f], max_target_seqs)]
                        fpq = fpq[keep_f]; b_ids_arr = b_ids_arr[keep_f]; fpt = fpt[keep_f]
                        f_ev = f_ev[keep_f]; f_bits = f_bits[keep_f]; tb_all = tb_all[keep_f]; f_sl = f_sl[keep_f]
                b_ids = b_ids_arr if multi_block else None

            if pass1_res is not None and len(fpq) > 0:
                n_rows = len(fpq)
                n_hits_written += n_rows
                is_def12 = (tuple(cols) == ("qseqid", "sseqid", "pident", "length", "mismatch", "gapopen", "qstart", "qend", "sstart", "send", "evalue", "bitscore"))
                _cpp_wrote = False
                _can_cpp_tsv = False
                if is_def12 and (not keep_lines_in_mem) and (out_tsv is not None) and str(out_tsv) != "-" and (not str(out_tsv).endswith(".gz")):
                    if out_fh is None:
                        _can_cpp_tsv = True
                    else:
                        try:
                            _can_cpp_tsv = bool(out_fh.seekable() and stat.S_ISREG(os.fstat(out_fh.fileno()).st_mode))
                        except (OSError, ValueError, AttributeError):
                            _can_cpp_tsv = False
                if _can_cpp_tsv:
                    from ._host_arrays import write_blastp_def12_tsv_fast
                    if out_fh is not None:
                        out_fh.flush()
                    _cpp_wrote = write_blastp_def12_tsv_fast(
                        str(out_tsv), True, fpq, b_ids, fpt, tb_all, f_ev, f_bits, q_names, all_names,
                    )
                    if _cpp_wrote and out_fh is not None:
                        out_fh.seek(0, 2)
                if _cpp_wrote:
                    del q_gpu, pass1_res
                    continue
                # Fast columnar buffered formatting (zero per-hit dict allocation, 100% byte-identical TSV!)
                q_l = fpq.tolist(); t_l = fpt.tolist(); ev_l = f_ev.tolist(); bs_l = f_bits.tolist()
                tb0 = (tb_all[:, 0] + 1).tolist(); tb1 = (tb_all[:, 1] + 1).tolist()
                tb2 = (tb_all[:, 2] + 1).tolist(); tb3 = (tb_all[:, 3] + 1).tolist()
                tb4 = tb_all[:, 4].tolist(); tb5 = tb_all[:, 5].tolist()
                tb6 = tb_all[:, 6].tolist(); tb7 = tb_all[:, 7].tolist()
                if is_def12:
                    if b_ids is None:
                        sn_arr = all_names[0]
                        lines_blk = [
                            f"{q_names[qi]}\t{sn_arr[ti]}\t{100.0 * nid / al:.2f}\t{al}\t{mm}\t{go}\t{qs}\t{qe}\t{ts}\t{te}\t{ev:.2e}\t{bs:.1f}"
                            for qi, ti, al, nid, mm, go, qs, qe, ts, te, ev, bs
                            in zip(q_l, t_l, tb4, tb5, tb6, tb7, tb0, tb1, tb2, tb3, ev_l, bs_l)
                        ]
                    else:
                        bi_l = b_ids.tolist()
                        lines_blk = [
                            f"{q_names[qi]}\t{all_names[bi][ti]}\t{100.0 * nid / al:.2f}\t{al}\t{mm}\t{go}\t{qs}\t{qe}\t{ts}\t{te}\t{ev:.2e}\t{bs:.1f}"
                            for qi, bi, ti, al, nid, mm, go, qs, qe, ts, te, ev, bs
                            in zip(q_l, bi_l, t_l, tb4, tb5, tb6, tb7, tb0, tb1, tb2, tb3, ev_l, bs_l)
                        ]
                else:
                    ql_l = q_aa_lens[fpq].tolist(); sl_l = f_sl.tolist()
                    bi_l = b_ids.tolist() if b_ids is not None else [0] * n_rows
                    lines_blk = [
                        format_hit_line({
                            "qseqid": q_names[qi], "sseqid": all_names[bi][ti],
                            "pident": 100.0 * nid / al, "length": al, "mismatch": mm, "gapopen": go,
                            "qstart": qs, "qend": qe, "sstart": ts, "send": te,
                            "evalue": ev, "bitscore": bs, "qlen": ql, "slen": sl,
                            "qcovhsp": 100.0 * (qe - qs + 1) / max(1, ql), "frames": "0",
                        }, cols)
                        for qi, bi, ti, al, nid, mm, go, qs, qe, ts, te, ev, bs, ql, sl
                        in zip(q_l, bi_l, t_l, tb4, tb5, tb6, tb7, tb0, tb1, tb2, tb3, ev_l, bs_l, ql_l, sl_l)
                    ]
                if out_fh is not None and lines_blk:
                    out_fh.write("\n".join(lines_blk) + "\n")
                if keep_lines_in_mem:
                    out_lines.extend(lines_blk)
            del q_gpu, pass1_res
    finally:
        if out_fh is not None and close_out:
            out_fh.close()

    t_tot = time.perf_counter() - t0
    stats = {
        "mode": "blastp", "n_queries": n_queries_total, "n_targets": idx.n_targets,
        "n_blocks": len(idx.blocks), "n_dp_pairs": t_accum["n_dp_pairs"],
        "n_nom_survivors": t_accum["n_nom_survivors"], "n_hits": n_hits_written,
        "t_encode_s": round(t_accum["t_encode_s"], 3), "t_prefilter_s": round(t_accum["t_prefilter_s"], 3),
        "t_align_s": round(t_accum["t_align_s"], 3), "t_evalue_s": round(t_accum["t_evalue_s"], 3),
        "t_total_s": round(t_tot, 3), "q_per_s": round(n_queries_total / max(1e-6, t_tot), 2),
    }
    if not quiet:
        print(f"[parallax blastp] {n_queries_total:,}q x {idx.n_targets:,}t -> {n_hits_written:,} hits in {t_tot:.2f}s ({stats['q_per_s']:.1f} q/s)", file=(sys.stderr if str(out_tsv) == "-" else sys.stdout), flush=True)
    if return_stats:
        return out_lines, stats
    return out_lines


def _extract_6f_translations(nuc_recs: list[tuple[str, str]], genetic_code: int = 1) -> tuple[list[tuple[str, str]], dict]:
    """Translate nucleotide records into 6 reading frames (preserving stop codons '*' -> STOP_IDX=20)."""
    recs_6f = []
    meta = {}
    for nm, seq in nuc_recs:
        L_nt = len(seq)
        _, f_aa, _, r_aa = dna_to_2strand_codons(seq, genetic_code=genetic_code)
        for strand_idx, arr in enumerate((f_aa, r_aa)):
            for ph in range(3):
                fa = arr[ph::3]
                if len(fa) < 3:
                    continue
                aa_str = "".join(AA_ALPHABET[a] if a < 20 else ("*" if a == STOP_IDX else "X") for a in fa)
                fid = f"{nm}__f{strand_idx}_{ph}"
                recs_6f.append((fid, aa_str))
                meta[fid] = (nm, L_nt, strand_idx, ph)
    return recs_6f, meta


def _frame_aa_to_nuc_coords(aa_s_1b: int, aa_e_1b: int, L_nt: int, strand: int, ph: int) -> tuple[int, int]:
    s0 = ph + 3 * (aa_s_1b - 1)
    e0 = ph + 3 * aa_e_1b - 1
    if strand == 0:
        return s0 + 1, min(L_nt, e0 + 1)
    return L_nt - s0, max(1, L_nt - e0)


def tblastn(
    query_protein_fasta: str | Path,
    subject_nuc_fasta: str | Path,
    out_tsv: str | Path | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    models: ParallaxModels | None = None,
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    genetic_code: int = 1,
    query_db: str | Path | ParallaxIndex | None = None,
    outfmt: str | list[str] | tuple[str, ...] | None = None,
    quiet: bool = False,
    return_stats: bool = False,
):
    """Protein-query vs nucleotide-subject PARALLAX tblastn with multi-copy HSP retention & exact Altschul-Gish area."""
    t0 = time.perf_counter()
    if models is None:
        models = ParallaxModels(model_dir=model_dir, device=device, quiet=quiet)
    cols = parse_outfmt(outfmt)

    q_recs = read_sequences(query_protein_fasta)
    s_recs = read_sequences(subject_nuc_fasta)
    q_len_map = {nm: len(seq) for nm, seq in q_recs}
    s_len_map = {nm: len(seq) for nm, seq in s_recs}
    n_subj_nt = sum(len(seq) for _, seq in s_recs)
    n_subj_seqs = max(1, len(s_recs))
    # Both strands of each nucleotide subject contribute translated residues and independent sequence ends
    n_subj_aa = float(n_subj_nt) * (2.0 / 3.0)
    n_subj_strands = 2 * n_subj_seqs

    def _run_with_qidx(q_idx: ParallaxIndex):
        cal_e = models.cal_evo
        # Per-target Bonferroni search-space correction matching search()'s pair_edge_corrected_area
        s_vals = list(s_len_map.values()) or [1000]
        q_vals = list(q_len_map.values()) or [100]
        s_ext = {float(min(s_vals)), float(max(s_vals))}
        q_ext = {float(min(q_vals)), float(max(q_vals))}
        max_ratio = 1.0
        for cal_c in (models.cal_evo, models.cal_joint):
            for sl_v in s_ext:
                for ql_v in q_ext:
                    a_bx_c = pair_edge_corrected_area(sl_v, ql_v, float(q_idx.total_aa), q_idx.n_targets, cal_c.K0, cal_c.h_entropy, False)
                    a_tn_c = pair_edge_corrected_area(ql_v, sl_v / 3.0, n_subj_aa, n_subj_strands, cal_c.K0, cal_c.h_entropy, True)
                    max_ratio = max(max_ratio, a_bx_c / max(1.0, a_tn_c))
        inner_ev = min(1e9, evalue * max(1.1, max_ratio * 1.2))
        inner_max_t = max(max_target_seqs, min(q_idx.n_targets, 5000))
        raw_lines = search(
            subject_nuc_fasta, q_idx, models=models, evalue=inner_ev,
            max_target_seqs=inner_max_t, genetic_code=genetic_code,
            keep_nonoverlapping_hsps=True, quiet=True,
        )
        per_q: dict[str, list[dict]] = {}
        for line in raw_lines:
            c = line.split("\t")
            s_id, q_id = c[0], c[1]
            ev_raw = float(c[10]); bits = float(c[11])
            ql = q_len_map.get(q_id, 100); sl = s_len_map.get(s_id, 1000)
            a_tn = pair_edge_corrected_area(float(ql), float(sl) / 3.0, n_subj_aa, n_subj_strands, cal_e.K0, cal_e.h_entropy, True)
            a_bx = pair_edge_corrected_area(float(sl), float(ql), float(q_idx.total_aa), q_idx.n_targets, cal_e.K0, cal_e.h_entropy, False)
            ev_adj = ev_raw * (a_tn / max(1.0, a_bx))
            if ev_adj <= evalue:
                qs_1b, qe_1b = int(c[8]), int(c[9])
                ss_1b, se_1b = int(c[6]), int(c[7])
                per_q.setdefault(q_id, []).append({
                    "qseqid": q_id, "sseqid": s_id,
                    "pident": float(c[2]), "length": int(c[3]), "mismatch": int(c[4]), "gapopen": int(c[5]),
                    "qstart": qs_1b, "qend": qe_1b, "sstart": ss_1b, "send": se_1b,
                    "evalue": ev_adj, "bitscore": bits,
                    "qlen": ql, "slen": sl,
                    "qcovhsp": 100.0 * (abs(qe_1b - qs_1b) + 1) / max(1, ql),
                    "frames": "1" if ss_1b <= se_1b else "-1",
                })
        return per_q

    if query_db is not None:
        q_idx = query_db if isinstance(query_db, ParallaxIndex) else ParallaxIndex(query_db)
        per_q = _run_with_qidx(q_idx)
    else:
        with tempfile.TemporaryDirectory(prefix="parallax_tblastn_") as tmpd:
            q_idx = index(query_protein_fasta, Path(tmpd) / "q_idx", models=models, quiet=True, emb_center_mean=(models.fold_manifold.mu_raw_np if getattr(models, "fold_manifold", None) is not None else None))
            per_q = _run_with_qidx(q_idx)

    out_lines: list[str] = []
    for q_id, _ in q_recs:
        hits = sorted(per_q.get(q_id, []), key=lambda x: (x["evalue"], -x["bitscore"]))[: max_target_seqs * 8]
        for h in hits:
            out_lines.append(format_hit_line(h, cols))

    if out_tsv is not None:
        fh, cl = _open_text_out(out_tsv)
        try:
            for l in out_lines:
                fh.write(l + "\n")
        finally:
            if cl:
                fh.close()

    t_tot = time.perf_counter() - t0
    stats = {"mode": "tblastn", "n_queries": len(q_recs), "n_subjects": len(s_recs), "n_hits": len(out_lines), "t_total_s": round(t_tot, 3)}
    if not quiet:
        print(f"[parallax tblastn] {len(q_recs):,} prot x {len(s_recs):,} nuc -> {len(out_lines):,} hits in {t_tot:.2f}s", file=(sys.stderr if str(out_tsv) == "-" else sys.stdout), flush=True)
    if return_stats:
        return out_lines, stats
    return out_lines


def tblastx(
    query_nuc_fasta: str | Path,
    subject_nuc_fasta: str | Path,
    out_tsv: str | Path | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    models: ParallaxModels | None = None,
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    genetic_code: int = 1,
    subject_db: str | Path | None = None,
    outfmt: str | list[str] | tuple[str, ...] | None = None,
    quiet: bool = False,
    return_stats: bool = False,
):
    """Symmetric bidirectional translated DNA-vs-DNA PARALLAX tblastx (bridges frameshifts & stops on BOTH strands)."""
    t0 = time.perf_counter()
    if models is None:
        models = ParallaxModels(model_dir=model_dir, device=device, quiet=quiet)
    cols = parse_outfmt(outfmt)

    q_recs = read_sequences(query_nuc_fasta)
    s_recs = read_sequences(subject_nuc_fasta)
    q_len_map = {nm: len(seq) for nm, seq in q_recs}
    s_len_map = {nm: len(seq) for nm, seq in s_recs}

    s6f, s_meta = _extract_6f_translations(s_recs, genetic_code=genetic_code)
    q6f, q_meta = _extract_6f_translations(q_recs, genetic_code=genetic_code)
    if not s6f or not q6f:
        if out_tsv is not None:
            fh, cl = _open_text_out(out_tsv)
            if cl: fh.close()
        return ([], {"mode": "tblastx", "n_hits": 0, "t_total_s": 0.0}) if return_stats else []

    with tempfile.TemporaryDirectory(prefix="parallax_tblastx_") as tmpd:
        tmp = Path(tmpd)
        sdb_p = Path(subject_db) if subject_db is not None else None
        sdb_meta_p = (sdb_p / "tblastx_meta.json") if sdb_p is not None else None
        sdb_fp = _block_fingerprint(s6f, int(genetic_code), models.model_sha256) if sdb_p is not None else None
        reuse_sdb = False
        if sdb_p is not None and (sdb_p / "manifest.json").exists() and sdb_meta_p is not None and sdb_meta_p.exists():
            try:
                sdb_meta = json.loads(sdb_meta_p.read_text())
            except (OSError, ValueError):
                sdb_meta = None
            reuse_sdb = isinstance(sdb_meta, dict) and sdb_meta.get("fingerprint") == sdb_fp
        if reuse_sdb:
            s_idx = ParallaxIndex(sdb_p)
        else:
            if sdb_meta_p is not None:
                sdb_meta_p.unlink(missing_ok=True)
            s_faa = tmp / "subject_6f.faa"
            with open(s_faa, "w") as fw:
                for fid, seq in s6f:
                    fw.write(f">{fid}\n{seq}\n")
            s_idx_dir = sdb_p if sdb_p is not None else (tmp / "s_idx")
            s_idx = index(s_faa, s_idx_dir, models=models, quiet=True, emb_center_mean=(models.fold_manifold.mu_raw_np if getattr(models, "fold_manifold", None) is not None else None))
            if sdb_p is not None and sdb_meta_p is not None:
                meta_tmp = sdb_p / "tblastx_meta.json.tmp"
                meta_tmp.write_text(json.dumps({
                    "genetic_code": int(genetic_code),
                    "n_frames": len(s6f),
                    "model_sha256": models.model_sha256,
                    "fingerprint": sdb_fp,
                }))
                os.replace(meta_tmp, sdb_meta_p)

        q_faa = tmp / "query_6f.faa"
        q_frame_len = {fid: len(seq) for fid, seq in q6f}
        with open(q_faa, "w") as fw:
            for fid, seq in q6f:
                fw.write(f">{fid}\n{seq}\n")
        q_idx = index(q_faa, tmp / "q_idx", models=models, quiet=True)

        # Direction 1: query DNA -> subject 6-frame index (bridges query frameshifts)
        d1_lines = search(
            query_nuc_fasta, s_idx, models=models, evalue=evalue,
            max_target_seqs=max(max_target_seqs * 6, min(s_idx.n_targets, 5000)),
            genetic_code=genetic_code, keep_nonoverlapping_hsps=True, quiet=True,
        )
        # Direction 2: subject DNA -> query 6-frame index (bridges subject frameshifts)
        cal_e = models.cal_evo
        q_vals = list(q_len_map.values()) or [100]
        s_vals = list(s_len_map.values()) or [1000]
        q_ext = {float(min(q_vals)), float(max(q_vals))}
        s_ext = {float(min(s_vals)), float(max(s_vals))}
        max_rev_ratio = 1.0
        for cal_c in (models.cal_evo, models.cal_joint):
            for ql_v in q_ext:
                for sl_v in s_ext:
                    a_d1_c = pair_edge_corrected_area(ql_v, max(1.0, sl_v / 3.0), float(s_idx.total_aa), s_idx.n_targets, cal_c.K0, cal_c.h_entropy, False)
                    a_d2_c = pair_edge_corrected_area(sl_v, max(1.0, ql_v / 3.0), float(q_idx.total_aa), q_idx.n_targets, cal_c.K0, cal_c.h_entropy, False)
                    max_rev_ratio = max(max_rev_ratio, a_d2_c / max(1.0, a_d1_c))
        rev_inner_ev = min(1e9, evalue * max(1.1, max_rev_ratio * 1.2))
        d2_lines = search(
            subject_nuc_fasta, q_idx, models=models, evalue=rev_inner_ev,
            max_target_seqs=max(max_target_seqs * 6, min(q_idx.n_targets, 5000)),
            genetic_code=genetic_code, keep_nonoverlapping_hsps=True, quiet=True,
        )

    per_q: dict[str, dict[str, list[dict]]] = {}
    for line in d1_lines:
        c = line.split("\t")
        q_id, fid = c[0], c[1]
        if fid not in s_meta:
            continue
        s_id, L_s_nt, strand, ph = s_meta[fid]
        ss_1b, se_1b = _frame_aa_to_nuc_coords(int(c[8]), int(c[9]), L_s_nt, strand, ph)
        qs_1b, qe_1b = int(c[6]), int(c[7])
        ql = q_len_map.get(q_id, 100); sl = s_len_map.get(s_id, 100)
        per_q.setdefault(q_id, {}).setdefault(s_id, []).append({
            "qseqid": q_id, "sseqid": s_id,
            "pident": float(c[2]), "length": int(c[3]), "mismatch": int(c[4]), "gapopen": int(c[5]),
            "qstart": qs_1b, "qend": qe_1b, "sstart": ss_1b, "send": se_1b,
            "evalue": float(c[10]), "bitscore": float(c[11]),
            "qlen": ql, "slen": sl, "qcovhsp": 100.0 * (abs(qe_1b - qs_1b) + 1) / max(1, ql),
            "frames": f"{'1' if qs_1b <= qe_1b else '-1'}/{'1' if ss_1b <= se_1b else '-1'}",
        })

    for line in d2_lines:
        c = line.split("\t")
        s_id, fid = c[0], c[1]
        if fid not in q_meta:
            continue
        q_id, L_q_nt, strand, ph = q_meta[fid]
        qs_1b, qe_1b = _frame_aa_to_nuc_coords(int(c[8]), int(c[9]), L_q_nt, strand, ph)
        ss_1b, se_1b = int(c[6]), int(c[7])
        ql = q_len_map.get(q_id, 100); sl = s_len_map.get(s_id, 100)
        qf_aa = float(max(1, q_frame_len.get(fid, ql // 3)))
        a_fwd = pair_edge_corrected_area(float(ql), float(max(1, sl // 3)), float(s_idx.total_aa), s_idx.n_targets, cal_e.K0, cal_e.h_entropy, False)
        a_rev = pair_edge_corrected_area(float(sl), qf_aa, float(q_idx.total_aa), q_idx.n_targets, cal_e.K0, cal_e.h_entropy, False)
        ev_adj = float(c[10]) * (a_fwd / max(1.0, a_rev))
        if ev_adj <= evalue:
            per_q.setdefault(q_id, {}).setdefault(s_id, []).append({
                "qseqid": q_id, "sseqid": s_id,
                "pident": float(c[2]), "length": int(c[3]), "mismatch": int(c[4]), "gapopen": int(c[5]),
                "qstart": qs_1b, "qend": qe_1b, "sstart": ss_1b, "send": se_1b,
                "evalue": ev_adj, "bitscore": float(c[11]),
                "qlen": ql, "slen": sl, "qcovhsp": 100.0 * (abs(qe_1b - qs_1b) + 1) / max(1, ql),
                "frames": f"{'1' if qs_1b <= qe_1b else '-1'}/{'1' if ss_1b <= se_1b else '-1'}",
            })

    out_lines: list[str] = []
    for q_id, _ in q_recs:
        s_map = per_q.get(q_id, {})
        all_q: list[dict] = []
        for s_id, h_list in s_map.items():
            h_list.sort(key=lambda x: (x["evalue"], -x["bitscore"]))
            kept_iv: list[tuple[int, int]] = []
            for h in h_list:
                lo = min(h["qstart"], h["qend"]); hi = max(h["qstart"], h["qend"])
                hl = max(1, hi - lo + 1)
                if any(max(0, min(hi, b) - max(lo, a) + 1) >= 0.5 * min(hl, max(1, b - a + 1)) for a, b in kept_iv):
                    continue
                kept_iv.append((lo, hi))
                all_q.append(h)
        all_q.sort(key=lambda x: (x["evalue"], -x["bitscore"]))
        for h in all_q[:max_target_seqs]:
            out_lines.append(format_hit_line(h, cols))

    if out_tsv is not None:
        fh, cl = _open_text_out(out_tsv)
        try:
            for l in out_lines:
                fh.write(l + "\n")
        finally:
            if cl:
                fh.close()

    t_tot = time.perf_counter() - t0
    stats = {"mode": "tblastx", "n_queries": len(q_recs), "n_subjects": len(s_recs), "n_hits": len(out_lines), "t_total_s": round(t_tot, 3)}
    if not quiet:
        print(f"[parallax tblastx] {len(q_recs):,} nuc x {len(s_recs):,} nuc -> {len(out_lines):,} hits in {t_tot:.2f}s", file=(sys.stderr if str(out_tsv) == "-" else sys.stdout), flush=True)
    if return_stats:
        return out_lines, stats
    return out_lines
