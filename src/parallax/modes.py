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
import sys
import tempfile
import time
from pathlib import Path

from . import _stream
import numpy as np
import torch

from .tables import (
    rvq_conf_scale_lut,
    AA_ALPHABET, AA_BG_PROBS, BLOSUM62_NATS, MAT3DI_NATS,
    CALIBRATED_W_3DI_MAX, CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_STOP_PEN,
    STOP_IDX, protein_to_aa_idx,
)
from .prefilter import AA_TO_M11, prefilter_unified_fast, prefilter_unified_cuda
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
) -> list[list[dict]]:
    Nq = len(q_names)
    per_q_hits: list[list[dict]] = [[] for _ in range(Nq)]
    win_q_idx = np.nonzero(q_aa_lens >= 3)[0].astype(np.int32)
    W = len(win_q_idx)
    if W == 0 or blk.n_targets == 0:
        return per_q_hits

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
    csr_gpu = blk.get_gpu_csr(dev) if use_gpu_blk else None
    csr = csr_gpu if csr_gpu is not None else blk.get_transient_csr()
    k_init = SPARSE_TOP_K
    k_cap = min(blk.n_targets, max(SPARSE_TOP_K, max_target_seqs))

    q_gpu_pref = {**q_gpu, "q_alpha": q_gpu["q_alpha_pref"]} if (q_gpu is not None and "q_alpha_pref" in q_gpu) else q_gpu
    def _run_pref(wq_i, wq_o, wq_l, top_k, store=False):
        if csr_gpu is not None:
            return prefilter_unified_cuda(
                wq_i, wq_o, wq_l, q_gpu_pref, t_gpu, csr_gpu,
                models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                blk.n_targets, top_k, csr["max_df"], MIN_UNGAPPED_SCORE,
                True, use_joint_channel,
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
            True, use_joint_channel,
            csr["w_m11"], csr["n_m11_keys"], csr["w_3di"], csr["n_3di_keys"], 1,
        )

    stored_ids = None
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

    _fm_raw = getattr(models, "fold_manifold", None)
    fm = _fm_raw if (use_joint_channel and use_dense_prefilter and _fm_raw is not None and _fm_raw.supports_block(blk)) else None
    if use_dense_prefilter and use_joint_channel and q_pooled is not None and blk.n_targets > 0:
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
                    pair_q = np.concatenate([pair_q, d_q[ok_d]])
                    pair_t = np.concatenate([pair_t, d_t[ok_d]])
        # Sub-window dense retrieval for multi-domain queries (L_Q > 350 AA), strictly per-query invariant!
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
                        pair_q = np.concatenate([pair_q, sw_q])
                        pair_t = np.concatenate([pair_t, sw_t])

    if len(pair_q) > 0:
        ord_d = np.lexsort((pair_t, pair_q))
        pair_q = pair_q[ord_d]; pair_t = pair_t[ord_d]
        keep = np.empty(len(pair_q), dtype=bool); keep[0] = True
        keep[1:] = (pair_q[1:] != pair_q[:-1]) | (pair_t[1:] != pair_t[:-1])
        pair_q = pair_q[keep]; pair_t = pair_t[keep]
    pair_off = np.zeros(len(pair_q), dtype=np.int32)
    pair_len = q_aa_lens[pair_q].astype(np.int32) if len(pair_q) else np.empty(0, dtype=np.int32)
    t_accum["t_prefilter_s"] += time.perf_counter() - t1

    if len(pair_q) == 0:
        return per_q_hits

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
    if k_cap > k_init and W > 0:
        sat_w = np.nonzero(cand_t[:, k_init - 1] >= 0)[0]
        if len(sat_w) > 0:
            lt = cand_t[sat_w, k_init - 1].astype(np.int32); lq = win_q_idx[sat_w].astype(np.int32)
            pk_dt = np.dtype([("q", np.int32), ("t", np.int32)])
            all_k = np.empty(len(pair_q), dtype=pk_dt); all_k["q"] = pair_q; all_k["t"] = pair_t
            qry_k = np.empty(len(sat_w), dtype=pk_dt); qry_k["q"] = lq; qry_k["t"] = lt
            l_pos = np.searchsorted(all_k, qry_k)
            lse = sc_evo[l_pos]; lsj = sc_jnt[l_pos]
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
                    epo = np.zeros(len(epq), dtype=np.int32); epl = q_aa_lens[epq].astype(np.int32)
                    ese, esj = _score_p(epq, ept, epo, epl, False)
                    t_accum["n_dp_pairs"] += len(epq)
                    pair_q = np.concatenate([pair_q, epq]); pair_t = np.concatenate([pair_t, ept])
                    sc_evo = np.concatenate([sc_evo, ese]); sc_jnt = np.concatenate([sc_jnt, esj])
                    ord_d = np.lexsort((pair_t, pair_q))
                    pair_q = pair_q[ord_d]; pair_t = pair_t[ord_d]; sc_evo = sc_evo[ord_d]; sc_jnt = sc_jnt[ord_d]
                    keep = np.empty(len(pair_q), dtype=bool); keep[0] = True
                    keep[1:] = (pair_q[1:] != pair_q[:-1]) | (pair_t[1:] != pair_t[:-1])
                    pair_q = pair_q[keep]; pair_t = pair_t[keep]; sc_evo = sc_evo[keep]; sc_jnt = sc_jnt[keep]
                    pair_off = np.zeros(len(pair_q), dtype=np.int32); pair_len = q_aa_lens[pair_q].astype(np.int32)
    del stored_ids
    t_accum["t_align_s"] += time.perf_counter() - t2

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
        ev_nm = np.minimum(ev_nm_e, ev_nm_j)
    else:
        p_areas_j = p_areas_e
        ev_nm_j = None
        ev_nm = ev_nm_e
    nom_idx = np.nonzero(ev_nm <= evalue)[0].astype(np.int64)
    t_accum["n_nom_survivors"] += len(nom_idx)
    if len(nom_idx) == 0:
        t_accum["t_evalue_s"] += time.perf_counter() - t3
        return per_q_hits

    # Exact monotone 2-stage cascade: Layer-2 compositional adjustment (lambda_final <= lam0)
    # first, dropping pairs with E_L2 > evalue before running Layer-3 reverse DP (delta_rev >= 0).
    s_pq = pair_q[nom_idx]; s_pt = pair_t[nom_idx]; s_po = pair_off[nom_idx]; s_pl = pair_len[nom_idx]
    if use_layer2_comp:
        s_inv = inv_sq_tau[nom_idx]
        e_need = np.nonzero(ev_nm_e[nom_idx] <= evalue)[0]
        lam_ya_ratio = np.full(len(nom_idx), 0.05, dtype=np.float32)
        if len(e_need) > 0:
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
                return per_q_hits
            nom_idx = nom_idx[keep1]; s_pq = s_pq[keep1]; s_pt = s_pt[keep1]; s_po = s_po[keep1]; s_pl = s_pl[keep1]
            lam_ya_ratio = lam_ya_ratio[keep1]; ev_l2_e = ev_l2_e[keep1]; s_inv = s_inv[keep1]
            lam_3d_ratio = np.ones(len(nom_idx), dtype=np.float32)
            j_need = np.nonzero(ev_nm_j[nom_idx] <= evalue)[0]
            if len(j_need) > 0:
                gpu_j = solve_joint_product_mgf_ya_cuda(
                    s_pq[j_need], s_pt[j_need], s_po[j_need], s_pl[j_need],
                    s_offsets, ha["t_offsets"], q_gpu, t_gpu,
                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), idx.bg3, True, w_3di=w3_cur,
                ) if use_gpu_blk else None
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
            return per_q_hits
        nom_idx = nom_idx[l2_keep]
        s_pq = s_pq[l2_keep]; s_pt = s_pt[l2_keep]; s_po = s_po[l2_keep]; s_pl = s_pl[l2_keep]
        lam_ya_ratio = lam_ya_ratio[l2_keep]; lam_3d_ratio = lam_3d_ratio[l2_keep]
    else:
        lam_ya_ratio = np.ones(len(nom_idx), dtype=np.float32)
        lam_3d_ratio = np.ones(len(nom_idx), dtype=np.float32)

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
        return per_q_hits

    per_q_best: list[list[tuple[int, float, float, int, bool]]] = [[] for _ in range(Nq)]
    for ii in pass_i:
        k = int(nom_idx[ii]); qi = int(pair_q[k]); ti = int(pair_t[k])
        per_q_best[qi].append((ti, float(ev_arr[ii]), float(bits_arr[ii]), k, bool(chj_arr[ii])))

    fin_meta = []
    for qi in range(Nq):
        items = sorted(per_q_best[qi], key=lambda x: (x[1], -x[2]))[:max_target_seqs]
        for ti, ev, bits, k, ch_j in items:
            fin_meta.append((qi, ti, ev, bits, k, ch_j))

    if fin_meta:
        fk = np.array([x[4] for x in fin_meta], dtype=np.int64)
        fpq = pair_q[fk]; fpt = pair_t[fk]; fpo = pair_off[fk]; fpl = pair_len[fk]
        f_chj = np.array([x[5] for x in fin_meta], dtype=bool)
        tb_all = np.zeros((len(fin_meta), 9), dtype=np.int32)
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
        for idx_r, (qi, loc_ti, ev, bits, k, ch_j) in enumerate(fin_meta):
            tb = tb_all[idx_r]
            if int(tb[4]) <= 0:
                continue
            qs_1b = int(tb[0]) + 1; qe_1b = int(tb[1]) + 1
            t0 = int(tb[2]) + 1; t1 = int(tb[3]) + 1
            alen = int(tb[4]); n_id = int(tb[5]); n_mm = int(tb[6]); n_go = int(tb[7])
            ql = int(q_aa_lens[qi])
            sl = int(ha["t_offsets"][loc_ti + 1] - ha["t_offsets"][loc_ti])
            per_q_hits[qi].append({
                "qseqid": q_names[qi], "sseqid": blk.names[loc_ti],
                "pident": 100.0 * n_id / max(1, alen),
                "length": alen, "mismatch": n_mm, "gapopen": n_go,
                "qstart": qs_1b, "qend": qe_1b, "sstart": t0, "send": t1,
                "evalue": ev, "bitscore": bits,
                "qlen": ql, "slen": sl,
                "qcovhsp": 100.0 * (qe_1b - qs_1b + 1) / max(1, ql),
                "frames": "0",
            })
    t_accum["t_evalue_s"] += time.perf_counter() - t3
    return per_q_hits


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
    return_hits: bool = True,
    quiet: bool = False,
    return_stats: bool = False,
):
    """Streaming, block-sharded protein-to-protein PARALLAX blastp using native stride-1 DP/TB."""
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
            q_bias = compute_3di_comp_bias_cpu(s_offsets, q_aa_flat, q_3di_flat, MAT3DI_NATS, 20, 0.95, 1)
            t_accum["t_encode_s"] += time.perf_counter() - te0


            q_gpu = None
            if use_gpu and len(q_aa_flat) > 0:
                torch.cuda.set_device(dev.index if dev.index is not None else torch.cuda.current_device())
                torch.cuda.empty_cache()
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

            chunk_hits: list[list[dict]] = [[] for _ in range(Nq)]
            multi_block = len(idx.blocks) > 1
            for blk in idx.blocks:
                bh = _blastp_chunk_against_block(
                    q_names, q_aa_lens, s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias,
                    q_pooled, blk, idx, models, evalue, max_target_seqs,
                    use_joint_channel, use_dense_prefilter, use_layer2_comp, use_layer3_rev, q_gpu, use_gpu, t_accum,
                    q_3di_prof=q_3di_prof,
                    sub_info=sub_info_bp,
                )
                for qi in range(Nq):
                    if bh[qi]:
                        chunk_hits[qi].extend(bh[qi])
                if multi_block:
                    blk.release_transient()

            for qi in range(Nq):
                if not chunk_hits[qi]:
                    continue
                chunk_hits[qi].sort(key=lambda x: (x["evalue"], -x["bitscore"]))
                for h in chunk_hits[qi][:max_target_seqs]:
                    line = format_hit_line(h, cols)
                    n_hits_written += 1
                    if out_fh is not None:
                        out_fh.write(line + "\n")
                    if keep_lines_in_mem:
                        out_lines.append(line)
            del q_gpu, chunk_hits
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
