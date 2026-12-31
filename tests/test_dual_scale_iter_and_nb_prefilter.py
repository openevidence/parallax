"""Behavioral, algebraic, and CPU/NumPy parity tests for Dual-Scale KA-Root Iterative Profiles & Posterior-Neighborhood Prefilter (ABI 20)."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from parallax import _host_arrays as ha, _iterative as it, dp, prefilter as pf
from parallax._native_loader import NATIVE_ABI_VERSION
from parallax._tok_manifold import load_default_token_manifold
from parallax.tables import (
    BLOSUM62_NATS,
    EXP_KA_MAT3DI_NATS,
    H_3DI_SHANNON,
    LAM_3DI_KA_ROOT,
    MAT3DI_NATS,
    NB_DROP_KA_INT8,
    NB_MIN_INFO_NATS,
    PROF_3DI_SCALE,
)


def test_ka_unit_root_conservation_and_derived_shannon_neighborhood_parameters():
    """Verify LAM_3DI_KA_ROOT solves exp(lam0 * M) @ pi0 == 1 and conserves KA null expectation for arbitrary soft-c256 mixtures."""
    assert NATIVE_ABI_VERSION == 27
    assert ha.ARRAYS_ABI_VERSION == 13
    pi0, _, _ = dp.derive_3di_ka_equilibrium(MAT3DI_NATS)
    row_sums = EXP_KA_MAT3DI_NATS @ pi0
    np.testing.assert_allclose(row_sums, np.ones(20), rtol=0.0, atol=1e-11)

    h_expected = -float(np.sum(pi0 * np.log(pi0)))
    assert abs(H_3DI_SHANNON - h_expected) < 1e-12
    assert NB_DROP_KA_INT8 == int(round(float(PROF_3DI_SCALE) * H_3DI_SHANNON / LAM_3DI_KA_ROOT))
    assert abs(NB_MIN_INFO_NATS - 2.0 * H_3DI_SHANNON) < 1e-12

    tm = load_default_token_manifold()
    assert tm is not None
    rng = np.random.default_rng(20261226)
    weights = rng.dirichlet(np.ones(8))
    vq_ids = rng.integers(0, 256, size=8)
    p_mix = (weights[:, None] * tm.c256_f32[vq_ids].astype(np.float64)).sum(axis=0)
    p_mix /= p_mix.sum()
    s_new = np.log(p_mix @ EXP_KA_MAT3DI_NATS) / LAM_3DI_KA_ROOT
    mgf_null = float(np.sum(pi0 * np.exp(LAM_3DI_KA_ROOT * s_new)))
    assert abs(mgf_null - 1.0) < 1e-5


def test_cpp_vs_numpy_dual_scale_profile_and_repaired_token_preservation():
    """Verify OpenMP C++ henikoff_dual_profiles_batch_cpp matches NumPy _henikoff_sparse_dual_profile_np and preserves frameshift-repaired tokens."""
    tm = load_default_token_manifold()
    assert tm is not None
    rng = np.random.default_rng(7711)
    L = 36
    q_aa = rng.integers(0, 20, size=L, dtype=np.uint8)
    q_3di = rng.integers(0, 20, size=L, dtype=np.uint8)
    q_prof = np.clip(np.rint(MAT3DI_NATS[q_3di, :20] * PROF_3DI_SCALE), -127, 127).astype(np.int8)
    q_conf = rng.uniform(0.55, 0.92, size=L).astype(np.float32)
    z_raw = rng.normal(size=(L, 64))
    z_raw /= np.linalg.norm(z_raw, axis=1, keepdims=True)
    q_z = np.clip(np.rint(z_raw * 127.0), -127, 127).astype(np.int8)
    q_enc = np.ones(L, dtype=np.uint8)

    qp_l, ta_l, ts_l, cp_l, tc_l, vq_l, pq4_l, hts_l = [], [], [], [], [], [], [], []
    col_off = [0]
    np_intervals = []
    for m in range(3):
        cols = np.arange(4 + m * 2, 28, dtype=np.int32)
        ta = rng.integers(0, 20, size=len(cols), dtype=np.uint8)
        ts = rng.integers(0, 20, size=len(cols), dtype=np.uint8)
        tc = rng.uniform(0.60, 0.95, size=len(cols)).astype(np.float32)
        wt = float(0.85 - 0.2 * m)
        cp = (tc * wt).astype(np.float32)
        vq = rng.integers(0, 256, size=len(cols), dtype=np.uint8)
        pq4 = rng.integers(-2**31, 2**31 - 1, size=len(cols), dtype=np.int32)
        hts = np.ones(len(cols), dtype=np.uint8)
        qp_l.append(cols); ta_l.append(ta); ts_l.append(ts); cp_l.append(cp); tc_l.append(tc)
        vq_l.append(vq); pq4_l.append(pq4); hts_l.append(hts)
        col_off.append(col_off[-1] + len(cols))
        np_intervals.append((cols, ta.astype(int), ts.astype(int), cp.astype(np.float64), tc.astype(np.float64), vq, pq4, hts))

    out_3di_c = np.empty(L, dtype=np.uint8)
    out_prof_c = np.empty((L, 20), dtype=np.int8)
    out_conf_c = np.empty(L, dtype=np.float32)
    out_upd_c = np.zeros(L, dtype=np.uint8)
    out_z_c = q_z.copy()
    out_tc_c = q_conf.copy()
    out_te_c = np.zeros(L, dtype=np.uint8)
    rep_mask = np.zeros(L, dtype=np.uint8)
    rep_mask[10:15] = 1

    ok = ha.henikoff_dual_profiles_batch_fast(
        np.array([0], dtype=np.int64), np.array([L], dtype=np.int32), np.array([0], dtype=np.int64),
        np.array([0, 3], dtype=np.int32), np.array(col_off, dtype=np.int64),
        np.concatenate(qp_l), np.concatenate(ta_l), np.concatenate(ts_l), np.concatenate(cp_l), np.concatenate(tc_l),
        np.concatenate(vq_l), np.concatenate(pq4_l), np.concatenate(hts_l),
        q_aa, q_3di, q_prof, q_conf,
        EXP_KA_MAT3DI_NATS, float(LAM_3DI_KA_ROOT), float(PROF_3DI_SCALE),
        out_3di_c, out_prof_c, out_conf_c, out_upd_c,
        q_z=q_z, q_tok_enc=q_enc, rep_mask=rep_mask,
        c256_f32=tm.c256_f32, pq_cb_f32=tm.pq_cb,
        mu_conf_rev=float(tm.mu_conf_rev), c_cal_val=0.72,
        out_z=out_z_c, out_tok_conf=out_tc_c, out_tok_enc=out_te_c,
    )
    assert ok is True

    pos_n, st_n, pr_n, cf_n, zn_n, _, _ = it._henikoff_sparse_dual_profile_np(
        q_aa, q_3di, q_prof, q_conf, np_intervals,
        q_z_sl=q_z, q_tok_enc_sl=q_enc,
        c256_f32=tm.c256_f32, pq_cb_f32=tm.pq_cb,
        mu_conf_rev=float(tm.mu_conf_rev), c_cal_val=0.72,
    )
    np.testing.assert_array_equal(out_3di_c[pos_n], st_n)
    assert int(np.max(np.abs(out_prof_c[pos_n].astype(int) - pr_n.astype(int)))) <= 1
    np.testing.assert_array_equal(out_z_c[10:15], q_z[10:15])
    non_rep = rep_mask[pos_n] == 0
    assert np.any(non_rep) and not np.array_equal(out_z_c[pos_n[non_rep]], q_z[pos_n[non_rep]])
    assert int(np.max(np.abs(out_z_c[pos_n[non_rep]].astype(int) - zn_n[non_rep].astype(int)))) <= 1


def test_posterior_neighborhood_prefilter_recovers_split_posterior_short_read_and_cpu_gpu_parity():
    """A 45-AA short read whose 3Di argmax differs at 1 position in every 5-mer window is missed by argmax-only seeding but recovered identically by CPU (and GPU when present) nb_only=True."""
    rng = np.random.default_rng(50150)
    n_t = 32
    L_t = 60
    t_off = np.arange(0, (n_t + 1) * L_t, L_t, dtype=np.int64)
    t_aa = rng.integers(0, 20, size=n_t * L_t, dtype=np.uint8)
    t_3di = rng.integers(0, 20, size=n_t * L_t, dtype=np.uint8)
    t_bias = np.zeros(n_t * L_t, dtype=np.uint8)

    L_q = 45
    true_3di = np.array([(3 * i + 7) % 20 for i in range(L_q)], dtype=np.uint8)
    t_3di[17 * L_t + 5 : 17 * L_t + 5 + L_q] = true_3di
    q_aa = ((t_aa[17 * L_t + 5 : 17 * L_t + 5 + L_q] + 7) % 20).astype(np.uint8)

    q_3di = true_3di.copy()
    q_prof = np.clip(np.rint(MAT3DI_NATS[true_3di, :20] * PROF_3DI_SCALE), -127, 127).astype(np.int8)
    for p in range(2, L_q, 3):
        alt = int((int(true_3di[p]) + 1) % 20)
        q_3di[p] = alt
        top_v = int(np.max(q_prof[p]))
        q_prof[p, alt] = min(127, top_v + 1)
        q_prof[p, int(true_3di[p])] = top_v

    q_off = np.array([0, L_q], dtype=np.int64)
    q_al = np.full(L_q, 0.55, dtype=np.float32)
    q_bi = np.zeros(L_q, dtype=np.float32)
    wq = np.array([0], dtype=np.int32)
    wo = np.array([0], dtype=np.int32)
    wl = np.array([L_q], dtype=np.int32)

    sp = pf.choose_block_seed_params(int(t_off[-1]))
    csr = pf.build_block_seed_csr(t_off, t_aa, t_3di, seed_params=sp)

    ids_ex, _ = pf.prefilter_unified_fast(
        wq, wo, wl, q_off, q_aa, q_3di, q_al, q_bi,
        t_off, t_aa, t_3di, t_bias, BLOSUM62_NATS, MAT3DI_NATS, pf.AA_TO_M11,
        *(csr[f"{nm}_{fd}"] for nm in ("m6", "m6s", "m6a", "m6b", "d5", "d5s") for fd in ("ind", "t", "p")),
        n_t, 8, sp[4], 4.2, True, True, sp[0], sp[1], sp[2], sp[3], q_stride=1,
        q_3di_prof_flat=q_prof, nb_only=False,
    )
    assert 17 not in set(ids_ex[0].tolist())

    ids_nb_cpu, sc_nb_cpu = pf.prefilter_unified_fast(
        wq, wo, wl, q_off, q_aa, q_3di, q_al, q_bi,
        t_off, t_aa, t_3di, t_bias, BLOSUM62_NATS, MAT3DI_NATS, pf.AA_TO_M11,
        *(csr[f"{nm}_{fd}"] for nm in ("m6", "m6s", "m6a", "m6b", "d5", "d5s") for fd in ("ind", "t", "p")),
        n_t, 8, sp[4], 4.2, False, True, sp[0], sp[1], sp[2], sp[3], q_stride=1,
        q_3di_prof_flat=q_prof, nb_only=True,
    )
    assert int(ids_nb_cpu[0, 0]) == 17

    if torch.cuda.is_available() and pf._HAS_CUDA_CSR:
        dev = torch.device("cuda:0")
        t_gpu = {
            "t_offsets": torch.from_numpy(t_off).to(dev),
            "t_aa": torch.from_numpy(t_aa).to(dev),
            "t_3di": torch.from_numpy(t_3di).to(dev),
            "t_bias": torch.from_numpy(t_bias).to(dev),
        }
        q_gpu = {
            "s_offsets": torch.from_numpy(q_off).to(dev),
            "q_aa": torch.from_numpy(q_aa).to(dev),
            "q_3di": torch.from_numpy(q_3di).to(dev),
            "q_alpha": torch.from_numpy(q_al).to(dev),
            "q_bias": torch.from_numpy(q_bi).to(dev),
            "q_3di_prof": torch.from_numpy(q_prof).to(dev),
        }
        csr_gpu = pf.build_block_seed_csr_cuda(t_gpu, 128 * 1024 * 1024, 1, sp)
        rvq_dummy = np.zeros((4, 16, 20), dtype=np.float32)
        ids_nb_gpu, sc_nb_gpu = pf.prefilter_unified_cuda(
            wq, wo, wl, q_gpu, t_gpu, csr_gpu, rvq_dummy, BLOSUM62_NATS, MAT3DI_NATS,
            n_t, 8, sp[4], 4.2, False, True, sp[0], sp[1], sp[2], sp[3], q_stride=1, nb_only=True,
        )
        assert int(ids_nb_gpu[0, 0]) == 17
        np.testing.assert_allclose(sc_nb_gpu[0, 0], sc_nb_cpu[0, 0], rtol=1e-4, atol=1e-4)



def test_ka_half_w_23_and_symmetric_zero_centered_fold_gate():
    """Verify ka_pi0_v1 half_w = round(2 * N_eff) = 23 (zero-reindex v1.0.0 compatibility) and exact Q<->T reversed-fold gate zeroing."""
    from parallax._fold_manifold import _zero_center_query_fold_conf
    pi0, _, hw = dp.derive_3di_ka_equilibrium(MAT3DI_NATS)
    n_eff = float(np.exp(-np.sum(pi0 * np.log(pi0))))
    assert hw == int(round(2.0 * n_eff)) == 23
    tm = load_default_token_manifold()
    assert tm is not None and tm.half_w_ka == 23

    cf_in = np.array([tm.mu_conf_rev, 0.5 * (tm.mu_conf_rev + 0.72), 0.72, 0.90], dtype=np.float64)
    cf_zc = _zero_center_query_fold_conf(cf_in, 0.72, True)
    gates = np.minimum(1.0, np.maximum(0.0, cf_zc) / 0.72)
    np.testing.assert_allclose(gates, np.array([0.0, 0.5, 1.0, 1.0]), atol=1e-12)


def test_v110_extraction_fixes_uint32_gather_repmask_multilocus_and_blastx_coherence():
    """Regression proofs for Fix 1 (blastx vMF coherence damping), Fix 3 (uint32 pq4 C++ gather, rep_mask init, multi-locus out_tok_enc)."""
    tm = load_default_token_manifold()
    assert tm is not None

    # Fix 3a: uint32 t_tok_pq4 (real ParallaxBlock dtype) MUST execute native C++ gather_aligned_dual_columns_fast!
    off = np.array([0, 6], dtype=np.int64)
    aa = np.array([1, 2, 3, 4, 5, 6], dtype=np.uint8)
    st = np.array([0, 1, 2, 3, 4, 5], dtype=np.uint8)
    lut = np.ones(8, dtype=np.float32)
    vq = np.array([10, 20, 30, 40, 50, 60], dtype=np.uint8)
    pq4_u32 = np.array([0x01020304, 0x80010203, 0xFFFFFFFF, 17, 42, 99], dtype=np.uint32)
    res_u32 = ha.gather_aligned_dual_columns_fast(
        np.array([0], dtype=np.int32), off, aa, st, lut, vq, pq4_u32,
        np.array([0, 6], dtype=np.int64), np.array([0, 6], dtype=np.int64),
        np.arange(6, dtype=np.int32), np.arange(6, dtype=np.int32),
    )
    assert res_u32 is not None, "uint32 t_tok_pq4 fell back to None instead of native C++ gather!"
    np.testing.assert_array_equal(res_u32[5].view(np.uint32), pq4_u32)

    # Fix 3b: henikoff_dual_profiles_batch_cpp MUST initialize non-rep_mask rows of out_z from q_z!
    L = 8
    q_aa = np.zeros(L, dtype=np.uint8)
    q_3di = np.zeros(L, dtype=np.uint8)
    q_prof = np.zeros((L, 20), dtype=np.int8)
    q_conf = np.full(L, 0.9, dtype=np.float32)
    q_z = np.full((L, 64), 11, dtype=np.int8)
    q_enc = np.ones(L, dtype=np.uint8)
    rep_mask = np.zeros(L, dtype=np.uint8); rep_mask[2] = 1
    out_z = np.full((L, 64), 77, dtype=np.int8)
    out_z[2] = 33
    out_3di = np.zeros(L, dtype=np.uint8)
    out_prof = np.zeros((L, 20), dtype=np.int8)
    out_conf = np.zeros(L, dtype=np.float32)
    out_tconf = np.zeros(L, dtype=np.float32)
    out_tenc = np.zeros(L, dtype=np.uint8)
    ok_cpp = ha.henikoff_dual_profiles_batch_fast(
        np.array([0], dtype=np.int64), np.array([L], dtype=np.int32), np.array([0], dtype=np.int64),
        np.array([0, 0], dtype=np.int32), np.array([0], dtype=np.int64),
        np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.uint8),
        np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32),
        np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint8),
        q_aa, q_3di, q_prof, q_conf,
        EXP_KA_MAT3DI_NATS, LAM_3DI_KA_ROOT, 16.0,
        out_3di, out_prof, out_conf, None,
        q_z=q_z, q_tok_enc=q_enc, rep_mask=rep_mask,
        c256_f32=tm.c256_f32, pq_cb_f32=tm.pq_cb,
        mu_conf_rev=float(tm.mu_conf_rev), c_cal_val=0.72,
        out_z=out_z, out_tok_conf=out_tconf, out_tok_enc=out_tenc,
    )
    assert ok_cpp
    np.testing.assert_array_equal(out_z[2], np.full(64, 33, dtype=np.int8))
    np.testing.assert_array_equal(out_z[0], np.full(64, 11, dtype=np.int8))

    # Fix 3c: multi-locus _write_footprints leaves out_tok_enc == 0 on legacy (hts == 0) pools!
    pools = [(np.array([0, 1], dtype=np.int32), np.array([1, 2], dtype=np.uint8),
              np.array([0, 1], dtype=np.uint8), np.array([0.9, 0.9], dtype=np.float32))]
    traced = {(0, 0): (0, 0, 2), (0, 1): (0, 0, 2)}
    jobs = [(0, L, 0, [[((0, 0), 1.0)], [((0, 1), 1.0)]])]
    out_tenc_ml = np.zeros(L, dtype=np.uint8)
    it._write_footprints(
        jobs, traced, pools, (q_aa, q_3di, q_prof, q_conf),
        (out_3di.copy(), out_prof.copy(), out_conf.copy(), np.zeros(L, dtype=np.uint8)),
        tok_ctx={
            "tm": tm, "c_cal": 0.72, "q_z_orig": q_z, "q_tok_enc_orig": q_enc,
            "rep_mask": None, "out_z": q_z.copy(), "out_tok_conf": q_conf.copy(), "out_tok_enc": out_tenc_ml,
        },
    )
    assert int(out_tenc_ml.sum()) == 0

    # Fix 1: antipodal seeds in _write_footprints (as called by build_blastx_round_profiles) damp out_tok_conf -> phi_u8 == 0!
    cb = tm.pq_cb
    z0 = np.concatenate([cb[s, 0] for s in range(4)])
    z0_n = z0 / max(1e-8, float(np.linalg.norm(z0)))
    anti_codes = [int(np.argmin(cb[s] @ z0_n[s*16:(s+1)*16])) for s in range(4)]
    c_pos = np.int32(0)
    c_neg = np.uint32((anti_codes[0]) | (anti_codes[1] << 8) | (anti_codes[2] << 16) | (anti_codes[3] << 24)).view(np.int32)
    z_q_zero = np.zeros((L, 64), dtype=np.int8)
    pools_anti = [(
        np.array([0], dtype=np.int32), np.array([1], dtype=np.uint8), np.array([0], dtype=np.uint8),
        np.array([0.95], dtype=np.float32), np.array([0], dtype=np.uint8),
        np.array([c_pos], dtype=np.int32), np.array([1], dtype=np.uint8),
    ), (
        np.array([0], dtype=np.int32), np.array([1], dtype=np.uint8), np.array([0], dtype=np.uint8),
        np.array([0.95], dtype=np.float32), np.array([0], dtype=np.uint8),
        np.array([c_neg], dtype=np.int32), np.array([1], dtype=np.uint8),
    )]
    tr_anti = {(0, 0): (0, 0, 1), (0, 1): (1, 0, 1)}
    out_tconf_anti = q_conf.copy()
    out_z_anti = z_q_zero.copy()
    it._write_footprints(
        [(0, L, 0, [[((0, 0), 1.0), ((0, 1), 1.0)]])], tr_anti, pools_anti,
        (q_aa, q_3di, q_prof, q_conf),
        (out_3di.copy(), out_prof.copy(), out_conf.copy(), np.zeros(L, dtype=np.uint8)),
        tok_ctx={
            "tm": tm, "c_cal": 0.72, "q_z_orig": z_q_zero, "q_tok_enc_orig": np.zeros(L, dtype=np.uint8),
            "rep_mask": None, "out_z": out_z_anti, "out_tok_conf": out_tconf_anti, "out_tok_enc": np.zeros(L, dtype=np.uint8),
        },
    )
    assert out_tconf_anti[0] < 0.70, f"Expected coherence-damped tok_conf < 0.70, got {out_tconf_anti[0]}"


def test_projected_csr_nb_only_gpu_exact_parity():
    """Fix 5 regression proof: GPU _projected_csr(..., nb_only=True) matches full paged prefilter_unified_cuda(..., nb_only=True) bit-for-bit."""
    import torch
    from parallax import prefilter as pf
    if not torch.cuda.is_available() or not pf._HAS_CUDA_CSR or pf._MARK_QUERY_PROF is None:
        pytest.skip("CUDA projected CSR nb_only kernel required")
    rng = np.random.default_rng(12345)
    Nq, Nt = 6, 40
    q_lens = rng.integers(35, 65, size=Nq, dtype=np.int32)
    t_lens = rng.integers(35, 65, size=Nt, dtype=np.int32)
    q_off = np.zeros(Nq + 1, dtype=np.int64); np.cumsum(q_lens, out=q_off[1:])
    t_off = np.zeros(Nt + 1, dtype=np.int64); np.cumsum(t_lens, out=t_off[1:])
    Lq, Lt = int(q_off[-1]), int(t_off[-1])
    q_aa = rng.integers(0, 20, size=Lq, dtype=np.uint8)
    q_3di = rng.integers(0, 20, size=Lq, dtype=np.uint8)
    t_aa = rng.integers(0, 20, size=Lt, dtype=np.uint8)
    t_3di = rng.integers(0, 20, size=Lt, dtype=np.uint8)
    q_prof = np.rint(MAT3DI_NATS[q_3di] * 16.0).clip(-127, 127).astype(np.int8)
    # Plant 20-AA homologous segment into targets 3 & 11 with ONLY 1-sub / 2-sub 3Di neighbor 5-mers (zero exact 5-mer!)
    for ti_p, subs in ((3, {2}), (11, {1, 3})):
        tb = int(t_off[ti_p]) + 5
        t_aa[tb:tb + 20] = q_aa[5:25]
        t_3di[tb:tb + 20] = (q_3di[5:25] + 7) % 20  # break exact 5-mers outside the planted 5-mer
        for c in range(5):
            p = 10 + c
            s0 = int(q_3di[p])
            s1 = (s0 + 1) % 20
            q_prof[p, :] = -60
            q_prof[p, s0] = 60
            q_prof[p, s1] = 52
            t_3di[tb + 5 + c] = s1 if c in subs else s0
    t_3di_packed = (t_3di | (7 << 5)).astype(np.uint8)
    q_al = np.full(Lq, 0.7, dtype=np.float32)
    q_bi = np.zeros(Lq, dtype=np.float32)
    t_bi = np.zeros(Lt, dtype=np.uint8)
    dev = torch.device("cuda:0")
    q_gpu = {
        "s_offsets": torch.from_numpy(q_off).to(dev),
        "q_aa": torch.from_numpy(q_aa).to(dev),
        "q_3di": torch.from_numpy(q_3di).to(dev),
        "q_alpha": torch.from_numpy(q_al).to(dev),
        "q_bias": torch.from_numpy(q_bi).to(dev),
        "q_3di_prof": torch.from_numpy(q_prof).to(dev),
    }
    t_gpu = {
        "t_offsets": torch.from_numpy(t_off).to(dev),
        "t_aa": torch.from_numpy(t_aa).to(dev),
        "t_3di": torch.from_numpy(t_3di_packed).to(dev),
        "t_bias": torch.from_numpy(t_bi).to(dev),
    }
    params = pf.choose_block_seed_params(Lt)
    wm, nm, w3, n3, _max_df = params
    stride = 1
    csr_full = pf.build_block_seed_csr_cuda(t_gpu, 256 * 1024 * 1024, stride, params, _channels=(False, True))
    assert csr_full is not None
    wq = np.arange(Nq, dtype=np.int32)
    wo = np.zeros(Nq, dtype=np.int32)
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
    ids_full, sc_full = pf.prefilter_unified_cuda(
        wq, wo, q_lens, q_gpu, t_gpu, csr_full, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
        Nt, 16, 10000, 0.0, False, True, wm, nm, w3, n3, 1, nb_only=True,
    )
    assert (ids_full[0] == 3).any() and (ids_full[0] == 11).any(), f"Expected planted neighbor hits 3 & 11, got {ids_full[0]}"
    plan = {
        "parameters": params,
        "stride": stride,
        "shard_bytes": 256 * 1024 * 1024,
        "aa2m11": csr_full["aa2m11"],
        "exclusions": [torch.zeros(nm if i < 4 else n3, dtype=torch.bool, device=dev) for i in range(6)],
    }
    res_proj = pf._projected_search(
        (wq, wo, q_lens), q_gpu, t_gpu, plan, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
        16, 10000, 0.0, False, True, 1, False, nb_only=True,
    )
    assert res_proj is not None
    ids_proj, sc_proj = res_proj
    np.testing.assert_array_equal(ids_proj, ids_full)
    np.testing.assert_array_equal(sc_proj, sc_full)


def test_r2_blocker1_multilocus_early_returns_are_7_tuples():
    """Kills v1.1.0 R1 (d04860db): all 3 early returns in _henikoff_sparse_dual_profile_np must return 7-tuples."""
    from parallax import _iterative as it

    L = 6
    q_aa = np.array([1, 2, 3, 4, 5, 6], dtype=np.uint8)
    q_3di = np.array([0, 1, 2, 3, 4, 5], dtype=np.uint8)
    q_prof = np.zeros((L, 20), dtype=np.int8)
    q_conf = np.ones(L, dtype=np.float32)

    # Branch 1: empty seed_intervals_ext
    out1 = it._henikoff_sparse_dual_profile_np(q_aa, q_3di, q_prof, q_conf, [])
    assert len(out1) == 7 and out1[6] is None

    # Branch 2: all seed hits filtered out (cp == 0)
    bad_seed = (
        np.array([0, 1], dtype=np.int32), np.array([1, 2], dtype=np.uint8),
        np.array([0, 1], dtype=np.uint8), np.array([0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0], dtype=np.float32), np.array([0, 0], dtype=np.uint8),
        np.array([0, 0], dtype=np.uint32), np.array([0, 0], dtype=np.uint8),
    )
    out2 = it._henikoff_sparse_dual_profile_np(q_aa, q_3di, q_prof, q_conf, [bad_seed])
    assert len(out2) == 7 and out2[6] is None

    # Branch 3: passes cp > 1e-6 filter, but fam_sum <= 1e-9 (2000 cols -> uh = 2.5e-4 -> wh_eff = 5e-10 <= 1e-9)
    L_big = 2000
    q_aa_b = np.ones(L_big, dtype=np.uint8)
    q_3di_b = np.zeros(L_big, dtype=np.uint8)
    q_prof_b = np.zeros((L_big, 20), dtype=np.int8)
    q_conf_b = np.ones(L_big, dtype=np.float32)
    qp_b = np.arange(L_big, dtype=np.int32)
    ta_b = np.full(L_big, 2, dtype=np.uint8)
    ts_b = np.zeros(L_big, dtype=np.uint8)
    cp_b = np.full(L_big, 2e-6, dtype=np.float32)
    big_seed = (qp_b, ta_b, ts_b, cp_b, cp_b, ts_b, np.zeros(L_big, dtype=np.uint32), ts_b)
    out3 = it._henikoff_sparse_dual_profile_np(q_aa_b, q_3di_b, q_prof_b, q_conf_b, [big_seed])
    assert len(out3) == 7 and out3[6] is None


def test_r2_blocker2_niters3_orig_qz_and_numba_nb_only_fallback(monkeypatch):
    """Kills v1.1.0 R1 (d04860db): (a) prefilter_unified_fast nb_only=True with _FAST_PREF_LIB=None returns empty (-1, 0); (b) build_blastp_round_profiles_columnar passes immutable q_tok_orig['q_z_i8'] into henikoff_dual_profiles_batch_fast."""
    from parallax import prefilter as pf
    from parallax import _iterative as it

    # Part A: Numba fallback when _FAST_PREF_LIB is None and nb_only=True
    monkeypatch.setattr(pf, "_FAST_PREF_LIB", None)
    called_numba = []
    monkeypatch.setattr(pf, "prefilter_unified_numba", lambda *a, **kw: called_numba.append(1))
    z_i32 = np.zeros(2, dtype=np.int32)
    z_i64 = np.array([0, 4], dtype=np.int64)
    z_u8 = np.zeros(4, dtype=np.uint8)
    z_f32 = np.zeros(4, dtype=np.float32)
    z_u32 = np.zeros(1, dtype=np.uint32)
    z_m = np.zeros((20, 20), dtype=np.float32)
    ct, cs = pf.prefilter_unified_fast(
        z_i32, z_i32, z_i32, z_i64, z_u8, z_u8, z_f32, z_f32,
        z_i64, z_u8, z_u8, z_u8, z_m, z_m, np.zeros(22, dtype=np.uint8),
        z_i32, z_i32, z_u32, z_i32, z_i32, z_u32, z_i32, z_i32, z_u32, z_i32, z_i32, z_u32,
        z_i32, z_i32, z_u32, z_i32, z_i32, z_u32,
        1, 8, 100, 4.2, True, True, 6, 1, 5, 1, 1, nb_only=True,
    )
    assert not called_numba and ct.shape == (2, 8) and np.all(ct == -1) and np.all(cs == 0.0)

    # Part B: Behavioral check that _ProfileColumns path in build_blastp_round_profiles_columnar passes q_tok_orig['q_z_i8'] (not mutated q_tok_p3['q_z_i8'])
    seen_qz = []
    def spy_henikoff(*args, **kwargs):
        seen_qz.append(kwargs.get("q_z"))
        return True

    cols = (
        np.array([0, 1], dtype=np.int32), np.array([1, 2], dtype=np.uint8),
        np.array([0, 1], dtype=np.uint8), np.array([1.0, 1.0], dtype=np.float32),
        np.array([0, 1], dtype=np.uint8), np.array([0, 0], dtype=np.uint32),
        np.array([1, 1], dtype=np.uint8),
    )
    class _DummyModels:
        tok_manifold = load_default_token_manifold()
        c_cal = 0.6901
        rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)

    class _DummyBlk:
        n_targets = 1
        t_lens = np.array([6], dtype=np.int32)
        t_offsets = np.array([0, 6], dtype=np.int64)
        t_aa = np.full(6, 2, dtype=np.uint8)
        def get_seq_digests_u64(self): return (np.array([222], np.uint64), np.array([333], np.uint64))
        def _target_views(self):
            return {"t_offsets": np.array([0, 6], np.int64), "t_aa": np.ones(6, np.uint8),
                    "t_3di": np.zeros(6, np.uint8), "t_bias": np.zeros(6, np.uint8),
                    "t_p3_vq": np.zeros(6, np.uint8), "t_tok_pq4": np.zeros(6, np.uint32),
                    "t_tok_bias": np.zeros(6, np.uint8), "t_has_tok": True}

    class _DummyIdx:
        n_blocks = 1
        blocks = [_DummyBlk()]
        has_tok_store = True
        def block_targets(self, b): return self.blocks[b]._target_views()

    monkeypatch.setattr(it, "henikoff_dual_profiles_batch_fast", spy_henikoff)
    monkeypatch.setattr(it, "_run_box_tracebacks_by_block", lambda *a, **kw: it._ProfileColumns(np.array([0, 2], np.int64), cols))
    L = 6
    q_orig_z = np.full((L, 64), 7, dtype=np.int8)
    q_cur_z  = np.full((L, 64), 99, dtype=np.int8)
    q_tok_orig = {"q_z_i8": q_orig_z, "q_phi_u8": np.full(L, 255, np.uint8), "q_tok_bias_u8": np.zeros(L, np.uint8)}
    q_tok_cur  = {"q_z_i8": q_cur_z,  "q_phi_u8": np.full(L, 255, np.uint8), "q_tok_bias_u8": np.zeros(L, np.uint8)}
    it.build_blastp_round_profiles_columnar(
        active_q_indices=[0],
        q_names_all=["q0"],
        fpq=np.array([0], dtype=np.int32),
        b_ids_arr=np.array([0], dtype=np.int32),
        fpt=np.array([0], dtype=np.int32),
        f_ev=np.array([1e-10], dtype=np.float64),
        f_bits=np.array([80.0], dtype=np.float32),
        tb_all=np.array([[0, L - 1, 0, L - 1, 0, 0, L, 0]], dtype=np.int32),
        all_names=(["t0"],),
        max_target_seqs_user=10,
        prev_seed_sigs=None,
        s_offsets_orig=np.array([0, L], dtype=np.int64),
        q_aa_orig=np.ones(L, dtype=np.uint8),
        q_3di_orig=np.zeros(L, dtype=np.uint8),
        q_prof_orig=np.zeros((L, 20), dtype=np.int8),
        q_conf_orig=np.ones(L, dtype=np.float32),
        q_alpha_orig=np.ones(L, dtype=np.float32),
        q_bias_cur=np.zeros(L, dtype=np.float32),
        q_prof_cur=np.zeros((L, 20), dtype=np.int8),
        q_3di_cur=np.zeros(L, dtype=np.uint8),
        idx=_DummyIdx(),
        models=_DummyModels(),
        inclusion_evalue=1e-3,
        n_rounds_total=3,
        rvq_lut=np.ones(8, dtype=np.float32),
        seed_guar_by_q=None,
        q_digests_u64=(np.array([111], np.uint64), np.array([111], np.uint64)),
        use_gpu=False,
        q_tok_p3=q_tok_cur,
        q_tok_orig=q_tok_orig,
    )
    assert len(seen_qz) == 1 and seen_qz[0] is q_orig_z

def test_r2_blocker3_non_paged_gpu_csr_nb_only_falls_back_to_cpu():
    """Kills v1.1.0 R1 (d04860db): _block_prefilter with nb_only=True on a non-paged GPU CSR must fall back to CPU host instead of raising RuntimeError."""
    from parallax import engine

    class _DummyBlock:
        n_targets = 4
        def get_transient_csr(self, **kw):
            z = np.zeros(2, dtype=np.int32); zu = np.zeros(2, dtype=np.uint32)
            d = {}
            for nm in ("m6", "m6s", "m6a", "m6b", "d5", "d5s"):
                d[f"{nm}_ind"] = z; d[f"{nm}_t"] = z; d[f"{nm}_p"] = zu
            d.update(max_df=100, w_m11=6, n_m11_keys=1, w_3di=5, n_3di_keys=1)
            return d
        def _target_views(self):
            return {"t_offsets": np.zeros(5, np.int64), "t_aa": np.zeros(4, np.uint8),
                    "t_3di": np.zeros(4, np.uint8), "t_bias": np.zeros(4, np.uint8)}

    class _DummyModels:
        rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)

    host_called = []
    def fake_host(*args, **kwargs):
        host_called.append(kwargs)
        return np.full((1, 4), -1, dtype=np.int32), np.zeros((1, 4), dtype=np.float32)

    legacy_csr_gpu = {"max_df": 100, "w_m11": 6, "n_m11_keys": 1, "w_3di": 5, "n_3di_keys": 1}
    q_gpu = {"q_alpha": np.zeros(4, np.float32), "q_3di_prof": np.zeros((4, 20), np.int8)}
    t_gpu = {"t_offsets": np.zeros(5, np.int64)}
    windows = (np.zeros(1, np.int32), np.zeros(1, np.int32), np.ones(1, np.int32))
    host_query = (np.array([0, 4], np.int64), np.zeros(4, np.uint8), np.zeros(4, np.uint8),
                  np.zeros(4, np.float32), np.zeros(4, np.float32))
    ids, sc = engine._block_prefilter(
        _DummyBlock(), _DummyModels(), windows, host_query,
        q_gpu=q_gpu, t_gpu=t_gpu, csr_gpu=legacy_csr_gpu,
        top_k=4, use_aa=True, use_3di=True, stride=1,
        host=fake_host, nb_only=True,
    )
    assert len(host_called) == 1 and ids.shape == (1, 4)
