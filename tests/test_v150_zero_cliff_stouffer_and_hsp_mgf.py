from __future__ import annotations

import math
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from parallax import _host_arrays, _native_loader
from parallax.dp import derive_3di_ka_equilibrium
from parallax.evalue import (
    solve_joint_product_mgf_ya_cuda,
    solve_joint_product_mgf_ya_fast,
)
from parallax.tables import AA_BG_PROBS, BLOSUM62_NATS, CALIBRATED_W_3DI_MAX, MAT3DI_NATS


def test_v140_abi_versions_and_zero_cliff_ka_relative_entropy_window():
    """Verify ABI 24/11/13 and exact 12-order-of-magnitude scale invariance of w_KA = round(N_eff / H_rel) == 23."""
    assert _native_loader.NATIVE_ABI_VERSION == 27
    assert _host_arrays.ARRAYS_ABI_VERSION == 13

    pi0, mu0, hw = derive_3di_ka_equilibrium(MAT3DI_NATS)
    assert len(pi0) == 20
    assert math.isclose(float(pi0.sum()), 1.0, rel_tol=1e-6)
    assert mu0 < 0.0
    assert hw == 23
    # Verify exact scale invariance M -> c*M across 12 orders of magnitude (fails on v1.3.2 for c=0.1, 25.0, 1e-6, 1e6!).
    for c_scale in (1e-6, 1e-3, 0.1, 0.5, 1.0, 3.7, 25.0, 1e3, 1e6):
        pi_c, _, hw_c = derive_3di_ka_equilibrium(c_scale * MAT3DI_NATS)
        assert hw_c == 23, f"scale {c_scale} returned hw={hw_c}"
        assert float(np.max(np.abs(pi_c - pi0))) < 1e-6


def test_v140_zero_copy_joint_mgf_target_spans_and_oob_clamping(monkeypatch):
    """FIX-01: Verify zero-copy (pair_t_off, pair_t_len) parity across C++ == Numba (and CUDA), plus safe clamping on Lt==0 & OOB spans."""
    rng = np.random.default_rng(20261228)
    bg3, _, _ = derive_3di_ka_equilibrium(MAT3DI_NATS)

    q_lens = [90, 110, 84]
    t_lens = [150, 180, 120, 200, 0]  # includes empty target Lt == 0!
    q_off = np.zeros(len(q_lens) + 1, dtype=np.int64); np.cumsum(q_lens, out=q_off[1:])
    t_off = np.zeros(len(t_lens) + 1, dtype=np.int64); np.cumsum(t_lens, out=t_off[1:])
    tot_q, tot_t = int(q_off[-1]), int(t_off[-1])

    q_aa = rng.integers(0, 20, size=tot_q, dtype=np.uint8)
    q_3di = rng.integers(0, 20, size=tot_q, dtype=np.uint8)
    q_al = np.full(tot_q, CALIBRATED_W_3DI_MAX, dtype=np.float32)
    q_bi = rng.uniform(0.0, 0.8, size=tot_q).astype(np.float32)
    q_prof = rng.integers(-32, 32, size=(tot_q, 20), dtype=np.int8)

    t_aa = rng.integers(0, 20, size=tot_t, dtype=np.uint8)
    s1 = int(t_off[1])
    t_aa[s1 + 40 : s1 + 85] = rng.choice([0, 4, 7, 9, 17], size=45).astype(np.uint8)
    t_3di = (rng.integers(0, 20, size=tot_t, dtype=np.uint8) | (rng.integers(1, 7, size=tot_t, dtype=np.uint8) << 5)).astype(np.uint8)
    t_3di[s1 + 40 : s1 + 85] = (17 | (6 << 5))
    t_bi = rng.integers(0, 80, size=tot_t, dtype=np.uint8)
    t_rvq = rng.integers(0, 65535, size=tot_t, dtype=np.uint16)
    rvq_cb = rng.normal(0.0, 0.15, size=(4, 16, 20)).astype(np.float32)

    pq = np.array([0, 1, 2, 0, 1, 2], dtype=np.int32)
    pt = np.array([1, 1, 3, 0, 2, 1], dtype=np.int32)
    pqo = np.array([5, 10, 0, 12, 8, 5], dtype=np.int32)
    pql = np.array([45, 50, 60, 40, 55, 45], dtype=np.int32)
    pto = np.array([40, 40, 25, 10, 30, 40], dtype=np.int32)
    ptl = np.array([45, 45, 70, 80, 65, 45], dtype=np.int32)

    P = len(pq)
    ref_toff = np.zeros(P + 1, dtype=np.int64); np.cumsum(ptl, out=ref_toff[1:])
    tot_rt = int(ref_toff[-1])
    ref_taa = np.empty(tot_rt, dtype=np.uint8)
    ref_t3 = np.empty(tot_rt, dtype=np.uint8)
    ref_tbi = np.empty(tot_rt, dtype=np.uint8)
    ref_trvq = np.empty(tot_rt, dtype=np.uint16)
    for k in range(P):
        ts0 = int(t_off[pt[k]]) + int(pto[k])
        ts1 = ts0 + int(ptl[k])
        d0, d1 = int(ref_toff[k]), int(ref_toff[k + 1])
        ref_taa[d0:d1] = t_aa[ts0:ts1]
        ref_t3[d0:d1] = t_3di[ts0:ts1]
        ref_tbi[d0:d1] = t_bi[ts0:ts1]
        ref_trvq[d0:d1] = t_rvq[ts0:ts1]

    r_ref = solve_joint_product_mgf_ya_fast(
        pq, np.arange(P, dtype=np.int32), pqo, pql,
        q_off, q_aa, q_3di, q_al, q_bi,
        ref_toff, ref_taa, ref_t3, ref_tbi,
        BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS, bg3,
        is_protein=True, q_3di_prof_flat=q_prof, t_rvq_flat=ref_trvq, rvq_cb=rvq_cb,
    )
    r_cpp = solve_joint_product_mgf_ya_fast(
        pq, pt, pqo, pql,
        q_off, q_aa, q_3di, q_al, q_bi,
        t_off, t_aa, t_3di, t_bi,
        BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS, bg3,
        is_protein=True, q_3di_prof_flat=q_prof, t_rvq_flat=t_rvq, rvq_cb=rvq_cb,
        pair_t_off=pto, pair_t_len=ptl,
    )
    np.testing.assert_allclose(r_cpp, r_ref, rtol=0.0, atol=1e-6)
    assert r_cpp[0] == r_cpp[5]

    # FIX-01: OOB & empty target (Lt == 0, off < 0, off + len > Lt) must clamp cleanly without crash or NaN!
    pq_oob = np.array([0, 1, 2], dtype=np.int32)
    pt_oob = np.array([4, 0, 3], dtype=np.int32)  # target 4 has Lt == 0!
    pto_oob = np.array([0, -10, 180], dtype=np.int32)
    ptl_oob = np.array([15, 500, 999], dtype=np.int32)
    r_oob_cpp = solve_joint_product_mgf_ya_fast(
        pq_oob, pt_oob, np.zeros(3, np.int32), np.array([40, 40, 40], np.int32),
        q_off, q_aa, q_3di, q_al, q_bi,
        t_off, t_aa, t_3di, t_bi,
        BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS, bg3,
        is_protein=True, q_3di_prof_flat=q_prof, t_rvq_flat=t_rvq, rvq_cb=rvq_cb,
        pair_t_off=pto_oob, pair_t_len=ptl_oob,
    )
    assert bool(np.isfinite(r_oob_cpp).all()) and bool(np.all(r_oob_cpp > 0.0))

    if torch.cuda.is_available():
        dev = torch.device("cuda")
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
            "t_3di": torch.from_numpy(t_3di).to(dev),
            "t_bias": torch.from_numpy(t_bi).to(dev),
            "t_rvq": torch.from_numpy(t_rvq.view(np.int16)).to(dev),
        }
        r_gpu = solve_joint_product_mgf_ya_cuda(
            pq, pt, pqo, pql, q_off, t_off, q_gpu, t_gpu, rvq_cb,
            BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS, bg3,
            is_protein=True, pair_t_off=pto, pair_t_len=ptl,
        )
        if r_gpu is not None:
            np.testing.assert_allclose(r_gpu, r_cpp, rtol=1e-5, atol=1e-5)
        r_gpu_oob = solve_joint_product_mgf_ya_cuda(
            pq_oob, pt_oob, np.zeros(3, np.int32), np.array([40, 40, 40], np.int32),
            q_off, t_off, q_gpu, t_gpu, rvq_cb,
            BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS, bg3,
            is_protein=True, pair_t_off=pto_oob, pair_t_len=ptl_oob,
        )
        if r_gpu_oob is not None:
            assert bool(np.isfinite(r_gpu_oob).all())
            np.testing.assert_allclose(r_gpu_oob, r_oob_cpp, rtol=1e-4, atol=1e-4)

    monkeypatch.setattr(_host_arrays, "lib", None)
    r_nb = solve_joint_product_mgf_ya_fast(
        pq, pt, pqo, pql,
        q_off, q_aa, q_3di, q_al, q_bi,
        t_off, t_aa, t_3di, t_bi,
        BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS, bg3,
        is_protein=True, q_3di_prof_flat=q_prof, t_rvq_flat=t_rvq, rvq_cb=rvq_cb,
        pair_t_off=pto, pair_t_len=ptl,
    )
    np.testing.assert_allclose(r_nb, r_ref, rtol=1e-5, atol=1e-5)
    r_oob_nb = solve_joint_product_mgf_ya_fast(
        pq_oob, pt_oob, np.zeros(3, np.int32), np.array([40, 40, 40], np.int32),
        q_off, q_aa, q_3di, q_al, q_bi,
        t_off, t_aa, t_3di, t_bi,
        BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS, bg3,
        is_protein=True, q_3di_prof_flat=q_prof, t_rvq_flat=t_rvq, rvq_cb=rvq_cb,
        pair_t_off=pto_oob, pair_t_len=ptl_oob,
    )
    np.testing.assert_allclose(r_oob_nb, r_oob_cpp, rtol=1e-5, atol=1e-5)


def test_v140_spherical_henikoff_declumping_nan_zeronorm_and_antipodal_safety():
    """FIX-03: Spherical-Henikoff de-clumping, permutation invariance, NaN/0-norm seed filtering, and L12 antipodal zeroing."""
    rng = np.random.default_rng(42)
    D = 64

    class _DummyBlock:
        has_tok_store = True
        def __init__(self, vecs, gates, lens):
            self.vecs = vecs
            self.gates = gates
            self.t_offsets = np.zeros(len(lens) + 1, dtype=np.int64)
            np.cumsum(lens, out=self.t_offsets[1:])
        def get_target_fold_gate(self, c_cal):
            return self.gates

    class _DummyIdx:
        def __init__(self, blk):
            self.blocks = [blk]

    class _DummyFM:
        dim = D
        def whiten_queries(self, q_raw, dev):
            t = torch.from_numpy(np.asarray(q_raw, dtype=np.float32))
            fin = torch.isfinite(t).all(dim=-1)
            t = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
            n = torch.linalg.norm(t, dim=-1, keepdim=True)
            val = fin & (n.squeeze(-1) > 1e-6)
            out = torch.where(val.unsqueeze(-1), t / torch.clamp(n, min=1e-8), torch.zeros_like(t))
            return out, val
        def whiten_targets_by_idx(self, blk, ltis, device="cpu"):
            v = blk.vecs[np.asarray(ltis, dtype=np.int64)]
            n = np.linalg.norm(v, axis=-1, keepdims=True)
            return np.where(n > 1e-6, v / np.maximum(1e-8, n), 0.0).astype(np.float32)

    from parallax._iterative import _spherical_fold_barycenter

    u_q = np.zeros(D, dtype=np.float32); u_q[2] = 1.0
    u_b1 = np.zeros(D, dtype=np.float32); u_b1[0] = 1.0
    u_b2 = np.zeros(D, dtype=np.float32); u_b2[1] = 1.0
    u_zero = np.zeros(D, dtype=np.float32)  # 0-norm degenerate target!
    vecs = np.stack([u_b1] * 10 + [u_b2, u_zero], axis=0)
    gates = np.array([1.0] * 11 + [1.0], dtype=np.float32)
    lens = [150] * 12
    idx = _DummyIdx(_DummyBlock(vecs, gates, lens))
    fm = _DummyFM()

    seeds = [((100 + k, k), 0, k, 0.9) for k in range(10)] + [((500, 1), 0, 10, 0.9)]
    uw_fwd, l_fwd, c_fwd = _spherical_fold_barycenter(u_q, 120.0, 0.72, seeds, idx, fm, 0.6901, 0.455, return_whitened=True)
    # Adding a 0-norm target seed must NOT dilute the barycenter (FIX-03)!
    seeds_with_zero = seeds + [((999, 9), 0, 11, 0.9)]
    uw_z, l_z, c_z = _spherical_fold_barycenter(u_q, 120.0, 0.72, seeds_with_zero, idx, fm, 0.6901, 0.455, return_whitened=True)
    np.testing.assert_allclose(uw_z, uw_fwd, atol=1e-6)
    assert math.isclose(c_z, c_fwd, rel_tol=1e-6)

    # NaN q_conf_raw must NOT raise ValueError or produce NaN!
    uw_nan, l_nan, c_nan = _spherical_fold_barycenter(u_q, 120.0, float("nan"), seeds, idx, fm, 0.6901, 0.455, return_whitened=True)
    assert bool(np.isfinite(uw_nan).all()) and math.isfinite(l_nan) and math.isfinite(c_nan)

    seeds_perm = [seeds[i] for i in rng.permutation(len(seeds))]
    uw_perm, l_perm, c_perm = _spherical_fold_barycenter(u_q, 120.0, 0.72, seeds_perm, idx, fm, 0.6901, 0.455, return_whitened=True)
    np.testing.assert_array_equal(uw_fwd, uw_perm)
    assert math.isclose(float(uw_fwd[0]), float(uw_fwd[1]), rel_tol=1e-5)
    assert math.isclose(c_fwd, 0.6901, rel_tol=1e-5)


def test_v140_end_to_end_blastp_jnt_to_evo_chimera_cure_and_k1_non_eviction():
    """FIX-02 + FIX-06 (real end-to-end _blastp_chunk_against_block!):
    A [W^20 F^20] + uniform-3Di chimera embedded in a 540-AA protein must be demoted cleanly when
    jnt_loc flips Joint -> Evo (no stale lam_ya=1.0 escape!), AND must NOT evict a true homolog at max_target_seqs=1!
    """
    from parallax import modes, tables
    from parallax.evalue import EValueCalibrator
    from parallax.dp import derive_3di_ka_equilibrium

    rng = np.random.default_rng(1402026)
    bg = tables.AA_BG_PROBS.astype(np.float64); bg /= bg.sum()
    bg3, _, _ = derive_3di_ka_equilibrium(tables.MAT3DI_NATS)
    b62 = tables.BLOSUM62_NATS.astype(np.float64)

    # Query: 200-AA protein with [W^20 F^20] local low-complexity motif at [0:40] + 160-AA genuine domain at [40:200]
    w_id = tables.AA_ALPHABET.index("W")
    f_id = tables.AA_ALPHABET.index("F")
    dom_aa = rng.choice(20, size=160, p=bg).astype(np.uint8)
    dom_3d = rng.choice(20, size=160, p=bg3).astype(np.uint8)
    q_aa = np.concatenate([np.full(20, w_id, np.uint8), np.full(20, f_id, np.uint8), dom_aa])
    q_3d = np.concatenate([np.full(40, 17, np.uint8), dom_3d])
    q_prof = np.clip(np.rint(tables.MAT3DI_NATS[q_3d] * 8.0), -127, 127).astype(np.int8)

    # Target 0 (Chimeric Decoy, 540 AA): [W^20 F^20] + state-17 3Di at [200:240] inside random background!
    t0_aa = rng.choice(20, size=540, p=bg).astype(np.uint8)
    t0_3d = rng.choice(20, size=540, p=bg3).astype(np.uint8)
    t0_aa[200:220] = w_id; t0_aa[220:240] = f_id
    t0_3d[200:240] = 17

    # Target 1 (Genuine Distant Homolog, 200 AA): ~35% identical to dom_aa + matched dom_3d!
    t1_aa = rng.choice(20, size=200, p=bg).astype(np.uint8)
    t1_3d = rng.choice(20, size=200, p=bg3).astype(np.uint8)
    keep_m = rng.random(160) < 0.25
    t1_aa[20:180] = np.where(keep_m, dom_aa, t1_aa[20:180])
    keep_3 = rng.random(160) < 0.32
    t1_3d[20:180] = np.where(keep_3, dom_3d, t1_3d[20:180])

    t_aa_flat = np.concatenate([t0_aa, t1_aa])
    t_3d_flat = np.concatenate([t0_3d, t1_3d])
    t_off = np.array([0, len(t0_aa), len(t_aa_flat)], dtype=np.int64)
    t_rvq = np.zeros(len(t_aa_flat), dtype=np.uint16)
    t_bias = np.zeros(len(t_aa_flat), dtype=np.uint8)

    class _MiniBlock:
        n_targets = 2
        has_tok_store = False
        t_pq_mid = None
        def __init__(self):
            self.t_names = ["chimera_wf", "true_homolog"]
            self.names = self.t_names
            self.t_offsets = t_off
            self._ha = {
                "t_offsets": t_off, "t_aa": t_aa_flat, "t_3di": t_3d_flat,
                "t_rvq": t_rvq, "t_bias": t_bias,
            }
        def _target_views(self):
            return self._ha
        def ensure_host_arrays(self):
            return self._ha
        def get_target_tau(self):
            return None
        def target_names(self):
            return self.t_names

    class _MiniIdx:
        has_tok_store = False
        def __init__(self, blk):
            self.blocks = [blk]
            self.n_targets = blk.n_targets
            self.total_aa = int(t_off[-1])

    class _MiniModels:
        device = "cpu"
        aa_bg = bg
        rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
        w_3di_max = CALIBRATED_W_3DI_MAX
        c_cal = 0.6901
        fold_manifold = None
        fold_manifold_mid = None
        tok_manifold = None
        m_eff_blastp = 2.0
        def __init__(self):
            self.cal_evo_blastp = EValueCalibrator(lam0=0.89, K0=0.134, h_entropy=0.40, lam_rev=0.89, K_rev=0.134)
            self.cal_joint_blastp = EValueCalibrator(lam0=0.72, K0=0.095, h_entropy=0.45, lam_rev=0.72, K_rev=0.095)

    blk = _MiniBlock()
    idx = _MiniIdx(blk)
    models = _MiniModels()
    s_off = np.array([0, len(q_aa)], dtype=np.int64)
    q_al_j = np.full(len(q_aa), CALIBRATED_W_3DI_MAX, dtype=np.float32)
    q_al_z = np.zeros(len(q_aa), dtype=np.float32)
    q_bi = np.zeros(len(q_aa), dtype=np.float32)
    presel = (np.array([0, 0], np.int32), np.array([0, 1], np.int32))
    from collections import defaultdict
    t_acc = defaultdict(float)

    res_k1 = modes._blastp_chunk_against_block(
        ["q0"], np.array([len(q_aa)], np.int32), s_off, q_aa, q_3d, q_al_j, q_al_j, q_al_z, q_bi,
        None, blk, idx, models, 1e-3, 1, True, False, True, False, None, False, t_acc,
        q_3di_prof=q_prof, preselected=presel, k_cert=1,
    )
    res_k50 = modes._blastp_chunk_against_block(
        ["q0"], np.array([len(q_aa)], np.int32), s_off, q_aa, q_3d, q_al_j, q_al_j, q_al_z, q_bi,
        None, blk, idx, models, 1e-3, 50, True, False, True, False, None, False, t_acc,
        q_3di_prof=q_prof, preselected=presel, k_cert=50,
    )
    assert res_k1 is not None and res_k50 is not None
    # True homolog (target 1) MUST be top-1 at BOTH k=1 and k=50, and chimera_wf (target 0) must NOT survive at E<=1e-3!
    assert int(res_k1[1][0]) == 1, f"Expected true_homolog (1) at k=1, got {res_k1[1]} with E={res_k1[2]}"
    assert int(res_k50[1][0]) == 1, f"Expected true_homolog (1) at k=50, got {res_k50[1]} with E={res_k50[2]}"
    assert 0 not in res_k50[1].tolist(), f"[W^20 F^20] chimera escaped local-HSP Joint->Evo cure at E={res_k50[2]}"


def test_v140_per_window_sparse_cap_submax_no_index_error():
    """Guard against IndexError when max(_sp_cap) == 365 < k_init == 384 under per-window adaptive extension."""
    from parallax import engine as eng
    W, C = 4, 512
    g_b = np.zeros((W, C), dtype=np.int32)
    g_t = np.tile(np.arange(C, dtype=np.int32)[None, :], (W, 1))
    kw = np.array([128, 250, 365, 128], dtype=np.int32)
    seen_cols = []
    def _eval_fn(sw, sb, st):
        seen_cols.extend(st.tolist())
        return np.array([w == 2 for w in sw], dtype=bool)
    ob, ot = eng._apply_multiblock_adaptive_extension(g_b, g_t, 384, _eval_fn, k_init_w=kw)
    assert seen_cols == [127, 249, 364, 127]
    assert int(np.sum(ot[0] >= 0)) == 128
    assert int(np.sum(ot[1] >= 0)) == 250
    assert int(np.sum(ot[2] >= 0)) == 512
    assert int(np.sum(ot[3] >= 0)) == 128


def test_v140_r2_bl01_sym_pp_evo_hsp_traceback_coordinates_non_drop_and_mgf():
    """BL-01 regression: Channel-1 Evo return_hsp_counts=True MUST preserve symmetric 20-AA PP (q_dm_i8/q_dp_i8)
    for (a) alignment coordinates & CPU==CUDA parity, (b) B62<=0 sym-PP-only hits not dropped (alen>0), and
    (c) [W/F]^20 sym-PP biased decoys properly traced & recalibrated by Layer-2 U-statistic MGF."""
    from parallax import dp as _dp, modes as _modes, tables as _tables
    from parallax.evalue import EValueCalibrator
    from collections import defaultdict

    aa20 = _tables.AA_ALPHABET[:20]
    b62 = np.ascontiguousarray(_tables.BLOSUM62_NATS, dtype=np.float32)
    m3d = np.ascontiguousarray(_tables.MAT3DI_NATS, dtype=np.float32)
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
    rng = np.random.default_rng(20261229)

    # --- (a) 120-AA remote homolog: [0:40] B62 identity + [60:100] strong sym-PP match on mismatched AAs ---
    Lq = Lt = 120
    q_aa = rng.integers(0, 20, size=Lq, dtype=np.uint8)
    t_aa = (q_aa + 1) % 20
    t_aa[:40] = q_aa[:40]
    q_3d = np.zeros(Lq, dtype=np.uint8)
    t_3d = np.full(Lt, 1 << 5, dtype=np.uint8)  # conf_code = 1
    q_al_z = np.zeros(Lq, dtype=np.float32)
    q_bi = np.zeros(Lq, dtype=np.float32)
    t_rvq = np.zeros(Lt, dtype=np.uint16)
    t_bi = np.full(Lt, 128, dtype=np.uint8)
    q_off = np.array([0, Lq], dtype=np.int64)
    t_off = np.array([0, Lt], dtype=np.int64)
    pq = np.array([0], dtype=np.int32)
    pt = np.array([0], dtype=np.int32)
    po = np.array([0], dtype=np.int32)
    pl = np.array([Lq], dtype=np.int32)

    q_dm = np.zeros((Lq, 20), dtype=np.int8)
    q_dp = np.zeros((Lq, 20), dtype=np.int8)
    for pos in range(40, 100):
        q_dm[pos, int(t_aa[pos])] = 120  # +3.75 nats/col on mismatched residues
    q_tok = {
        "q_z_i8": np.zeros((Lq, 16), dtype=np.int8),
        "q_phi_u8": np.zeros(Lq, dtype=np.uint8),
        "q_tok_bias_u8": np.full(Lq, 128, dtype=np.uint8),
        "q_dm_i8": q_dm,
        "q_dp_i8": q_dp,
        "cb_i8": np.zeros((256, 16), dtype=np.int8),
        "c256_f32": np.zeros(256, dtype=np.float32),
        "exp_prof_lut": np.zeros(256, dtype=np.float32),
        "phi_t_lut8": np.zeros(8, dtype=np.float32),
        "w_tok": 0.0,
        "kappa_over_denom": 0.0,
        "psi_tok": 0.0,
    }
    t_tok = {
        "t_p3_vq": np.zeros(Lt, dtype=np.uint8),
        "t_tok_pq4": np.zeros((Lt, 4), dtype=np.uint8),
        "t_tok_bias": np.full(Lt, 128, dtype=np.uint8),
    }

    tb_no = _dp.fsw3_traceback_batch_fast(
        pq, pt, po, pl, q_off, q_aa, q_3d, q_al_z, q_bi,
        t_off, t_aa, t_3d, t_rvq, t_bi, rvq_cb, b62, m3d,
        _tables.CALIBRATED_GO, _tables.CALIBRATED_GE, 500.0, -500.0, q_stride=1,
        q_tok_p3=q_tok, t_tok_p3=t_tok, return_hsp_counts=False,
    )
    tb_hsp, r_hsp = _dp.fsw3_traceback_batch_fast(
        pq, pt, po, pl, q_off, q_aa, q_3d, q_al_z, q_bi,
        t_off, t_aa, t_3d, t_rvq, t_bi, rvq_cb, b62, m3d,
        _tables.CALIBRATED_GO, _tables.CALIBRATED_GE, 500.0, -500.0, q_stride=1,
        q_tok_p3=q_tok, t_tok_p3=t_tok, return_hsp_counts=True,
    )
    assert int(tb_no[0, 4]) == 100, f"Expected alen=100 for sym-PP remote homolog, got {tb_no[0]}"
    assert np.array_equal(tb_hsp[0], tb_no[0]), f"BL-01 regression: tb_hsp {tb_hsp[0]} != tb_no {tb_no[0]}"

    # If CUDA is available (L40S / H100 CI), assert bit-identical CPU == CUDA on return_hsp_counts=True!
    if torch.cuda.is_available() and _dp._CUDA_LIB is not None:
        dev = torch.device("cuda")
        q_gpu = {
            "s_offsets": torch.from_numpy(q_off).to(dev),
            "q_aa": torch.from_numpy(q_aa).to(dev),
            "q_3di": torch.from_numpy(q_3d).to(dev),
            "q_alpha": torch.from_numpy(q_al_z).to(dev),
            "q_bias": torch.from_numpy(q_bi).to(dev),
            "q_dm_i8": torch.from_numpy(q_dm).to(dev),
            "q_dp_i8": torch.from_numpy(q_dp).to(dev),
        }
        t_gpu = {
            "t_offsets": torch.from_numpy(t_off).to(dev),
            "t_aa": torch.from_numpy(t_aa).to(dev),
            "t_3di": torch.from_numpy(t_3d).to(dev),
            "t_rvq": torch.from_numpy(t_rvq).to(dev),
            "t_bias": torch.from_numpy(t_bi).to(dev),
        }
        tb_cu, r_cu = _dp.fsw3_traceback_batch_cuda(
            pq, pt, po, pl, q_gpu, t_gpu, t_off, rvq_cb, b62, m3d,
            _tables.CALIBRATED_GO, _tables.CALIBRATED_GE, 500.0, -500.0, False, q_stride=1,
            return_hsp_counts=True,
        )
        assert np.array_equal(tb_cu[0], tb_hsp[0]), f"CPU ({tb_hsp[0]}) != CUDA ({tb_cu[0]}) on sym-PP HSP traceback!"
        assert abs(float(r_cu[0]) - float(r_hsp[0])) < 1e-4, f"CPU r_eff ({r_hsp[0]}) != CUDA r_eff ({r_cu[0]})!"

    # --- (b) B62 <= 0 sym-PP-only hit MUST NOT be dropped (alen >= 50, not 0!) ---
    idx_A, idx_W, idx_F, idx_D = aa20.index("A"), aa20.index("W"), aa20.index("F"), aa20.index("D")
    assert float(b62[idx_W, idx_A]) < -0.5
    L2 = 80
    q2 = np.full(L2, idx_A, dtype=np.uint8)
    t2 = np.full(L2, idx_W, dtype=np.uint8)
    q2_dm = np.zeros((L2, 20), dtype=np.int8)
    q2_dp = np.zeros((L2, 20), dtype=np.int8)
    q2_dm[10:70, idx_W] = 120  # strong sym-PP match at [10:70]
    q2_tok = {**q_tok, "q_z_i8": np.zeros((L2, 16), np.int8), "q_phi_u8": np.zeros(L2, np.uint8),
              "q_tok_bias_u8": np.full(L2, 128, np.uint8), "q_dm_i8": q2_dm, "q_dp_i8": q2_dp}
    t2_tok = {"t_p3_vq": np.zeros(L2, np.uint8), "t_tok_pq4": np.zeros((L2, 4), np.uint8), "t_tok_bias": np.full(L2, 128, np.uint8)}
    tb2_hsp, _ = _dp.fsw3_traceback_batch_fast(
        pq, pt, po, np.array([L2], np.int32), np.array([0, L2], np.int64), q2, np.zeros(L2, np.uint8),
        np.zeros(L2, np.float32), np.zeros(L2, np.float32), np.array([0, L2], np.int64), t2,
        np.full(L2, 1 << 5, np.uint8), np.zeros(L2, np.uint16), np.full(L2, 128, np.uint8),
        rvq_cb, b62, m3d, _tables.CALIBRATED_GO, _tables.CALIBRATED_GE, 500.0, -500.0, q_stride=1,
        q_tok_p3=q2_tok, t_tok_p3=t2_tok, return_hsp_counts=True,
    )
    assert int(tb2_hsp[0, 4]) >= 50, f"BL-01 regression: B62<=0 sym-PP hit dropped (alen={tb2_hsp[0, 4]})!"

    # --- (c) [W/F]^20 sym-PP biased decoy MUST trace [45:85] and receive strong Layer-2 MGF penalty (r_eff < 0.35!) ---
    L3 = 90
    q3 = np.full(L3, idx_D, dtype=np.uint8)  # strongly negative spacer B62[D, W] = -4
    t3 = np.full(L3, idx_W, dtype=np.uint8)
    # Small 5-AA balanced match at [2:7]
    for p_i, a_c in enumerate([0, 3, 6, 8, 10]):
        q3[2 + p_i] = a_c; t3[2 + p_i] = a_c
    # 40-AA alternating [W/F]^20 biased decoy at [45:85] driven by sym-PP
    for p_i in range(40):
        q3[45 + p_i] = idx_W if (p_i % 2 == 0) else idx_F
        t3[45 + p_i] = idx_F if (p_i % 2 == 0) else idx_W
    q3_dm = np.zeros((L3, 20), dtype=np.int8)
    q3_dp = np.zeros((L3, 20), dtype=np.int8)
    for p_i in range(40):
        q3_dm[45 + p_i, int(t3[45 + p_i])] = 110
    q3_tok = {**q_tok, "q_z_i8": np.zeros((L3, 16), np.int8), "q_phi_u8": np.zeros(L3, np.uint8),
              "q_tok_bias_u8": np.full(L3, 128, np.uint8), "q_dm_i8": q3_dm, "q_dp_i8": q3_dp}
    t3_tok = {"t_p3_vq": np.zeros(L3, np.uint8), "t_tok_pq4": np.zeros((L3, 4), np.uint8), "t_tok_bias": np.full(L3, 128, np.uint8)}
    tb3_hsp, r3_hsp = _dp.fsw3_traceback_batch_fast(
        pq, pt, po, np.array([L3], np.int32), np.array([0, L3], np.int64), q3, np.zeros(L3, np.uint8),
        np.zeros(L3, np.float32), np.zeros(L3, np.float32), np.array([0, L3], np.int64), t3,
        np.full(L3, 1 << 5, np.uint8), np.zeros(L3, np.uint16), np.full(L3, 128, np.uint8),
        rvq_cb, b62, m3d, _tables.CALIBRATED_GO, _tables.CALIBRATED_GE, 500.0, -500.0, q_stride=1,
        q_tok_p3=q3_tok, t_tok_p3=t3_tok, return_hsp_counts=True,
    )
    assert int(tb3_hsp[0, 0]) >= 40 and int(tb3_hsp[0, 4]) >= 35, f"Expected [45:85] trace, got {tb3_hsp[0]}"
    assert float(r3_hsp[0]) < 0.35, f"BL-01 regression: [W/F]^20 sym-PP decoy escaped Layer-2 MGF (r_eff={r3_hsp[0]})!"
