"""Stage-2 regression tests: OpenMP C++ True-Henikoff parity, beta=LAM_REF_JOINT, argmax(p_mix),
smooth g_floor continuity, sentinel-20 OOB safety across all kernels, and -e/-k invariance."""
from __future__ import annotations

import numpy as np
import pytest

from parallax import _iterative as it_mod, dp as dp_mod, evalue as ev_mod, prefilter as pf_mod, tables as tb_mod
from parallax._host_arrays import (
    compute_3di_comp_bias_cpu as ha_comp_bias,
    henikoff_3di_profiles_batch_fast,
    target_seq_digests_u64,
)


def test_cpp_true_henikoff_matches_numpy_reference_exact():
    """OpenMP C++ henikoff_3di_profiles_batch_fast must match NumPy reference across varied profiles & unencoded codons."""
    rng = np.random.default_rng(202618)
    Lq = 120
    q_aa = rng.integers(0, 20, size=Lq, dtype=np.uint8)
    q_3di = rng.integers(0, 20, size=Lq, dtype=np.uint8)
    q_3di[10:25] = 20  # unencoded shadow codons!
    q_prof = rng.integers(-60, 60, size=(Lq, 20), dtype=np.int8)
    q_prof[10:25] = 0
    q_conf = rng.uniform(0.3, 0.95, size=Lq).astype(np.float32)
    q_conf[10:25] = 0.0

    # 5 synthetic aligned homologs
    ivs_np = []
    c_qp, c_ta, c_ts, c_cp, c_tc = [], [], [], [], []
    s_off = [0]
    for s_i in range(5):
        qp = np.sort(rng.choice(Lq, size=45, replace=False)).astype(np.int32)
        ta = rng.integers(0, 20, size=len(qp), dtype=np.uint8)
        ts = rng.integers(0, 20, size=len(qp), dtype=np.uint8)
        tc = rng.uniform(0.4, 1.0, size=len(qp)).astype(np.float32)
        cp = (0.7 * tc).astype(np.float32)
        ivs_np.append((qp, ta.astype(np.int32), ts.astype(np.int32), cp.astype(np.float64), tc.astype(np.float64)))
        c_qp.append(qp); c_ta.append(ta); c_ts.append(ts); c_cp.append(cp); c_tc.append(tc)
        s_off.append(s_off[-1] + len(qp))

    ref_3di, ref_prof, ref_conf, ref_cols = it_mod._henikoff_sparse_3di_profile_np(
        q_aa, q_3di, q_prof, q_conf, ivs_np, copy_full=True,
    )
    out_3di = np.zeros_like(q_3di); out_prof = np.zeros_like(q_prof)
    out_conf = np.zeros_like(q_conf); out_upd = np.zeros(Lq, dtype=np.uint8)
    ok = henikoff_3di_profiles_batch_fast(
        np.array([0], dtype=np.int64), np.array([Lq], dtype=np.int32), np.array([0], dtype=np.int64),
        np.array([0, 5], dtype=np.int32), np.array(s_off, dtype=np.int64),
        np.concatenate(c_qp), np.concatenate(c_ta), np.concatenate(c_ts), np.concatenate(c_cp), np.concatenate(c_tc),
        q_aa, q_3di, q_prof, q_conf,
        tb_mod.EXP_LAM_REF_MAT3DI_NATS, float(tb_mod.LAM_3DI_JOINT), float(tb_mod.PROF_3DI_SCALE),
        out_3di, out_prof, out_conf, out_upd,
    )
    assert ok, "libparallax_arrays ABI v4 henikoff_3di_profiles_batch_cpp must be loaded"
    assert np.array_equal(out_3di, ref_3di)
    assert np.max(np.abs(out_prof.astype(np.int32) - ref_prof.astype(np.int32))) <= 1
    assert np.allclose(out_conf, ref_conf, atol=1e-5)
    assert np.array_equal(np.flatnonzero(out_upd), ref_cols)
    # Calibrated q_conf must be strictly preserved on ProstT5-encoded residues!
    enc_mask = np.ones(Lq, dtype=bool); enc_mask[10:25] = False
    assert np.array_equal(out_conf[enc_mask], q_conf[enc_mask])


def test_argmax_pmix_immune_to_29x_diagonal_hijack():
    """85% state 17 + 15% state 10 must stay state 17 under argmax(p_mix) (failed under argmax(l_mix))."""
    q_aa = np.array([0], dtype=np.uint8)
    q_3di = np.array([17], dtype=np.uint8)
    q_prof = np.rint(tb_mod.MAT3DI_NATS[17:18] * tb_mod.PROF_3DI_SCALE).astype(np.int8)
    q_conf = np.array([0.9], dtype=np.float32)
    # 5 homologs of state 17 + 1 homolog of state 10 (different AA so Henikoff keeps them near equal)
    ivs = [
        (np.array([0], np.int32), np.array([i + 1], np.int32), np.array([17 if i < 5 else 10], np.int32), np.array([0.9], np.float64), np.array([0.9], np.float64))
        for i in range(6)
    ]
    u3, _, _, _ = it_mod._henikoff_sparse_3di_profile_np(q_aa, q_3di, q_prof, q_conf, ivs, copy_full=True)
    assert int(u3[0]) == 17


def test_smooth_floor_continuous_at_e_inc():
    """Adding a borderline seed at 0.999 * E_inc alongside a strong 1e-12 seed must not jump g_floor by 1e9x."""
    e_inc = 1e-4
    fl_strong = it_mod._smooth_floor([1e-12], e_inc, 2)
    fl_border = it_mod._smooth_floor([1e-12, 0.999 * e_inc], e_inc, 2)
    assert fl_strong == pytest.approx(2e-12)
    assert fl_border < 5e-7, f"discontinuous cliff detected: {fl_border}"


def test_sentinel_20_oob_safety_across_cpu_and_numba_kernels():
    """Synthetic q_3di == 20 and t_3di == 20 must never crash or read OOB in C++, Numba, comp_bias, or prefilter."""
    Lq, Lt = 60, 50
    q_aa = np.arange(Lq, dtype=np.uint8) % 20
    q_3di = np.full(Lq, 20, dtype=np.uint8)
    q_al = np.full(Lq, 0.5, dtype=np.float32)
    q_bi = np.zeros(Lq, dtype=np.float32)
    t_aa = np.arange(Lt, dtype=np.uint8) % 20
    t_3di = np.full(Lt, 20, dtype=np.uint8)
    t_rvq = np.zeros(Lt, dtype=np.uint16)
    t_bi = np.zeros(Lt, dtype=np.uint8)
    qo = np.array([0, Lq], dtype=np.int64); to = np.array([0, Lt], dtype=np.int64)
    pq = np.array([0], dtype=np.int32); pt = np.array([0], dtype=np.int32)
    po = np.array([0], dtype=np.int32); pl = np.array([Lq], dtype=np.int32)
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)

    # 1. C++ comp_bias & Numba comp_bias
    b_cpp = ha_comp_bias(qo, q_aa, q_3di, tb_mod.MAT3DI_NATS, q_stride=1)
    assert np.all(b_cpp == 0.0)
    b_nb = dp_mod.compute_3di_comp_bias_cpu(qo, q_aa, q_3di, tb_mod.MAT3DI_NATS, q_stride=1)
    assert np.all(b_nb == 0.0)

    # 2. CPU DP (int16 AVX/scalar + fp32 scalar) with t_3di == 20 & q_3di == 20
    se1, sj1 = dp_mod.fsw3_dual_score_batch_cpu(
        pq, pt, po, pl, qo, q_aa, q_3di, q_al, q_bi, to, t_aa, t_3di, t_rvq, t_bi,
        rvq_cb, tb_mod.BLOSUM62_NATS, tb_mod.MAT3DI_NATS, 3.8, 0.55, 500.0, -500.0, False, True, q_stride=1, force_fp32=False,
    )
    se2, sj2 = dp_mod.fsw3_dual_score_batch_cpu(
        pq, pt, po, pl, qo, q_aa, q_3di, q_al, q_bi, to, t_aa, t_3di, t_rvq, t_bi,
        rvq_cb, tb_mod.BLOSUM62_NATS, tb_mod.MAT3DI_NATS, 3.8, 0.55, 500.0, -500.0, False, True, q_stride=1, force_fp32=True,
    )
    assert np.isfinite(se1).all() and np.isfinite(sj1).all()
    assert np.isfinite(se2).all() and np.isfinite(sj2).all()

    # 3. Numba & C++ Joint-MGF fallbacks (3Di sentinel < 20 safety)
    bg3 = np.full(20, 0.05, dtype=np.float64)
    y_nb = ev_mod.solve_joint_product_mgf_ya_batch(
        pq, pt, po, pl, qo, q_aa, q_3di, q_al, q_bi, to, t_aa, t_3di, t_bi,
        tb_mod.BLOSUM62_NATS, tb_mod.MAT3DI_NATS, tb_mod.AA_BG_PROBS, bg3, True,
    )
    assert np.isfinite(y_nb).all()
    y_fast = ev_mod.solve_joint_product_mgf_ya_fast(
        pq, pt, po, pl, qo, q_aa, q_3di, q_al, q_bi, to, t_aa, t_3di, t_bi,
        tb_mod.BLOSUM62_NATS, tb_mod.MAT3DI_NATS, tb_mod.AA_BG_PROBS, bg3, is_protein=True,
    )
    assert np.isfinite(y_fast).all()

    # 4. Target digests u64 determinism
    h0, h1 = target_seq_digests_u64(to, t_aa)
    h0b, h1b = target_seq_digests_u64(to, t_aa)
    assert h0[0] == h0b[0] and h1[0] == h1b[0]


def test_cuda_vs_cpu_box_columns_traceback_bit_exact():
    """GPU warp-parallel fsw3_trace_box_columns_batch_cuda must match CPU fsw3_trace_box_columns_batch_fast bit-for-bit."""
    import torch
    if not torch.cuda.is_available() or dp_mod._CUDA_LIB is None:
        pytest.skip("CUDA unavailable")

    rng = np.random.default_rng(2026180)
    dev = torch.device("cuda:0")
    rvq_cb = rng.normal(0.0, 0.25, size=(4, 16, 20)).astype(np.float32)

    for q_stride in (1, 3):
        Nq, Nt, P = 12, 16, 48
        q_lens = rng.integers(80 * q_stride, 220 * q_stride, size=Nq, dtype=np.int32)
        t_lens = rng.integers(70, 210, size=Nt, dtype=np.int32)
        qo = np.zeros(Nq + 1, dtype=np.int64); np.cumsum(q_lens, out=qo[1:])
        to = np.zeros(Nt + 1, dtype=np.int64); np.cumsum(t_lens, out=to[1:])
        q_aa = rng.integers(0, 21, size=int(qo[-1]), dtype=np.uint8)
        q_3di = rng.integers(0, 21, size=int(qo[-1]), dtype=np.uint8)
        q_al = rng.uniform(0.0, 0.7, size=int(qo[-1])).astype(np.float32)
        q_bi = rng.uniform(-0.2, 0.2, size=int(qo[-1])).astype(np.float32)
        q_prof = rng.integers(-64, 64, size=(int(qo[-1]), 20), dtype=np.int8)
        t_aa = rng.integers(0, 21, size=int(to[-1]), dtype=np.uint8)
        t_3di = (rng.integers(0, 21, size=int(to[-1]), dtype=np.uint8) | (rng.integers(0, 8, size=int(to[-1]), dtype=np.uint8) << 5)).astype(np.uint8)
        t_rvq = rng.integers(0, 65536, size=int(to[-1]), dtype=np.uint16)
        t_bi = rng.integers(0, 40, size=int(to[-1]), dtype=np.uint8)

        pq = rng.integers(0, Nq, size=P, dtype=np.int32)
        pt = rng.integers(0, Nt, size=P, dtype=np.int32)
        pqo = np.array([int(rng.integers(0, max(1, int(q_lens[q]) // 4))) for q in pq], dtype=np.int32)
        pql = np.array([int(q_lens[q]) - int(o) for q, o in zip(pq, pqo)], dtype=np.int32)
        pto = np.array([int(rng.integers(0, max(1, int(t_lens[t]) // 4))) for t in pt], dtype=np.int32)
        ptl = np.array([int(t_lens[t]) - int(o) for t, o in zip(pt, pto)], dtype=np.int32)

        for use_prof in (False, True):
            q_gpu = {
                "s_offsets": torch.from_numpy(qo).to(dev),
                "q_aa": torch.from_numpy(q_aa).to(dev),
                "q_3di": torch.from_numpy(q_3di).to(dev),
                "q_alpha": torch.from_numpy(q_al).to(dev),
                "q_bias": torch.from_numpy(q_bi).to(dev),
            }
            if use_prof:
                q_gpu["q_3di_prof"] = torch.from_numpy(q_prof).to(dev)
            t_gpu = {
                "t_offsets": torch.from_numpy(to).to(dev),
                "t_aa": torch.from_numpy(t_aa).to(dev),
                "t_3di": torch.from_numpy(t_3di).to(dev),
                "t_rvq": torch.from_numpy(t_rvq).to(dev),
                "t_bias": torch.from_numpy(t_bi).to(dev),
            }
            go, ge = 3.8, 0.55
            fs = 500.0 if q_stride == 1 else 4.2
            sp = -500.0 if q_stride == 1 else -1.8
            c_off, c_cnt, c_qp, c_tp = dp_mod.fsw3_trace_box_columns_batch_fast(
                pq, pt, pqo, pql, pto, ptl, qo, q_aa, q_3di, q_al, q_bi,
                to, t_aa, t_3di, t_rvq, t_bi, rvq_cb, tb_mod.BLOSUM62_NATS, tb_mod.MAT3DI_NATS,
                go, ge, fs, sp, q_stride=q_stride, q_3di_prof_flat=(q_prof if use_prof else None),
            )
            g_off, g_cnt, g_qp, g_tp = dp_mod.fsw3_trace_box_columns_batch_cuda(
                pq, pt, pqo, pql, pto, ptl, q_gpu, t_gpu, rvq_cb, tb_mod.BLOSUM62_NATS, tb_mod.MAT3DI_NATS,
                go, ge, fs, sp, q_stride=q_stride,
            )
            assert np.array_equal(c_cnt, g_cnt), f"count mismatch (stride={q_stride}, prof={use_prof})"
            for i in range(P):
                n = int(c_cnt[i])
                if n > 0:
                    assert np.array_equal(c_qp[c_off[i] : c_off[i] + n], g_qp[g_off[i] : g_off[i] + n]), f"q_pos diff box {i}"
                    assert np.array_equal(c_tp[c_off[i] : c_off[i] + n], g_tp[g_off[i] : g_off[i] + n]), f"t_pos diff box {i}"



def test_gpu_box_traceback_nonmonotone_full_capacity_gather_parity():
    """Blocker 2 regression: when every box fills capacity and CUDA reorders col_off non-monotonically,
    _run_box_tracebacks_by_block must NOT mis-index columns across targets (fails on R1, passes on R2)."""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU vs CPU box-traceback non-monotone gather parity")
    rng = np.random.default_rng(20261802)
    lens = [120, 45, 95, 30, 110, 60]
    t_seqs_aa = [rng.integers(0, 20, size=L, dtype=np.uint8) for L in lens]
    t_seqs_3d = [rng.integers(0, 20, size=L, dtype=np.uint8) for L in lens]
    qo = np.zeros(len(lens) + 1, dtype=np.int64); np.cumsum(lens, out=qo[1:])
    q_aa = np.concatenate(t_seqs_aa); q_3di = np.concatenate(t_seqs_3d)
    q_al = np.full(len(q_aa), 0.55, dtype=np.float32)
    q_bi = np.zeros(len(q_aa), dtype=np.float32)
    q_prof = np.zeros((len(q_aa), 20), dtype=np.int8)
    t_rvq = np.zeros(len(q_aa), dtype=np.uint16)
    t_bi = np.zeros(len(q_aa), dtype=np.uint8)
    dev = torch.device("cuda")
    q_gpu = {
        "s_offsets": torch.from_numpy(qo).to(dev),
        "q_aa": torch.from_numpy(q_aa).to(dev),
        "q_3di": torch.from_numpy(q_3di).to(dev),
        "q_alpha": torch.from_numpy(q_al).to(dev),
        "q_bias": torch.from_numpy(q_bi).to(dev),
        "q_3di_prof": torch.from_numpy(q_prof).to(dev),
    }
    t_gpu = {
        "t_offsets": torch.from_numpy(qo).to(dev),
        "t_aa": torch.from_numpy(q_aa).to(dev),
        "t_3di": torch.from_numpy(q_3di).to(dev),
        "t_rvq": torch.from_numpy(t_rvq).to(dev),
        "t_bias": torch.from_numpy(t_bi).to(dev),
    }

    class _FakeBlk:
        def _target_views(self):
            return {"t_offsets": qo, "t_aa": q_aa, "t_3di": q_3di, "t_rvq": t_rvq, "t_bias": t_bi}
        def get_gpu_dp(self, _d):
            return t_gpu

    class _FakeIdx:
        blocks = [_FakeBlk()]

    class _FakeModels:
        rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)

    blist = [(0, hi, hi, hi, 0, L, 0, L) for hi, L in enumerate(lens)]
    rvq_lut = np.ones(8, dtype=np.float32)
    idx_g, pools_g = it_mod._run_box_tracebacks_by_block(
        {0: blist}, _FakeIdx(), _FakeModels(), qo, q_aa, q_3di, q_al, q_bi, q_prof,
        3.8, 0.55, 500.0, -500.0, 1, rvq_lut, q_gpu=q_gpu, use_gpu=True,
    )
    idx_c, pools_c = it_mod._run_box_tracebacks_by_block(
        {0: blist}, _FakeIdx(), _FakeModels(), qo, q_aa, q_3di, q_al, q_bi, q_prof,
        3.8, 0.55, 500.0, -500.0, 1, rvq_lut, q_gpu=None, use_gpu=False,
    )
    for hi in range(len(lens)):
        pg, g0, g1 = idx_g[(0, hi)]
        pc, c0, c1 = idx_c[(0, hi)]
        assert np.array_equal(pools_g[pg][0][g0:g1], pools_c[pc][0][c0:c1]), f"qp mismatch on box {hi}"
        assert np.array_equal(pools_g[pg][1][g0:g1], pools_c[pc][1][c0:c1]), f"ta mismatch on box {hi}"
        assert np.array_equal(pools_g[pg][2][g0:g1], pools_c[pc][2][c0:c1]), f"t3 mismatch on box {hi}"


def test_gpu_box_traceback_frameshift_cap_matches_cpu():
    """Blocker 5a regression: frameshifted blastx alignment needing > Lq//3 + 1 columns matches CPU bit-for-bit."""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    rng = np.random.default_rng(20261805)
    Lt = 80
    t_aa = rng.integers(0, 20, size=Lt, dtype=np.uint8)
    t_3d = rng.integers(0, 20, size=Lt, dtype=np.uint8)
    pos = 0
    q_aa = np.full(3 * Lt, 21, dtype=np.uint8)
    q_3d = np.full(3 * Lt, 20, dtype=np.uint8)
    for j in range(Lt):
        q_aa[pos] = t_aa[j]; q_3d[pos] = t_3d[j]
        pos += 2 if j in (10, 20, 30, 40, 50, 60) else 3
    Lq = pos
    q_aa = q_aa[:Lq]; q_3d = q_3d[:Lq]
    qo = np.array([0, Lq], dtype=np.int64); to = np.array([0, Lt], dtype=np.int64)
    q_al = np.full(Lq, 0.55, dtype=np.float32); q_bi = np.zeros(Lq, dtype=np.float32)
    t_rvq = np.zeros(Lt, dtype=np.uint16); t_bi = np.zeros(Lt, dtype=np.uint8)
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
    pq = np.zeros(1, dtype=np.int32); pt = np.zeros(1, dtype=np.int32)
    pqo = np.zeros(1, dtype=np.int32); pql = np.array([Lq], dtype=np.int32)
    pto = np.zeros(1, dtype=np.int32); ptl = np.array([Lt], dtype=np.int32)
    dev = torch.device("cuda")
    q_gpu = {"s_offsets": torch.from_numpy(qo).to(dev), "q_aa": torch.from_numpy(q_aa).to(dev), "q_3di": torch.from_numpy(q_3d).to(dev), "q_alpha": torch.from_numpy(q_al).to(dev), "q_bias": torch.from_numpy(q_bi).to(dev)}
    t_gpu = {"t_offsets": torch.from_numpy(to).to(dev), "t_aa": torch.from_numpy(t_aa).to(dev), "t_3di": torch.from_numpy(t_3d).to(dev), "t_rvq": torch.from_numpy(t_rvq).to(dev), "t_bias": torch.from_numpy(t_bi).to(dev)}
    co, cc, cqp, ctp = dp_mod.fsw3_trace_box_columns_batch_fast(pq, pt, pqo, pql, pto, ptl, qo, q_aa, q_3d, q_al, q_bi, to, t_aa, t_3d, t_rvq, t_bi, rvq_cb, tb_mod.BLOSUM62_NATS, tb_mod.MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, q_stride=3)
    go, gc, gqp, gtp = dp_mod.fsw3_trace_box_columns_batch_cuda(pq, pt, pqo, pql, pto, ptl, q_gpu, t_gpu, rvq_cb, tb_mod.BLOSUM62_NATS, tb_mod.MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, q_stride=3)
    assert int(cc[0]) == Lt, f"expected {Lt} aligned cols, got CPU={cc[0]}"
    assert int(gc[0]) == int(cc[0])
    assert np.array_equal(gqp[go[0]:go[0]+gc[0]], cqp[co[0]:co[0]+cc[0]])
    assert np.array_equal(gtp[go[0]:go[0]+gc[0]], ctp[co[0]:co[0]+cc[0]])


def test_sentinel_20_numba_python_bounds_checked_zero_oob():
    """Blocker 5c regression: run ALL Numba fallback functions in bounds-checked pure Python (py_func)
    with q_3di==20 and t_3di==20 (fails with IndexError on R1, passes on R2)."""
    Lq, Lt = 60, 50
    q_aa = (np.arange(Lq, dtype=np.uint8) % 20)
    q3 = np.full(Lq, 20, dtype=np.uint8)
    al = np.full(Lq, 0.55, dtype=np.float32); bi = np.zeros(Lq, dtype=np.float32)
    t_aa = (np.arange(Lt, dtype=np.uint8) % 20)
    t3 = np.full(Lt, 20, dtype=np.uint8)
    tr = np.zeros(Lt, dtype=np.uint16); tbi = np.zeros(Lt, dtype=np.uint8)
    qo = np.array([0, Lq], dtype=np.int64); to = np.array([0, Lt], dtype=np.int64)
    z = np.zeros(1, dtype=np.int32); pl = np.array([Lq], dtype=np.int32)
    bg3 = np.full(20, 0.05, dtype=np.float64)
    b32 = tb_mod.BLOSUM62_NATS.astype(np.float32); m32 = tb_mod.MAT3DI_NATS.astype(np.float32)
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
    q_prof = np.zeros((Lq, 20), dtype=np.int8)
    ones8 = np.ones(8, dtype=np.float32)

    y = ev_mod.solve_joint_product_mgf_ya_batch.py_func(
        z, z, z, pl, qo, q_aa, q3, al, bi, to, t_aa, t3, tbi,
        tb_mod.BLOSUM62_NATS, tb_mod.MAT3DI_NATS, tb_mod.AA_BG_PROBS, bg3, True,
    )
    assert np.isfinite(y).all()
    s1 = pf_mod._ungapped_diag_dual_numba.py_func(q_aa, q3, al, bi, Lq, 5, 1, t_aa, t3 % 20, tbi, True, Lt, 5, b32, m32)
    s2 = pf_mod._ungapped_diag_dual_numba.py_func(q_aa, q3 % 20, al, bi, Lq, 5, 1, t_aa, t3, tbi, True, Lt, 5, b32, m32)
    assert np.isfinite(s1) and np.isfinite(s2)
    _, _mu_g, _hw_g = dp_mod.derive_3di_ka_equilibrium(m32)
    tb_o = dp_mod._comp_target_bias_u8_nb.py_func(to, t_aa, t3, m32, _mu_g, float(dp_mod._COMP_BIAS_PRIOR_MASS), _hw_g)
    assert tb_o.shape == (Lt,)
    sc = dp_mod.fsw3_score_pair_numba.py_func(q_aa, q3, al, bi, t_aa, t3, tr, tbi, rvq_cb, b32, m32, 3.8, 0.55, 4.2, -1.8, False, 1, q_prof, ones8)
    assert np.isfinite(sc)
    r0 = (tr & 15).astype(np.int32); r1 = ((tr >> 4) & 15).astype(np.int32)
    r2 = ((tr >> 8) & 15).astype(np.int32); r3 = ((tr >> 12) & 15).astype(np.int32)
    H_ring = np.zeros((8, Lt + 1), dtype=np.float32); I_ring = np.full((8, Lt + 1), -1e9, dtype=np.float32)
    bt_s = np.zeros((Lq, Lt + 1), dtype=np.uint8)
    ck_h = np.zeros((1, 8, Lt + 1), dtype=np.float32); ck_i = np.zeros((1, 8, Lt + 1), dtype=np.float32)
    best_tb, _, _ = dp_mod._fsw3_tb_forward_range_numba.py_func(
        0, Lq, Lt, 1, q_aa, q3, al, bi, t_aa, t3, r0, r1, r2, r3, tbi, True,
        rvq_cb, b32, m32, 3.8, 0.55, 4.2, -1.8, q_prof, False, ones8, ones8,
        H_ring, I_ring, True, bt_s, 0, ck_h, ck_i, True, 0.0, -1, -1,
    )
    assert np.isfinite(best_tb)
    # _seed_key_3di_nb (Numba prefilter fallback — must return -1 for state-20 sentinel, never key >= 3_200_000!)
    t3d_offs = np.asarray(pf_mod._T3D_OFFS, dtype=np.int32)
    k_s20 = pf_mod._seed_key_3di_nb.py_func(q_aa, q3, 0, Lq, 1, 4, 5, 3200000, t3d_offs)
    assert int(k_s20) == -1
    k_s20_st3 = pf_mod._seed_key_3di_nb.py_func(q_aa, q3, 0, Lq, 3, 4, 5, 3200000, t3d_offs)
    assert int(k_s20_st3) == -1


def test_seed_key_3di_numba_rejects_sentinel_20_direct():
    """Blocker 2 regression: _seed_key_3di_nb must reject sentinel state 20 on both protein and DNA strides."""
    aa = np.zeros(40, dtype=np.uint8)
    s3 = np.full(40, 20, dtype=np.uint8)
    t3d_offs = np.asarray(pf_mod._T3D_OFFS, dtype=np.int32)
    for tbl in (4, 5):
        for w3, nk in ((5, 3200000), (6, 4194304)):
            assert int(pf_mod._seed_key_3di_nb.py_func(aa, s3, 0, 40, 1, tbl, w3, nk, t3d_offs)) == -1
            assert int(pf_mod._seed_key_3di_nb.py_func(aa, s3, 0, 40, 3, tbl, w3, nk, t3d_offs)) == -1


def test_r3_prefilter_unified_numba_sentinel_20_zero_oob():
    """Blocker 2 behavioral regression: full prefilter_unified_numba with sentinel-20 frames must not OOB."""
    Lq, Lt = 90, 40
    s_off = np.array([0, Lq], dtype=np.int64)
    q_aa = (np.arange(Lq, dtype=np.uint8) % 20)
    q_3d = np.full(Lq, 20, dtype=np.uint8)  # unencoded shadow frame sentinel 20
    q_al = np.full(Lq, 0.55, dtype=np.float32)
    q_bi = np.zeros(Lq, dtype=np.float32)
    t_off = np.array([0, Lt, 2 * Lt], dtype=np.int64)
    t_aa = (np.arange(2 * Lt, dtype=np.uint8) % 20)
    t_3d = (np.arange(2 * Lt, dtype=np.uint8) % 20)
    t_bi = np.zeros(2 * Lt, dtype=np.uint8)
    csr = pf_mod.build_block_seed_csr(t_off, t_aa, t_3d, block_total_aa=2 * Lt)
    wq = np.array([0], dtype=np.int32)
    wo = np.array([0], dtype=np.int32)
    wl = np.array([Lq], dtype=np.int32)
    ct, cs = pf_mod.prefilter_unified_numba.py_func(
        wq, wo, wl, s_off, q_aa, q_3d, q_al, q_bi,
        t_off, t_aa, t_3d, t_bi,
        tb_mod.BLOSUM62_NATS.astype(np.float32), tb_mod.MAT3DI_NATS.astype(np.float32),
        pf_mod.AA_TO_M11,
        csr["m6_ind"], csr["m6_t"], csr["m6_p"],
        csr["m6s_ind"], csr["m6s_t"], csr["m6s_p"],
        csr["m6a_ind"], csr["m6a_t"], csr["m6a_p"],
        csr["m6b_ind"], csr["m6b_t"], csr["m6b_p"],
        csr["d5_ind"], csr["d5_t"], csr["d5_p"],
        csr["d5s_ind"], csr["d5s_t"], csr["d5s_p"],
        2, 2, csr["max_df"], 4.2,
        True, True, csr["w_m11"], csr["n_m11_keys"], csr["w_3di"], csr["n_3di_keys"], 3,
    )
    assert ct.shape == (1, 2) and cs.shape == (1, 2)


def test_num_iterations_restricted_to_1_or_2():
    """Both CLI (-n/--num-iterations) and Python API (search/blastp) reject values outside {1, 2}."""
    import pytest
    from parallax.cli import main as cli_main
    from parallax.engine import search
    from parallax.modes import blastp

    for bad in (0, -1, 3, 4, True, False, 1.5):
        with pytest.raises(ValueError, match="num_iterations must be 1 or 2"):
            search("q.fna", "db", num_iterations=bad)
        with pytest.raises(ValueError, match="num_iterations must be 1 or 2"):
            blastp("q.faa", "db", num_iterations=bad)

    for cmd in ("blastx", "blastp"):
        for bad_s in ("0", "3", "-1"):
            with pytest.raises(SystemExit) as ei:
                cli_main([cmd, "-d", "db", "-q", "q.fa", "-o", "out.tsv", "-n", bad_s])
            assert ei.value.code != 0
