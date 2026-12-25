"""Regression tests for Joint-MGF 3Di sentinel (q_3di >= 20, t_3di >= 20),
query invalid-byte non-aliasing (incl. byte 32), ABI v7, and Numba vs C++
multi-frame blastx parity.
"""
from __future__ import annotations

import numpy as np

from parallax import _host_arrays as ha
from parallax import dp as dp_mod
from parallax import evalue as ev
from parallax.tables import AA_BG_PROBS, BLOSUM62_NATS, MAT3DI_NATS, PROF_3DI_SCALE


def _run_cpp_and_numba(
    pq, pt, po, pl, qo, q_aa, q_3di, q_alpha, q_bias,
    to, t_aa, t_3di, t_bias, bg3, *, is_protein=True,
    q_prof=None, t_rvq=None, rvq_cb=None,
):
    y_cpp = ev.solve_joint_product_mgf_ya_fast(
        pq, pt, po, pl, qo, q_aa, q_3di, q_alpha, q_bias,
        to, t_aa, t_3di, t_bias, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS, bg3,
        is_protein=is_protein, q_3di_prof_flat=q_prof, t_rvq_flat=t_rvq, rvq_cb=rvq_cb,
    )
    saved = ha.lib
    try:
        ha.lib = None
        y_nb = ev.solve_joint_product_mgf_ya_fast(
            pq, pt, po, pl, qo, q_aa, q_3di, q_alpha, q_bias,
            to, t_aa, t_3di, t_bias, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS, bg3,
            is_protein=is_protein, q_3di_prof_flat=q_prof, t_rvq_flat=t_rvq, rvq_cb=rvq_cb,
        )
    finally:
        ha.lib = saved
    return y_cpp, y_nb


def test_host_arrays_abi_v7_loaded():
    assert ha.lib is not None
    assert int(ha.lib.parallax_arrays_abi_version()) >= 7


def test_joint_mgf_query_sentinel_20_and_byte_32_non_aliasing():
    """Query 3Di values >= 20 (sentinel 20, byte 32 whose low 5 bits are 0, and 255)
    must score s3 = 0.0 without aliasing to state 19 or state 0 in C++, Numba, and tau_3di,
    while target packed confidence bits (state | (conf << 5)) remain unpacked on targets."""
    Lq, Lt = 200, 200
    bg3 = np.full(20, 0.05, dtype=np.float64)
    qo = np.array([0, Lq], dtype=np.int64)
    to = np.array([0, Lt], dtype=np.int64)
    pq = np.array([0], dtype=np.int32)
    pt = np.array([0], dtype=np.int32)
    po = np.array([0], dtype=np.int32)
    pl = np.array([Lq], dtype=np.int32)
    q_aa = np.tile(np.arange(20, dtype=np.uint8), Lq // 20)
    t_aa = np.tile(np.arange(20, dtype=np.uint8), Lt // 20)
    q_alpha = np.full(Lq, 0.55, dtype=np.float32)
    q_bias = np.zeros(Lq, dtype=np.float32)

    al = float(ev.CALIBRATED_W_3DI_MAX)
    b62_64 = BLOSUM62_NATS.astype(np.float64)
    m3_64 = MAT3DI_NATS.astype(np.float64)
    aa_bg_64 = AA_BG_PROBS.astype(np.float64)
    lam_ref = float(ev._product_mgf_root(aa_bg_64, aa_bg_64, b62_64, bg3, bg3, m3_64, al))
    g_grid = np.ascontiguousarray(ev._LAM_GRID_JNT, dtype=np.float64)
    qp_dummy = np.zeros((1, 20), dtype=np.int8)
    trvq_dummy = np.empty(0, dtype=np.uint16)
    rcb_dummy = np.zeros((1, 16, 20), dtype=np.float32)
    tb_dummy = np.empty(0, dtype=np.uint8)
    iq0 = np.array([0], dtype=np.int64)
    it0 = np.array([0], dtype=np.int64)
    uq_i32 = np.array([0], dtype=np.int32)
    uq_o32 = np.array([0], dtype=np.int32)
    uq_l32 = np.array([Lq], dtype=np.int32)

    for q3_val, t3_st in ((20, 19), (20, 0), (32, 0), (32, 19), (255, 15)):
        q_3di = np.full(Lq, q3_val, dtype=np.uint8)
        t_3di = np.tile(np.array([t3_st, (t3_st + 5) % 20], dtype=np.uint8), Lt // 2)
        yc, yn = _run_cpp_and_numba(
            pq, pt, po, pl, qo, q_aa, q_3di, q_alpha, q_bias,
            to, t_aa, t_3di, None, bg3, is_protein=True,
        )
        assert abs(float(yc[0]) - 1.0) < 1e-6, f"q_3di={q3_val}, t3={t3_st}: C++={yc[0]}"
        assert abs(float(yn[0]) - 1.0) < 1e-6, f"q_3di={q3_val}, t3={t3_st}: Numba={yn[0]}"

        y_two = np.zeros(1, dtype=np.float32)
        ha.lib.joint_mgf_two_sided_cpp(
            1, 1, 1, len(g_grid),
            ha.ptr(iq0), ha.ptr(it0), ha.ptr(uq_i32), ha.ptr(uq_o32), ha.ptr(uq_l32),
            ha.ptr(qo), ha.ptr(q_aa), ha.ptr(q_3di), ha.ptr(qp_dummy), 0, ha.ptr(q_bias),
            ha.ptr(it0), ha.ptr(to), ha.ptr(t_aa), ha.ptr(t_3di),
            ha.ptr(trvq_dummy), 0, ha.ptr(tb_dummy), 0,
            ha.ptr(rcb_dummy), ha.ptr(b62_64), ha.ptr(m3_64), ha.ptr(aa_bg_64), ha.ptr(bg3),
            float(al), float(1.0 / PROF_3DI_SCALE), ha.ptr(g_grid), float(lam_ref), 1, ha.ptr(y_two),
        )
        assert abs(min(1.0, float(y_two[0])) - 1.0) < 1e-6, f"two_sided q_3di={q3_val}: {y_two[0]}"

    # Legacy batch solver must also treat query byte 32 identically to sentinel 20 (never state 0).
    t_3di_0 = np.zeros(Lt, dtype=np.uint8)
    y_b20 = ev.solve_joint_product_mgf_ya_batch(
        pq, pt, po, pl, qo, q_aa, np.full(Lq, 20, np.uint8), q_alpha, q_bias,
        to, t_aa, t_3di_0, tb_dummy, BLOSUM62_NATS, MAT3DI_NATS, aa_bg_64, bg3, True,
    )
    y_b32 = ev.solve_joint_product_mgf_ya_batch(
        pq, pt, po, pl, qo, q_aa, np.full(Lq, 32, np.uint8), q_alpha, q_bias,
        to, t_aa, t_3di_0, tb_dummy, BLOSUM62_NATS, MAT3DI_NATS, aa_bg_64, bg3, True,
    )
    assert float(y_b20[0]) == float(y_b32[0])

    # tau_3di must ignore query byte 32 while unpacking target packed confidence bits (pat | 32).
    pat = np.tile(np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.uint8), 16)
    q3_32 = np.full(len(pat), 32, dtype=np.uint8)
    t3_packed = (pat | np.uint8(32)).astype(np.uint8)
    qo_t = np.array([0, len(pat)], dtype=np.int64)
    to_t = np.array([0, len(pat)], dtype=np.int64)
    pl_t = np.array([len(pat)], dtype=np.int32)
    pl_t32 = np.array([len(pat)], dtype=np.int32)
    iq0_32 = np.array([0], dtype=np.int32)
    tau_c32 = np.zeros(1, dtype=np.float32)
    tau_cval = np.zeros(1, dtype=np.float32)
    ha.lib.tau_3di_pairs_cpp(
        1, 1, 1, ha.ptr(iq0), ha.ptr(it0), ha.ptr(iq0_32), ha.ptr(iq0_32), ha.ptr(pl_t32),
        ha.ptr(qo_t), ha.ptr(q3_32), ha.ptr(it0), ha.ptr(to_t), ha.ptr(t3_packed), 1, ha.ptr(tau_c32),
    )
    ha.lib.tau_3di_pairs_cpp(
        1, 1, 1, ha.ptr(iq0), ha.ptr(it0), ha.ptr(iq0_32), ha.ptr(iq0_32), ha.ptr(pl_t32),
        ha.ptr(qo_t), ha.ptr(pat), ha.ptr(it0), ha.ptr(to_t), ha.ptr(t3_packed), 1, ha.ptr(tau_cval),
    )
    tau_n32 = ev.compute_symmetric_bartlett_tau_3di_pairs(pq, pt, po, pl_t, qo_t, q3_32, to_t, t3_packed, True)
    tau_nval = ev.compute_symmetric_bartlett_tau_3di_pairs(pq, pt, po, pl_t, qo_t, pat, to_t, t3_packed, True)
    assert float(tau_c32[0]) == 1.0 and float(tau_n32[0]) == 1.0
    assert abs(float(tau_cval[0]) - float(tau_nval[0])) < 1e-6 and float(tau_cval[0]) > 1.35


def test_joint_mgf_target_sentinel_20_exact_dp_channel_and_parity():
    """Target sentinel t_3di >= 20 must preserve total probability mass via the
    exact DP s3=0.0 channel (slot 20) instead of collapsing M_3(lam) -> b_t."""
    Lq, Lt = 200, 200
    bg3 = np.full(20, 0.05, dtype=np.float64)
    qo = np.array([0, Lq], dtype=np.int64)
    to = np.array([0, Lt], dtype=np.int64)
    pq = np.array([0], dtype=np.int32)
    pt = np.array([0], dtype=np.int32)
    po = np.array([0], dtype=np.int32)
    pl = np.array([Lq], dtype=np.int32)
    q_alpha = np.full(Lq, 0.55, dtype=np.float32)
    q_bias_0 = np.zeros(Lq, dtype=np.float32)
    w_idx = int(np.argmax(np.diag(BLOSUM62_NATS)))

    # 1. All-W homopolymer: AA compositional bias must remain enforced at 0%, 75%, and 100% t_3di=20.
    q_aa_w = np.full(Lq, w_idx, dtype=np.uint8)
    t_aa_w = np.full(Lt, w_idx, dtype=np.uint8)
    q_3di_div = np.tile(np.arange(20, dtype=np.uint8), Lq // 20)
    for frac in (0, 75, 100):
        t_3di = np.tile(np.arange(20, dtype=np.uint8), Lt // 20)
        if frac > 0:
            t_3di[: (Lt * frac) // 100] = 20
        yc, yn = _run_cpp_and_numba(
            pq, pt, po, pl, qo, q_aa_w, q_3di_div, q_alpha, q_bias_0,
            to, t_aa_w, t_3di, None, bg3, is_protein=True,
        )
        assert abs(float(yc[0]) - float(yn[0])) < 1e-6
        assert float(yc[0]) < 0.25, f"Bias correction collapsed at {frac}% t_3di=20: {yc[0]}"

    # 2. 50%-W AA + diverse 3Di with real comp bias: higher t_3di=20 fraction reduces negative 3Di drift,
    #    monotonically lowering y3 rather than falsely jumping back to 1.0!
    rng = np.random.default_rng(12345)
    q_aa_50 = rng.integers(0, 20, Lq, dtype=np.uint8); q_aa_50[::2] = w_idx
    t_aa_50 = rng.integers(0, 20, Lt, dtype=np.uint8); t_aa_50[::2] = w_idx
    q_3di_r = rng.integers(0, 20, Lq, dtype=np.uint8)
    t_3di_0 = rng.integers(0, 20, Lt, dtype=np.uint8)
    t_3di_75 = t_3di_0.copy(); t_3di_75[:150] = 20
    t_3di_100 = np.full(Lt, 20, dtype=np.uint8)
    q_bias = dp_mod.compute_3di_comp_bias_cpu(qo, q_aa_50, q_3di_r, MAT3DI_NATS, q_stride=1)
    t_bias_100 = dp_mod.compute_target_3di_bias_u8(to, t_aa_50, t_3di_100, MAT3DI_NATS)

    yc0, yn0 = _run_cpp_and_numba(pq, pt, po, pl, qo, q_aa_50, q_3di_r, q_alpha, q_bias, to, t_aa_50, t_3di_0, None, bg3)
    yc75, yn75 = _run_cpp_and_numba(pq, pt, po, pl, qo, q_aa_50, q_3di_r, q_alpha, q_bias, to, t_aa_50, t_3di_75, None, bg3)
    yc100, yn100 = _run_cpp_and_numba(pq, pt, po, pl, qo, q_aa_50, q_3di_r, q_alpha, q_bias, to, t_aa_50, t_3di_100, None, bg3)
    yctb, yntb = _run_cpp_and_numba(pq, pt, po, pl, qo, q_aa_50, q_3di_r, q_alpha, q_bias, to, t_aa_50, t_3di_100, t_bias_100, bg3)
    for yc, yn in ((yc0, yn0), (yc75, yn75), (yc100, yn100), (yctb, yntb)):
        assert abs(float(yc[0]) - float(yn[0])) < 1e-6
    assert float(yc0[0]) > float(yc75[0]) > float(yc100[0])
    assert float(yc100[0]) < 0.35
    assert abs(float(yctb[0]) - 0.15) < 1e-6

    # 3. Soft query profile (has_prof=True) parity on 100% t_3di=20
    q_prof = np.rint(MAT3DI_NATS[q_3di_r] * PROF_3DI_SCALE).clip(-127, 127).astype(np.int8)
    ycp, ynp = _run_cpp_and_numba(
        pq, pt, po, pl, qo, q_aa_50, q_3di_r, q_alpha, q_bias,
        to, t_aa_50, t_3di_100, None, bg3, q_prof=q_prof,
    )
    assert abs(float(ycp[0]) - float(ynp[0])) < 1e-6 and float(ycp[0]) < 0.35

    # 4. Direct joint_mgf_two_sided_cpp parity with fast precomp+solve path on 100% t_3di=20
    al = float(ev.CALIBRATED_W_3DI_MAX)
    b62_64 = BLOSUM62_NATS.astype(np.float64)
    m3_64 = MAT3DI_NATS.astype(np.float64)
    aa_bg_64 = AA_BG_PROBS.astype(np.float64)
    lam_ref = float(ev._product_mgf_root(aa_bg_64, aa_bg_64, b62_64, bg3, bg3, m3_64, al))
    g_grid = np.ascontiguousarray(ev._LAM_GRID_JNT, dtype=np.float64)
    y_two = np.zeros(1, dtype=np.float32)
    iq0 = np.array([0], dtype=np.int64)
    it0 = np.array([0], dtype=np.int64)
    uq_i32 = np.array([0], dtype=np.int32)
    uq_o32 = np.array([0], dtype=np.int32)
    uq_l32 = np.array([Lq], dtype=np.int32)
    qp_dummy = np.zeros((1, 20), dtype=np.int8)
    trvq_dummy = np.empty(0, dtype=np.uint16)
    tb_dummy = np.empty(0, dtype=np.uint8)
    rcb_dummy = np.zeros((1, 16, 20), dtype=np.float32)
    ha.lib.joint_mgf_two_sided_cpp(
        1, 1, 1, len(g_grid),
        ha.ptr(iq0), ha.ptr(it0), ha.ptr(uq_i32), ha.ptr(uq_o32), ha.ptr(uq_l32),
        ha.ptr(qo), ha.ptr(q_aa_50), ha.ptr(q_3di_r), ha.ptr(qp_dummy), 0, ha.ptr(q_bias),
        ha.ptr(it0), ha.ptr(to), ha.ptr(t_aa_50), ha.ptr(t_3di_100),
        ha.ptr(trvq_dummy), 0, ha.ptr(tb_dummy), 0,
        ha.ptr(rcb_dummy), ha.ptr(b62_64), ha.ptr(m3_64), ha.ptr(aa_bg_64), ha.ptr(bg3),
        float(al), float(1.0 / PROF_3DI_SCALE), ha.ptr(g_grid), float(lam_ref), 1, ha.ptr(y_two),
    )
    assert abs(float(y_two[0]) - float(yc100[0])) < 1e-6


def test_joint_mgf_numba_multiframe_blastx_and_full_feature_parity():
    """Numba fallback must match C++ across single active phases (0, 1, 2),
    multi-frame active phase masks with autocorrelated 3Di, and full-feature
    (q_prof + t_rvq + t_bias + packed confidence bits) inputs."""
    rng = np.random.default_rng(202604)
    Lq, Lt = 300, 120
    bg3 = np.full(20, 0.05, dtype=np.float64)
    qo = np.array([0, Lq], dtype=np.int64)
    to = np.array([0, Lt], dtype=np.int64)
    pq = np.array([0], dtype=np.int32)
    pt = np.array([0], dtype=np.int32)
    po = np.array([0], dtype=np.int32)
    pl = np.array([Lq], dtype=np.int32)
    w_idx = int(np.argmax(np.diag(BLOSUM62_NATS)))

    t_aa = np.full(Lt, w_idx, dtype=np.uint8)
    t_3di = np.tile(np.array([0, 0, 0, 0, 5, 5, 5, 5], dtype=np.uint8), Lt // 8)
    active_aa = rng.integers(0, 16, 100, dtype=np.uint8)
    active_3di = np.tile(np.array([1, 1, 1, 1, 8, 8, 8, 8, 12, 12], dtype=np.uint8), 10)
    q_bias = np.zeros(Lq, dtype=np.float32)

    ref_single = None
    for mask_phs in ((0,), (1,), (2,), (0, 2), (1, 2), (0, 1, 2)):
        q_aa = np.full(Lq, w_idx, dtype=np.uint8)
        q_3di = np.zeros(Lq, dtype=np.uint8)
        q_alpha = np.zeros(Lq, dtype=np.float32)
        for ph in mask_phs:
            q_aa[ph::3] = rng.integers(0, 16, 100, dtype=np.uint8) if len(mask_phs) > 1 else active_aa
            q_3di[ph::3] = active_3di if ph == mask_phs[0] else rng.integers(1, 20, 100, dtype=np.uint8)
            q_alpha[ph::3] = 0.55
        yc, yn = _run_cpp_and_numba(
            pq, pt, po, pl, qo, q_aa, q_3di, q_alpha, q_bias,
            to, t_aa, t_3di, None, bg3, is_protein=False,
        )
        assert abs(float(yc[0]) - float(yn[0])) < 1e-6, f"phases={mask_phs}: C++={yc[0]} vs Numba={yn[0]}"
        if len(mask_phs) == 1:
            if ref_single is None:
                ref_single = float(yc[0])
            else:
                assert abs(float(yc[0]) - ref_single) < 1e-6
                assert abs(float(yn[0]) - ref_single) < 1e-6

    # Full-feature valid (<20) parity across protein & blastx with q_prof + t_rvq + t_bias + packed t_3di
    rvq_cb = rng.normal(0.0, 0.2, size=(4, 16, 20)).astype(np.float32)
    t_aa_r = rng.integers(0, 20, Lt, dtype=np.uint8)
    t_3di_p = (rng.integers(0, 20, Lt, dtype=np.uint8) | (rng.integers(0, 8, Lt, dtype=np.uint8) << 5)).astype(np.uint8)
    t_rvq_r = rng.integers(0, 65536, Lt, dtype=np.uint16)
    t_bias_r = rng.integers(0, 40, Lt, dtype=np.uint8)
    for is_prot in (True, False):
        q_aa_r = rng.integers(0, 20, Lq, dtype=np.uint8)
        q_3di_r = rng.integers(0, 20, Lq, dtype=np.uint8)
        q_al_r = np.zeros(Lq, dtype=np.float32)
        if is_prot:
            q_al_r[:] = 0.55
        else:
            q_al_r[1::3] = 0.55
            q_al_r[2::3] = 0.45
        q_bi_r = rng.uniform(0.0, 0.5, Lq).astype(np.float32)
        q_pr_r = rng.integers(-48, 48, size=(Lq, 20), dtype=np.int8)
        yc, yn = _run_cpp_and_numba(
            pq, pt, po, pl, qo, q_aa_r, q_3di_r, q_al_r, q_bi_r,
            to, t_aa_r, t_3di_p, t_bias_r, bg3, is_protein=is_prot,
            q_prof=q_pr_r, t_rvq=t_rvq_r, rvq_cb=rvq_cb,
        )
        assert abs(float(yc[0]) - float(yn[0])) < 1e-5
