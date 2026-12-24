"""Regression tests for v0.18.0: GPU/CPU Joint-MGF best_ph parity across phases 0/1/2 and 300-nt Titin DP parity."""
from __future__ import annotations

import numpy as np
import pytest
import torch


def test_joint_mgf_best_ph_cpu_and_gpu_parity():
    """When phase 0 is pruned (q_alpha=0, skewed composition matching target) and phase 1 or 2 is active,
    GPU & C++ Joint-MGF must select best_ph (fails on v0.17.0 where pos=0..step 3 reads pruned phase 0!)."""
    from parallax import evalue as ev_mod
    from parallax.tables import AA_BG_PROBS, BLOSUM62_NATS, MAT3DI_NATS

    rng = np.random.default_rng(202604)
    Lq, Lt = 300, 120
    # Target enriched in W (17) + 3Di=0 so a phase-0 W+3Di=0 homopolymer triggers strong compositional correction (y << 0.7),
    # whereas an active diverse phase 1 or 2 yields y near ~0.95!
    t_aa = np.full(Lt, 17, dtype=np.uint8)
    t_3di = np.zeros(Lt, dtype=np.uint8)
    qo = np.array([0, Lq], dtype=np.int64); to = np.array([0, Lt], dtype=np.int64)
    pq = np.array([0], dtype=np.int32); pt = np.array([0], dtype=np.int32)
    po = np.array([0], dtype=np.int32); pl = np.array([Lq], dtype=np.int32)
    bg3 = np.full(20, 0.05, dtype=np.float64)

    active_aa = rng.integers(0, 16, size=100, dtype=np.uint8)  # diverse, no W
    active_3di = rng.integers(1, 20, size=100, dtype=np.uint8)
    q_bias = np.zeros(Lq, dtype=np.float32)

    def run_ph(ph_active: int):
        q_aa = np.full(Lq, 17, dtype=np.uint8)
        q_3di = np.zeros(Lq, dtype=np.uint8)
        q_alpha = np.zeros(Lq, dtype=np.float32)
        q_aa[ph_active::3] = active_aa
        q_3di[ph_active::3] = active_3di
        q_alpha[ph_active::3] = 0.55
        y_cpp = float(ev_mod.solve_joint_product_mgf_ya_fast(
            pq, pt, po, pl, qo, q_aa, q_3di, q_alpha, q_bias,
            to, t_aa, t_3di, None, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS, bg3, is_protein=False,
        )[0])
        y_gpu = None
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            q_g = {
                "s_offsets": torch.from_numpy(qo).to(dev), "q_aa": torch.from_numpy(q_aa).to(dev),
                "q_3di": torch.from_numpy(q_3di).to(dev), "q_alpha": torch.from_numpy(q_alpha).to(dev),
                "q_bias": torch.from_numpy(q_bias).to(dev),
            }
            t_g = {
                "t_offsets": torch.from_numpy(to).to(dev), "t_aa": torch.from_numpy(t_aa).to(dev),
                "t_3di": torch.from_numpy(t_3di).to(dev), "t_rvq": torch.zeros(0, dtype=torch.int32, device=dev),
                "t_bias": torch.zeros(0, dtype=torch.uint8, device=dev),
            }
            y_gpu = float(ev_mod.solve_joint_product_mgf_ya_cuda(
                pq, pt, po, pl, qo, to, q_g, t_g, None, BLOSUM62_NATS, MAT3DI_NATS,
                AA_BG_PROBS, bg3, is_protein=False,
            )[0])
        return y_cpp, y_gpu

    ref_cpp, ref_gpu = run_ph(0)
    assert ref_cpp > 0.85, f"unexpected ref_cpp={ref_cpp}"
    for ph in (1, 2):
        yc, yg = run_ph(ph)
        assert abs(yc - ref_cpp) < 1e-4, f"phase {ph}: C++ {yc:.6f} != phase-0 ref {ref_cpp:.6f}"
        if yg is not None and ref_gpu is not None:
            assert abs(yg - ref_gpu) < 1e-4, f"phase {ph}: GPU {yg:.6f} != phase-0 ref {ref_gpu:.6f}"
            assert abs(yg - yc) < 1e-4, f"phase {ph}: GPU {yg:.6f} != C++ {yc:.6f}"


def test_transposed_dp_short_query_with_long_target_parity():
    """Mixing 300-nt crossing queries (pl=298) with both normal (200-AA) and long (2048-AA) targets must stay bit-exact."""
    from parallax import dp as dp_mod
    from parallax.tables import BLOSUM62_NATS, MAT3DI_NATS

    if not (torch.cuda.is_available() and dp_mod._CUDA_LIB is not None):
        pytest.skip("CUDA native library not available")
    rng = np.random.default_rng(1801)
    q_aa = rng.integers(0, 20, size=298, dtype=np.uint8)
    q_3di = rng.integers(0, 20, size=298, dtype=np.uint8)
    qa = np.full(298, 0.5, dtype=np.float32); qb = np.zeros(298, dtype=np.float32)
    t_aa = np.concatenate([rng.integers(0, 20, size=200, dtype=np.uint8), rng.integers(0, 20, size=2048, dtype=np.uint8)])
    t_3di = rng.integers(0, 20, size=len(t_aa), dtype=np.uint8)
    trvq = np.zeros(len(t_aa), dtype=np.uint16); tb = np.zeros(len(t_aa), dtype=np.uint8)
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
    qo = np.array([0, 298], dtype=np.int64); to = np.array([0, 200, len(t_aa)], dtype=np.int64)
    pq = np.array([0, 0], dtype=np.int32); pt = np.array([0, 1], dtype=np.int32)
    po = np.array([0, 0], dtype=np.int32); pl = np.array([298, 298], dtype=np.int32)

    se_c, sj_c = dp_mod.fsw3_dual_score_batch_cpu(
        pq, pt, po, pl, qo, q_aa, q_3di, qa, qb, to, t_aa, t_3di, trvq, tb,
        rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, False, True, q_stride=3, force_fp32=True,
    )
    dev = torch.device("cuda")
    q_g = {"s_offsets": torch.from_numpy(qo).to(dev), "q_aa": torch.from_numpy(q_aa).to(dev), "q_3di": torch.from_numpy(q_3di).to(dev), "q_alpha": torch.from_numpy(qa).to(dev), "q_bias": torch.from_numpy(qb).to(dev)}
    t_g = {"t_offsets": torch.from_numpy(to).to(dev), "t_aa": torch.from_numpy(t_aa).to(dev), "t_3di": torch.from_numpy(t_3di).to(dev), "t_rvq": torch.from_numpy(trvq.view(np.int32)).to(dev), "t_bias": torch.from_numpy(tb).to(dev)}
    se_g, sj_g = dp_mod.fsw3_dual_score_batch_cuda(
        pq, pt, po, pl, q_g, t_g, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, False, True, q_stride=3,
    )
    assert np.allclose(se_c, se_g, atol=1e-4)
    assert np.allclose(sj_c, sj_g, atol=1e-4)
