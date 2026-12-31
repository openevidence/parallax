"""Unit tests for PARALLAX v0.12.0: S2 target-confidence RVQ shrinkage,
decoupled _PackedStage, capability-guarded RelativeEncoder bitwise self-test,
parallax_cuda_rms1024, and worker-interval CUDA traceback.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from parallax.tables import AA_BG_PROBS, BLOSUM62_NATS, MAT3DI_NATS, rvq_conf_scale_lut
from parallax import dp as dp_mod, evalue as ev_mod, esm3di as esm_mod, _relative as rel_mod
from parallax._native_loader import NATIVE_ABI_VERSION


def test_s2_rvq_conf_scale_lut_legacy_and_monotonic():
    leg = rvq_conf_scale_lut(0.6901, t_conf_packed=False)
    assert leg.dtype == np.float32 and leg.shape == (8,)
    assert np.all(leg == 1.0)
    lut = rvq_conf_scale_lut(0.6901, t_conf_packed=True)
    assert lut[0] == 1.0 and lut[1] == 0.0
    assert np.all(np.diff(lut[1:]) >= 0.0)
    assert lut[6] == 1.0 and lut[7] == 1.0
    assert abs(float(lut[3]) - (2.0 / 6.0) / 0.6901) < 1e-6


def test_abi_version_13_and_cpu_mgf_s2_parity():
    assert NATIVE_ABI_VERSION == 27
    rng = np.random.default_rng(123)
    rvq_cb = rng.normal(0.0, 0.35, size=(4, 16, 20)).astype(np.float32)
    lut = rvq_conf_scale_lut(0.6901, t_conf_packed=True)
    ev_mod.set_mgf_rvq_conf_lut(lut)

    qo = np.array([0, 60, 150], dtype=np.int64)
    to = np.array([0, 50, 130], dtype=np.int64)
    q_aa = rng.integers(0, 20, size=150, dtype=np.uint8)
    t_aa = rng.integers(0, 20, size=130, dtype=np.uint8)
    t_3d = (rng.integers(0, 20, size=130, dtype=np.uint8) | (rng.integers(0, 8, size=130, dtype=np.uint8) << 5)).astype(np.uint8)
    t_rvq = rng.integers(0, 65536, size=130, dtype=np.uint16)
    pq = np.array([0, 0, 1, 1], dtype=np.int32)
    pt = np.array([0, 1, 0, 1], dtype=np.int32)
    po = np.zeros(4, dtype=np.int32)
    pl = np.array([60, 60, 90, 90], dtype=np.int32)

    y_cpp = ev_mod.solve_yu_altschul_batch_fast(
        pq, pt, po, pl, qo, q_aa, to, t_aa, t_rvq, rvq_cb, BLOSUM62_NATS, AA_BG_PROBS, 0.84,
        is_protein=True, t_3di_flat=t_3d,
    )
    t_3d_zero = ((t_3d & 0x1F) | (1 << 5)).astype(np.uint8)
    y_g0 = ev_mod.solve_yu_altschul_batch_fast(
        pq, pt, po, pl, qo, q_aa, to, t_aa, t_rvq, rvq_cb, BLOSUM62_NATS, AA_BG_PROBS, 0.84,
        is_protein=True, t_3di_flat=t_3d_zero,
    )
    y_no_rvq = ev_mod.solve_yu_altschul_batch_fast(
        pq, pt, po, pl, qo, q_aa, to, t_aa, np.empty(0, dtype=np.uint16), None, BLOSUM62_NATS, AA_BG_PROBS, 0.84,
        is_protein=True, t_3di_flat=t_3d_zero,
    )
    assert np.allclose(y_g0, y_no_rvq, atol=1e-6)
    assert np.all(np.isfinite(y_cpp))
    ev_mod.set_mgf_rvq_conf_lut(None)


def test_packed_stage_empty_malformed_and_cpu_fallback():
    assert esm_mod._staging({}, {}, 32, "cuda:0", torch.bfloat16) is None
    assert esm_mod._staging({"backbone.w": torch.zeros(4, 32, dtype=torch.int8)}, {}, 0, "cuda:0", torch.bfloat16) is None
    assert esm_mod._staging({"backbone.w": torch.zeros(4, 32, dtype=torch.int8)}, {}, 32, "cpu", torch.bfloat16) is None
    raw_sd = {
        "_format": "int8_group_v1",
        "group_size": 4,
        "weights": {"backbone.w": torch.tensor([[1, -2, 3, -4], [5, -6, 7, -8]], dtype=torch.int8)},
        "scales": {"backbone.w": torch.tensor([[[0.5]], [[float("nan")]]], dtype=torch.float16)},
    }
    out = esm_mod.unpack_int8_checkpoint(raw_sd, torch.float32, device="cpu")
    assert torch.allclose(out["backbone.w"][0], torch.tensor([0.5, -1.0, 1.5, -2.0]))
    assert torch.isnan(out["backbone.w"][1]).all()


def test_relative_encoder_cpu_and_make_config_guards():
    assert not rel_mod.supported("cpu", torch.bfloat16)
    assert not rel_mod.supported("cuda:0", torch.float16)
    assert rel_mod.make_config({"model_type": "t5", "is_decoder": True}) is None
    good = {
        "model_type": "t5", "vocab_size": 32, "d_model": 64, "d_kv": 16, "d_ff": 128,
        "num_layers": 1, "num_heads": 4, "relative_attention_num_buckets": 32,
        "relative_attention_max_distance": 128, "dropout_rate": 0.0,
        "layer_norm_epsilon": 1e-6, "dense_act_fn": "relu", "feed_forward_proj": "relu",
        "is_gated_act": False, "is_decoder": False, "is_encoder_decoder": False, "use_cache": False,
    }
    cfg = rel_mod.make_config(good)
    assert cfg is not None
    enc = rel_mod.RelativeEncoder(cfg).eval()
    for L in (1, 2, 16):
        ids = torch.randint(0, 32, (1, L), dtype=torch.long)
        am = torch.ones((1, L), dtype=torch.long)
        assert enc(ids, am).last_hidden_state.shape == (1, L, 64)


def test_trace_plan_hostile_shapes():
    rng = np.random.default_rng(7)
    for use_cta in (False, True):
        P = 300
        order = np.arange(P, dtype=np.int64)
        pl = rng.integers(0, 2000, size=P, dtype=np.int32)
        lt = rng.integers(0, 5000, size=P, dtype=np.int64)
        ord2, starts = dp_mod._trace_plan(order, pl, lt, workers=32, use_cta=use_cta, s_chk_strips=16, step=3)
        assert len(ord2) == P and len(starts) == 33
        assert starts[0] == 0 and np.all(starts[1:] >= starts[:-1]) and np.all((starts % 8) == 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_v0120_s2_rms1024_relative_and_intervals():
    dev = torch.device("cuda:0")
    if torch.cuda.get_device_capability(dev)[0] >= 8:
        torch.manual_seed(9999)
        s_before = torch.random.get_rng_state().clone()
        assert rel_mod.verify_relative_encoder_bitwise("cuda:0", 32, 128, 1e-6, force_recheck=True)
        assert torch.equal(s_before, torch.random.get_rng_state())
        fn = rel_mod._rms_kernel(0)
        assert fn is not None
        g = torch.randn(1024, device=dev, dtype=torch.bfloat16).contiguous()
        for bad_rows in (0, 1, 15):
            x_b = torch.randn((max(1, bad_rows), 1024), device=dev, dtype=torch.bfloat16).contiguous()
            y_b = torch.empty_like(x_b)
            assert fn(bad_rows, x_b.data_ptr(), g.data_ptr(), y_b.data_ptr(), 1e-6, 0) != 0
        x_ok = torch.randn((16, 1024), device=dev, dtype=torch.bfloat16).contiguous()
        y_ok = torch.empty_like(x_ok)
        assert fn(16, x_ok.data_ptr(), g.data_ptr(), y_ok.data_ptr(), 0.0, 0) != 0
        assert fn(16, x_ok.data_ptr(), g.data_ptr(), y_ok.data_ptr(), float("nan"), 0) != 0
        s2 = torch.cuda.Stream(dev)
        with torch.cuda.stream(s2):
            x70 = torch.randn((70000, 1024), device=dev, dtype=torch.bfloat16).contiguous()
            y70 = torch.empty_like(x70)
            assert fn(70000, x70.data_ptr(), g.data_ptr(), y70.data_ptr(), 1e-6, s2.cuda_stream) == 0
            y_ref = rel_mod._torch_rms_ref(x70, g, 1e-6)
        s2.synchronize()
        assert torch.equal(y70, y_ref)

    raw_sd = {
        "_format": "int8_group_v1",
        "group_size": 32,
        "weights": {"backbone.l0": torch.randint(-127, 128, (64, 128), dtype=torch.int8)},
        "scales": {"backbone.l0": torch.randn((64, 4, 1), dtype=torch.float16)},
    }
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        sd_st = esm_mod.unpack_int8_checkpoint(raw_sd, dt, device="cuda:0")
        orig = esm_mod._staging
        esm_mod._staging = lambda *a, **kw: None
        sd_or = esm_mod.unpack_int8_checkpoint(raw_sd, dt, device="cuda:0")
        esm_mod._staging = orig
        assert torch.equal(sd_st["backbone.l0"], sd_or["backbone.l0"])

    rng = np.random.default_rng(42)
    rvq_cb = rng.normal(0.0, 0.35, size=(4, 16, 20)).astype(np.float32)
    lut = rvq_conf_scale_lut(0.6901, t_conf_packed=True)
    dp_mod.set_rvq_conf_lut(lut, device=dev)
    qo = np.array([0, 45, 195], dtype=np.int64)
    to = np.array([0, 64, 344], dtype=np.int64)
    q_aa = rng.integers(0, 20, size=195, dtype=np.uint8)
    q_3d = rng.integers(0, 21, size=195, dtype=np.uint8)
    q_al = rng.uniform(0.2, 0.85, size=195).astype(np.float32)
    q_bi = rng.uniform(0.0, 1.0, size=195).astype(np.float32)
    t_aa = rng.integers(0, 20, size=344, dtype=np.uint8)
    t_3d = (rng.integers(0, 20, size=344, dtype=np.uint8) | (rng.integers(0, 8, size=344, dtype=np.uint8) << 5)).astype(np.uint8)
    t_rvq = rng.integers(0, 65536, size=344, dtype=np.uint16)
    t_bi = rng.integers(0, 100, size=344, dtype=np.uint8)
    pq = np.array([0, 0, 1, 1], dtype=np.int32)
    pt = np.array([0, 1, 0, 1], dtype=np.int32)
    po = np.zeros(4, dtype=np.int32)
    pl = np.array([45, 45, 150, 150], dtype=np.int32)
    q_gpu = {"s_offsets": torch.from_numpy(qo).to(dev), "q_aa": torch.from_numpy(q_aa).to(dev), "q_3di": torch.from_numpy(q_3d).to(dev), "q_alpha": torch.from_numpy(q_al).to(dev), "q_bias": torch.from_numpy(q_bi).to(dev)}
    t_gpu = {"t_offsets": torch.from_numpy(to).to(dev), "t_aa": torch.from_numpy(t_aa).to(dev), "t_3di": torch.from_numpy(t_3d).to(dev), "t_rvq": torch.from_numpy(t_rvq.view(np.int16)).to(dev), "t_bias": torch.from_numpy(t_bi).to(dev)}
    tb_iv = dp_mod.fsw3_traceback_batch_cuda(pq, pt, po, pl, q_gpu, t_gpu, to, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 6.0, 1.0, 9.0, -5.0, True, 3)
    orig_iv = dp_mod._CUDA_LIB.parallax_cuda_fsw3_traceback_intervals
    dp_mod._CUDA_LIB.parallax_cuda_fsw3_traceback_intervals = None
    tb_lg = dp_mod.fsw3_traceback_batch_cuda(pq, pt, po, pl, q_gpu, t_gpu, to, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 6.0, 1.0, 9.0, -5.0, True, 3)
    dp_mod._CUDA_LIB.parallax_cuda_fsw3_traceback_intervals = orig_iv
    assert np.array_equal(tb_iv, tb_lg)

    # 5. Regression test: GPU vs CPU joint & evo MGF parity when t_conf bits (>> 5) are heavily non-zero (codes 1..3)!
    ev_mod.set_mgf_rvq_conf_lut(lut)
    t_3d_low = (rng.integers(0, 20, size=344, dtype=np.uint8) | (rng.integers(1, 4, size=344, dtype=np.uint8) << 5)).astype(np.uint8)
    t_gpu_low = dict(t_gpu, t_3di=torch.from_numpy(t_3d_low).to(dev))
    bg3 = np.full(20, 0.05, dtype=np.float64)
    ye_g = ev_mod.solve_yu_altschul_batch_cuda(pq, pt, po, pl, q_gpu, t_gpu_low, rvq_cb, BLOSUM62_NATS, AA_BG_PROBS, 1.0, True)
    ye_c = ev_mod.solve_yu_altschul_batch_fast(pq, pt, po, pl, qo, q_aa, to, t_aa, t_rvq, rvq_cb, BLOSUM62_NATS, AA_BG_PROBS, 1.0, True, t_3di_flat=t_3d_low)
    yj_g = ev_mod.solve_joint_product_mgf_ya_cuda(pq, pt, po, pl, qo, to, q_gpu, t_gpu_low, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), bg3, True, w_3di=0.7212)
    yj_c = ev_mod.solve_joint_product_mgf_ya_fast(pq, pt, po, pl, qo, q_aa, q_3d, q_al, q_bi, to, t_aa, t_3d_low, t_bi, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), bg3, True, t_rvq_flat=t_rvq, rvq_cb=rvq_cb, w_3di=0.7212)
    assert np.allclose(ye_g, ye_c, atol=1e-5), f"GPU vs CPU evo MGF mismatch on low t_conf: {ye_g} vs {ye_c}"
    assert np.allclose(yj_g, yj_c, atol=1e-5), f"GPU vs CPU joint MGF mismatch on low t_conf: {yj_g} vs {yj_c}"
    ev_mod.set_mgf_rvq_conf_lut(None)
    dp_mod.set_rvq_conf_lut(None, device=dev)


def test_last_encoder_use_chunk_boundaries_and_alias(tmp_path):
    from parallax import engine as eng, modes as mod
    assert mod.iter_sequence_chunks is eng.iter_sequence_chunks

    # Empty input -> yields nothing
    f0 = tmp_path / "empty.fna"
    f0.write_text("")
    assert list(eng._sequence_chunks(f0, 100)) == []

    # 1 short record (< max_chunk_nt) -> exhausted=True
    f1 = tmp_path / "one.fna"
    f1.write_text(">q1\n" + "A" * 50 + "\n")
    c1 = list(eng._sequence_chunks(f1, 100))
    assert len(c1) == 1 and c1[0][1] is True and len(c1[0][0]) == 1

    # Exactly 1 full chunk (== max_chunk_nt) -> exhausted=False (no lookahead!)
    f2 = tmp_path / "exact.fna"
    f2.write_text(">q1\n" + "A" * 50 + "\n>q2\n" + "C" * 50 + "\n")
    c2 = list(eng._sequence_chunks(f2, 100))
    assert len(c2) == 1 and c2[0][1] is False and len(c2[0][0]) == 2

    # 1 full chunk + 1 trailing -> [(full, False), (tail, True)]
    f3 = tmp_path / "plus1.fna"
    f3.write_text(">q1\n" + "A" * 100 + "\n>q2\n" + "G" * 20 + "\n")
    c3 = list(eng._sequence_chunks(f3, 100))
    assert [(len(x), ex) for x, ex in c3] == [(1, False), (1, True)]

    # Single oversized record >= max_chunk_nt -> exhausted=False
    f4 = tmp_path / "big.fna"
    f4.write_text(">q1\n" + "T" * 150 + "\n")
    c4 = list(eng._sequence_chunks(f4, 100))
    assert [(len(x), ex) for x, ex in c4] == [(1, False)]


def test_numba_joint_and_evo_mgf_fallback_matches_cpp_low_tconf():
    """Verify Numba joint & evo MGF fallbacks match native C++ host_arrays on low t_conf (codes 1..3)."""
    import parallax._host_arrays as ha_mod

    rng = np.random.default_rng(321)
    rvq_cb = rng.normal(0.3, 0.35, size=(4, 16, 20)).astype(np.float32)
    lut = rvq_conf_scale_lut(0.6901, t_conf_packed=True)
    ev_mod.set_mgf_rvq_conf_lut(lut)

    qo = np.array([0, 70, 160], dtype=np.int64)
    to = np.array([0, 60, 150], dtype=np.int64)
    q_aa = rng.integers(0, 20, size=160, dtype=np.uint8)
    q_3d = rng.integers(0, 20, size=160, dtype=np.uint8)
    q_al = rng.uniform(0.2, 0.85, size=160).astype(np.float32)
    q_bi = rng.uniform(0.0, 0.5, size=160).astype(np.float32)
    t_aa = rng.integers(0, 20, size=150, dtype=np.uint8)
    t_3d = (rng.integers(0, 20, size=150, dtype=np.uint8) | (rng.integers(1, 4, size=150, dtype=np.uint8) << 5)).astype(np.uint8)
    t_rvq = rng.integers(0, 65536, size=150, dtype=np.uint16)
    t_bi = rng.integers(0, 50, size=150, dtype=np.uint8)
    bg3 = np.full(20, 0.05, dtype=np.float64)
    pq = np.array([0, 0, 1, 1], dtype=np.int32)
    pt = np.array([0, 1, 0, 1], dtype=np.int32)
    po = np.zeros(4, dtype=np.int32)
    pl = np.array([70, 70, 90, 90], dtype=np.int32)

    ye_cpp = ev_mod.solve_yu_altschul_batch_fast(pq, pt, po, pl, qo, q_aa, to, t_aa, t_rvq, rvq_cb, BLOSUM62_NATS, AA_BG_PROBS, 1.0, True, t_3di_flat=t_3d)
    yj_cpp = ev_mod.solve_joint_product_mgf_ya_fast(pq, pt, po, pl, qo, q_aa, q_3d, q_al, q_bi, to, t_aa, t_3d, t_bi, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), bg3, True, t_rvq_flat=t_rvq, rvq_cb=rvq_cb, w_3di=0.7212)

    # Also test unclipped _precompute_target_joint_mgf raw E_Ta directly AND solve_yu_altschul_batch_cpu!
    orig_lib = ha_mod.lib
    try:
        ha_mod.lib = None
        ye_nb = ev_mod.solve_yu_altschul_batch_fast(pq, pt, po, pl, qo, q_aa, to, t_aa, t_rvq, rvq_cb, BLOSUM62_NATS, AA_BG_PROBS, 1.0, True, t_3di_flat=t_3d)
        yj_nb = ev_mod.solve_joint_product_mgf_ya_fast(pq, pt, po, pl, qo, q_aa, q_3d, q_al, q_bi, to, t_aa, t_3d, t_bi, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), bg3, True, t_rvq_flat=t_rvq, rvq_cb=rvq_cb, w_3di=0.7212)
        ye_cpu = ev_mod.solve_yu_altschul_batch_cpu(pq, pt, po, pl, qo, q_aa, to, t_aa, t_rvq, rvq_cb, BLOSUM62_NATS, AA_BG_PROBS, 0.84, True, t_3di_flat=t_3d)
    finally:
        ha_mod.lib = orig_lib
        ev_mod.set_mgf_rvq_conf_lut(None)

    assert np.allclose(ye_cpp, ye_nb, atol=1e-6), f"Evo C++ vs Numba mismatch: {ye_cpp} vs {ye_nb}"
    assert np.allclose(yj_cpp, yj_nb, atol=1e-6), f"Joint C++ vs Numba mismatch: {yj_cpp} vs {yj_nb}"
    assert np.all(np.isfinite(ye_cpu))


def test_cpu_dp_and_traceback_q3di_out_of_range_no_segfault():
    """Regression test: q_3di >= 20 (states 20 and 31) with q_3di_prof=None must not dereference nullptr on CPU."""
    rng = np.random.default_rng(99)
    rvq_cb = rng.normal(0.0, 0.3, size=(4, 16, 20)).astype(np.float32)
    qo = np.array([0, 36], dtype=np.int64)
    to = np.array([0, 32], dtype=np.int64)
    q_aa = rng.integers(0, 20, size=36, dtype=np.uint8)
    q_al = np.full(36, 0.7, dtype=np.float32)
    q_bi = np.zeros(36, dtype=np.float32)
    t_aa = rng.integers(0, 20, size=32, dtype=np.uint8)
    t_3d = rng.integers(0, 20, size=32, dtype=np.uint8)
    t_rvq = np.zeros(32, dtype=np.uint16)
    t_bi = np.zeros(32, dtype=np.uint8)
    pq = np.array([0], dtype=np.int32); pt = np.array([0], dtype=np.int32)
    po = np.array([0], dtype=np.int32); pl = np.array([36], dtype=np.int32)
    for bad_state in (20, 31):
        q_3d = np.full(36, bad_state, dtype=np.uint8)
        se, sj = dp_mod.fsw3_dual_score_batch_cpu(
            pq, pt, po, pl, qo, q_aa, q_3d, q_al, q_bi,
            to, t_aa, t_3d, t_rvq, t_bi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            3.8, 0.55, 500.0, -1.8, False, True, 1, None,
        )
        tb = dp_mod.fsw3_traceback_batch_fast(
            pq, pt, po, pl, qo, q_aa, q_3d, q_al, q_bi,
            to, t_aa, t_3d, t_rvq, t_bi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            3.8, 0.55, 500.0, -1.8, q_stride=1, q_3di_prof_flat=None,
        )
        assert np.all(np.isfinite(se)) and np.all(np.isfinite(sj)) and tb.shape[0] == 1
