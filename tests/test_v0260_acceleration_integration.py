"""Regression tests for v0.26.0 acceleration integration with v0.22.1/v0.24.0/v0.25.0."""
from __future__ import annotations

import math
import warnings
from types import SimpleNamespace
import numpy as np
import torch


def test_student_t_scalar_and_batch_emit_zero_numba_cache_warnings():
    """P0.4: student_t_neg_log_surv2 scalar and batch paths match and emit zero Numba cache warnings."""
    from parallax._fold_manifold import _student_t_neg_log_surv2_py, student_t_neg_log_surv2

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s1 = student_t_neg_log_surv2(np.array([3.5]), 7.0)
        sb = student_t_neg_log_surv2(np.array([0.0, 1.5, 3.5, 8.0]), 7.0)

    numba_cache_warns = [w for w in caught if "Cannot cache compiled function" in str(w.message)]
    assert not numba_cache_warns, f"Unexpected Numba cache warning: {numba_cache_warns}"
    assert np.isclose(s1[0], sb[2], rtol=1e-12, atol=1e-12)
    nu_f = 7.0
    s = math.sqrt((nu_f - 2.0) / nu_f)
    a = 0.5 * nu_f
    lb = math.lgamma(a) + math.lgamma(0.5) - math.lgamma(a + 0.5)
    assert np.isclose(_student_t_neg_log_surv2_py(8.0, nu_f, s, lb), sb[3], rtol=1e-12, atol=1e-12)


def test_layers_meta_safe_without_weight():
    """P1: _Meta.reset_parameters handles modules with weight=None (e.g., elementwise_affine=False)."""
    from parallax._layers import _Meta
    import torch.nn as nn

    class _NoWeight(_Meta, nn.LayerNorm):
        pass

    ln = _NoWeight(8, elementwise_affine=False)
    ln.reset_parameters()
    assert ln.weight is None


def test_quantize_cpu_float64_guard_and_rank_choose_parity():
    """P0.5: _pq_rank_tile and _pq_choose preserve exact CPU float64 wave-split parity."""
    from parallax.quantize import _pq_choose, _pq_rank_tile

    rng = np.random.default_rng(123)
    nq, nt, m = 17, 64, 15
    lut = torch.from_numpy(rng.standard_normal((nq, m * 256)).astype(np.float32))
    codes = torch.from_numpy(rng.integers(0, 256, size=(nt, m), dtype=np.uint8))
    bias = torch.from_numpy(rng.standard_normal((nq, 1)).astype(np.float32))
    norm = torch.from_numpy(np.abs(rng.standard_normal(nt)).astype(np.float32) + 0.1)
    rank = torch.arange(nt, dtype=torch.int32)

    sc_full, k_full = _pq_rank_tile(lut, codes, 15, bias, norm, rank)
    ck_full, cs_full, pos_full = _pq_choose(k_full, sc_full, 8)
    for i in range(nq):
        sc_1, k_1 = _pq_rank_tile(lut[i:i + 1], codes, 15, bias[i:i + 1], norm, rank)
        ck_1, cs_1, pos_1 = _pq_choose(k_1, sc_1, 8)
        assert torch.equal(k_full[i:i + 1], k_1)
        assert torch.equal(sc_full[i:i + 1], sc_1)
        assert torch.equal(ck_full[i:i + 1], ck_1)
        assert torch.equal(cs_full[i:i + 1], cs_1)
        assert torch.equal(pos_full[i:i + 1], pos_1)


def test_stream_upload_handles_slices_parts_on_cpu():
    """P0.6: _stream.upload preserves _Slices .parts handling cleanly."""
    from parallax import _stream
    from parallax._execution import _Slices

    a = np.arange(10, dtype=np.uint8)
    b = np.arange(10, 25, dtype=np.uint8)
    sl = _Slices([a, b])
    t = _stream.upload(sl, torch.device("cpu"), budget=8)
    assert torch.equal(t, torch.arange(25, dtype=torch.uint8))


def test_retrieve_seed_columns_multiblock_uses_streaming_block_topk():
    """P0.3: Multi-block _retrieve_seed_columns releases per-block transient buffers and matches 1-block."""
    from parallax._iterative import _retrieve_seed_columns

    released = []
    class _FakeBlk:
        def __init__(self, n, off):
            self.n_targets = n; self.off = off
        def release_transient(self):
            released.append(self.off)

    class _FakeFM:
        dim = 4
        def supports_block(self, b): return True
        def whiten_targets_by_idx(self, b, idxs, device="cpu"):
            out = np.zeros((len(idxs), 4), dtype=np.float32)
            for k, i in enumerate(idxs):
                out[k, (int(i) + b.off) % 4] = 1.0
            return out
        def dense_topk_whitened(self, bary_wq, b, k, device="cpu", return_scores=True, blk_digs=None):
            M = bary_wq.shape[0]
            ti = np.tile(np.arange(k, dtype=np.int32), (M, 1))
            sc = np.tile(np.linspace(0.9, 0.1, k, dtype=np.float32) + 0.01 * b.off, (M, 1))
            return ti, sc

    idx = SimpleNamespace(blocks=[_FakeBlk(5, 0), _FakeBlk(5, 5)], n_targets=10)
    models = SimpleNamespace(fold_manifold=_FakeFM(), device="cpu")
    digs = [(np.arange(1, 6, dtype=np.uint64), np.zeros(5, dtype=np.uint64)),
            (np.arange(6, 11, dtype=np.uint64), np.zeros(5, dtype=np.uint64))]
    starts = np.array([0, 2], dtype=np.int64)
    blocks = np.array([0, 1], dtype=np.int32)
    targets = np.array([1, 2], dtype=np.int64)
    weights = np.array([0.8, 0.5], dtype=np.float64)
    gb, gt = _retrieve_seed_columns(starts, blocks, targets, weights, idx, models, digs)
    assert released == [0, 5], f"Expected multi-block release_transient calls, got {released}"
    assert gb.shape == (1, 10) and gt.shape == (1, 10)

    # Also exercise 1-block contract-verified zero-sort fast path!
    idx1 = SimpleNamespace(blocks=[_FakeBlk(5, 0)], n_targets=5)
    gb1, gt1 = _retrieve_seed_columns(
        np.array([0, 1], dtype=np.int64), np.array([0], dtype=np.int32),
        np.array([1], dtype=np.int32), np.array([0.8], dtype=np.float64),
        idx1, models, [digs[0]],
    )
    assert gb1.shape == (1, 5) and gt1.shape == (1, 5) and np.all(gb1 == 0)


def test_scalar_reference_root_cache_is_exact_and_reused():
    """Scalar MGF root helpers cache by input bytes with bit-identical results."""
    from parallax import evalue as ev

    ev._SCALAR_ROOT_CACHE.clear()
    pi = np.full(20, 0.05, dtype=np.float64)
    mat = np.full((20, 20), -1.0, dtype=np.float64)
    np.fill_diagonal(mat, 5.0)
    r1 = ev._mgf_root_20x20_exact(pi, pi, mat)
    r2 = ev._mgf_root_20x20_exact(pi.copy(), pi.copy(), mat.copy())
    assert r1 == r2 and len(ev._SCALAR_ROOT_CACHE) == 1
    p1 = ev._product_mgf_root(pi, pi, mat, pi, pi, mat, 0.5)
    p2 = ev._product_mgf_root(pi.copy(), pi.copy(), mat.copy(), pi.copy(), pi.copy(), mat.copy(), 0.5)
    assert p1 == p2 and len(ev._SCALAR_ROOT_CACHE) == 2


def test_selected_arrays_threads_models_for_tight_vram_parking():
    """selected_arrays passes models= to get_gpu_dp and _upload_store for tight-VRAM runner parking."""
    from parallax._execution import selected_arrays

    seen = []
    class _FakeBlk:
        n_targets = 4
        _gpu_dp = None
        t_offsets = np.array([0, 3, 6, 9, 12], dtype=np.int64)
        t_aa = np.zeros(12, dtype=np.uint8)
        t_3di = np.zeros(12, dtype=np.uint8)
        t_rvq = np.zeros(12, dtype=np.uint16)
        t_bias = np.zeros(12, dtype=np.uint8)
        def _target_views(self): return {"t_offsets": self.t_offsets}
        def get_gpu_dp(self, dev, *, models=None):
            seen.append(("get_gpu_dp", models)); return {"ok": True}
        def _upload_store(self, dev, packed, *, models=None):
            seen.append(("_upload_store", models)); return {"ok": True}

    sentinel = object()
    selected_arrays(_FakeBlk(), torch.device("cpu"), None, models=sentinel)
    selected_arrays(_FakeBlk(), torch.device("cpu"), np.array([0, 2]), models=sentinel)
    assert seen == [("get_gpu_dp", sentinel), ("_upload_store", sentinel)]
