"""Unit & invariance tests for Pillar 1: Per-Locus Fold-Manifold Seed-Barycenter Retrieval."""
from __future__ import annotations

import types
import numpy as np

from parallax import _fold_manifold as fm_mod, _iterative as it_mod
from parallax.engine import ParallaxBlock


def _make_synthetic_fm_and_block(n_targets: int = 240, dim: int = 1024, m_sub: int = 64, seed: int = 202620):
    rng = np.random.default_rng(seed)
    ds = dim // m_sub
    cb = rng.normal(0.0, 0.25, size=(m_sub, 256, ds)).astype(np.float32)
    tpq = rng.integers(0, 256, size=(n_targets, m_sub), dtype=np.uint8)
    U_r, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(dim, 32)).astype(np.float32))
    d_r = rng.uniform(0.1, 1.5, size=(32,)).astype(np.float32)
    mu_c = rng.normal(0.0, 0.05, size=(dim,)).astype(np.float32)

    fm = object.__new__(fm_mod.UniversalFoldManifold)
    fm.dim = dim
    fm.mu_raw_np = np.zeros(dim, dtype=np.float32)
    fm.mu_c_np = mu_c
    fm.c_iso = 0.75
    fm.U_r_np = U_r.astype(np.float32)
    fm.d_r_np = d_r
    fm._dev_tensors = {}

    blk = types.SimpleNamespace(
        n_targets=n_targets,
        pq_centroids=cb,
        t_pq=tpq,
        _fm_cache=None,
    )
    blk.release_transient = lambda: setattr(blk, "_fm_cache", None)
    return fm, blk, rng


def _dense_twin_scores(fm, blk, wq_unit_np: np.ndarray) -> np.ndarray:
    """Reference dense-decoded whitened cosine matrix (no PQ-LUT)."""
    wt = fm.whiten_targets_by_idx(blk, np.arange(blk.n_targets, dtype=np.int64), device="cpu")
    wq = np.asarray(wq_unit_np, dtype=np.float32)
    wq = wq / np.maximum(1e-8, np.linalg.norm(wq, axis=1, keepdims=True))
    return (wq @ wt.T).astype(np.float32)


def test_asymmetric_whitened_pq_lut_matches_dense_decoded_twin():
    """Asymmetric whitened PQ-LUT matches dense target decoding within <= 1e-5 and exact top-K."""
    fm, blk, rng = _make_synthetic_fm_and_block(n_targets=260, seed=42)
    wq = rng.normal(0.0, 1.0, size=(12, fm.dim)).astype(np.float32)
    wq /= np.linalg.norm(wq, axis=1, keepdims=True)
    wq[5] = 0.0

    h0 = rng.integers(1, 2**63, size=blk.n_targets, dtype=np.uint64)
    h1 = rng.integers(1, 2**63, size=blk.n_targets, dtype=np.uint64)

    ref_full = _dense_twin_scores(fm, blk, wq)
    top_k = 32
    ids_lut, sc_lut = fm.dense_topk_whitened(wq, blk, top_k, device="cpu", return_scores=True, blk_digs=(h0, h1))

    assert np.all(ids_lut[5] == -1) and np.all(sc_lut[5] <= -1e8)
    max_abs = 0.0
    for q in range(len(wq)):
        if q == 5:
            continue
        ref_row = ref_full[q]
        ord_ref = np.lexsort((h1, h0, -np.round(ref_row.astype(np.float64), 6)))[:top_k]
        assert np.array_equal(ids_lut[q], ord_ref), f"Top-K mismatch on query {q}"
        max_abs = max(max_abs, float(np.max(np.abs(sc_lut[q] - ref_row[ids_lut[q]]))))
    assert max_abs <= 1e-5, f"max_abs_diff={max_abs} > 1e-5"


def test_1b_vs_4b_and_target_shuffle_exact_under_near_ties_duplicate_pq_and_h1_ties():
    """Exact 1b == 4b == target-row permutation even with <5e-7 near-ties, duplicate PQ64 codes, and identical h0 / distinct h1."""
    fm, blk1, rng = _make_synthetic_fm_and_block(n_targets=120, seed=77)
    dup_code = blk1.t_pq[0].copy()
    for t in range(10, 25):
        blk1.t_pq[t] = dup_code
    h0 = rng.integers(100, 2**62, size=blk1.n_targets, dtype=np.uint64)
    h1 = rng.integers(100, 2**62, size=blk1.n_targets, dtype=np.uint64)
    h0[10:25] = np.uint64(0x123456789ABCDEF0)

    wt0 = fm.whiten_targets_by_idx(blk1, [0], device="cpu")
    wq = np.vstack([wt0, rng.normal(0.0, 1.0, size=(3, fm.dim)).astype(np.float32)])
    wq /= np.linalg.norm(wq, axis=1, keepdims=True)
    top_k = 8

    i1, s1 = fm.dense_topk_whitened(wq, blk1, top_k, device="cpu", return_scores=True, blk_digs=(h0, h1))
    b1_m, t1_m = it_mod._merge_digest_tiebreak_topk([i1], [s1], top_k, [(h0, h1)])
    keys_1b = [[(int(h0[t]), int(h1[t])) for t in t1_m[q] if t >= 0] for q in range(len(wq))]

    perm = rng.permutation(blk1.n_targets)
    groups = np.array_split(perm, 4)
    ids_4, sc_4, digs_4 = [], [], []
    for g in groups:
        bl = types.SimpleNamespace(n_targets=len(g), pq_centroids=blk1.pq_centroids, t_pq=blk1.t_pq[g].copy(), _fm_cache=None)
        dg = (h0[g].copy(), h1[g].copy())
        di, ds = fm.dense_topk_whitened(wq, bl, min(len(g), top_k), device="cpu", return_scores=True, blk_digs=dg)
        ids_4.append(di); sc_4.append(ds); digs_4.append(dg)
    b4_m, t4_m = it_mod._merge_digest_tiebreak_topk(ids_4, sc_4, top_k, digs_4)
    keys_4b = [[(int(digs_4[int(b)][0][int(t)]), int(digs_4[int(b)][1][int(t)])) for b, t in zip(b4_m[q], t4_m[q]) if t >= 0] for q in range(len(wq))]

    assert keys_1b == keys_4b, "1b vs permuted-4b diverged on duplicate PQ / 128-bit (h0, h1) boundary ties!"

    # Prove _merge_digest_tiebreak_topk has NO n_b==1 bypass on <5e-7 near-ties!
    sc_near = np.array([[0.8500004, 0.8500001]], dtype=np.float32)
    id_near = np.array([[0, 1]], dtype=np.int32)
    d_near = (np.array([999, 10], dtype=np.uint64), np.array([1, 1], dtype=np.uint64))
    _, t_1b_near = it_mod._merge_digest_tiebreak_topk([id_near], [sc_near], 1, [d_near])
    b_2b_near, t_2b_near = it_mod._merge_digest_tiebreak_topk(
        [np.array([[0]], dtype=np.int32), np.array([[0]], dtype=np.int32)],
        [np.array([[0.8500004]], dtype=np.float32), np.array([[0.8500001]], dtype=np.float32)],
        1,
        [(np.array([999], dtype=np.uint64), np.array([1], dtype=np.uint64)),
         (np.array([10], dtype=np.uint64), np.array([1], dtype=np.uint64))],
    )
    assert int(t_1b_near[0, 0]) == 1 and int(b_2b_near[0, 0]) == 1 and int(t_2b_near[0, 0]) == 0


def test_release_transient_clears_fm_cache_and_use_dense_prefilter_guard():
    """release_transient() frees _fm_cache and use_dense_prefilter=False disables barycenter retrieval."""
    fm, blk, rng = _make_synthetic_fm_and_block(n_targets=40, seed=99)
    wq = rng.normal(0.0, 1.0, size=(2, fm.dim)).astype(np.float32)
    fm.dense_topk_whitened(wq, blk, 4, device="cpu")
    assert blk._fm_cache is not None and len(blk._fm_cache) == 1

    pb = object.__new__(ParallaxBlock)
    pb._csr_cpu = None; pb._gpu_dp = None; pb._gpu_dp_tried = False
    pb._gpu_csr = None; pb._gpu_csr_tried = False; pb._host_contig = None
    pb._fm_cache = {"dummy": 1}
    pb.release_transient()
    assert pb._fm_cache is None

    idx = types.SimpleNamespace(blocks=[blk], n_targets=blk.n_targets)
    models = types.SimpleNamespace(fold_manifold=fm, device="cpu")
    digs = [(np.arange(blk.n_targets, dtype=np.uint64), np.arange(blk.n_targets, dtype=np.uint64))]
    assert it_mod._retrieve_locus_fm_barycenters([[(0, 0, 1.0)]], idx, models, digs, use_dense_prefilter=False) is None
    res_on = it_mod._retrieve_locus_fm_barycenters([[(0, 0, 1.0)]], idx, models, digs, use_dense_prefilter=True)
    assert res_on is not None and res_on[1].shape == (1, blk.n_targets)
