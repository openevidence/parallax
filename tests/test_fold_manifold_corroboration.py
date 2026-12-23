"""Hardened unit & contract tests for PARALLAX v0.16.0 Universal Fold-Manifold & 3-Channel Corroboration."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from parallax import _fold_manifold as fm_mod, _host_arrays as ha_mod, evalue as ev_mod


def _make_synth_fm(tmp_path: Path, dim: int = 32, seed: int = 17) -> tuple[fm_mod.UniversalFoldManifold, np.ndarray]:
    rng = np.random.default_rng(seed)
    mu_raw = rng.normal(0.0, 0.2, size=dim).astype(np.float32)
    mu_c = rng.normal(0.0, 0.05, size=dim).astype(np.float32)
    Q, _ = np.linalg.qr(rng.normal(size=(dim, 8)))
    U_r = Q.astype(np.float16)
    d_r = np.linspace(-3.0, -0.5, 8, dtype=np.float32)
    pq_cb = rng.normal(0.0, 0.2, size=(4, 256, dim // 4)).astype(np.float32)
    npz_p = tmp_path / "synth_fm.npz"
    np.savez_compressed(
        npz_p,
        model_sha256=np.array("deadbeef"),
        hidden_size=np.array(dim, dtype=np.int32),
        mu_raw=mu_raw,
        mu_c=mu_c,
        c_iso=np.array(5.0, dtype=np.float32),
        U_r=U_r,
        d_r=d_r,
        pq_centroids_univ=pq_cb.astype(np.float16),
        mu_rev_cos=np.array(-0.005, dtype=np.float64),
        sigma_rev=np.array(0.08, dtype=np.float64),
        nu_mle=np.array(3.1, dtype=np.float64),
        lam_c_bp=np.array(0.142, dtype=np.float64),
        K_c_bp=np.array(5.4e-7, dtype=np.float64),
        lam_c_bx=np.array(0.144, dtype=np.float64),
        K_c_bx=np.array(3.9e-7, dtype=np.float64),
        m_eff_3ch_bp=np.array(3.0, dtype=np.float64),
        m_eff_3ch_bx=np.array(3.0, dtype=np.float64),
    )
    return fm_mod.UniversalFoldManifold(npz_p, expected_sha256="deadbeef", expected_dim=dim), pq_cb


def test_native_vs_numba_m_eff_3_parity():
    """MUST FAIL on pre-v0.16.0 libparallax_arrays (where host_arrays.cpp clamped m_eff to 2.0)!"""
    assert ha_mod.lib is not None, "Native libparallax_arrays must be built"
    assert int(ha_mod.lib.parallax_arrays_abi_version()) >= 2
    n = 16
    nom = np.arange(n, dtype=np.int64)
    q = np.zeros(n, dtype=np.int32)
    t_idx = np.arange(n, dtype=np.int32)
    w = np.full(n, 200, dtype=np.int32)
    o = np.arange(n + 1, dtype=np.int64) * 200
    fe = np.linspace(15.0, 45.0, n).astype(np.float32)
    fj = np.linspace(30.0, 90.0, n).astype(np.float32)
    re = np.full(n, 8.0, dtype=np.float32)
    rj = np.full(n, 10.0, dtype=np.float32)
    tau = np.full(n, 1.0, dtype=np.float32)
    y = np.full(n, 1.0, dtype=np.float32)
    y3 = np.full(n, 1.0, dtype=np.float32)
    ae = np.full(n, 1e8, dtype=np.float64)
    aj = np.full(n, 1e8, dtype=np.float64)
    args = (0.84, 0.025, 0.39, 0.71, 0.015, 0.20, 5.4e-7, 0.65, 0.38, 0.00021, True, True, 3.0)
    ev_c, bs_c, ch_c = ha_mod.score_survivors_batch_numba(nom, q, t_idx, w, o, fe, fj, re, rj, tau, y, y3, ae, aj, *args)
    ev_n, bs_n, ch_n = ev_mod.score_survivors_batch_numba(nom, q, t_idx, w, o, fe, fj, re, rj, tau, y, y3, ae, aj, *args)
    np.testing.assert_allclose(ev_c, ev_n, rtol=1e-10, atol=1e-300)
    np.testing.assert_allclose(bs_c, bs_n, rtol=1e-6, atol=1e-5)
    np.testing.assert_array_equal(ch_c, ch_n)
    # Also confirm m_eff=3 gives strictly 1.5x E-value of m_eff=2 (not clamped to 2.0!)
    ev_2, _, _ = ha_mod.score_survivors_batch_numba(nom, q, t_idx, w, o, fe, fj, re, rj, tau, y, y3, ae, aj, *(args[:-1] + (2.0,)))
    pos = ev_c > 0.0
    np.testing.assert_allclose(ev_c[pos] / ev_2[pos], 1.5, rtol=1e-10)


def test_student_t_tail_precision_and_monotonicity():
    z = np.array([-2.0, 0.0, 0.5, 1.5, 3.0, 8.0, 20.0], dtype=np.float64)
    for nu in (2.05, 3.1, 10.0, 60.0):
        out = fm_mod.student_t_neg_log_surv2(z, nu)
        assert out[0] == 0.0 and out[1] == 0.0
        assert np.all(np.diff(out[1:]) > 0.0)
        try:
            from scipy import stats as sp_stats
            s = math.sqrt((nu - 2.0) / nu)
            ref = np.maximum(0.0, -(math.log(2.0) + sp_stats.t.logsf(z / s, df=nu)))
            np.testing.assert_allclose(out[2:], ref[2:], rtol=0.0, atol=1e-11)
        except ImportError:
            pass


def test_harmonic_upper_bound_and_merge_invariants():
    x = np.array([0.0, 2.0, 10.0, 800.0], dtype=np.float64)
    b = np.array([5.0, 0.0, 4.0, 6.0], dtype=np.float64)
    ub = fm_mod.harmonic_upper_bound(x, b)
    # Exact harmonic formula x + 2xb/(x+b): at x=0 -> 0 (A gate!), at b=0 -> x, at (10,4) -> 10 + 80/14!
    assert ub[0] == 0.0 and ub[1] == 2.0
    assert abs(ub[2] - (10.0 + 80.0 / 14.0)) < 1e-12
    assert x[2] < ub[2] < x[2] + 2.0 * min(x[2], b[2])  # strictly bounded by harmonic boost 2*min(x,b)!

    # merge_corroborated_channel: b=0 MUST NEVER change ev_arr or bits_arr (solo-vs-batch invariance!)
    nom = np.array([0, 1], dtype=np.int64)
    pwl = np.array([200, 200], dtype=np.int32)
    toff = np.array([0, 200, 400], dtype=np.int64)
    pt = np.array([0, 1], dtype=np.int32)
    scj = np.array([50.0, 50.0], dtype=np.float32)
    revj = np.array([10.0, 10.0], dtype=np.float32)
    tau = np.array([1.0, 1.0], dtype=np.float32)
    lr = np.array([1.0, 1.0], dtype=np.float32)
    ev0 = np.array([1e-3, 1e-3], dtype=np.float64)
    bs0 = np.array([30.0, 30.0], dtype=np.float32)
    ch0 = np.array([0, 0], dtype=np.uint8)
    pa = np.array([1e8, 1e8], dtype=np.float64)
    # One pair has b=0, other has b=6.0 -> pair 0 MUST stay identical to ev0[0], bs0[0], ch0[0] and bits_out stays float32!
    ev1, bs1, ch1 = fm_mod.merge_corroborated_channel(
        ev0, bs0, ch0, nom, pwl, toff, pt, scj, revj, tau, lr,
        np.array([0.0, 6.0], dtype=np.float64), pa, 0.142, 5.4e-7, 0.65, 0.38, 0.00021, 3.0, True, ev_mod.edge_corrected_area,
    )
    assert ev1[0] == ev0[0] and bs1[0] == bs0[0] and ch1[0] == ch0[0]
    assert bs1.dtype == np.float32 and ev1[1] < ev0[1] and ch1[1] == 1


def test_whitening_subwindow_multiplicity_blastx_and_block_cache(tmp_path: Path):
    fm, pq_cb = _make_synth_fm(tmp_path, dim=32)
    rng = np.random.default_rng(123)
    N = 12
    codes = rng.integers(0, 256, size=(N, 4), dtype=np.uint8)
    blk = SimpleNamespace(block_dir=tmp_path / "b0", n_targets=N, pq_centroids=pq_cb, t_pq=codes)
    assert fm.supports_block(blk)
    # Legacy block without t_pq MUST NOT be supported!
    assert not fm.supports_block(SimpleNamespace(block_dir=tmp_path / "old", n_targets=N, pq_centroids=pq_cb, t_pq=None))

    # Reconstruct target 3 raw embedding so query matches target 3 strongly!
    t3_c = np.concatenate([pq_cb[m, codes[3, m]] for m in range(4)])
    q_match = t3_c + fm.mu_raw_np
    top = fm.dense_topk_blastp(q_match[None, :], blk, top_k=3, device="cpu")
    assert int(top[0, 0]) == 3

    # Verify in-place block rebuild invalidates cache cleanly (cache lives on blk object, NOT path!)
    codes2 = codes.copy(); codes2[3], codes2[7] = codes[7].copy(), codes[3].copy()
    blk_rebuilt = SimpleNamespace(block_dir=tmp_path / "b0", n_targets=N, pq_centroids=pq_cb, t_pq=codes2)
    top2 = fm.dense_topk_blastp(q_match[None, :], blk_rebuilt, top_k=3, device="cpu")
    assert int(top2[0, 0]) == 7

    # Sub-window multiplicity charge: adding 4 identical sub-windows MUST reduce B by ln(5) vs 0 sub-windows!
    toff = np.arange(N + 1, dtype=np.int64) * 200
    b_no_sw = fm.compute_pair_b_nats_blastp(
        np.array([0], dtype=np.int32), np.array([3], dtype=np.int32), np.array([200], dtype=np.int32),
        toff, q_match[None, :], blk, q_fold_conf=np.array([0.8], dtype=np.float32), c_cal=0.69, sub_info=None, device="cpu",
    )[0]
    sub_info = {
        "sub_pooled": np.repeat(q_match[None, :], 4, axis=0),
        "sub_q_idx": np.zeros(4, dtype=np.int32),
        "sub_lens": np.full(4, 200, dtype=np.int32),
        "sub_conf": np.full(4, 0.8, dtype=np.float32),
    }
    b_with_sw = fm.compute_pair_b_nats_blastp(
        np.array([0], dtype=np.int32), np.array([3], dtype=np.int32), np.array([200], dtype=np.int32),
        toff, q_match[None, :], blk, q_fold_conf=np.array([0.8], dtype=np.float32), c_cal=0.69, sub_info=sub_info, device="cpu",
    )[0]
    assert b_no_sw > 3.0 and abs((b_no_sw - b_with_sw) - math.log(5.0)) < 1e-5

    # Length-ratio & foldedness-confidence monotonicity!
    b_short = fm.compute_pair_b_nats_blastp(
        np.array([0], dtype=np.int32), np.array([3], dtype=np.int32), np.array([50], dtype=np.int32),
        toff, q_match[None, :], blk, q_fold_conf=np.array([0.8], dtype=np.float32), c_cal=0.69, device="cpu",
    )[0]
    b_lowc = fm.compute_pair_b_nats_blastp(
        np.array([0], dtype=np.int32), np.array([3], dtype=np.int32), np.array([200], dtype=np.int32),
        toff, q_match[None, :], blk, q_fold_conf=np.array([0.2], dtype=np.float32), c_cal=0.69, device="cpu",
    )[0]
    assert b_short < b_no_sw * 0.6 and b_lowc < b_no_sw * 0.5

    # blastx 3-frame max (NOT min!): put match in frame 1 and noise in frames 0 & 2 -> MUST score high!
    win_emb = np.zeros((1, 3, 32), dtype=np.float32)
    win_emb[0, 0] = -q_match; win_emb[0, 1] = q_match; win_emb[0, 2] = -q_match
    win_cf = np.array([[0.1, 0.8, 0.1]], dtype=np.float32)
    b_bx = fm.compute_pair_b_nats_blastx(
        np.array([0], dtype=np.int32), np.array([3], dtype=np.int32), np.array([600], dtype=np.int32),
        toff, win_emb, win_cf, 0.69, blk, device="cpu",
    )[0]
    assert b_bx > 3.0


def test_bundled_univ_npz_integrity_and_missing_key_error(tmp_path: Path):
    bundled = Path(__file__).resolve().parents[1] / "src" / "parallax" / "_data" / fm_mod.UNIV_FOLD_FILENAME
    assert bundled.is_file()
    fm = fm_mod.UniversalFoldManifold(bundled)
    assert fm.dim == 1024 and fm.pq_centroids_univ is not None and fm.pq_centroids_univ.shape == (64, 256, 16)
    assert 0.08 < fm.lam_c_bp < 0.22 and 0.08 < fm.lam_c_bx < 0.22
    assert fm.m_eff_3ch_bp == 3.0 and fm.m_eff_3ch_bx == 3.0
    # Missing required key MUST raise ValueError (no silent hardcoded fallback!)
    bad = tmp_path / "bad.npz"
    np.savez(bad, mu_raw=fm.mu_raw_np, mu_c=fm.mu_c_np, c_iso=np.array(fm.c_iso), U_r=fm.U_r_np, d_r=fm.d_r_np, mu_rev_cos=np.array(0.0), sigma_rev=np.array(0.1), nu_mle=np.array(3.0))
    with pytest.raises(ValueError, match="missing required key"):
        fm_mod.UniversalFoldManifold(bad)


def test_blastp_subwindow_per_query_batch_invariance(monkeypatch):
    """HEAD~1-failing real end-to-end invariance test: calling real _blastp_chunk_against_block on a
    400-AA query solo vs batched alongside a 5,000-AA query (28 sub-windows) MUST pass the exact same
    candidate targets for query 0 into DP (no chunk-wide max_sw_q drop from k=128 to k=9!)."""
    import parallax.modes as md

    captured = []

    class _FakeBlock:
        n_targets = 200
        t_emb_mean = np.zeros(16, dtype=np.float32)
        def _target_views(self):
            return {
                "t_offsets": np.arange(201, dtype=np.int64),
                "t_aa": np.zeros(200, dtype=np.uint8),
                "t_3di": np.zeros(200, dtype=np.uint8),
                "t_rvq": np.zeros(200, dtype=np.uint16),
                "t_bias": np.zeros(200, dtype=np.uint8),
                "t_names": [f"t{i}" for i in range(200)],
                "t_lens": np.ones(200, dtype=np.int32),
            }
        def get_transient_csr(self):
            z = np.zeros(1, dtype=np.int32)
            return {k: z for k in (
                "m6_ind", "m6_t", "m6_p", "m6s_ind", "m6s_t", "m6s_p",
                "m6a_ind", "m6a_t", "m6a_p", "m6b_ind", "m6b_t", "m6b_p",
                "d5_ind", "d5_t", "d5_p", "d5s_ind", "d5s_t", "d5s_p",
            )} | {"max_df": 100, "w_m11": 1.0, "n_m11_keys": 1, "w_3di": 1.0, "n_3di_keys": 1}

    class _FakeFM:
        def supports_block(self, blk):
            return True
        def dense_topk_blastp(self, q_pooled, blk, k, device="cpu"):
            # Distinguish full-length (returns only target 0) vs sub-windows (returns 1..k)
            if float(q_pooled[0, 0]) > 0.5:
                return np.zeros((len(q_pooled), 1), dtype=np.int32)
            return np.broadcast_to(np.arange(1, k + 1, dtype=np.int32)[None, :], (len(q_pooled), k)).copy()

    class _FakeIdx:
        t_conf_packed = False

    class _FakeModels:
        device = "cpu"
        c_cal = None
        fold_manifold = _FakeFM()
        rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)

    class _StopAfterPrefilter(Exception):
        pass

    def _capture_dp(pq, pt, *args, **kwargs):
        captured.append(set(int(t) for q, t in zip(pq, pt) if int(q) == 0))
        raise _StopAfterPrefilter()

    monkeypatch.setattr(md, "prefilter_unified_fast", lambda wq_i, *a, **kw: (np.full((len(wq_i), 1), -1, dtype=np.int32), None))
    monkeypatch.setattr(md, "fsw3_dual_score_batch_cpu", _capture_dp)

    def _run(n_queries, sub_q_list):
        captured.clear()
        q_lens = np.array([400] + [5000] * (n_queries - 1), dtype=np.int32)
        tot = int(q_lens.sum())
        q_pooled = np.zeros((n_queries, 16), dtype=np.float32)
        q_pooled[:, 0] = 1.0  # full-length marker (norm > 1e-6)
        sub_pooled = np.zeros((len(sub_q_list), 16), dtype=np.float32)
        sub_pooled[:, 1] = 1.0  # sub-window marker
        try:
            md._blastp_chunk_against_block(
                [f"q{i}" for i in range(n_queries)], q_lens,
                np.concatenate([[0], np.cumsum(q_lens, dtype=np.int64)]),
                np.zeros(tot, dtype=np.uint8), np.zeros(tot, dtype=np.uint8),
                np.zeros(tot, dtype=np.float32), np.zeros(tot, dtype=np.float32),
                np.zeros(tot, dtype=np.float32), np.zeros(tot, dtype=np.float32),
                q_pooled, _FakeBlock(), _FakeIdx(), _FakeModels(),
                10.0, 500, True, True, True, True,
                None, False, {"t_prefilter_s": 0.0, "t_align_s": 0.0, "t_evalue_s": 0.0},
                q_3di_prof=None,
                sub_info={"sub_q_idx": np.array(sub_q_list, dtype=np.int32), "sub_pooled": sub_pooled},
            )
        except _StopAfterPrefilter:
            pass
        assert len(captured) == 1
        return captured[0]

    solo_q0 = _run(1, [0, 0])
    mixed_q0 = _run(2, [0, 0] + [1] * 28)
    assert len(solo_q0) == 129  # target 0 (full-length) + targets 1..128 (sub-windows)
    assert solo_q0 == mixed_q0
    assert 35 in mixed_q0



def test_cli_blastx_default_chunk_nt_3m_structural_vs_10m_fast(monkeypatch, tmp_path):
    """HEAD~1-failing CLI test: `parallax blastx` MUST pass DEFAULT_STRUCTURAL_CHUNK_NT (3,000,000)
    to engine.search while `parallax blastx --fast` keeps DEFAULT_CHUNK_NT (10,000,000) untouched!"""
    import parallax.cli as cli_mod
    import parallax.engine as eng_mod
    import parallax.fast_cpu as fc_mod

    seen = {}
    def _fake_search(*args, **kwargs):
        seen["structural_chunk_nt"] = kwargs["chunk_nt"]
    def _fake_fast(*args, **kwargs):
        seen["fast_chunk_size"] = kwargs["chunk_size"]

    monkeypatch.setattr(eng_mod, "search", _fake_search)
    monkeypatch.setattr(fc_mod, "fast_search", _fake_fast)

    q = tmp_path / "q.fna"; q.write_text(">q\nATGATGATG\n")
    db = tmp_path / "db"; db.mkdir()
    out = tmp_path / "out.tsv"

    cli_mod.main(["blastx", "-q", str(q), "-d", str(db), "-o", str(out), "--quiet"])
    cli_mod.main(["blastx", "--fast", "-q", str(q), "-d", str(db), "-o", str(out), "--quiet"])
    assert seen["structural_chunk_nt"] == eng_mod.DEFAULT_STRUCTURAL_CHUNK_NT == 3_000_000
    assert seen["fast_chunk_size"] == 10_000_000
