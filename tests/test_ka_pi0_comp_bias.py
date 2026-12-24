"""Tests for matrix-intrinsic Karlin-Altschul stationary equilibrium (pi0) local 3Di
compositional bias: exact exp(lambda0 * M) @ pi0 = 1 identity, 1b == Nb multi-block
t_bias invariance on heterogeneous databases, 1-protein helical tblastn non-cancellation,
query invalid-byte (>19, incl. 32) non-aliasing, flat soft-profile zero Jensen bias,
rare-motif envelope protection, and C++ ABI v5 vs Numba parity.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from parallax import _host_arrays as ha, dp, fast_cpu
from parallax.tables import MAT3DI_NATS


def test_ka_stationary_equilibrium_of_mat3di_nats():
    pi0, mu0, hw = dp.derive_3di_ka_equilibrium(MAT3DI_NATS)
    assert pi0.shape == (20,) and np.all(pi0 > 0.01)
    assert abs(float(np.sum(pi0)) - 1.0) < 1e-12
    assert hw == 23
    assert abs(mu0 - (-0.613987)) < 1e-4
    # Verify Karlin-Altschul stationary identity exp(lam0 * M) @ pi0 == 1 at lam0 ~ 0.720477
    m64 = MAT3DI_NATS.astype(np.float64)
    # Solve lam0 from first row sum_b exp(lam0 * M[0, b]) * pi0[b] == 1 and verify ALL 20 rows equal 1!
    lo, hi = 0.5, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(np.exp(mid * m64[0]) @ pi0) < 1.0:
            lo = mid
        else:
            hi = mid
    lam0 = 0.5 * (lo + hi)
    assert abs(lam0 - 0.720477) < 1e-5
    lhs = np.exp(lam0 * m64) @ pi0
    assert np.allclose(lhs, np.ones(20), atol=1e-6)
    # FAST_N_SHAPES remains untouched at 6 (SEQCPU_ABI_VERSION == 7)
    assert fast_cpu.FAST_N_SHAPES == 7 and fast_cpu.SEQCPU_ABI_VERSION == 8


def test_multiblock_t_bias_exact_equality_on_heterogeneous_blocks():
    """Blocker #1 regression test: 1-block vs 2-block heterogeneous DB (all-helix block 0 +
    all-beta block 1) must produce 100% bit-identical t_bias across every residue!
    """
    rng = np.random.default_rng(101)
    # Block 0: 5 helix-rich proteins (state 17); Block 1: 5 beta-rich proteins (states 7, 8, 10)
    seqs_aa = [rng.integers(0, 20, size=120, dtype=np.uint8) for _ in range(10)]
    seqs_3di = [np.full(120, 17, dtype=np.uint8) for _ in range(5)] + [
        rng.choice(np.array([7, 8, 10], dtype=np.uint8), size=120) for _ in range(5)
    ]

    def _run_block(sub_aa, sub_3di):
        offs = np.zeros(len(sub_aa) + 1, dtype=np.int64)
        np.cumsum([len(x) for x in sub_aa], out=offs[1:])
        aa_f = np.concatenate(sub_aa)
        s3_f = np.concatenate(sub_3di)
        tb_cp = ha.compute_target_3di_bias_u8(offs, aa_f, s3_f, MAT3DI_NATS)
        tb_nb = dp.compute_target_3di_bias_u8(offs, aa_f, s3_f, MAT3DI_NATS)
        assert np.array_equal(tb_cp, tb_nb)
        return tb_cp

    tb_1b = _run_block(seqs_aa, seqs_3di)
    tb_2b = np.concatenate([_run_block(seqs_aa[:5], seqs_3di[:5]), _run_block(seqs_aa[5:], seqs_3di[5:])])
    assert np.array_equal(tb_1b, tb_2b)


def test_single_helical_protein_non_cancellation():
    """Blocker #2 regression test: a single 150-AA helical (state 17) protein (as in 1-query tblastn)
    must retain strong local compositional bias (> 1.4 nats), never self-canceling to ~0.24 nats!
    """
    L = 150
    offs = np.array([0, L], dtype=np.int64)
    aa = np.zeros(L, dtype=np.uint8)
    s3 = np.full(L, 17, dtype=np.uint8)
    qb_cp = ha.compute_3di_comp_bias_cpu(offs, aa, s3, MAT3DI_NATS, q_stride=1)
    qb_nb = dp.compute_3di_comp_bias_cpu(offs, aa, s3, MAT3DI_NATS, q_stride=1)
    tb_u8 = ha.compute_target_3di_bias_u8(offs, aa, s3, MAT3DI_NATS)
    assert np.allclose(qb_cp, qb_nb, atol=1e-5)
    assert float(np.mean(qb_cp)) > 1.40
    assert float(np.mean(tb_u8) * 0.02) > 1.40


def test_query_invalid_byte_32_never_aliases_to_state_0_and_cpp_numba_parity():
    """Query states >= 20 (including byte 32, which has (32 & 31) == 0!) must never alias to state 0,
    while target packed confidence bits (state 0 | (1 << 5) == 32) unpack cleanly on targets.
    """
    assert ha.lib is not None and int(ha.lib.parallax_arrays_abi_version()) >= 5
    L = 40
    offs = np.array([0, L], dtype=np.int64)
    aa = np.zeros(L, dtype=np.uint8)
    q_s3_bad32 = np.full(L, 32, dtype=np.uint8)
    assert np.all(ha.compute_3di_comp_bias_cpu(offs, aa, q_s3_bad32, MAT3DI_NATS, q_stride=1) == 0.0)
    assert np.all(dp.compute_3di_comp_bias_cpu(offs, aa, q_s3_bad32, MAT3DI_NATS, q_stride=1) == 0.0)
    q_s3_mix32 = np.zeros(L, dtype=np.uint8)
    q_s3_mix32[20] = 32
    assert ha.compute_3di_comp_bias_cpu(offs, aa, q_s3_mix32, MAT3DI_NATS, q_stride=1)[20] == 0.0
    assert dp.compute_3di_comp_bias_cpu(offs, aa, q_s3_mix32, MAT3DI_NATS, q_stride=1)[20] == 0.0

    # Target packed confidence bin 1 on state 0 (byte 32 -> (32 & 31) == 0) MUST score > 0!
    tb_packed = ha.compute_target_3di_bias_u8(offs, aa, q_s3_bad32, MAT3DI_NATS)
    tb_packed_nb = dp.compute_target_3di_bias_u8(offs, aa, q_s3_bad32, MAT3DI_NATS)
    assert np.array_equal(tb_packed, tb_packed_nb) and int(np.min(tb_packed)) > 150

    # Flat uninformative soft profile (constant row across all 20 states) has zero Jensen bias!
    s3_real = np.zeros(L, dtype=np.uint8)
    q_prof_flat = np.full((L, 20), 12, dtype=np.int8)
    assert np.all(ha.compute_3di_comp_bias_cpu(offs, aa, s3_real, MAT3DI_NATS, q_stride=1, q_3di_prof_flat=q_prof_flat) == 0.0)
    assert np.all(dp.compute_3di_comp_bias_cpu(offs, aa, s3_real, MAT3DI_NATS, q_stride=1, q_3di_prof_flat=q_prof_flat) == 0.0)

    # Rare-motif envelope max(row_bg, mu_glob) protection + full C++/Numba random parity (stride 1 & 3)
    q_prof_rare = np.full((L, 20), -48, dtype=np.int8)  # -3.0 nats
    q_prof_rare[:, 1] = -12  # -0.75 nats < mu_glob (-0.614) -> bias MUST be 0.0!
    s3_nb1 = np.ones(L, dtype=np.uint8); s3_nb1[20] = 0
    assert ha.compute_3di_comp_bias_cpu(offs, aa, s3_nb1, MAT3DI_NATS, q_stride=1, q_3di_prof_flat=q_prof_rare)[20] == 0.0
    assert dp.compute_3di_comp_bias_cpu(offs, aa, s3_nb1, MAT3DI_NATS, q_stride=1, q_3di_prof_flat=q_prof_rare)[20] == 0.0

    rng = np.random.default_rng(20261224)
    for step in (1, 3):
        lens = [45 * step, 96 * step, 14 * step]
        ro = np.zeros(len(lens) + 1, dtype=np.int64); np.cumsum(lens, out=ro[1:])
        tot = int(ro[-1])
        ra = rng.integers(0, 20, size=tot, dtype=np.uint8); ra[7::29] = 20
        rs = rng.integers(0, 20, size=tot, dtype=np.uint8); rs[11::31] = 20
        rp = rng.integers(-64, 80, size=(tot, 20), dtype=np.int8)
        b_ch = ha.compute_3di_comp_bias_cpu(ro, ra, rs, MAT3DI_NATS, q_stride=step)
        b_nh = dp.compute_3di_comp_bias_cpu(ro, ra, rs, MAT3DI_NATS, q_stride=step)
        assert np.allclose(b_ch, b_nh, atol=1e-5)
        b_cs = ha.compute_3di_comp_bias_cpu(ro, ra, rs, MAT3DI_NATS, q_stride=step, q_3di_prof_flat=rp)
        b_ns = dp.compute_3di_comp_bias_cpu(ro, ra, rs, MAT3DI_NATS, q_stride=step, q_3di_prof_flat=rp)
        assert np.allclose(b_cs, b_ns, atol=1e-5) and not np.allclose(b_cs, b_ch)


def test_no_retired_comp_bias_magic_literals_in_dp_or_host_arrays():
    src_dir = Path(dp.__file__).resolve().parent
    for fn in ("dp.py", "_host_arrays.py"):
        txt = (src_dir / fn).read_text()
        assert "-0.60" not in txt and "0.95" not in txt



def test_legacy_v11_pxdb_recomputes_identical_ka_pi0_t_bias_and_resume_fingerprint(tmp_path: Path):
    """Legacy index compatibility: opening a pre-v0.19 v11 .pxdb (lacking t_bias_model == 'ka_pi0_v1',
    even if its on-disk t_bias.npy holds legacy values) MUST yield byte-identical blk.t_bias
    to a freshly indexed ka_pi0_v1 .pxdb, and _block_fingerprint must depend on T_BIAS_MODEL_ID.
    """
    import json
    from parallax import engine

    b_fresh = tmp_path / "fresh" / "blocks" / "b0000"
    b_legacy = tmp_path / "legacy" / "blocks" / "b0000"
    b_fresh.mkdir(parents=True); b_legacy.mkdir(parents=True)

    rng = np.random.default_rng(77)
    to = np.array([0, 60, 130], dtype=np.int64)
    ta = rng.integers(0, 20, size=130, dtype=np.uint8)
    t3 = np.full(130, 17, dtype=np.uint8)  # helical targets
    trvq = np.zeros(130, dtype=np.uint16)
    tb_true = ha.compute_target_3di_bias_u8(to, ta, t3, MAT3DI_NATS)
    tb_stale = np.zeros(130, dtype=np.uint8)  # simulated stale legacy t_bias.npy

    for bd, tb_disk, meta in [
        (b_fresh, tb_true, {"block_id": 0, "n_targets": 2, "total_aa": 130, "t_bias_model": engine.T_BIAS_MODEL_ID}),
        (b_legacy, tb_stale, {"block_id": 0, "n_targets": 2, "total_aa": 130}),
    ]:
        np.save(bd / "t_offsets.npy", to)
        np.save(bd / "t_aa.npy", ta)
        np.save(bd / "t_3di.npy", t3)
        np.save(bd / "t_rvq.npy", trvq)
        np.save(bd / "t_bias.npy", tb_disk)
        (bd / "names.txt").write_text("p0\np1\n")
        (bd / "block_meta.json").write_text(json.dumps(meta))

    blk_fresh = engine.ParallaxBlock(b_fresh, 0, 0, None, np.zeros(16, dtype=np.float32), is_legacy_v1=False)
    blk_legacy = engine.ParallaxBlock(b_legacy, 0, 0, None, np.zeros(16, dtype=np.float32), is_legacy_v1=False)
    assert np.array_equal(np.asarray(blk_fresh.t_bias), np.asarray(blk_legacy.t_bias))
    assert int(np.max(blk_legacy.t_bias)) > 70

    recs = [("p0", "ACDEFGHIKLMNPQRSTVWY")]
    fp_now = engine._block_fingerprint(recs, 5_000_000, "abc")
    orig_id = engine.T_BIAS_MODEL_ID
    try:
        engine.T_BIAS_MODEL_ID = "legacy_v11"
        fp_old = engine._block_fingerprint(recs, 5_000_000, "abc")
    finally:
        engine.T_BIAS_MODEL_ID = orig_id
    assert fp_now != fp_old
