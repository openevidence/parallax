"""Regression tests for PARALLAX v0.11.1 native ABI v12, log-space prescreen, host_arrays, and _compact."""
from __future__ import annotations

import numpy as np

from parallax._native_loader import NATIVE_ABI_VERSION, load_native_cpu_lib, load_native_cuda_lib
from parallax._host_arrays import lib as host_arrays_lib
from parallax import _compact, evalue as ev_mod
from parallax.evalue import (
    _mgf_root_20x20_exact,
    compute_evo_prescreen_lam_need,
    prescreen_evo_mgf_survivors,
    solve_yu_altschul_batch_fast,
)
from parallax.tables import AA_BG_PROBS, BLOSUM62_NATS


def test_native_abi_version_v12():
    assert NATIVE_ABI_VERSION == 14
    cpu_lib = load_native_cpu_lib()
    if cpu_lib is not None:
        assert int(cpu_lib.parallax_native_abi_version()) == 14
    cu_lib = load_native_cuda_lib()
    if cu_lib is not None:
        assert int(cu_lib.parallax_native_abi_version()) == 14
        for sym in (
            "parallax_cuda_evo_mgf",
            "parallax_cuda_joint_mgf_query",
            "parallax_cuda_joint_mgf_tile",
            "parallax_cuda_prefilter_cache",
        ):
            assert hasattr(cu_lib, sym), f"Missing v0.11.1 CUDA symbol {sym}"


def test_prescreen_evalue_zero_large_database_no_overflow():
    """At evalue == 0.0 and Swiss-Prot scale (~2.4e9), log-space cap (700.0) must not overflow or falsely prune."""
    rng = np.random.default_rng(111)
    L = 120
    q_off = np.array([0, L], dtype=np.int64)
    q_aa = rng.integers(0, 20, size=L, dtype=np.uint8)
    t_off = np.array([0, L], dtype=np.int64)
    t_aa = q_aa.copy()
    t_rvq = np.zeros(L, dtype=np.uint16)
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)

    lam_ref = float(_mgf_root_20x20_exact(AA_BG_PROBS.astype(np.float64), AA_BG_PROBS.astype(np.float64), BLOSUM62_NATS.astype(np.float64)))
    # Case 1: Large Swiss-Prot scale (1e10) at evalue == 0.0 must stay finite (capped at 700.0), never +inf
    lam_need = compute_evo_prescreen_lam_need(
        np.array([1e10], dtype=np.float64), 0.0, np.array([0.35 * 2200.0], dtype=np.float64), lam_ref,
    )
    assert np.isfinite(lam_need[0]) and abs(float(lam_need[0]) - (700.0 / (0.35 * 2200.0)) * lam_ref) < 1e-12
    # Case 2: Tiny database scale (0.5 < 1.0) at evalue == 1e-3 must use log(0.5/1e-3) = log(500), not log(1000)
    lam_tiny = compute_evo_prescreen_lam_need(
        np.array([0.5], dtype=np.float64), 1e-3, np.array([0.35 * 30.0], dtype=np.float64), lam_ref,
    )
    expected_tiny = (np.log(500.0) / (0.35 * 30.0)) * lam_ref
    assert abs(float(lam_tiny[0]) - float(expected_tiny)) < 1e-12
    surv = prescreen_evo_mgf_survivors(
        np.array([0], np.int32), np.array([0], np.int32), np.array([0], np.int32), np.array([L], np.int32),
        lam_need, q_off, q_aa, t_off, t_aa, t_rvq, rvq_cb, BLOSUM62_NATS, AA_BG_PROBS, True,
    )
    assert bool(surv[0]) is True


def test_host_arrays_evo_mgf_matches_numba():
    assert host_arrays_lib is not None
    rng = np.random.default_rng(42)
    N = 20
    lens = rng.integers(60, 160, size=N)
    offs = np.zeros(N + 1, dtype=np.int64)
    offs[1:] = np.cumsum(lens)
    aa = rng.integers(0, 20, size=int(offs[-1]), dtype=np.uint8)
    rvq = rng.integers(0, 65536, size=int(offs[-1]), dtype=np.uint16)
    cb = rng.normal(0.0, 0.2, size=(4, 16, 20)).astype(np.float32)
    pq = np.arange(N, dtype=np.int32)
    pt = np.arange(N - 1, -1, -1, dtype=np.int32)
    po = np.zeros(N, dtype=np.int32)
    pl = lens.astype(np.int32)
    c_out = solve_yu_altschul_batch_fast(pq, pt, po, pl, offs, aa, offs, aa, rvq, cb, BLOSUM62_NATS, AA_BG_PROBS, 1.0, True)
    # Temporarily disable host_arrays C++ library to compare directly against the exact Numba two-sided reference
    from parallax import _host_arrays as ha_mod
    orig_lib = ha_mod.lib
    try:
        ha_mod.lib = None
        n_out = solve_yu_altschul_batch_fast(pq, pt, po, pl, offs, aa, offs, aa, rvq, cb, BLOSUM62_NATS, AA_BG_PROBS, 1.0, True)
    finally:
        ha_mod.lib = orig_lib
    assert float(np.max(np.abs(c_out - n_out))) <= 1e-6


def test_compact_rank_hits_determinism():
    survivors = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    passed = np.array([0, 1, 3, 4], dtype=np.int64)
    q = np.array([0, 0, 0, 0, 1], dtype=np.int32)
    ev = np.array([1e-5, 1e-5, 1e-9, 1e-8, 1e-6], dtype=np.float64)
    bits = np.array([50.0, 55.0, 90.0, 70.0, 60.0], dtype=np.float32)
    kept = _compact.rank_hits(survivors, passed, q, ev, bits, maximum=2, shift=0)
    # Query 0 keeps top-2 passing: idx 3 (1e-8), then idx 1 (1e-5, bits=55 > 50); Query 1 keeps idx 4
    assert kept.tolist() == [3, 1, 4]


def test_cuda_jit_and_build_native_enforce_fmad_false():
    import inspect
    from parallax import _native_loader, cli
    assert "--fmad=false" in inspect.getsource(_native_loader._try_auto_jit_cuda_lib)
    assert "--fmad=false" in inspect.getsource(cli.build_native)
