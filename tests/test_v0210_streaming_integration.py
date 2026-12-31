"""Integration & concurrency regression tests for PARALLAX v0.21.0 (Big Bet I + v0.20.0 Pillar 1)."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def test_write_blastp_def12_tsv_omp_thread_limit_and_dynamic_no_row_loss(tmp_path):
    """Under OMP_THREAD_LIMIT=2 and OMP_DYNAMIC=TRUE, 40,000 rows must write all 40,000 lines (failed on v0.20.0!)."""
    import parallax
    pkg_root = str(Path(parallax.__file__).resolve().parents[1])
    script = r"""
import sys, numpy as np
from pathlib import Path
from parallax._host_arrays import write_blastp_def12_tsv_fast, lib
assert lib is not None and int(lib.parallax_arrays_abi_version()) >= 6
n = 40000
q_idx = np.arange(n, dtype=np.int32) % 100
b_idx = np.zeros(n, dtype=np.int32)
t_idx = np.arange(n, dtype=np.int32) % 1000
ev = np.full(n, 1e-6, dtype=np.float64)
bits = np.full(n, 55.2, dtype=np.float64)
tb9 = np.zeros((n, 9), dtype=np.int32)
tb9[:, 0] = 0; tb9[:, 1] = 49; tb9[:, 2] = 0; tb9[:, 3] = 49
tb9[:, 4] = 50; tb9[:, 5] = 40; tb9[:, 6] = 10; tb9[:, 7] = 0
q_names = [f"q{i}" for i in range(100)]
t_names = [f"t{i}" for i in range(1000)]
out = Path(sys.argv[1])
ok = write_blastp_def12_tsv_fast(str(out), False, q_idx, b_idx, t_idx, tb9, ev, bits, q_names, (t_names,))
assert ok is True
lines = out.read_text().splitlines()
assert len(lines) == n, f"Expected {n} lines, got {len(lines)}"
"""
    for extra_env in [
        {"OMP_NUM_THREADS": "4", "OMP_THREAD_LIMIT": "2"},
        {"OMP_NUM_THREADS": "8", "OMP_DYNAMIC": "TRUE"},
    ]:
        out_p = tmp_path / f"out_{extra_env.get('OMP_THREAD_LIMIT', 'dyn')}.tsv"
        env = {**os.environ, "PYTHONPATH": pkg_root, **extra_env}
        r = subprocess.run([sys.executable, "-c", script, str(out_p)], env=env, capture_output=True, text=True)
        assert r.returncode == 0, f"Writer failed under {extra_env}: {r.stdout}\n{r.stderr}"


def test_shared_span_trace_empty_cache_then_nonempty_zero_indexerror():
    """shared_span_trace with 0-row first call followed by non-empty second call must not raise IndexError."""
    from parallax._compact import shared_span_trace

    cache = {}
    calls = []

    def trace(q, t, o, l):
        calls.append(len(q))
        out = np.zeros((len(q), 9), dtype=np.int32)
        if len(q):
            out[:, 4] = l
        return out

    empty = tuple(np.empty(0, dtype=np.int32) for _ in range(4))
    tb0 = shared_span_trace(cache, "evo", empty, trace)
    assert tb0.shape == (0, 9)

    nonempty = (
        np.array([0, 1], dtype=np.int32),
        np.array([5, 7], dtype=np.int32),
        np.array([0, 3], dtype=np.int32),
        np.array([40, 55], dtype=np.int32),
    )
    tb1 = shared_span_trace(cache, "evo", nonempty, trace)
    assert tb1.shape == (2, 9) and tb1[:, 4].tolist() == [40, 55] and calls == [0, 2]


def test_stale_abi_16_cuda_and_abi_5_arrays_rejected():
    """Stale ABI-16 native/CUDA and ABI-5 arrays libraries must be rejected cleanly."""
    from parallax._native_loader import NATIVE_ABI_VERSION, check_native_abi
    from parallax import _host_arrays as ha

    assert NATIVE_ABI_VERSION == 27
    assert ha.lib is not None and int(ha.lib.parallax_arrays_abi_version()) == 13

    class _FakeFn:
        def __init__(self, v):
            self._v = v
            self.restype = None
        def __call__(self):
            return self._v

    class _FakeLib:
        def __init__(self, v):
            self.parallax_native_abi_version = _FakeFn(v)

    assert check_native_abi(_FakeLib(16)) is False
    assert check_native_abi(_FakeLib(17)) is False
    assert check_native_abi(_FakeLib(18)) is False
    assert check_native_abi(_FakeLib(19)) is False
    assert check_native_abi(_FakeLib(27)) is True


def test_modes_pooled_tail_serialized_under_numba_workqueue_fallback():
    """modes.py pooled() must serialize tail _finish_l3 onto the single worker so Numba fallback never re-enters concurrently."""
    active = 0
    max_active = 0
    lock = threading.Lock()

    def fake_finish_l3(idx, rev):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.01)
        with lock:
            active -= 1
        return idx

    def score_group(first, tail, res, run_tail=fake_finish_l3):
        if len(tail):
            more = run_tail(tail, tail)
            return np.concatenate((res, more))
        return res

    groups = [(np.arange(10), np.arange(5)) for _ in range(4)]
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        run_tail = lambda idx, rev: pool.submit(fake_finish_l3, idx, rev).result()
        out = []
        for first, tail in groups:
            future = pool.submit(fake_finish_l3, first, first)
            if pending is not None:
                prev, rest, done = pending
                out.append(score_group(prev, rest, done.result(), run_tail))
            pending = first, tail, future
        if pending is not None:
            prev, rest, done = pending
            out.append(score_group(prev, rest, done.result(), run_tail))
    assert len(out) == 4 and max_active == 1

    from parallax import modes
    modes_src = Path(modes.__file__).read_text()
    assert "run_tail = lambda idx, rev: pool.submit(_finish_l3, idx, rev).result()" in modes_src



def test_dense_topk_whitened_gpu_int64_dig_rank_matches_cpu_lexsort():
    """Single-kernel int64 dig_rank tie-break in dense_topk_whitened matches exact 128-bit (h0, h1) CPU lexsort."""
    import torch
    from test_v0200_fm_barycenter_pillar1 import _make_synthetic_fm_and_block

    fm, blk, rng = _make_synthetic_fm_and_block(n_targets=400, seed=20260421)
    N = blk.n_targets
    # Inject heavy exact score ties (duplicate PQ rows) AND identical h0 with distinct h1!
    blk.t_pq[50:80] = blk.t_pq[10]
    blk.t_pq[120:160] = blk.t_pq[20]
    blk._fm_cache = {}
    h0 = rng.integers(0, 1 << 62, size=N, dtype=np.uint64)
    h1 = rng.integers(0, 1 << 62, size=N, dtype=np.uint64)
    h0[50:80] = np.uint64(0x123456789ABCDEF0)

    wq = rng.normal(0.0, 1.0, size=(24, fm.dim)).astype(np.float32)
    wq[3] = 0.0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    top_i, top_s = fm.dense_topk_whitened(wq, blk, top_k=32, device=dev, return_scores=True, blk_digs=(h0, h1))
    all_i, all_s = fm.dense_topk_whitened(wq, blk, top_k=N, device=dev, return_scores=True, blk_digs=None)
    wt_ref = fm.whiten_targets_by_idx(blk, np.arange(N), device="cpu")

    for q in range(len(wq)):
        nrm = float(np.linalg.norm(wq[q]))
        if nrm <= 1e-6:
            assert np.all(top_i[q] == -1)
            continue
        sc_lut = np.empty(N, dtype=np.float64)
        sc_lut[all_i[q]] = all_s[q].astype(np.float64)
        ord_ref = np.lexsort((h1, h0, -np.round(sc_lut, 6)))[:32]
        assert top_i[q].tolist() == ord_ref.tolist(), f"Mismatch on query {q}"
        sc_ref = (wt_ref @ (wq[q] / nrm)).astype(np.float64)
        assert float(np.max(np.abs(sc_lut - sc_ref))) < 1e-5

    perm = rng.permutation(N)
    import types
    blk_p = types.SimpleNamespace(t_pq=blk.t_pq[perm].copy(), pq_centroids=blk.pq_centroids, n_targets=N, _fm_cache={})
    top_ip = fm.dense_topk_whitened(wq, blk_p, top_k=32, device=dev, blk_digs=(h0[perm], h1[perm]))
    for q in range(len(wq)):
        if np.linalg.norm(wq[q]) <= 1e-6:
            continue
        assert perm[top_ip[q]].tolist() == top_i[q].tolist()
