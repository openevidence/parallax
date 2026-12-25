"""Recorded and deferred operations must agree with their unbatched definitions."""
import numpy as np
import pytest
import torch

from parallax import _compact as compact, _host_arrays as host, dp, evalue
from parallax.tables import AA_BG_PROBS, BLOSUM62_NATS, MAT3DI_NATS


def test_reverse_partition_stable_across_gaps_and_ties(monkeypatch):
    rng = np.random.default_rng(245)
    sizes = rng.integers(0, 100, size=101)
    sizes[::3] = 0
    q = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
    bound = rng.integers(0, 6, len(q)).astype(np.float64)
    for backend in (host.lib, None):
        monkeypatch.setattr(host, 'lib', backend)
        for k in (1, 32, 100):
            found = host.partition_bounds(q, bound, len(sizes), k)
            if max(sizes) <= k:
                assert found is None
                continue
            groups = [sorted(np.flatnonzero(q == i), key=bound.__getitem__) for i in range(len(sizes))]
            assert found[0].tolist() == [x for g in groups for x in g[:k]]
            assert found[1].tolist() == [x for g in groups for x in g[k:]]


def test_gather_nonmonotone_slots_and_full_last_column():
    if not hasattr(host.lib, 'gather_aligned_columns'):
        pytest.skip('Optional native gather not built')
    t = np.array([1, 0, 1], np.int32)
    offsets = np.array([0, 1, 4], np.int64)
    aa = np.array([15, 12, 14, 9], np.uint8)
    state = np.array([240, 31, 48, 112], np.uint8)
    source = np.array([1, 0, 3, 0], np.int64)
    dest = np.array([0, 2, 3, 3], np.int64)
    query = np.array([3, 4, 9], np.int32)
    column = np.array([0, 2, 0], np.int32)
    args = (t, offsets, aa, state, np.arange(8, dtype=np.float32), source, dest, query, column)
    assert [a.tolist() for a in host.gather_aligned_columns_fast(*args)] == [
        [4, 9, 3], [9, 12, 15], [16, 31, 16], [3., 0., 7.]]
    for slot in (-1, 2, np.iinfo(np.int64).max):
        source[0] = slot
        with pytest.raises(ValueError):
            host.gather_aligned_columns_fast(*args)
    source[0] = 1
    column[1] = 3
    with pytest.raises(ValueError):
        host.gather_aligned_columns_fast(*args)


def test_target_prefix_keeps_later_windows_of_selected_targets():
    rng = np.random.default_rng(103)
    q = np.repeat(np.arange(64, dtype=np.int32), rng.integers(0, 80, 64))
    target = rng.integers(0, 18, len(q), dtype=np.int32)
    strand = 2 * q + rng.integers(0, 2, len(q), dtype=np.int32)
    for k in (1, 3, 15, 18):
        seen = [dict() for _ in range(64)]
        for i, (a, b) in enumerate(zip(q, target)):
            if len(seen[a]) < k:
                seen[a].setdefault(b, i)
        selected = np.array([b in seen[a] for a, b in zip(q, target)])
        result = compact.target_frontier(strand, target, k)
        if selected.all():
            assert result is None
        else:
            assert np.array_equal(result[0], selected)
            assert result[1].tolist() == [i for d in seen for i in d.values()]


def test_profile_seed_tier_self_digest_and_duplicate_names():
    if not hasattr(host.lib, 'profile_seed_rows'):
        pytest.skip('Optional native seed selector not built')
    q = np.array([0] * 7 + [1], np.int32)
    t = np.array([0, 1, 2, 3, 4, 5, 2, 1], np.int32)
    hashes = np.array([[9, 4, 2, 4, 7, 2], [7, 1, 3, 1, 1, 3]], np.uint64)
    query = np.array([[9, 7, 8], [7, 7, 5]], np.uint64)
    e = np.array([0., 1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-3, 1e-9])
    bits = np.array([70, 40, 40, 40, 40, 40, 50, 1e30], np.float32)
    rows, counts = host.profile_seed_rows(q, t, e, bits, hashes, query, 2, 1e-3,
                                          ['self', 'z', 'ü', 'a', 'b', 'b'])
    assert counts.tolist() == [2, -1, 0]
    assert rows[0].tolist() == [5, 3]


def test_reflections_recheck_both_strands_and_entire_window():
    cache = compact.Reflections()
    original = dict(s_offsets=np.arange(0, 25, 4), q_aa=np.arange(24), q_3di=np.arange(24),
                    q_3di_prof=np.arange(24 * 20).reshape(24, 20))
    current = {k: x[16:].copy() for k, x in original.items() if k != 's_offsets'}
    current['s_offsets'] = np.arange(0, 9, 4)
    original_fields = tuple(np.array(x, np.int32) for x in (
        [4, 4, 5, 5], [2, 7, 2, 7], [0, 1, 1, 1], [3, 2, 3, 2]))
    expected = (np.arange(4), np.arange(4) + 8)
    cache.run(lambda *fields: expected, original_fields)
    current['q_3di_prof'][-1, -1] += 1
    cache.refine([2], original, np.ones(24), np.zeros(24), current, np.ones(8), np.zeros(8))
    fresh = []

    def run(*fields):
        fresh.extend(zip(*fields))
        return np.full(len(fields[0]), -8), np.full(len(fields[0]), -9)

    # Pair two has a new span, even though the query and target IDs match.
    query = tuple(np.array(x, np.int32) for x in ([0, 0, 1, 1], [2, 7, 2, 7], [0, 1, 1, 0], [3, 3, 3, 3]))
    actual = cache.run(run, query)
    assert fresh == list(zip(*query))[1:]
    assert actual[0].tolist() == [0, -8, -8, -8]
    assert actual[1].tolist() == [8, -9, -9, -9]


def test_replay_restores_only_ambiguous_rows():
    calls = []

    def evaluate(ids, labels, *, grid_fn):
        calls.append((grid_fn, list(zip(ids, labels))))
        return np.where((ids % 2 == 0) & bool(grid_fn), -1., ids * 10 + labels)

    ids = np.array([8, 0, 5, 4, 1])
    labels = np.arange(5)
    value = evalue._replay_mgf(evaluate, (ids, labels), (), True)
    assert np.array_equal(value, ids * 10 + labels)
    assert calls == [(True, list(zip(ids, labels))), (None, [(8, 0), (0, 1), (4, 3)])]


def test_stencil_rejects_clipping_or_signed_mixtures():
    g = evalue._LAM_GRID_JNT
    q = {'q_aa': np.zeros(64), 'q_bias': torch.zeros(64)}
    t = {'t_aa': np.zeros(60)}
    m = BLOSUM62_NATS.astype(np.float64)
    bg = np.full(20, .05)

    def choose():
        return evalue._mgf_stencil(g, 1., q, t, None, m, bg, .5, MAT3DI_NATS, bg)

    subset, guard = choose()
    assert guard > 0 and len(subset) < len(g) and subset[0] == g[0]
    assert np.array_equal(np.diff(np.searchsorted(g, subset[1:])), np.ones(len(subset) - 2))
    for array, value in ((m, 100.), (bg, -1.), (q['q_bias'].numpy(), -.01)):
        old = array.flat[0]
        array.flat[0] = value
        assert choose()[1] == 0
        array.flat[0] = old


def _require_gpu():
    if not torch.cuda.is_available() or dp._CUDA_LIB is None:
        pytest.skip('Native CUDA kernels not built')


def test_device_score_plan_stays_within_the_same_numeric_solver():
    _require_gpu()
    lengths = np.array([1, 288, 289, 1024, 1025, 4096, 4097, 35000], dtype=np.int32)
    offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    q, t = np.indices((len(lengths), len(lengths)), dtype=np.int32).reshape(2, -1)
    fields = q, t, 0*q, lengths[q]
    for transpose in (True, False):
        order, slabs = dp._score_plan(tuple(torch.as_tensor(a, device='cuda') for a in fields),
                                      torch.as_tensor(offsets, device='cuda'), transpose)
        observed = [(order[a:b].tolist(), big, size) for a, b, big, size in slabs]
        expected = [(ids.tolist(), big, size) for ids, big, size in
                    dp._score_plan_host(fields, offsets, transpose)]
        assert observed == expected
        assert sorted(order.tolist()) == list(range(len(q)))
        for ids, big, _ in observed:
            assert np.all((lengths[t[ids]] > 4096) == big)


def test_full_width_packet_and_unpacked_prefilters_match(monkeypatch):
    from parallax import prefilter as pf
    _require_gpu()
    lib = pf._CUDA_LIB
    if not hasattr(lib, 'parallax_cuda_pack_target_packets'):
        pytest.skip('Optional packet kernel not built')

    class Legacy:
        def __getattr__(self, name):
            if name == 'parallax_cuda_pack_target_packets':
                raise AttributeError(name)
            return getattr(lib, name)

    rng = np.random.default_rng(130)
    length = np.array([1, 4, 7, 8, 15, 29, 100, 362, 363, 1087, 1088, 1089], np.int32)
    offsets = np.r_[0, np.cumsum(length, dtype=np.int64)]
    n = int(offsets[-1])
    aa = rng.integers(0, 20, n, np.uint8)
    states = rng.integers(0, 20, n, np.uint8) | (rng.integers(0, 8, n, np.uint8) << 5)
    aa[::47] = 21
    states[::43] = 255
    t = {k: torch.as_tensor(x, device='cuda') for k, x in
         [('t_offsets', offsets), ('t_aa', aa), ('t_3di', states), ('t_bias', np.arange(n, dtype=np.uint8))]}
    csr = pf.build_block_seed_csr_cuda(t, 1 << 30)
    assert csr is not None
    ids = np.arange(len(length), dtype=np.int32)
    for stride in (1, 3):
        q = {k: torch.as_tensor(x, device='cuda') for k, x in [
            ('s_offsets', offsets * stride), ('q_aa', np.repeat(aa, stride)),
            ('q_3di', np.repeat(states, stride)), ('q_alpha', rng.random(stride*n).astype(np.float32)),
            ('q_bias', rng.random(stride*n).astype(np.float32))]}
        args = (ids, 0*ids, length*stride, q, t, csr, np.zeros((4, 16, 20), np.float32),
                BLOSUM62_NATS, MAT3DI_NATS, len(ids), len(ids), csr['max_df'], 0., True, True)
        monkeypatch.setattr(pf, '_CUDA_LIB', lib)
        packed = pf.prefilter_unified_cuda(*args, q_stride=stride)
        monkeypatch.setattr(pf, '_CUDA_LIB', Legacy())
        unpacked = pf.prefilter_unified_cuda(*args, q_stride=stride)
        assert (packed[0][-1] >= 0).any()
        for a, b in zip(packed, unpacked):
            assert np.array_equal(a, b)


def test_certified_grid_is_bit_identical_to_full_grid(monkeypatch):
    _require_gpu()
    evalue._init_cuda_mgf()
    if evalue._CUDA_JNT_GRID is None:
        pytest.skip('Optional moment-grid kernels not built')
    rng = np.random.default_rng(1205)
    n, length = 64, 135
    offsets = np.arange(n + 1, dtype=np.int64) * length
    aa = rng.integers(0, 20, n * length, np.uint8)
    aa[:length] = 17
    aa[-length:] = 21
    state = rng.integers(0, 20, n * length, np.uint8)
    states = {'s_offsets': offsets, 'q_aa': aa, 'q_3di': state,
              'q_bias': rng.random(n * length).astype(np.float32),
              'q_alpha': np.tile(np.array([0., .5, 0.], np.float32), n * length // 3)}
    targets = {'t_offsets': offsets, 't_aa': aa, 't_3di': state,
               't_bias': rng.integers(0, 256, n * length, np.uint8)}
    qg, tg = [{k: torch.as_tensor(a, device='cuda') for k, a in d.items()} for d in (states, targets)]
    q, t = np.indices((n, n), dtype=np.int32).reshape(2, -1)
    pairs = q, t, 0*q, np.full_like(q, length)

    def solve():
        return (evalue.solve_yu_altschul_batch_cuda(*pairs, qg, tg, None, BLOSUM62_NATS, AA_BG_PROBS, 1.),
                evalue.solve_joint_product_mgf_ya_cuda(*pairs, offsets, offsets, qg, tg, None,
                    BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS, np.full(20, .05)))

    sparse = solve()
    monkeypatch.setattr(evalue, '_CUDA_JNT_GRID', None)
    monkeypatch.setattr(evalue, '_CUDA_EVO_GRID', None)
    dense = solve()
    for a, b in zip(sparse, dense):
        assert a is not None and np.isfinite(a).all() and np.ptp(a) > 0
        assert np.array_equal(a, b)


@pytest.mark.parametrize('entry', ('fsw3_dual', 'trace_box_columns', 'upload_tables', 'set_rvq_conf_lut'))
def test_legacy_launch_preserves_the_callers_stream(entry, monkeypatch):
    _require_gpu()
    # Legacy entry points have no stream argument. They must see the
    # completed inputs before launch, and finish writing before the
    # caller can scatter or release the output. Intercept before launch so
    # a missing producer dependency fails without dereferencing unfinished data.
    ids = np.zeros(1, np.int32)
    span = np.array([17], np.int32)
    codebook = np.zeros((4, 16, 20), np.float32)
    qg = {k: torch.zeros(17, dtype=d, device='cuda') for k, d in
          (('q_aa', torch.uint8), ('q_3di', torch.uint8),
           ('q_alpha', torch.float32), ('q_bias', torch.float32))}
    qg['s_offsets'] = torch.tensor([0, 17], device='cuda')
    tg = {k: torch.zeros(4097, dtype=d, device='cuda') for k, d in
          (('t_aa', torch.uint8), ('t_3di', torch.uint8),
           ('t_rvq', torch.int16), ('t_bias', torch.uint8))}
    tg['t_offsets'] = torch.tensor([0, 4097], device='cuda')

    def solve():
        if entry == 'trace_box_columns':
            return dp.fsw3_trace_box_columns_batch_cuda(
                ids, ids, ids, span, ids, span, qg, tg, codebook,
                BLOSUM62_NATS, MAT3DI_NATS, 3., 1., 500., -500., q_stride=1,
            )
        return dp.fsw3_dual_score_batch_cuda(
            ids, ids, ids, span, qg, tg, codebook, BLOSUM62_NATS, MAT3DI_NATS,
            3., 1., 500., -500., False, True, q_stride=1,
        )

    expected = solve()
    producer = torch.cuda.Stream()
    stream_id = producer.cuda_stream
    ordered = []
    default = torch.cuda.default_stream().cuda_stream
    orig_wait = torch.cuda.Stream.wait_stream
    symbol = 'parallax_cuda_' + entry
    orig_launch = getattr(dp._CUDA_LIB, symbol)
    if entry == 'upload_tables':
        monkeypatch.setattr(dp, '_CUDA_TABLES_KEY', {})
    if entry == 'set_rvq_conf_lut':
        monkeypatch.setattr(dp, '_CUDA_RVQ_LUT_KEY', {})

    def wait(self, other):
        ordered.append((self.cuda_stream, other.cuda_stream))
        return orig_wait(self, other)

    def launch(*args):
        assert (default, stream_id) in ordered
        ordered.clear()
        return orig_launch(*args)

    monkeypatch.setattr(torch.cuda.Stream, 'wait_stream', wait)
    monkeypatch.setattr(dp._CUDA_LIB, symbol, launch)
    with torch.cuda.stream(producer):
        actual = solve()
    assert (stream_id, default) in ordered
    assert expected[int(entry == 'trace_box_columns')].item() > 0
    assert all(np.array_equal(x, y) for x, y in zip(expected, actual))


def test_default_writer_uses_all_slices_with_limited_workers(tmp_path):
    if not hasattr(host.lib, 'write_blastp_def12_tsv'):
        pytest.skip('Optional native output writer not built')
    import os
    import subprocess
    import sys

    # The runtime reads these limits before the first parallel region.
    # Test through the Python binding in a fresh process.
    program = """
import sys
import numpy as np
from parallax._host_arrays import write_blastp_def12_tsv_fast
n = 32769
ids = np.zeros(n, np.int32)
tb = np.zeros((n, 9), np.int32)
tb[:, 4:6] = 1
tb[:, 0] = tb[:, 1] = np.arange(n)
assert write_blastp_def12_tsv_fast(sys.argv[1], False, ids, None, ids, tb,
                                   np.zeros(n), np.ones(n), ['q'], (['t'],))
"""
    out = tmp_path / 'hits.tsv'
    env = dict(os.environ, OMP_NUM_THREADS='4', OMP_THREAD_LIMIT='2', OMP_DYNAMIC='FALSE')
    subprocess.run([sys.executable, '-c', program, str(out)], env=env, check=True)
    starts = [int(line.split(b'\t')[6]) for line in out.read_bytes().splitlines()]
    assert len(starts) == 32769
    assert starts == list(range(1, 32770))


def test_default_writer_propagates_close_error():
    from pathlib import Path
    if not hasattr(host.lib, 'write_blastp_def12_tsv') or not Path('/dev/full').is_char_device():
        pytest.skip('Needs native output writer and a rejecting device')
    ids = np.zeros(1, np.int32)
    tb = np.zeros((1, 9), np.int32)
    tb[0, 4:6] = 1
    with pytest.raises(OSError):
        host.write_blastp_def12_tsv_fast('/dev/full', False, ids, None, ids, tb,
                                       np.zeros(1), np.ones(1), ['q'], (['t'],))
