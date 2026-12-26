"""Memory-error contracts of the structural search and index builder."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from parallax import engine, prefilter as pf, quantize
from test_device_workspace import _copies, _search


def test_single_giant_target_has_no_deferred_build():
    q, t = _copies(1, 1)
    table = pf.build_block_seed_csr_cuda(t, 1 << 30, residue_tile=7)
    assert table is not None and 'shards' not in table
    ids, _ = _search(q, t, table, 1, 1)
    assert ids[0, 0] == 0


def test_frequency_cutoff_and_dimensions_cannot_be_reinterpreted():
    q, t = _copies(200, 1)
    options = (*pf.choose_block_seed_params(t['t_aa'].numel())[:4], 250)
    plan = pf.build_block_seed_csr_cuda(t, 1 << 30, seed_params=options, residue_tile=850)
    assert len(plan['shards']) == 4
    from parallax.tables import BLOSUM62_NATS, MAT3DI_NATS
    zeros = np.zeros(1, np.int32)
    for args in ((150, *options[:4]), (250, 7, *options[1:4])):
        with pytest.raises(ValueError):
            pf.prefilter_unified_cuda(zeros, zeros, zeros + 17, q, t, plan,
                np.zeros((4, 16, 20), np.float32), BLOSUM62_NATS, MAT3DI_NATS,
                200, 16, args[0], 0., True, True, *args[1:], 1)


@pytest.mark.parametrize('reloadable', [True, False])
def test_cached_plan_loses_free_memory(monkeypatch, reloadable):
    q, t = _copies(4, 1)
    plan = pf.build_block_seed_csr_cuda(t, 1 << 30, residue_tile=34)
    assert len(plan['shards']) == 2
    block = object.__new__(engine.ParallaxBlock)
    block._clear_buffers()
    block.n_targets, block.total_aa = 4, 68
    block._gpu_csr_dev = torch.cuda.current_device()
    block._gpu_csr = plan
    block._gpu_csr_tried = True
    freed = []

    def park():
        freed.append(reloadable)
        return reloadable

    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda *_: (
        (8 << 30) if freed and freed[0] else 1, 12 << 30))
    cached = block.get_gpu_csr('cuda', store=t, models=SimpleNamespace(park_runner=park))
    assert freed == [reloadable]
    if reloadable:
        assert cached is plan
        assert _search(q, t, cached, 1, 1)[0][0, 0] == 0
    else:
        assert cached is None and block._gpu_csr is None


@pytest.mark.parametrize('owned,low,fail_at', [(True, True, None), (False, True, None),
                                               (False, False, 'fit'), (False, False, 'code'),
                                               (False, False, None)])
def test_index_staggers_weights_before_product_coding(tmp_path, monkeypatch, owned, low, fail_at):
    """A process-wide peak from a previous job is not free physical memory."""
    calls = []
    encoder = SimpleNamespace(release_turbo_scratch=lambda: calls.append('release'))
    runner = SimpleNamespace(model=SimpleNamespace(backbone=encoder), hidden_size=64)
    model = SimpleNamespace(device='cuda', hidden_size=64, model_sha256='x',
                            runner=runner, fold_manifold=None)

    def park():
        calls.append('park')
        model.runner = None
        return True

    model.park_runner = park
    n = 512
    monkeypatch.setattr(engine, 'ParallaxModels', lambda **_: model)
    monkeypatch.setattr(engine._canonical_index, 'iter_canonical_target_blocks',
                        lambda *a: [(0, [(str(i), 'A') for i in range(n)])])
    monkeypatch.setattr(engine, '_encode_target_block', lambda *a, **kw:
        ([str(i) for i in range(n)], np.arange(n+1, dtype=np.int64),
         np.zeros(n, np.uint8), np.zeros(n, np.uint8), np.zeros(n, np.uint16),
         np.zeros(n, np.uint8), np.zeros((n, 64), np.float32)))

    def stage(name, out):
        def compute(*a, **kw):
            calls.append(name)
            if fail_at == name and calls.count(name) == 1:
                raise torch.cuda.OutOfMemoryError('first allocation failed')
            return out
        return compute

    monkeypatch.setattr(engine, 'fit_pq60', stage('fit', np.zeros((64, 256, 1), np.float32)))
    monkeypatch.setattr(engine, 'encode_pq60', stage('code', np.zeros((n, 64), np.uint8)))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda *_: 12 << 30)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda *_: 2 << 30)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda *_: (
        1 if low and model.runner is not None else 8 << 30, 8 << 30))
    engine.index('in', tmp_path, models=None if owned else model, quiet=True)
    assert calls[0] == 'release'
    assert calls.count('park') == int(low or fail_at is not None)
    assert calls.count('fit') == 1 + int(fail_at == 'fit')
    assert calls.count('code') == 1 + int(fail_at == 'code')
    if low:
        assert calls.index('park') < calls.index('fit')
    if fail_at:
        assert calls.index(fail_at) < calls.index('park') < len(calls) - 1


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_fit_uses_exact_sum_before_subtraction_and_one_product(monkeypatch, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    rng = np.random.default_rng(374)
    x = rng.normal(size=(399, 480)).astype('f')
    # Noisy copies and exact midpoints catch changing the order of the three terms.
    anchors = np.linspace(0, len(x)-1, 256, dtype=np.int64)
    missing = np.setdiff1d(np.arange(len(x)), anchors)
    x[missing] = (x[anchors[:len(missing)]] + x[anchors[-len(missing):]]) / 2
    bmm, argmin = torch.bmm, torch.Tensor.argmin
    saved = []
    def traced(a, b):
        raw = bmm(a, b)
        norms = (a*a).sum(dim=-1, keepdim=True) + (b.transpose(1, 2)*b.transpose(1, 2)).sum(-1).unsqueeze(1)
        saved.append((raw, norms - 2. * raw))
        return raw
    def checked(t, *a, **kw):
        raw, expected = saved.pop()
        assert torch.equal(t.view(torch.int32), expected.view(torch.int32))
        assert raw.data_ptr() == t.data_ptr()
        return argmin(t, *a, **kw)
    monkeypatch.setattr(torch, 'bmm', traced)
    monkeypatch.setattr(torch.Tensor, 'argmin', checked)
    cb = quantize.fit_pq60(x, n_iters=2, device=device, canon_order=np.arange(len(x)))
    assert np.isfinite(cb).all() and not saved


@pytest.mark.parametrize('recover', [False, True, None])
def test_live_oom_after_planning_retries_or_uses_host(monkeypatch, recover):
    from collections import defaultdict
    from parallax import modes

    calls = []
    class ReachedSearch(Exception):
        pass
    plan = dict(max_df=3, w_m11=6, n_m11_keys=11**6, w_3di=5, n_3di_keys=20**5)
    letters = np.arange(12, dtype=np.uint8)
    offsets = np.array([0, 12], np.int64)
    weights = np.zeros(12, dtype=np.float32)
    target = dict(t_aa=letters, t_3di=letters, t_offsets=offsets, t_bias=None, t_rvq=None)
    block = SimpleNamespace(n_targets=1, get_gpu_dp=lambda *a, **k: target,
                            get_gpu_csr=lambda *a, **k: plan, _gpu_csr=plan,
                            get_transient_csr=lambda: defaultdict(int, max_df=3),
                            _target_views=lambda: target)
    def gpu(*args, **kwargs):
        calls.append('gpu')
        if recover is None:
            raise RuntimeError('kernel failed')
        if recover and calls.count('gpu') == 2:
            raise ReachedSearch
        raise torch.cuda.OutOfMemoryError('late allocation')
    def host(*args, **kwargs):
        calls.append('host')
        assert args[3] is offsets and args[4] is letters and args[8] is offsets
        assert args[-9] == 3
        raise ReachedSearch
    def park():
        calls.append('park')
        return recover
    models = SimpleNamespace(device='cpu', rvq_cb=None, park_runner=park)
    monkeypatch.setattr(engine, 'prefilter_unified_cuda', gpu)
    monkeypatch.setattr(modes, 'prefilter_unified_cuda', gpu, raising=False)
    monkeypatch.setattr(modes, 'prefilter_unified_fast', host)
    monkeypatch.setattr(modes, '_bind_dp_confidence', lambda *a: None)
    monkeypatch.setattr(modes, 'set_mgf_rvq_conf_lut', lambda *a: None)
    with pytest.raises(RuntimeError if recover is None else ReachedSearch):
        modes._blastp_chunk_against_block(
            ['q'], np.array([12], np.int32), offsets, letters, letters, weights, weights,
            weights, weights, None, block, SimpleNamespace(), models, 1., 1, True, False,
            True, True, {'q_alpha': weights}, True, defaultdict(float),
        )
    assert calls == (['gpu'] if recover is None else ['gpu', 'park', 'gpu' if recover else 'host'])
    if recover is False:
        assert block._gpu_csr is None and not plan


@pytest.mark.parametrize('stride, channels', [(1, (False, True)), (3, (True, False)), (1, (True, True))])
def test_target_tiles_match_direct_with_hashed_words_and_invalid_letters(stride, channels, monkeypatch):
    from parallax.tables import BLOSUM62_NATS, MAT3DI_NATS
    q, t = _copies(31, stride)
    # Empty records on both sides of a giant one exercise whole-record cuts.
    offsets = [0, 0, 17, 17, 17*19, 17*23, 17*31, 17*31]
    t['t_offsets'] = torch.tensor(offsets, device='cuda', dtype=torch.int64)
    t['t_aa'][35::43] = 20
    t['t_3di'][51::67] = 31
    opts = (8, 199, 6, 181, 100)
    masks = []
    for size in [opts[1]] * 4 + [opts[3]] * 2:
        mask = (np.arange(size) % 7 == 0)
        mask.flags.writeable = False
        masks.append(mask)
    direct = pf.build_block_seed_csr_cuda(t, 1 << 30, seed_params=opts, ban_masks=masks)
    tiled = pf.build_block_seed_csr_cuda(t, 1 << 30, seed_params=opts, ban_masks=masks, residue_tile=42)
    assert len(tiled['shards']) > 1
    assert all(start == offsets[lo] and end == offsets[hi] for lo, hi, start, end in tiled['shards'])
    windows = np.zeros(7, np.int32)
    # Force one row of merge scratch without changing native scores.
    monkeypatch.setattr(pf, '_get_cuda_l2_sm', lambda *_: (1, 1))
    def retrieve(index, keep=False):
        return pf.prefilter_unified_cuda(
            windows, windows, windows + 17 * stride, q, t, index, np.zeros((4, 16, 20), np.float32),
            BLOSUM62_NATS, MAT3DI_NATS, len(offsets)-1, 11, opts[-1], 0., *channels, *opts[:4],
            stride, keep_ids_on_device=keep,
        )
    ids, values = retrieve(direct)
    ti, tv = retrieve(tiled)
    assert (ids >= 0).any()
    np.testing.assert_array_equal(ti, ids)
    np.testing.assert_array_equal(tv.view(np.uint32), values.view(np.uint32))
    np.testing.assert_array_equal(retrieve(tiled, True).cpu().numpy(), ids)


def test_physical_memory_can_shrink_between_plan_and_launch(monkeypatch):
    q, t = _copies(20, 1)
    plan = pf.build_block_seed_csr_cuda(t, 1 << 30, residue_tile=34)
    assert plan and 'shards' in plan
    dev = torch.cuda.current_device()
    normal = torch.cuda.mem_get_info(dev)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, 'mem_get_info', lambda *_: (1, normal[1]))
            with pytest.raises(torch.cuda.OutOfMemoryError):
                _search(q, t, plan, 1, 1)
    finally:
        assert _search(q, t, plan, 1, 1)[0][0, 0] == 0
