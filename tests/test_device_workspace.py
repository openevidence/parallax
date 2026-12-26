"""Exact arithmetic and allocation contracts for the structural GPU path."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from parallax import _relative, prefilter as pf, quantize
from parallax.tables import BLOSUM62_NATS, MAT3DI_NATS


def test_attention_scratch_shares_only_the_dead_feed_forward_workspace():
    cfg = SimpleNamespace(num_heads=2, d_kv=16, d_ff=128)
    w = torch.empty(1, dtype=torch.bfloat16)
    net = SimpleNamespace(config=cfg, encoder=SimpleNamespace(embed_tokens=SimpleNamespace(weight=w)))
    for n in (37, 1, 19, 43):
        _relative.RelativeEncoder.reserve_packed(net, n)
        head, slab = net._pk_attn_buf, net._pk_big_buf
        assert head.shape == (n, 32)
        from parallax._lt import _ALIGNMENT
        offset = head.data_ptr() - slab.data_ptr()
        assert offset % _ALIGNMENT == 0
        assert 0 <= offset - 3 * n * 32 * slab.element_size() < _ALIGNMENT
        assert head.untyped_storage().data_ptr() == slab.untyped_storage().data_ptr()
        slab[:3 * n * 32].fill_(1)
        head.fill_(2)
        assert torch.all(slab[:3 * n * 32] == 1)


def test_masked_heads_do_not_change_float32_inputs():
    from parallax.esm3di import MaskedProstT5CNN3DiHead, MaskedResConvPSSMHead
    h = torch.arange(2 * 19 * 16, dtype=torch.float32).view(2, 19, 16)
    h = (h / h.numel()).requires_grad_()
    keep = torch.arange(19)[None, None, :] < torch.tensor([5, 17])[:, None, None]
    before = h.detach().clone()
    for head in (MaskedProstT5CNN3DiHead(16), MaskedResConvPSSMHead(16, 32)):
        for p in head.parameters():
            torch.nn.init.constant_(p, 0.01)
        out = head(h, keep)
        assert torch.equal(before, h)
        grad, = torch.autograd.grad(out.sum(), (h,))
        assert torch.isfinite(grad).all()
        assert not grad[~keep[:, 0]].count_nonzero()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('m,width', [(64, 16), (60, 8), (5, 19)])
def test_pq_subspaces_and_exact_ties_match_full_tensor(monkeypatch, device, m, width):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    rng = np.random.default_rng(104)
    x = rng.standard_normal((167, m * width), dtype=np.float32)
    c = rng.standard_normal((m, 256, width), dtype=np.float32)
    c[:, -1] = c[:, 0]
    x[0] = c[:, 0].reshape(-1)
    x[1] = c[:, 1].reshape(-1) / 2 + c[:, 2].reshape(-1) / 2
    cb = torch.as_tensor(c, device=device)
    norms = (cb * cb).sum(-1).unsqueeze(1)
    full = []
    for tile in torch.as_tensor(x, device=device).split(128):
        xb = tile.reshape(-1, m, width).transpose(0, 1).contiguous()
        dist = norms - 2.0 * torch.bmm(xb, cb.transpose(1, 2))
        full.append(dist.argmin(-1).T.byte().cpu().numpy())
    bmm = torch.bmm
    argmin = torch.Tensor.argmin
    products = []
    inputs = []

    def record(a, b):
        result = bmm(a, b)
        products.append(result)
        return result

    def observed(t, *args, **kwargs):
        inputs.append((tuple(t.shape), t.data_ptr()))
        return argmin(t, *args, **kwargs)

    actual = quantize.encode_pq60(x, c, device=device, batch=128)
    if device == 'cuda' and quantize._cuda_assignment() is not None:
        np.testing.assert_array_equal(actual, quantize.encode_pq60(x, c, device=device, batch=1))
        np.testing.assert_array_equal(actual[::-1], quantize.encode_pq60(x[::-1], c, device=device, batch=128))
        assert not actual[0].any()
    else:
        np.testing.assert_array_equal(actual, np.concatenate(full))
    # Exercise the library fallback explicitly, including its peak-memory
    # contract. The fused CUDA kernel has independent per-stage witnesses.
    monkeypatch.setattr(quantize, '_cuda_assignment', lambda: None)
    monkeypatch.setattr(torch, 'bmm', record)
    monkeypatch.setattr(torch.Tensor, 'argmin', observed)
    got = quantize.encode_pq60(x, c, device=device, batch=128)
    np.testing.assert_array_equal(got, np.concatenate(full))
    assert np.isin(got[0], [0, 255]).all()
    assert [tuple(buf.shape) for buf in products] == [(m, 128, 256), (m, 39, 256)]
    assert [(tuple(buf.shape), buf.data_ptr()) for buf in products] == inputs
    c_tie = np.ones((m, 256, width), dtype=np.float32)
    got_tie = quantize.encode_pq60(np.zeros((1, m * width), dtype=np.float32), c_tie, device=device, batch=128)
    assert not got_tie[0].any()


def _copies(count, stride):
    if not (torch.cuda.is_available() and pf._HAS_CUDA_CSR):
        pytest.skip('Native CUDA unavailable')
    # All targets tie. A seed occurring once per target crosses a global
    # frequency limit even when no shard reaches that limit on its own.
    aa = torch.arange(17, device='cuda', dtype=torch.uint8)
    states = aa.flip(0)
    offsets = torch.arange(count + 1, device='cuda', dtype=torch.int64) * len(aa)
    t = dict(t_offsets=offsets, t_aa=aa.repeat(count), t_3di=states.repeat(count),
             t_bias=torch.zeros(count * len(aa), device='cuda', dtype=torch.uint8))
    q = dict(s_offsets=stride * offsets[:2], q_aa=aa.repeat_interleave(stride),
             q_3di=states.repeat_interleave(stride),
             q_alpha=torch.full((len(aa) * stride,), 0.5, device='cuda'),
             q_bias=torch.zeros(len(aa) * stride, device='cuda'))
    return q, t


def _search(q, t, csr, stride, k, device_ids=False):
    i = np.zeros(1, np.int32)
    return pf.prefilter_unified_cuda(
        i, i, np.array([q['q_aa'].numel()], np.int32), q, t, csr,
        np.zeros((4, 16, 20), np.float32), BLOSUM62_NATS, MAT3DI_NATS,
        t['t_offsets'].numel() - 1, k, csr['max_df'], 0.0, True, True,
        q_stride=stride, keep_ids_on_device=device_ids,
    )


@pytest.mark.parametrize('n,k,stride', [(535, 513, 1), (537, 542, 3), (65537, 7, 1)])
def test_shard_ties_and_frequency_are_global(n, k, stride):
    q, t = _copies(n, stride)
    for cutoff in (n, n - 1):
        s = (*pf.choose_block_seed_params(t['t_aa'].numel())[:4], cutoff)
        full = pf.build_block_seed_csr_cuda(t, 1 << 30, seed_params=s)
        ids, scores = _search(q, t, full, stride, k)
        if cutoff == n:
            np.testing.assert_array_equal(ids[0, :min(n, k)], np.arange(min(n, k)))
            assert np.all(scores[0, :min(n, k)] > 0)
        else:
            assert not (ids >= 0).any()
        tiled = pf.build_block_seed_csr_cuda(
            t, 1 << 30, seed_params=s, residue_tile=t['t_aa'].numel() // 3,
        )
        assert len(tiled['shards']) > 1
        ti, ts = _search(q, t, tiled, stride, k)
        np.testing.assert_array_equal(ids, ti)
        np.testing.assert_array_equal(scores.view(np.uint32), ts.view(np.uint32))
        np.testing.assert_array_equal(ids, _search(q, t, tiled, stride, k, True).cpu().numpy())


def test_no_deferred_failure_when_the_largest_shard_cannot_fit():
    n = 65537
    q, t = _copies(n, 1)
    residues = t['t_aa'].numel()
    s = (*pf.choose_block_seed_params(residues)[:4], n)
    keys = 4 * (s[1],) + 2 * (s[3],)
    pages = n + (residues >> ((((1 << 32) - residues) // n).bit_length() - 1))
    # Enough to count words, but not enough also to retain all their postings.
    budget = sum(k + 1 for k in keys) * 8 + max(keys) * 4 + residues * 4 + pf.AA_TO_M11.nbytes + pages * 16
    plan = pf.build_block_seed_csr_cuda(t, budget, seed_params=s, residue_tile=residues // 2)
    assert plan is None
    # A positive admission on the same input must reach the actual lookup.
    plan = pf.build_block_seed_csr_cuda(t, 1 << 30, seed_params=s, residue_tile=residues // 2)
    assert plan is not None and len(plan['shards']) > 1
    ids, _ = _search(q, t, plan, 1, 7)
    np.testing.assert_array_equal(ids[0], np.arange(7))
