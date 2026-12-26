"""Exact contracts at the boundaries of the accelerated search."""
import numpy as np
import pytest
import torch

from parallax import _host_arrays as host, _stream, dp, evalue, quantize


def test_ordered_pair_union_skip_and_empty():
    hi = np.iinfo(np.int32).max
    q = np.array([hi, 1, 0, 1, hi, 0, 1], 'i4')
    t = np.array([hi, 5, hi, 0, 0, hi, 5], 'i4')
    skip = np.array([(1 << 32) + 5, hi << 32], 'u8')
    expected = [(0, hi), (1, 0), (hi, hi)]
    for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
        a, b = _stream.unique_pairs(q, t, skip, device)
        assert a.dtype == b.dtype == np.int32
        assert list(zip(a, b)) == expected
        a, b = _stream.unique_pairs(q[:0], t[:0], skip, device)
        assert len(a) == len(b) == 0


def test_independent_slices_cover_ragged_ends_and_propagate_error_policy():
    x = np.zeros(181, np.int64)
    def fill(s):
        assert np.geterr()['invalid'] == 'raise'
        x[s] += 1
    with np.errstate(invalid='raise'):
        _stream.independent_slices(len(x), 17, fill)
    assert np.all(x == 1)


def test_read_only_mapping_transfer_preserves_private_pages(tmp_path):
    src = np.arange(515, dtype=np.int16)
    filename = tmp_path / 'target.npy'
    np.save(filename, src)
    private = np.load(filename, mmap_mode='c')
    private[51] = -1
    private.flags.writeable = False
    assert _stream._mapping(np.asarray(private)) is None
    public = np.load(filename, mmap_mode='r')[11:-2]
    for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
        out = _stream.upload(np.asarray(public), device, 33)
        np.testing.assert_array_equal(out.cpu().numpy(), src[11:-2])
    assert private[51] == -1


@pytest.mark.parametrize('protein', [True, False])
def test_inverse_entropy_area_order(protein):
    q = np.geomspace(1., 1e6, 501)
    t = np.ascontiguousarray(q[::-1])
    args = q, t, .193, .341, protein
    want = evalue.edge_corrected_area_batch_single(*args)
    for parallel in [True, False]:
        got = host.edge_corrected_area_batch_single(*args, parallel=parallel)
        np.testing.assert_array_equal(got.view('u8'), want.view('u8'))


def test_locus_accumulation_preserves_seed_order_and_rejects_bad_spans():
    if host.lib is None:
        pytest.skip('compiled host helpers unavailable')
    starts = np.array([0, 0, 4, 5], 'i8')
    ids = np.array([0, 1, 2, 1, 0], 'i8')
    weights = np.array([1., 1., 1., 1e-8, .1], 'f8')
    mat = np.array([[1e18, 7], [1, 2], [-1e18, -9]], 'f4')
    want = np.zeros((3, 2), 'f8')
    for i, (a, b) in enumerate(zip(starts, starts[1:])):
        for j in range(a, b):
            if weights[j] > 1e-8:
                want[i] += float(weights[j]) * mat[ids[j]].astype(np.float64)
    np.testing.assert_array_equal(host.locus_sums(starts, ids, weights, mat), want)
    starts[-1] += 1
    assert host.locus_sums(starts, ids, weights, mat) is None
    starts[-1] -= 1
    ids[-1] = -1
    assert host.locus_sums(starts, ids, weights, mat) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_full_rank_radix_and_target_bias_with_sentinels():
    if dp._CUDA_LIB is None:
        pytest.skip('compiled CUDA kernels unavailable')
    from parallax.tables import MAT3DI_NATS
    assert quantize._PQ_CHOOSE is not None and quantize._PQ_RANK is not None
    rng = np.random.default_rng(43)
    n = 8197
    aa = rng.integers(0, 22, n, dtype=np.uint8)
    state = rng.integers(0, 256, n, dtype=np.uint8)
    offsets = np.array([0, 0, 1, 2, 65, 513, n], 'i8')
    want = host.compute_target_3di_bias_u8(offsets, aa, state, MAT3DI_NATS)
    got = host.compute_target_3di_bias_u8(offsets, aa, state, MAT3DI_NATS, device='cuda')
    np.testing.assert_array_equal(got, want)
    ranks = torch.tensor(rng.permutation(n), device='cuda', dtype=torch.int32)
    for group in [15, 16]:
        m = 4 * group
        codes = torch.tensor(rng.integers(0, 256, (n, m), dtype=np.uint8), device='cuda')
        table = torch.tensor(rng.normal(size=(3, m * 256)), device='cuda', dtype=torch.float32)
        table[0].zero_()  # more tied rows than fit in the local selector
        bias = torch.tensor([[0.], [.1], [-.1]], device='cuda')
        norm = torch.full((n,), .01, device='cuda')
        sc, key = quantize._pq_rank_tile(table, codes, group, bias, norm, ranks)
        ref = (quantize._pq_accumulate(table, codes, group) - bias) * norm
        assert torch.equal(sc.view(torch.int32), ref.view(torch.int32))
        assert torch.equal(key, (torch.round(ref.double() * 1e6).long() << 31) + ranks)
        for keep in [1, 127, 256, 257]:
            keys, scores, pos = quantize._pq_choose(key, sc, keep)
            order = keys.argsort(dim=1, descending=True)
            idx = key.argsort(dim=1, descending=True)[:, :keep]
            assert torch.equal(pos.gather(1, order), idx)
            assert torch.equal(keys.gather(1, order), key.gather(1, idx))
            assert torch.equal(scores.gather(1, order), ref.gather(1, idx))
