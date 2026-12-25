"""Offline probes for the packed T5 schedule. No checkpoint downloads."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def test_overlap_digest_is_single_use_and_detects_replacement(tmp_path):
    from parallax._checkpoint import checked_load, overlap_digest

    src = tmp_path / "esm3di.pt"
    src.write_bytes(b"model a")
    runner = object()
    with overlap_digest(tmp_path):
        digest, loaded = checked_load(src, lambda p: pytest.fail("second read"), lambda: runner)
        assert digest == hashlib.sha256(b"model a").hexdigest() and loaded is runner
        assert checked_load(src, lambda p: "separate", lambda: runner) == ("separate", runner)

    def replace():
        new = tmp_path / "new"
        new.write_bytes(b"model b")
        new.replace(src)
        return runner

    with overlap_digest(tmp_path), pytest.raises(RuntimeError, match="Checkpoint"):
        checked_load(src, lambda p: pytest.fail("missing digest"), replace)


def test_config_certificate_requires_identical_input_and_environment(tmp_path, monkeypatch):
    from parallax import _relative as rel

    raw = dict(model_type="t5", is_decoder=False, is_encoder_decoder=False, use_cache=False,
               is_gated_act=False, feed_forward_proj="relu", dense_act_fn="relu",
               output_attentions=False, output_hidden_states=False, return_dict=True,
               dropout_rate=0.0, num_layers=1, num_heads=4, d_kv=16, d_model=64,
               d_ff=128, vocab_size=32, relative_attention_num_buckets=32,
               relative_attention_max_distance=128, layer_norm_epsilon=1e-6)
    calls = []
    env = ["revision 1"]
    monkeypatch.setattr(rel, "_relative_cache_path", lambda *a: (tmp_path / "twin", env[0]))

    def parse(values):
        calls.append(values.copy())
        return rel._checked_config(SimpleNamespace(**values))

    monkeypatch.setattr(rel, "make_config", parse)
    assert rel.inference_config(raw, "cuda").d_ff == 128
    assert rel.inference_config(raw, "cuda").d_ff == 128
    assert len(calls) == 1
    assert rel.inference_config(dict(raw, is_decoder=True), "cuda") is None
    env[0] = "revision 2"
    assert rel.inference_config(raw, "cuda").d_ff == 128
    assert len(calls) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_subspans_stay_with_their_source_rows():
    from parallax.esm3di import FastESM3DiRunner

    seen = []

    def embed(ids, starts, lengths, width, *, plan_capacity=None):
        seen.append(int(lengths.numel()))
        return ids.float()[:, None].expand(-1, 20).contiguous()

    runner = FastESM3DiRunner.__new__(FastESM3DiRunner)
    runner.device, runner._amp_dtype = "cuda", torch.float16
    runner.cls_id, runner.eos_id, runner.aa_map = 0, 1, np.arange(22, dtype=np.int64)
    # Same model token for a real residue and unknown; validity must not be deduplicated.
    runner.aa_map[20] = 2
    runner.model = SimpleNamespace(
        backbone=SimpleNamespace(forward_packed=embed, reserve_packed=lambda n: None),
        forward_heads_only=lambda h, mask, need_pssm: (None, h),
    )
    rows = [np.asarray(a, dtype=np.uint8) for a in ([2, 3], [20, 3], [5, 6, 7])]
    batch = [(i, 0, len(a), a, len(a)) for i, a in enumerate(rows)]
    spans = [[(i, 0, len(a))] for i, a in enumerate(rows)]
    got = runner._run_window_batches_varlen_turbo(
        [batch], False, False, 16, 4, sub_spans=spans, need_top2_conf=False,
    )
    for i, (entry, (expected_sum, expected_count)) in enumerate(zip(got, [(5, 2), (3, 1), (18, 3)])):
        [(slot, count, value)] = entry[10]
        assert (slot, count) == (i, expected_count)
        np.testing.assert_array_equal(value, np.full(20, expected_sum))
    assert seen == [2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_packed_projections_do_not_depend_on_neighbor_count():
    from parallax import _relative as rel

    if not rel.supported("cuda", torch.bfloat16):
        pytest.skip("BF16 CUDA required")
    pytest.importorskip("triton")
    cfg = SimpleNamespace(model_type="t5", is_decoder=False, vocab_size=32, num_layers=1,
                          num_heads=32, d_kv=128, d_model=1024, d_ff=16384,
                          relative_attention_num_buckets=32, relative_attention_max_distance=128,
                          layer_norm_epsilon=1e-6)
    with torch.device("meta"):
        net = rel.RelativeEncoder(cfg).eval().bfloat16()
    net.to_empty(device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(119)
    for p in net.parameters():
        if p.ndim == 1:
            p.fill_(1)
        else:
            p.normal_(0, 0.02, generator=gen)
    net.prepare_turbo()
    assert net._turbo_ready, f"packed inference unavailable: {net._turbo_err}"
    x = torch.randint(3, 23, (96, 193), generator=gen, device="cuda")

    def encode(n):
        starts = torch.arange(n, dtype=torch.int32, device="cuda") * x.shape[1]
        return net.forward_packed(x[:n].flatten(), starts, torch.full_like(starts, x.shape[1]),
                                  x.shape[1])[:x.shape[1]].clone()

    one = encode(1)
    assert torch.isfinite(one).all()
    for n in (5, 18, len(x)):
        assert torch.equal(encode(n), one)


def test_gpu_plans_are_selected_by_capacity_not_by_neighbors(monkeypatch):
    from parallax import _lt, _relative as rel

    queries = []
    encoder = SimpleNamespace(encoder=SimpleNamespace(embed_tokens=SimpleNamespace(weight=None)),
                              config=None)

    def key(parameter, config, capacity):
        queries.append(capacity)
        # An opaque device choice can be shared by several disjoint lengths.
        return (capacity // rel.PACKED_ROWS) % 2

    monkeypatch.setattr(_lt, "projection_key", key)
    lengths = [1, 2, 3, 4, 5] + [63] * (rel.PACKED_ROWS + 1) + [384] * 190
    windows = [(i, 0, n, range(n), n) for i, n in enumerate(lengths)]

    def capacity(n):
        return min((n + 2) * rel.PACKED_ROWS, rel.PACKED_TOKENS)

    batches = list(rel.RelativeEncoder.packed_batches(encoder, windows))
    assert sorted(queries) == sorted({capacity(n) for n in lengths})
    assert sorted(x[0] for batch in batches for x in batch) == list(range(len(windows)))
    for batch in batches:
        assert len(batch) <= rel.PACKED_ROWS
        assert sum(len(w[3]) + 2 for w in batch) <= rel.PACKED_TOKENS
        assert len({(capacity(len(w[3])) // rel.PACKED_ROWS) % 2 for w in batch}) == 1
