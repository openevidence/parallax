
"""The public encode call on the packed GPU path: every output must be the same alone, reordered, repeated or among neighbours."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)


@pytest.fixture(scope="module")
def runner():
    pytest.importorskip("triton")
    from parallax import _relative as rel
    from parallax.esm3di import FastESM3DiRunner, ParallaxProstT5
    if not rel.supported("cuda", torch.bfloat16):
        pytest.skip("BF16 CUDA required")
    cfg = SimpleNamespace(model_type="t5", is_decoder=False, vocab_size=32, num_layers=2, num_heads=32, d_kv=128, d_model=1024,
                          d_ff=16384, relative_attention_num_buckets=32, relative_attention_max_distance=128, layer_norm_epsilon=1e-6)
    model = ParallaxProstT5.__new__(ParallaxProstT5)
    nn.Module.__init__(model)
    model.backbone = rel.RelativeEncoder(cfg)
    model._init_heads(1024, "resconv256")
    model.eval()
    model.backbone.to(device="cuda", dtype=torch.bfloat16)
    model.head_3di.to("cuda"); model.head_pssm.to("cuda")
    gen = torch.Generator(device="cuda").manual_seed(5)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 1.0 if p.ndim == 1 else 0.03, generator=gen)
    model.backbone.prepare_turbo()
    # A broken packed path falls back at load. With Triton present that is a failure here, not a skip.
    assert model.backbone._turbo_ready, model.backbone._turbo_err
    r = FastESM3DiRunner.__new__(FastESM3DiRunner)
    r.device, r._is_cuda, r._amp_dtype, r.arch, r.model, r.hidden_size = "cuda", True, torch.bfloat16, "prostt5_enc", model, 1024
    r.cls_id, r.eos_id, r.pad_id = 1, 2, 0
    r.aa_map = np.minimum(np.arange(22), 20) + 3
    return r


def encode(r, seqs):
    spans = [[(2 * i, 0, len(s)), (2 * i + 1, len(s) // 3, len(s))] for i, s in enumerate(seqs)]
    a = r.encode_aa_list(seqs, need_pssm=True, need_pooled=True, sub_spans=spans, n_sub_out=2 * len(seqs), need_3di_prof=True)
    return [(a[0][i], a[1][i], a[2][i], a[3][i], a[4][0][i], a[4][1][2 * i:2 * i + 2], a[5][i]) for i in range(len(seqs))]


def same(x, y):
    return all(np.array_equal(a, b) for p, q in zip(x, y) for a, b in zip(p, q))


def test_every_output_is_independent_of_neighbours(runner):
    g = np.random.default_rng(17)
    seqs = [g.integers(0, 22, n, dtype=np.uint8) for n in (1, 5, 13, 14, 50, 51, 120, 120, 121, 383, 384, 385, 900)]
    alone = [encode(runner, [s])[0] for s in seqs]
    others = [g.integers(0, 20, int(n), dtype=np.uint8) for n in g.integers(10, 384, 300)]
    assert same(encode(runner, seqs), alone)
    assert same(encode(runner, seqs[::-1])[::-1], alone)
    assert same(encode(runner, seqs + seqs)[len(seqs):], alone)
    assert same(encode(runner, others + seqs)[len(others):], alone)


def test_scratch_is_exact_and_released(runner):
    bb = runner.model.backbone
    bb.release_turbo_scratch()
    bb.reserve_packed(100)
    assert bb._pk_big_buf.numel() == 100 * 16384 and bb._pk_attn_buf.shape == (100, 4096)
    bb.release_turbo_scratch()
    before = torch.cuda.memory_allocated()
    encode(runner, [np.arange(20, dtype=np.uint8)])
    assert bb._pk_big_buf is None and torch.cuda.memory_allocated() == before
