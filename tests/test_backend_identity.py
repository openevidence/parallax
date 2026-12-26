"""Backend contracts for the installed T5 and packed checkpoint identity."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_forced_twin_observes_a_changed_reference(tmp_path, monkeypatch):
    from transformers import T5EncoderModel
    from parallax import _relative as rel

    if not rel.supported("cuda", torch.bfloat16):
        pytest.skip("BF16 CUDA required")
    monkeypatch.setenv("PARALLAX_CACHE_DIR", str(tmp_path))
    args = ("cuda:0", 32, 128, 1e-6)
    assert rel.verify_relative_encoder_bitwise(*args, force_recheck=True)
    original = T5EncoderModel.forward

    def corrupted(self, *a, **kw):
        out = original(self, *a, **kw)
        out.last_hidden_state.zero_()
        return out

    monkeypatch.setattr(T5EncoderModel, "forward", corrupted)
    assert not rel.verify_relative_encoder_bitwise(*args, force_recheck=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_recipe_binds_the_installed_compiler(monkeypatch):
    pytest.importorskip("triton")
    from triton.compiler import compiler
    from triton.runtime import cache
    from parallax import _index_reuse, engine

    obj = SimpleNamespace
    embedding = obj(weight=torch.empty((), dtype=torch.bfloat16))
    runner = obj(active_encoder_path="triton_varlen",
                 model=obj(backbone=obj(encoder=obj(embed_tokens=embedding))))
    a = np.zeros(1, np.float32)
    model = obj(runner=runner, model_sha256="probe", device="cuda",
                aa_bg=a, b62_probs=a, rvq_cb=a)

    def key():
        return _index_reuse.recipe(model, 1, engine._sha256_file, (True, True), False)[0]

    initial = key()
    assert initial is not None
    defining = cache if hasattr(cache, "triton_key") else compiler
    monkeypatch.setattr(defining, "triton_key", lambda: "unrelated-compiler")
    assert key() is not None and key() != initial


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_projection_ignores_other_rows():
    from contextlib import ExitStack
    from parallax import _lt

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("BF16 CUDA required")
    # Same token rows in a singleton batch and in two positions in a
    # larger batch. Identical plan bytes need not imply identical sums.
    gen = torch.Generator(device="cuda").manual_seed(34514)

    def matrix(shape):
        return torch.randn(shape, generator=gen, dtype=torch.bfloat16, device="cuda")

    r, more = 187, 519
    x = matrix((more, 16384))
    x[-r:].copy_(x[:r])
    w = matrix((1024, x.shape[1])).t()

    def project(values):
        out = values.new_empty((len(values), w.shape[1]))
        with ExitStack() as stack:
            group = _lt._PlanSet(stack, _lt._api(), values)
            plan = _lt._Projection(group, stack, len(values), values.shape[1],
                                   out.shape[1], 49152)
            scratch = torch.empty(group.required, dtype=torch.uint8, device=values.device)
            group.ptr = scratch.data_ptr()
            plan(values, w, out)
        return out

    single = project(x[:r])
    together = project(x)
    assert torch.equal(together[:r], single)
    assert torch.equal(together[-r:], single)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_packed_attention_denominator_half_ulp():
    from parallax import _relative as rel

    if not rel.supported("cuda", torch.bfloat16):
        pytest.skip("BF16 CUDA required")
    pytest.importorskip("triton")
    kernel = rel._get_triton_varlen_kernel()
    # At 1.0 a float32 half-ulp is 2**-24. The two smaller weights
    # fall just *below* this before casting; both round to it in BF16.
    # A pairwise tree combines these two first, lifting the FP32
    # denominator by one ulp. A linear fold drops both at 1.0.
    heads, width, length = 8, 128, 64
    qkv = torch.zeros((length, 3, heads, width), dtype=torch.bfloat16, device="cuda")
    qkv[:, 0, :, :2] = 1
    qkv[:, 1, :, 0] = -1000
    qkv[0, 1, :, 0] = 0
    qkv[8:10, 1, :, 0] = -16.625
    qkv[8:10, 1, :, 1] = -0.0107421875
    qkv[0, 2] = 1
    qkv[8:10, 2] = 98304
    bias = torch.zeros((heads, 2 * length + 1), device="cuda", dtype=torch.float32)
    output = qkv.new_empty((length, heads * width))
    offsets = torch.zeros((1,), device="cuda", dtype=torch.int32)
    lengths = torch.full_like(offsets, length)
    kernel[(1, heads)](
        qkv, bias, offsets, lengths, output, qkv.stride(0), output.stride(0),
        bias.stride(0), length, N_HEADS=heads, D_KV=width,
        BLOCK_M=length, BLOCK_N=length, num_warps=4, num_stages=1,
    )
    # The BF16 numerator is 1 + 3/256, exactly halfway between the
    # odd and even mantissas. Division by 1 + 2**-23 breaks the tie.
    assert torch.all(output == 1 + 1 / 128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_packed_rms_denominator_half_ulp(monkeypatch):
    from parallax import _relative as rel

    if not rel.supported("cuda", torch.bfloat16):
        pytest.skip("BF16 CUDA required")
    norm = rel._Norm(SimpleNamespace(d_model=1024, layer_norm_epsilon=1e-6))
    norm = norm.to(device="cuda", dtype=torch.bfloat16)
    norm.weight.fill_(1)
    x = norm.weight.new_zeros((16, 1024))
    # First lane: 4096**2 + 174**2 + 258**2 = 16874056.
    # Lanes 1 and 3 contribute one each. Added separately, both units
    # disappear and 174 / RMS is exactly halfway between BF16 values.
    # In the packed tree those lanes combine first, breaking the tie.
    x[:, 0] = 4096
    x[:, 1] = 174
    x[:, 2] = 258
    x[:, 4] = x[:, 12] = 1
    assert torch.equal(norm(x), rel._torch_rms_ref(x, norm.weight, norm.epsilon))
    y = norm(x, packed=True)
    assert torch.all(y[:, 1] == 173 / 128)
    monkeypatch.setattr(rel, "_try_normalize", lambda *a, **kw: None)
    assert torch.equal(norm(x, packed=True), y)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_both_packed_residuals_round_after_the_product():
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
    for p in net.parameters():
        p.fill_(1 if p.ndim == 1 else 0)
    net.encoder.embed_tokens.weight.fill_(-1)
    att, ff = net.encoder.block[0].layer
    # Set up 1 + 2**-8 in the first attention output and the second
    # feed-forward output. At the BF16 midpoint each rounds to 1 before
    # adding the residual. Adding in FP32 first would leave 2**-8.
    a, f = att.SelfAttention, ff.DenseReluDense
    a.v.weight[:2, 2] = f.wi.weight[:2, 2] = -1
    a.o.weight[0, 0] = f.wo.weight[1, 0] = 1
    a.o.weight[0, 1] = f.wo.weight[1, 1] = 2**-8
    net.prepare_turbo()
    assert net._turbo_ready, net._turbo_err
    ids = torch.full((64,), 3, device="cuda", dtype=torch.long)
    start = ids.new_zeros(1, dtype=torch.int32)
    y = net.forward_packed(ids, start, torch.full_like(start, len(ids)), len(ids))
    assert torch.all(y[:, :2] == 0)
    assert torch.all(y[:, 2:] == -1)
