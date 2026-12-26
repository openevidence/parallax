"""Inference schedule for bfloat16 T5 encoder-only states with relative attention.

The reference implementation shares one attention bias per forward and is
verified bitwise against the installed HuggingFace T5EncoderModel. The
packed inference path separately checks the same real-valued formulas with
its own BF16 matrix reduction order and relative-bias attention tiles.
"""
from __future__ import annotations

import ctypes as ct
import functools
import math
import os
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

from . import _layers


# Bound shared projection scratch for packed inference; this is also the
# geometry at which the device chooses its canonical reduction schedule.
PACKED_TOKENS = 49152
PACKED_ROWS = 256
_RMS_MIN_ROWS = 16  # contract of parallax_cuda_rms1024


def supported(device, dtype):
    """Capability guard for the narrow bfloat16 T5 encoder (no hardcoded version pins)."""
    if not str(device).startswith("cuda") or dtype != torch.bfloat16:
        return False
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 8


def make_config(raw):
    from transformers import T5Config
    return _checked_config(T5Config(**raw))


def inference_config(raw, device):
    """Avoid loading the entire model library just to parse a known config.

    Certify the exact JSON with the installed T5Config first.  A marker stores
    no config data: every value used by the encoder must be present verbatim in
    that JSON, with the same type as the framework returned.  Absent defaults,
    normalized aliases, version/source changes and unreadable caches go through
    the parser.  The independent numerical twin check is still mandatory.
    """
    import hashlib
    import json

    try:
        marker, env = _relative_cache_path(
            torch.device(device), raw["relative_attention_num_buckets"],
            raw["relative_attention_max_distance"], raw["layer_norm_epsilon"],
        )
        payload = json.dumps(raw, allow_nan=False, separators=(",", ":"))
        key = hashlib.sha256((env + "\n" + payload).encode()).hexdigest()
        cert = marker.with_name(f"rel_config_{key}.ok")
        fields = (
            "is_decoder", "is_encoder_decoder", "use_cache", "model_type",
            "is_gated_act", "feed_forward_proj", "dense_act_fn", "output_attentions",
            "output_hidden_states", "return_dict", "dropout_rate", "num_layers",
            "num_heads", "d_kv", "d_model", "d_ff", "vocab_size",
            "relative_attention_num_buckets", "relative_attention_max_distance",
            "layer_norm_epsilon",
        )
        values = {k: raw[k] for k in fields}
        values["_experts_implementation"] = raw.get("_experts_implementation")
    except (KeyError, TypeError, ValueError, OSError):
        return make_config(raw)
    try:
        if cert.is_file() and cert.read_text().strip() == key:
            return _checked_config(SimpleNamespace(**values))
    except (OSError, UnicodeError):
        pass
    parsed = make_config(raw)
    if parsed is not None and all(
        type(getattr(parsed, k, None)) is type(value) and getattr(parsed, k, None) == value
        for k, value in values.items()
    ):
        try:
            cert.parent.mkdir(parents=True, exist_ok=True)
            from tempfile import NamedTemporaryFile
            with NamedTemporaryFile(mode="w", dir=cert.parent, delete=False) as tmp:
                tmp.write(key)
            try:
                os.replace(tmp.name, cert)
            finally:
                from pathlib import Path
                Path(tmp.name).unlink(missing_ok=True)
        except OSError:
            pass
    return parsed


def _checked_config(c):
    valid = (
        getattr(c, "_experts_implementation", None) is None
        and not c.is_decoder
        and not c.is_encoder_decoder
        and not c.use_cache
        and c.model_type == "t5"
        and not c.is_gated_act
        and c.feed_forward_proj == "relu"
        and c.dense_act_fn == "relu"
        and not c.output_attentions
        and not c.output_hidden_states
        and c.return_dict
        and 0 <= c.dropout_rate <= 1
        and c.num_layers > 0
        and c.num_heads > 0
        and c.d_kv > 0
        and c.d_model > 0
        and c.d_ff > 0
        and c.vocab_size > 0
        and c.relative_attention_num_buckets >= 4
        and c.relative_attention_num_buckets % 2 == 0
        and c.relative_attention_max_distance > c.relative_attention_num_buckets // 4
        and math.isfinite(c.layer_norm_epsilon)
        and c.layer_norm_epsilon > 0
    )
    if not valid:
        return None
    c._attn_implementation = "sdpa"
    return c


def _torch_rms_ref(x, gamma, eps):
    var = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    y = x * torch.rsqrt(var + eps)
    return gamma * y.to(gamma.dtype)


def _packed_rms_ref(x, gamma, eps):
    """Match the 1024-wide warp kernel regardless of Torch's reduction tree."""
    squared = x.float().square().reshape(-1, 8, 32, 4)
    parts = squared[:, 0]
    for j in range(1, 8):
        parts = parts + squared[:, j]
    rows = parts[..., 0]
    for j in range(1, 4):
        rows = rows + parts[..., j]
    while rows.shape[-1] > 1:
        left, right = rows.chunk(2, dim=-1)
        rows = left + right
    mean = rows.view(*x.shape[:-1], 1) / 1024
    y = x * torch.rsqrt(mean + eps)
    return gamma * y.to(gamma.dtype)


def _try_normalize(x, gamma, eps, *, packed=False):
    if (
        torch.is_grad_enabled()
        or not x.is_cuda
        or x.device != gamma.device
        or x.dtype != torch.bfloat16
        or gamma.dtype != x.dtype
        or x.shape[-1] != 1024
        or gamma.shape != (1024,)
        or not x.is_contiguous()
        or not gamma.is_contiguous()
        or x.is_neg()
        or gamma.is_neg()
        or (x.data_ptr() | gamma.data_ptr()) & 7
        or not (_RMS_MIN_ROWS * 1024 <= x.numel() < (1 << 29))
        or not (math.isfinite(eps) and eps > 0.0)
        or x.device.index != torch.cuda.current_device()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    fn = _rms_kernel(x.device.index, packed=packed)
    if fn is None:
        return None
    y = torch.empty_like(x)
    err = fn(
        x.numel() // 1024, x.data_ptr(), gamma.data_ptr(), y.data_ptr(),
        float(eps), torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError(f"RMS normalization launch failed (CUDA error {err})")
    return y


@functools.lru_cache(maxsize=16)
def _rms_kernel(dev_idx: int = 0, *, packed=False):
    if os.environ.get("PARALLAX_DISABLE_RMS1024", "").strip().lower() in ("1", "true", "yes"):
        return None
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability(dev_idx)
    if major < 8:
        return None
    from ._native_loader import load_native_cuda_lib
    lib = load_native_cuda_lib()
    if lib is None:
        return None
    try:
        dev = torch.device(f"cuda:{dev_idx}")
        gen = torch.Generator(device="cpu").manual_seed(2026)
        eps = 1e-6
        with torch.cuda.device(dev), torch.no_grad():
            # Identify Torch's warp reduction by round-to-even at 2**24. For
            # ascending offsets the unit addends round away individually;
            # descending offsets combine the two units before lane zero.
            probe = torch.zeros((_RMS_MIN_ROWS, 1024), device=dev, dtype=torch.float32)
            probe[0, 0] = 2**24
            probe[0, 4] = probe[0, 12] = 1
            total = float(probe.mean(-1)[0].item()) * 1024
            if total not in (2**24, 2**24 + 2):
                return None
            # The packed schedule, unlike the framework twin, always uses
            # descending shuffle distances. Verify it against its own tree.
            suffix = "_ascending" if not packed and total == 2**24 else ""
            reference = _packed_rms_ref if packed else _torch_rms_ref
            fn = getattr(lib, "parallax_cuda_rms1024" + suffix, None)
            if fn is None:
                return None
            fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_float, ct.c_void_p]
            fn.restype = ct.c_int
            g = torch.randn(1024, generator=gen, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16).contiguous()
            for rows in (16, 17, 19, 33, 4096):
                x = torch.randn((rows, 1024), generator=gen, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16).contiguous()
                if rows == 16:
                    x[0].zero_()
                    x[1].fill_(-0.0)
                    x[2].fill_(1e-37)
                    x[3].fill_(1e18)
                    x[4, 0] = float("inf")
                    x[5, 0] = float("-inf")
                    x[6, 0] = float("nan")
                y_ref = reference(x, g, eps)
                y_cu = torch.empty_like(x)
                err = fn(rows, x.data_ptr(), g.data_ptr(), y_cu.data_ptr(), float(eps), torch.cuda.current_stream().cuda_stream)
                if err != 0:
                    return None
                ref_u = y_ref.view(torch.uint16)
                cu_u = y_cu.view(torch.uint16)
                both_nan = torch.isnan(y_ref) & torch.isnan(y_cu)
                if not bool(torch.all((ref_u == cu_u) | both_nan).item()):
                    return None
    except Exception:
        return None
    return fn


class _Norm(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(cfg.d_model))
        self.epsilon = cfg.layer_norm_epsilon

    def forward(self, x, *, packed=False):
        packed = packed and x.shape[-1] == 1024
        values = _try_normalize(x, self.weight, self.epsilon, packed=packed)
        if values is not None:
            return values
        reference = _packed_rms_ref if packed else _torch_rms_ref
        return reference(x, self.weight, self.epsilon)


class _Projection(_layers.Linear):
    def forward(self, x, storage=None):
        if storage is None:
            return super().forward(x)
        m = x.numel() // self.in_features
        y = storage[:m * self.out_features].view(m, self.out_features)
        torch.mm(x.view(m, self.in_features), self.weight.t(), out=y)
        return y.view(*x.shape[:-1], self.out_features)


def _block_size(words):
    return ((words + 127) // 128) * 128


def _work_size(cfg, b, l):
    return _block_size(b * l * cfg.num_heads * cfg.d_kv), _block_size(b * l * cfg.d_ff)


def _projection_words(cfg, b, l):
    attention, wide = _work_size(cfg, b, l)
    return max(3 * attention, wide)


def _bias_words(cfg, b, l, full):
    return _block_size((1 if full else b) * cfg.num_heads * l * l)


class _Block(nn.Module):
    def __init__(self, c, first):
        super().__init__()
        self.config = c
        d, z = c.d_model, c.num_heads * c.d_kv
        att, ff = nn.Module(), nn.Module()
        self.layer = nn.ModuleList([att, ff])
        p = att.SelfAttention = nn.Module()
        p.q = _Projection(d, z, bias=False)
        p.k = _Projection(d, z, bias=False)
        p.v = _Projection(d, z, bias=False)
        p.o = _layers.Linear(z, d, bias=False)
        if first:
            p.relative_attention_bias = _layers.Embedding(c.relative_attention_num_buckets, c.num_heads)
        att.layer_norm = _Norm(c)
        q = ff.DenseReluDense = nn.Module()
        q.wi = _Projection(d, c.d_ff, bias=False)
        q.wo = _layers.Linear(c.d_ff, d, bias=False)
        ff.layer_norm = _Norm(c)

    def forward(self, x, bias, storage=None):
        att, ff = self.layer
        p, up = att.SelfAttention, ff.DenseReluDense
        v = att.layer_norm(x)
        shape = (*v.shape[:-1], self.config.num_heads, self.config.d_kv)
        if storage is None:
            q, k, value = (m(v).view(shape).transpose(1, 2) for m in (p.q, p.k, p.v))
        else:
            count, _ = _work_size(self.config, *v.shape[:-1])
            q = p.q(v, storage[:count]).view(shape).transpose(1, 2)
            k = p.k(v, storage[count:2 * count]).view(shape).transpose(1, 2)
            value = p.v(v, storage[2 * count:3 * count]).view(shape).transpose(1, 2)
        if getattr(self.config, "_attn_implementation", "sdpa") == "eager":
            # T5's eager path rounds logits and probabilities back to the
            # projection dtype. Its BF16 output is not bitwise SDPA.
            scores = torch.matmul(q, k.transpose(-1, -2))
            scores += bias
            weights = F.softmax(scores.float(), dim=-1).to(scores.dtype)
            del scores
            h = torch.matmul(weights, value)
            del weights
        else:
            h = F.scaled_dot_product_attention(
                q, k, value, attn_mask=bias, dropout_p=0.0, scale=1.0, is_causal=False,
            )
        del q, k, value
        h = h.transpose(1, 2).contiguous().reshape(*v.shape[:-1], -1)
        del v
        x = x + p.o(h)
        del h
        h = ff.layer_norm(x)
        h = F.relu(up.wi(h, storage), inplace=True)
        return x + up.wo(h.to(up.wo.weight.dtype))




_TRITON_VARLEN_KERNEL = None
_TRITON_IMPORT_TRIED = False


def _get_triton_varlen_kernel():
    # Some JITs resolve annotations only in the defining module, not
    # through a closure. Keep this import lazy on machines without Triton.
    global _TRITON_VARLEN_KERNEL, _TRITON_IMPORT_TRIED, tl
    if _TRITON_IMPORT_TRIED:
        return _TRITON_VARLEN_KERNEL
    _TRITON_IMPORT_TRIED = True
    try:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize=["L_max"])
        def _t5_varlen_flash_fwd(
            QKV_ptr,
            Bias1d_ptr,
            CuSeq_ptr,
            SeqLen_ptr,
            Out_ptr,
            stride_qkv_t,
            stride_out_t,
            stride_bias_h,
            L_max,
            N_HEADS: tl.constexpr,
            D_KV: tl.constexpr,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            pid_m = tl.program_id(0)
            pid_bh = tl.program_id(1)
            b = pid_bh // N_HEADS
            h = pid_bh % N_HEADS

            seqlen = tl.load(SeqLen_ptr + b)
            start_m = pid_m * BLOCK_M
            if start_m >= seqlen:
                return
            bos = tl.load(CuSeq_ptr + b)

            offs_m = start_m + tl.arange(0, BLOCK_M)
            offs_d = tl.arange(0, D_KV)
            mask_m = offs_m < seqlen

            z_dim = N_HEADS * D_KV
            q_ptrs = QKV_ptr + (bos + offs_m[:, None]) * stride_qkv_t + (h * D_KV + offs_d[None, :])
            q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

            m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
            l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
            acc = tl.zeros([BLOCK_M, D_KV], dtype=tl.float32)

            bias_base = Bias1d_ptr + h * stride_bias_h
            for start_n in range(0, seqlen, BLOCK_N):
                offs_n = start_n + tl.arange(0, BLOCK_N)
                mask_n = offs_n < seqlen
                k_ptrs = QKV_ptr + (bos + offs_n[:, None]) * stride_qkv_t + (z_dim + h * D_KV + offs_d[None, :])
                v_ptrs = QKV_ptr + (bos + offs_n[:, None]) * stride_qkv_t + (2 * z_dim + h * D_KV + offs_d[None, :])
                k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
                v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

                qk = tl.dot(q, tl.trans(k))
                rel_idx = (offs_n[None, :] - offs_m[:, None]) + L_max
                b_val = tl.load(bias_base + rel_idx, mask=(mask_m[:, None] & mask_n[None, :]), other=0.0)
                qk = qk + b_val
                qk = tl.where(mask_n[None, :], qk, -1.0e30)

                m_ij = tl.maximum(m_i, tl.max(qk, 1))
                p = tl.exp(qk - m_ij[:, None])
                alpha = tl.exp(m_i - m_ij)
                # Explicit FP32 tree in the order of a 64-key tensor-core fragment:
                # adjacent pairs, then strides 8, 16, 32, 4, 2.
                tl.static_assert(BLOCK_N == 64)
                pairs = tl.sum(tl.reshape(p, (BLOCK_M, 32, 2)), 2)
                four = tl.sum(tl.reshape(pairs, (BLOCK_M, 4, 2, 4)), 2)
                eight = tl.sum(tl.reshape(four, (BLOCK_M, 2, 2, 4)), 2)
                sixteen = tl.sum(eight, 1)
                lanes = tl.sum(tl.reshape(sixteen, (BLOCK_M, 2, 2)), 1)
                l_i = l_i * alpha + tl.sum(lanes, 1)
                acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)
                m_i = m_ij

            out = (acc / tl.maximum(l_i[:, None], 1.0e-20)).to(q.dtype)
            out_ptrs = Out_ptr + (bos + offs_m[:, None]) * stride_out_t + (h * D_KV + offs_d[None, :])
            tl.store(out_ptrs, out, mask=mask_m[:, None])

        _TRITON_VARLEN_KERNEL = _t5_varlen_flash_fwd
    except Exception:
        _TRITON_VARLEN_KERNEL = None
    return _TRITON_VARLEN_KERNEL


class RelativeEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = self.config = cfg
        if c.is_decoder or c.model_type != "t5":
            raise ValueError("Expected an encoder-only T5 checkpoint")
        self.shared = _layers.Embedding(c.vocab_size, c.d_model)
        s = self.encoder = nn.Module()
        s.embed_tokens = _layers.Embedding(c.vocab_size, c.d_model)
        s.block = nn.ModuleList(_Block(c, i == 0) for i in range(c.num_layers))
        s.final_layer_norm = _Norm(c)

    def _work(self, shapes):
        param = self.shared.weight
        if (
            self.training
            or torch.is_grad_enabled()
            or not param.is_cuda
            or param.dtype != torch.bfloat16
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        capacity = max(
            (_projection_words(self.config, b, l) + _bias_words(self.config, b, l, all_real)
             for b, l, all_real in shapes),
            default=0,
        )
        return param.new_empty(capacity)

    def _bias(self, mask, dtype, where=None, all_real=None):
        c = self.config
        L_seq = int(mask.shape[1])
        b_cache = getattr(self, "_bucket_cache", None)
        if b_cache is None:
            b_cache = {}
            self._bucket_cache = b_cache
        ck = (L_seq, mask.device)
        b = b_cache.get(ck)
        if b is None:
            ar = torch.arange(L_seq, device=mask.device, dtype=torch.long)
            rel = ar[None, :] - ar[:, None]
            half = c.relative_attention_num_buckets // 2
            sign_offset = (rel > 0).long() * half
            dist = rel.abs()
            exact = half // 2
            far = exact + (
                torch.log(dist.float() / exact)
                / math.log(c.relative_attention_max_distance / exact)
                * (half - exact)
            ).long()
            b = sign_offset + torch.where(dist < exact, dist, torch.minimum(far, torch.full_like(far, half - 1)))
            if len(b_cache) > 64:
                b_cache.clear()
            b_cache[ck] = b
        values = self.encoder.block[0].layer[0].SelfAttention.relative_attention_bias(b)
        bias = values.permute(2, 0, 1).unsqueeze(0)
        if where is None:
            if not mask.all():
                fill = max(torch.finfo(dtype).min, torch.finfo(bias.dtype).min)
                expanded = mask.bool()[:, None, None, :].expand(-1, 1, mask.shape[1], -1)
                bias = torch.where(expanded, bias, fill)
            return bias.contiguous()
        if all_real:
            return where.copy_(bias)
        fill = max(torch.finfo(dtype).min, torch.finfo(bias.dtype).min)
        expanded = mask.bool()[:, None, None, :].expand(-1, 1, mask.shape[1], -1)
        return torch.where(expanded, bias, bias.new_full((), fill), out=where)

    def forward(self, input_ids, attention_mask, _workspace=None):
        if self.training:
            raise RuntimeError("The inference-only T5 runner requires evaluation mode")
        x = self.encoder.embed_tokens(input_ids)
        if _workspace is None:
            scratch = None
            bias = self._bias(attention_mask, x.dtype)
        else:
            scratch, all_real = _workspace
            b, length = input_ids.shape
            offset = _projection_words(self.config, b, length)
            heads = self.config.num_heads
            width = heads * length * length
            copies = 1 if all_real else b
            where = scratch.narrow(0, offset, copies * width).view(copies, heads, length, length)
            bias = self._bias(attention_mask, x.dtype, where, all_real)
            scratch = scratch[:offset]
        for block in self.encoder.block:
            x = block(x, bias, scratch)
        return SimpleNamespace(last_hidden_state=self.encoder.final_layer_norm(x))

    def prepare_turbo(self, *, _compiler=None) -> bool:
        """Prepare zero-dependency pure-BF16 fused-QKV + cuDNN SM90 SDPA + addmm epilogue runner (no Triton/Python.h needed!)."""
        import os as _os
        self._turbo_err = ""
        if _os.environ.get("PARALLAX_DISABLE_VARLEN_TURBO", "").strip().lower() in ("1", "true", "yes"):
            self._turbo_ready = False
            self._turbo_padded_ready = False
            self._turbo_err = "disabled_by_env"
            return False
        param = self.encoder.embed_tokens.weight
        dev = param.device
        if dev.type != "cuda" or param.dtype != torch.bfloat16:
            self._turbo_ready = False
            self._turbo_padded_ready = False
            self._turbo_err = f"bad_dev_dtype={dev}/{param.dtype}"
            return False

        for blk in self.encoder.block:
            att, ff = blk.layer
            p, up = att.SelfAttention, ff.DenseReluDense
            # Pack Q, K, V into one contiguous buffer and alias p.q/k/v.weight.data directly onto its slices:
            # 0.00 GB extra weight VRAM, 100% bitwise-identical stock forward(), and 1 fused QKV GEMM!
            z_q = int(p.q.weight.shape[0])
            w_qkv = torch.cat([p.q.weight.data, p.k.weight.data, p.v.weight.data], dim=0).contiguous()
            p.q.weight.data = w_qkv[:z_q]
            p.k.weight.data = w_qkv[z_q : 2 * z_q]
            p.v.weight.data = w_qkv[2 * z_q :]
            blk._w_qkv_t = w_qkv.t()
            blk._o_wt = p.o.weight.data.t()
            blk._wi_wt = up.wi.weight.data.t()
            blk._wo_wt = up.wo.weight.data.t()

        # Single deterministic parity check using a local per-device torch.Generator
        # (zero mutation of global or multi-GPU RNG state; verifies padded and packed paths against stock forward).
        self._turbo_padded_ready = False
        self._turbo_ready = False
        ls = [17, 64, 113]
        c = self.config
        vocab_hi = min(23, c.vocab_size)
        L_pad = max(ls); B = len(ls)
        gen = torch.Generator(device=dev).manual_seed(2026)
        ids_pad = torch.zeros((B, L_pad), dtype=torch.long, device=dev)
        mask_pad = torch.zeros((B, L_pad), dtype=torch.long, device=dev)
        chunks = []; cu = [0]
        for bi, ln in enumerate(ls):
            seq_t = torch.randint(3, vocab_hi, (ln,), dtype=torch.long, device=dev, generator=gen)
            ids_pad[bi, :ln] = seq_t; mask_pad[bi, :ln] = 1; chunks.append(seq_t)
            if bi + 1 < B: cu.append(cu[-1] + ln)

        with torch.no_grad():
            ref_h = self.forward(ids_pad, mask_pad).last_hidden_state

        if _compiler is not None:
            _compiler.result()
        kern = _get_triton_varlen_kernel()
        if kern is not None and int(self.config.d_kv) in (16, 32, 64, 128):
            try:
                from ._lt import check_packed_plans
                check_packed_plans(
                    self.encoder.embed_tokens.weight,
                    self.config,
                    capacities=(
                        min(PACKED_TOKENS, (_RMS_MIN_ROWS + 2) * PACKED_ROWS),
                        min(PACKED_TOKENS, (_RMS_MIN_ROWS + 3) * PACKED_ROWS),
                        min(PACKED_TOKENS, 128 * PACKED_ROWS),
                        PACKED_TOKENS,
                    ),
                    rows_samples=(_RMS_MIN_ROWS, _RMS_MIN_ROWS + 1, sum(ls)),
                )
                ok_v = True; min_v_cos = 1.0
                with torch.no_grad():
                    pk_h = self.forward_packed(
                        torch.cat(chunks, 0),
                        torch.tensor(cu, dtype=torch.int32, device=dev),
                        torch.tensor(ls, dtype=torch.int32, device=dev),
                        L_pad,
                    )
                    off = 0
                    for bi, ln in enumerate(ls):
                        cos = F.cosine_similarity(ref_h[bi, :ln].float().reshape(1, -1), pk_h[off:off+ln].float().reshape(1, -1)).item()
                        if cos < min_v_cos: min_v_cos = cos
                        if cos < 0.9990:
                            ok_v = False; break
                        off += ln
                self.release_turbo_scratch()
                self._turbo_ready = ok_v
                if not ok_v:
                    self._turbo_err = f"low_varlen_cos={min_v_cos:.6f}"
            except Exception as exc:
                self.release_turbo_scratch()
                self._turbo_ready = False
                self._turbo_err = f"varlen_exc={exc}"

        if not self._turbo_ready:
            try:
                ok_pad = True; min_pad_cos = 1.0
                with torch.no_grad():
                    pad_h = self.forward_turbo_padded(ids_pad, mask_pad).last_hidden_state
                    for bi, ln in enumerate(ls):
                        cos = F.cosine_similarity(ref_h[bi, :ln].float().reshape(1, -1), pad_h[bi, :ln].float().reshape(1, -1)).item()
                        if cos < min_pad_cos: min_pad_cos = cos
                        if cos < 0.9950:
                            ok_pad = False; break
                self.release_turbo_scratch()
                self._turbo_padded_ready = ok_pad
                if not ok_pad and not self._turbo_err:
                    self._turbo_err = f"low_padded_cos={min_pad_cos:.6f}"
            except Exception as exc:
                if not self._turbo_err:
                    self._turbo_err = f"padded_exc={exc}"
        return bool(self._turbo_padded_ready or self._turbo_ready)

    def release_turbo_scratch(self):
        freed = False
        for attr in ("_pk_attn_buf", "_pk_qkv_buf", "_pk_ff_tile", "_pk_tmp_d", "_pk_big_buf"):
            if getattr(self, attr, None) is not None:
                setattr(self, attr, None)
                freed = True
        self._pk_scratch_cap = 0
        if freed and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def forward_turbo_padded(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """Zero-dependency pure-BF16 fused-QKV + cuDNN SM90 FlashAttention + fused addmm epilogue + shared scratch."""
        if self.training:
            raise RuntimeError("The inference-only T5 runner requires evaluation mode")
        c = self.config
        H = int(c.num_heads); D_KV = int(c.d_kv); Z = H * D_KV; D = int(c.d_model)
        x = self.encoder.embed_tokens(input_ids).contiguous()
        B, L, _ = x.shape
        M = B * L
        if M == 0:
            return SimpleNamespace(last_hidden_state=x)
        bias = self._bias(attention_mask, x.dtype)

        big_cols = max(3 * Z, int(c.d_ff))
        need_big = M * big_cols
        big_buf = getattr(self, "_pk_big_buf", None)
        if big_buf is None or big_buf.numel() < need_big or big_buf.device != x.device or big_buf.dtype != x.dtype:
            self._pk_big_buf = torch.empty(need_big, dtype=x.dtype, device=x.device)
        qkv = self._pk_big_buf[: M * 3 * Z].view(M, 3 * Z)
        h_ff = self._pk_big_buf[: M * int(c.d_ff)].view(M, int(c.d_ff))
        x_2d = x.view(M, D)

        for blk in self.encoder.block:
            att, ff = blk.layer
            v = att.layer_norm(x).view(M, D)
            torch.mm(v, blk._w_qkv_t, out=qkv)
            qv = qkv.view(B, L, 3, H, D_KV)
            h = F.scaled_dot_product_attention(
                qv[:, :, 0].transpose(1, 2),
                qv[:, :, 1].transpose(1, 2),
                qv[:, :, 2].transpose(1, 2),
                attn_mask=bias, dropout_p=0.0, scale=1.0, is_causal=False,
            ).transpose(1, 2).contiguous().view(M, Z)
            torch.addmm(x_2d, h, blk._o_wt, out=x_2d)
            v2 = ff.layer_norm(x).view(M, D)
            torch.mm(v2, blk._wi_wt, out=h_ff)
            F.relu_(h_ff)
            torch.addmm(x_2d, h_ff, blk._wo_wt, out=x_2d)
        return SimpleNamespace(last_hidden_state=self.encoder.final_layer_norm(x))

    def _toeplitz_rel_bias_1d(self, max_len: int, device: torch.device) -> torch.Tensor:
        cached = getattr(self, "_rel_bias_1d_cache", None)
        if cached is not None and cached[0] >= max_len and cached[1] == device:
            tbl, l_cached = cached[2], cached[0]
            if l_cached == max_len:
                return tbl
            diff = l_cached - max_len
            return tbl[:, diff : diff + 2 * max_len + 1].contiguous()
        c = self.config
        rel = torch.arange(-max_len, max_len + 1, device=device, dtype=torch.long)
        half = c.relative_attention_num_buckets // 2
        sign_offset = (rel > 0).long() * half
        dist = rel.abs()
        exact = half // 2
        far = exact + (
            torch.log(dist.clamp(min=1).float() / exact)
            / math.log(c.relative_attention_max_distance / exact)
            * (half - exact)
        ).long()
        b = sign_offset + torch.where(dist < exact, dist, torch.minimum(far, torch.full_like(far, half - 1)))
        emb = self.encoder.block[0].layer[0].SelfAttention.relative_attention_bias(b)
        tbl = emb.permute(1, 0).to(torch.float32).contiguous()
        self._rel_bias_1d_cache = (max_len, device, tbl)
        return tbl

    def packed_batches(self, windows):
        """Pack together only rows with identical numerical projection schedules.

        A full batch is constrained by both the window count and token budget.
        Select the device plan at this capacity for each length, independent of
        how many other inputs happen to be present. Equal plans may share an
        unpadded GEMM; the length sort remains stable inside each group.
        """
        from ._lt import projection_key
        weight = self.encoder.embed_tokens.weight
        keys, groups = {}, {}
        for w in windows:
            capacity = min(PACKED_TOKENS, (len(w[3]) + 2) * PACKED_ROWS)
            if capacity not in keys:
                keys[capacity] = projection_key(weight, self.config, capacity)
            groups.setdefault(keys[capacity], []).append(w)
        # The plan remains keyed to the full capacity. Dispatch smaller physical
        # slabs so the feed-forward activation has at most a square of its own
        # feature dimension in flight, without slicing any attention window.
        payload = min(PACKED_TOKENS, getattr(self.config, "d_ff", PACKED_TOKENS))
        for group in groups.values():
            batch, used = [], 0
            for w in group:
                tokens = len(w[3]) + 2
                if batch and (used + tokens > payload or len(batch) >= PACKED_ROWS):
                    yield batch
                    batch, used = [], 0
                batch.append(w)
                used += tokens
            if batch:
                yield batch

    def reserve_packed(self, tokens):
        # Allocate from the largest actual microbatch, not the ascending sequence of
        # smaller ones. Attention, QKV and FFN each live for one layer at most.
        weight = self.encoder.embed_tokens.weight
        cfg = self.config
        width = cfg.num_heads * cfg.d_kv
        # Q, K, V and the attention output overlap in time. The wide
        # feed-forward activation starts only after all four are dead.
        from ._lt import _ALIGNMENT
        align = _ALIGNMENT // weight.element_size()
        offset = (tokens * 3 * width + align - 1) // align * align
        words = max(offset + tokens * width, tokens * cfg.d_ff)
        slab = getattr(self, "_pk_big_buf", None)
        if (slab is None or slab.numel() < words or slab.device != weight.device
                or slab.dtype != weight.dtype):
            self._pk_big_buf = weight.new_empty(words)
        self._pk_attn_buf = self._pk_big_buf[offset:offset + tokens * width].view(tokens, width)

    def forward_packed(
        self,
        input_ids_packed: torch.Tensor,
        cu_seqlens_i32: torch.Tensor,
        seqlens_i32: torch.Tensor,
        max_seqlen: int,
        *,
        plan_capacity: int = PACKED_TOKENS,
    ) -> torch.Tensor:
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Packed T5 encoding requires evaluation mode without gradients")
        kern = _get_triton_varlen_kernel()
        c = self.config
        B = int(seqlens_i32.shape[0]); H = int(c.num_heads); D_KV = int(c.d_kv); Z = H * D_KV
        real_tokens = input_ids_packed.numel()
        if 0 < real_tokens < _RMS_MIN_ROWS:
            # Keep the native normalization reduction for tiny packed inputs.
            input_ids_packed = F.pad(input_ids_packed, (0, _RMS_MIN_ROWS - real_tokens))
        x = self.encoder.embed_tokens(input_ids_packed)
        N_tok = int(x.shape[0])
        if N_tok == 0 or B == 0:
            return x
        bias_1d = self._toeplitz_rel_bias_1d(int(max_seqlen), x.device)
        self.reserve_packed(N_tok)
        attn_out = self._pk_attn_buf[:N_tok]
        qkv = self._pk_big_buf[: N_tok * 3 * Z].view(N_tok, 3 * Z)
        h_ff = self._pk_big_buf[: N_tok * int(c.d_ff)].view(N_tok, int(c.d_ff))
        blk_m = blk_n = 64
        grid = ((int(max_seqlen) + blk_m - 1) // blk_m, B * H)
        from ._lt import packed_projections
        with packed_projections(x, c, plan_capacity) as (qkvp, op, wip, wop):
            for blk in self.encoder.block:
                att, ff = blk.layer
                v = att.layer_norm(x, packed=True)
                qkvp(v, blk._w_qkv_t, qkv)
                kern[grid](
                    qkv, bias_1d, cu_seqlens_i32, seqlens_i32, attn_out,
                    qkv.stride(0), attn_out.stride(0), bias_1d.stride(0), int(max_seqlen),
                    N_HEADS=H, D_KV=D_KV, BLOCK_M=blk_m, BLOCK_N=blk_n,
                    num_warps=4, num_stages=1,
                )
                # The previous feed-forward write also covered the padding.
                if real_tokens < N_tok:
                    attn_out[real_tokens:].zero_()
                # T5 rounds each projection to BF16 before adding the residual.
                # A nonzero beta in cuBLASLt may instead add it in FP32. Use
                # the dead normalized inputs as the two product destinations.
                op(attn_out, blk._o_wt, v)
                x.add_(v)
                del v
                v2 = ff.layer_norm(x, packed=True)
                wip(v2, blk._wi_wt, h_ff)
                wop(h_ff, blk._wo_wt, v2)
                x.add_(v2)
                del v2
        return self.encoder.final_layer_norm(x, packed=True)[:real_tokens]


def _relative_cache_path(dev, n_buckets: int, max_dist: int, eps: float):
    import hashlib
    from importlib.metadata import version as _pkg_ver
    from pathlib import Path as _Path
    try:
        tf_ver = _pkg_ver("transformers")
    except Exception:
        tf_ver = "unknown"
    cc = torch.cuda.get_device_capability(dev)
    dname = torch.cuda.get_device_name(dev)
    src_sha = hashlib.sha256(_Path(__file__).read_bytes()).hexdigest()[:16]
    esm_p = _Path(__file__).with_name("esm3di.py")
    esm_sha = hashlib.sha256(esm_p.read_bytes()).hexdigest()[:16] if esm_p.is_file() else "none"
    cu_ver = getattr(torch.version, "cuda", None) or "none"
    cudnn_ver = torch.backends.cudnn.version() if hasattr(torch.backends, "cudnn") else None
    key = f"{torch.__version__}|{cu_ver}|{cudnn_ver}|{tf_ver}|{dname}|{cc}|{n_buckets}|{max_dist}|{eps!r}|{src_sha}|{esm_sha}"
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
    cdir = _Path(os.environ.get("PARALLAX_CACHE_DIR", str(_Path.home() / ".cache" / "parallax"))) / "native"
    return cdir / f"rel_enc_twin_{h}.ok", key


def verify_relative_encoder_bitwise(
    device_str: str,
    n_buckets: int,
    max_dist: int,
    eps: float,
    force_recheck: bool = False,
) -> bool:
    """Load-time bitwise twin self-test against stock HF T5EncoderModel (fails closed)."""
    return verified_attention(device_str, n_buckets, max_dist, eps, force_recheck) is not None


def verified_attention(device_str, n_buckets, max_dist, eps, force_recheck=False):
    """Return the reference implementation actually checked on this installation."""
    if os.environ.get("PARALLAX_DISABLE_RELATIVE_ENCODER", "").strip().lower() in ("1", "true", "yes"):
        return None
    try:
        dev = torch.device(device_str)
        if not supported(dev, torch.bfloat16):
            return None
        cache_p, cache_key = _relative_cache_path(dev, n_buckets, max_dist, eps)
        if (not force_recheck) and cache_p.is_file():
            try:
                proof = cache_p.read_text().strip()
                for mode in ("eager", "sdpa"):
                    if proof == f"PASS:{mode}:{cache_key}":
                        return mode
            except OSError:
                pass
        from transformers import T5Config, T5EncoderModel
        tiny_raw = {
            "model_type": "t5",
            "vocab_size": 32,
            "d_model": 64,
            "d_kv": 16,
            "d_ff": 128,
            "num_layers": 2,
            "num_heads": 4,
            "relative_attention_num_buckets": int(n_buckets),
            "relative_attention_max_distance": int(max_dist),
            "dropout_rate": 0.0,
            "layer_norm_epsilon": float(eps),
            "dense_act_fn": "relu",
            "feed_forward_proj": "relu",
            "is_gated_act": False,
            "is_decoder": False,
            "is_encoder_decoder": False,
            "use_cache": False,
        }
        cfg = make_config(tiny_raw)
        if cfg is None:
            return None
        with torch.cuda.device(dev), torch.no_grad(), torch.random.fork_rng(devices=[dev]):
            torch.manual_seed(2026)
            ref = T5EncoderModel(T5Config(**tiny_raw)).to(device=dev, dtype=torch.bfloat16).eval()
            mode = ref.config._attn_implementation
            if mode not in ("eager", "sdpa"):
                return None
            cfg._attn_implementation = mode
            rel = RelativeEncoder(cfg).to(device=dev, dtype=torch.bfloat16).eval()
            rel.load_state_dict(ref.state_dict(), strict=True)
            ids_u = torch.randint(1, 30, (2, 34), device=dev, dtype=torch.long)
            am_u = torch.ones((2, 34), device=dev, dtype=torch.long)
            ids_p = torch.randint(1, 30, (2, 34), device=dev, dtype=torch.long)
            am_p = torch.ones((2, 34), device=dev, dtype=torch.long)
            am_p[0, 20:] = 0
            am_p[1, 29:] = 0
            work = rel._work([(2, 34, True), (2, 34, False)])
            if work is None:
                return None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                y_ref_u = ref(input_ids=ids_u, attention_mask=am_u).last_hidden_state
                y_rel_u = rel(ids_u, am_u, _workspace=(work, True)).last_hidden_state
                y_ref_p = ref(input_ids=ids_p, attention_mask=am_p).last_hidden_state
                y_rel_p = rel(ids_p, am_p, _workspace=(work, False)).last_hidden_state
            del work, ref, rel
            ok = bool(torch.equal(y_ref_u, y_rel_u) and torch.equal(y_ref_p, y_rel_p))
            if ok:
                try:
                    cache_p.parent.mkdir(parents=True, exist_ok=True)
                    tmp_p = cache_p.with_name(f".{cache_p.name}.{os.getpid()}.tmp")
                    tmp_p.write_text(f"PASS:{mode}:{cache_key}\n")
                    os.replace(tmp_p, cache_p)
                except OSError:
                    pass
            return mode if ok else None
    except Exception:
        return None
