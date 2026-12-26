"""PARALLAX structural 3Di and evolutionary PSSM protein encoders (pure MIT license).

Supports both:
  - `ParallaxProstT5` (v0.11 default): 24-layer MIT ProstT5 encoder with native PyTorch SDPA
    bf16 acceleration, group-32 int8 weight-only compression (~1.22 GB offline tarball, 99.5% 3Di agreement vs fp16),
    masked ProstT5 2-layer CNN 3Di head, and masked multi-scale residual Conv1d PSSM head.
  - `ParallaxESM3Di` (legacy v0.8-v0.10): lightweight ESM-2 backbone with Conv1d 3Di and MLP PSSM heads.

Uses direct integer token indexing (zero tokenizer / sentencepiece runtime overhead), exact
`<eos>`/`<pad>` head masking (zero padding leakage in fp32; canonical content-sorted batching for exact input-order invariance), on-device contextual pooling, and deterministic
multi-worker CPU sharding bounded by `OMP_NUM_THREADS`.
"""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import _layers
from .tables import EXP_MAT3DI_NATS, PROF_3DI_SCALE

LN20 = math.log(20.0)

_DEFAULT_ESM2_35M_CFG = {
    "vocab_size": 33,
    "hidden_size": 480,
    "num_hidden_layers": 12,
    "num_attention_heads": 20,
    "intermediate_size": 1920,
    "position_embedding_type": "rotary",
    "pad_token_id": 1,
    "mask_token_id": 32,
    "token_dropout": True,
    "layer_norm_eps": 1e-05,
}


class MaskedProstT5CNN3DiHead(nn.Module):
    """MIT ProstT5 2-layer Conv2d 3Di head with exact <eos>/<pad> masking for batch invariance."""
    def __init__(self, d_in: int = 1024):
        super().__init__()
        self.classifier = nn.Sequential(
            _layers.Conv2d(d_in, 32, kernel_size=(7, 1), padding=(3, 0)),
            nn.ReLU(),
            nn.Dropout(0.0),
            _layers.Conv2d(32, 20, kernel_size=(7, 1), padding=(3, 0)),
        )

    def forward(self, h_res: torch.Tensor, res_mask: torch.Tensor) -> torch.Tensor:
        # h_res: (B, L, D), res_mask: (B, 1, L)
        x = h_res.to(dtype=torch.float32, copy=True).transpose(1, 2).unsqueeze(-1)
        m = res_mask.to(device=x.device, dtype=x.dtype).unsqueeze(-1)
        x.mul_(m)
        n_layers = len(self.classifier)
        for idx, mod in enumerate(self.classifier):
            x = mod(x)
            if idx + 1 < n_layers:
                x = x * m
        return x.squeeze(-1).transpose(1, 2)


class MaskedResConvPSSMHead(nn.Module):
    """Multi-scale dilated residual Conv1d evolutionary PSSM head with per-position LayerNorm & <eos>/<pad> masking."""
    def __init__(self, d_in: int = 1024, d_hid: int = 256):
        super().__init__()
        self.proj_in = _layers.Conv1d(d_in, d_hid, kernel_size=1)
        self.conv1 = _layers.Conv1d(d_hid, d_hid, kernel_size=7, padding=3, dilation=1)
        self.norm1 = _layers.LayerNorm(d_hid)
        self.conv2 = _layers.Conv1d(d_hid, d_hid, kernel_size=7, padding=6, dilation=2)
        self.norm2 = _layers.LayerNorm(d_hid)
        self.proj_out = _layers.Conv1d(d_hid, 20, kernel_size=1)

    def forward(self, h_res: torch.Tensor, res_mask: torch.Tensor) -> torch.Tensor:
        x = h_res.to(dtype=torch.float32, copy=True).transpose(1, 2)
        m = res_mask.to(device=x.device, dtype=x.dtype)
        x = self.proj_in(x.mul_(m)) * m
        r = F.gelu(self.norm1(self.conv1(x).transpose(1, 2)).transpose(1, 2)) * m
        x = (x + r) * m
        r = F.gelu(self.norm2(self.conv2(x).transpose(1, 2)).transpose(1, 2)) * m
        x = (x + r) * m
        return self.proj_out(x).transpose(1, 2)


class ParallaxProstT5(nn.Module):
    """MIT ProstT5 T5EncoderModel backbone with masked 3Di CNN and residual Conv1d PSSM heads."""
    def __init__(
        self,
        t5_config_dict: dict,
        head_pssm_type: str = "resconv256",
    ):
        super().__init__()
        cfg_d = dict(t5_config_dict)
        from transformers import T5Config, T5EncoderModel
        t5_cfg = T5Config(**cfg_d)
        # Prefer native PyTorch SDPA when supported by installed transformers
        try:
            t5_cfg._attn_implementation = "sdpa"
            self.backbone = T5EncoderModel(t5_cfg)
        except Exception:
            t5_cfg._attn_implementation = "eager"
            self.backbone = T5EncoderModel(t5_cfg)
        self._init_heads(int(t5_cfg.d_model), head_pssm_type)

    def _init_heads(self, d, head_pssm_type):
        self.hidden_size = d
        self.head_3di = MaskedProstT5CNN3DiHead(d)
        self.head_pssm_type = head_pssm_type
        if head_pssm_type == "resconv256":
            self.head_pssm = MaskedResConvPSSMHead(d, d_hid=256)
        else:
            self.head_pssm = nn.Sequential(
                _layers.Linear(d, d // 2),
                nn.GELU(),
                _layers.Linear(d // 2, 20),
            )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, need_pssm: bool = True, _workspace=None):
        kwargs = {} if _workspace is None else {"_workspace": _workspace}
        if getattr(self.backbone, "_turbo_padded_ready", False) and (not self.training) and input_ids.is_cuda:
            h = self.backbone.forward_turbo_padded(input_ids, attention_mask).last_hidden_state
        else:
            h = self.backbone(input_ids=input_ids, attention_mask=attention_mask, **kwargs).last_hidden_state
        h_res = h[:, 1:-1, :]
        # Right-padded layout is [<AA2fold>, L residues, </s>, <pad>...]; attention_mask[:, 2:]
        # is 1 on the L real residues and 0 on </s>/<pad>, eliminating <eos>/<pad> leakage into the Conv1d/Conv2d heads.
        res_mask = attention_mask[:, 2:].unsqueeze(1)
        l3 = self.head_3di(h_res, res_mask)
        if need_pssm:
            pssm = self.head_pssm(h_res, res_mask) if self.head_pssm_type == "resconv256" else self.head_pssm(h_res.float())
        else:
            pssm = None
        return pssm, l3, h_res

    def forward_heads_only(self, h_res: torch.Tensor, res_mask_2d: torch.Tensor, need_pssm: bool = True):
        res_mask = res_mask_2d.unsqueeze(1)
        l3 = self.head_3di(h_res, res_mask)
        if need_pssm:
            pssm = self.head_pssm(h_res, res_mask) if self.head_pssm_type == "resconv256" else self.head_pssm(h_res.float())
        else:
            pssm = None
        return pssm, l3


def _load_encoder(raw, head, device, dtype):
    if str(device).startswith("cuda"):
        from ._relative import RelativeEncoder, inference_config, supported, verified_attention
        if supported(device, dtype):
            parsed = inference_config(dict(raw), device)
            mode = None if parsed is None else verified_attention(
                str(device),
                parsed.relative_attention_num_buckets,
                parsed.relative_attention_max_distance,
                parsed.layer_norm_epsilon,
            )
            if mode is not None:
                parsed._attn_implementation = mode
                with torch.device("meta"):
                    model = ParallaxProstT5.__new__(ParallaxProstT5)
                    nn.Module.__init__(model)
                    model.backbone = RelativeEncoder(parsed)
                    model._init_heads(parsed.d_model, head)
                    return model
    with torch.device("meta"):
        return ParallaxProstT5(raw, head_pssm_type=head)


class ParallaxESM3Di(nn.Module):
    """Lightweight ESM-2 backbone with masked Conv1d 3Di and MLP PSSM heads (v0.8-v0.10 compatible)."""
    def __init__(
        self,
        repo_name: str,
        cache_dir: str | None = None,
        esm_config_dict: dict | None = None,
        from_pretrained_backbone: bool = False,
    ):
        super().__init__()
        self.repo_name = repo_name
        from transformers import AutoConfig, AutoModel, EsmConfig
        if from_pretrained_backbone:
            self.backbone = AutoModel.from_pretrained(repo_name, cache_dir=cache_dir, add_pooling_layer=False)
        else:
            if esm_config_dict is not None:
                bcfg = EsmConfig(**esm_config_dict)
            elif "esm2_t12_35M" in repo_name:
                bcfg = EsmConfig(**_DEFAULT_ESM2_35M_CFG)
            else:
                bcfg = AutoConfig.from_pretrained(repo_name, cache_dir=cache_dir)
            self.backbone = AutoModel.from_config(bcfg, add_pooling_layer=False)
        d = self.backbone.config.hidden_size
        self.hidden_size = d
        self.head_3di = nn.Sequential(
            nn.Conv1d(d, 64, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(64, 20, kernel_size=7, padding=3),
        )
        self.head_pssm = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 20),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, need_pssm: bool = True):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h_res = h[:, 1:-1, :]
        x = h_res.transpose(1, 2)
        if attention_mask is not None:
            res_mask = attention_mask[:, 2:].to(device=h_res.device, dtype=h_res.dtype).unsqueeze(1)
            x = x * res_mask
            n_layers = len(self.head_3di)
            for idx, mod in enumerate(self.head_3di):
                x = mod(x)
                if idx + 1 < n_layers:
                    x = x * res_mask.to(dtype=x.dtype)
        else:
            x = self.head_3di(x)
        l3 = x.transpose(1, 2)
        pssm = self.head_pssm(h_res) if need_pssm else None
        return pssm, l3, h_res


def _ordinary_group(k, value, scale, group):
    if (
        not isinstance(k, str)
        or not k.startswith("backbone.")
        or type(value) is not torch.Tensor
        or type(scale) is not torch.Tensor
        or value.device.type != "cpu"
        or scale.device.type != "cpu"
        or value.dtype != torch.int8
        or scale.dtype != torch.float16
        or value.layout != torch.strided
        or scale.layout != torch.strided
        or value.is_neg()
        or scale.is_neg()
        or scale.requires_grad
        or value.ndim != 2
        or not (0 < value.numel() <= (1 << 31) - 1)
    ):
        return False
    rows, inner = value.shape
    return (
        inner % group == 0
        and value.stride() == (inner, 1)
        and scale.shape == (rows, inner // group, 1)
        and scale.is_contiguous()
    )


def _packed_bytes(n, group):
    return n + (n & 1) + 2 * (n // group)


class _PackedStage:
    def __init__(self, dims, group, device, dtype):
        self.group = group
        self.device = device
        self.dtype = dtype
        self.storage = torch.empty(
            _packed_bytes(max(r * c for r, c in dims.values()), group),
            dtype=torch.int8,
            device=device,
        )
        self.dims = dims

    def decode(self, key, raw, scales):
        rows, cols = self.dims[key]
        n = rows * cols
        group = self.group
        w = self.storage[:n].view_as(raw)
        offset = n + (n & 1)
        s = self.storage.narrow(0, offset, 2 * (n // group)).view(torch.float16).view_as(scales)
        w.copy_(raw)
        s.copy_(scales)
        return (w.view(rows, cols // group, group).float() * s.float()).view_as(raw).to(self.dtype)


def _staging(weights, scales, group, device, dtype):
    if (
        not weights
        or group <= 0
        or device is None
        or not str(device).startswith("cuda")
        or not isinstance(weights, dict)
        or not isinstance(scales, dict)
        or dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return None
    if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return None
    dst = torch.device(device)
    if dst.index is not None and dst.index != torch.cuda.current_device():
        return None
    dims = {k: tuple(v.shape) for k, v in weights.items() if _ordinary_group(k, v, scales.get(k), group)}
    return _PackedStage(dims, group, device, dtype) if dims else None


def unpack_int8_checkpoint(raw_sd: dict, target_dtype: torch.dtype, device: str | torch.device | None = None) -> dict:
    """Dequantize an int8_group_v1 or int8_per_channel_v1 weight-only checkpoint directly on target device."""
    fmt = raw_sd.get("_format") if isinstance(raw_sd, dict) else None
    if fmt not in ("int8_per_channel_v1", "int8_group_v1"):
        return raw_sd
    weights = raw_sd["weights"]
    scales = raw_sd.get("scales", {})
    gs = int(raw_sd.get("group_size", 0)) if fmt == "int8_group_v1" else 0
    out = {}
    stage = _staging(weights, scales, gs, device, target_dtype)
    for k, v in weights.items():
        if stage is not None and k in stage.dims:
            out[k] = stage.decode(k, v, scales[k])
        elif k in scales:
            dt = target_dtype if k.startswith("backbone.") else torch.float32
            vd = v.to(device=device, dtype=torch.float32) if device is not None else v.float()
            sc = scales[k].to(device=device, dtype=torch.float32) if device is not None else scales[k].float()
            if gs > 0 and vd.ndim >= 2 and vd.shape[-1] % gs == 0 and sc.ndim == vd.ndim + 1:
                vg = vd.view(*vd.shape[:-1], vd.shape[-1] // gs, gs)
                out[k] = (vg * sc).view_as(vd).to(dt)
            else:
                out[k] = (vd * sc).to(dt)
        elif v.is_floating_point():
            dt = target_dtype if k.startswith("backbone.") else torch.float32
            out[k] = v.to(device=device, dtype=dt) if device is not None else v.to(dt)
        else:
            out[k] = v.to(device=device) if device is not None else v
    return out


class FastESM3DiRunner:
    def __init__(self, model_dir: str | Path, device: str = "auto", cache_dir: str | None = None):
        self.model_dir = Path(model_dir)
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self._is_cuda = str(self.device).startswith("cuda")
        self._amp_dtype = (torch.bfloat16 if (self._is_cuda and torch.cuda.is_bf16_supported()) else torch.float16) if self._is_cuda else torch.float32
        cfg = json.loads((self.model_dir / "config.json").read_text())
        self.cfg = cfg
        self.arch = cfg.get("arch", "esm2")
        self.aa_map = np.array(cfg["aa_map"], dtype=np.int64)
        self.cls_id = int(cfg["cls_id"])
        self.eos_id = int(cfg["eos_id"])
        self.pad_id = int(cfg["pad_id"])
        self.mask_id = int(cfg["mask_id"])

        compiler = None
        if (self.arch == "prostt5_enc" and self._is_cuda and self._amp_dtype == torch.bfloat16
                and not os.environ.get("PARALLAX_DISABLE_RELATIVE_ENCODER")
                and not os.environ.get("PARALLAX_DISABLE_VARLEN_TURBO")):
            from ._checkpoint import prefetch_compiler
            compiler = prefetch_compiler()
        hf_cache = cache_dir or os.environ.get("PARALLAX_HF_CACHE")
        try:
            raw_sd = torch.load(self.model_dir / "esm3di.pt", map_location="cpu", weights_only=True, mmap=True)
        except (TypeError, RuntimeError):
            raw_sd = torch.load(self.model_dir / "esm3di.pt", map_location="cpu", weights_only=True)
        target_dt = self._amp_dtype
        unpack_dev = self.device if (self.arch == "prostt5_enc" and self._is_cuda) else None
        sd = unpack_int8_checkpoint(raw_sd, target_dtype=target_dt, device=unpack_dev)
        del raw_sd

        if self.arch == "prostt5_enc":
            t5_cfg_p = self.model_dir / "t5_config.json"
            t5_cfg_d = json.loads(t5_cfg_p.read_text()) if t5_cfg_p.exists() else cfg["t5_config"]
            self.model = _load_encoder(t5_cfg_d, cfg.get("head_pssm_type", "resconv256"), self.device, self._amp_dtype)
        else:
            esm_cfg_p = self.model_dir / "esm_config.json"
            esm_cfg_d = json.loads(esm_cfg_p.read_text()) if esm_cfg_p.exists() else cfg.get("esm_config")
            self.model = ParallaxESM3Di(cfg["repo_name"], cache_dir=hf_cache, esm_config_dict=esm_cfg_d, from_pretrained_backbone=False)

        sd_clean = {k: v for k, v in sd.items() if not k.endswith("rotary_embeddings.inv_freq")}
        del sd
        missing, unexpected = self.model.load_state_dict(sd_clean, strict=False, assign=True)
        del sd_clean
        bad_missing = [k for k in missing if not k.endswith("rotary_embeddings.inv_freq")]
        if bad_missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch loading esm3di.pt: missing={bad_missing}, unexpected={unexpected}")
        if self.arch == "prostt5_enc" and self._is_cuda:
            self.model.backbone.to(device=self.device, dtype=self._amp_dtype)
            self.model.head_3di.to(device=self.device, dtype=torch.float32)
            self.model.head_pssm.to(device=self.device, dtype=torch.float32)
            self.model.eval()
            if hasattr(self.model.backbone, "prepare_turbo"):
                self.model.backbone.prepare_turbo(_compiler=compiler)
        else:
            self.model.to(self.device).eval()
        self.hidden_size = self.model.hidden_size

    @property
    def active_encoder_path(self) -> str:
        bb = getattr(self.model, "backbone", None)
        if self._is_cuda and self.arch == "prostt5_enc" and bb is not None:
            if getattr(bb, "_turbo_ready", False):
                return "triton_varlen"
            if getattr(bb, "_turbo_padded_ready", False):
                return "turbo_padded"
            if type(bb).__name__ == "RelativeEncoder":
                return "relative_bf16"
        return "hf_backbone"

    def _head_tiles(self, h_b, mask, max_win, need_pssm, pool, need_top2_conf, exp_m3di_t):
        """Fix numerical geometry through the final rounded profile.

        Different row counts can select different convolution algorithms,
        reduction trees and FP32 matrix kernels.  Use the existing packed-token
        budget even for the last partial tile. Only heads see this padding;
        transformer blocks still compute on real, distinct tokens only.
        """
        from ._relative import PACKED_ROWS, PACKED_TOKENS

        batch, length, _ = h_b.shape
        width = max(length, min(max_win, PACKED_TOKENS))
        rows = max(1, min(PACKED_ROWS, PACKED_TOKENS // width))
        top, confidences, profiles, scores, sums = [], [], [], [], []
        for start in range(0, batch, rows):
            sl = slice(start, start + rows)
            n = min(rows, batch - start)
            pad = (0, width - length, 0, rows - n)
            hidden = F.pad(h_b[sl], (0, 0, *pad))
            keep = F.pad(mask[sl], pad)
            pssm, pred = self.model.forward_heads_only(hidden, keep, need_pssm=need_pssm)
            with torch.amp.autocast("cuda", enabled=False):
                logits = pred.float()
                if need_top2_conf or exp_m3di_t is not None:
                    prob = F.softmax(logits, dim=-1)
                if need_top2_conf:
                    entropy = -(prob * torch.log(prob.clamp_min(1e-9))).sum(dim=-1)
                    confidences.append((1.0 - entropy / LN20).clamp(0.0, 1.0)[:n, :length])
                    labels = torch.topk(logits, k=2, dim=-1).indices
                else:
                    labels = logits.argmax(dim=-1)
                top.append(labels.to(torch.uint8)[:n, :length])
                if exp_m3di_t is not None:
                    profile = torch.log((prob @ exp_m3di_t).clamp_min(1e-6)) * PROF_3DI_SCALE
                    profiles.append(profile.round().clamp(-127.0, 127.0).to(torch.int8)[:n, :length])
                if pssm is not None:
                    scores.append(pssm[:n, :length].float())
                if pool is not None:
                    pm = F.pad(pool[sl], pad)
                    sums.append(hidden.to(dtype=torch.float32, copy=True).mul_(pm.unsqueeze(-1)).sum(dim=1)[:n])
        return tuple(torch.cat(parts) if parts else None
                     for parts in (top, confidences, profiles, scores, sums))

    @torch.no_grad()
    def _run_window_batches_varlen_turbo(self, batches, need_pssm: bool, need_pooled: bool, max_win: int, win_overlap: int, sub_spans=None, exp_m3di_t=None, need_top2_conf: bool = True):
        """Unpadded varlen ProstT5 batch execution via Triton T5-relative FlashAttention-2 + pinned-DMA async pipeline."""
        results = []
        batches = list(batches)
        if not batches:
            return results

        flat_wins = [w for b in batches for w in b]
        w_lens = np.array([len(w[3]) for w in flat_wins], dtype=np.int32)
        tot_tok = int(w_lens.sum()) + 2 * len(flat_wins)
        all_ids = np.empty(tot_tok, dtype=np.int64)
        aa_map = self.aa_map
        cls_id = self.cls_id
        eos_id = self.eos_id
        p_cur = 0
        packed = []
        for b in batches:
            # Only the encoder input may be shared. Every original span, confidence,
            # and mask still goes through its own reduction and output position.
            start = p_cur
            seen = {}
            src_offsets = []
            distinct = []
            lengths = []
            for _, _, _, seq, _ in b:
                tokens = aa_map[np.minimum(seq, 21)]
                key = tokens.tobytes()
                offset = seen.get(key)
                if offset is None:
                    offset = seen[key] = p_cur - start
                    distinct.append(offset)
                    lengths.append(len(seq) + 2)
                    all_ids[p_cur] = cls_id
                    all_ids[p_cur + 1 : p_cur + 1 + len(seq)] = tokens
                    all_ids[p_cur + 1 + len(seq)] = eos_id
                    p_cur += len(seq) + 2
                src_offsets.append(offset)
            packed.append((p_cur - start, np.asarray(distinct, dtype=np.int32),
                           np.asarray(lengths, dtype=np.int32), np.asarray(src_offsets, dtype=np.int32)))
        all_ids_pin = torch.from_numpy(all_ids[:p_cur]).pin_memory()
        self.model.backbone.reserve_packed(max(p[0] for p in packed))

        pending = None
        def _drain_pending(pend):
            b_p, ev_p, top2_c, cf_c, prof_c, ps_c, p_sum_c, p_cnt_c, sub_recs_p, sub_vals_c = pend
            if ev_p is not None:
                ev_p.synchronize()
            if need_top2_conf:
                top2_np = top2_c.numpy()
                t1_np, t2_np = top2_np[:, :, 0], top2_np[:, :, 1]
                cf_np = cf_c.numpy()
            else:
                t1_np = top2_c.numpy()
                t2_np = None; cf_np = None
            prof_np = prof_c.numpy() if prof_c is not None else None
            ps_np = ps_c.numpy() if ps_c is not None else None
            p_sum_np = p_sum_c.numpy() if p_sum_c is not None else None
            p_cnt_np = p_cnt_c.numpy() if p_cnt_c is not None else None
            # Accumulate each subspan in canonical source order below. Putting
            # the entire batch on its first row would make unrelated neighbors
            # decide the floating-point summation order across windows.
            sub_out = [None] * len(b_p)
            if sub_vals_c is not None:
                for (row, slot, cnt), vec in zip(sub_recs_p, sub_vals_c.numpy()):
                    if sub_out[row] is None:
                        sub_out[row] = []
                    sub_out[row].append((slot, cnt, vec.copy()))
            for bi, (seq_i, st, en, sub, L_full) in enumerate(b_p):
                L = en - st
                results.append((
                    seq_i, st, en, L_full,
                    t1_np[bi, :L].copy(), (t2_np[bi, :L].copy() if t2_np is not None else None), (cf_np[bi, :L].copy() if cf_np is not None else None),
                    ps_np[bi, :L].copy() if need_pssm else None,
                    p_sum_np[bi].copy() if need_pooled else None,
                    float(p_cnt_np[bi]) if need_pooled else 0.0,
                    sub_out[bi],
                    prof_np[bi, :L].copy() if prof_np is not None else None,
                ))

        def _to_cpu_async(t):
            if t is None:
                return None
            out_h = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
            out_h.copy_(t, non_blocking=True)
            return out_h

        w_offset = 0
        tok_offset = 0
        for b, (n_btok, starts, lens, inverse) in zip(batches, packed):
            B = len(b)
            b_wl = w_lens[w_offset : w_offset + B]
            max_wl = int(b_wl.max())
            max_tl = max_wl + 2
            ids_pk = all_ids_pin[tok_offset : tok_offset + n_btok].to(self.device, non_blocking=True)
            cu_t = torch.from_numpy(starts).to(self.device, non_blocking=True)
            sl_t = torch.from_numpy(lens).to(self.device, non_blocking=True)
            src_t = torch.from_numpy(inverse).to(self.device, non_blocking=True)
            wl_t = torch.from_numpy(b_wl).to(self.device, non_blocking=True)

            pool_np = np.zeros((B, max_wl), dtype=np.float32) if need_pooled else None
            valid_np = np.zeros((B, max_wl), dtype=np.float32) if sub_spans is not None else None
            if need_pooled or sub_spans is not None:
                for bi, (seq_i, st, en, sub, L_full) in enumerate(b):
                    L = en - st
                    if sub_spans is not None:
                        valid_np[bi, :L] = (sub < 20)
                    if need_pooled:
                        lo = 0 if (L_full <= max_win or st == 0) else (win_overlap // 2)
                        hi = L if (L_full <= max_win or en == L_full) else (L - win_overlap // 2)
                        ok = sub[lo:hi] < 20
                        pool_np[bi, lo:hi] = ok if ok.any() else 1.0

            with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=True):
                from ._relative import PACKED_ROWS, PACKED_TOKENS
                h_pk = self.model.backbone.forward_packed(
                    ids_pk, cu_t, sl_t, max_tl, plan_capacity=min(PACKED_TOKENS, max_tl * PACKED_ROWS),
                )
                row_ar = torch.arange(max_wl, device=self.device, dtype=torch.long)[None, :]
                res_mask_b = row_ar < wl_t[:, None]
                idx = torch.where(res_mask_b, src_t[:, None] + 1 + row_ar, 0)
                h_b = h_pk[idx].masked_fill_(~res_mask_b[..., None], 0)
                del h_pk
                pm_d = (torch.from_numpy(pool_np).to(self.device, non_blocking=True) if need_pooled else None)
                top2_g, cf_g, prof_g, ps_g, p_sum_g = self._head_tiles(
                    h_b, res_mask_b.to(torch.long), max_win, need_pssm, pm_d,
                    need_top2_conf, exp_m3di_t,
                )
            p_cnt_g = pm_d.sum(dim=1) if need_pooled else None
            sub_recs = None; sub_vals_c = None
            if sub_spans is not None:
                h_f = h_b.float()
                valid_t = torch.from_numpy(valid_np).to(self.device, non_blocking=True)
                sub_recs = []; sums = []
                for bi, (seq_i, st, en, sub, L_full) in enumerate(b):
                    L = en - st
                    l_cut = 0 if (L_full <= max_win or st == 0) else (win_overlap // 2)
                    r_cut = L if (L_full <= max_win or en == L_full) else (L - win_overlap // 2)
                    g0, g1 = st + l_cut, st + r_cut
                    for out_slot, sp_s, sp_e in sub_spans[seq_i]:
                        ov0 = max(g0, sp_s); ov1 = min(g1, sp_e)
                        if ov1 > ov0:
                            s0, s1 = ov0 - st, ov1 - st
                            ok_sum = float(valid_np[bi, s0:s1].sum())
                            seg = h_f[bi, s0:s1]
                            if ok_sum > 0.0:
                                seg = seg * valid_t[bi, s0:s1, None]
                            sums.append(seg.sum(dim=0))
                            sub_recs.append((bi, out_slot, ok_sum if ok_sum > 0.0 else float(s1 - s0)))
                if sums:
                    sub_vals_c = _to_cpu_async(torch.stack(sums))

            top2_c = _to_cpu_async(top2_g)
            cf_c = _to_cpu_async(cf_g)
            prof_c = _to_cpu_async(prof_g)
            ps_c = _to_cpu_async(ps_g)
            p_sum_c = _to_cpu_async(p_sum_g)
            p_cnt_c = _to_cpu_async(p_cnt_g)
            ev_cur = torch.cuda.Event()
            ev_cur.record()
            if pending is not None:
                _drain_pending(pending)
            pending = (b, ev_cur, top2_c, cf_c, prof_c, ps_c, p_sum_c, p_cnt_c, sub_recs, sub_vals_c)
            w_offset += B
            tok_offset += n_btok
        if pending is not None:
            _drain_pending(pending)
        return results

    @torch.no_grad()
    def _run_window_batches(self, batches, need_pssm: bool, need_pooled: bool, max_win: int, win_overlap: int, sub_spans=None, exp_m3di_t=None, need_top2_conf: bool = True):
        """Run a list of length-bucketed batches; pools hidden states ON-DEVICE to avoid copying L*d tensors."""
        if self._is_cuda and self.arch == "prostt5_enc" and getattr(self.model.backbone, "_turbo_ready", False):
            with torch.cuda.device(self.device):
                try:
                    return self._run_window_batches_varlen_turbo(
                        batches, need_pssm, need_pooled, max_win, win_overlap,
                        sub_spans=sub_spans, exp_m3di_t=exp_m3di_t, need_top2_conf=need_top2_conf,
                    )
                finally:
                    self.model.backbone.release_turbo_scratch()
        results = []
        dev_type = "cuda" if self._is_cuda else "cpu"
        batches = list(batches)

        def padded(b):
            length = max(len(x[3]) for x in b)
            return min(max_win, ((length + 31) // 32) * 32) if (self._is_cuda and self.arch == "prostt5_enc") else length

        work = None
        shapes = None
        if self._is_cuda and self.arch == "prostt5_enc":
            from ._relative import RelativeEncoder
            if isinstance(self.model.backbone, RelativeEncoder):
                shapes = [
                    (len(batch), pad + 2, all(len(row[3]) == pad for row in batch))
                    for batch in batches
                    for pad in [padded(batch)]
                ]
                work = self.model.backbone._work(shapes)
        pending = None
        def _drain_pending(pend):
            b_p, ev_p, top2_c, cf_c, prof_c, ps_c, p_sum_c, p_cnt_c, sub_recs_p, sub_vals_c = pend
            if ev_p is not None:
                ev_p.synchronize()
            if need_top2_conf:
                top2_np = top2_c.numpy()
                t1_np, t2_np = top2_np[:, :, 0], top2_np[:, :, 1]
                cf_np = cf_c.numpy()
            else:
                t1_np = top2_c.numpy()
                t2_np = None; cf_np = None
            prof_np = prof_c.numpy() if prof_c is not None else None
            ps_np = ps_c.numpy() if ps_c is not None else None
            p_sum_np = p_sum_c.numpy() if p_sum_c is not None else None
            p_cnt_np = p_cnt_c.numpy() if p_cnt_c is not None else None
            sub_out = None
            if sub_recs_p is not None:
                sub_out = [[] for _ in b_p]
                if sub_vals_c is not None:
                    vals_np = sub_vals_c.numpy()
                    for (bi_s, slot, cnt), vec in zip(sub_recs_p, vals_np):
                        sub_out[bi_s].append((slot, cnt, vec))
            for bi, (seq_i, st, en, sub, L_full) in enumerate(b_p):
                L = en - st
                results.append((
                    seq_i, st, en, L_full,
                    t1_np[bi, :L].copy(), (t2_np[bi, :L].copy() if t2_np is not None else None), (cf_np[bi, :L].copy() if cf_np is not None else None),
                    ps_np[bi, :L].copy() if need_pssm else None,
                    p_sum_np[bi].copy() if need_pooled else None,
                    float(p_cnt_np[bi]) if need_pooled else 0.0,
                    sub_out[bi] if sub_out is not None else None,
                    prof_np[bi, :L].copy() if prof_np is not None else None,
                ))

        for i, b in enumerate(batches):
            B = len(b)
            Lpad = padded(b)
            ids_np = np.full((B, Lpad + 2), self.pad_id, dtype=np.int64)
            am_np = np.zeros((B, Lpad + 2), dtype=np.int64)
            ids_np[:, 0] = self.cls_id
            pool_np = np.zeros((B, Lpad), dtype=np.float32) if need_pooled else None
            valid_np = np.zeros((B, Lpad), dtype=np.float32) if sub_spans is not None else None
            for bi, (seq_i, st, en, sub, L_full) in enumerate(b):
                L = len(sub)
                ids_np[bi, 1 : 1 + L] = self.aa_map[np.minimum(sub, 21)]
                ids_np[bi, 1 + L] = self.eos_id
                am_np[bi, : L + 2] = 1
                if sub_spans is not None:
                    valid_np[bi, :L] = (sub < 20)
                if need_pooled:
                    lo = 0 if (L_full <= max_win or st == 0) else (win_overlap // 2)
                    hi = L if (L_full <= max_win or en == L_full) else (L - win_overlap // 2)
                    ok = sub[lo:hi] < 20
                    pool_np[bi, lo:hi] = ok if ok.any() else 1.0
            ids_t = torch.from_numpy(ids_np).pin_memory().to(self.device, non_blocking=True) if self._is_cuda else torch.from_numpy(ids_np).to(self.device)
            am_t = torch.from_numpy(am_np).pin_memory().to(self.device, non_blocking=True) if self._is_cuda else torch.from_numpy(am_np).to(self.device)
            pool_mask = torch.from_numpy(pool_np) if need_pooled else None
            with torch.amp.autocast(dev_type, dtype=self._amp_dtype, enabled=self._is_cuda):
                kwargs = {} if work is None else {"_workspace": (work, shapes[i][2])}
                ps_b, l3_b, h_b = self.model(ids_t, am_t, need_pssm=need_pssm, **kwargs)
            l3_f = l3_b.float()
            if need_top2_conf:
                p3 = F.softmax(l3_f, dim=-1)
                ent = -(p3 * torch.log(p3.clamp_min(1e-9))).sum(dim=-1)
                cf_g = (1.0 - ent / LN20).clamp(0.0, 1.0)
                top2_g = torch.topk(l3_f, k=2, dim=-1).indices.to(torch.uint8)
            else:
                p3 = F.softmax(l3_f, dim=-1) if exp_m3di_t is not None else None
                cf_g = None
                top2_g = l3_f.argmax(dim=-1).to(torch.uint8)
            prof_g = (
                torch.round(torch.log((p3 @ exp_m3di_t).clamp_min(1e-6)) * PROF_3DI_SCALE)
                .clamp(-127.0, 127.0)
                .to(torch.int8)
                if exp_m3di_t is not None else None
            )
            ps_g = ps_b.float() if need_pssm else None
            if need_pooled:
                pm_d = pool_mask.to(self.device, non_blocking=True)
                p_sum_g = (h_b.float() * pm_d.unsqueeze(-1)).sum(dim=1)
                p_cnt_g = pm_d.sum(dim=1)
            else:
                p_sum_g = None; p_cnt_g = None
            sub_recs = None; sub_vals_c = None
            if sub_spans is not None:
                h_f = h_b.float()
                valid_t = torch.from_numpy(valid_np).to(self.device, non_blocking=True)
                sub_recs = []; sums = []
                for bi, (seq_i, st, en, sub, L_full) in enumerate(b):
                    L = en - st
                    l_cut = 0 if (L_full <= max_win or st == 0) else (win_overlap // 2)
                    r_cut = L if (L_full <= max_win or en == L_full) else (L - win_overlap // 2)
                    g0, g1 = st + l_cut, st + r_cut
                    for out_slot, sp_s, sp_e in sub_spans[seq_i]:
                        ov0 = max(g0, sp_s); ov1 = min(g1, sp_e)
                        if ov1 > ov0:
                            s0, s1 = ov0 - st, ov1 - st
                            ok_sum = float(valid_np[bi, s0:s1].sum())
                            seg = h_f[bi, s0:s1]
                            if ok_sum > 0.0:
                                seg = seg * valid_t[bi, s0:s1, None]
                            sums.append(seg.sum(dim=0))
                            sub_recs.append((bi, out_slot, ok_sum if ok_sum > 0.0 else float(s1 - s0)))
                if sums:
                    sub_vals_c = torch.stack(sums).to("cpu", non_blocking=True)
            # Single batched pinned-memory async DMA D2H overlapped with CPU unpack of previous batch!
            def _to_cpu_async(t):
                if t is None:
                    return None
                if self._is_cuda:
                    out_h = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
                    out_h.copy_(t, non_blocking=True)
                    return out_h
                return t.to("cpu")
            top2_c = _to_cpu_async(top2_g)
            cf_c = _to_cpu_async(cf_g)
            prof_c = _to_cpu_async(prof_g)
            ps_c = _to_cpu_async(ps_g)
            p_sum_c = _to_cpu_async(p_sum_g)
            p_cnt_c = _to_cpu_async(p_cnt_g)
            ev_cur = None
            if self._is_cuda:
                ev_cur = torch.cuda.Event()
                ev_cur.record()
            # Drain PREVIOUS batch on CPU while GPU runs CURRENT batch!
            if pending is not None:
                _drain_pending(pending)
            pending = (b, ev_cur, top2_c, cf_c, prof_c, ps_c, p_sum_c, p_cnt_c, sub_recs, sub_vals_c)
        if pending is not None:
            _drain_pending(pending)
        if work is not None:
            del work
        return results

    @torch.no_grad()
    def encode_aa_list(
        self,
        aa_arrays: list[np.ndarray],
        need_pssm: bool = False,
        need_pooled: bool = False,
        max_win: int = 384,
        win_overlap: int = 48,
        sub_spans: list[list[tuple[int, int, int]]] | None = None,
        n_sub_out: int = 0,
        need_3di_prof: bool = False,
        need_top2_conf: bool = True,
        single_seq_batches: bool = False,
    ):
        N = len(aa_arrays)
        s3di_top1 = [np.zeros(len(a), dtype=np.uint8) for a in aa_arrays]
        s3di_top2 = [np.zeros(len(a), dtype=np.uint8) for a in aa_arrays] if need_top2_conf else []
        conf = [np.zeros(len(a), dtype=np.float32) for a in aa_arrays] if need_top2_conf else []
        pssm_list = [np.zeros((len(a), 20), dtype=np.float32) for a in aa_arrays] if need_pssm else None
        want_prof = bool(need_3di_prof)
        prof_list = [np.zeros((len(a), 20), dtype=np.int8) for a in aa_arrays] if want_prof else None
        exp_m3di_t = torch.from_numpy(EXP_MAT3DI_NATS).to(self.device) if want_prof else None
        pooled_sum = np.zeros((N, self.hidden_size), dtype=np.float32) if need_pooled else None
        pooled_cnt = np.zeros(N, dtype=np.float32) if need_pooled else None

        windows = []
        stride = max_win - win_overlap
        for idx, arr in enumerate(aa_arrays):
            L = len(arr)
            if L == 0: continue
            if L <= max_win:
                windows.append((idx, 0, L, arr, L))
            else:
                for st in range(0, L, stride):
                    en = min(L, st + max_win)
                    windows.append((idx, st, en, arr[st:en], L))
                    if en == L: break
        if not windows:
            p_empty = np.zeros((N, self.hidden_size), dtype=np.float32) if need_pooled else None
            if sub_spans is not None and n_sub_out > 0:
                ret_p = (p_empty, np.zeros((n_sub_out, self.hidden_size), dtype=np.float32), np.zeros(n_sub_out, dtype=bool))
            else:
                ret_p = p_empty
            if want_prof:
                return s3di_top1, s3di_top2, conf, pssm_list, ret_p, prof_list
            return s3di_top1, s3di_top2, conf, pssm_list, ret_p

        windows.sort(key=lambda x: (len(x[3]), hashlib.blake2b(x[3].tobytes(), digest_size=8).digest()))
        use_varlen = self._is_cuda and self.arch == "prostt5_enc" and getattr(self.model.backbone, "_turbo_ready", False)
        if use_varlen:
            # Packed Triton path is bitwise batch-neighbor-invariant on CUDA, so
            # batched repair encoding matches single-sequence encoding identically.
            batches = list(self.model.backbone.packed_batches(windows))
        elif single_seq_batches:
            batches = [[w] for w in windows]
        else:
            is_turbo_pad = self._is_cuda and self.arch == "prostt5_enc" and getattr(self.model.backbone, "_turbo_padded_ready", False)
            max_tok = (32768 if is_turbo_pad else (16384 if self.arch == "prostt5_enc" else 48000)) if self._is_cuda else 4096
            max_bs = (128 if is_turbo_pad else (64 if self.arch == "prostt5_enc" else 256)) if self._is_cuda else 16
            batches, cur, max_l, min_l = [], [], 0, 0
            for w in windows:
                l = len(w[3]) + 2
                if cur and (max(max_l, l) * (len(cur) + 1) > max_tok or len(cur) >= max_bs or (is_turbo_pad and max(max_l, l) > int(min_l * 1.15) + 16)):
                    batches.append(cur); cur = [w]; max_l = l; min_l = l
                else:
                    if not cur: min_l = l
                    cur.append(w); max_l = max(max_l, l)
            if cur: batches.append(cur)

        n_cpus = os.cpu_count() or 1
        omp_env = os.environ.get("OMP_NUM_THREADS")
        if omp_env:
            try:
                omp_cap = int(omp_env)
                if omp_cap > 0:
                    n_cpus = min(n_cpus, omp_cap)
            except ValueError:
                pass
        if (not self._is_cuda) and len(batches) >= 4 and n_cpus >= 4:
            n_workers = min(len(batches), min(16, max(2, n_cpus // 2)))
            per_w_threads = max(1, n_cpus // n_workers)
            prev_threads = torch.get_num_threads()
            torch.set_num_threads(per_w_threads)
            shards = [batches[w::n_workers] for w in range(n_workers)]
            try:
                with ThreadPoolExecutor(max_workers=n_workers) as ex:
                    all_res = [
                        item
                        for sub_r in ex.map(lambda sh: self._run_window_batches(sh, need_pssm, need_pooled, max_win, win_overlap, sub_spans, exp_m3di_t, need_top2_conf=need_top2_conf), shards)
                        for item in sub_r
                    ]
            finally:
                torch.set_num_threads(prev_threads)
        else:
            all_res = self._run_window_batches(batches, need_pssm, need_pooled, max_win, win_overlap, sub_spans, exp_m3di_t, need_top2_conf=need_top2_conf)

        if (need_pooled or sub_spans is not None) and len(all_res) > 1:
            all_res.sort(key=lambda x: (x[0], x[1]))

        sub_sum = np.zeros((n_sub_out, self.hidden_size), dtype=np.float32) if (sub_spans is not None and n_sub_out > 0) else None
        sub_cnt = np.zeros(n_sub_out, dtype=np.float32) if (sub_spans is not None and n_sub_out > 0) else None
        for seq_i, st, en, L_full, t1, t2, cf, ps, p_sum, p_cnt, s_out, prf in all_res:
            L = en - st
            if L_full <= max_win:
                s3di_top1[seq_i][:] = t1
                if need_top2_conf:
                    s3di_top2[seq_i][:] = t2; conf[seq_i][:] = cf
                if need_pssm: pssm_list[seq_i][:] = ps
                if want_prof and prf is not None: prof_list[seq_i][:] = prf
            else:
                l_cut = 0 if st == 0 else (win_overlap // 2)
                r_cut = L if en == L_full else (L - win_overlap // 2)
                s3di_top1[seq_i][st + l_cut : st + r_cut] = t1[l_cut:r_cut]
                if need_top2_conf:
                    s3di_top2[seq_i][st + l_cut : st + r_cut] = t2[l_cut:r_cut]
                    conf[seq_i][st + l_cut : st + r_cut] = cf[l_cut:r_cut]
                if need_pssm: pssm_list[seq_i][st + l_cut : st + r_cut] = ps[l_cut:r_cut]
                if want_prof and prf is not None: prof_list[seq_i][st + l_cut : st + r_cut] = prf[l_cut:r_cut]
            if need_pooled and p_sum is not None:
                pooled_sum[seq_i] += p_sum; pooled_cnt[seq_i] += p_cnt
            if s_out is not None and sub_sum is not None:
                for out_slot, cnt_v, vec_v in s_out:
                    sub_sum[out_slot] += vec_v; sub_cnt[out_slot] += cnt_v

        pooled_out = None
        if need_pooled:
            pooled_out = pooled_sum / np.maximum(pooled_cnt[:, None], 1.0)
            pooled_out /= np.maximum(np.linalg.norm(pooled_out, axis=-1, keepdims=True), 1e-6)
        if sub_spans is not None and n_sub_out > 0:
            sub_pooled = sub_sum / np.maximum(sub_cnt[:, None], 1.0)
            sub_pooled /= np.maximum(np.linalg.norm(sub_pooled, axis=-1, keepdims=True), 1e-6)
            ret_p = (pooled_out, sub_pooled, sub_cnt > 0.0)
        else:
            ret_p = pooled_out
        if want_prof:
            return s3di_top1, s3di_top2, conf, pssm_list, ret_p, prof_list
        return s3di_top1, s3di_top2, conf, pssm_list, ret_p
