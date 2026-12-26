"""Exact record reuse when refreshing a canonical index.

The packed encoder associates each sequence with a fixed projection plan.
The quantizers instead choose reductions according to the whole matrix
shape. Match sequences exactly and require either the same product shapes
or a rounding certificate for every part of that row. Other records retain
their position in the full products, even after compacting encoder input.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch

from ._canonical_index import _aa_bytes_from_str
from .quantize import PQ_K, PQ_TILE, RVQ_TILE, pq_m_for_dim


def globals_for(models, center):
    """Global products that do not depend on the first physical block."""
    d = getattr(models, "hidden_size", getattr(models.runner, "hidden_size", 1024))
    m = pq_m_for_dim(d)
    manifold = getattr(models, "fold_manifold", None)
    if center is None or len(center) != d:
        center = getattr(manifold, "mu_raw_np", None)
    if center is not None and len(center) != d:
        center = None
    book = getattr(manifold, "pq_centroids_univ", None)
    if book is not None and book.shape != (m, PQ_K, d // m):
        book = None
    return d, center, book


def _env_falsy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("", "0", "false", "off", "no")


def _fp32_precision_state():
    """Read PyTorch fp32/TF32 precision settings safely across PyTorch 2.x API versions."""
    global_fp32 = getattr(torch.backends, "fp32_precision", None)
    matmul_fp32 = getattr(torch.backends.cuda.matmul, "fp32_precision", None)
    cudnn_fp32 = getattr(torch.backends.cudnn, "fp32_precision", None)
    cudnn_conv_fp32 = getattr(getattr(torch.backends.cudnn, "conv", None), "fp32_precision", None)
    try:
        matmul_prec = torch.get_float32_matmul_precision()
    except RuntimeError:
        matmul_prec = None
    try:
        cuda_allow_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    except RuntimeError:
        cuda_allow_tf32 = None
    try:
        cudnn_allow_tf32 = bool(torch.backends.cudnn.allow_tf32)
    except RuntimeError:
        cudnn_allow_tf32 = None
    return (global_fp32, matmul_fp32, cudnn_fp32, cudnn_conv_fp32, matmul_prec, cuda_allow_tf32, cudnn_allow_tf32)


def _fp32_strict_ok(fp_state) -> bool:
    global_fp32, matmul_fp32, _cudnn_fp32, _cudnn_conv_fp32, matmul_prec, cuda_allow_tf32, _ = fp_state
    if matmul_fp32 in ("ieee", "tf32"):
        mm_strict = (matmul_fp32 == "ieee")
    elif global_fp32 in ("ieee", "tf32"):
        mm_strict = (global_fp32 == "ieee")
    else:
        mm_strict = (matmul_prec == "highest" and cuda_allow_tf32 is False)
    return mm_strict and _env_falsy("NVIDIA_TF32_OVERRIDE") and _env_falsy("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")


def recipe(models, chunk, digest, fixed, owned):
    """Identity for a complete block, plus whether individual rows may be borrowed.

    As in the index reader, a caller-provided model's identifier must change
    if the encoder changes. Only a known, internally loaded model can lend rows.
    """
    from . import _host_arrays, dp
    runner = getattr(models, "runner", None)
    if runner is None and hasattr(models, "acquire_runner"):
        try:
            runner = models.acquire_runner()
        except Exception:
            runner = None
    if runner is None:
        return None, False
    checkpoint = getattr(models, "_checkpoint_sha256", None)
    enc_path = getattr(runner, "active_encoder_path", None)
    packed = enc_path == "triton_varlen"
    code = ("engine", "quantize", "_index_reuse", "_certificate", "_lt", "tables", "_layers", "_host_arrays",
            "dp", "_canonical_index", "_relative", "esm3di")
    fp_state = _fp32_precision_state()
    try:
        binaries = (_host_arrays.lib, dp._CUDA_LIB)
        fields = (models.model_sha256, checkpoint, int(chunk), fixed, str(models.device),
                  type(runner).__module__, type(runner).__qualname__, packed,
                  tuple(digest(Path(__file__).with_name(name + ".py")) for name in code),
                  tuple(None if lib is None else digest(Path(lib._name)) for lib in binaries),
                  np.__version__, torch.__version__, str(torch.get_default_dtype()),
                  fp_state, torch.are_deterministic_algorithms_enabled())
        if checkpoint:
            config = models.model_dir / "t5_config.json"
            fields += (digest(models.model_dir / "config.json"),
                       digest(config) if config.is_file() else None, enc_path)
        if str(models.device).startswith("cuda"):
            if not torch.cuda.is_available() or not getattr(torch.version, "cuda", None):
                return None, False
            dev = torch.device(models.device)
            if torch.is_autocast_enabled() or torch.backends.cudnn.benchmark:
                return None, False
            fields += (torch.version.cuda, torch.cuda.get_device_capability(dev),
                       torch.cuda.get_device_name(dev), torch.cuda.get_device_properties(dev).multi_processor_count,
                       torch.backends.cudnn.version(),
                       torch.backends.cudnn.enabled, torch.backends.cudnn.deterministic,
                       os.environ.get("CUBLAS_WORKSPACE_CONFIG"), os.environ.get("NVIDIA_TF32_OVERRIDE"),
                       os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"))
        if packed:
            from triton.runtime.cache import triton_key
            from ._lt import _api, _workspace_limit_bytes
            fields += (triton_key(), _api().cublasLtGetVersion(), _workspace_limit_bytes(),
                       os.environ.get("TRITON_DEFAULT_FP_FUSION"), os.environ.get("PARALLAX_DISABLE_RMS1024"),
                       str(runner.model.backbone.encoder.embed_tokens.weight.dtype))
        h = hashlib.sha256(json.dumps(fields).encode())
        for a in (models.aa_bg, models.b62_probs, models.rvq_cb):
            h.update(str((a.shape, a.dtype)).encode())
            h.update(a.tobytes())
    except (ImportError, AttributeError, OSError, RuntimeError, AssertionError):
        # Missing compiler or runtime identity never prevents a normal fresh build.
        return None, False
    # A reduced-precision matrix product is not covered by a float32 bound.
    strict = _fp32_strict_ok(fp_state)
    return h.digest(), bool(checkpoint and packed and owned and all(fixed) and strict)


def marker(folder, key, digest, evidence=""):
    """Commit the block to its actual calibration, including after an interruption."""
    if key is None:
        return "ok\n"
    h = hashlib.sha256(key)
    for name in ("t_emb_mean.npy", "pq_centroids.npy"):
        h.update(digest(folder.parents[1] / name).encode())
    for name in ("block_meta.json", "names.txt", "t_offsets.npy", "t_aa.npy", "t_3di.npy",
                 "t_rvq.npy", "t_bias.npy", "t_pq.npy"):
        h.update(digest(folder / name).encode())
    h.update(evidence.encode())
    return h.hexdigest() + ":" + evidence + "\n"


def _geometry(offsets, chunk):
    """Pooled tile length and intersection with a partial residue tile, per record."""
    n = len(offsets) - 1
    for first in range(0, n, chunk):
        last = min(first + chunk, n)
        tail = (int(offsets[last]) - int(offsets[first])) % RVQ_TILE
        boundary = int(offsets[last]) - tail
        for i in range(first, last):
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            covered = max(0, hi - max(lo, boundary))
            width = min(PQ_TILE, n - i // PQ_TILE * PQ_TILE)
            yield i, lo, hi, (width, tail if covered else 0, covered)


def _runs(offsets, row, chunk):
    """Both inputs have the same primary sort key. Never trust it for equality."""
    def key(r):
        return hashlib.blake2b(row(*r[:3]), digest_size=8).digest()
    return itertools.groupby(_geometry(offsets, chunk), key)


class PreviousBlock:
    """Merge one block. Discard its read-only mappings before rewriting any file."""

    def __init__(self, folder, evidence):
        self.folder = folder
        self.stable = np.unpackbits(np.frombuffer(bytes.fromhex(evidence), np.uint8))

    def _load(self, name):
        return np.asarray(np.load(self.folder / (name + ".npy"), mmap_mode="r"))

    def agrees(self, records):
        # Old fingerprints use unescaped separators. Check actual boundaries too.
        old = memoryview(self._load("t_aa"))
        offsets = self._load("t_offsets")
        with (self.folder / "names.txt").open() as names:
            for i, (name, sequence) in enumerate(records):
                if (names.readline() != name + "\n"
                        or bytes(old[offsets[i]:offsets[i+1]]) != _aa_bytes_from_str(sequence)):
                    return False
            return not names.readline()

    def transfer(self, chunk, aa, offsets, letters, structure, residual):
        old = memoryview(self._load("t_aa"))
        prev = _runs(self._load("t_offsets"), lambda i, a, b: old[a:b], chunk)
        cur = _runs(offsets, lambda i, a, b: aa[i], chunk)
        labels, codes, pooled = (self._load(k) for k in ("t_3di", "t_rvq", "t_pq"))
        self.pooled = np.empty((len(aa), pooled.shape[1]), dtype=pooled.dtype)
        self.hit = np.zeros(len(aa), dtype=bool)
        self.proven = np.zeros_like(self.hit)
        before = next(prev, None)
        for key, records in cur:
            while before is not None and before[0] < key:
                before = next(prev, None)
            if before is None:
                break
            if before[0] != key:
                continue
            # Each equality class uses exact bytes. A proved code is valid
            # for any matrix height; otherwise retain the exact old geometry.
            matches = {}
            for j, p, q, shape in before[1]:
                certified = bool(self.stable.size and self.stable[j])
                matches[bytes(old[p:q]), None if certified else shape] = (p, q, j, certified)
            for i, a, b, shape in records:
                seq = aa[i].tobytes()
                found = matches.get((seq, None)) or matches.get((seq, shape))
                if found is not None:
                    p, q, j, self.proven[i] = found
                    structure[a:b] = labels[p:q]
                    residual[a:b] = codes[p:q]
                    self.pooled[i] = pooled[j]
                    self.hit[i] = True


def load_globals(root, model, block_limit, d, center, book):
    """Check both products against the fresh build, even before a whole-block skip."""
    header = root / "manifest.json"
    if not header.is_file():
        header = root / "blocks/b0000/block_meta.json"
    try:
        meta = json.loads(header.read_text())
        if (not isinstance(meta, dict) or meta.get("model_sha256") != model
                or meta.get("block_aa_limit") != block_limit):
            return None, None
        m = pq_m_for_dim(d)
        mu = np.load(root / "t_emb_mean.npy")
        pq = np.load(root / "pq_centroids.npy")
        for array, shape, fixed in ((mu, (d,), center), (pq, (m, PQ_K, d // m), book)):
            if (not isinstance(array, np.ndarray) or array.dtype != np.float32
                    or array.shape != shape or (fixed is not None and
                    array.tobytes() != np.asarray(fixed, dtype=np.float32).tobytes())):
                return None, None
        return mu, pq
    except (OSError, EOFError, ValueError):
        return None, None  # A torn output is not a reusable state.


def resume_block(folder, key, digest, records, fingerprint, *, lend):
    """Legacy indexes remain readable. An unbound marker requires a one-time rebuild."""
    if key is not None:
        try:
            saved = (folder / ".done").read_text()
            evidence = saved.rstrip().partition(":")[2]
            if saved == marker(folder, key, digest, evidence):
                meta = json.loads((folder / "block_meta.json").read_text())
                old = PreviousBlock(folder, evidence)
                if (meta["block_id"] == int(folder.name[1:]) and meta["fingerprint"] == fingerprint
                        and meta["n_targets"] == len(records) and old.agrees(records)):
                    return meta, None
                if lend:
                    return None, old
        except (OSError, ValueError, EOFError):
            pass
    return None, None
