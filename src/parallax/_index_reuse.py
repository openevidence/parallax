"""Exact record reuse when refreshing a canonical index.

The packed encoder and fixed-order codebook assignments both operate on
individual sequences. Authenticate each source, then match normalized
sequence bytes exactly. No row position, block length or matrix height
enters these assignments.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
from bisect import bisect_left, bisect_right
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ._canonical_index import _aa_bytes_from_str, _aa_digest_bytes
from .quantize import PQ_K, pq_m_for_dim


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
    code = ("engine", "quantize", "_index_reuse", "_assignment", "_lt", "tables", "_layers", "_host_arrays",
            "dp", "_canonical_index", "_relative", "esm3di")
    fp_state = _fp32_precision_state()
    try:
        binaries = (_host_arrays.lib, dp._CUDA_LIB)
        fields = (models.model_sha256, checkpoint, int(chunk), fixed, bool(owned), str(models.device),
                  type(runner).__module__, type(runner).__qualname__, packed,
                  tuple(digest(Path(__file__).with_name(name + ".py")) for name in code),
                  tuple(None if lib is None else digest(Path(lib._name)) for lib in binaries),
                  np.__version__, torch.__version__, str(torch.get_default_dtype()),
                  fp_state, torch.are_deterministic_algorithms_enabled())
        if checkpoint:
            config = models.model_dir / "t5_config.json"
            fields += (digest(models.model_dir / "config.json"),
                       digest(config) if config.is_file() else None, enc_path)
        cuda_assign = False
        if str(models.device).startswith("cuda"):
            if not torch.cuda.is_available() or not getattr(torch.version, "cuda", None):
                return None, False
            from .quantize import _cuda_assignment
            from ._checkpoint import compiler_key
            cuda_assign = _cuda_assignment() is not None
            dev = torch.device(models.device)
            if torch.is_autocast_enabled() or torch.backends.cudnn.benchmark:
                return None, False
            fields += (compiler_key() if _cuda_assignment() is not None else None,
                       torch.version.cuda, torch.cuda.get_device_capability(dev),
                       torch.cuda.get_device_name(dev), torch.cuda.get_device_properties(dev).multi_processor_count,
                       torch.backends.cudnn.version(),
                       torch.backends.cudnn.enabled, torch.backends.cudnn.deterministic,
                       os.environ.get("CUBLAS_WORKSPACE_CONFIG"), os.environ.get("NVIDIA_TF32_OVERRIDE"),
                       os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"))
        if packed:
            from ._lt import _api, _workspace_limit_bytes
            fields += (_api().cublasLtGetVersion(), _workspace_limit_bytes(),
                       os.environ.get("TRITON_DEFAULT_FP_FUSION"), os.environ.get("PARALLAX_DISABLE_RMS1024"),
                       str(runner.model.backbone.encoder.embed_tokens.weight.dtype))
        h = hashlib.sha256(json.dumps(fields).encode())
        for a in (models.aa_bg, models.b62_probs, models.rvq_cb):
            h.update(str((a.shape, a.dtype)).encode())
            h.update(a.tobytes())
    except (ImportError, AttributeError, OSError, RuntimeError, AssertionError):
        # Missing compiler or runtime identity never prevents a normal fresh build.
        return None, False
    # A reduced-precision encoder is outside the checked arithmetic contract.
    strict = _fp32_strict_ok(fp_state)
    return h.digest(), bool(checkpoint and packed and owned and all(fixed) and strict and cuda_assign)


def marker(folder, key, digest):
    """Commit the block to its actual calibration, including after an interruption."""
    if key is None:
        return "ok\n"
    h = hashlib.sha256(key)
    for name in ("t_emb_mean.npy", "pq_centroids.npy"):
        h.update(digest(folder.parents[1] / name).encode())
    for name in ("block_meta.json", "names.txt", "t_offsets.npy", "t_aa.npy", "t_3di.npy",
                 "t_rvq.npy", "t_bias.npy", "t_pq.npy"):
        h.update(digest(folder / name).encode())
    return h.hexdigest() + "\n"


def _key(row):
    return hashlib.blake2b(row, digest_size=8).digest()


class PreviousBlock:
    """An authenticated, canonical interval of the previous index."""

    def __init__(self, folder, metadata):
        self.folder = folder
        self.metadata = metadata
        self.saved = None
        offsets = self._load("t_offsets")
        aa = memoryview(self._load("t_aa"))
        self.first = _key(aa[:offsets[1]])
        self.last = _key(aa[offsets[-2]:])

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

    def retain(self, stack):
        # This block's number is about to be reused before all its records
        # have been consumed. Preserve only the five input columns, by rename.
        self.saved = TemporaryDirectory(dir=self.folder.parent, prefix=".previous-")
        target = Path(stack.enter_context(self.saved))
        (self.folder / ".done").unlink(missing_ok=True)
        for name in ("t_offsets.npy", "t_aa.npy", "t_3di.npy", "t_rvq.npy", "t_pq.npy"):
            (self.folder / name).rename(target / name)
        self.folder = target

    def copy_into(self, result, aa, offsets, structure, residual):
        old = memoryview(self._load("t_aa"))
        old_offsets = self._load("t_offsets")

        def old_row(i):
            return slice(old_offsets[i], old_offsets[i + 1])

        def old_key(i):
            return _key(old[old_row(i)])

        # Bound both walks by the overlap. Either file can be much larger.
        rows = range(len(old_offsets) - 1)
        first = bisect_left(rows, _key(aa[0]), key=old_key)
        stop = bisect_right(rows, _key(aa[-1]), lo=first, key=old_key)
        begin = bisect_left(aa, self.first, key=_key)
        end = bisect_right(aa, self.last, lo=begin, key=_key)
        prev = itertools.groupby(range(first, stop), old_key)
        cur = itertools.groupby(range(begin, end), lambda i: _key(aa[i]))
        labels, codes, pooled = (self._load(k) for k in ("t_3di", "t_rvq", "t_pq"))
        if result.pooled is None:
            result.pooled = np.empty((len(aa), pooled.shape[1]), dtype=pooled.dtype)
        before = next(prev, None)
        for key, records in cur:
            while before is not None and before[0] < key:
                before = next(prev, None)
            if before is None:
                break
            if before[0] != key:
                continue
            # Hashes order the walk, never establish identity. Repeated
            # records have the same row products, even across files.
            matches = {bytes(old[old_row(j)]): j for j in before[1]}
            for i in records:
                j = matches.get(aa[i].tobytes())
                if j is not None and not result.hit[i]:
                    src = old_row(j)
                    dst = slice(offsets[i], offsets[i + 1])
                    structure[dst] = labels[src]
                    residual[dst] = codes[src]
                    result.pooled[i] = pooled[j]
                    result.hit[i] = True
                    result.missing -= 1


class Transfer:
    def __init__(self, sources):
        self.sources = sources

    def transfer(self, aa, offsets, structure, residual):
        self.pooled = None
        self.missing = len(aa)
        self.hit = np.zeros(self.missing, dtype=bool)
        for source in self.sources:
            source.copy_into(self, aa, offsets, structure, residual)
            if not self.missing:
                break


def load_globals(root, model, block_limit, d, center, book):
    """Check both products against the fresh build, even before a whole-block skip."""
    header = root / "manifest.json"
    if not header.is_file():
        header = root / "blocks/b0000/block_meta.json"
    try:
        meta = json.loads(header.read_text())
        if not isinstance(meta, dict) or meta.get("model_sha256") != model:
            return None, None
        # Partitioning defines the calibration sample only for learned
        # products. Fixed products are compared byte-for-byte below.
        if (center is None or book is None) and meta.get("block_aa_limit") != block_limit:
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


def _verified(folder, key, digest):
    try:
        saved = (folder / ".done").read_text()
        if saved == marker(folder, key, digest):
            meta = json.loads((folder / "block_meta.json").read_text())
            if meta["block_id"] == int(folder.name[1:]) and meta["n_targets"] > 0:
                return PreviousBlock(folder, meta)
    except (OSError, ValueError, EOFError):
        pass
    return None


class History(ExitStack):
    """Sweep old intervals by content, not by physical block number.

    An interrupted update can leave a mixture of generations with gaps
    or overlaps. Each source is independently bound to its calibration.
    """

    def __init__(self, root, key, digest):
        super().__init__()
        self.blocks = {}
        if key is not None:
            for folder in root.glob("b[0-9]*"):
                old = _verified(folder, key, digest)
                if old is not None:
                    self.blocks[folder] = old
        self.pending = sorted(self.blocks.values(), key=lambda src: src.first, reverse=True)
        self.active = []

    def overlap(self, records, outgoing):
        low, high = (_aa_digest_bytes(records[i][1]) for i in (0, -1))
        while self.pending and self.pending[-1].first <= high:
            self.active.append(self.pending.pop())
        keep = []
        for src in self.active:
            if src.last >= low:
                keep.append(src)
            elif src.saved is not None:
                src.saved.cleanup()
        self.active = keep
        # A repeated key can straddle arbitrary many file boundaries.
        if outgoing is not None and outgoing.last >= high:
            outgoing.retain(self)
        return Transfer(keep) if keep else None


def resume_block(folder, history, records, fingerprint, *, lend):
    """Legacy indexes remain readable. An unbound marker requires a one-time rebuild."""
    old = history.blocks.get(folder)
    if old is not None:
        meta = old.metadata
        if (meta["fingerprint"] == fingerprint and meta["n_targets"] == len(records)
                and old.agrees(records)):
            return meta, None
    return None, history.overlap(records, old) if lend and records else None
