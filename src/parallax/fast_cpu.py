"""PARALLAX Fast CPU Mode (`--fast`): zero-neural-encoder, zero-torch sequence-only search & indexing.

- Imports strictly Python stdlib + numpy + ctypes (zero torch, transformers, or numba).
- Reuses `t_aa.npy` directly from any full ProstT5 `.pxdb` index with zero rebuild, or builds
  lightweight `aa_only` `.pxdb` indexes (~1.08 B/res, ~220 MB for Swiss-Prot in seconds).
- Portable native engine (sequence ABI v12; no external model weights).
  Sequence inputs nominate placements, never labels. A first alignment pass
  infers a search representative; every final trace uses the original letters.
- Bounded query chunks, overlapping DNA windows, and global target ranking
  across physical blocks. Amino-acid dependence uses the aligned locus only.
- Empirical E-values combine composition, reflected controls at that locus,
  and evidence from other targets. See calibrate_fast_b62 for the null fit.
"""
from __future__ import annotations

import ctypes
import gzip
import hashlib
import heapq
import json
import math
import mmap
import os
import secrets
import shutil
import struct
import sys
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Iterator, NamedTuple

import numpy as np

from ._canonical_index import iter_canonical_target_blocks_with_titles
from ._outfmt import (
    A3MStreamWriter,
    DEFAULT_OUTFMT_COLS,
    InputFormatError,
    SUPPORTED_OUTFMT_COLS,
    attach_alignment_fields,
    build_blastx_a3m_blocks,
    build_protein_a3m_block,
    dna_frame,
    format_hit_line,
    format_tblastn_frames,
    format_tblastx_frames,
    is_a3m_outfmt,
    iter_sequences_strict,
    iter_sequences_with_titles_strict,
    needs_alignment_cols,
    needs_title_cols,
    open_text_out as _outfmt_open_text_out,
    parse_outfmt as _outfmt_parse_outfmt,
    populate_union_qcovs,
    sanitize_tsv_text,
)
from .tables import AA_BG_PROBS, BLOSUM62_NATS, get_codon_table

SEQCPU_ABI_VERSION = 16
FAST_CAL_METHOD = "sequence_b62_joint_renewal"
FAST_GO = 11
FAST_GE = 1
FAST_FS = FAST_GO
FAST_STOP_PEN = -4
HALFBIT_TO_NAT = math.log(2.0) / 2.0
_AA_TO_R11_NP = np.array([6, 9, 3, 3, 1, 7, 10, 0, 2, 0, 0, 4, 8, 4, 2, 5, 5, 0, 1, 1], dtype=np.int32)


def _table_exp(x):
    """The tiny import-time tables use libm, not a CPU-dispatched vector exponential."""
    a = np.asarray(x, dtype=np.float64)
    return np.fromiter(map(math.exp, a.flat), dtype=np.float64, count=a.size).reshape(a.shape)


def _walk_step(mass, kernel):
    """One finite-support convolution, in a fixed order on every BLAS."""
    # NumPy's convolution may delegate each inner dot product to BLAS.
    # Both survival ratios and the renewal law need the identical sum.
    out = np.zeros(len(mass) + len(kernel) - 1, dtype=np.float64)
    for i, p in enumerate(kernel):
        out[i:i + len(mass)] += mass * p
    return out


def _ungapped_law():
    """Positive root, renewal constant, entropy and projection information.

    The integer score has unit span. At the positive root, the exponential
    tilt is another probability distribution; using that distribution for
    the left tail avoids ever exponentiating a large partial score.
    """
    pi = AA_BG_PROBS.astype(float)
    pi /= pi.sum()
    b = np.rint(BLOSUM62_NATS.astype(float) / HALFBIT_TO_NAT).astype(int)
    lo, hi = 0.0, 1.0
    p = pi[:, None] * pi[None, :]
    while True:
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            break
        if np.sum(p * _table_exp(mid * b)) > 1:
            hi = mid
        else:
            lo = mid
    alt = p * _table_exp(mid * b)
    H = float(mid * np.sum(b * alt))
    left = -int(b.min())
    pm = np.bincount((b + left).ravel(), weights=p.ravel())
    qm = np.bincount((b + left).ravel(), weights=alt.ravel())
    wp = wq = np.ones(1)
    total, steps = 0.0, 0
    while True:
        wp = _walk_step(wp, pm)
        wq = _walk_step(wq, qm)
        steps += 1
        tail = float(wp[steps * left :].sum() + wq[: steps * left].sum()) / steps
        if total + tail == total:
            break
        total += tail
    K = mid * math.exp(-2 * total) / (-H * math.expm1(-mid))
    same = _AA_TO_R11_NP[:, None] == _AA_TO_R11_NP[None, :]
    u, v = float(p[same].sum()), float(alt[same].sum())
    kl = v * math.log(v / u) + (1 - v) * math.log((1 - v) / (1 - u))
    # A 64-bit context has 16 reduced letters. Four exact positions
    # determine the key; the other twelve give Bernoulli R11 agreement.
    evidence = 4 * math.log(np.trace(alt) / np.trace(p)) + 12 * kl
    return mid, K, H, math.ceil(evidence / mid)


_UNGAPPED_LAMBDA, _UNGAPPED_K, _UNGAPPED_H, FAST_MIN_UNGAP = _ungapped_law()


def _derive_r11_zero_llr_seed_score() -> int:
    """Reference boundary for the retained ABI v7 weight-seven R11 export."""
    pi = AA_BG_PROBS.astype(float)
    pi /= pi.sum()
    b = np.rint(BLOSUM62_NATS.astype(float) / HALFBIT_TO_NAT)
    p = pi[:, None] * pi[None, :]
    same = _AA_TO_R11_NP[:, None] == _AA_TO_R11_NP[None, :]
    null = p[same].sum()
    alt = (p[same] * _table_exp(_UNGAPPED_LAMBDA * b[same])).sum()
    return math.ceil(7 * math.log(alt / null) / _UNGAPPED_LAMBDA)


# Complete Fano projective plane PG(2, q) over GF(q) (q = 2 -> 4-tuple exact keys + 12 R11 context nibbles in uint64):
_PROJECTIVE_ORDER_Q = 2
_PROJECTIVE_KEY_ARITY = _PROJECTIVE_ORDER_Q + 2
FAST_N_SHAPES = _PROJECTIVE_ORDER_Q * _PROJECTIVE_ORDER_Q + _PROJECTIVE_ORDER_Q + 1
# Exact lossless internal projective-seed drawdown bound (-b_min) * ((b + 1) - k):
FAST_XDROP = int(-np.min(np.rint(BLOSUM62_NATS.astype(float) / HALFBIT_TO_NAT))) * ((FAST_N_SHAPES + 1) - _PROJECTIVE_KEY_ARITY)
# Exact maximum affine gap length an unseeded flank (< FAST_MIN_UNGAP + FAST_XDROP) can bridge net-positively:
FAST_UNSEEDED_BAND = max(1, (int(FAST_MIN_UNGAP) + int(FAST_XDROP) - 1 - int(FAST_GO)) // int(FAST_GE))
# Retained solely for legacy explicit-band / two-hit ABI callers (unused by default search):
FAST_DIAG_WIN = 48
FAST_HALF_BAND = 48


def _envelope_band_geometry(
    pqp: np.ndarray, ptp: np.ndarray, dmin: np.ndarray, dmax: np.ndarray,
    ql_full: np.ndarray, tl_full: np.ndarray, q_stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recenter each nominated pair on the valid in-grid midpoint of its seed-diagonal envelope [dmin, dmax]."""
    d0 = np.minimum(dmin, dmax).astype(np.int64)
    d1 = np.maximum(dmin, dmax).astype(np.int64)
    span_d = d1 - d0
    d_mid = d0 + (span_d // 2)
    phase = pqp.astype(np.int64) % int(q_stride)
    pos_m = d_mid >= 0
    aq_pos = np.minimum(np.maximum(0, ql_full.astype(np.int64) - 1), phase)
    at_pos = np.minimum(np.maximum(0, tl_full.astype(np.int64) - 1), d_mid)
    aq_neg = np.minimum(np.maximum(0, ql_full.astype(np.int64) - 1), (-d_mid) * int(q_stride) + phase)
    at_neg = np.zeros_like(d_mid)
    single_m = span_d == 0
    aq_out = np.where(single_m, pqp.astype(np.int64), np.where(pos_m, aq_pos, aq_neg)).astype(np.int32)
    at_out = np.where(single_m, ptp.astype(np.int64), np.where(pos_m, at_pos, at_neg)).astype(np.int32)
    phase_pad = 1 if int(q_stride) == 3 else 0
    bands = (int(FAST_UNSEEDED_BAND) + ((span_d + 1) // 2) + phase_pad).astype(np.int32)
    return aq_out, at_out, bands

# Long-contig overlapping windowing & bounded streaming chunks (matches default engine.py)
FAST_WIN_NT = 12_000
FAST_STRIDE_NT = 9_000
FAST_DEFAULT_CHUNK_NT = 5_000_000
FAST_DEFAULT_CHUNK_AA = 1_666_666
_TRACE_FIELDS = 10  # int32 columns in the native alignment result

_DEFAULT_OUTFMT = list(DEFAULT_OUTFMT_COLS)
_VALID_OUTFMT_COLS = set(SUPPORTED_OUTFMT_COLS)

_RC_TRANS = bytes.maketrans(b"ACGTUacgtuNn", b"TGCAAtgcaaNn")
_BASE_LUT = np.full(256, 4, dtype=np.uint8)
_BASE_LUT[ord("A")] = _BASE_LUT[ord("a")] = 0
_BASE_LUT[ord("C")] = _BASE_LUT[ord("c")] = 1
_BASE_LUT[ord("G")] = _BASE_LUT[ord("g")] = 2
_BASE_LUT[ord("T")] = _BASE_LUT[ord("t")] = _BASE_LUT[ord("U")] = _BASE_LUT[ord("u")] = 3

# Exact PARALLAX alphabetical order: ACDEFGHIKLMNPQRSTVWY (0..19), '*' -> 20, X/other -> 21
_AA_ASCII_LUT = np.full(256, 21, dtype=np.uint8)
for _i, _ch in enumerate("ACDEFGHIKLMNPQRSTVWY"):
    _AA_ASCII_LUT[ord(_ch)] = _i
    _AA_ASCII_LUT[ord(_ch.lower())] = _i
_AA_ASCII_LUT[ord("*")] = 20

_SEQCPU_LIB = None
_HA_LIB = None


def _parse_outfmt(outfmt: str | list[str] | tuple[str, ...] | None) -> list[str]:
    return list(_outfmt_parse_outfmt(outfmt))


def _candidate_lib_paths(stem: str) -> list[Path]:
    from ._native_loader import _native_cache_dir
    here = Path(__file__).resolve().parent
    exts = (".dylib", ".so") if sys.platform == "darwin" else (".so",)
    out: list[Path] = []
    for ext in exts:
        out.append(here / f"{stem}{ext}")
        out.append(here / "_native" / f"{stem}{ext}")
    cache = _native_cache_dir(create=False)
    for ext in exts:
        out.append(cache / f"{stem}{ext}")
    return out


def set_fast_cpu_threads(threads: int | None) -> None:
    if threads is None or int(threads) <= 0:
        return
    lib = _load_seqcpu_lib()
    fn = getattr(lib, "fast_cpu_set_num_threads", None)
    if fn is not None:
        fn(int(threads))


def _load_seqcpu_lib():
    global _SEQCPU_LIB
    if _SEQCPU_LIB is not None:
        return _SEQCPU_LIB
    for p in _candidate_lib_paths("libparallax_seqcpu"):
        if not p.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(p))
        except OSError:
            continue
        abi_fn = getattr(lib, "parallax_seqcpu_abi_version", None)
        if abi_fn is None:
            continue
        abi_fn.argtypes = []
        abi_fn.restype = ctypes.c_int32
        if int(abi_fn()) != SEQCPU_ABI_VERSION:
            continue
        _P, _I, _L = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
        for fn in (lib.fast_cpu_log, lib.fast_cpu_exp, lib.fast_cpu_expm1):
            fn.argtypes = [_L, _P, _P]
            fn.restype = None
        lib.parallax_seqcpu_has_avx2.argtypes = []
        lib.parallax_seqcpu_has_avx2.restype = ctypes.c_int32
        lib.fast_cpu_prefilter_r11_w7.argtypes = [_L, _P, _P, _I, _L, _P, _P, _I, _I, _I, _I, _I, _P, _P, _P, _P, _P]
        lib.fast_cpu_prefilter_r11_w7.restype = None
        lib.fast_cpu_sw_b62_banded_batch.argtypes = [_L, _P, _P, _P, _P, _P, _P, _I, _P, _P, _I, _I, _I, _I, _I, _P]
        lib.fast_cpu_sw_b62_banded_batch.restype = None
        lib.fast_cpu_sw_b62_banded_traceback.argtypes = [_L, _P, _P, _P, _P, _P, _P, _I, _P, _P, _I, _I, _I, _I, _I, _P]
        lib.fast_cpu_sw_b62_banded_traceback.restype = None
        lib.fast_cpu_sw_b62_batch.argtypes = [_L, _P, _P, _P, _P, _P, _P, _I, _P, _P, _I, _I, _I, _I, _I, _I, _P]
        lib.fast_cpu_sw_b62_batch.restype = None
        lib.fast_cpu_sw_b62_batch_stop.argtypes = [_L, _P, _P, _P, _P, _P, _P, _I, _P, _P, _I, _I, _I, _I, _I, _I, _P, _P]
        lib.fast_cpu_sw_b62_batch_stop.restype = None
        _D = ctypes.c_double
        class _OptTailFn:
            def __init__(self, fn, n_opt: int):
                self._fn = fn
                self._n_full = len(fn.argtypes)
                self._n_base = self._n_full - n_opt
                self.argtypes = fn.argtypes
                self.restype = fn.restype
            def __call__(self, *args):
                if len(args) == self._n_base:
                    return self._fn(*args, *([None] * (self._n_full - self._n_base)))
                return self._fn(*args)

        lib.fast_cpu_local_alignment.argtypes = [
            _L, _P, _P, _P, _P, _P, _P, _I, _P, _P, _I, _I, _I, _I, _I, _P, _P, _P, _P, _P, _P, _P, _P,
        ]
        lib.fast_cpu_local_alignment.restype = None
        lib.fast_cpu_local_alignment = _OptTailFn(lib.fast_cpu_local_alignment, 1)
        lib.fast_cpu_local_alignment_mgf.argtypes = [
            _L, _P, _P, _P, _P, _P, _P, _I, _P, _P, _I, _I, _I, _I, _I, _P, _P, _P, _P, _P, _P, _P, _P,
            _P, _P, _P, _I, _D, _P,
        ]
        lib.fast_cpu_local_alignment_mgf.restype = None
        lib.fast_cpu_tie_codes.argtypes = [_L, _P, _P, _P]
        lib.fast_cpu_tie_codes.restype = None
        # This sorting accelerator adds no new arguments to ABI 11.
        if hasattr(lib, "fast_cpu_fingerprint_order"):
            lib.fast_cpu_fingerprint_order.argtypes = [_L, _P, _P]
            lib.fast_cpu_fingerprint_order.restype = None
        lib.fast_cpu_prefilter_evidence.argtypes = [
            _L, _P, _P, _I, _L, _P, _P, _I, _I, _I, _I, _I, _P, _P, _P, _D, _P, _D, _P, _P, _P, _P, _P,
            _D, _P, _L, _P, _P, _P, _P,
        ]
        lib.fast_cpu_prefilter_evidence.restype = _L
        lib.fast_cpu_prefilter_evidence = _OptTailFn(lib.fast_cpu_prefilter_evidence, 2)
        class _OptMergeFn:
            def __init__(self, fn):
                self._fn = fn; self.argtypes = fn.argtypes; self.restype = fn.restype
            def __call__(self, *args):
                if len(args) == 20:
                    return self._fn(*args, None, None, None, None, None, None, 1)
                if len(args) == 26:
                    return self._fn(*args, 1)
                return self._fn(*args)
        lib.fast_cpu_merge_anchors.argtypes = [_L, _I, _P] + [_P] * 23 + [_I]
        lib.fast_cpu_merge_anchors.restype = None
        lib.fast_cpu_merge_anchors = _OptMergeFn(lib.fast_cpu_merge_anchors)
        lib.fast_cpu_gather_targets.argtypes = [_L, _L, _P, _P, _P, _P, _P]
        lib.fast_cpu_gather_targets.restype = None
        lib.fast_cpu_projection_posterior.argtypes = [
            _L, _P, _P, _P, _P, _P, _P, _I, _P, _P, _I, _I, _I, _I, _I, _P, _P, _P, _P, _P,
        ]
        lib.fast_cpu_projection_posterior.restype = None
        lib.fast_cpu_projection_posterior = _OptTailFn(lib.fast_cpu_projection_posterior, 1)
        lib.fast_cpu_peer_delta.argtypes = [
            _L, _P, _P, _P, _P, _P, _P, _I, _P, _P, _I, _I, _I, _I, _I, _P, _P, _P,
            _P, _P, _P, _P, _P, _P,
        ]
        lib.fast_cpu_peer_delta.restype = None
        lib.fast_cpu_peer_delta = _OptTailFn(lib.fast_cpu_peer_delta, 1)
        lib.fast_cpu_interval_likelihood.argtypes = [
            _L, _P, _P, _P, _P, _P, _P, _I, _P, _L, _P, ctypes.c_double, _P, _P, _P,
        ]
        lib.fast_cpu_interval_likelihood.restype = None
        lib.fast_cpu_length_normalizer.argtypes = [_L, _P, _P, _L, _P, _P]
        lib.fast_cpu_length_normalizer.restype = None
        lib.fast_cpu_pair_area.argtypes = [_L, _P, _P, _P, _D, _D, _D, _D, _D, _P]
        lib.fast_cpu_pair_area.restype = None
        lib.fast_cpu_copy_groups.argtypes = [_L] + [_P] * 9
        lib.fast_cpu_copy_groups.restype = None
        lib.fast_cpu_rank_labels.argtypes = [_L] + [_P]*7 + [_L, _P]
        lib.fast_cpu_rank_labels.restype = _L
        lib.fast_cpu_format_hits.argtypes = [_L] + [_P]*8 + [_I, _P, _P]
        lib.fast_cpu_format_hits.restype = _L
        lib.fast_cpu_composition_keys.argtypes = [_L] + [_P] * 11
        lib.fast_cpu_composition_keys.restype = None
        lib.fast_cpu_sw_b62_reflected_stop.argtypes = lib.fast_cpu_sw_b62_batch_stop.argtypes
        lib.fast_cpu_sw_b62_reflected_stop.restype = None
        lib.fast_cpu_b62_mgf_two_sided.argtypes = [
            _L, _L, _L, _I, _P, _P, _P, _P, _P, _P, _P,
            _P, _P, _P, _P, _P, _P, _D, _D, _I, _P,
        ]
        lib.fast_cpu_b62_mgf_two_sided.restype = None
        lib.fast_cpu_set_force_scalar.argtypes = [_I]
        lib.fast_cpu_set_force_scalar.restype = None
        lib.fast_cpu_set_num_threads.argtypes = [ctypes.c_int32]
        lib.fast_cpu_set_num_threads.restype = None
        lib.fast_cpu_get_max_threads.argtypes = []
        lib.fast_cpu_get_max_threads.restype = ctypes.c_int32
        lib.fast_cpu_trace_banded_strings_one.argtypes = [
            _P, ctypes.c_int32, ctypes.c_int32, _P, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _P, _P, _P, _P, ctypes.c_int32,
        ]
        lib.fast_cpu_trace_banded_strings_one.restype = ctypes.c_int32
        lib.fast_cpu_sw_b62_masked_hsp_one.argtypes = [
            _P, ctypes.c_int32, ctypes.c_int32, _P, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, _P, _P, _P, _P,
            _P, _P, _P, _P, ctypes.c_int32,
            _P, _P, _P, ctypes.c_int32, _D, _P, _P,
        ]
        lib.fast_cpu_sw_b62_masked_hsp_one.restype = ctypes.c_int32
        lib.fast_cpu_sw_b62_masked_batch.argtypes = [
            ctypes.c_int64, _P, _P, _P, _P, ctypes.c_int32, _P, _P,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, _P, _P, _P,
        ]
        lib.fast_cpu_sw_b62_masked_batch.restype = None
        if hasattr(lib, "fast_cpu_translate_windows"):
            lib.fast_cpu_translate_windows.argtypes = [_L, _P, _P, _P, _P, _P]
            lib.fast_cpu_translate_windows.restype = None
        _SEQCPU_LIB = lib
        return lib
    raise RuntimeError(
        f"libparallax_seqcpu native library not found (ABI v{SEQCPU_ABI_VERSION}). "
        "Reinstall parallax-align or run `parallax build-native`."
    )


def _load_host_arrays_lib():
    """Direct ctypes load of libparallax_arrays (strictly zero torch/transformers/numba import)."""
    global _HA_LIB
    if _HA_LIB is not None:
        return _HA_LIB
    for p in _candidate_lib_paths("libparallax_arrays"):
        if not p.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(p))
        except OSError:
            continue
        if not hasattr(lib, "evo_mgf_two_sided_cpp"):
            continue
        _P, _I, _L, _D = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_double
        lib.evo_mgf_two_sided_cpp.argtypes = [
            _L, _L, _L, _I, _P, _P, _P, _P, _P, _P, _P,
            _P, _P, _P, _P, _P, _I, _P, _P, _P, _P, _D, _D, _I, _P,
        ]
        lib.evo_mgf_two_sided_cpp.restype = None
        _HA_LIB = lib
        return lib
    raise RuntimeError("libparallax_arrays native library not found.")


def _ptr(arr: np.ndarray | None) -> int:
    return int(arr.ctypes.data) if arr is not None and arr.size > 0 else 0


def _open_text_out(path: str | Path):
    return _outfmt_open_text_out(path)


def iter_sequences_with_titles_fast(path: str | Path) -> Iterator[tuple[str, str, str]]:
    yield from iter_sequences_with_titles_strict(path)


def iter_sequences_fast(path: str | Path) -> Iterator[tuple[str, str]]:
    yield from iter_sequences_strict(path)


# Bytes that the strict reader keeps unchanged wherever they stand in a sequence line.
_PLAIN_SEQUENCE = bytes(b for b in range(0x21, 0x7F) if b != ord(">"))


def _read_all_sequences(path: str | Path) -> list[tuple[str, str, str]]:
    """All records of a file. Ordinary FASTA is split in bulk; anything else goes through the strict reader."""
    try:
        if os.path.isfile(path):
            with open(path, "rb") as fh:
                zipped = fh.read(2) == b"\x1f\x8b"
                fh.seek(0)
                raw = gzip.GzipFile(fileobj=fh, mode="rb").read() if zipped else fh.read()
            if b"\r" in raw:
                raw = raw.replace(b"\r\n", b"\n")
            if raw[:1] == b">" and b"\r" not in raw:
                out = []
                for idx, rec in enumerate(raw[1:].split(b"\n>")):
                    head, _, body = rec.partition(b"\n")
                    seq = body.replace(b"\n", b"")
                    if seq and not seq.isalpha() and seq.translate(None, _PLAIN_SEQUENCE):
                        break
                    hdr = head.decode("utf-8").strip()
                    if hdr:
                        out.append((hdr.split()[0], seq.decode("ascii"), sanitize_tsv_text(hdr)))
                    else:
                        out.append((f"seq_{idx}", seq.decode("ascii"), f"seq_{idx}"))
                else:
                    return out
    except (OSError, EOFError, ValueError, zlib.error):
        pass
    return list(iter_sequences_with_titles_fast(path))


def _iter_query_chunks(
    path: str | Path, max_chars: int, slots: int = 0, translated: bool = False, records=None
) -> Iterator[list[tuple[str, str]]]:
    """Limit both input symbols and candidate slots with the same tile size.

    Short reads use few symbols but can each occupy a full nomination list.
    No list is truncated to meet the budget: a single large query (including
    all its windows) is indivisible. Repeated sequences share one search.
    """
    chunk: list[tuple[str, str]] = []
    seen: set[str] = set()
    symbols = nominated = 0
    limit = max(1, int(max_chars))
    for nm, seq in (iter_sequences_fast(path) if records is None else records):
        needed = slots
        if translated:
            extra = max(0, len(seq) - FAST_WIN_NT)
            windows = 1 + (extra + FAST_STRIDE_NT - 1) // FAST_STRIDE_NT
            needed *= 2 * windows
        if chunk and (symbols + len(seq) > limit or (seq not in seen and nominated + needed > limit)):
            yield chunk
            chunk = []
            seen.clear()
            symbols = nominated = 0
        chunk.append((nm, seq))
        symbols += len(seq)
        if seq not in seen:
            seen.add(seq)
            nominated += needed
    if chunk:
        yield chunk


def _dna_to_3frame_interleaved(seq_bytes: bytes, codon_lut: np.ndarray) -> np.ndarray:
    L = len(seq_bytes)
    if L < 3:
        return np.empty(0, dtype=np.uint8)
    b = _BASE_LUT[np.frombuffer(seq_bytes, dtype=np.uint8)]
    b0, b1, b2 = b[:-2], b[1:-1], b[2:]
    valid = (b0 < 4) & (b1 < 4) & (b2 < 4)
    idx = (b0.astype(np.int32) << 4) | (b1.astype(np.int32) << 2) | b2.astype(np.int32)
    out = np.full(L - 2, 21, dtype=np.uint8)
    out[valid] = codon_lut[idx[valid]]
    return out


def _protein_str_to_u8(seq: str) -> np.ndarray:
    return _AA_ASCII_LUT[np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)]


def _u8_to_protein_str(arr: np.ndarray) -> str:
    lut = np.frombuffer(b"ACDEFGHIKLMNPQRSTVWY*X", dtype=np.uint8)
    return lut[np.minimum(arr, 21)].tobytes().decode("ascii")


def makedb_aa_only(
    fasta_path: str | Path,
    out_dir: str | Path,
    block_aa_limit: int = 250_000_000,
    quiet: bool = False,
) -> dict:
    """Build a lightweight, target-order-invariant `aa_only` `.pxdb` index in pure CPU (~1.08 B/res)."""
    t0 = time.perf_counter()
    from itertools import accumulate

    out = Path(out_dir)
    if (out / "blocks").exists() and not (out / "manifest.json").is_file():
        raise ValueError(
            f"Directory {out} already contains a 'blocks/' entry without a PARALLAX manifest.json. "
            "Refusing to overwrite an unrelated directory; pass a dedicated index path."
        )
    has_existing_nonempty = False
    if (out / "manifest.json").is_file():
        old_man = json.loads((out / "manifest.json").read_text())
        has_existing_nonempty = int(old_man.get("total_targets", 0)) > 0

    table = _AA_ASCII_LUT.tobytes()
    out.mkdir(parents=True, exist_ok=True)
    tok = f"{os.getpid()}_{secrets.token_hex(6)}"
    stage = out / f".pxdb_stage_{tok}"
    stage.mkdir(exist_ok=False)
    old_blocks = out / f".blocks.old.{tok}"
    moved_old = False

    try:
        (stage / "blocks").mkdir(parents=True, exist_ok=True)
        total_targets = 0
        total_aa = 0
        n_blocks = 0

        for bid, blk_recs in iter_canonical_target_blocks_with_titles(
            fasta_path, int(block_aa_limit), iter_sequences_with_titles_fast
        ):
            if not blk_recs and n_blocks > 0:
                continue
            bdir = stage / "blocks" / f"b{bid:04d}"
            bdir.mkdir(parents=True, exist_ok=True)
            n_b = len(blk_recs)
            encoded = [r[1].encode("ascii", "replace").translate(table) for r in blk_recs]
            ends = accumulate((len(b) for b in encoded), initial=0)
            offsets = np.fromiter(ends, dtype=np.int64, count=n_b + 1)
            np.save(bdir / "t_offsets.npy", offsets)
            with (bdir / "t_aa.npy").open("wb", buffering=1 << 17) as fp:
                np.lib.format.write_array_header_1_0(fp, {
                    "descr": np.dtype(np.uint8).str, "fortran_order": False,
                    "shape": (int(offsets[-1]),),
                })
                fp.writelines(encoded)
            del encoded
            (bdir / "names.txt").write_text("\n".join(r[0] for r in blk_recs) + ("\n" if blk_recs else ""))
            (bdir / "titles.txt").write_text(
                "\n".join(sanitize_tsv_text(r[2]) for r in blk_recs) + ("\n" if blk_recs else "")
            )
            (bdir / "block_meta.json").write_text(json.dumps({
                "block_id": bid, "n_targets": n_b, "total_aa": int(offsets[-1]), "mode": "aa_only",
            }, indent=2) + "\n")
            (bdir / ".done").write_text("ok\n")
            total_targets += n_b
            total_aa += int(offsets[-1])
            n_blocks += 1

        if total_targets == 0:
            if has_existing_nonempty:
                raise ValueError(
                    f"Refusing to overwrite non-empty index {out} with empty input {fasta_path}. "
                    "Remove the existing directory explicitly if you intend to create an empty index."
                )
            if n_blocks == 0:
                bdir = stage / "blocks" / "b0000"
                bdir.mkdir(parents=True, exist_ok=True)
                np.save(bdir / "t_offsets.npy", np.zeros(1, dtype=np.int64))
                np.save(bdir / "t_aa.npy", np.empty(0, dtype=np.uint8))
                (bdir / "names.txt").write_text("")
                (bdir / "titles.txt").write_text("")
                (bdir / "block_meta.json").write_text(json.dumps({
                    "block_id": 0, "n_targets": 0, "total_aa": 0, "mode": "aa_only",
                }, indent=2) + "\n")
                (bdir / ".done").write_text("ok\n")
                n_blocks = 1

        manifest = {
            "format_version": 2, "format_schema": 2, "scoring_version": 11,
            "mode": "aa_only", "min_parallax_version": "0.13.0",
            "n_blocks": n_blocks, "total_targets": total_targets,
            "total_aa": total_aa, "block_aa_limit": int(block_aa_limit),
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

        # Swap ONLY index entries (`blocks/` then `manifest.json` last), leaving `out` and any bystander files untouched!
        live_blocks = out / "blocks"
        if live_blocks.exists():
            os.replace(live_blocks, old_blocks)
            moved_old = True
        os.replace(stage / "blocks", live_blocks)
        os.replace(stage / "manifest.json", out / "manifest.json")
        (out / "tblastx_frame_meta.json").unlink(missing_ok=True)
    except BaseException:
        if moved_old and old_blocks.exists():
            live_blocks = out / "blocks"
            if live_blocks.exists():
                shutil.rmtree(live_blocks, ignore_errors=True)
            os.replace(old_blocks, live_blocks)
        raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        shutil.rmtree(old_blocks, ignore_errors=True)
    dt = time.perf_counter() - t0
    if not quiet:
        print(f"[PARALLAX fast index] {total_targets:,d} targets ({total_aa:,d} AA) -> {n_blocks} block(s) in {dt:.2f}s", file=sys.stderr)
    return {"n_targets": total_targets, "total_aa": total_aa, "n_blocks": n_blocks, "wall_s": round(dt, 3)}


class FastAAIndex:
    """Zero-torch, zero-copy mmap reader for EITHER full ProstT5 `.pxdb` OR `aa_only` `.pxdb`."""
    def __init__(self, index_dir: str | Path):
        self.index_dir = Path(index_dir)
        mf_p = self.index_dir / "manifest.json"
        self.manifest = json.loads(mf_p.read_text()) if mf_p.exists() else {}
        self.mode = str(self.manifest.get("mode", "full"))
        self.total_targets = int(self.manifest.get("total_targets", 0))
        self.total_aa = int(self.manifest.get("total_aa", 0))
        self.block_dirs = sorted(p for p in (self.index_dir / "blocks").iterdir() if p.is_dir())
        if not self.block_dirs:
            raise FileNotFoundError(f"No blocks found in {self.index_dir}")
        if self.total_targets == 0:
            for bd in self.block_dirs:
                bm = json.loads((bd / "block_meta.json").read_text())
                self.total_targets += int(bm["n_targets"])
                self.total_aa += int(bm["total_aa"])


def _compute_b62_lam_ref() -> float:
    """Root for the shared MGF implementation's stored, rounded nat table."""
    bg = AA_BG_PROBS.astype(np.float64)
    M = BLOSUM62_NATS.astype(np.float64)
    p = bg[:, None] * bg[None, :]
    lo, hi = 0.0, 1.0
    while True:
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            return mid
        if float(np.sum(p * _table_exp(mid * M))) > 1:
            hi = mid
        else:
            lo = mid


_B62_LAM_REF = _compute_b62_lam_ref()
_LAM_GRID_EVO = np.linspace(0.08, 2.20, 44, dtype=np.float64)


def load_bundled_fast_cal() -> dict:
    p = Path(__file__).resolve().parent / "_data" / "alp_fast_b62.json"
    return json.loads(p.read_text())


def _unique_query_windows(
    pq: np.ndarray, po: np.ndarray, pl: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Structured 12-byte (int32, int32, int32) unique keys — zero overflow up to 2.1 Gb contigs."""
    P = len(pq)
    if P == 0:
        z = np.empty(0, dtype=np.int32)
        return z, z, z, np.empty(0, dtype=np.int64)
    triples = np.empty((P, 3), dtype=np.int32)
    triples[:, 0] = pq
    triples[:, 1] = po
    triples[:, 2] = pl
    view = np.ascontiguousarray(triples).view(np.dtype((np.void, 12))).ravel()
    uview, inv_q = np.unique(view, return_inverse=True)
    utriples = uview.view(np.int32).reshape(-1, 3)
    return (
        np.ascontiguousarray(utriples[:, 0], dtype=np.int32),
        np.ascontiguousarray(utriples[:, 1], dtype=np.int32),
        np.ascontiguousarray(utriples[:, 2], dtype=np.int32),
        np.ascontiguousarray(inv_q, dtype=np.int64),
    )


def _solve_b62_mgf_ratio_cpp(
    pq: np.ndarray, pt: np.ndarray, po: np.ndarray, pl: np.ndarray,
    q_offsets: np.ndarray, q_aa: np.ndarray,
    t_offsets: np.ndarray, t_aa: np.ndarray,
    is_protein: bool,
) -> np.ndarray:
    """Two-sided BLOSUM62 MGF root ratio via the same grid as the array engine."""
    lib = _load_seqcpu_lib()
    P = len(pq)
    if P == 0:
        return np.empty(0, dtype=np.float32)
    uq_idx, uq_off, uq_len = np.empty((3, P), dtype=np.int32)
    inv_q64, inv_t64, uniq_t64 = np.empty((3, P), dtype=np.int64)
    sizes = np.empty(2, dtype=np.int64)
    entries = tuple(np.ascontiguousarray(v, dtype=np.int32) for v in (pq, pt, po, pl))
    lib.fast_cpu_composition_keys(
        P, *map(_ptr, entries + (inv_q64, inv_t64, uq_idx, uq_off, uq_len, uniq_t64, sizes))
    )
    qo64 = np.ascontiguousarray(q_offsets, dtype=np.int64)
    to64 = np.ascontiguousarray(t_offsets, dtype=np.int64)
    qa8 = np.ascontiguousarray(q_aa, dtype=np.uint8)
    ta8 = np.ascontiguousarray(t_aa, dtype=np.uint8)
    b62_64 = np.ascontiguousarray(BLOSUM62_NATS, dtype=np.float64)
    bg64 = np.ascontiguousarray(AA_BG_PROBS, dtype=np.float64)
    out = np.empty(P, dtype=np.float32)

    lib.fast_cpu_b62_mgf_two_sided(
        P, *sizes, len(_LAM_GRID_EVO),
        _ptr(inv_q64), _ptr(inv_t64),
        _ptr(uq_idx), _ptr(uq_off), _ptr(uq_len), _ptr(qo64), _ptr(qa8),
        _ptr(uniq_t64), _ptr(to64), _ptr(ta8),
        _ptr(b62_64), _ptr(bg64), _ptr(_LAM_GRID_EVO),
        float(_B62_LAM_REF), 1.0, int(is_protein), _ptr(out),
    )
    return out


def _renewal_variance():
    pi = AA_BG_PROBS.astype(float)
    pi /= pi.sum()
    increments = np.rint(BLOSUM62_NATS.astype(float) / HALFBIT_TO_NAT) * _UNGAPPED_LAMBDA
    tilted = pi[:, None] * pi[None, :] * _table_exp(increments)
    return float(np.sum(tilted * (increments / _UNGAPPED_H - 1) ** 2))


_RENEWAL_VARIANCE = _renewal_variance()


def _smooth_eff_len_vec(L: np.ndarray, lh: np.ndarray) -> np.ndarray:
    """Exact Gaussian renewal expectation E[max(0, L - X)] (matches evalue.py:93), floored at 1.0."""
    sig = np.sqrt(np.maximum(1.0, lh))
    z = (L - lh) / sig
    tail = L / np.maximum(1e-12, L + lh)
    x = z * 0.7071067811865475
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    erf_x = np.sign(x) * (1.0 - poly * np.exp(-np.minimum(ax * ax, 700.0)))
    phi = 0.3989422804014327 * np.exp(-0.5 * np.minimum(z * z, 700.0))
    Phi = 0.5 * (1.0 + erf_x)
    val = np.where(z > 8.0, (L - lh) + tail, np.where(z < -8.0, tail, (L - lh) * Phi + sig * phi + tail))
    return np.where(lh <= 1e-6, np.maximum(1.0, L), np.maximum(1.0, val))


def _libm(op, x):
    """Use the same libm for full batches, remainders, and calibration."""
    a = np.ascontiguousarray(x, dtype=np.float64)
    out = np.empty_like(a)
    op(a.size, _ptr(a), _ptr(out))
    return out


def _log(x):
    return _libm(_load_seqcpu_lib().fast_cpu_log, x)


def _exp(x):
    return _libm(_load_seqcpu_lib().fast_cpu_exp, x)


def _expm1(x):
    return _libm(_load_seqcpu_lib().fast_cpu_expm1, x)


def _clamped_exp_ev(scale: np.ndarray, ex: np.ndarray) -> np.ndarray:
    """Float64 E-value underflowing to exact 0.0 for ex > 700 (matches evalue.py::clamped_exp_evalue)."""
    return np.where(ex > 700.0, 0.0, scale * _exp(-np.minimum(700.0, ex)))


def _pair_bonferroni_area_vec(
    q_aa_len: np.ndarray,
    t_aa_len: np.ndarray,
    db_aa: float,
    n_targets: int,
    K: float,
    h_ent: float,
    is_protein: bool,
) -> np.ndarray:
    """Effective number of starts under a common renewal excursion.

    Use one random consumed length in both factors, not independent edge
    corrections. Fluctuations of the tilted BLOSUM information walk have
    variance per unit span Var(lambda * score) / H². This is a diffusion
    approximation, not an exact gapped-alignment null.
    """
    m, n = np.broadcast_arrays(q_aa_len, t_aa_len)
    m = np.ascontiguousarray(np.maximum(m, 1.), dtype=np.float64)
    n = np.ascontiguousarray(np.maximum(n, 1.), dtype=np.float64)
    out = np.empty_like(m)
    if m.size:
        starts = np.r_[0, 1 + np.flatnonzero(np.diff(m.ravel())), m.size].astype(np.int64)
        trials = (1 if is_protein else 2) * n_targets
        _load_seqcpu_lib().fast_cpu_pair_area(
            len(starts) - 1, _ptr(starts), _ptr(m), _ptr(n),
            max(1., db_aa / n_targets), trials, K, h_ent, _RENEWAL_VARIANCE, _ptr(out),
        )
    return out


def _format_hit_row(cols: list[str], rec: dict) -> str:
    return format_hit_line(rec, tuple(cols)) + "\n"


def _window_spans(L: int, win: int, stride: int) -> list[tuple[int, int]]:
    if L <= win:
        return [(0, L)]
    spans: list[tuple[int, int]] = []
    pos = 0
    while pos < L:
        end = min(L, pos + win)
        spans.append((pos, end))
        if end >= L:
            break
        pos += stride
    return spans


class _Labels(NamedTuple):
    offsets: np.ndarray
    raw: np.ndarray

    def at(self, i):
        return self.raw[self.offsets[i] : self.offsets[i + 1] - 1].tobytes().decode()


class _TargetBlocks:
    """Read-only maps of every block. Pages leave the resident set once a scan or gather is done."""

    def __init__(self):
        self.parts = []
        self.names = []
        self.titles = []
        self.maps = []

    def _load_label_file(self, path: Path, n_expected: int):
        raw = path.read_bytes()
        text = raw.decode()
        if (text and not text.endswith("\n")) or any(
            c in text for c in "\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
        ):
            cuts, data = _label_buffer(text.splitlines())
        else:
            cuts = np.r_[0, np.flatnonzero(np.frombuffer(raw, np.uint8) == 10) + 1].astype(np.int64)
            data = np.memmap(path, np.uint8, "r") if raw else np.empty(0, np.uint8)
        if len(cuts) != n_expected + 1 or len(data) != cuts[-1]:
            return None, None
        return _Labels(cuts, np.asarray(data)), (data if isinstance(data, np.memmap) else None)

    def add(self, a, b, path):
        name = path / "names.txt"
        lbl, data_mm = self._load_label_file(name, b - a)
        if lbl is None:
            raise ValueError("Inconsistent sequence index")
        t_path = path / "titles.txt"
        tlbl, t_mm = (self._load_label_file(t_path, b - a) if t_path.is_file() else (None, None))
        if tlbl is None:
            tlbl = lbl
            t_mm = None
        off, aa = (np.load(path / f, mmap_mode="r") for f in ("t_offsets.npy", "t_aa.npy"))
        self.maps.append([m for m in (off, aa, data_mm, t_mm) if isinstance(m, np.memmap)])
        self.names.append(lbl)
        self.titles.append(tlbl)
        self.parts.append((a, b, off, aa))

    def drop(self, i):
        if hasattr(mmap, "MADV_DONTNEED"):
            for m in self.maps[i]:
                if len(m):
                    m._mmap.madvise(mmap.MADV_DONTNEED)

    def take(self, lib, rows, *, use_titles: bool = False):
        src_list = self.titles if use_titles else self.names
        if rows is None:
            return src_list[0]
        lengths = np.empty(len(rows), np.int64)
        for i, (a, b, _, _) in enumerate(self.parts):
            left, right = np.searchsorted(rows, [a, b])
            ids = rows[left:right] - a
            src = src_list[i].offsets
            lengths[left:right] = src[ids + 1] - src[ids]
        return _Labels(*self.read(lib, lengths, rows, labels=True, use_titles=use_titles))

    def __len__(self):
        return len(self.parts)

    def __getitem__(self, i):
        return self.parts[i]

    def read(self, lib, lengths, rows, labels=False, *, use_titles: bool = False):
        """Gather sorted, distinct row numbers, one resident block at a time."""
        rows = np.ascontiguousarray(rows, dtype=np.int32)
        off = np.r_[0, np.cumsum(lengths if labels else lengths[rows], dtype=np.int64)]
        aa = np.empty(off[-1], np.uint8)
        if not len(aa):
            return off, aa
        src_list = self.titles if use_titles else self.names
        for i, (a, b, src, seq) in enumerate(self.parts):
            left, right = np.searchsorted(rows, [a, b])
            if right > left:
                if labels:
                    src, seq = src_list[i]
                lib.fast_cpu_gather_targets(
                    right - left, a, _ptr(rows[left:]), _ptr(src), _ptr(seq), _ptr(off[left:]), _ptr(aa)
                )
                self.drop(i)
        return off, aa

    def gather(self, lib, lengths, targets):
        if len(self.parts) == 1:
            _, _, off, aa = self.parts[0]
            return targets, off, aa, None
        ids, inverse = np.unique(targets, return_inverse=True)
        off, aa = self.read(lib, lengths, ids)
        return inverse.astype(np.int32), off, aa, ids


def _resolve_ties(lib, blocks, code, lengths, order):
    """Compare bytes, never just hashes. Keep a whole collision group together."""
    same = code[order[1:]] == code[order[:-1]]
    if not same.any():
        return None, None
    copies = np.ones(len(order), np.int32)
    previous = np.empty(len(order), np.int32)
    starts = np.array([part[0] for part in blocks.parts], np.int32)
    for a, b, *_ in blocks.parts:
        previous[a:b] = np.arange(b - a, dtype=np.int32)
    # Include only non-singleton hash buckets. Limit the working set by
    # the number of residues gathered, rather than the global atlas size.
    # Preserve complete hash groups, but schedule their comparisons by first
    # physical occurrence. Hash order would fault unrelated pages of every
    # block for every tile. Within a tile restore global rank order before
    # comparing the actual bytes; a hash match is not proof of equality.
    ranked = np.flatnonzero(np.r_[False, same] | np.r_[same, False]).astype(np.int32)
    start = np.flatnonzero(np.r_[True, ~same[ranked[1:] - 1]])
    physical = order[ranked].astype(np.int32)
    visit = np.argsort(np.minimum.reduceat(physical, start))
    mass = np.cumsum(np.add.reduceat(lengths[physical], start)[visit], dtype=np.int64)
    sizes = np.diff(np.r_[start, len(ranked)])[visit]
    begin = ranked[start[visit]]
    del ranked, physical, start, visit, same
    first = 0
    while first < len(mass):
        high = (mass[first - 1] if first else 0) + FAST_DEFAULT_CHUNK_NT
        last = max(first + 1, int(np.searchsorted(mass, high, side="right")))
        widths = sizes[first:last]
        offsets = np.cumsum(widths)
        ranks = np.repeat(begin[first:last] - (offsets - widths), widths) + np.arange(offsets[-1])
        ranks.sort()
        ids = np.sort(order[ranks].astype(np.int32))
        # IDs are in file order. Stable sorting here (only the non-singleton
        # codes) restores global stable order even for identical labels.
        local = np.argsort(code[ids], kind="stable").astype(np.int64, copy=False)
        offsets, payload = blocks.read(lib, lengths, ids)
        addresses = payload.ctypes.data + offsets[:-1].astype(np.uintp)
        owner = np.searchsorted(starts, ids, side="right") - 1
        base = np.searchsorted(ids, starts)[owner].astype(np.int32)
        count, prev = np.ones(len(ids), np.int32), np.empty(len(ids), np.int32)
        args = (code[ids], addresses, lengths[ids], local, count, *blocks.take(lib, ids), base, prev)
        lib.fast_cpu_copy_groups(len(ids), *map(_ptr, args))
        copies[ranks] = count
        previous[ids] = ids[prev + base] - starts[owner]
        order[ranks] = ids[local]
        first = last
    return copies, previous


def _catalog(idx, lib):
    if hasattr(idx, '_catalog'):
        return idx._catalog
    size = idx.total_targets
    code = np.empty(size, np.uint64)
    lengths = np.empty(size, np.int64)
    blocks = _TargetBlocks()
    first = 0
    for bd in idx.block_dirs:
        off = np.load(bd / 't_offsets.npy', mmap_mode='r')
        aa = np.load(bd / 't_aa.npy', mmap_mode='r')
        last = first + off.size - 1
        if (
            off.dtype != np.int64
            or aa.dtype != np.uint8
            or off.ndim != 1
            or aa.ndim != 1
            or not off.flags.c_contiguous
            or not aa.flags.c_contiguous
            or last > size
            or not len(off)
            or off[0] != 0
            or off[-1] != len(aa)
        ):
            raise ValueError('Inconsistent sequence index')
        lengths[first:last] = np.diff(off)
        if np.any(lengths[first:last] < 0) or np.any(lengths[first:last] > np.iinfo(np.int32).max):
            raise ValueError('Invalid target lengths in sequence index')
        lib.fast_cpu_tie_codes(last - first, _ptr(off), _ptr(aa), _ptr(code[first:last]))
        del aa, off
        blocks.add(first, last, bd)
        blocks.drop(len(blocks) - 1)
        first = last
    if first != size:
        raise ValueError('Sequence index target count does not match manifest')
    order_codes = getattr(lib, "fast_cpu_fingerprint_order", None)
    if order_codes is None:
        order = np.argsort(code, kind="stable").astype(np.int64, copy=False)
    else:
        order = np.empty(size, np.int64)
        order_codes(size, _ptr(code), _ptr(order))
    idx._copies, idx._previous = _resolve_ties(lib, blocks, code, lengths, order)
    tie = np.empty(size, np.uint32)
    tie[order] = np.arange(size, dtype=np.uint32)
    del order, code

    # Make the mean of the peer length evidence exactly one over the same
    # physical targets, independently of query chunking and database blocks.
    # A dense histogram costs less than another copy of the lengths when
    # its entire support fits in that same storage. Both are exact counts.
    if size and lengths.max() < size:
        hist = np.bincount(lengths)
        values = np.flatnonzero(hist).astype(np.int64, copy=False)
        counts = hist[values].astype(np.int64, copy=False)
    else:
        values, counts = np.unique(lengths, return_counts=True)
    scale = np.empty(len(values), np.float64)
    lib.fast_cpu_length_normalizer(len(values), _ptr(values), _ptr(counts), len(values), _ptr(values), _ptr(scale))
    idx._catalog = lengths, blocks, blocks.names, tie, values, counts, scale
    return idx._catalog


class _DenseBatch(Exception):
    """A request to replay a smaller group of independent queries."""


def _candidate_rows(
    idx: FastAAIndex,
    lib,
    qo,
    qa,
    stride,
    n_shapes,
    min_ungap,
    xdrop,
    pref_k,
    strand_to_q,
    q_lens,
    survival,
    subject_lengths=None,
    panel_k=None,
    row_budget=None,
):
    """One global top list per strand across arbitrary physical database blocks.

    Rank on the sequence before the identifier, and keep all blocks on the same
    opportunity scale. If the library is split, gather *only* selected sequences
    for the later joint statistics; never concatenate the whole database.
    """
    ns = len(qo) - 1
    if not ns or pref_k <= 0 or not len(qa):
        return None
    size = idx.total_targets
    if (
        size > np.iinfo(np.int32).max
        or len(qa) > np.iinfo(np.uint32).max
        or int(np.max(np.diff(qo))) > np.iinfo(np.int32).max
    ):
        raise OverflowError("Sequence search row or chunk exceeds the native address range")
    if not size:
        return None
    pref_k = min(size, int(pref_k))
    capacity = int(row_budget or FAST_DEFAULT_CHUNK_NT)
    lengths, blocks, _, tie, values, multiplicity, _ = _catalog(idx, lib)
    # A placement with this minimum score is observed at one coordinate
    # on a Poisson number of targets. Count the distinct coordinate once.
    penalty = 0.0
    if subject_lengths is None and min_ungap > 0:
        factor = _UNGAPPED_K * (1 if stride == 1 else 2)
        x = factor * size * math.exp(-_UNGAPPED_LAMBDA * min_ungap)
        penalty = math.log(x / -math.expm1(-x)) if x > 0 else 0.0
        span = _UNGAPPED_LAMBDA * min_ungap / _UNGAPPED_H
        if idx.total_aa:
            minimum = math.log(factor * idx.total_aa / span) / _UNGAPPED_LAMBDA
            min_ungap = max(min_ungap, math.ceil(minimum))

    # A score s spans about lambda*s/H residues under the tilted walk.
    # Keep every hit for which a whole such region of the query expects
    # fewer than one accidental excursion. This is independent of the
    # number of rows requested for display. The panel also supplies weak
    # anchors for the posterior, not necessarily output hits.
    floor = None
    if subject_lengths is None and idx.total_aa:
        rate = _UNGAPPED_LAMBDA
        y = _UNGAPPED_K * (1 if stride == 1 else 2) * idx.total_aa
        cut = max(int(min_ungap), math.ceil(1 / rate))
        while True:
            new = math.floor(math.log(y * cut * rate / _UNGAPPED_H) / rate) + 1
            if new <= cut:
                break
            cut = new
        per_query = np.floor(_log(y * np.maximum(1., q_lens)) / rate) + 1
        floor = np.minimum(per_query[strand_to_q], cut).astype(np.int32)
    boundary = _ptr(floor) if floor is not None else None
    if panel_k is None:
        panel_k = np.full(ns, pref_k, dtype=np.int32)
    reserve = _ptr(panel_k) if floor is not None else None

    # rem[l] = sum_t max(0, length_t - l + 1). A placement at one
    # projection is covered by l - last_offset subwindows of a segment of
    # length l. Place segments uniformly over all admissible intervals.
    win_cap_aa = max(8, (FAST_WIN_NT + stride - 1) // stride)
    raw_max_aa = max(8, (int(np.max(np.diff(qo))) + stride - 1) // stride)
    maximum = max(win_cap_aa, raw_max_aa) if subject_lengths is not None else raw_max_aa
    if subject_lengths is None:
        sizes = np.bincount(np.minimum(values, maximum + 1), weights=multiplicity, minlength=maximum + 2)
        residues = np.dot(values, multiplicity)
    else:
        lens = np.minimum(subject_lengths, win_cap_aa)
        sizes = np.bincount(np.minimum(lens, maximum + 1), minlength=maximum + 2)
        residues = np.sum(lens)
    eligible = np.cumsum(sizes[::-1], dtype=np.float64)[::-1].copy()
    rem = np.zeros(maximum + 1, np.float64)
    rem[1] = residues
    rem[2:] = rem[1] - np.cumsum(eligible[1:maximum])
    lam_u = _UNGAPPED_LAMBDA

    def storage(capacity):
        return (
            np.empty(capacity, np.int32),
            np.empty(capacity, np.int16),
            np.empty(capacity, np.int32),
            np.empty(capacity, np.int32),
            np.empty(ns, np.int32),
            np.empty(capacity, np.int32),
            np.empty(capacity, np.int32),
        )

    def merge(x, y):
        if x is None:
            return y
        if y is None:
            return x
        dst = storage(len(x[0]) + len(y[0]))
        lib.fast_cpu_merge_anchors(
            ns, pref_k, _ptr(tie),
            *map(_ptr, x[:5] + y[:5] + dst[:5]),
            boundary, reserve,
            *map(_ptr, x[5:] + y[5:] + dst[5:]),
            int(stride),
        )
        n = int(dst[4].sum())
        if row_budget is not None and n > capacity:
            raise _DenseBatch
        return (*(u[:n] for u in dst[:4]), dst[4], dst[5][:n], dst[6][:n])

    def scan(letters, assoc, first, stop):
        rows = None
        for block, (a, b, off, aa) in enumerate(blocks):
            k = min(pref_k, b - a)
            if not k:
                continue
            # An input can match a whole family, regardless of the panel
            # size. Split only between queries. Grow for an indivisible
            # query, including all of its windows on both strands.
            slots = min(ns * (b - a), capacity)
            while True:
                row = storage(slots)
                n = lib.fast_cpu_prefilter_evidence(
                    ns, _ptr(qo), _ptr(letters), stride, b - a, _ptr(off), _ptr(aa),
                    first, stop, int(min_ungap), int(xdrop), k, _ptr(tie[a:b]),
                    _ptr(rem), _ptr(eligible), lam_u, _ptr(assoc) if assoc is not None else None,
                    survival, *map(_ptr, row[:5]), penalty, boundary, slots, reserve,
                    _ptr(idx._previous[a:b]) if idx._previous is not None else None,
                    _ptr(row[5]), _ptr(row[6]),
                )
                if 0 <= n <= slots:
                    break
                if row_budget is not None:
                    raise _DenseBatch
                slots = min(ns * (b - a), max(n, 2 * slots))
            blocks.drop(block)
            if n:
                row[0][:n] += a
                rows = merge(rows, (*(u[:n] for u in row[:4]), row[4], row[5][:n], row[6][:n]))
        return rows

    # The first line is observed directly. Infer a search representative
    # from its occupied columns; the other lines need not spend work on
    # mutually exclusive readings already explained by those observations.
    observed = scan(qa, None, 0, 1)

    def reconstruct():
        # In a swapped search the right-hand rows are independent user
        # queries, not an evolutionary panel, and cannot inform one another.
        if observed is None or subject_lengths is not None:
            return qa, None
        pt, sc, x, y, counts, dm0, dm1 = observed
        pq = np.repeat(np.arange(ns, dtype=np.int32), counts)
        first_obs = np.repeat(np.cumsum(counts, dtype=np.int64) - counts, counts)
        in_obs_panel = np.arange(len(pt), dtype=np.int64) - first_obs < panel_k[pq]
        group = strand_to_q[pq]
        exposure = _UNGAPPED_K * q_lens[group] * float(idx.total_aa) * (1 if stride == 1 else 2)
        eta = lam_u * sc - _log(exposure)
        sel = np.flatnonzero(in_obs_panel & (eta > 0))
        if not len(sel):
            return qa, None
        # At most one observation per source per query, even for opposite
        # orientations and overlaps. The native profile also collapses exact
        # sequence duplicates. Weights represent excess over the unit null.
        # Nominations are already unique per strand and target. Only
        # multiple strands of one input can nominate the same molecule twice.
        if not np.all(strand_to_q[:-1] < strand_to_q[1:]):
            pos = sel[np.lexsort((-eta[sel], pt[sel], group[sel]))]
            first = np.r_[True, (np.diff(pt[pos]) != 0) | (np.diff(group[pos]) != 0)]
            sel = np.sort(pos[first])
        starts = np.r_[0, np.cumsum(np.bincount(pq[sel], minlength=ns), dtype=np.int64)]
        t, off, aa, _ = blocks.gather(lib, lengths, pt[sel])
        ql_s = (qo[pq[sel] + 1] - qo[pq[sel]]).astype(np.int32)
        tl_s = (off[t + 1] - off[t]).astype(np.int32)
        qp, tp, b_sel = _envelope_band_geometry(x[sel], y[sel], dm0[sel], dm1[sel], ql_s, tl_s, stride)
        wt = -_expm1(-eta[sel])
        proposed, evidence = qa.copy(), np.zeros(len(qa), np.float64)
        mat = _ancestry_model()
        lib.fast_cpu_projection_posterior(
            ns,
            _ptr(starts),
            _ptr(t),
            _ptr(qp),
            _ptr(tp),
            _ptr(qo),
            _ptr(qa),
            stride,
            _ptr(off),
            _ptr(aa),
            FAST_UNSEEDED_BAND,
            FAST_GO,
            FAST_GE,
            FAST_FS,
            FAST_STOP_PEN,
            _ptr(mat),
            _ptr(wt),
            _ptr(proposed),
            _ptr(evidence),
            _ptr(b_sel),
        )
        return proposed, evidence

    letters, assoc = reconstruct()
    return merge(observed, scan(letters, assoc, -1 if subject_lengths is not None else 1, int(n_shapes)))


@lru_cache(maxsize=1)
def _ancestry_model() -> np.ndarray:
    """Reversible half-step odds of the BLOSUM pair model.

    Compute this small, fixed root once. Do not let a BLAS or LAPACK
    dispatch decision reorder the sums that determine near-tied hits.
    """

    def product(a, b):
        c = np.zeros((len(a), b.shape[1]))
        for j, row in enumerate(b):
            c += a[:, j : j + 1] * row
        return c

    pi = AA_BG_PROBS.astype(np.float64)
    pi /= math.fsum(pi)
    n = len(pi)
    tol = np.finfo(float).eps * n
    v = np.sqrt(np.outer(pi, pi))
    b = np.rint(BLOSUM62_NATS.astype(np.float64) / HALFBIT_TO_NAT)
    rate = float(_B62_LAM_REF * HALFBIT_TO_NAT)
    m = np.array([math.exp(rate * x) for x in b.ravel()]).reshape(n, n)
    # Symmetric scaling to stationary amino-acid frequencies.
    while True:
        d = product(m, pi[:, None]).ravel()
        if np.max(np.abs(d - 1)) <= tol:
            break
        m /= np.sqrt(np.outer(d, d))

    # H = diag(sqrt(pi)) M diag(sqrt(pi)) is a symmetric positive
    # contraction, so the coupled Newton-Schulz iteration converges from
    # Y=H, Z=I to sqrt(H), invsqrt(H). Stop at rounding accuracy.
    eye = np.eye(n)
    y, z = m * v, eye
    for _ in range(128):
        residual = eye - product(z, y)
        err = np.max(np.sum(np.abs(residual), axis=1))
        if err <= tol:
            break
        update = eye + residual / 2
        next_y, next_z = product(y, update), product(update, z)
        if not np.isfinite(err) or (np.array_equal(next_y, y) and np.array_equal(next_z, z)):
            raise ArithmeticError("Invalid ancestral kernel")
        y, z = next_y, next_z
    else:
        raise ArithmeticError("Ancestral kernel did not converge")
    root = (y + y.T) / (2 * v)
    error = np.max(np.abs(product(root * pi, root) - m))
    if not np.all(root > 0) or not error <= tol * np.max(m):
        raise ArithmeticError("Invalid ancestral transition")
    log_root = [math.log(x) for x in root.ravel()]
    matrix = np.r_[root.ravel(), log_root, m.ravel(), [math.log(x) for x in pi]]
    matrix.setflags(write=False)
    return matrix


def _reflected_scores(lib, q, t, a, b, qo, qa, stride, to, ta, stop):
    """Mixture of reflected controls at one physical interval, in nats."""
    orientations = 2 if stride == 3 else 1
    scores = np.empty((orientations, len(q)), np.float32)
    lib.fast_cpu_sw_b62_reflected_stop(
        len(q),
        _ptr(q),
        _ptr(t),
        _ptr(a),
        _ptr(b),
        _ptr(qo),
        _ptr(qa),
        stride,
        _ptr(to),
        _ptr(ta),
        1,
        FAST_GO,
        FAST_GE,
        FAST_FS,
        FAST_STOP_PEN,
        0,
        _ptr(stop),
        _ptr(scores),
    )
    r = scores[0].astype(np.float64)
    if orientations == 2:
        other = scores[1].astype(np.float64)
        r = (np.logaddexp(_B62_LAM_REF * r, _B62_LAM_REF * other) - math.log(2.0)) / _B62_LAM_REF
    return r


@lru_cache(maxsize=1)
def _terminal_law():
    """Clipped residues before the best local endpoint, versus the null.

    A clipped side never crosses zero when extended from its best endpoint.
    Form its survival ratio under the tilted and null BLOSUM walks. Both
    walks use the same half-bit lattice as the aligned sequence.
    """
    bg = AA_BG_PROBS.astype(np.float64)
    bg /= bg.sum()
    b = np.rint(BLOSUM62_NATS / HALFBIT_TO_NAT).astype(np.int32)
    left = -int(b.min())
    p = np.bincount((b + left).ravel(), weights=np.outer(bg, bg).ravel())
    alt = p * _table_exp(_UNGAPPED_LAMBDA * (np.arange(len(p)) - left))
    alt /= alt.sum()
    a = z = np.ones(1)
    mass = [1.0]
    while mass[-1] >= np.finfo(float).eps:
        a = _walk_step(a, alt)[:len(a) + left]
        z = _walk_step(z, p)[:len(z) + left]
        mass.append(float(a.sum() / z.sum()))
    return np.asarray(mass) / math.fsum(mass)


def _geometry(lib, query, pq, qi, lengths, aligned, bank, transfers, profile):
    """Score geometry on the complete molecule, not the search tile."""
    h = _terminal_law()
    raw = np.asarray(query.q_raw_lens, np.int64)
    left = np.where(query.strand_is_rc, raw[query.strand_to_q] - query.strand_wend, query.strand_wstart)
    values, counts, _ = bank
    nodes, inv = np.unique(query.q_lens_aa.astype(np.int64), return_inverse=True)
    scales = np.empty(len(nodes), np.float64)
    lib.fast_cpu_length_normalizer(len(values), _ptr(values), _ptr(counts), len(nodes), _ptr(nodes), _ptr(scales))
    scales = scales[inv]
    out = np.empty(len(pq), np.float64)
    lib.fast_cpu_interval_likelihood(
        len(pq), _ptr(pq), _ptr(qi), _ptr(lengths), _ptr(aligned), _ptr(raw), _ptr(left), query.q_stride,
        _ptr(h), len(h), _ptr(scales), _UNGAPPED_LAMBDA * FAST_GE, _ptr(transfers), _ptr(profile), _ptr(out),
    )
    return out


def _rank_evidence(
    lib,
    pq,
    pt,
    pqp,
    ptp,
    po,
    pl,
    qo,
    qa,
    to,
    ta,
    stride,
    strand_to_q,
    q_lens,
    t_lens,
    sc,
    areas,
    lam,
    K,
    lam_rev,
    K_rev,
    evalue,
    target_is_database,
    tau,
    local_off,
    local_len,
    donor_ok=None,
    aligned=None,
    length_bank=None,
    query=None,
    memo=None,
    repeats=None,
    allow_peer_transfer: bool = True,
    mgf_path: np.ndarray | None = None,
    every: bool = False,
):
    """Rank placements by direct and leave-target-out evidence.

    Returns the best placement of each query and target, or ``every`` one that passes ``evalue``.

    The backward controls are fitted on unselected pairs. They are not the
    fitted K and lambda of the final reported scores. In translated search the
    matched and reflected strands share *one* null reference. Never train
    on other user queries when a subject is searched against a query index.
    """
    n, ns = len(pq), len(qo) - 1
    # The nomination step emits at most one anchor per strand and target.
    # A one-to-one strand map therefore needs no competition sort.
    unique = np.all(strand_to_q[:-1] < strand_to_q[1:])
    qi = strand_to_q[pq]
    ratio = mgf_path if (mgf_path is not None and len(mgf_path) == n) else _solve_b62_mgf_ratio_cpp(pq, pt, po, pl, qo, qa, to, ta, stride == 1)
    eff = lam * ratio.astype(np.float64) / tau
    span = (local_len.astype(np.float64) + stride - 1) / stride
    mu = _log(np.maximum(1.0, K_rev * np.minimum(q_lens[qi], span) * t_lens)) / lam_rev
    exposure = K * areas
    log_k = math.log(K)
    forward = eff * sc
    loss = np.full(n, np.nan, np.float64)
    orientations = 2 if stride == 3 else 1
    log_two = math.log(2.0)

    def reverse(rows, stop):
        q, t, a, b = pq[rows], pt[rows], local_off[rows], local_len[rows]
        r = _reflected_scores(lib, q, t, a, b, qo, qa, stride, to, ta, stop)
        loss[rows] = eff[rows] * np.logaddexp(0.0, lam_rev * (r - mu[rows])) / lam_rev

    # A donor carries positive log excess over the unit null. The profile
    # converts this to probability 1-E, retaining the log value for support.
    # Reverse correction cannot improve E; any forward-only failure
    # therefore receives exactly zero and needs no reverse pass here.
    upper = forward
    if target_is_database:
        if aligned is None or length_bank is None:
            raise ValueError("Missing profile geometry")
        length_update = np.ones((n, 3), np.float64)
        length_update[:, 2] = 0.
        profile = None
        counts = np.bincount(pq, minlength=ns)
        eta = forward - _log(exposure)
        panel_m = donor_ok if donor_ok is not None else np.ones(n, dtype=bool)
        physical = counts if repeats is None else np.bincount(pq, weights=repeats, minlength=ns)
        donors = np.flatnonzero(panel_m & (eta > 0) & (physical[pq] > 1)) if allow_peer_transfer else np.empty(0, dtype=np.int64)
        if len(donors):
            # One nominated site per target per original sequence: overlap
            # and the two readings of one molecule are not independent peers.
            if not unique:
                z = np.lexsort((-eta[donors], pt[donors], qi[donors]))
                pos = donors[z]
                distinct = np.r_[True, (np.diff(qi[pos]) != 0) | (np.diff(pt[pos]) != 0)]
                donors = pos[distinct]
            reverse(donors, np.zeros(len(donors), np.int32))
            excess = np.zeros(n, np.float64)
            excess[donors] = np.maximum(0.0, eta[donors] - loss[donors])
            if np.any(excess > 0):
                starts = np.r_[0, np.cumsum(counts, dtype=np.int64)]
                mat = _ancestry_model()
                delta = np.empty((n, 2), np.float64)
                values, _, norms = length_bank
                norm = np.zeros(n, np.float64)
                norm[donors] = norms[np.searchsorted(values, t_lens[donors])]
                lib.fast_cpu_peer_delta(
                    ns,
                    _ptr(starts),
                    _ptr(pt),
                    _ptr(pqp),
                    _ptr(ptp),
                    _ptr(qo),
                    _ptr(qa),
                    stride,
                    _ptr(to),
                    _ptr(ta),
                    FAST_UNSEEDED_BAND,
                    FAST_GO,
                    FAST_GE,
                    FAST_FS,
                    FAST_STOP_PEN,
                    _ptr(mat),
                    _ptr(excess),
                    _ptr(delta),
                    _ptr(norm),
                    _ptr(length_update),
                    _ptr(aligned),
                    _ptr(memo[0]) if memo else None,
                    _ptr(memo[1]) if memo else None,
                    _ptr(memo[2]) if (memo and len(memo) >= 3) else None,
                )
                # The two nulls explain the same observation, one with
                # each endpoint unrelated. Equal prior probability means
                # a harmonic mean of likelihood ratios, not a minimum.
                mult = eff / _B62_LAM_REF
                m = q_lens[qi]
                mult *= np.sqrt(np.minimum(m, t_lens) / np.maximum(m, t_lens))
                profile = log_two - np.logaddexp(-delta[:, 0] * mult, -delta[:, 1] * mult)
                del delta, mult
            del excess
        del eta
        upper = forward + _geometry(lib, query, pq, qi, t_lens, aligned, length_bank, length_update, profile)
        del length_update, profile

    def score(rows, exponent):
        ev = _clamped_exp_ev(exposure[rows], exponent)
        bits = np.maximum(0.0, (exponent - log_k) / log_two)
        return ev, bits

    # An e-value can only get worse as reverse DP advances. Even if just
    # one orientation reaches r, the two-strand pooled score is at least
    # r - log(2)/lambda_u. Prove the *rounded* half-bit value loses before
    # clipping, including E=0. Winners always have exact reverse values.
    def evaluate(rows, goal):
        missing = np.isnan(loss[rows])
        if np.any(missing):
            w = rows[missing]
            cutoff = goal[missing]
            with np.errstate(divide="ignore"):
                req = np.minimum(700.0, _log(exposure[w]) - _log(cutoff))
            offset = math.log(orientations) / _B62_LAM_REF
            lim = (mu[w] + offset + (upper[w] - req) / eff[w]) / HALFBIT_TO_NAT
            stop = np.where(lim < np.iinfo(np.int32).max, np.maximum(1, np.floor(lim) + 1), 0).astype(np.int32)
            bound = (stop.astype(np.float32) * np.float32(HALFBIT_TO_NAT)).astype(np.float64)
            worst = upper[w] - eff[w] * np.maximum(0.0, bound - offset - mu[w])
            stop[_clamped_exp_ev(exposure[w], worst) <= cutoff] = 0
            reverse(w, stop)
        return score(rows, upper[rows] - loss[rows])

    eligible = np.flatnonzero(_clamped_exp_ev(exposure, upper) <= evalue)
    if not len(eligible):
        return eligible, np.empty(0), np.empty(0), 0
    # Multiple placements of one target compete after, not before, both
    # reverse correction and the profile. Advance in upper-bound order.
    if not unique and not every:
        ue, ub = score(eligible, upper[eligible])
        ii = np.lexsort((-ub, ue, pt[eligible], qi[eligible]))
        order = eligible[ii]
        groups = np.r_[True, (np.diff(qi[order]) != 0) | (np.diff(pt[order]) != 0)]
        unique = groups.all()
    if unique or every:
        ev, bs = evaluate(eligible, np.full(len(eligible), evalue))
        use = ev <= evalue
        return eligible[use], ev[use], bs[use], int(np.sum(use))
    pos = np.flatnonzero(groups)
    ends = np.r_[pos[1:], len(order)]
    active = np.arange(len(pos))
    best = np.full(len(pos), -1, np.int64)
    goal = np.full(len(pos), evalue, np.float64)
    bits = np.full(len(pos), -np.inf)
    passed = 0
    while len(active):
        rows = order[pos[active]]
        ev, bs = evaluate(rows, goal[active])
        win = (ev < goal[active]) | ((ev == goal[active]) & (bs > bits[active]))
        hit = active[win]
        best[hit], goal[hit], bits[hit] = rows[win], ev[win], bs[win]
        passed += int(np.sum(ev <= evalue))
        pos[active] += 1
        more = active[pos[active] < ends[active]]
        u = ii[pos[more]]
        beat = (ue[u] < goal[more]) | ((ue[u] == goal[more]) & (ub[u] > bits[more]))
        active = more[beat]
    use = best >= 0
    return best[use], goal[use], bits[use], passed


class _QueryColumns(NamedTuple):
    q_names: list[str]
    q_raw_lens: list[int]
    q_lens_aa: np.ndarray
    strand_to_q: np.ndarray
    strand_is_rc: np.ndarray
    strand_wstart: np.ndarray
    strand_wend: np.ndarray
    q_offsets: np.ndarray
    q_aa_flat: np.ndarray
    q_stride: int
    survival: float


class _AlignmentRows(NamedTuple):
    pq: np.ndarray
    pt: np.ndarray
    pqp: np.ndarray
    ptp: np.ndarray
    p_qoff: np.ndarray
    p_qlen: np.ndarray
    tl_full: np.ndarray
    sc_fwd: np.ndarray
    tau: np.ndarray
    local_off: np.ndarray
    local_len: np.ndarray
    aligned: np.ndarray
    t_offsets: np.ndarray
    t_aa: np.ndarray
    t_names: _Labels | list[str]
    target_order: np.ndarray
    donor_ok: np.ndarray | None = None
    mgf_path: np.ndarray | None = None
    pair_bands: np.ndarray | None = None
    c_band: int = FAST_UNSEEDED_BAND


def _query_columns(recs, mode, genetic_code) -> _QueryColumns:
    is_prot = mode == "blastp"
    q_stride = 1 if is_prot else 3
    codon_lut = None if is_prot else get_codon_table(genetic_code)

    n_q = len(recs)
    q_names = [nm for nm, _ in recs]
    q_raw_lens = [len(seq) for _, seq in recs]
    q_lens_aa = np.array(
        [q_raw_lens[i] if is_prot else max(1, q_raw_lens[i] // 3) for i in range(n_q)], dtype=np.float64
    )

    # Canonical orientation makes reverse-complement windows cover the
    # same physical intervals, including the short terminal window.
    strand_seqs = []
    strand_to_q_l: list[int] = []
    strand_is_rc_l: list[bool] = []
    strand_wstart_l: list[int] = []
    strand_wend_l: list[int] = []

    if is_prot:
        for qi, (_, seq) in enumerate(recs):
            strand_seqs.append(_protein_str_to_u8(seq))
            strand_to_q_l.append(qi)
            strand_is_rc_l.append(False)
            strand_wstart_l.append(0)
            strand_wend_l.append(len(seq))
    else:
        for qi, (_, seq) in enumerate(recs):
            sb = seq.encode("ascii", "replace")
            flip = sb.translate(_RC_TRANS)[::-1]
            rc_first = flip < sb
            ordered = flip if rc_first else sb
            for left, right in _window_spans(len(sb), FAST_WIN_NT, FAST_STRIDE_NT):
                ws, we = (len(sb) - right, len(sb) - left) if rc_first else (left, right)
                sub = ordered[left:right]
                strand_seqs.append(sub)
                strand_to_q_l.append(qi)
                strand_is_rc_l.append(rc_first)
                strand_wstart_l.append(ws)
                strand_wend_l.append(we)
                rc = sb[ws:we] if rc_first else sub.translate(_RC_TRANS)[::-1]
                strand_seqs.append(rc)
                strand_to_q_l.append(qi)
                strand_is_rc_l.append(not rc_first)
                strand_wstart_l.append(ws)
                strand_wend_l.append(we)

    strand_to_q = np.array(strand_to_q_l, dtype=np.int32)
    strand_is_rc = np.array(strand_is_rc_l, dtype=np.bool_)
    strand_wstart = np.array(strand_wstart_l, dtype=np.int64)
    strand_wend = np.array(strand_wend_l, dtype=np.int64)

    sizes = np.fromiter(map(len, strand_seqs), dtype=np.int64, count=len(strand_seqs))
    q_offsets = np.zeros(len(strand_seqs) + 1, dtype=np.int64)
    if is_prot:
        np.cumsum(sizes, out=q_offsets[1:])
        q_aa_flat = np.concatenate(strand_seqs) if strand_seqs else np.empty(0, np.uint8)
    else:
        # Translate all windows and readings in one array. A codon is valid
        # iff both other nucleotides come from the same window. Exclude the
        # last two positions of every window, including empty/short queries.
        np.cumsum(np.maximum(0, sizes - 2), out=q_offsets[1:])
        symbols = b''.join(seg for seg in strand_seqs if len(seg) >= 3)
        # A library built before this entry point existed carries the same interface version.
        translate = getattr(_load_seqcpu_lib(), "fast_cpu_translate_windows", None)
        if translate is not None and symbols:
            q_aa_flat = np.empty(int(q_offsets[-1]), dtype=np.uint8)
            ends = np.r_[0, np.cumsum(sizes[sizes >= 3] - 2)].astype(np.int64)
            table, dna = np.ascontiguousarray(codon_lut, dtype=np.uint8), np.frombuffer(symbols, np.uint8)
            translate(len(ends) - 1, _ptr(ends), _ptr(dna), _ptr(_BASE_LUT), _ptr(table), _ptr(q_aa_flat))
        else:
            ends = np.cumsum(sizes[sizes >= 3])
            keep = np.ones(len(symbols), dtype=bool)
            keep[ends - 1] = False
            keep[ends - 2] = False
            q_aa_flat = _dna_to_3frame_interleaved(symbols, codon_lut)[keep[:-2]]

    survival = 1.0 if is_prot else float(np.sum(codon_lut <= 20) / np.sum(codon_lut < 20))
    return _QueryColumns(
        q_names,
        q_raw_lens,
        q_lens_aa,
        strand_to_q,
        strand_is_rc,
        strand_wstart,
        strand_wend,
        q_offsets,
        q_aa_flat,
        q_stride,
        survival,
    )


def _nominate(
    query,
    idx,
    lib,
    *,
    n_shapes=FAST_N_SHAPES,
    min_ungap=FAST_MIN_UNGAP,
    xdrop=FAST_XDROP,
    top_k=None,
    max_target_seqs=500,
    subject_lengths=None,
    row_budget=None,
):
    """Collect strand-specific compact seeds and keep the signal above the null."""
    q_offsets, q_aa_flat = query.q_offsets, query.q_aa_flat
    strand_to_q, q_lens_aa = query.strand_to_q, query.q_lens_aa
    q_stride, survival = query.q_stride, query.survival
    is_prot = q_stride == 1
    Ns = len(q_offsets) - 1
    # A protein has one unambiguous placement per residue. Translated
    # inputs instead infer the effective number of codon starts in the
    # first scan, before examining the subjects. An explicit legacy top_k
    # overrides only that reserve, never the strong-excursion criterion.
    if top_k is None and subject_lengths is None:
        panel = np.maximum(1, np.diff(q_offsets)).astype(np.int32) if is_prot else np.full(Ns, -1, np.int32)
        pref_k = 1
    else:
        count = int(idx.total_targets) if top_k is None else int(top_k)
        pref_k = max(1, count) if subject_lengths is None else max(count, int(max_target_seqs))
        panel = np.full(Ns, min(idx.total_targets, max(0, count)), dtype=np.int32)
    candidates = _candidate_rows(
        idx,
        lib,
        q_offsets,
        q_aa_flat,
        q_stride,
        n_shapes,
        min_ungap,
        xdrop,
        pref_k,
        strand_to_q,
        q_lens_aa,
        survival,
        subject_lengths,
        panel_k=panel,
        row_budget=row_budget,
    )
    if candidates is None:
        return None
    if len(candidates) == 7:
        out_t, out_s, out_qp, out_tp, out_c, out_dmin, out_dmax = candidates
    else:
        out_t, out_s, out_qp, out_tp, out_c = candidates
        d_anc = out_tp - (out_qp // int(q_stride))
        out_dmin, out_dmax = d_anc, d_anc
    del candidates
    n_cand = len(out_t)

    pt, pqp, ptp = out_t[:n_cand], out_qp[:n_cand], out_tp[:n_cand]
    dmin_c, dmax_c = out_dmin[:n_cand], out_dmax[:n_cand]
    pq = np.repeat(np.arange(Ns, dtype=np.int32), out_c)
    first = np.repeat(np.cumsum(out_c, dtype=np.int64) - out_c, out_c)
    donor_ok = np.arange(n_cand, dtype=np.int64) - first < panel[pq]
    return pq, pt, pqp, ptp, donor_ok, dmin_c, dmax_c


def _materialize(idx, lib, proposed, *, want_titles: bool = False):
    if len(proposed) == 7:
        pq, pt, qp, tp, donor, dmin, dmax = proposed
    else:
        pq, pt, qp, tp, donor = proposed
        dmin = dmax = None
    lengths, blocks, _, tie, _, _, _ = _catalog(idx, lib)
    pt, off, aa, ids = blocks.gather(lib, lengths, pt)
    labels = blocks.take(lib, ids)
    titles = blocks.take(lib, ids, use_titles=True) if want_titles else None
    if ids is not None:
        tie = tie[ids]
    if dmin is not None and dmax is not None:
        res_t = (pq, pt, qp, tp, off, aa, labels, tie, donor, dmin, dmax)
    else:
        res_t = (pq, pt, qp, tp, off, aa, labels, tie, donor)
    return (res_t, titles) if want_titles else res_t


def _align_nominations(lib, query, nominated, band: int | None = None, memo=None) -> _AlignmentRows:
    """Trace each nomination once for both the local null and the output."""
    q_offsets, q_aa_flat, q_stride = query.q_offsets, query.q_aa_flat, query.q_stride
    dmin = dmax = None
    if len(nominated) == 11:
        pq, pt, pqp, ptp, t_offsets, t_aa, t_names, target_order, donor_ok, dmin, dmax = nominated
    elif len(nominated) == 9:
        pq, pt, pqp, ptp, t_offsets, t_aa, t_names, target_order, donor_ok = nominated
    else:
        pq, pt, pqp, ptp, t_offsets, t_aa, t_names, target_order = nominated
        donor_ok = None
    ql_full = (q_offsets[pq + 1] - q_offsets[pq]).astype(np.int32)
    tl_full = (t_offsets[pt + 1] - t_offsets[pt]).astype(np.int32)
    pqp_orig, ptp_orig = pqp, ptp
    phase_pad = 1 if int(q_stride) == 3 else 0
    if band is None and dmin is not None and dmax is not None:
        pqp, ptp, pair_bands = _envelope_band_geometry(pqp, ptp, dmin, dmax, ql_full, tl_full, q_stride)
        c_band = FAST_UNSEEDED_BAND
        ub_mgf = np.int64(int(FAST_UNSEEDED_BAND) + phase_pad)
    else:
        pair_bands = None
        c_band = (int(FAST_UNSEEDED_BAND) + phase_pad) if band is None else int(band)
        ub_mgf = np.maximum(ql_full // q_stride + 1, tl_full).astype(np.int64) if c_band < 0 else np.int64(c_band)

    x = pqp_orig.astype(np.int64)
    t = ptp_orig.astype(np.int64)
    lo = x - (t + ub_mgf) * q_stride
    hi = x + (tl_full - t + ub_mgf) * q_stride
    p_qoff = np.maximum(0, lo).astype(np.int32)
    p_qlen = np.maximum(0, np.minimum(ql_full, hi) - p_qoff).astype(np.int32)
    del ql_full, pqp_orig, ptp_orig, x, t, ub_mgf, lo, hi

    sc_fwd = np.empty(len(pq), dtype=np.float32)
    tau = np.empty(len(pq), np.float64)
    local_off = np.empty(len(pq), np.int32)
    local_len = np.empty(len(pq), np.int32)
    aligned = np.empty((len(pq), _TRACE_FIELDS), np.int32)
    if memo is not None:
        size = FAST_DEFAULT_CHUNK_NT * aligned.strides[0]
        offsets = np.empty(len(pq) + 1, dtype=np.int64)
        offsets[-1] = size
        memo.extend((offsets, np.empty(size, np.uint8)))
        if pair_bands is not None:
            memo.append(pair_bands)
    mgf_path = np.ones(len(pq), dtype=np.float32)
    b62_64 = np.ascontiguousarray(BLOSUM62_NATS, dtype=np.float64)
    bg_64 = np.ascontiguousarray(AA_BG_PROBS, dtype=np.float64)
    lam_grid = np.ascontiguousarray(_LAM_GRID_EVO, dtype=np.float64)
    lib.fast_cpu_local_alignment_mgf(
        len(pq),
        _ptr(pq),
        _ptr(pt),
        _ptr(pqp),
        _ptr(ptp),
        _ptr(q_offsets),
        _ptr(q_aa_flat),
        q_stride,
        _ptr(t_offsets),
        _ptr(t_aa),
        c_band,
        FAST_GO,
        FAST_GE,
        FAST_FS,
        FAST_STOP_PEN,
        _ptr(sc_fwd),
        _ptr(tau),
        _ptr(local_off),
        _ptr(local_len),
        _ptr(aligned),
        _ptr(memo[0]) if memo else None,
        _ptr(memo[1]) if memo else None,
        _ptr(pair_bands) if pair_bands is not None else None,
        _ptr(b62_64),
        _ptr(bg_64),
        _ptr(lam_grid),
        len(lam_grid),
        float(_B62_LAM_REF),
        _ptr(mgf_path),
    )
    return _AlignmentRows(
        pq,
        pt,
        pqp,
        ptp,
        p_qoff,
        p_qlen,
        tl_full,
        sc_fwd,
        tau,
        local_off,
        local_len,
        aligned,
        t_offsets,
        t_aa,
        t_names,
        target_order,
        donor_ok,
        mgf_path,
        pair_bands,
        int(c_band),
    )


def _fold_copies(proposed, copies, strand_to_q):
    """Share work for byte-identical targets without altering the reported panel.

    Complete families are consecutive under the canonical tie order. A beam
    cut can split a family on only some strands: leave such families expanded
    within the query so every sequence keeps its own competition.
    """
    if copies is None:
        return proposed, None
    if len(proposed) == 11:
        pq, pt, qp, tp, to, ta, names, order, donor, dmin, dmax = proposed
    else:
        pq, pt, qp, tp, to, ta, names, order, donor = proposed
        dmin = dmax = None
    run = copies[order[pt]]
    heads = np.flatnonzero(run)
    if len(heads) == len(pt) or not len(heads) or heads[0]:
        return proposed, None
    widths = np.diff(np.r_[heads, len(pt)])
    split = widths != run[heads]
    if split.any():
        # A beam cutting this target in another query does not affect us.
        # Only compare multi-copy runs. The high word is the original
        # query, shared across strands and overlapping windows.
        multi = np.flatnonzero(run[heads] > 1)
        rows = heads[multi]
        keys = (strand_to_q[pq[rows]].astype(np.int64) << 32) | pt[rows]
        raw = split.copy()
        raw[multi] = np.isin(keys, keys[split[multi]])
        keep = (run > 0) | np.repeat(raw, widths)
        heads = np.flatnonzero(keep)
        widths = np.diff(np.r_[heads, len(pt)])
    folded = (pq[heads], pt[heads], qp[heads], tp[heads], to, ta, names, order, donor[heads]) + ((dmin[heads], dmax[heads]) if dmin is not None else ())
    return folded, (pt, heads, widths)


def _label_buffer(names):
    # Labels are already split at newlines. UTF-8 byte order agrees with
    # Unicode code point order and also handles embedded NULs unambiguously.
    raw = np.frombuffer(("\n".join(names) + "\n").encode(), dtype=np.uint8)
    offsets = np.r_[0, np.flatnonzero(raw == 10) + 1].astype(np.int64)
    if len(offsets) != len(names) + 1:
        raise ValueError("Unexpected newline in target identifier")
    return offsets, raw


class _EncodedRows(NamedTuple):
    data: bytes
    starts: np.ndarray


def _search_chunk(
    recs: list[tuple[str, str]],
    idx: FastAAIndex,
    lib,
    mode: str,
    genetic_code: int,
    evalue: float,
    max_target_seqs: int,
    cols: list[str],
    n_shapes: int,
    min_ungap: int,
    xdrop: int,
    top_k: int | None,
    cal_d: dict,
    allow_multi_target_per_window: bool = False,
    subject_lengths=None,
    encode=False,
    row_budget=None,
    allow_peer_transfer: bool = True,
    max_hsps: int = 1,
    emit_aln_ops: bool = False,
    chain_exons_only: bool = False,
):
    want_titles = needs_title_cols(cols)
    query = _query_columns(recs, mode, genetic_code)
    tp0 = time.perf_counter()
    proposed = _nominate(
        query, idx, lib, n_shapes=n_shapes, min_ungap=min_ungap, xdrop=xdrop,
        top_k=top_k, max_target_seqs=max_target_seqs, subject_lengths=subject_lengths, row_budget=row_budget,
    )
    t_pref = time.perf_counter() - tp0

    first = 0
    while first < len(recs):
        t_page = time.perf_counter()
        stop = len(recs)
        page = proposed
        page_titles = None
        if proposed is not None:
            # Bound the number of integer traceback fields, not just inputs.
            # Group complete molecules; both orientations, all their windows
            # and the entire leave-target-out profile stay in one page.
            pq, pt, qp, tp, donor, dmin, dmax = proposed
            begin = np.searchsorted(pq, np.searchsorted(query.strand_to_q, first))
            last = begin + FAST_DEFAULT_CHUNK_NT // _TRACE_FIELDS
            if last < len(pq):
                stop = max(first + 1, int(query.strand_to_q[pq[last]]))
            end = np.searchsorted(pq, np.searchsorted(query.strand_to_q, stop))
            s = slice(begin, end)
            if end > begin:
                if want_titles:
                    page, page_titles = _materialize(idx, lib, (pq[s], pt[s], qp[s], tp[s], donor[s], dmin[s], dmax[s]), want_titles=True)
                else:
                    page = _materialize(idx, lib, (pq[s], pt[s], qp[s], tp[s], donor[s], dmin[s], dmax[s]))
            else:
                page = None
        t_pref += time.perf_counter() - t_page
        hits, st = _score_page(
            recs, idx, lib, query, page, evalue, max_target_seqs, cols, cal_d,
            allow_multi_target_per_window, subject_lengths, encode, allow_peer_transfer,
            max_hsps=max_hsps, t_titles=page_titles, emit_aln_ops=emit_aln_ops, chain_exons_only=chain_exons_only,
        )
        del page
        st["t_pref"] = t_pref
        t_pref = 0.0
        yield first, stop, hits, st
        del hits
        first = stop


def _trace_banded_aln_one(lib, q_slice: np.ndarray, t_slice: np.ndarray, q_stride: int, aqp: int, atp: int, band: int):
    """Exact primary alignment string + opcode emission from TraceOne."""
    Lq = len(q_slice)
    Lt = len(t_slice)
    cap = max(32, (Lq // q_stride) + Lt + 16)
    tb10 = np.zeros(10, dtype=np.int32)
    q_buf = np.empty(cap, dtype=np.uint8)
    t_buf = np.empty(cap, dtype=np.uint8)
    op_buf = np.empty(cap, dtype=np.uint8)
    alen = int(lib.fast_cpu_trace_banded_strings_one(
        _ptr(q_slice), int(Lq), int(q_stride),
        _ptr(t_slice), int(Lt),
        int(aqp), int(atp), int(band),
        FAST_GO, FAST_GE, FAST_FS, FAST_STOP_PEN,
        _ptr(tb10), _ptr(q_buf), _ptr(t_buf), _ptr(op_buf), int(cap),
    ))
    if alen > cap:
        cap = alen + 16
        q_buf = np.empty(cap, dtype=np.uint8)
        t_buf = np.empty(cap, dtype=np.uint8)
        op_buf = np.empty(cap, dtype=np.uint8)
        alen = int(lib.fast_cpu_trace_banded_strings_one(
            _ptr(q_slice), int(Lq), int(q_stride),
            _ptr(t_slice), int(Lt),
            int(aqp), int(atp), int(band),
            FAST_GO, FAST_GE, FAST_FS, FAST_STOP_PEN,
            _ptr(tb10), _ptr(q_buf), _ptr(t_buf), _ptr(op_buf), int(cap),
        ))
    if alen <= 0:
        return "", "", np.empty(0, dtype=np.uint8)
    return q_buf[:alen].tobytes().decode("ascii"), t_buf[:alen].tobytes().decode("ascii"), op_buf[:alen].copy()


def _secondary_boxes(masks, is_rc, ws, we, Lq, Lt, q_stride, chain_exons_only):
    """Boxes that already-reported HSPs occupy in one strand window, or None if nothing is left to find.

    ``masks`` holds ``(is_rc, genomic_lo, genomic_hi, target_lo, target_hi)``. A box is
    ``(q_lo, q_hi, t_lo, t_hi)``, inclusive, in window coordinates. Boxes only accumulate, so an
    unchanged box count means that an earlier alignment of this window is still exact.
    """
    if chain_exons_only:
        # Single-locus (max_hsps == 1) exon extension: done once the target protein is covered.
        cur_hi, uncovered = -1, 0
        for lo, hi in sorted((max(0, m[3]), min(Lt - 1, m[4])) for m in masks):
            uncovered = max(uncovered, lo - cur_hi - 1)
            cur_hi = max(cur_hi, hi)
        if max(uncovered, Lt - 1 - cur_hi) < 6:
            return None
    boxes = []
    for m_rc, g_lo, g_hi, t_lo, t_hi in masks:
        if m_rc != is_rc:
            continue
        lo, hi = (we - 3 - g_hi, we - 1 - g_lo) if (q_stride == 3 and is_rc) else (g_lo - ws, g_hi - ws)
        t_lo, t_hi = max(0, t_lo), min(Lt - 1, t_hi)
        if hi < 0 or lo >= Lq:
            if chain_exons_only:
                # The interval is explained by another window: only collinear exons that are
                # still missing (not redundant paralogs) may be extracted here.
                boxes.append((0, Lq - 1, t_lo, t_hi))
            continue
        # One box that leaves < 6 codons of the window and < 6 residues of the target leaves
        # nothing to find. Tandem repeats, paralogs and swapped domains always leave more.
        if not chain_exons_only and max(lo, Lq - 1 - hi) < 6 * q_stride and max(t_lo, Lt - 1 - t_hi) < 6:
            return None
        boxes.append((max(0, lo), min(Lq - 1, hi), t_lo, t_hi))
    return boxes


def _masked_hsp(lib, q_sl, t_sl, q_stride, boxes, want_aln, tables):
    """Best local alignment of one strand window outside ``boxes``: (score, tb10, mgf, tau, strings)."""
    Lq, Lt = len(q_sl), len(t_sl)
    b62_64, bg_64, lam_grid = tables
    cols = np.asarray(boxes, dtype=np.int32).reshape(-1, 4).T.copy()
    tb10 = np.zeros(10, dtype=np.int32)
    mgf, tau = np.ones(1, dtype=np.float32), np.ones(1, dtype=np.float64)
    cap = max(32, (Lq // q_stride) + Lt + 16) if want_aln else 0
    while True:
        q_buf, t_buf, op_buf = (np.empty(cap, dtype=np.uint8) if cap else None for _ in range(3))
        alen = int(lib.fast_cpu_sw_b62_masked_hsp_one(
            _ptr(q_sl), Lq, int(q_stride), _ptr(t_sl), Lt,
            FAST_GO, FAST_GE, FAST_FS, FAST_STOP_PEN,
            len(boxes), *map(_ptr, cols),
            _ptr(tb10), _ptr(q_buf), _ptr(t_buf), _ptr(op_buf), cap,
            _ptr(b62_64), _ptr(bg_64), _ptr(lam_grid), len(lam_grid), float(_B62_LAM_REF),
            _ptr(mgf), _ptr(tau),
        ))
        if alen <= cap or not cap:
            break
        cap = alen + 16
    if alen <= 0 or tb10[9] <= 0:
        return None
    strings = ("", "", None)
    if cap:
        strings = q_buf[:alen].tobytes().decode("ascii"), t_buf[:alen].tobytes().decode("ascii"), op_buf[:alen].copy()
    return int(tb10[9]), tb10, float(mgf[0]), float(tau[0]), strings


def _score_page(recs, idx, lib, query, proposed, evalue, max_target_seqs, cols, cal_d,
                allow_multi_target_per_window, subject_lengths, encode, allow_peer_transfer,
                max_hsps: int = 1, t_titles=None, emit_aln_ops: bool = False, chain_exons_only: bool = False):
    (
        q_names, q_raw_lens, q_lens_aa, strand_to_q, strand_is_rc,
        strand_wstart, strand_wend, q_offsets, q_aa_flat, q_stride,
        survival,
    ) = query
    n_q, is_prot = len(recs), q_stride == 1
    lam0, K0, h_ent = float(cal_d["lam0"]), float(cal_d["K0"]), float(cal_d["h_entropy"])
    lam_rev, K_rev = float(cal_d["lam_rev"]), float(cal_d["K_rev"])
    t_pref = t_dp = t_ev = t_tb = 0.0
    n_dp_total = n_surv_total = 0
    def empty():
        return ([[] for _ in recs], {"t_pref": t_pref, "t_dp": t_dp, "t_ev": t_ev, "t_tb": t_tb,
                                     "n_dp": n_dp_total, "n_surv": n_surv_total})

    if proposed is None:
        return empty()
    td0 = time.perf_counter()
    proposed, copies = _fold_copies(
        proposed, None if allow_multi_target_per_window else idx._copies, strand_to_q
    )
    memo = None if allow_multi_target_per_window else []
    (
        pq, pt, pqp, ptp, p_qoff,
        p_qlen, tl_full, sc_fwd, tau, local_off,
        local_len, aligned, t_offsets, t_aa, t_names,
        target_order, donor_ok, mgf_path, pair_bands, c_band_used,
    ) = _align_nominations(lib, query, proposed, memo=memo)
    del proposed
    Nt, n_dp_total = len(t_offsets) - 1, len(pq)
    t_dp += time.perf_counter() - td0

    te0 = time.perf_counter()
    # A swapped scan indexes the submitted proteins for throughput, but
    # trials and exposure still belong to the original nucleotide subject.
    # Compute the requested area here; no guessed internal widening is needed.
    our_lengths = q_lens_aa[strand_to_q[pq]]
    other_lengths = tl_full.astype(np.float64)
    if subject_lengths is None:
        p_areas = _pair_bonferroni_area_vec(our_lengths, other_lengths, float(idx.total_aa), idx.total_targets, K0, h_ent, is_prot)
    else:
        from .evalue import TranslatedSubjectSpace
        _tss = TranslatedSubjectSpace(np.asarray(subject_lengths, dtype=np.int64))
        p_areas = _tss.areas(pt, t_offsets, K0, h_ent)
    del our_lengths, other_lengths
    f_k, f_ev, f_bits, n_surv_total = _rank_evidence(
        lib, pq, pt, pqp, ptp, p_qoff, p_qlen, q_offsets, q_aa_flat, t_offsets, t_aa,
        q_stride, strand_to_q, q_lens_aa, tl_full, sc_fwd, p_areas, lam0, K0, lam_rev, K_rev,
        evalue, not allow_multi_target_per_window, tau, local_off, local_len,
        donor_ok=donor_ok, aligned=aligned, length_bank=_catalog(idx, lib)[-3:], memo=memo, query=query,
        repeats=None if copies is None else copies[2],
        allow_peer_transfer=allow_peer_transfer,
        mgf_path=mgf_path,
    )
    t_ev = time.perf_counter() - te0
    del memo
    if not len(f_k):
        return empty()
    nominated = np.arange(len(pq))
    if 1 < int(max_hsps) and not chain_exons_only:
        # A chance seed match is no reason to search a whole window for further HSPs. Its own seeded
        # alignment has to pass the cutoff, or an accepted hit has to touch it (`_record_hit`).
        pair = (strand_to_q[pq].astype(np.int64) << 32) | pt
        nominated = np.flatnonzero(np.isin(pair, pair[f_k]))
        r = nominated
        nominated = r[_rank_evidence(
            lib, pq[r], pt[r], pqp[r], ptp[r], p_qoff[r], p_qlen[r], q_offsets, q_aa_flat, t_offsets, t_aa,
            q_stride, strand_to_q, q_lens_aa, tl_full[r], sc_fwd[r], p_areas[r], lam0, K0, lam_rev, K_rev,
            evalue, not allow_multi_target_per_window, tau[r], local_off[r], local_len[r],
            aligned=aligned[r], length_bank=_catalog(idx, lib)[-3:], query=query, allow_peer_transfer=False,
            mgf_path=None if mgf_path is None else mgf_path[r], every=True,
        )[0]]
        del pair, r
    tb0 = time.perf_counter()
    if copies is not None:
        targets, heads, widths = copies
        counts = widths[f_k]
        f_k = np.repeat(f_k, counts)
        f_ev = np.repeat(f_ev, counts)
        f_bits = np.repeat(f_bits, counts)
        starts = np.cumsum(counts) - counts
        offset = np.arange(len(f_k)) - np.repeat(starts, counts)
        f_ti = targets[heads[f_k] + offset]
    else:
        f_ti = pt[f_k]
    f_qi = strand_to_q[pq[f_k]]
    del sc_fwd, p_qoff, p_qlen, p_areas, tl_full
    cap_lim = max_target_seqs if not allow_multi_target_per_window else max(max_target_seqs, Nt)
    label_offsets, label_bytes = t_names
    ranges = np.r_[0, 1 + np.flatnonzero(np.diff(f_qi)), len(f_qi)].astype(np.int64)
    sel = np.empty(len(f_qi), np.int64)
    n_output = lib.fast_cpu_rank_labels(
        len(ranges) - 1, *map(_ptr, (ranges, f_ti, target_order, label_offsets, label_bytes, f_ev, f_bits)),
        max(0, min(len(f_qi), int(cap_lim))), _ptr(sel),
    )
    sel = sel[:n_output]
    M = len(sel)
    if M == 0:
        del f_qi, f_ti, f_ev, f_bits, f_k, sel, t_aa
        t_tb += time.perf_counter() - tb0
        return empty()

    tb_qi = f_qi[sel]
    tb_pt = np.ascontiguousarray(f_ti[sel], dtype=np.int32)
    tb_ev = f_ev[sel]
    tb_bs = f_bits[sel]
    sel_k = f_k[sel]
    del f_qi, f_ti, f_ev, f_bits, f_k, sel

    tb_pq = pq[sel_k]
    tb_out = aligned[sel_k]
    tb_pqp = pqp[sel_k]
    tb_ptp = ptp[sel_k]
    tb_bands = pair_bands[sel_k] if pair_bands is not None else None
    del aligned, sel_k
    t_tb += time.perf_counter() - tb0

    want_a3m = is_a3m_outfmt(cols)
    want_aln = needs_alignment_cols(cols)
    want_qcovs = ("qcovs" in cols)
    is_default_cols = (cols == _DEFAULT_OUTFMT)
    max_hsps_i = max(1, int(max_hsps))
    sw_list = strand_wstart.tolist()
    we_list = strand_wend.tolist()
    rc_list = strand_is_rc.tolist()

    if encode and is_default_cols and max_hsps_i == 1 and (not want_a3m) and np.all(tb_out[:, 4] > 0):
        del t_aa
        ws = strand_wstart[tb_pq]
        qstart = ws + tb_out[:, 0] + 1
        qend = ws + tb_out[:, 1] + q_stride
        if not is_prot:
            rev = strand_is_rc[tb_pq]
            we = strand_wend[tb_pq]
            qstart[rev] = we[rev] - tb_out[rev, 0]
            qend = np.minimum(np.asarray(q_raw_lens)[tb_qi], qend)
            qend[rev] = np.maximum(1, we[rev] - tb_out[rev, 1] - 2)
        width = 160
        lengths = label_offsets[tb_pt + 1] - label_offsets[tb_pt] - 1
        slots = np.r_[0, np.cumsum(lengths + width, dtype=np.int64)]
        text = np.empty(slots[-1], np.uint8)
        end = lib.fast_cpu_format_hits(
            M, *map(_ptr, (tb_out, tb_ev, tb_bs, qstart, qend, tb_pt, label_offsets, label_bytes)),
            width, _ptr(slots), _ptr(text),
        )
        if end >= 0:
            starts = slots[np.r_[0, np.cumsum(np.bincount(tb_qi, minlength=n_q))]]
            return _EncodedRows(text[:end].tobytes(), starts), {
                "t_pref": t_pref, "t_dp": t_dp, "t_ev": t_ev, "t_tb": t_tb,
                "n_dp": n_dp_total, "n_surv": n_surv_total,
            }

    def _build_hit_dict(qi: int, ti: int, si: int, ev_v: float, bs_v: float, tb10_row, qaln_s: str = "", taln_s: str = "", ops_a=None):
        qs0, qe0, ts0, te0_t, alen, n_id, n_mis, n_go, n_fs, raw_sc = (int(x) for x in tb10_row)
        pident = 100.0 * n_id / max(1, alen)
        tlen_aa = int(t_offsets[ti + 1] - t_offsets[ti])
        ws = sw_list[si]; we = we_list[si]
        if is_prot:
            qstart, qend = ws + qs0 + 1, ws + qe0 + 1
            qcov = min(100.0, 100.0 * (abs(qend - qstart) + 1) / max(1, q_raw_lens[qi]))
            qfr = 0
            frame_str = "0"
            s_q0, s_q1 = ws + qs0, ws + qe0 + 1
        else:
            qlen_nt = q_raw_lens[qi]
            if not rc_list[si]:
                qstart = ws + qs0 + 1
                qend = min(qlen_nt, ws + qe0 + 3)
                qfr = ((ws + qs0) % 3) + 1
                s_q0, s_q1 = ws + qs0, min(qlen_nt, ws + qe0 + 3)
            else:
                qstart = we - qs0
                qend = max(1, we - (qe0 + 2))
                qfr = -(((qlen_nt - qstart) % 3) + 1)
                s_q0 = qlen_nt - we + qs0
                s_q1 = min(qlen_nt, qlen_nt - we + qe0 + 3)
            frame_str = str(qfr)
            qcov = min(100.0, 100.0 * (abs(qend - qstart) + 1) / max(1, qlen_nt))
        scov = min(100.0, 100.0 * (te0_t - ts0 + 1) / max(1, tlen_aa))
        sname = t_names.at(ti)
        stitle = t_titles.at(ti) if t_titles is not None else sname
        rd = {
            "qseqid": q_names[qi], "sseqid": sname,
            "stitle": stitle, "salltitles": stitle,
            "pident": pident, "length": alen, "mismatch": n_mis, "gapopen": n_go,
            "qstart": qstart, "qend": qend, "sstart": ts0 + 1, "send": te0_t + 1,
            "evalue": ev_v, "bitscore": bs_v, "score": raw_sc,
            "qlen": q_raw_lens[qi], "slen": tlen_aa,
            "qcovhsp": qcov, "scovhsp": scov,
            "frames": frame_str, "qframe": qfr, "sframe": 0,
            "n_fs": n_fs, "frameshifts": n_fs,
            "s_qstart": s_q0, "s_qend": s_q1,
            "_ti": ti,
        }
        if want_aln and qaln_s:
            attach_alignment_fields(rd, qaln_s, taln_s)
            if ops_a is not None:
                rd["_aln_ops"] = ops_a
        return rd

    # 1. Build primary HSP #1 dicts (using exact TraceOne strings when alignment columns are requested)
    primary_by_q_t: dict[tuple[int, int], list[dict]] = {}
    primary_order_by_q: list[list[tuple[int, int]]] = [[] for _ in recs]
    # A tile is one genomic window with all its orientations. Tiles are numbered along the
    # molecule and only consecutive ones overlap, so a hit masks its own tile and both neighbours.
    n_orient = 1 if is_prot else 2
    hit_masks: dict[tuple, list[tuple[bool, int, int, int, int]]] = {}
    new_tiles: dict[tuple[int, int], set[int]] = {}

    def _record_hit(key_qt, tile: int, box) -> None:
        # Chained exons share the target protein across all windows, so there every mask counts.
        hit_masks.setdefault((key_qt, None if chain_exons_only else tile), []).append(box)
        around = (n for n in (tile - 1, tile, tile + 1) if 0 <= n * n_orient < len(strand_to_q))
        new_tiles.setdefault(key_qt, set()).update(n for n in around if strand_to_q[n * n_orient] == key_qt[0])

    tb_iter = struct.iter_unpack("=10i", memoryview(tb_out))
    for row_i, (qi, ti, ev_v, bs_v, si, tb_row) in enumerate(zip(
        tb_qi.tolist(), tb_pt.tolist(), tb_ev.tolist(), tb_bs.tolist(), tb_pq.tolist(), tb_iter
    )):
        if tb_row[4] <= 0:
            continue
        qaln_s, taln_s, ops_a = "", "", None
        if want_aln:
            q_sl = q_aa_flat[int(q_offsets[si]) : int(q_offsets[si + 1])]
            t_sl = t_aa[int(t_offsets[ti]) : int(t_offsets[ti + 1])]
            b_use = int(tb_bands[row_i]) if tb_bands is not None else int(c_band_used)
            qaln_s, taln_s, ops_a = _trace_banded_aln_one(
                lib, q_sl, t_sl, q_stride, int(tb_pqp[row_i]), int(tb_ptp[row_i]), b_use,
            )
        rd = _build_hit_dict(qi, ti, si, ev_v, bs_v, tb_row, qaln_s, taln_s, ops_a)
        key_qt = (qi, ti)
        if key_qt not in primary_by_q_t:
            primary_by_q_t[key_qt] = [rd]
            primary_order_by_q[qi].append(key_qt)
        else:
            primary_by_q_t[key_qt].append(rd)
        if max_hsps_i > 1:
            is_rc_s = bool(rc_list[si])
            ws = sw_list[si]; we = we_list[si]
            qs0, qe0, ts0, te0_t = int(tb_row[0]), int(tb_row[1]), int(tb_row[2]), int(tb_row[3])
            if is_prot:
                g_lo, g_hi = ws + qs0, ws + qe0
            elif not is_rc_s:
                g_lo, g_hi = ws + qs0, ws + qe0 + 2
            else:
                # 0-based forward-genomic interval on reverse strand: [we - (qe0 + 3), we - qs0 - 1]
                g_lo, g_hi = max(0, we - (qe0 + 3)), max(0, we - qs0 - 1)
            _record_hit(key_qt, si // n_orient, (is_rc_s, g_lo, g_hi, ts0, te0_t))

    # 2. Unified native Waterman-Eggert secondary HSPs (max_hsps > 1), calibrated via EXACT `_rank_evidence`!
    if max_hsps_i > 1 and primary_by_q_t:
        # Search only the nominated tiles and the tiles that touch an accepted hit. The cost follows
        # the hits, not the length of the chromosome.
        widths = np.zeros(len(pq), dtype=np.int64)
        widths[nominated] = 1 if copies is None else copies[2][nominated]
        nom_q = np.repeat(pq, widths)
        nom_t = pt[nominated] if copies is None else copies[0][np.repeat(widths > 0, copies[2])]
        nom_key = (strand_to_q[nom_q].astype(np.int64) << 32) | nom_t
        reported = np.fromiter(((q << 32) | t for q, t in primary_by_q_t), np.int64, len(primary_by_q_t))
        nom = np.flatnonzero(np.isin(nom_key, reported))
        for q, t, tile in zip(strand_to_q[nom_q[nom]].tolist(), nom_t[nom].tolist(), (nom_q[nom] // n_orient).tolist()):
            new_tiles[q, t].add(tile)
        del nom_q, nom_t, nom_key, nom, nominated
        seen_tiles: dict[tuple[int, int], set[int]] = {key_qt: set() for key_qt in primary_by_q_t}
        # Per pair: the last score of each window outside the hits known then, those scores as a heap,
        # and the windows that a new hit may have masked since.
        bounds: dict[tuple[int, int], dict[int, int]] = {key_qt: {} for key_qt in primary_by_q_t}
        queues: dict[tuple[int, int], list[tuple[int, int]]] = {key_qt: [] for key_qt in primary_by_q_t}
        stale: dict[tuple[int, int], set[int]] = {key_qt: set() for key_qt in primary_by_q_t}
        # By (pair, window): how many boxes the last score and the last alignment took into account.
        scored: dict[tuple[tuple[int, int], int], int] = {}
        found: dict[tuple[tuple[int, int], int], tuple] = {}

        def _boxes_at(key_qt, w_si: int):
            tile = w_si // n_orient
            masks = [m for n in ((None,) if chain_exons_only else (tile - 1, tile, tile + 1)) for m in hit_masks.get((key_qt, n), ())]
            Lt = int(t_offsets[key_qt[1] + 1] - t_offsets[key_qt[1]])
            return _secondary_boxes(masks, bool(rc_list[w_si]), sw_list[w_si], we_list[w_si],
                                    int(q_offsets[w_si + 1] - q_offsets[w_si]), Lt, q_stride, chain_exons_only)

        b62_64 = np.ascontiguousarray(BLOSUM62_NATS, dtype=np.float64)
        bg_64 = np.ascontiguousarray(AA_BG_PROBS, dtype=np.float64)
        lam_grid = np.ascontiguousarray(_LAM_GRID_EVO, dtype=np.float64)
        dp_tables = (b62_64, bg_64, lam_grid)
        len_bank = _catalog(idx, lib)[-3:]
        tss_sec = None
        if subject_lengths is not None:
            from .evalue import TranslatedSubjectSpace
            tss_sec = TranslatedSubjectSpace(np.asarray(subject_lengths, dtype=np.int64))

        active_keys = list(primary_by_q_t.keys())
        # Without a target profile the exponent is at most lam0 * score (composition ratio <= 1, dependence
        # factor >= 1, reversed control >= 0). A window below this score cannot pass the E-value cutoff.
        least = dict.fromkeys(active_keys, 1)
        if allow_multi_target_per_window and evalue > 0:
            key_t = np.asarray([t for _, t in active_keys], dtype=np.int32)
            if tss_sec is None:
                areas = _pair_bonferroni_area_vec(
                    q_lens_aa[[q for q, _ in active_keys]], (t_offsets[key_t + 1] - t_offsets[key_t]).astype(np.float64),
                    float(idx.total_aa), idx.total_targets, K0, h_ent, is_prot,
                )
            else:
                areas = tss_sec.areas(key_t, t_offsets, K0, h_ent)
            nats = np.minimum(700.0, _log(np.maximum(K0 * areas / evalue, 1.0))) / lam0
            least = dict(zip(active_keys, np.maximum(1, np.floor(nats / HALFBIT_TO_NAT)).astype(np.int64).tolist()))

        def _leading(key_qt):
            """The leading window of a pair if it must be scored again, else None.

            Masks only lower a score, so an old score stays an upper bound. When the leader is
            current, no other window of the pair can beat it.
            """
            queue, bound_q, stale_q = queues[key_qt], bounds[key_qt], stale[key_qt]
            while queue and -queue[0][0] >= least[key_qt]:
                neg, w_si = queue[0]
                if bound_q.get(w_si) == -neg:
                    if w_si not in stale_q:
                        return None
                    boxes = _boxes_at(key_qt, w_si)
                    if boxes is not None and len(boxes) != scored[key_qt, w_si]:
                        return w_si
                    stale_q.discard(w_si)
                    if boxes is not None:
                        continue
                    del bound_q[w_si]
                heapq.heappop(queue)
            queue.clear()
            return None

        def _score(tasks) -> None:
            """Exact scores of ``(pair, window)`` tasks outside the known hits, on all threads."""
            boxes = [_boxes_at(*task) for task in tasks]
            tasks = [task for task, b in zip(tasks, boxes) if b is not None]
            boxes = [b for b in boxes if b is not None]
            if not tasks:
                return
            w = np.asarray([w_si for _, w_si in tasks], dtype=np.int32)
            t = np.asarray([ti for (_, ti), _ in tasks], dtype=np.int32)
            starts = np.cumsum([0] + [len(b) for b in boxes], dtype=np.int64)
            flat = np.asarray([x for b in boxes for x in b], dtype=np.int32).reshape(-1, 4)
            out = np.empty(len(tasks), dtype=np.int32)
            lib.fast_cpu_sw_b62_masked_batch(
                len(tasks), _ptr(w), _ptr(t), _ptr(q_offsets), _ptr(q_aa_flat), q_stride, _ptr(t_offsets), _ptr(t_aa),
                FAST_GO, FAST_GE, FAST_FS, FAST_STOP_PEN, _ptr(starts), _ptr(flat), _ptr(out),
            )
            for (key_qt, w_si), b, sc_w in zip(tasks, boxes, out.tolist()):
                stale[key_qt].discard(w_si)
                if sc_w < least[key_qt]:
                    bounds[key_qt].pop(w_si, None)
                    continue
                scored[key_qt, w_si] = len(b)
                bounds[key_qt][w_si] = sc_w
                heapq.heappush(queues[key_qt], (-sc_w, w_si))

        def _align(task):
            key_qt, w_si = task
            ti = key_qt[1]
            return scored[task], _masked_hsp(
                lib, q_aa_flat[int(q_offsets[w_si]) : int(q_offsets[w_si + 1])],
                t_aa[int(t_offsets[ti]) : int(t_offsets[ti + 1])], q_stride, _boxes_at(key_qt, w_si), want_aln, dp_tables,
            )

        # The native alignment releases the interpreter lock, so the leading windows of different pairs
        # are aligned in parallel. Which windows those are does not depend on the number of threads.
        n_threads = max(1, int(lib.fast_cpu_get_max_threads()))
        pool = ThreadPoolExecutor(n_threads) if n_threads > 1 else None
        for _hsp_round in range(1, max_hsps_i):
            if not active_keys:
                break
            c_keys = []
            c_si = []
            c_ti = []
            c_tb = []
            c_sc = []
            c_mgf = []
            c_tau = []
            c_aln = []
            add = []
            for key_qt in active_keys:
                seen = seen_tiles[key_qt]
                fresh = new_tiles.pop(key_qt, set()) - seen
                seen |= fresh
                add += [
                    (key_qt, w_si) for w_si in (n * n_orient + o for n in sorted(fresh) for o in range(n_orient))
                    if q_offsets[w_si + 1] - q_offsets[w_si] >= q_stride
                ]
            _score(add)
            pending = active_keys
            while pending:
                tasks = [(key_qt, w_si) for key_qt in pending if (w_si := _leading(key_qt)) is not None]
                pending = [key_qt for key_qt, _ in tasks]
                _score(tasks)
            # Only the best window of each pair is aligned.
            tasks = [(key_qt, queues[key_qt][0][1]) for key_qt in active_keys if queues[key_qt]]
            tasks = [task for task in tasks if task not in found or found[task][0] != scored[task]]
            found.update(zip(tasks, map(_align, tasks) if pool is None else pool.map(_align, tasks)))
            for key_qt in active_keys:
                if not queues[key_qt]:
                    continue
                w_si = queues[key_qt][0][1]
                raw_s, tb10, mgf_v, tau_v, aln_t = found[key_qt, w_si][1]
                c_keys.append(key_qt)
                c_si.append(w_si)
                c_ti.append(key_qt[1])
                c_tb.append(tb10)
                c_sc.append(float(raw_s) * HALFBIT_TO_NAT)
                c_mgf.append(mgf_v)
                c_tau.append(tau_v)
                c_aln.append(aln_t)

            if not c_keys:
                break
            sec_pq = np.asarray(c_si, dtype=np.int32)
            sec_pt = np.asarray(c_ti, dtype=np.int32)
            sec_tb = np.asarray(c_tb, dtype=np.int32)
            sec_sc = np.asarray(c_sc, dtype=np.float32)
            sec_mgf = np.asarray(c_mgf, dtype=np.float32)
            sec_tau = np.asarray(c_tau, dtype=np.float64)
            sec_loc_off = sec_tb[:, 0].astype(np.int32)
            sec_loc_len = np.maximum(1, sec_tb[:, 1] - sec_tb[:, 0] + 1).astype(np.int32)
            sec_tl = (t_offsets[sec_pt + 1] - t_offsets[sec_pt]).astype(np.int32)
            if tss_sec is None:
                sec_areas = _pair_bonferroni_area_vec(
                    q_lens_aa[strand_to_q[sec_pq]], sec_tl.astype(np.float64),
                    float(idx.total_aa), idx.total_targets, K0, h_ent, is_prot,
                )
            else:
                sec_areas = tss_sec.areas(sec_pt, t_offsets, K0, h_ent)
            # Score secondary HSPs through the EXACT SAME `_rank_evidence` path as primary HSP #1!
            s_keep, s_ev, s_bits, _ = _rank_evidence(
                lib, sec_pq, sec_pt, sec_loc_off, sec_tb[:, 2].astype(np.int32),
                sec_loc_off, sec_loc_len, q_offsets, q_aa_flat, t_offsets, t_aa,
                q_stride, strand_to_q, q_lens_aa, sec_tl, sec_sc, sec_areas,
                lam0, K0, lam_rev, K_rev, evalue,
                not allow_multi_target_per_window, sec_tau, sec_loc_off, sec_loc_len,
                aligned=sec_tb, length_bank=len_bank, query=query,
                allow_peer_transfer=False, mgf_path=sec_mgf,
            )
            next_active = []
            for idx_k, ev_s, bs_s in zip(s_keep.tolist(), s_ev.tolist(), s_bits.tolist()):
                key_qt = c_keys[idx_k]
                qi, ti = key_qt
                w_si = c_si[idx_k]
                tb10 = c_tb[idx_k]
                qa_s, ta_s, op_s = c_aln[idx_k]
                rd_sec = _build_hit_dict(qi, ti, w_si, ev_s, bs_s, tb10, qa_s, ta_s, op_s)
                primary_by_q_t[key_qt].append(rd_sec)
                is_rc_w = bool(rc_list[w_si])
                ws_w = sw_list[w_si]; we_w = we_list[w_si]
                qs0, qe0, ts0, te0_t = int(tb10[0]), int(tb10[1]), int(tb10[2]), int(tb10[3])
                if is_prot:
                    g_lo, g_hi = ws_w + qs0, ws_w + qe0
                elif not is_rc_w:
                    g_lo, g_hi = ws_w + qs0, ws_w + qe0 + 2
                else:
                    g_lo, g_hi = max(0, we_w - (qe0 + 3)), max(0, we_w - qs0 - 1)
                _record_hit(key_qt, w_si // n_orient, (is_rc_w, g_lo, g_hi, ts0, te0_t))
                near = bounds[key_qt] if chain_exons_only else (w_si - n_orient, w_si, w_si + n_orient)
                stale[key_qt].update(w for w in near if w in bounds[key_qt])
                next_active.append(key_qt)
            active_keys = next_active
        if pool is not None:
            pool.shutdown()

    del t_aa

    per_q_hits = [[] for _ in recs]
    for qi in range(n_q):
        q_dicts: list[dict] = []
        for key_qt in primary_order_by_q[qi]:
            grp = primary_by_q_t[key_qt]
            # Primary HSP #1 ALWAYS stays first for (qi, ti); sort secondary HSPs by (ev, -bits)
            if len(grp) > 2:
                grp[1:] = sorted(grp[1:], key=lambda d: (float(d["evalue"]), -float(d["bitscore"]), int(d["qstart"]), int(d["sstart"])))
            q_dicts.extend(grp[:max_hsps_i])
        if want_qcovs and q_dicts:
            populate_union_qcovs(q_dicts, key_fn=lambda d: d["_ti"])
        if want_a3m:
            per_q_hits[qi] = q_dicts
        else:
            for d in q_dicts:
                line = _format_hit_row(cols, d)
                if emit_aln_ops:
                    _ops_a = d.get("_aln_ops")
                    _ops_s = "".join(str(int(v)) for v in _ops_a) if _ops_a is not None else ""
                    line = line[:-1] + "\t" + _ops_s + "\n"
                per_q_hits[qi].append((float(d["evalue"]), -float(d["bitscore"]), d["sseqid"], line))
    return per_q_hits, {"t_pref": t_pref, "t_dp": t_dp, "t_ev": t_ev, "t_tb": t_tb, "n_dp": n_dp_total, "n_surv": n_surv_total}


def _select_traceback_order(
    f_qi: np.ndarray,
    f_ti: np.ndarray,
    f_ev: np.ndarray,
    f_bits: np.ndarray,
    cap_lim: int,
) -> np.ndarray:
    """Rank unique (qi, ti) winners by (qi, ev, -bits, ti) and keep <= cap_lim per query."""
    n = len(f_qi)
    if n == 0 or cap_lim <= 0:
        return np.empty(0, dtype=np.int64)
    order = np.lexsort((f_ti, -f_bits, f_ev, f_qi))
    s_qi = f_qi[order]
    starts = np.empty(n, dtype=bool)
    starts[0] = True
    starts[1:] = s_qi[1:] != s_qi[:-1]
    pos = np.arange(n, dtype=np.int64)
    run_start = np.maximum.accumulate(np.where(starts, pos, 0))
    return order[(pos - run_start) < cap_lim]


def fast_search(
    query_fasta: str | Path,
    target_index: str | Path | FastAAIndex,
    out_tsv: str | Path | None = None,
    mode: str = "blastx",
    genetic_code: int = 1,
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    outfmt: str | None = None,
    chunk_size: int | None = None,
    n_shapes: int = FAST_N_SHAPES,
    min_ungap: int = FAST_MIN_UNGAP,
    xdrop: int = FAST_XDROP,
    top_k: int | None = None,
    diag_win: int = FAST_DIAG_WIN,
    cal: dict | None = None,
    quiet: bool = False,
    max_hsps: int = 1,
    threads: int | None = None,
    _allow_multi_target_per_window: bool = False,
    _exact_prefix: bool = False,
    _subject_lengths=None,
    _allow_peer_transfer: bool = True,
    _emit_aln_ops: bool = False,
    _chain_exons_only: bool = False,
    _query_records: list[tuple[str, str]] | None = None,
) -> dict:
    """Search translated DNA or protein against a protein index in chunks.

    The default weak-anchor reserve is the effective number of distinct
    starts in this query. ``top_k`` overrides the reserve for old callers;
    it is independent of the ``max_target_seqs`` output limit.
    ``diag_win`` remains accepted for API compatibility. There is no
    two-hit diagonal window in the projective index. ``n_dp_pairs`` counts
    physical pair computations, not repeated copies of identical queries.
    Chunks are limited by both input symbols and the number of potential
    candidate slots, independently; whole queries are never split here.
    """
    if isinstance(max_hsps, bool) or not isinstance(max_hsps, (int, np.integer)) or int(max_hsps) < 1:
        raise ValueError(f"max_hsps must be a positive integer (got {max_hsps!r})")
    t0 = time.perf_counter()
    cols = _parse_outfmt(outfmt)
    want_a3m = is_a3m_outfmt(cols)
    lib = _load_seqcpu_lib()
    if threads is not None:
        set_fast_cpu_threads(int(threads))
    idx = target_index if isinstance(target_index, FastAAIndex) else FastAAIndex(target_index)
    is_prot = (mode == "blastp")
    cal_root = cal if cal is not None else load_bundled_fast_cal()
    if not isinstance(cal_root, dict) or cal_root.get("method") != FAST_CAL_METHOD:
        raise ValueError(
            f"Incompatible --fast calibration table (expected method={FAST_CAL_METHOD!r}, "
            f"got {cal_root.get('method') if isinstance(cal_root, dict) else type(cal_root).__name__!r}); "
            "refit with calibrate_fast_b62() or pass cal=None for the bundled table."
        )
    cal_d = cal_root[mode] if _subject_lengths is None else cal_root["swapped"]
    for key in ("lam0", "K0", "h_entropy", "lam_rev", "K_rev"):
        value = float(cal_d[key])
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"Invalid --fast calibration: {key} must be finite and positive")
    csize = int(chunk_size) if chunk_size is not None else (FAST_DEFAULT_CHUNK_AA if is_prot else FAST_DEFAULT_CHUNK_NT)

    n_q_total = n_rows = n_dp_total = n_surv_total = 0
    t_pref = t_dp = t_ev = t_tb = 0.0
    eff_top_k = idx.total_targets if (_subject_lengths is not None and top_k is None) else int(top_k or 0)
    slots = min(idx.total_targets, max(0, eff_top_k, int(max_target_seqs))) if _subject_lengths is not None else min(idx.total_targets, max(0, eff_top_k))

    def batches():
        for chunk in _iter_query_chunks(query_fasta, csize, slots, not is_prot, _query_records):
            pending = [chunk]
            while pending:
                recs = pending.pop()
                # One computation per distinct byte string in the chunk. These
                # are independent observations: multiplicity never trains another
                # query. Expand at serialization, including repeated qseqid columns.
                ids, unique, inverse = {}, [], []
                for rec in recs:
                    pos = ids.setdefault(rec[1], len(unique))
                    if pos == len(unique):
                        unique.append(rec)
                    inverse.append(pos)
                limit = (max(csize, FAST_DEFAULT_CHUNK_NT) if chunk_size is None else max(1, int(chunk_size))) if len(unique) > 1 and _subject_lengths is None else None
                try:
                    pages = _search_chunk(
                        unique, idx, lib, mode, genetic_code, evalue, max_target_seqs, cols,
                        n_shapes, min_ungap, xdrop, top_k, cal_d,
                        allow_multi_target_per_window=_allow_multi_target_per_window,
                        subject_lengths=_subject_lengths, encode=(not _exact_prefix) and (not want_a3m) and (int(max_hsps) == 1),
                        row_budget=limit, allow_peer_transfer=_allow_peer_transfer,
                        max_hsps=int(max_hsps), emit_aln_ops=_emit_aln_ops, chain_exons_only=_chain_exons_only,
                    )
                    # A later name can refer to an earlier unique query. Keep
                    # only records still needed for expansion, in input order.
                    last = {pos: i for i, pos in enumerate(inverse)}
                    stored = {}
                    cursor = 0
                    for first, stop, hits, st in pages:
                        if isinstance(hits, _EncodedRows):
                            for j in range(first, stop):
                                stored[j] = hits.data[hits.starts[j]:hits.starts[j+1]]
                        else:
                            for j in range(first, stop):
                                stored[j] = hits[j]
                        del hits
                        start = cursor
                        while cursor < len(recs) and inverse[cursor] < stop:
                            cursor += 1
                        yield recs[start:cursor], unique, inverse[start:cursor], stored, st
                        for i in range(start, cursor):
                            pos = inverse[i]
                            if last[pos] == i:
                                del stored[pos]
                except _DenseBatch:
                    # Restart before emitting any row, preserving query order.
                    half = len(recs) // 2
                    pending.extend((recs[half:], recs[:half]))

    a3m_writer = A3MStreamWriter(out_tsv, keep_in_mem=False) if want_a3m else None
    fout, close = ((None, False) if want_a3m else (_open_text_out(out_tsv) if out_tsv is not None else (None, False)))
    try:
        for recs, unique, inverse, per_q_hits, st in batches():
            n_q_total += len(recs)
            t_pref += st["t_pref"]; t_dp += st["t_dp"]; t_ev += st["t_ev"]; t_tb += st["t_tb"]
            n_dp_total += st["n_dp"]; n_surv_total += st["n_surv"]
            if want_a3m:
                for (name, qseq), pos in zip(recs, inverse):
                    qh = per_q_hits[pos]
                    if not qh:
                        continue
                    n_rows += len(qh)
                    if a3m_writer is not None:
                        if is_prot:
                            blk_s = build_protein_a3m_block(name, qseq, qh)
                            a3m_writer.write_block(name, blk_s)
                        else:
                            for loc_tag, blk_s in build_blastx_a3m_blocks(name, qseq, qh, genetic_code=genetic_code):
                                a3m_writer.write_block(loc_tag, blk_s)
            elif fout is not None:
                labels = [j for j, col in enumerate(cols) if col == "qseqid"]
                for (name, _), pos in zip(recs, inverse):
                    block = per_q_hits[pos]
                    if isinstance(block, bytes):
                        if block:
                            prefix = name + "\t"
                            fout.write(prefix + block[:-1].decode().replace("\n", "\n" + prefix) + "\n")
                            n_rows += block.count(b"\n")
                        continue
                    for ev, neg_bits, _, line in per_q_hits[pos]:
                        if labels and name != unique[pos][0]:
                            fields = line[:-1].split("\t")
                            for j in labels:
                                fields[j] = name
                            line = "\t".join(fields) + "\n"
                        if _exact_prefix:
                            fout.write(f"{ev!r}\t{-neg_bits!r}\t")
                        fout.write(line)
                        n_rows += 1
    finally:
        if a3m_writer is not None:
            a3m_writer.close()
        if close and fout is not None:
            fout.close()

    wall = time.perf_counter() - t0
    if not quiet:
        print(f"[PARALLAX fast {mode}] {n_q_total}q -> {n_rows} hits in {wall:.2f}s (pref={t_pref:.2f}s dp={t_dp:.2f}s ev={t_ev:.2f}s tb={t_tb:.2f}s)", file=sys.stderr)
    return {
        "n_queries": n_q_total, "n_hits": n_rows, "wall_s": round(wall, 3),
        "t_pref_s": round(t_pref, 3), "t_dp_s": round(t_dp, 3), "t_ev_s": round(t_ev, 3), "t_tb_s": round(t_tb, 3),
        "n_dp_pairs": n_dp_total, "n_survivors": n_surv_total,
    }


def _materialize_if_stdin(path: str | Path, td_p: Path, fname: str) -> Path:
    if str(path) != "-":
        return Path(path)
    dst = td_p / fname
    dst.write_text(sys.stdin.read())
    return dst


def _file_fingerprint(path: Path, extra: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    h.update(extra.encode("utf-8"))
    return h.hexdigest()


def _check_or_prepare_fast_cache(cache_dir: Path, expected_fp: str, mode_tag: str) -> bool:
    """Return True if cache_dir is a matching cache for mode_tag; raise rather than overwriting user indexes."""
    mf_p = cache_dir / "manifest.json"
    if not mf_p.is_file():
        return False
    man = json.loads(mf_p.read_text())
    if man.get("mode") != "aa_only":
        raise ValueError(
            f"Cache directory {cache_dir} holds a non-fast index (mode={man.get('mode', 'full')!r}). "
            "Use a separate path for --fast cache to avoid overwriting a full ProstT5 index."
        )
    ck = man.get("cache_kind")
    if ck != mode_tag:
        raise ValueError(
            f"Directory {cache_dir} is an existing index (cache_kind={ck!r}), not a {mode_tag!r} cache. "
            "Pass a dedicated cache directory to avoid overwriting an existing makedb/downloaded database."
        )
    return man.get("source_fingerprint") == expected_fp


def fast_tblastn(
    query_protein: str | Path,
    subject_nuc: str | Path,
    out_tsv: str | Path,
    genetic_code: int = 1,
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    query_db: str | Path | None = None,
    outfmt: str | None = None,
    quiet: bool = False,
    threads: int | None = None,
    max_hsps: int = 0,
) -> dict:
    """Zero-torch fast CPU tblastn: protein query -> translated DNA subject with exact subject-size E-values."""
    cols = _parse_outfmt(outfmt)
    want_a3m = is_a3m_outfmt(cols)
    want_aln = needs_alignment_cols(cols)
    if threads is not None:
        set_fast_cpu_threads(int(threads))
    with tempfile.TemporaryDirectory(prefix="parallax_fast_tn_") as td:
        td_p = Path(td)
        q_path = _materialize_if_stdin(query_protein, td_p, "query_stdin.faa")
        s_path = _materialize_if_stdin(subject_nuc, td_p, "subj_stdin.fna")
        q_recs_full = list(iter_sequences_with_titles_fast(q_path))
        s_recs_full = _read_all_sequences(s_path)
        q_recs = [(nm, sq) for nm, sq, _ in q_recs_full]
        s_recs = [(nm, sq) for nm, sq, _ in s_recs_full]
        s_read = s_recs if os.path.isfile(s_path) else None
        s_title_map = {nm: ti for nm, _, ti in s_recs_full}
        n_q_prot = max(1, len(q_recs))
        s_lens_arr = [max(1, len(seq)) for _, seq in s_recs]

        # Key queries by unique synthetic ID when duplicate qseqids exist so duplicate IDs never clobber!
        has_dup_q = (len({nm for nm, _ in q_recs}) != len(q_recs))
        inner_outfmt = (
            "qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qlen slen frames score n_fs"
            + (" qaln taln" if want_aln else "")
        )

        max_s_wins = max((1 + max(0, (len(seq) - FAST_WIN_NT + FAST_STRIDE_NT - 1) // FAST_STRIDE_NT) if len(seq) > FAST_WIN_NT else 1) for _, seq in s_recs) if s_recs else 1
        max_s_strands = 2 * max_s_wins
        max_hsps_tn = int(max_hsps)
        chain_only_tn = (max_hsps_tn == 1)
        inner_tn_hsps = max(8, 2 * max_s_wins, max_hsps_tn)
        q_batch_cap = max(1, min(n_q_prot, max(64, FAST_DEFAULT_CHUNK_NT // max(1, max_s_strands))))
        use_single_batch = (q_batch_cap >= n_q_prot) and (not has_dup_q)
        raw_tsv = td_p / "swapped.tsv"
        s_lens_np = np.asarray(s_lens_arr, dtype=np.int64)
        syn_to_qi: dict[str, int] = {}
        if use_single_batch:
            for qi_i, (nm_i, _) in enumerate(q_recs):
                syn_to_qi[nm_i] = qi_i
            q_fp = _file_fingerprint(q_path, "|mode=fast_tblastn_v2")
            q_idx = Path(query_db) if query_db else (td_p / "q.pxdb")
            if not _check_or_prepare_fast_cache(q_idx, q_fp, "fast_tblastn"):
                makedb_aa_only(q_path, q_idx, quiet=True)
                mf = json.loads((q_idx / "manifest.json").read_text())
                mf["source_fingerprint"] = q_fp
                mf["cache_kind"] = "fast_tblastn"
                (q_idx / "manifest.json").write_text(json.dumps(mf, indent=2) + "\n")
            res = fast_search(
                s_path, q_idx, out_tsv=raw_tsv, mode="blastx",
                genetic_code=genetic_code, evalue=evalue,
                max_target_seqs=max(int(max_target_seqs), n_q_prot), top_k=n_q_prot,
                max_hsps=inner_tn_hsps,
                outfmt=inner_outfmt,
                quiet=quiet,
                threads=threads,
                _allow_multi_target_per_window=True,
                _subject_lengths=s_lens_np,
                _exact_prefix=True,
                _chain_exons_only=chain_only_tn,
                _query_records=s_read,
            )
        else:
            res = {"n_queries": len(q_recs), "n_targets": len(s_recs), "n_dp_pairs": 0, "n_hits": 0}
            with open(raw_tsv, "wt") as _raw_out:
                for b_off in range(0, len(q_recs), q_batch_cap):
                    b_recs = q_recs[b_off : b_off + q_batch_cap]
                    b_fa = td_p / f"qb_{b_off}.faa"
                    with open(b_fa, "wt") as _bf:
                        for local_i, (nm_b, sq_b) in enumerate(b_recs):
                            qi_g = b_off + local_i
                            syn_nm = f"__pxq{qi_g}" if has_dup_q else nm_b
                            syn_to_qi[syn_nm] = qi_g
                            _bf.write(f">{syn_nm}\n{sq_b}\n")
                    b_idx = td_p / f"qidx_{b_off}.pxdb"
                    makedb_aa_only(b_fa, b_idx, quiet=True)
                    b_tsv = td_p / f"sw_{b_off}.tsv"
                    b_n = max(1, len(b_recs))
                    r_b = fast_search(
                        s_path, b_idx, out_tsv=b_tsv, mode="blastx",
                        genetic_code=genetic_code, evalue=evalue,
                        max_target_seqs=max(int(max_target_seqs), b_n), top_k=b_n,
                        max_hsps=inner_tn_hsps,
                        outfmt=inner_outfmt,
                        quiet=True,
                        threads=threads,
                        _allow_multi_target_per_window=True,
                        _subject_lengths=s_lens_np,
                        _exact_prefix=True,
                        _chain_exons_only=chain_only_tn,
                        _query_records=s_read,
                    )
                    res["n_dp_pairs"] += int(r_b.get("n_dp_pairs", 0))
                    with open(b_tsv, "rt") as _bi:
                        shutil.copyfileobj(_bi, _raw_out)

        by_qi: list[list[dict]] = [[] for _ in q_recs]
        with open(raw_tsv, "rt") as _raw_fh:
            for ln in _raw_fh:
                ln = ln.rstrip("\r\n")
                if not ln.strip():
                    continue
                c = ln.split("\t")
                ev_bx_s, bs_x, s_id, syn_q = c[0], c[1], c[2], c[3]
                qi_g = syn_to_qi.get(syn_q)
                if qi_g is None:
                    continue
                ev_tn = float(ev_bx_s)
                if ev_tn > evalue:
                    continue
                q_id = q_recs[qi_g][0]
                pid, alen, mm, go = c[4], int(c[5]), int(c[6]), int(c[7])
                ss, se, qs, qe = int(c[8]), int(c[9]), int(c[10]), int(c[11])
                bs_s = c[13]
                slen_nt, qlen_aa = int(c[14]), int(c[15])
                raw_sc = int(c[17]) if len(c) > 17 else None
                n_fs_i = int(c[18]) if len(c) > 18 else 0
                sfr = dna_frame(ss, se, slen_nt)
                fr_str = format_tblastn_frames(ss, se, slen_nt)
                qcov = min(100.0, 100.0 * (abs(qe - qs) + 1) / max(1, qlen_aa))
                scov = min(100.0, 100.0 * (abs(se - ss) + 1) / max(1, slen_nt))
                stitle = s_title_map.get(s_id, s_id)
                rd = {
                    "qseqid": q_id, "sseqid": s_id, "stitle": stitle, "salltitles": stitle,
                    "pident": pid, "length": alen, "mismatch": mm, "gapopen": go,
                    "qstart": qs, "qend": qe, "sstart": ss, "send": se,
                    "evalue": ev_tn, "bitscore": float(bs_x), **({"score": raw_sc} if raw_sc is not None else {}),
                    "qlen": qlen_aa, "slen": slen_nt, "qcovhsp": qcov, "scovhsp": scov,
                    "frames": fr_str, "qframe": 0, "sframe": sfr,
                    "n_fs": n_fs_i, "frameshifts": n_fs_i,
                    "_bs_fmt": bs_s,
                }
                if want_aln and len(c) >= 21:
                    # Swap inner (subject_dna -> query_protein) alignment strings to outer (query_protein -> subject_dna)!
                    attach_alignment_fields(rd, c[20], c[19])
                by_qi[qi_g].append(rd)

        from ._chaining import chain_cross_tile_hsps, keep_distinct
        def _cap_distinct_s(hs_sorted: list[dict], max_t: int) -> list[dict]:
            if max_t <= 0:
                return hs_sorted
            seen_s: set[str] = set()
            out_s: list[dict] = []
            for _d in hs_sorted:
                _sid = str(_d["sseqid"])
                if _sid not in seen_s:
                    if len(seen_s) >= max_t:
                        continue
                    seen_s.add(_sid)
                out_s.append(_d)
            return out_s

        def _chain_tn_hits(hs_in: list[dict]) -> list[dict]:
            if len(hs_in) <= 1:
                return hs_in
            by_s_tn: dict[str, list[dict]] = {}
            for _d in hs_in:
                by_s_tn.setdefault(str(_d["sseqid"]), []).append(_d)
            if all(len(v) <= 1 for v in by_s_tn.values()):
                return hs_in
            chained: list[dict] = []
            for _hlist in by_s_tn.values():
                if len(_hlist) > 1:
                    _ch = chain_cross_tile_hsps(_hlist, q_is_nuc=False)
                    _ch.sort(key=lambda x: (
                        float(x["evalue"]), -float(x["bitscore"]),
                        -(abs(int(x["send"]) - int(x["sstart"])) + 1),
                        min(int(x["sstart"]), int(x["send"])), min(int(x["qstart"]), int(x["qend"])),
                    ))
                    _s_out = keep_distinct(_ch, subject_only=True)
                    if len(_ch) < len(_hlist):
                        for _h in _s_out:
                            _h.pop("_bs_fmt", None)
                    if max_hsps_tn > 0:
                        chained.extend(_s_out[:max_hsps_tn])
                    else:
                        chained.extend(_s_out)
                else:
                    chained.extend(_hlist)
            return chained

        n_rows = 0
        if want_a3m:
            with A3MStreamWriter(out_tsv, keep_in_mem=False) as a3m_w:
                for qi_g, (q_id, q_seq) in enumerate(q_recs):
                    hs = _chain_tn_hits(by_qi[qi_g])
                    if not hs:
                        continue
                    hs.sort(key=lambda d: (float(d["evalue"]), -float(d["bitscore"]), str(d["sseqid"])))
                    hs = _cap_distinct_s(hs, max_target_seqs)
                    n_rows += len(hs)
                    a3m_w.write_block(q_id, build_protein_a3m_block(q_id, q_seq, hs))
        else:
            fout, close = _open_text_out(out_tsv)
            try:
                for qi_g in range(len(q_recs)):
                    hs = _chain_tn_hits(by_qi[qi_g])
                    if not hs:
                        continue
                    hs.sort(key=lambda d: (float(d["evalue"]), -float(d["bitscore"]), str(d["sseqid"])))
                    hs = _cap_distinct_s(hs, max_target_seqs)
                    if "qcovs" in cols:
                        populate_union_qcovs(hs)
                    for d in hs:
                        fout.write(_format_hit_row(cols, d))
                        n_rows += 1
            finally:
                if close:
                    fout.close()
        res["n_queries"] = len(q_recs)
        res["n_targets"] = len(s_recs)
        res["n_hits"] = n_rows
        return res


def fast_tblastx(
    query_nuc: str | Path,
    subject_nuc: str | Path,
    out_tsv: str | Path,
    genetic_code: int = 1,
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    subject_db: str | Path | None = None,
    outfmt: str | None = None,
    quiet: bool = False,
    threads: int | None = None,
    max_hsps: int = 0,
) -> dict:
    """Zero-torch fast CPU tblastx: 6-frame translated DNA -> 6-frame translated DNA (exact nt coords + fingerprinted cache)."""
    cols = _parse_outfmt(outfmt)
    want_a3m = is_a3m_outfmt(cols)
    want_aln = needs_alignment_cols(cols)
    if threads is not None:
        set_fast_cpu_threads(int(threads))
    codon_lut = get_codon_table(genetic_code)
    with tempfile.TemporaryDirectory(prefix="parallax_fast_tx_") as td:
        td_p = Path(td)
        q_path = _materialize_if_stdin(query_nuc, td_p, "query_stdin.fna")
        s_path = _materialize_if_stdin(subject_nuc, td_p, "subj_stdin.fna")
        q_recs = list(iter_sequences_fast(q_path))
        s_recs_full = list(iter_sequences_with_titles_fast(s_path))
        s_title_map = {nm: ti for nm, _, ti in s_recs_full}
        has_dup_q = (len({nm for nm, _ in q_recs}) != len(q_recs))
        if has_dup_q:
            q_syn_path = td_p / "q_syn.fna"
            with open(q_syn_path, "wt") as _qf:
                for qi_i, (_, sq_i) in enumerate(q_recs):
                    _qf.write(f">__pxq{qi_i}\n{sq_i}\n")
            syn_to_qi = {f"__pxq{qi_i}": qi_i for qi_i in range(len(q_recs))}
            q_search_path = q_syn_path
        else:
            syn_to_qi = {nm_i: qi_i for qi_i, (nm_i, _) in enumerate(q_recs)}
            q_search_path = q_path

        s_fp = _file_fingerprint(s_path, f"|gc={genetic_code}|mode=fast_tblastx_v4")
        s_idx_p = Path(subject_db) if subject_db else (td_p / "s.pxdb")
        meta_json_p = s_idx_p / "tblastx_frame_meta.json"
        cache_valid = _check_or_prepare_fast_cache(s_idx_p, s_fp, "fast_tblastx") and meta_json_p.is_file()

        if cache_valid:
            loaded_m = json.loads(meta_json_p.read_text())
            frame_meta: dict[str, tuple[str, int, bool, int, int, int, bool]] = {
                k: (v[0], int(v[1]), bool(v[2]), int(v[3]), int(v[4]) if len(v) > 4 else 0, int(v[5]) if len(v) > 5 else int(v[1]), bool(v[6]) if len(v) > 6 else False)
                for k, v in loaded_m.items()
            }
            any_tiled_subj = any((v[5] - v[4]) < v[1] for v in frame_meta.values())
        else:
            frame_meta = {}
            any_tiled_subj = False
            s_faa = td_p / "subj_6f.faa"
            with open(s_faa, "w") as fout:
                for s_idx, (nm, seq, _) in enumerate(s_recs_full):
                    sb = seq.upper().encode("ascii", "replace")
                    s_nt = len(sb)
                    flip = sb.translate(_RC_TRANS)[::-1]
                    rc_first = flip < sb
                    ordered = flip if rc_first else sb
                    w_spans = _window_spans(s_nt, FAST_WIN_NT, FAST_STRIDE_NT)
                    multi_w = len(w_spans) > 1
                    if multi_w:
                        any_tiled_subj = True
                    for w_i, (left, right) in enumerate(w_spans):
                        w_sb = ordered[left:right]
                        for is_rc, tag, strand in ((False, "f", w_sb), (True, "r", w_sb.translate(_RC_TRANS)[::-1])):
                            aa3 = _dna_to_3frame_interleaved(strand, codon_lut)
                            for f_i in range(3):
                                sub = aa3[f_i::3]
                                if len(sub) >= 12:
                                    syn_id = f"__pxs{s_idx}_w{w_i}_{tag}{f_i}" if multi_w else f"__pxs{s_idx}_{tag}{f_i}"
                                    frame_meta[syn_id] = (nm, s_nt, is_rc, f_i, left, right, rc_first)
                                    fout.write(f">{syn_id}\n{_u8_to_protein_str(sub)}\n")
            makedb_aa_only(s_faa, s_idx_p, quiet=True)
            mf = json.loads((s_idx_p / "manifest.json").read_text())
            mf["source_fingerprint"] = s_fp
            mf["cache_kind"] = "fast_tblastx"
            (s_idx_p / "manifest.json").write_text(json.dumps(mf, indent=2) + "\n")
            meta_json_p.write_text(json.dumps(frame_meta))

        raw_tsv = td_p / "tx_raw.tsv"
        tx_max_t = max(1, min(len(frame_meta), max(int(max_target_seqs) * 6, 512)))
        inner_outfmt = (
            "qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qlen slen frames score n_fs"
            + (" qaln taln" if want_aln else "")
        )
        max_q_wins = max((1 + max(0, (len(seq) - FAST_WIN_NT + FAST_STRIDE_NT - 1) // FAST_STRIDE_NT) if len(seq) > FAST_WIN_NT else 1) for _, seq in q_recs) if q_recs else 1
        max_hsps_tx = int(max_hsps)
        chain_only_tx = (max_hsps_tx == 1)
        inner_tx_hsps = max(8, 2 * max_q_wins, max_hsps_tx)
        res = fast_search(
            q_search_path, s_idx_p, out_tsv=raw_tsv, mode="blastx",
            genetic_code=genetic_code, evalue=evalue,
            max_target_seqs=tx_max_t,
            max_hsps=inner_tx_hsps,
            outfmt=inner_outfmt,
            quiet=quiet,
            threads=threads,
            _exact_prefix=True,
            _allow_peer_transfer=(not any_tiled_subj),
            _emit_aln_ops=want_a3m,
            _chain_exons_only=chain_only_tx,
        )
        from ._chaining import chain_cross_tile_hsps, keep_distinct
        per_pair_tx: dict[tuple[int, str], list[dict]] = {}
        with open(raw_tsv, "rt") as _raw_fh:
            for ln in _raw_fh:
                ln = ln.rstrip("\r\n")
                if not ln.strip():
                    continue
                c = ln.split("\t")
                ev_x, bs_x, syn_q, syn_id = c[0], c[1], c[2], c[3]
                qi_g = syn_to_qi.get(syn_q)
                meta = frame_meta.get(syn_id)
                if qi_g is None or meta is None:
                    continue
                q_id = q_recs[qi_g][0]
                pid, alen, mm, go = c[4], int(c[5]), int(c[6]), int(c[7])
                qs, qe = int(c[8]), int(c[9])
                ss_aa_s, se_aa_s = int(c[10]), int(c[11])
                qlen_i = int(c[14])
                raw_sc = int(c[17]) if len(c) > 17 else None
                n_fs_i = int(c[18]) if len(c) > 18 else 0
                orig_s, s_nt, s_rc, f_i, left_nt, right_nt, rc_first = meta
                ts0 = ss_aa_s - 1
                te0 = se_aa_s - 1
                if not s_rc:
                    c_start = left_nt + f_i + ts0 * 3 + 1
                    c_end = min(s_nt, left_nt + f_i + te0 * 3 + 3)
                else:
                    c_start = right_nt - (f_i + ts0 * 3)
                    c_end = max(1, right_nt - (f_i + te0 * 3 + 2))
                if rc_first:
                    sstart_nt = s_nt + 1 - c_start
                    send_nt = s_nt + 1 - c_end
                else:
                    sstart_nt = c_start
                    send_nt = c_end
                qfr_i = dna_frame(qs, qe, qlen_i)
                sfr_i = dna_frame(sstart_nt, send_nt, s_nt)
                fr_str = format_tblastx_frames(qs, qe, qlen_i, sstart_nt, send_nt, s_nt)
                qcov = min(100.0, 100.0 * (abs(qe - qs) + 1) / max(1, qlen_i))
                scov = min(100.0, 100.0 * (abs(send_nt - sstart_nt) + 1) / max(1, s_nt))
                ev = float(ev_x); bs = float(bs_x)
                stitle = s_title_map.get(orig_s, orig_s)
                rd = {
                    "qseqid": q_id, "sseqid": orig_s, "stitle": stitle, "salltitles": stitle,
                    "pident": pid, "length": alen, "mismatch": mm, "gapopen": go,
                    "qstart": qs, "qend": qe, "sstart": sstart_nt, "send": send_nt,
                    "evalue": ev, "bitscore": bs, **({"score": raw_sc} if raw_sc is not None else {}),
                    "qlen": qlen_i, "slen": s_nt, "qcovhsp": qcov, "scovhsp": scov,
                    "frames": fr_str, "qframe": qfr_i, "sframe": sfr_i,
                    "n_fs": n_fs_i, "frameshifts": n_fs_i,
                }
                if want_aln and len(c) >= 21:
                    attach_alignment_fields(rd, c[19], c[20])
                    if want_a3m and len(c) >= 22 and c[21]:
                        rd["_aln_ops"] = np.fromiter((ord(ch) - 48 for ch in c[21]), dtype=np.uint8, count=len(c[21]))
                if ev > evalue:
                    continue
                per_pair_tx.setdefault((qi_g, orig_s), []).append(rd)

        by_qi: list[list[dict]] = [[] for _ in q_recs]
        for (qi_g, _orig_s), h_list in per_pair_tx.items():
            ch = chain_cross_tile_hsps(h_list, q_is_nuc=True) if len(h_list) > 1 else h_list
            ch.sort(key=lambda x: (
                float(x["evalue"]), -float(x["bitscore"]),
                -(abs(int(x["qend"]) - int(x["qstart"])) + 1),
                min(int(x["qstart"]), int(x["qend"])), min(int(x["sstart"]), int(x["send"])),
            ))
            s_clean = keep_distinct(ch)
            if s_clean:
                by_qi[qi_g].extend(s_clean[:max_hsps_tx] if max_hsps_tx > 0 else s_clean)

        def _cap_distinct_tx(hs_sorted: list[dict], max_t: int) -> list[dict]:
            if max_t <= 0:
                return hs_sorted
            seen_s: set[str] = set()
            out_s: list[dict] = []
            for _d in hs_sorted:
                _sid = str(_d["sseqid"])
                if _sid not in seen_s:
                    if len(seen_s) >= max_t:
                        continue
                    seen_s.add(_sid)
                out_s.append(_d)
            return out_s

        n_rows = 0
        if want_a3m:
            with A3MStreamWriter(out_tsv, keep_in_mem=False) as a3m_w:
                for qi_g, (q_id, q_dna) in enumerate(q_recs):
                    hs = by_qi[qi_g]
                    if not hs:
                        continue
                    hs.sort(key=lambda d: (float(d["evalue"]), -float(d["bitscore"]), str(d["sseqid"])))
                    hs = _cap_distinct_tx(hs, max_target_seqs)
                    n_rows += len(hs)
                    for loc_tag, blk_s in build_blastx_a3m_blocks(q_id, q_dna, hs, genetic_code=genetic_code):
                        a3m_w.write_block(loc_tag, blk_s)
        else:
            fout, close = _open_text_out(out_tsv)
            try:
                for qi_g in range(len(q_recs)):
                    hs = by_qi[qi_g]
                    if not hs:
                        continue
                    hs.sort(key=lambda d: (float(d["evalue"]), -float(d["bitscore"]), str(d["sseqid"])))
                    hs = _cap_distinct_tx(hs, max_target_seqs)
                    if "qcovs" in cols:
                        populate_union_qcovs(hs)
                    for d in hs:
                        fout.write(_format_hit_row(cols, d))
                        n_rows += 1
            finally:
                if close:
                    fout.close()
        res["n_hits"] = n_rows
        return res


def _fit_reflections(z: np.ndarray, exposure: np.ndarray) -> tuple[float, float]:
    """Unselected pair maxima, with a separate placement exposure per pair."""
    if not len(z) or not np.all(np.isfinite(z)) or not np.all(exposure > 0):
        raise ValueError("Invalid reflected controls")
    centered = z - z.min()
    mean = centered.mean()
    if mean <= 0:
        raise ValueError("No variation in reflected controls")

    def score(rate):
        w = exposure * _exp(-rate * centered)
        return 1 / rate - mean + np.sum(centered * w) / w.sum()

    # The derivative is -rate**-2 minus a weighted variance. Bracket the
    # unique positive root and bisect until the endpoints are adjacent.
    lo, hi = 0.0, 1.0 / mean
    while score(hi) > 0:
        hi *= 2
    while True:
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            break
        if score(mid) > 0:
            lo = mid
        else:
            hi = mid
    scale = len(z) * math.exp(mid * z.min()) / np.sum(exposure * _exp(-mid * centered))
    return float(mid), float(scale)


def _fit_null_pairs_per_target_exact(
    n_queries: int,
    pair_qi: np.ndarray,
    pair_z: np.ndarray,
    pair_tlen: np.ndarray,
    q_aa_lens: np.ndarray,
    db_tot_aa: int,
    n_targets_db: int,
    is_protein: bool,
    h_ent: float = _UNGAPPED_H,
) -> tuple[float, float]:
    """Conditional upper-half fit with the same length correction as search.

    Let U=max_t(rate*score_t-log A_t(K)) for each query. Under the null,
    Pr(U<=u)=exp(-K exp(-u)); at its median m, K exp(-m)=log(2).
    Solve this location equation and the conditional excess score equation
    jointly because A and the identity of each winner depend on K.
    """
    group = np.asarray(pair_qi, dtype=np.int64)
    z = np.asarray(pair_z, dtype=np.float64)
    tl = np.asarray(pair_tlen, dtype=np.float64)
    ql = np.asarray(q_aa_lens, dtype=np.float64)
    if not len(z) or not np.all(np.isfinite(z)):
        raise ValueError("Missing or non-finite null scores")
    if np.any(np.diff(group) < 0):
        order = np.argsort(group, kind="stable")
        group, z, tl = group[order], z[order], tl[order]
    starts = np.flatnonzero(np.r_[True, np.diff(group) != 0])
    observed = group[starts]
    if 2 * len(observed) <= n_queries:
        raise ValueError("Too few query maxima: the null median is censored")
    ln2 = math.log(2.0)

    def log_area(q, t, scale):
        return _log(_pair_bonferroni_area_vec(q, t, db_tot_aa, n_targets_db, scale, h_ent, is_protein))

    def equations(par):
        rate, scale = _exp(par)
        u = rate * z - log_area(ql[group], tl, scale)
        best = np.full(n_queries, -np.inf)
        best[observed] = np.maximum.reduceat(u, starts)
        which = np.flatnonzero(u == best[group])
        winners = which[np.r_[True, np.diff(group[which]) != 0]]
        # Missing queries remain in the lower half. Only differentiate
        # the winning exposures, then order the maxima at the current fit.
        du = np.zeros((n_queries, 2))
        du[observed, 0] = rate * z[winners]
        h = np.cbrt(np.finfo(float).eps)
        q, t = ql[observed], tl[winners]
        du[observed, 1] = (log_area(q, t, scale * math.exp(-h)) - log_area(q, t, scale * math.exp(h))) / (2 * h)
        order = np.argsort(best, kind="stable")
        mid = order[(n_queries - 1) // 2 : n_queries // 2 + 1]
        m, dm = best[mid].mean(), du[mid].mean(0)
        upper = best >= m
        x, dx = best[upper] - m, du[upper] - dm
        tail = ln2 * _exp(-x)
        residual = np.array([math.log(ln2) + m - par[1], 1 + np.mean(x * (tail - 1))])
        jacobian = np.array([dm - [0.0, 1.0], np.mean(dx * (tail * (1 - x) - 1)[:, None], axis=0)])
        return residual, jacobian

    par = np.array([math.log(_B62_LAM_REF), -math.log(db_tot_aa)])
    residual, jac = equations(par)
    for _it_nl in range(200):
        if np.max(np.abs(residual)) <= np.sqrt(np.finfo(float).eps):
            break
        # This is always a 2 × 2 system. Keep its solve BLAS-independent.
        (a, b), (c, d) = jac
        det = a * d - b * c
        if not det:
            raise ArithmeticError("Singular conditional likelihood Jacobian")
        x, y = residual
        direction = np.array([d * x - b * y, a * y - c * x]) / det
        if not np.all(np.isfinite(direction)):
            raise ArithmeticError("Invalid conditional likelihood gradient")
        while True:
            trial = par - direction
            if np.array_equal(trial, par):
                raise ArithmeticError("No convergent conditional fit to the supplied null sample")
            if np.max(np.abs(trial)) < math.log(np.finfo(float).max):
                new, deriv = equations(trial)
                if math.hypot(*new) < math.hypot(*residual):
                    break
            direction *= 0.5
        par, residual, jac = trial, new, deriv
    else:
        raise ArithmeticError("Conditional likelihood fit did not converge within 200 iterations")
    if not np.all(np.isfinite(residual)):
        raise ArithmeticError("Non-finite conditional likelihood")
    return math.exp(par[0]), math.exp(par[1])


def _development_alignment(query, idx, lib, use_prefilter):
    if use_prefilter:
        rows = _nominate(query, idx, lib)
        if rows is None:
            raise ValueError("No candidate alignment in development sample")
        return _align_nominations(lib, query, _materialize(idx, lib, rows))
    # Small exhaustive reference: no seed selection or approximate band.
    # One physical block, created below, contains the complete sample.
    (bd,) = idx.block_dirs
    off = np.load(bd / "t_offsets.npy", mmap_mode="r")
    aa = np.load(bd / "t_aa.npy", mmap_mode="r")
    ns, nt = len(query.q_offsets) - 1, len(off) - 1
    q = np.repeat(np.arange(ns, dtype=np.int32), nt)
    t = np.tile(np.arange(nt, dtype=np.int32), ns)
    anchor = np.zeros(len(q), np.int32)
    band = max(int(np.diff(off).max()), int(query.q_lens_aa.max()) + 1)
    return _align_nominations(lib, query, (q, t, anchor, anchor, off, aa, [], None), band)


def calibrate_fast_b62(
    fasta_path: str | Path,
    n_targets: int = 2000,
    n_queries: int = 500,
    seed: int = 4242,
    use_prefilter: bool = True,
) -> dict:
    """Refit the direct, pre-profile score on disjoint reversed development queries.

    First estimate the reflected background on *permuted* target assignments,
    preserving the observed length distribution. Estimate the corrected score
    distribution on the original target assignments using one maximum per
    query, including missing maxima as censored observations. This is an
    empirical tail approximation. The rediscovery profile is not a source of
    calibration labels; test the complete procedure on independent controls.
    Set use_prefilter=False only to run the small quadratic reference.
    """
    lib = _load_seqcpu_lib()
    recs = list(iter_sequences_fast(fasta_path))
    if n_targets < 1 or n_queries < 2 or n_targets + n_queries > len(recs):
        raise ValueError("Need disjoint nonempty target and query samples from the development corpus")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(recs))
    targets = [recs[i] for i in perm[:n_targets]]
    queries = [recs[i] for i in perm[n_targets : n_targets + n_queries]]

    # Keep the source protocol's development lengths and random codon law.
    bases = "ACGT"
    words = [[] for _ in range(20)]
    for k, aa in enumerate(get_codon_table(1)[:64]):
        if aa < 20:
            words[aa].append(bases[k >> 4] + bases[(k >> 2) & 3] + bases[k & 3])

    def translate(s):
        return "".join(
            words[x][int(rng.integers(len(words[x])))] if x < 20 else "NNN" for x in _protein_str_to_u8(s)
        )

    def estimate(idx, mode):
        protein = mode == "blastp"
        if protein:
            sample = [(name, s[:400][::-1]) for name, s in queries]
        else:
            lengths = (50, 120, 220, 350)
            sample = [
                (name, translate(s[: lengths[i % len(lengths)]][::-1])) for i, (name, s) in enumerate(queries)
            ]
        query = _query_columns(sample, mode, 1)
        a = _development_alignment(query, idx, lib, use_prefilter)
        group = query.strand_to_q[a.pq]
        ql = query.q_lens_aa
        span = np.minimum(ql[group], (a.local_len.astype(float) + query.q_stride - 1) / query.q_stride)
        ratio = _solve_b62_mgf_ratio_cpp(
            a.pq,
            a.pt,
            a.p_qoff,
            a.p_qlen,
            query.q_offsets,
            query.q_aa_flat,
            a.t_offsets,
            a.t_aa,
            protein,
        )

        def reflected(t):
            return _reflected_scores(
                lib,
                a.pq,
                t,
                a.local_off,
                a.local_len,
                query.q_offsets,
                query.q_aa_flat,
                query.q_stride,
                a.t_offsets,
                a.t_aa,
                np.zeros(len(t), np.int32),
            )

        shuffled = np.random.default_rng(seed).permutation(len(a.pt))
        lr, kr = _fit_reflections(reflected(a.pt[shuffled]), span * a.tl_full[shuffled])
        mu = _log(np.maximum(1.0, kr * span * a.tl_full)) / lr
        z = (ratio / a.tau) * (a.sc_fwd - np.logaddexp(0.0, lr * (reflected(a.pt) - mu)) / lr)
        lam, scale = _fit_null_pairs_per_target_exact(
            n_queries,
            group,
            z,
            a.tl_full,
            ql,
            idx.total_aa,
            idx.total_targets,
            protein,
        )
        return {"lam0": lam, "K0": scale, "h_entropy": _UNGAPPED_H, "lam_rev": lr, "K_rev": kr}

    with tempfile.TemporaryDirectory(prefix="sequence_calibration_") as wd:
        fasta = Path(wd) / "targets.faa"
        with fasta.open("wt") as out:
            for name, seq in targets:
                print(">" + name, seq, sep="\n", file=out)
        root = Path(wd) / "index"
        makedb_aa_only(fasta, root, block_aa_limit=sum(len(s) for _, s in targets) + 1, quiet=True)
        idx = FastAAIndex(root)
        return {"method": FAST_CAL_METHOD, **{mode: estimate(idx, mode) for mode in ("blastp", "blastx")}}
