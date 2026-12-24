"""PARALLAX Fast CPU Mode (`--fast`): zero-neural-encoder, zero-torch sequence-only search & indexing.

- Imports strictly Python stdlib + numpy + ctypes (zero torch, transformers, or numba).
- Reuses `t_aa.npy` directly from any full ProstT5 `.pxdb` index with zero rebuild, or builds
  lightweight `aa_only` `.pxdb` indexes (~1.08 B/res, ~220 MB for Swiss-Prot in seconds).
- Portable native engine (ABI v7 with additive projection and profile exports).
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
import json
import math
import os
import secrets
import shutil
import struct
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Iterator, NamedTuple

import numpy as np

from .tables import AA_BG_PROBS, BLOSUM62_NATS, get_codon_table

SEQCPU_ABI_VERSION = 8
FAST_CAL_METHOD = "sequence_b62_projective_excess"
FAST_GO = 11
FAST_GE = 1
FAST_FS = FAST_GO
FAST_STOP_PEN = -4
HALFBIT_TO_NAT = math.log(2.0) / 2.0
_AA_TO_R11_NP = np.array([6, 9, 3, 3, 1, 7, 10, 0, 2, 0, 0, 4, 8, 4, 2, 5, 5, 0, 1, 1], dtype=np.int32)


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
        if np.sum(p * np.exp(mid * b)) > 1:
            hi = mid
        else:
            lo = mid
    alt = p * np.exp(mid * b)
    H = float(mid * np.sum(b * alt))
    left = -int(b.min())
    pm = np.bincount((b + left).ravel(), weights=p.ravel())
    qm = np.bincount((b + left).ravel(), weights=alt.ravel())
    wp = wq = np.ones(1)
    total, steps = 0.0, 0
    while True:
        wp = np.convolve(wp, pm)
        wq = np.convolve(wq, qm)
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
    alt = (p[same] * np.exp(_UNGAPPED_LAMBDA * b[same])).sum()
    return math.ceil(7 * math.log(alt / null) / _UNGAPPED_LAMBDA)


# Seven projective lines, with one common leading residue.
FAST_N_SHAPES = 7
FAST_DIAG_WIN = 48  # retained for callers of the earlier two-hit ABI
FAST_XDROP = 16
FAST_TOP_K = 128
FAST_HALF_BAND = 48

# Long-contig overlapping windowing & bounded streaming chunks (matches default engine.py)
FAST_WIN_NT = 12_000
FAST_STRIDE_NT = 9_000
FAST_DEFAULT_CHUNK_NT = 5_000_000
FAST_DEFAULT_CHUNK_AA = 1_666_666

_DEFAULT_OUTFMT = [
    "qseqid", "sseqid", "pident", "length", "mismatch", "gapopen",
    "qstart", "qend", "sstart", "send", "evalue", "bitscore",
]
_VALID_OUTFMT_COLS = set(_DEFAULT_OUTFMT) | {"qlen", "slen", "qcovhsp", "frames"}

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


def _parse_outfmt(outfmt: str | None) -> list[str]:
    if not outfmt:
        return list(_DEFAULT_OUTFMT)
    toks = outfmt.strip().split()
    if toks and toks[0] == "6":
        toks = toks[1:]
    if not toks:
        return list(_DEFAULT_OUTFMT)
    bad = [t for t in toks if t not in _VALID_OUTFMT_COLS]
    if bad:
        raise ValueError(f"Unsupported --outfmt column(s): {', '.join(bad)}. Supported: {', '.join(sorted(_VALID_OUTFMT_COLS))}")
    return toks


def _candidate_lib_paths(stem: str) -> list[Path]:
    here = Path(__file__).resolve().parent
    exts = (".dylib", ".so") if sys.platform == "darwin" else (".so",)
    out: list[Path] = []
    for ext in exts:
        out.append(here / f"{stem}{ext}")
        out.append(here / "_native" / f"{stem}{ext}")
    cache = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "parallax" / "native"
    for ext in exts:
        out.append(cache / f"{stem}{ext}")
    return out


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
        lib.fast_cpu_local_alignment.argtypes = [
            _L, _P, _P, _P, _P, _P, _P, _I, _P, _P, _I, _I, _I, _I, _I, _P, _P, _P, _P, _P,
        ]
        lib.fast_cpu_local_alignment.restype = None
        lib.fast_cpu_tie_codes.argtypes = [_L, _P, _P, _P]
        lib.fast_cpu_tie_codes.restype = None
        lib.fast_cpu_prefilter_evidence.argtypes = [
            _L, _P, _P, _I, _L, _P, _P, _I, _I, _I, _I, _I, _P, _P, _P, _D, _P, _D, _P, _P, _P, _P, _P,
        ]
        lib.fast_cpu_prefilter_evidence.restype = None
        lib.fast_cpu_merge_anchors.argtypes = [_L, _I, _P] + [_P]*15
        lib.fast_cpu_merge_anchors.restype = None
        lib.fast_cpu_gather_targets.argtypes = [_L, _L, _P, _P, _P, _P, _P]
        lib.fast_cpu_gather_targets.restype = None
        lib.fast_cpu_projection_posterior.argtypes = [
            _L, _P, _P, _P, _P, _P, _P, _I, _P, _P, _I, _I, _I, _I, _I, _P, _P, _P, _P,
        ]
        lib.fast_cpu_projection_posterior.restype = None
        lib.fast_cpu_peer_delta.argtypes = [
            _L, _P, _P, _P, _P, _P, _P, _I, _P, _P, _I, _I, _I, _I, _I, _P, _P, _P,
        ]
        lib.fast_cpu_peer_delta.restype = None
        lib.fast_cpu_sw_b62_reflected_stop.argtypes = lib.fast_cpu_sw_b62_batch_stop.argtypes
        lib.fast_cpu_sw_b62_reflected_stop.restype = None
        lib.fast_cpu_b62_mgf_two_sided.argtypes = [
            _L, _L, _L, _I, _P, _P, _P, _P, _P, _P, _P,
            _P, _P, _P, _P, _P, _P, _D, _D, _I, _P,
        ]
        lib.fast_cpu_b62_mgf_two_sided.restype = None
        lib.fast_cpu_set_force_scalar.argtypes = [_I]
        lib.fast_cpu_set_force_scalar.restype = None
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


def _open_text_in(path: str | Path):
    if str(path) == "-":
        return sys.stdin, False
    p = Path(path)
    if p.suffix.lower() == ".gz":
        return gzip.open(p, "rt"), True
    return open(p, "rt"), True


def _open_text_out(path: str | Path):
    if str(path) == "-":
        return sys.stdout, False
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".gz":
        return gzip.open(p, "wt"), True
    return open(p, "wt"), True


def _parse_header_name(header_body: str, rec_idx: int) -> str:
    parts = header_body.strip().split()
    return parts[0] if parts else f"seq_{rec_idx}"


def iter_sequences_fast(path: str | Path, strict_format: bool = False) -> Iterator[tuple[str, str]]:
    f, close = _open_text_in(path)
    rec_idx = 0
    saw_nonempty = False
    try:
        name = None
        buf: list[str] = []
        while True:
            line = f.readline()
            if not line:
                break
            stripped = line.strip()
            if not stripped:
                continue
            saw_nonempty = True
            if name is None:
                c0 = stripped[0]
                if c0 == ">":
                    name = _parse_header_name(stripped[1:], rec_idx)
                    rec_idx += 1
                    buf = []
                elif c0 == "@":
                    fq_name = _parse_header_name(stripped[1:], rec_idx)
                    rec_idx += 1
                    seq_parts: list[str] = []
                    while True:
                        s_ln = f.readline()
                        if not s_ln:
                            break
                        s_st = s_ln.strip()
                        if s_st.startswith("+"):
                            break
                        seq_parts.append(s_st)
                    seq = "".join(seq_parts)
                    q_need = len(seq)
                    q_got = 0
                    while q_got < q_need:
                        q_ln = f.readline()
                        if not q_ln:
                            break
                        q_got += len(q_ln.strip())
                    yield fq_name, seq
                elif strict_format:
                    raise ValueError(f"Input {path} is not valid FASTA/FASTQ (unexpected line starting with {c0!r}).")
            else:
                if stripped[0] == ">":
                    yield name, "".join(buf)
                    name = _parse_header_name(stripped[1:], rec_idx)
                    rec_idx += 1
                    buf = []
                else:
                    buf.append(stripped)
        if name is not None:
            yield name, "".join(buf)
        elif strict_format and saw_nonempty and rec_idx == 0:
            raise ValueError(f"Input {path} contains no FASTA/FASTQ records.")
    finally:
        if close:
            f.close()


def _iter_query_chunks(
    path: str | Path, max_chars: int, slots: int = 0, translated: bool = False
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
    for nm, seq in iter_sequences_fast(path):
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
    # Read & validate all input sequences BEFORE modifying any existing index directory!
    from itertools import accumulate

    # The uint8 lookup is also a byte translation table. Keep each payload
    # as bytes for both the digest and the eventual file, without an array per item.
    table = _AA_ASCII_LUT.tobytes()
    items: list[tuple[bytes, int, str, bytes]] = []
    for name, seq in iter_sequences_fast(fasta_path, strict_format=True):
        data = seq.encode("ascii", "replace").translate(table)
        h = hashlib.blake2b(data, digest_size=8).digest()
        items.append((h, len(data), name, data))

    out = Path(out_dir)
    if (out / "blocks").exists() and not (out / "manifest.json").is_file():
        raise ValueError(
            f"Directory {out} already contains a 'blocks/' entry without a PARALLAX manifest.json. "
            "Refusing to overwrite an unrelated directory; pass a dedicated index path."
        )
    if len(items) == 0 and (out / "manifest.json").is_file():
        old_man = json.loads((out / "manifest.json").read_text())
        if int(old_man.get("total_targets", 0)) > 0:
            raise ValueError(
                f"Refusing to overwrite non-empty index {out} with empty input {fasta_path}. "
                "Remove the existing directory explicitly if you intend to create an empty index."
            )

    items.sort(key=lambda x: (x[0], x[1], x[2]))
    # Create output directory via normal mkdir (respects umask, preserves symlinks, `.`, read-only parents, and bystander files!)
    out.mkdir(parents=True, exist_ok=True)
    tok = f"{os.getpid()}_{secrets.token_hex(6)}"
    stage = out / f".pxdb_stage_{tok}"
    stage.mkdir(exist_ok=False)
    old_blocks = out / f".blocks.old.{tok}"
    moved_old = False

    try:
        (stage / "blocks").mkdir(parents=True, exist_ok=True)
        total_targets = len(items)
        total_aa = sum(x[1] for x in items)
        n_blocks = 0
        cur_start = 0
        while cur_start < total_targets or (total_targets == 0 and n_blocks == 0):
            cur_aa = 0
            cur_end = cur_start
            while cur_end < total_targets and (cur_end == cur_start or cur_aa + items[cur_end][1] <= block_aa_limit):
                cur_aa += items[cur_end][1]
                cur_end += 1
            sub = items[cur_start:cur_end]
            bdir = stage / "blocks" / f"b{n_blocks:04d}"
            bdir.mkdir(parents=True, exist_ok=True)
            n_b = len(sub)
            ends = accumulate((x[1] for x in sub), initial=0)
            offsets = np.fromiter(ends, dtype=np.int64, count=n_b + 1)
            np.save(bdir / "t_offsets.npy", offsets)
            # The NPY payload is a single contiguous vector. Write its pieces
            # with no separators instead of allocating and copying a whole block.
            with (bdir / "t_aa.npy").open("wb", buffering=1 << 17) as fp:
                np.lib.format.write_array_header_1_0(fp, {
                    "descr": np.dtype(np.uint8).str, "fortran_order": False,
                    "shape": (int(offsets[-1]),),
                })
                fp.writelines(x[3] for x in sub)
            (bdir / "names.txt").write_text("\n".join(x[2] for x in sub) + ("\n" if sub else ""))
            (bdir / "block_meta.json").write_text(json.dumps({
                "block_id": n_blocks, "n_targets": n_b, "total_aa": int(offsets[-1]), "mode": "aa_only",
            }, indent=2) + "\n")
            (bdir / ".done").write_text("ok\n")
            n_blocks += 1
            cur_start = cur_end
            if total_targets == 0:
                break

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
        if float(np.sum(p * np.exp(mid * M))) > 1:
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
    uq_idx, uq_off, uq_len, inv_q64 = _unique_query_windows(pq, po, pl)
    uniq_t, inv_t = np.unique(pt.astype(np.int64), return_inverse=True)

    inv_t64 = np.ascontiguousarray(inv_t, dtype=np.int64)
    uniq_t64 = np.ascontiguousarray(uniq_t, dtype=np.int64)
    qo64 = np.ascontiguousarray(q_offsets, dtype=np.int64)
    to64 = np.ascontiguousarray(t_offsets, dtype=np.int64)
    qa8 = np.ascontiguousarray(q_aa, dtype=np.uint8)
    ta8 = np.ascontiguousarray(t_aa, dtype=np.uint8)
    b62_64 = np.ascontiguousarray(BLOSUM62_NATS, dtype=np.float64)
    bg64 = np.ascontiguousarray(AA_BG_PROBS, dtype=np.float64)
    out = np.empty(P, dtype=np.float32)

    lib.fast_cpu_b62_mgf_two_sided(
        P, len(uq_idx), len(uniq_t64), len(_LAM_GRID_EVO),
        _ptr(inv_q64), _ptr(inv_t64),
        _ptr(uq_idx), _ptr(uq_off), _ptr(uq_len), _ptr(qo64), _ptr(qa8),
        _ptr(uniq_t64), _ptr(to64), _ptr(ta8),
        _ptr(b62_64), _ptr(bg64), _ptr(_LAM_GRID_EVO),
        float(_B62_LAM_REF), 1.0, int(is_protein), _ptr(out),
    )
    return out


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


def _clamped_exp_ev(scale: np.ndarray, ex: np.ndarray) -> np.ndarray:
    """Float64 E-value underflowing to exact 0.0 for ex > 700 (matches evalue.py::clamped_exp_evalue)."""
    return np.where(ex > 700.0, 0.0, scale * np.exp(-np.minimum(700.0, ex)))


def _pair_bonferroni_area_vec(
    q_aa_len: np.ndarray,
    t_aa_len: np.ndarray,
    db_aa: float,
    n_targets: int,
    K: float,
    h_ent: float,
    is_protein: bool,
) -> np.ndarray:
    """Exact per-target Bonferroni edge-corrected effective search area matching evalue.py:518."""
    n_str = 1.0 if is_protein else 2.0
    L_fr = np.maximum(1.0, q_aa_len)
    lh = np.maximum(0.0, np.log(np.maximum(1.0, K * (n_str * L_fr) * max(1.0, db_aa))) / max(1e-6, h_ent))
    lq_e = n_str * _smooth_eff_len_vec(L_fr, lh) * float(max(1, n_targets))
    lt_e = _smooth_eff_len_vec(np.maximum(1.0, t_aa_len), lh)
    return np.maximum(1e-12, lq_e * lt_e)


def _format_hit_row(cols: list[str], rec: dict) -> str:
    return "\t".join(str(rec[c]) for c in cols) + "\n"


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
    panel_k=FAST_TOP_K,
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
    code = np.empty(size, np.uint64)
    lengths = np.empty(size, np.int64)
    blocks = []
    names = []
    first = 0
    for bd in idx.block_dirs:
        off = np.load(bd / "t_offsets.npy", mmap_mode="r")
        aa = np.load(bd / "t_aa.npy", mmap_mode="r")
        labels = (bd / "names.txt").read_text().splitlines()
        last = first + len(labels)
        if (
            off.dtype != np.int64
            or aa.dtype != np.uint8
            or off.ndim != 1
            or aa.ndim != 1
            or not off.flags.c_contiguous
            or not aa.flags.c_contiguous
            or last > size
            or len(off) != len(labels) + 1
            or off[0] != 0
            or off[-1] != len(aa)
        ):
            raise ValueError("Inconsistent sequence index")
        lengths[first:last] = np.diff(off)
        if np.any(lengths[first:last] < 0) or np.any(lengths[first:last] > np.iinfo(np.int32).max):
            raise ValueError("Invalid target lengths in sequence index")
        lib.fast_cpu_tie_codes(len(labels), _ptr(off), _ptr(aa), _ptr(code[first:last]))
        blocks.append((first, last, off, aa))
        names.extend(labels)
        first = last
    if first != size:
        raise ValueError("Sequence index target count does not match manifest")
    if not size:
        return None
    pref_k = min(size, int(pref_k))
    order = np.argsort(code, kind="stable")
    same = np.flatnonzero(code[order[1:]] == code[order[:-1]])
    if len(same):
        # Equality of the integer recurrence is not assumed to imply sequence
        # equality. Fall back to exact bytes, then names on exact copies.
        ends = [b[1] for b in blocks]
        from bisect import bisect_right

        def exact(i):
            a, _, off, aa = blocks[bisect_right(ends, i)]
            return (bytes(aa[off[i - a] : off[i - a + 1]]), names[i])

        for group in np.split(same, np.flatnonzero(np.diff(same) != 1) + 1):
            a, b = group[0], group[-1] + 2
            order[a:b] = sorted(order[a:b], key=exact)
    tie = np.empty(size, np.uint32)
    tie[order] = np.arange(size, dtype=np.uint32)
    del order, code, same

    # rem[l] = sum_t max(0, length_t - l + 1). A placement at one
    # projection is covered by l - last_offset subwindows of a segment of
    # length l. Place segments uniformly over all admissible intervals.
    maximum = max(8, (int(np.max(np.diff(qo))) + stride - 1) // stride)
    lens = lengths if subject_lengths is None else np.minimum(subject_lengths, maximum)
    sizes = np.bincount(np.minimum(lens, maximum + 1), minlength=maximum + 2)
    eligible = np.cumsum(sizes[::-1], dtype=np.float64)[::-1].copy()
    rem = np.zeros(maximum + 1, np.float64)
    rem[1] = np.sum(lens)
    rem[2:] = rem[1] - np.cumsum(eligible[1:maximum])
    lam_u = _UNGAPPED_LAMBDA

    def storage(k):
        return (
            np.empty(ns * k, np.int32),
            np.empty(ns * k, np.int16),
            np.empty(ns * k, np.int32),
            np.empty(ns * k, np.int32),
            np.empty(ns, np.int32),
        )

    def merge(x, y):
        if x is None:
            return y
        if y is None:
            return x
        dst = storage(pref_k)
        lib.fast_cpu_merge_anchors(ns, pref_k, _ptr(tie), *map(_ptr, x + y + dst))
        n = int(dst[-1].sum())
        return (*(u[:n] for u in dst[:-1]), dst[-1])

    def scan(letters, assoc, first, stop):
        rows = None
        for a, b, off, aa in blocks:
            k = min(pref_k, b - a)
            if not k:
                continue
            row = storage(k)
            lib.fast_cpu_prefilter_evidence(
                ns,
                _ptr(qo),
                _ptr(letters),
                stride,
                b - a,
                _ptr(off),
                _ptr(aa),
                first,
                stop,
                int(min_ungap),
                int(xdrop),
                k,
                _ptr(tie[a:b]),
                _ptr(rem),
                _ptr(eligible),
                lam_u,
                _ptr(assoc) if assoc is not None else None,
                survival,
                *map(_ptr, row),
            )
            n = int(row[-1].sum())
            if n:
                row[0][:n] += a
                rows = merge(rows, (*(u[:n] for u in row[:-1]), row[-1]))
        return rows

    def gather(t):
        if len(blocks) == 1:
            _, _, off, aa = blocks[0]
            return t, off, aa, None
        # Keep only hits, in database order. No full multi-block concatenation.
        ti, inverse = np.unique(t, return_inverse=True)
        off = np.r_[0, np.cumsum(lengths[ti], dtype=np.int64)]
        aa = np.empty(off[-1], np.uint8)
        for a, b, src, seq in blocks:
            left, right = np.searchsorted(ti, [a, b])
            if right > left:
                lib.fast_cpu_gather_targets(
                    right - left, a, _ptr(ti[left:]), _ptr(src), _ptr(seq), _ptr(off[left:]), _ptr(aa)
                )
        return inverse.astype(np.int32), off, aa, ti

    # The first line is observed directly. Infer a search representative
    # from its occupied columns; the other lines need not spend work on
    # mutually exclusive readings already explained by those observations.
    observed = scan(qa, None, 0, 1)

    def reconstruct():
        # In a swapped search the right-hand rows are independent user
        # queries, not an evolutionary panel, and cannot inform one another.
        if observed is None or subject_lengths is not None:
            return qa, None
        pt, sc, x, y, counts = observed
        pq = np.repeat(np.arange(ns, dtype=np.int32), counts)
        first_obs = np.repeat(np.cumsum(counts, dtype=np.int64) - counts, counts)
        in_obs_panel = (np.arange(len(pt), dtype=np.int64) - first_obs) < int(panel_k)
        group = strand_to_q[pq]
        exposure = _UNGAPPED_K * q_lens[group] * float(idx.total_aa) * (1 if stride == 1 else 2)
        eta = lam_u * sc - np.log(exposure)
        sel = np.flatnonzero(in_obs_panel & (eta > 0))
        if not len(sel):
            return qa, None
        # At most one observation per source per query, even for opposite
        # orientations and overlaps. The native profile also collapses exact
        # sequence duplicates. Weights represent excess over the unit null.
        pos = sel[np.lexsort((-eta[sel], pt[sel], group[sel]))]
        first = np.r_[True, (np.diff(pt[pos]) != 0) | (np.diff(group[pos]) != 0)]
        sel = np.sort(pos[first])
        starts = np.r_[0, np.cumsum(np.bincount(pq[sel], minlength=ns), dtype=np.int64)]
        t, off, aa, _ = gather(pt[sel])
        qp, tp = x[sel], y[sel]
        wt = -np.expm1(-eta[sel])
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
            FAST_HALF_BAND,
            FAST_GO,
            FAST_GE,
            FAST_FS,
            FAST_STOP_PEN,
            _ptr(mat),
            _ptr(wt),
            _ptr(proposed),
            _ptr(evidence),
        )
        return proposed, evidence

    letters, assoc = reconstruct()
    combined = merge(observed, scan(letters, assoc, 1, int(n_shapes)))
    if combined is None:
        return None
    t, s, qp, tp, counts = combined
    pt, off, aa, ti = gather(t)
    if ti is None:
        return pt, s, qp, tp, counts, off, aa, names, tie
    return pt, s, qp, tp, counts, off, aa, [names[i] for i in ti], tie[ti]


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
):
    """Rank placements by direct and leave-target-out evidence.

    The backward controls are fitted on unselected pairs. They are not the
    fitted K and lambda of the final reported scores. In translated search the
    matched and reflected strands share *one* null reference. Never train
    on other user queries when a subject is searched against a query index.
    """
    n, ns = len(pq), len(qo) - 1
    qi = strand_to_q[pq]
    ratio = _solve_b62_mgf_ratio_cpp(pq, pt, po, pl, qo, qa, to, ta, stride == 1)
    eff = lam * ratio.astype(np.float64) / tau
    span = (local_len.astype(np.float64) + stride - 1) / stride
    mu = np.log(np.maximum(1.0, K_rev * np.minimum(q_lens[qi], span) * t_lens)) / lam_rev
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

    # In s = -log E units the expected false-hit intensity is exp(-s).
    # Attribute to peers only the nonnegative excess over this background
    # in an attainable score range length * mean self-information. The
    # reverse penalty cannot be negative, so a forward-only failure here
    # is an exact zero and requires no reverse pass for training.
    upper = forward
    if target_is_database:
        counts = np.bincount(pq, minlength=ns)
        mean_self = math.fsum(float(p) * float(x) for p, x in zip(AA_BG_PROBS, np.diag(BLOSUM62_NATS)))
        eta = forward - np.log(exposure) - np.log(np.minimum(t_lens, span) * mean_self * eff)
        panel_m = donor_ok if donor_ok is not None else np.ones(n, dtype=bool)
        donors = np.flatnonzero(panel_m & (eta > 0) & (counts[pq] > 1))
        if len(donors):
            # One nominated site per target per original sequence: overlap
            # and the two readings of one molecule are not independent peers.
            z = np.lexsort((-eta[donors], pt[donors], qi[donors]))
            pos = donors[z]
            distinct = np.r_[True, (np.diff(qi[pos]) != 0) | (np.diff(pt[pos]) != 0)]
            donors = pos[distinct]
            reverse(donors, np.zeros(len(donors), np.int32))
            weight = np.zeros(n, np.float64)
            weight[donors] = -np.expm1(np.minimum(0.0, loss[donors] - eta[donors]))
            if np.any(weight > 0):
                starts = np.r_[0, np.cumsum(counts, dtype=np.int64)]
                mat = _ancestry_model()
                delta = np.empty((n, 2), np.float64)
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
                    FAST_HALF_BAND,
                    FAST_GO,
                    FAST_GE,
                    FAST_FS,
                    FAST_STOP_PEN,
                    _ptr(mat),
                    _ptr(weight),
                    _ptr(delta),
                )
                # Either endpoint could be unrelated. Integrate those two
                # nulls, then average direct and profile-supported alternatives.
                mult = eff / _B62_LAM_REF
                log_lr = np.minimum(delta[:, 0], delta[:, 1]) * mult
                upper = forward + np.logaddexp(0.0, log_lr) - log_two
                del delta, log_lr, mult
            del weight
        del eta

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
                req = np.minimum(700.0, np.log(exposure[w]) - np.log(cutoff))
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
    ue, ub = score(eligible, upper[eligible])
    ii = np.lexsort((-ub, ue, pt[eligible], qi[eligible]))
    order = eligible[ii]
    groups = np.r_[True, (np.diff(qi[order]) != 0) | (np.diff(pt[order]) != 0)]
    if groups.all():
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
    t_names: list[str]
    target_order: np.ndarray
    donor_ok: np.ndarray | None = None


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
    strand_seqs: list[np.ndarray] = []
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
                strand_seqs.append(_dna_to_3frame_interleaved(sub, codon_lut))
                strand_to_q_l.append(qi)
                strand_is_rc_l.append(rc_first)
                strand_wstart_l.append(ws)
                strand_wend_l.append(we)
                rc = sb[ws:we] if rc_first else sub.translate(_RC_TRANS)[::-1]
                strand_seqs.append(_dna_to_3frame_interleaved(rc, codon_lut))
                strand_to_q_l.append(qi)
                strand_is_rc_l.append(not rc_first)
                strand_wstart_l.append(ws)
                strand_wend_l.append(we)

    strand_to_q = np.array(strand_to_q_l, dtype=np.int32)
    strand_is_rc = np.array(strand_is_rc_l, dtype=np.bool_)
    strand_wstart = np.array(strand_wstart_l, dtype=np.int64)
    strand_wend = np.array(strand_wend_l, dtype=np.int64)

    Ns = len(strand_seqs)
    q_offsets = np.zeros(Ns + 1, dtype=np.int64)
    for i, a in enumerate(strand_seqs):
        q_offsets[i + 1] = q_offsets[i] + len(a)
    q_aa_flat = np.empty(int(q_offsets[-1]), dtype=np.uint8)
    for i, a in enumerate(strand_seqs):
        if len(a) > 0:
            q_aa_flat[q_offsets[i] : q_offsets[i + 1]] = a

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
    top_k=FAST_TOP_K,
    max_target_seqs=500,
    subject_lengths=None,
):
    """Collect strand-specific compact seeds and keep the signal above the null."""
    q_offsets, q_aa_flat = query.q_offsets, query.q_aa_flat
    strand_to_q, q_lens_aa = query.strand_to_q, query.q_lens_aa
    q_stride, survival = query.q_stride, query.survival
    is_prot = q_stride == 1
    Ns = len(q_offsets) - 1
    pref_k = max(int(top_k), int(max_target_seqs))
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
        panel_k=int(top_k),
    )
    if candidates is None:
        return None
    out_t, out_s, out_qp, out_tp, out_c, t_offsets, t_aa, t_names, target_order = candidates
    del candidates
    n_cand = len(out_t)

    # Keep the requested seed beam plus any genuine excess over the
    # expected number of background excursions at its score. Ties are
    # charged at the same cumulative rank. An output E-value cutoff never
    # changes the testing family or which sequences may support a profile.
    pt, pqp, ptp = out_t[:n_cand], out_qp[:n_cand], out_tp[:n_cand]
    pq = np.repeat(np.arange(Ns, dtype=np.int32), out_c)
    pos = np.arange(n_cand, dtype=np.int64)
    first = np.repeat(np.cumsum(out_c, dtype=np.int64) - out_c, out_c)
    donor_ok = (pos - first) < int(top_k)
    if pref_k > top_k and int(out_c.max()) > top_k:
        boundary = np.r_[(np.diff(pq) != 0) | (np.diff(out_s) != 0), True]
        end = np.minimum.accumulate(np.where(boundary, pos + 1, n_cand)[::-1])[::-1]
        mean = _UNGAPPED_K * (1 if is_prot else 2) * q_lens_aa * idx.total_aa
        threshold = np.log(mean[strand_to_q[pq]]) - _UNGAPPED_LAMBDA * out_s
        keep = donor_ok | (threshold < np.log(end - first))
        pq, pt, pqp, ptp, donor_ok = pq[keep], pt[keep], pqp[keep], ptp[keep], donor_ok[keep]
        del boundary, end, threshold, keep
        if not len(pq):
            return None
    del pos, first, out_c, out_t, out_qp, out_tp, out_s
    return pq, pt, pqp, ptp, t_offsets, t_aa, t_names, target_order, donor_ok


def _align_nominations(lib, query, nominated, band=FAST_HALF_BAND) -> _AlignmentRows:
    """Trace each nomination once for both the local null and the output."""
    q_offsets, q_aa_flat, q_stride = query.q_offsets, query.q_aa_flat, query.q_stride
    if len(nominated) == 9:
        pq, pt, pqp, ptp, t_offsets, t_aa, t_names, target_order, donor_ok = nominated
    else:
        pq, pt, pqp, ptp, t_offsets, t_aa, t_names, target_order = nominated
        donor_ok = None
    ql_full = (q_offsets[pq + 1] - q_offsets[pq]).astype(np.int32)
    tl_full = (t_offsets[pt + 1] - t_offsets[pt]).astype(np.int32)
    # At a query row i the band is centred on target column
    # ptp + floor((i - pqp) / stride). It intersects [0, Lt) precisely
    # on this half-open query interval. Composition is estimated on
    # that entire opportunity set, not the winning path or a fixed pad.
    x = pqp.astype(np.int64)
    t = ptp.astype(np.int64)
    lo = x - (t + band) * q_stride
    hi = x + (tl_full - t + band) * q_stride
    p_qoff = np.maximum(0, lo).astype(np.int32)
    p_qlen = (np.minimum(ql_full, hi) - p_qoff).astype(np.int32)
    del ql_full, x, t, lo, hi

    sc_fwd = np.empty(len(pq), dtype=np.float32)
    tau = np.empty(len(pq), np.float64)
    local_off = np.empty(len(pq), np.int32)
    local_len = np.empty(len(pq), np.int32)
    aligned = np.empty((len(pq), 10), np.int32)
    lib.fast_cpu_local_alignment(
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
        band,
        FAST_GO,
        FAST_GE,
        FAST_FS,
        FAST_STOP_PEN,
        _ptr(sc_fwd),
        _ptr(tau),
        _ptr(local_off),
        _ptr(local_len),
        _ptr(aligned),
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
    )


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
    top_k: int,
    cal_d: dict,
    allow_multi_target_per_window: bool = False,
    subject_lengths=None,
) -> tuple[list[list[tuple]], dict]:
    query = _query_columns(recs, mode, genetic_code)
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
    # Dedup best hit per (qi, target_name) across windows & blocks cleanly!
    best_per_qt_all: list[dict[str, tuple[float, float, str]]] = [{} for _ in range(n_q)]

    tp0 = time.perf_counter()
    proposed = _nominate(
        query, idx, lib, n_shapes=n_shapes, min_ungap=min_ungap, xdrop=xdrop,
        top_k=top_k, max_target_seqs=max_target_seqs, subject_lengths=subject_lengths,
    )
    t_pref = time.perf_counter() - tp0

    def empty():
        return ([[] for _ in recs], {"t_pref": t_pref, "t_dp": t_dp, "t_ev": t_ev, "t_tb": t_tb,
                                     "n_dp": n_dp_total, "n_surv": n_surv_total})

    if proposed is None:
        return empty()
    td0 = time.perf_counter()
    (
        pq, pt, pqp, ptp, p_qoff,
        p_qlen, tl_full, sc_fwd, tau, local_off,
        local_len, aligned, t_offsets, t_aa, t_names,
        target_order, donor_ok,
    ) = _align_nominations(lib, query, proposed)
    del proposed
    Nt, n_dp_total = len(t_names), len(pq)
    t_dp += time.perf_counter() - td0

    te0 = time.perf_counter()
    # A swapped scan indexes the submitted proteins for throughput, but
    # trials and exposure still belong to the original nucleotide subject.
    # Compute the requested area here; no guessed internal widening is needed.
    our_lengths = q_lens_aa[strand_to_q[pq]]
    other_lengths = tl_full.astype(np.float64)
    if subject_lengths is None:
        q_aa, t_aa_l, total, n = our_lengths, other_lengths, idx.total_aa, idx.total_targets
    else:
        q_aa, t_aa_l = other_lengths, our_lengths
        total, n = int(np.sum(subject_lengths)), len(subject_lengths)
    p_areas = _pair_bonferroni_area_vec(q_aa, t_aa_l, float(total), n, K0, h_ent, is_prot)
    del our_lengths, other_lengths, q_aa, t_aa_l
    f_k, f_ev, f_bits, n_surv_total = _rank_evidence(
        lib, pq, pt, pqp, ptp, p_qoff, p_qlen, q_offsets, q_aa_flat, t_offsets, t_aa,
        q_stride, strand_to_q, q_lens_aa, tl_full, sc_fwd, p_areas, lam0, K0, lam_rev, K_rev,
        evalue, not allow_multi_target_per_window, tau, local_off, local_len,
        donor_ok=donor_ok,
    )
    t_ev = time.perf_counter() - te0
    if not len(f_k):
        return empty()
    tb0 = time.perf_counter()
    f_qi = strand_to_q[pq[f_k]]
    f_ti = pt[f_k]
    del sc_fwd, p_qoff, p_qlen, p_areas, tl_full
    cap_lim = max_target_seqs if not allow_multi_target_per_window else max(max_target_seqs, Nt)
    sel = _select_traceback_order(f_qi, target_order[f_ti], f_ev, f_bits, cap_lim)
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
    del aligned, t_aa, sel_k
    t_tb += time.perf_counter() - tb0

    is_default_cols = (cols == _DEFAULT_OUTFMT)
    sw_list = strand_wstart.tolist()
    we_list = strand_wend.tolist()
    rc_list = strand_is_rc.tolist()
    tb_iter = struct.iter_unpack("=10i", memoryview(tb_out))

    if is_default_cols:
        for qi, ti, ev_v, bs_v, si, (qs0, qe0, ts0, te0_t, alen, n_id, n_mis, n_go, _, _) in zip(
            tb_qi.tolist(), tb_pt.tolist(), tb_ev.tolist(), tb_bs.tolist(), tb_pq.tolist(), tb_iter
        ):
            if alen <= 0:
                continue
            ws = sw_list[si]
            if is_prot:
                qstart = ws + qs0 + 1
                qend = ws + qe0 + 1
            else:
                if not rc_list[si]:
                    qstart = ws + qs0 + 1
                    qend = ws + qe0 + 3
                    ql_nt = q_raw_lens[qi]
                    if qend > ql_nt:
                        qend = ql_nt
                else:
                    we = we_list[si]
                    qstart = we - qs0
                    qend = we - (qe0 + 2)
                    if qend < 1:
                        qend = 1
            tn = t_names[ti]
            prev_h = best_per_qt_all[qi].get(tn)
            if prev_h is None or ev_v < prev_h[0] or (ev_v == prev_h[0] and bs_v > prev_h[1]):
                line = f"{q_names[qi]}\t{tn}\t{100.0 * n_id / alen:.2f}\t{alen}\t{n_mis}\t{n_go}\t{qstart}\t{qend}\t{ts0 + 1}\t{te0_t + 1}\t{ev_v:.2e}\t{bs_v:.1f}\n"
                best_per_qt_all[qi][tn] = (ev_v, bs_v, line)
    else:
        for qi, ti, ev_v, bs_v, si, (qs0, qe0, ts0, te0_t, alen, n_id, n_mis, n_go, n_fs, _) in zip(
            tb_qi.tolist(), tb_pt.tolist(), tb_ev.tolist(), tb_bs.tolist(), tb_pq.tolist(), tb_iter
        ):
            if alen <= 0:
                continue
            pident = 100.0 * n_id / alen
            tlen_aa = int(t_offsets[ti + 1] - t_offsets[ti])
            ws = sw_list[si]; we = we_list[si]
            if is_prot:
                qstart, qend = ws + qs0 + 1, ws + qe0 + 1
                qcov = 100.0 * (abs(qend - qstart) + 1) / max(1, q_raw_lens[qi])
                frame_str = "0"
            else:
                qlen_nt = q_raw_lens[qi]
                if not rc_list[si]:
                    qstart = ws + qs0 + 1
                    qend = min(qlen_nt, ws + qe0 + 3)
                    frame_str = str(((ws + qs0) % 3) + 1)
                else:
                    qstart = we - qs0
                    qend = max(1, we - (qe0 + 2))
                    frame_str = str(-(((qlen_nt - qstart) % 3) + 1))
                qcov = 100.0 * (abs(qend - qstart) + 1) / max(1, qlen_nt)
            row_dict = {
                "qseqid": q_names[qi], "sseqid": t_names[ti],
                "pident": f"{pident:.2f}", "length": alen, "mismatch": n_mis, "gapopen": n_go,
                "qstart": qstart, "qend": qend, "sstart": ts0 + 1, "send": te0_t + 1,
                "evalue": f"{ev_v:.2e}", "bitscore": f"{bs_v:.1f}",
                "qlen": q_raw_lens[qi], "slen": tlen_aa, "qcovhsp": f"{min(100.0, qcov):.1f}", "frames": frame_str,
            }
            tn = t_names[ti]
            line = _format_hit_row(cols, row_dict)
            prev_h = best_per_qt_all[qi].get(tn)
            if prev_h is None or ev_v < prev_h[0] or (ev_v == prev_h[0] and bs_v > prev_h[1]):
                best_per_qt_all[qi][tn] = (ev_v, bs_v, line)
    del tb_iter, tb_out, tb_qi, tb_pt, tb_ev, tb_bs, tb_pq

    per_q_hits: list[list[tuple]] = []
    for qi in range(n_q):
        hs = [(ev_v, -bs_v, tn, ln) for tn, (ev_v, bs_v, ln) in best_per_qt_all[qi].items()]
        hs.sort(key=lambda x: (x[0], x[1], x[2]))
        cap = max_target_seqs if not allow_multi_target_per_window else len(hs)
        per_q_hits.append(hs[:cap])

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
    top_k: int = FAST_TOP_K,
    diag_win: int = FAST_DIAG_WIN,
    cal: dict | None = None,
    quiet: bool = False,
    _allow_multi_target_per_window: bool = False,
    _exact_prefix: bool = False,
    _subject_lengths=None,
) -> dict:
    """Search translated DNA or protein against a protein index in chunks.

    ``diag_win`` remains accepted for API compatibility. There is no
    two-hit diagonal window in the projective index. ``n_dp_pairs`` counts
    physical pair computations, not repeated copies of identical queries.
    Chunks are limited by both input symbols and the number of potential
    candidate slots, independently; whole queries are never split here.
    """
    t0 = time.perf_counter()
    cols = _parse_outfmt(outfmt)
    lib = _load_seqcpu_lib()
    idx = target_index if isinstance(target_index, FastAAIndex) else FastAAIndex(target_index)
    is_prot = (mode == "blastp")
    cal_root = cal if cal is not None else load_bundled_fast_cal()
    if not isinstance(cal_root, dict) or cal_root.get("method") != FAST_CAL_METHOD:
        raise ValueError(
            f"Incompatible --fast calibration table (expected method={FAST_CAL_METHOD!r}, "
            f"got {cal_root.get('method') if isinstance(cal_root, dict) else type(cal_root).__name__!r}); "
            "refit with calibrate_fast_b62() or pass cal=None for the bundled table."
        )
    cal_d = cal_root[mode]
    csize = int(chunk_size) if chunk_size is not None else (FAST_DEFAULT_CHUNK_AA if is_prot else FAST_DEFAULT_CHUNK_NT)

    n_q_total = n_rows = n_dp_total = n_surv_total = 0
    t_pref = t_dp = t_ev = t_tb = 0.0
    fout, close = (_open_text_out(out_tsv) if out_tsv is not None else (None, False))
    try:
        slots = min(idx.total_targets, max(0, int(top_k), int(max_target_seqs)))
        for recs in _iter_query_chunks(query_fasta, csize, slots, not is_prot):
            n_q_total += len(recs)
            # One computation per distinct byte string in the chunk. These
            # are independent observations: multiplicity never trains another
            # query. Expand at serialization, including repeated qseqid columns.
            ids, unique, inverse = {}, [], []
            for rec in recs:
                pos = ids.setdefault(rec[1], len(unique))
                if pos == len(unique):
                    unique.append(rec)
                inverse.append(pos)
            per_q_hits, st = _search_chunk(
                unique, idx, lib, mode, genetic_code, evalue, max_target_seqs, cols,
                n_shapes, min_ungap, xdrop, top_k, cal_d,
                allow_multi_target_per_window=_allow_multi_target_per_window,
                subject_lengths=_subject_lengths,
            )
            t_pref += st["t_pref"]; t_dp += st["t_dp"]; t_ev += st["t_ev"]; t_tb += st["t_tb"]
            n_dp_total += st["n_dp"]; n_surv_total += st["n_surv"]
            if fout is not None:
                labels = [j for j, col in enumerate(cols) if col == "qseqid"]
                for (name, _), pos in zip(recs, inverse):
                    for ev, neg_bits, _, line in per_q_hits[pos]:
                        if labels and name != unique[pos][0]:
                            fields = line[:-1].split("\t")
                            for j in labels:
                                fields[j] = name
                            line = "\t".join(fields)+"\n"
                        # Role-restoring callers re-rank before TSV rounding.
                        if _exact_prefix:
                            fout.write(f"{ev!r}\t{-neg_bits!r}\t")
                        fout.write(line)
                        n_rows += 1
    finally:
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
) -> dict:
    """Zero-torch fast CPU tblastn: protein query -> translated DNA subject with exact subject-size E-values."""
    cols = _parse_outfmt(outfmt)
    with tempfile.TemporaryDirectory(prefix="parallax_fast_tn_") as td:
        td_p = Path(td)
        q_path = _materialize_if_stdin(query_protein, td_p, "query_stdin.faa")
        s_path = _materialize_if_stdin(subject_nuc, td_p, "subj_stdin.fna")
        q_recs = list(iter_sequences_fast(q_path))
        s_recs = list(iter_sequences_fast(s_path))
        q_order = [nm for nm, _ in q_recs]
        n_q_prot = max(1, len(q_recs))
        s_lens_arr = [max(1, len(seq)//3) for _, seq in s_recs]

        # Bound O(ns * n_q_prot) candidate-slot memory on long chromosomes with large protein batches:
        # split query proteins into independent batches whenever max_contig_strands * n_q_prot > FAST_DEFAULT_CHUNK_NT.
        # Because swapped tblastn placement and E-value area depend strictly on the DNA subject (never on other
        # query proteins), batching produces bit-identical hits and E-values to searching 1 protein at a time!
        max_s_strands = max((2 * max(1, (len(seq) - FAST_WIN_NT + FAST_STRIDE_NT - 1) // FAST_STRIDE_NT + 1) if len(seq) > FAST_WIN_NT else 2) for _, seq in s_recs) if s_recs else 2
        q_batch_cap = max(1, min(n_q_prot, max(64, FAST_DEFAULT_CHUNK_NT // max(1, max_s_strands))))
        use_single_batch = (q_batch_cap >= n_q_prot)
        raw_tsv = td_p / "swapped.tsv"
        s_lens_np = np.asarray(s_lens_arr, dtype=np.int64)
        if use_single_batch:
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
                outfmt="qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qlen slen frames",
                quiet=quiet,
                _allow_multi_target_per_window=True,
                _subject_lengths=s_lens_np,
                _exact_prefix=True,
            )
        else:
            res = {"n_queries": 0, "n_targets": len(s_recs), "n_dp_pairs": 0, "n_hits": 0}
            with open(raw_tsv, "wt") as _raw_out:
                for b_off in range(0, len(q_recs), q_batch_cap):
                    b_recs = q_recs[b_off : b_off + q_batch_cap]
                    b_fa = td_p / f"qb_{b_off}.faa"
                    with open(b_fa, "wt") as _bf:
                        for nm_b, sq_b in b_recs:
                            _bf.write(f">{nm_b}\n{sq_b}\n")
                    b_idx = td_p / f"qidx_{b_off}.pxdb"
                    makedb_aa_only(b_fa, b_idx, quiet=True)
                    b_tsv = td_p / f"sw_{b_off}.tsv"
                    b_n = max(1, len(b_recs))
                    r_b = fast_search(
                        s_path, b_idx, out_tsv=b_tsv, mode="blastx",
                        genetic_code=genetic_code, evalue=evalue,
                        max_target_seqs=max(int(max_target_seqs), b_n), top_k=b_n,
                        outfmt="qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qlen slen frames",
                        quiet=True,
                        _allow_multi_target_per_window=True,
                        _subject_lengths=s_lens_np,
                        _exact_prefix=True,
                    )
                    res["n_dp_pairs"] += int(r_b.get("n_dp_pairs", 0))
                    with open(b_tsv, "rt") as _bi:
                        shutil.copyfileobj(_bi, _raw_out)

        # Restore roles and rank subjects at the original floating precision.
        by_q: dict[str, list[tuple[float, float, str, str]]] = {}
        with open(raw_tsv, "rt") as _raw_fh:
            for ln in _raw_fh:
                ln = ln.rstrip("\r\n")
                if not ln.strip():
                    continue
                c = ln.split("\t")
                ev_bx_s, bs_x, s_id, q_id, pid, alen, mm, go, ss, se, qs, qe, _, bs_s, slen_nt_s, qlen_aa_s, fr = c
                ev_tn = float(ev_bx_s)
                if ev_tn > evalue:
                    continue
                qcov = 100.0 * (abs(int(qe) - int(qs)) + 1) / max(1, int(qlen_aa_s))
                rd = {
                    "qseqid": q_id, "sseqid": s_id, "pident": pid, "length": alen, "mismatch": mm, "gapopen": go,
                    "qstart": qs, "qend": qe, "sstart": ss, "send": se,
                    "evalue": f"{ev_tn:.2e}", "bitscore": bs_s,
                    "qlen": qlen_aa_s, "slen": slen_nt_s, "qcovhsp": f"{min(100.0, qcov):.1f}", "frames": fr,
                }
                by_q.setdefault(q_id, []).append((ev_tn, -float(bs_x), s_id, _format_hit_row(cols, rd)))

        fout, close = _open_text_out(out_tsv)
        n_rows = 0
        try:
            for q_id in q_order:
                hs = by_q.get(q_id, [])
                hs.sort(key=lambda x: (x[0], x[1], x[2]))
                for h in hs[:max_target_seqs]:
                    fout.write(h[3]); n_rows += 1
        finally:
            if close:
                fout.close()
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
) -> dict:
    """Zero-torch fast CPU tblastx: 6-frame translated DNA -> 6-frame translated DNA (exact nt coords + fingerprinted cache)."""
    cols = _parse_outfmt(outfmt)
    codon_lut = get_codon_table(genetic_code)
    with tempfile.TemporaryDirectory(prefix="parallax_fast_tx_") as td:
        td_p = Path(td)
        q_path = _materialize_if_stdin(query_nuc, td_p, "query_stdin.fna")
        s_path = _materialize_if_stdin(subject_nuc, td_p, "subj_stdin.fna")
        q_order = [nm for nm, _ in iter_sequences_fast(q_path)]

        s_fp = _file_fingerprint(s_path, f"|gc={genetic_code}|mode=fast_tblastx_v2")
        s_idx_p = Path(subject_db) if subject_db else (td_p / "s.pxdb")
        meta_json_p = s_idx_p / "tblastx_frame_meta.json"
        cache_valid = _check_or_prepare_fast_cache(s_idx_p, s_fp, "fast_tblastx") and meta_json_p.is_file()

        if cache_valid:
            loaded_m = json.loads(meta_json_p.read_text())
            frame_meta: dict[str, tuple[str, int, bool, int]] = {
                k: (v[0], int(v[1]), bool(v[2]), int(v[3])) for k, v in loaded_m.items()
            }
        else:
            frame_meta = {}
            s_faa = td_p / "subj_6f.faa"
            with open(s_faa, "w") as fout:
                for s_idx, (nm, seq) in enumerate(iter_sequences_fast(s_path)):
                    sb = seq.encode("ascii", "replace")
                    s_nt = len(sb)
                    for is_rc, tag, strand in ((False, "f", sb), (True, "r", sb.translate(_RC_TRANS)[::-1])):
                        aa3 = _dna_to_3frame_interleaved(strand, codon_lut)
                        for f_i in range(3):
                            sub = aa3[f_i::3]
                            if len(sub) >= 12:
                                syn_id = f"__pxs{s_idx}_{tag}{f_i}"
                                frame_meta[syn_id] = (nm, s_nt, is_rc, f_i)
                                fout.write(f">{syn_id}\n{_u8_to_protein_str(sub)}\n")
            makedb_aa_only(s_faa, s_idx_p, quiet=True)
            mf = json.loads((s_idx_p / "manifest.json").read_text())
            mf["source_fingerprint"] = s_fp
            mf["cache_kind"] = "fast_tblastx"
            (s_idx_p / "manifest.json").write_text(json.dumps(mf, indent=2) + "\n")
            meta_json_p.write_text(json.dumps(frame_meta))

        raw_tsv = td_p / "tx_raw.tsv"
        res = fast_search(
            q_path, s_idx_p, out_tsv=raw_tsv, mode="blastx",
            genetic_code=genetic_code, evalue=evalue,
            max_target_seqs=max(int(max_target_seqs) * 6, 128),
            outfmt="qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qlen slen frames",
            quiet=quiet,
            _exact_prefix=True,
        )
        best: dict[tuple[str, str], tuple[float, float, str]] = {}
        with open(raw_tsv, "rt") as _raw_fh:
            for ln in _raw_fh:
                ln = ln.rstrip("\r\n")
                if not ln.strip():
                    continue
                c = ln.split("\t")
                ev_x, bs_x, q_id, syn_id, pid, alen, mm, go, qs, qe, ss_aa_s, se_aa_s, ev_s, bs_s, qlen_s, _, qfr = c
                meta = frame_meta.get(syn_id)
                if meta is None:
                    continue
                orig_s, s_nt, s_rc, f_i = meta
                ts0 = int(ss_aa_s) - 1
                te0 = int(se_aa_s) - 1
                if not s_rc:
                    sstart_nt = f_i + ts0 * 3 + 1
                    send_nt = min(s_nt, f_i + te0 * 3 + 3)
                    sfr = f"+{f_i + 1}"
                else:
                    sstart_nt = s_nt - (f_i + ts0 * 3)
                    send_nt = max(1, s_nt - (f_i + te0 * 3 + 2))
                    sfr = f"-{f_i + 1}"
                qlen_i = int(qlen_s)
                qcov = 100.0 * (abs(int(qe) - int(qs)) + 1) / max(1, qlen_i)
                ev = float(ev_x); bs = float(bs_x)
                rd = {
                    "qseqid": q_id, "sseqid": orig_s, "pident": pid, "length": alen, "mismatch": mm, "gapopen": go,
                    "qstart": qs, "qend": qe, "sstart": sstart_nt, "send": send_nt,
                    "evalue": ev_s, "bitscore": bs_s, "qlen": qlen_s, "slen": s_nt,
                    "qcovhsp": f"{min(100.0, qcov):.1f}", "frames": f"{qfr}/{sfr}",
                }
                key = (q_id, orig_s)
                prev = best.get(key)
                if prev is None or ev < prev[0] or (ev == prev[0] and bs > prev[1]):
                    best[key] = (ev, bs, _format_hit_row(cols, rd))

        by_q: dict[str, list[tuple[float, float, str, str]]] = {}
        for (q_id, s_id), (ev, bs, line) in best.items():
            by_q.setdefault(q_id, []).append((ev, -bs, s_id, line))
        fout, close = _open_text_out(out_tsv)
        n_rows = 0
        try:
            for q_id in q_order:
                hs = by_q.get(q_id, [])
                hs.sort(key=lambda x: (x[0], x[1], x[2]))
                for h in hs[:max_target_seqs]:
                    fout.write(h[3]); n_rows += 1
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
        w = exposure * np.exp(-rate * centered)
        return 1 / rate - mean + np.dot(centered, w) / w.sum()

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
    scale = len(z) * math.exp(mid * z.min()) / np.dot(exposure, np.exp(-mid * centered))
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
        return np.log(_pair_bonferroni_area_vec(q, t, db_tot_aa, n_targets_db, scale, h_ent, is_protein))

    def equations(par):
        rate, scale = np.exp(par)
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
        tail = ln2 * np.exp(-x)
        residual = np.array([math.log(ln2) + m - par[1], 1 + np.mean(x * (tail - 1))])
        jacobian = np.array([dm - [0.0, 1.0], np.mean(dx * (tail * (1 - x) - 1)[:, None], axis=0)])
        return residual, jacobian

    par = np.array([math.log(_B62_LAM_REF), -math.log(db_tot_aa)])
    residual, jac = equations(par)
    for _it_nl in range(200):
        if np.linalg.norm(residual, np.inf) <= np.sqrt(np.finfo(float).eps):
            break
        try:
            direction = np.linalg.solve(jac, residual)
        except np.linalg.LinAlgError as exc:
            raise ArithmeticError("Singular conditional likelihood Jacobian") from exc
        if not np.all(np.isfinite(direction)):
            raise ArithmeticError("Invalid conditional likelihood gradient")
        while True:
            trial = par - direction
            if np.array_equal(trial, par):
                raise ArithmeticError("No convergent conditional fit to the supplied null sample")
            if np.max(np.abs(trial)) < math.log(np.finfo(float).max):
                new, deriv = equations(trial)
                if np.linalg.norm(new) < np.linalg.norm(residual):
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
        return _align_nominations(lib, query, rows)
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
        mu = np.log(np.maximum(1.0, kr * span * a.tl_full)) / lr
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
