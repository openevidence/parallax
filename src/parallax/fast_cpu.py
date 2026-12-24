"""PARALLAX Fast CPU Mode (`--fast`): zero-neural-encoder, zero-torch sequence-only search & indexing.

- Imports strictly Python stdlib + numpy + ctypes (zero torch, transformers, or numba).
- Reuses `t_aa.npy` directly from any full ProstT5 `.pxdb` index with zero rebuild, or builds
  lightweight `aa_only` `.pxdb` indexes (~1.08 B/res, ~220 MB for Swiss-Prot in seconds).
- Portable C++/OpenMP native engine (`libparallax_seqcpu`, ABI v7): runtime CPUID AVX2 Farrar
  16-wide striped SW on x86_64 with exact bit-identical scalar fallback on ARM64 / non-AVX2 hosts.
- Bounded query-chunk streaming + overlapping windowing for long contigs/chromosomes.
- Exact two-sided symmetric BLOSUM62 Layer-2 MGF (`libparallax_arrays`, `has_rvq=0`) plus
  Layer-3 reflected reverse-target calibration and per-target Bonferroni edge-corrected area.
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
from pathlib import Path
from typing import Iterator

import numpy as np

from .tables import AA_BG_PROBS, BLOSUM62_NATS, get_codon_table

SEQCPU_ABI_VERSION = 7
FAST_GO = 11
FAST_GE = 1
FAST_FS = 15
FAST_STOP_PEN = -4
HALFBIT_TO_NAT = math.log(2.0) / 2.0
_FAST_SEED_WEIGHT = 7
_AA_TO_R11_NP = np.array([6, 9, 3, 3, 1, 7, 10, 0, 2, 0, 0, 4, 8, 4, 2, 5, 5, 0, 1, 1], dtype=np.int32)


def _derive_r11_zero_llr_seed_score() -> int:
    """Exact Karlin-Altschul conditional zero-log-odds boundary for a single R11 weight-7 seed:
    S_w^* = ceil((w / lambda_u) * ln(P_alt(R11_1) / P_null(R11_1))), zero empirical constants.
    """
    pi = AA_BG_PROBS.astype(np.float64)
    pi = pi / float(np.sum(pi))
    b62_hb = np.rint(BLOSUM62_NATS[:20, :20].astype(np.float64) / HALFBIT_TO_NAT)
    lo, hi = 1e-4, 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if float(np.sum((pi[:, None] * pi[None, :]) * np.exp(mid * b62_hb))) > 1.0:
            hi = mid
        else:
            lo = mid
    lam_u = 0.5 * (lo + hi)
    p0 = pi[:, None] * pi[None, :]
    same_cls = (_AA_TO_R11_NP[:, None] == _AA_TO_R11_NP[None, :])
    p_nul = float(np.sum(p0[same_cls]))
    p_alt = float(np.sum((p0 * np.exp(lam_u * b62_hb))[same_cls]))
    return int(math.ceil((float(_FAST_SEED_WEIGHT) / lam_u) * math.log(p_alt / p_nul)))


# Balanced R11 weight-7 spaced-seed parameters (single `--fast` operating point)
FAST_N_SHAPES = 6
FAST_DIAG_WIN = 48
FAST_MIN_UNGAP = _derive_r11_zero_llr_seed_score()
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


def _iter_query_chunks(path: str | Path, max_chars: int) -> Iterator[list[tuple[str, str]]]:
    chunk: list[tuple[str, str]] = []
    cur = 0
    lim = max(1, int(max_chars))
    for nm, seq in iter_sequences_fast(path):
        if chunk and cur + len(seq) > lim:
            yield chunk
            chunk = []
            cur = 0
        chunk.append((nm, seq))
        cur += len(seq)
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
    bg = AA_BG_PROBS.astype(np.float64)
    M = BLOSUM62_NATS.astype(np.float64)
    lo, hi = 0.1, 3.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(np.sum((bg[:, None] * bg[None, :]) * np.exp(mid * M))) > 1.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


_B62_LAM_REF = _compute_b62_lam_ref()
_LAM_GRID_EVO = np.linspace(0.08, 2.20, 44, dtype=np.float64)


def load_bundled_fast_cal() -> dict:
    p = Path(__file__).resolve().parent / "_data" / "alp_fast_b62.json"
    if p.is_file():
        return json.loads(p.read_text())
    return {
        "blastp": {"lam0": 0.707, "K0": 1.105325e-06, "h_entropy": 0.38, "lam_rev": 0.707, "K_rev": 1.105325e-06},
        "blastx": {"lam0": 0.788, "K0": 2.367439e-06, "h_entropy": 0.38, "lam_rev": 0.788, "K_rev": 1.18372e-06},
    }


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
    """Exact two-sided symmetric BLOSUM62 Layer-2 MGF ratio lam*(Q,T)/lam_ref via libparallax_arrays."""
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
    diag_win: int = FAST_DIAG_WIN,
    allow_multi_target_per_window: bool = False,
) -> tuple[list[list[tuple]], dict]:
    is_prot = (mode == "blastp")
    q_stride = 1 if is_prot else 3
    lam0, K0, h_ent = float(cal_d["lam0"]), float(cal_d["K0"]), float(cal_d["h_entropy"])
    lam_rev, K_rev = float(cal_d["lam_rev"]), float(cal_d["K_rev"])
    codon_lut = None if is_prot else get_codon_table(genetic_code)

    n_q = len(recs)
    q_names = [nm for nm, _ in recs]
    q_raw_lens = [len(seq) for _, seq in recs]
    q_lens_aa = np.array([q_raw_lens[i] if is_prot else max(1, q_raw_lens[i] // 3) for i in range(n_q)], dtype=np.float64)

    # Window long queries cleanly into overlapping windows so chromosomes/contigs never cap at top_k!
    strand_seqs: list[np.ndarray] = []
    strand_to_q_l: list[int] = []
    strand_is_rc_l: list[bool] = []
    strand_wstart_l: list[int] = []
    strand_wend_l: list[int] = []

    if is_prot:
        for qi, (_, seq) in enumerate(recs):
            strand_seqs.append(_protein_str_to_u8(seq))
            strand_to_q_l.append(qi); strand_is_rc_l.append(False)
            strand_wstart_l.append(0); strand_wend_l.append(len(seq))
    else:
        for qi, (_, seq) in enumerate(recs):
            sb = seq.encode("ascii", "replace")
            for ws, we in _window_spans(len(sb), FAST_WIN_NT, FAST_STRIDE_NT):
                sub = sb[ws:we]
                strand_seqs.append(_dna_to_3frame_interleaved(sub, codon_lut))
                strand_to_q_l.append(qi); strand_is_rc_l.append(False)
                strand_wstart_l.append(ws); strand_wend_l.append(we)
                rc = sub.translate(_RC_TRANS)[::-1]
                strand_seqs.append(_dna_to_3frame_interleaved(rc, codon_lut))
                strand_to_q_l.append(qi); strand_is_rc_l.append(True)
                strand_wstart_l.append(ws); strand_wend_l.append(we)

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
            q_aa_flat[q_offsets[i]:q_offsets[i + 1]] = a

    # Prefilter cap scales cleanly with max_target_seqs (so --max-target-seqs 500 is honored on 1-block indexes!),
    # while DP only expands beyond top_k for candidates passing the exact Karlin-Altschul ungapped E-value gate!
    pref_k = max(int(top_k), int(max_target_seqs))
    # Exact BLOSUM62 ungapped score threshold for ranks > top_k: K_u * L_q * N_db * exp(-lam_u * s * HALFBIT_TO_NAT) <= max(10, 100*evalue)
    ev_gate_u = max(10.0, float(evalue) * 100.0)
    lam_u_hb = _B62_LAM_REF * HALFBIT_TO_NAT
    n_str_u = 1.0 if is_prot else 2.0
    s_ungap_ext_q = np.ceil(
        np.log(np.maximum(1.0, 0.134 * n_str_u * q_lens_aa * max(1.0, float(idx.total_aa)) / ev_gate_u)) / max(1e-6, lam_u_hb)
    ).astype(np.int32)

    t_pref = t_dp = t_ev = t_tb = 0.0
    n_dp_total = n_surv_total = 0
    # Dedup best hit per (qi, target_name) across windows & blocks cleanly!
    best_per_qt_all: list[dict[str, tuple[float, float, str]]] = [{} for _ in range(n_q)]

    for bdir in idx.block_dirs:
        t_offsets = np.load(bdir / "t_offsets.npy", mmap_mode="r")
        t_aa = np.load(bdir / "t_aa.npy", mmap_mode="r")
        t_names = (bdir / "names.txt").read_text().splitlines()
        Nt = len(t_names)
        if Nt == 0 or Ns == 0:
            del t_aa
            continue

        tp0 = time.perf_counter()
        out_t = np.empty(Ns * pref_k, dtype=np.int32)
        out_s = np.empty(Ns * pref_k, dtype=np.int16)
        out_qp = np.empty(Ns * pref_k, dtype=np.int32)
        out_tp = np.empty(Ns * pref_k, dtype=np.int32)
        out_c = np.empty(Ns, dtype=np.int32)
        lib.fast_cpu_prefilter_r11_w7(
            Ns, _ptr(q_offsets), _ptr(q_aa_flat), q_stride,
            Nt, _ptr(t_offsets), _ptr(t_aa),
            int(n_shapes), int(min_ungap), int(xdrop), int(pref_k), int(diag_win),
            _ptr(out_t), _ptr(out_s), _ptr(out_qp), _ptr(out_tp), _ptr(out_c),
        )
        t_pref += time.perf_counter() - tp0

        n_cand = int(out_c.sum())
        if n_cand == 0:
            del out_t, out_s, out_qp, out_tp, out_c, t_aa
            continue

        # Select top `top_k` candidates per strand PLUS any rank `>= top_k` passing exact KA ungapped E-value gate!
        # Kernel rows are packed back to back: row i holds out_c[i] candidates, best first.
        pt, pqp, ptp = out_t[:n_cand], out_qp[:n_cand], out_tp[:n_cand]
        if pref_k > top_k and int(out_c.max()) > top_k:
            thr_s = s_ungap_ext_q[strand_to_q]
            if int(thr_s.min()) >= -32768 and int(thr_s.max()) <= 32767:
                thr_s = thr_s.astype(np.int16)
            keep = out_s[:n_cand] >= np.repeat(thr_s, out_c)
            del out_s
            rk_dtype = np.int32 if n_cand <= 0x7FFFFFFF else np.int64
            rk = np.arange(n_cand, dtype=rk_dtype)
            rk -= np.repeat(np.cumsum(out_c, dtype=rk_dtype) - out_c, out_c)
            keep |= rk < top_k
            del rk
            pq = np.repeat(np.arange(Ns, dtype=np.int32), out_c)[keep]
            del out_c
            pt = pt[keep]
            del out_t
            pqp = pqp[keep]
            del out_qp
            ptp = ptp[keep]
            del out_tp, keep
            if len(pq) == 0:
                del pq, pt, pqp, ptp, t_aa
                continue
        else:
            del out_s
            pq = np.repeat(np.arange(Ns, dtype=np.int32), out_c)
            del out_c, out_t, out_qp, out_tp
        ql_full = (q_offsets[pq + 1] - q_offsets[pq]).astype(np.int32)
        tl_full = (t_offsets[pt + 1] - t_offsets[pt]).astype(np.int32)
        half_w = (tl_full + FAST_HALF_BAND) * q_stride
        p_qoff = np.ascontiguousarray(np.where(ql_full > 2 * half_w + 64, np.maximum(0, pqp - half_w), 0), dtype=np.int32)
        p_qend = np.where(ql_full > 2 * half_w + 64, np.minimum(ql_full, pqp + half_w), ql_full).astype(np.int32)
        p_qlen = np.ascontiguousarray(p_qend - p_qoff, dtype=np.int32)
        del ql_full, half_w, p_qend
        n_dp_total += len(pq)

        td0 = time.perf_counter()
        sc_fwd = np.empty(len(pq), dtype=np.float32)
        lib.fast_cpu_sw_b62_banded_batch(
            len(pq), _ptr(pq), _ptr(pt), _ptr(pqp), _ptr(ptp),
            _ptr(q_offsets), _ptr(q_aa_flat), q_stride,
            _ptr(t_offsets), _ptr(t_aa), FAST_HALF_BAND,
            FAST_GO, FAST_GE, FAST_FS, FAST_STOP_PEN, _ptr(sc_fwd),
        )
        t_dp += time.perf_counter() - td0

        te0 = time.perf_counter()
        p_areas = _pair_bonferroni_area_vec(
            q_lens_aa[strand_to_q[pq]], tl_full.astype(np.float64),
            float(idx.total_aa), idx.total_targets, K0, h_ent, is_prot,
        )
        del tl_full
        nom_ev = _clamped_exp_ev(K0 * p_areas, 1.25 * lam0 * sc_fwd.astype(np.float64))
        nom_idx = np.nonzero(nom_ev <= max(10.0, evalue * 100.0))[0]
        del nom_ev
        if len(nom_idx) == 0:
            t_ev += time.perf_counter() - te0
            del pq, pt, pqp, ptp, p_qoff, p_qlen, sc_fwd, p_areas, nom_idx, t_aa
            continue

        s_pq = np.ascontiguousarray(pq[nom_idx], dtype=np.int32)
        s_pt = np.ascontiguousarray(pt[nom_idx], dtype=np.int32)
        s_po = np.ascontiguousarray(p_qoff[nom_idx], dtype=np.int32)
        s_pl = np.ascontiguousarray(p_qlen[nom_idx], dtype=np.int32)
        s_sc = sc_fwd[nom_idx]
        del pq, pt, p_qoff, p_qlen, sc_fwd

        lam_ratio = _solve_b62_mgf_ratio_cpp(s_pq, s_pt, s_po, s_pl, q_offsets, q_aa_flat, t_offsets, t_aa, is_prot)
        ex_l2 = lam0 * lam_ratio.astype(np.float64) * s_sc.astype(np.float64)
        ev_l2 = _clamped_exp_ev(K0 * p_areas[nom_idx], ex_l2)
        keep2 = np.nonzero(ev_l2 <= evalue)[0]
        if len(keep2) == 0:
            t_ev += time.perf_counter() - te0
            del s_pq, s_pt, s_po, s_pl, s_sc, pqp, ptp, p_areas, nom_idx, lam_ratio, ex_l2, ev_l2, t_aa
            continue

        k_pq = np.ascontiguousarray(s_pq[keep2], dtype=np.int32)
        k_pt = np.ascontiguousarray(s_pt[keep2], dtype=np.int32)
        k_po = np.ascontiguousarray(s_po[keep2], dtype=np.int32)
        k_pl = np.ascontiguousarray(s_pl[keep2], dtype=np.int32)
        k_qp = np.ascontiguousarray(pqp[nom_idx[keep2]], dtype=np.int32)
        k_tp = np.ascontiguousarray(ptp[nom_idx[keep2]], dtype=np.int32)
        k_sc = s_sc[keep2].astype(np.float64)
        k_lr = lam_ratio[keep2].astype(np.float64)
        k_ar = p_areas[nom_idx[keep2]]
        log_k0 = math.log(max(1e-30, K0))
        inv_ln2 = 1.0 / math.log(2.0)
        k_ev_l2 = ev_l2[keep2]
        k_bits_l2 = np.maximum(0.0, (ex_l2[keep2] - log_k0) * inv_ln2)
        del s_pq, s_pt, s_po, s_pl, s_sc, pqp, ptp, p_areas, nom_idx, lam_ratio, ex_l2, ev_l2

        _ln2 = math.log(2.0)
        _hb_f32 = np.float32(0.34657359027997264)
        k_qi_all = strand_to_q[k_pq]
        k_t_lens = (t_offsets[k_pt + 1] - t_offsets[k_pt]).astype(np.float64)
        k_q_lens = np.minimum(q_lens_aa[k_qi_all], np.maximum(1.0, k_pl.astype(np.float64) / q_stride))
        k_mu_rev = np.log(np.maximum(1.0, K_rev * k_q_lens * k_t_lens)) / max(0.05, lam_rev)
        k_eff_lam = lam0 * k_lr
        k_scale = K0 * k_ar
        del k_q_lens, k_t_lens, k_lr, k_ar

        def _compute_stop_scores_vec(
            w_idx: np.ndarray,
            mu_rev: np.ndarray,
            eff_lam: np.ndarray,
            scale_w: np.ndarray,
            has_prev: np.ndarray | None,
            prev_ev_a: np.ndarray | None,
            prev_bs_a: np.ndarray | None,
        ) -> np.ndarray:
            sc_fwd_w = k_sc[w_idx]
            W = len(w_idx)
            if evalue <= 0.0:
                req_ex = np.full(W, 700.0, dtype=np.float64)
            else:
                req_ex = np.where(
                    scale_w > evalue,
                    np.minimum(700.0, np.log(np.maximum(1.0, scale_w / evalue))),
                    -1.0,
                )
            any_prev = (has_prev is not None) and bool(np.any(has_prev))
            if any_prev:
                hp = has_prev
                pe = prev_ev_a[hp]; pb = prev_bs_a[hp]; sc_a = scale_w[hp]
                rp = np.full(len(pe), -1.0, dtype=np.float64)
                m_z = pe <= 0.0
                if np.any(m_z):
                    rp[m_z] = np.maximum(700.0, log_k0 + pb[m_z] * _ln2)
                m_gt = (~m_z) & (sc_a > pe)
                if np.any(m_gt):
                    rp[m_gt] = np.minimum(700.0, np.log(sc_a[m_gt] / pe[m_gt]))
                m_eq = (~m_z) & (~m_gt) & (sc_a == pe)
                if np.any(m_eq):
                    rp[m_eq] = np.maximum(0.0, log_k0 + pb[m_eq] * _ln2)
                req_ex[hp] = np.maximum(req_ex[hp], rp)
            valid = (req_ex >= 0.0) & (eff_lam > 0.0)
            req_sc = np.where(valid, req_ex / np.maximum(eff_lam, 1e-30), 0.0)
            rev_lim = mu_rev + np.maximum(0.0, sc_fwd_w - req_sc)
            valid = valid & np.isfinite(rev_lim) & (rev_lim < 2.0e9 * HALFBIT_TO_NAT)
            s_stop = np.where(valid, np.maximum(1.0, np.ceil(rev_lim / HALFBIT_TO_NAT)), 0.0).astype(np.int32)
            chk = np.nonzero(s_stop > 0)[0]
            while len(chk) > 0:
                sc_rev_c = (s_stop[chk].astype(np.float32) * _hb_f32).astype(np.float64)
                sc_corr_c = np.maximum(0.0, sc_fwd_w[chk] - np.maximum(0.0, sc_rev_c - mu_rev[chk]))
                ex_c = eff_lam[chk] * sc_corr_c
                ev_c = _clamped_exp_ev(scale_w[chk], ex_c)
                still_wins = ev_c <= evalue
                if any_prev:
                    hp_c = has_prev[chk]
                    if np.any(hp_c):
                        bs_c = np.maximum(0.0, (ex_c - log_k0) * inv_ln2)
                        beats_p = (ev_c < prev_ev_a[chk]) | ((ev_c == prev_ev_a[chk]) & (bs_c > prev_bs_a[chk]))
                        still_wins = still_wins & ((~hp_c) | beats_p)
                bump = chk[still_wins]
                if len(bump) == 0:
                    break
                overflow = s_stop[bump] >= 2_000_000_000
                s_stop[bump[overflow]] = 0
                ok = bump[~overflow]
                if len(ok) == 0:
                    break
                s_stop[ok] += 1
                chk = ok
            return np.ascontiguousarray(s_stop, dtype=np.int32)

        def _run_l3_rev(w_idx: np.ndarray, has_prev=None, prev_ev_a=None, prev_bs_a=None):
            w_pq = np.ascontiguousarray(k_pq[w_idx], dtype=np.int32)
            w_pt = np.ascontiguousarray(k_pt[w_idx], dtype=np.int32)
            w_po = np.ascontiguousarray(k_po[w_idx], dtype=np.int32)
            w_pl = np.ascontiguousarray(k_pl[w_idx], dtype=np.int32)
            mu_rev = k_mu_rev[w_idx]
            eff_lam = k_eff_lam[w_idx]
            scale_w = k_scale[w_idx]
            w_stop = _compute_stop_scores_vec(w_idx, mu_rev, eff_lam, scale_w, has_prev, prev_ev_a, prev_bs_a)
            sc_rev = np.empty(len(w_idx), dtype=np.float32)
            lib.fast_cpu_sw_b62_batch_stop(
                len(w_idx), _ptr(w_pq), _ptr(w_pt), _ptr(w_po), _ptr(w_pl), _ptr(q_offsets), _ptr(q_aa_flat), q_stride,
                _ptr(t_offsets), _ptr(t_aa), 1,
                FAST_GO, FAST_GE, FAST_FS, FAST_STOP_PEN, 0, _ptr(w_stop), _ptr(sc_rev),
            )
            excess_rev = np.maximum(0.0, sc_rev.astype(np.float64) - mu_rev)
            sc_corr = np.maximum(0.0, k_sc[w_idx] - excess_rev)
            ev_f = _clamped_exp_ev(scale_w, eff_lam * sc_corr)
            bs_f = np.maximum(0.0, (eff_lam * sc_corr - log_k0) * inv_ln2)
            return ev_f, bs_f

        if is_prot or len(keep2) <= 1:
            w_all = np.arange(len(keep2), dtype=np.int64)
            ev_f, bs_f = _run_l3_rev(w_all)
            pass_w = np.nonzero(ev_f <= evalue)[0]
            n_surv_total += len(pass_w)
            t_ev += time.perf_counter() - te0
            if len(pass_w) == 0:
                del t_aa
                continue
            tb0 = time.perf_counter()
            if len(pass_w) > 1:
                p_qi = k_qi_all[pass_w].astype(np.int64)
                p_ti = k_pt[pass_w].astype(np.int64)
                ord_p = np.lexsort((-bs_f[pass_w], ev_f[pass_w], p_ti, p_qi))
                p_keys = (p_qi[ord_p] << 32) | p_ti[ord_p]
                u_mask = np.empty(len(ord_p), dtype=bool); u_mask[0] = True
                u_mask[1:] = p_keys[1:] != p_keys[:-1]
                best_j = pass_w[ord_p[u_mask]]
            else:
                best_j = pass_w
            f_qi = k_qi_all[best_j].astype(np.int32)
            f_ti = k_pt[best_j].astype(np.int32)
            f_ev = ev_f[best_j]
            f_bits = bs_f[best_j]
            f_k = best_j.astype(np.int64)
        else:
            # 100% vectorized wave-batched branch-and-bound (zero Python dict loops -> bit-exact!)
            _k_qi = k_qi_all.astype(np.int64)
            _k_ti = k_pt.astype(np.int64)
            _ord = np.lexsort((-k_bits_l2, k_ev_l2, _k_ti, _k_qi))
            _keys = (_k_qi[_ord] << 32) | _k_ti[_ord]
            starts = np.concatenate(([0], np.nonzero(_keys[1:] != _keys[:-1])[0] + 1))
            ends = np.concatenate((starts[1:], [len(_ord)]))
            G = len(starts)
            g_has = np.zeros(G, dtype=np.bool_)
            g_ev = np.full(G, np.inf, dtype=np.float64)
            g_bs = np.full(G, -np.inf, dtype=np.float64)
            g_idx = np.full(G, -1, dtype=np.int64)
            pos = starts.copy()
            active = np.arange(G, dtype=np.int64)
            while len(active) > 0:
                w_idx = _ord[pos[active]]
                ev_f, bs_f = _run_l3_rev(w_idx, g_has[active], g_ev[active], g_bs[active])
                pass_m = ev_f <= evalue
                n_surv_total += int(pass_m.sum())
                if np.any(pass_m):
                    pm_i = np.nonzero(pass_m)[0]
                    ag = active[pm_i]
                    ew = ev_f[pm_i]; bw = bs_f[pm_i]; iw = w_idx[pm_i]
                    better = (~g_has[ag]) | (ew < g_ev[ag]) | ((ew == g_ev[ag]) & (bw > g_bs[ag]))
                    if np.any(better):
                        bg = ag[better]
                        g_has[bg] = True
                        g_ev[bg] = ew[better]
                        g_bs[bg] = bw[better]
                        g_idx[bg] = iw[better]
                pos[active] += 1
                more = pos[active] < ends[active]
                if not np.any(more):
                    break
                cand_g = active[more]
                c_idx = _ord[pos[cand_g]]
                keep_g = (~g_has[cand_g]) | (k_ev_l2[c_idx] < g_ev[cand_g]) | ((k_ev_l2[c_idx] == g_ev[cand_g]) & (k_bits_l2[c_idx] > g_bs[cand_g]))
                active = cand_g[keep_g]

            t_ev += time.perf_counter() - te0
            won = np.nonzero(g_has)[0]
            if len(won) == 0:
                del t_aa
                continue
            tb0 = time.perf_counter()
            f_k = g_idx[won]
            f_qi = k_qi_all[f_k].astype(np.int32)
            f_ti = k_pt[f_k].astype(np.int32)
            f_ev = g_ev[won]
            f_bits = g_bs[won]

        cap_lim = max_target_seqs if not allow_multi_target_per_window else max(max_target_seqs, Nt)
        sel = _select_traceback_order(f_qi, f_ti, f_ev, f_bits, cap_lim)
        M = len(sel)
        if M == 0:
            del f_qi, f_ti, f_ev, f_bits, f_k, sel, t_aa
            t_tb += time.perf_counter() - tb0
            continue

        tb_qi = f_qi[sel]
        tb_pt = np.ascontiguousarray(f_ti[sel], dtype=np.int32)
        tb_ev = f_ev[sel]
        tb_bs = f_bits[sel]
        sel_k = f_k[sel]
        del f_qi, f_ti, f_ev, f_bits, f_k, sel

        tb_pq = np.ascontiguousarray(k_pq[sel_k], dtype=np.int32)
        tb_qp = np.ascontiguousarray(k_qp[sel_k], dtype=np.int32)
        tb_tp = np.ascontiguousarray(k_tp[sel_k], dtype=np.int32)
        del sel_k
        tb_out = np.empty(M * 10, dtype=np.int32)
        lib.fast_cpu_sw_b62_banded_traceback(
            M, _ptr(tb_pq), _ptr(tb_pt), _ptr(tb_qp), _ptr(tb_tp), _ptr(q_offsets), _ptr(q_aa_flat), q_stride,
            _ptr(t_offsets), _ptr(t_aa), FAST_HALF_BAND,
            FAST_GO, FAST_GE, FAST_FS, FAST_STOP_PEN, _ptr(tb_out),
        )
        # Final native reader is synchronous; formatting needs only t_offsets and t_names.
        del t_aa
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
        del tb_iter, tb_out, tb_qi, tb_pt, tb_ev, tb_bs, tb_pq, tb_qp, tb_tp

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
) -> dict:
    """Zero-torch, zero-neural-encoder sequence-only CPU search (`blastx` or `blastp`) with streaming chunks."""
    t0 = time.perf_counter()
    cols = _parse_outfmt(outfmt)
    lib = _load_seqcpu_lib()
    idx = target_index if isinstance(target_index, FastAAIndex) else FastAAIndex(target_index)
    is_prot = (mode == "blastp")
    cal_d = (cal or load_bundled_fast_cal())[mode]
    csize = int(chunk_size) if chunk_size is not None else (FAST_DEFAULT_CHUNK_AA if is_prot else FAST_DEFAULT_CHUNK_NT)

    n_q_total = n_rows = n_dp_total = n_surv_total = 0
    t_pref = t_dp = t_ev = t_tb = 0.0
    fout, close = (_open_text_out(out_tsv) if out_tsv is not None else (None, False))
    try:
        for recs in _iter_query_chunks(query_fasta, csize):
            n_q_total += len(recs)
            per_q_hits, st = _search_chunk(
                recs, idx, lib, mode, genetic_code, evalue, max_target_seqs, cols,
                n_shapes, min_ungap, xdrop, top_k, cal_d,
                diag_win=diag_win,
                allow_multi_target_per_window=_allow_multi_target_per_window,
            )
            t_pref += st["t_pref"]; t_dp += st["t_dp"]; t_ev += st["t_ev"]; t_tb += st["t_tb"]
            n_dp_total += st["n_dp"]; n_surv_total += st["n_surv"]
            if fout is not None:
                for hs in per_q_hits:
                    for h in hs:
                        # tblastn/tblastx rescale and re-rank these rows, so hand them the unrounded E-value and bits.
                        fout.write(f"{h[0]!r}\t{-h[1]!r}\t{h[3]}" if _exact_prefix else h[3]); n_rows += 1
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
    cal_bx = load_bundled_fast_cal()["blastx"]
    K0 = float(cal_bx["K0"])
    h_ent = float(cal_bx["h_entropy"])

    with tempfile.TemporaryDirectory(prefix="parallax_fast_tn_") as td:
        td_p = Path(td)
        q_path = _materialize_if_stdin(query_protein, td_p, "query_stdin.faa")
        s_path = _materialize_if_stdin(subject_nuc, td_p, "subj_stdin.fna")
        q_recs = list(iter_sequences_fast(q_path))
        s_recs = list(iter_sequences_fast(s_path))
        q_order = [nm for nm, _ in q_recs]
        n_q_prot = max(1, len(q_recs))
        q_tot_aa = max(1, sum(len(s) for _, s in q_recs))
        n_subj = max(1, len(s_recs))
        s_tot_aa = max(1, sum(max(1, len(s) // 3) for _, s in s_recs))

        q_fp = _file_fingerprint(q_path, "|mode=fast_tblastn_v2")
        q_idx = Path(query_db) if query_db else (td_p / "q.pxdb")
        if not _check_or_prepare_fast_cache(q_idx, q_fp, "fast_tblastn"):
            makedb_aa_only(q_path, q_idx, quiet=True)
            mf = json.loads((q_idx / "manifest.json").read_text())
            mf["source_fingerprint"] = q_fp
            mf["cache_kind"] = "fast_tblastn"
            (q_idx / "manifest.json").write_text(json.dumps(mf, indent=2) + "\n")

        # Widen internal swapped-role E-value threshold using exact 4-corner Bonferroni area ratio max(A_bx / A_tn)!
        q_lens_arr = [max(1.0, float(len(s))) for _, s in q_recs] or [1.0]
        s_lens_arr = [max(1.0, float(len(s) // 3)) for _, s in s_recs] or [1.0]
        q_min, q_max = min(q_lens_arr), max(q_lens_arr)
        s_min, s_max = min(s_lens_arr), max(s_lens_arr)
        lh_tn_est = math.log(max(1.0, K0 * (2.0 * q_max) * float(s_tot_aa))) / max(1e-6, h_ent)
        q_mid = min(q_max, max(q_min, lh_tn_est))
        q_corners = np.array([q_min, q_min, q_mid, q_mid, q_max, q_max], dtype=np.float64)
        s_corners = np.array([s_min, s_max, s_min, s_max, s_min, s_max], dtype=np.float64)
        a_bx_c = _pair_bonferroni_area_vec(s_corners, q_corners, float(q_tot_aa), n_q_prot, K0, h_ent, False)
        a_tn_c = _pair_bonferroni_area_vec(q_corners, s_corners, float(s_tot_aa), n_subj, K0, h_ent, False)
        max_ratio = float(np.max(a_bx_c / np.maximum(1e-30, a_tn_c)))
        ev_inner = min(1e9, float(evalue) * max(1.1, max_ratio * 1.5))
        raw_tsv = td_p / "swapped.tsv"
        res = fast_search(
            s_path, q_idx, out_tsv=raw_tsv, mode="blastx",
            genetic_code=genetic_code, evalue=ev_inner,
            max_target_seqs=max(int(max_target_seqs), n_q_prot),
            outfmt="qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qlen slen frames",
            quiet=quiet,
            _allow_multi_target_per_window=True,
            _exact_prefix=True,
        )

        # Rescale swapped-role blastx E-values by exact Bonferroni area ratio A_tn / A_bx (matching modes.py::tblastn)!
        # A_bx used (q=subject_nt/3, t=protein_aa, db=Q_tot_aa, N=N_q_prot);
        # A_tn uses (q=protein_aa,   t=subject_nt/3, db=S_tot_aa, N=N_subj).
        # Result: ev_tn = K0 * A_tn * exp(-eff_lam * sc_corr) — completely independent of unrelated query proteins!
        by_q: dict[str, list[tuple[float, float, str, str]]] = {}
        with open(raw_tsv, "rt") as _raw_fh:
            for ln in _raw_fh:
                ln = ln.rstrip("\r\n")
                if not ln.strip():
                    continue
                c = ln.split("\t")
                ev_bx_s, bs_x, s_id, q_id, pid, alen, mm, go, ss, se, qs, qe, _, bs_s, slen_nt_s, qlen_aa_s, fr = c
                q_aa = max(1.0, float(int(qlen_aa_s)))
                s_aa = max(1.0, float(int(slen_nt_s) // 3))
                a_bx = float(_pair_bonferroni_area_vec(np.array([s_aa]), np.array([q_aa]), float(q_tot_aa), n_q_prot, K0, h_ent, False)[0])
                a_tn = float(_pair_bonferroni_area_vec(np.array([q_aa]), np.array([s_aa]), float(s_tot_aa), n_subj, K0, h_ent, False)[0])
                ev_tn = float(ev_bx_s) * (a_tn / max(1e-30, a_bx))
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


def _fit_null_pairs_per_target_exact(
    n_queries: int,
    pair_qi: np.ndarray,
    pair_z: np.ndarray,
    pair_tlen: np.ndarray,
    q_aa_lens: np.ndarray,
    db_tot_aa: int,
    n_targets_db: int,
    is_protein: bool,
    h_ent: float = 0.38,
) -> tuple[float, float]:
    """Exact upper-half (U >= Q50) conditional Gumbel MLE matching evalue.py::fit_from_null_pairs_per_target."""
    Nq = int(n_queries)
    pqi = np.ascontiguousarray(pair_qi, dtype=np.int64)
    pz = np.ascontiguousarray(pair_z, dtype=np.float64)
    ptl = np.ascontiguousarray(pair_tlen, dtype=np.float64)
    ql = np.ascontiguousarray(q_aa_lens, dtype=np.float64)
    ln2 = math.log(2.0)
    lam = 0.80
    K_cur = 0.041 if is_protein else 0.082
    for _ in range(12):
        log_A = np.log(_pair_bonferroni_area_vec(ql[pqi], ptl, float(db_tot_aa), n_targets_db, K_cur, h_ent, is_protein))
        cand_u = pz - log_A / lam
        u = np.full(Nq, -np.inf, dtype=np.float64)
        np.maximum.at(u, pqi, cand_u)
        no_hit = ~np.isfinite(u)
        if np.any(no_hit):
            mean_tl = np.full(int(np.sum(no_hit)), float(db_tot_aa) / max(1, n_targets_db))
            u[no_hit] = -np.log(_pair_bonferroni_area_vec(ql[no_hit], mean_tl, float(db_tot_aa), n_targets_db, K_cur, h_ent, is_protein)) / lam
        q50 = float(np.median(u))
        x = u[u >= q50] - q50
        if len(x) < 4 or float(np.max(x)) <= 1e-8:
            break
        sx = float(np.sum(x))
        nx = float(len(x))
        best_ll = -1e30; best_lam = lam
        for lt in np.linspace(0.30, 1.40, 111):
            ll = nx * math.log(float(lt)) - float(lt) * sx - ln2 * float(np.sum(np.exp(-float(lt) * x)))
            if ll > best_ll:
                best_ll = ll; best_lam = float(lt)
        for lt in np.linspace(max(0.30, best_lam - 0.015), min(1.40, best_lam + 0.015), 31):
            ll = nx * math.log(float(lt)) - float(lt) * sx - ln2 * float(np.sum(np.exp(-float(lt) * x)))
            if ll > best_ll:
                best_ll = ll; best_lam = float(lt)
        lam = best_lam
        K_cur = max(1e-8, min(10.0, ln2 * math.exp(lam * q50)))
    return round(lam, 4), float(f"{K_cur:.6e}")


def calibrate_fast_b62(
    fasta_path: str | Path,
    n_targets: int = 2000,
    n_queries: int = 500,
    seed: int = 4242,
    use_prefilter: bool = True,
) -> dict:
    """Calibrate pure-BLOSUM62 (lam0, K0, lam_rev, K_rev) using the exact search pipeline on reversed null queries."""
    lib = _load_seqcpu_lib()
    recs = list(iter_sequences_fast(fasta_path))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(recs))
    t_recs = [recs[i] for i in perm[:n_targets]]
    q_recs = [recs[i] for i in perm[n_targets:n_targets + n_queries]]

    t_seqs = [_protein_str_to_u8(s) for _, s in t_recs]
    t_off = np.zeros(len(t_seqs) + 1, dtype=np.int64)
    for i, a in enumerate(t_seqs):
        t_off[i + 1] = t_off[i] + len(a)
    t_aa = np.concatenate(t_seqs)
    t_lens = (t_off[1:] - t_off[:-1]).astype(np.float64)
    db_aa = int(len(t_aa))

    codon_lut = get_codon_table(1)
    aa_to_codons: list[list[str]] = [[] for _ in range(20)]
    bases = "ACGT"
    for c_i in range(64):
        aa = int(codon_lut[c_i])
        if aa < 20:
            aa_to_codons[aa].append(bases[(c_i >> 4) & 3] + bases[(c_i >> 2) & 3] + bases[c_i & 3])

    def _back_translate_rand(ua: np.ndarray) -> bytes:
        return "".join(
            aa_to_codons[int(x)][int(rng.integers(len(aa_to_codons[int(x)])))] if int(x) < 20 else "NNN"
            for x in ua
        ).encode("ascii")

    h_ent = 0.38
    out_cal = {}
    for mode in ("blastp", "blastx"):
        is_p = (mode == "blastp")
        q_st = 1 if is_p else 3
        if is_p:
            q_seqs = [_protein_str_to_u8(s[:400][::-1]) for _, s in q_recs]
            q_aa_lens = np.array([len(a) for a in q_seqs], dtype=np.float64)
            s_to_q = np.arange(len(q_seqs), dtype=np.int32)
        else:
            q_seqs, q_aa_lens_l, s_to_q_l = [], [], []
            strata = (50, 120, 220, 350)
            for qi, (_, s) in enumerate(q_recs):
                tl = strata[qi % len(strata)]
                ua = _protein_str_to_u8(s[:tl][::-1])
                dna = _back_translate_rand(ua)
                q_seqs.append(_dna_to_3frame_interleaved(dna, codon_lut))
                q_aa_lens_l.append(len(ua)); s_to_q_l.append(qi)
                q_seqs.append(_dna_to_3frame_interleaved(dna.translate(_RC_TRANS)[::-1], codon_lut))
                q_aa_lens_l.append(len(ua)); s_to_q_l.append(qi)
            q_aa_lens = np.array(q_aa_lens_l, dtype=np.float64)
            s_to_q = np.array(s_to_q_l, dtype=np.int32)

        q_off = np.zeros(len(q_seqs) + 1, dtype=np.int64)
        for i, a in enumerate(q_seqs):
            q_off[i + 1] = q_off[i] + len(a)
        q_aa = np.concatenate(q_seqs)
        Ns, Nt = len(q_seqs), len(t_seqs)

        if use_prefilter:
            out_t = np.empty(Ns * FAST_TOP_K, dtype=np.int32)
            out_s = np.empty(Ns * FAST_TOP_K, dtype=np.int16)
            out_qp = np.empty(Ns * FAST_TOP_K, dtype=np.int32)
            out_tp = np.empty(Ns * FAST_TOP_K, dtype=np.int32)
            out_c = np.empty(Ns, dtype=np.int32)
            lib.fast_cpu_prefilter_r11_w7(
                Ns, _ptr(q_off), _ptr(q_aa), q_st, Nt, _ptr(t_off), _ptr(t_aa),
                FAST_N_SHAPES, FAST_MIN_UNGAP, FAST_XDROP, FAST_TOP_K, FAST_DIAG_WIN,
                _ptr(out_t), _ptr(out_s), _ptr(out_qp), _ptr(out_tp), _ptr(out_c),
            )
            spq = np.repeat(np.arange(Ns, dtype=np.int32), out_c)
            spt, spqp, sptp = out_t[:len(spq)], out_qp[:len(spq)], out_tp[:len(spq)]
            spo = np.zeros(len(spq), dtype=np.int32)
            spl = np.ascontiguousarray((q_off[spq + 1] - q_off[spq]).astype(np.int32))
            ssc_f = np.empty(len(spq), dtype=np.float32)
            lib.fast_cpu_sw_b62_banded_batch(
                len(spq), _ptr(spq), _ptr(spt), _ptr(spqp), _ptr(sptp),
                _ptr(q_off), _ptr(q_aa), q_st, _ptr(t_off), _ptr(t_aa), FAST_HALF_BAND,
                FAST_GO, FAST_GE, FAST_FS, FAST_STOP_PEN, _ptr(ssc_f),
            )
            ssc = ssc_f.astype(np.float64)
        else:
            pq = np.repeat(np.arange(Ns, dtype=np.int32), Nt)
            pt = np.tile(np.arange(Nt, dtype=np.int32), Ns)
            po_c = np.zeros(len(pq), dtype=np.int32)
            pl_c = np.ascontiguousarray((q_off[pq + 1] - q_off[pq]).astype(np.int32))
            sc_fwd = np.empty(len(pq), dtype=np.float32)
            lib.fast_cpu_sw_b62_batch(len(pq), _ptr(pq), _ptr(pt), _ptr(po_c), _ptr(pl_c), _ptr(q_off), _ptr(q_aa), q_st, _ptr(t_off), _ptr(t_aa), 0, FAST_GO, FAST_GE, FAST_FS, FAST_STOP_PEN, 0, _ptr(sc_fwd))
            sc_2d = sc_fwd.reshape(Ns, Nt)
            top_m = min(Nt, 12)
            top_t = np.argpartition(-sc_2d, top_m - 1, axis=1)[:, :top_m]
            spq = np.repeat(np.arange(Ns, dtype=np.int32), top_m)
            spt = np.ascontiguousarray(top_t.ravel(), dtype=np.int32)
            spo = np.zeros(len(spq), dtype=np.int32)
            spl = np.ascontiguousarray((q_off[spq + 1] - q_off[spq]).astype(np.int32))
            ssc = sc_2d[spq, spt].astype(np.float64)

        lr = _solve_b62_mgf_ratio_cpp(spq, spt, spo, spl, q_off, q_aa, t_off, t_aa, is_p).astype(np.float64)
        srev = np.empty(len(spq), dtype=np.float32)
        lib.fast_cpu_sw_b62_batch(len(spq), _ptr(spq), _ptr(spt), _ptr(spo), _ptr(spl), _ptr(q_off), _ptr(q_aa), q_st, _ptr(t_off), _ptr(t_aa), 1, FAST_GO, FAST_GE, FAST_FS, FAST_STOP_PEN, 0, _ptr(srev))

        ql_s = np.maximum(1.0, q_aa_lens[spq])
        tl_s = np.maximum(1.0, t_lens[spt])
        q_lens_uniq = q_aa_lens if is_p else q_aa_lens.reshape(len(q_recs), 2)[:, 0]

        lam_r, K_r = 0.80, 0.041
        for _it in range(3):
            mu_r = np.log(np.maximum(1.0, K_r * ql_s * tl_s)) / max(0.05, lam_r)
            s_corr = np.maximum(0.0, ssc - np.maximum(0.0, srev.astype(np.float64) - mu_r))
            z_k = lr * s_corr
            lam_fit, K_fit = _fit_null_pairs_per_target_exact(
                len(q_recs), s_to_q[spq], z_k, tl_s, q_lens_uniq, db_aa, Nt, is_p, h_ent=h_ent,
            )
            lam_r = lam_fit
            K_r = K_fit * (0.5 if not is_p else 1.0)

        out_cal[mode] = {
            "lam0": lam_fit,
            "K0": K_fit,
            "h_entropy": h_ent,
            "lam_rev": lam_fit,
            "K_rev": float(f"{K_r:.6e}"),
        }
    return out_cal
