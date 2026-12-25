"""Memory-bounded globally canonical target ordering for multi-block `makedb`.

Orders target sequences globally by the exact key `_execution._order` uses
(`blake2b-64(t_aa)`, `aa_len`, `name`, `t_aa`) and cuts blocks with the exact
`_execution._ranges` rule (`cur_aa + len <= block_aa_limit`, never splitting a
single target). Fresh multi-block `.pxdb` indexes built at `DEFAULT_BLOCK_AA_LIMIT`
therefore satisfy `_execution.execution_index(idx) is idx` with zero `$TMPDIR`
scratch spill and zero host copy at search time.

Memory usage stays bounded without loading the full FASTA into RAM:
- Seekable plain FASTAs use a two-pass byte-offset index (~32 B/sequence) and
  read each output block in sequential file-offset order (0 B temp disk).
- Compressed (`.gz`), FASTQ, headerless, or `stdin` inputs stay in RAM when
  they fit within one block, and otherwise partition into 256 radix buckets by
  the leading byte of the 64-bit `blake2b` digest (~1/256 DB RAM per bucket).
"""
from __future__ import annotations

import array
import hashlib
import os
import struct
import tempfile
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

def _ranges(offsets, capacity):
    """Contiguous half-open row ranges matching `_execution._ranges` identically."""
    i = 0
    while i < len(offsets) - 1:
        end = int(np.searchsorted(offsets, int(offsets[i]) + capacity, side="right")) - 1
        end = max(end, i + 1)
        yield i, end
        i = end
from .tables import _AA_ASCII_LUT, protein_to_aa_idx

_AA_TRANS_256 = _AA_ASCII_LUT.tobytes()
_REC_HDR = struct.Struct(">8sII")


def _aa_bytes_from_ascii(seq_b: bytes) -> bytes:
    return seq_b.translate(_AA_TRANS_256)


def _aa_bytes_from_str(seq: str) -> bytes:
    if not seq:
        return b""
    if seq.isascii():
        return seq.encode("ascii").translate(_AA_TRANS_256)
    return protein_to_aa_idx(seq).tobytes()


def _aa_digest_bytes(seq: str) -> bytes:
    return hashlib.blake2b(_aa_bytes_from_str(seq), digest_size=8).digest()


def _parse_fasta_record_bytes(raw: bytes, seq_idx: int) -> tuple[str, str]:
    """Parse one raw FASTA record slice identically to `engine.iter_sequences`."""
    lines = raw.splitlines()
    name = f"seq_{seq_idx}"
    parts: list[str] = []
    saw_hdr = False
    for ln in lines:
        if ln.isascii():
            s_b = ln.strip()
            if not s_b:
                continue
            if not saw_hdr and s_b.startswith(b">"):
                sp = s_b[1:].split()
                name = sp[0].decode("ascii") if sp else f"seq_{seq_idx}"
                saw_hdr = True
            else:
                parts.append(s_b.decode("ascii"))
        else:
            s = ln.decode("utf-8", errors="ignore").strip()
            if not s:
                continue
            if not saw_hdr and s.startswith(">"):
                sp = s[1:].split()
                name = sp[0] if sp else f"seq_{seq_idx}"
                saw_hdr = True
            else:
                parts.append(s)
    return name, "".join(parts)


def _is_seekable_plain_fasta(path: str | Path) -> bool:
    if str(path) == "-":
        return False
    p = Path(path)
    if not p.is_file():
        return False
    try:
        with open(p, "rb") as fh:
            magic = fh.read(2)
            if magic == b"\x1f\x8b":
                return False
            fh.seek(0)
            while True:
                ln = fh.readline()
                if not ln:
                    return True  # empty file -> handled cleanly
                s = ln.strip() if ln.isascii() else ln.decode("utf-8", errors="ignore").strip().encode("utf-8")
                if s:
                    return s.startswith(b">")
    except OSError:
        return False


def _iter_seekable_fasta_blocks(path: Path, block_aa_limit: int) -> Iterator[tuple[int, list[tuple[str, str]]]]:
    """Two-pass O(32 B/seq) byte-offset canonical block builder for plain FASTAs."""
    hashes = array.array("Q")
    aa_lens = array.array("q")
    byte_starts = array.array("q")
    byte_lens = array.array("q")

    with open(path, "rb") as fh:
        # Pass 1: stream FASTA line-by-line, recording only (hash_u64, aa_len, start, len).
        rec_start = -1
        hasher = None
        cur_aa = 0
        while True:
            pos = fh.tell()
            ln = fh.readline()
            if not ln:
                break
            if ln.isascii():
                s_b = ln.strip()
                if not s_b:
                    continue
                if s_b.startswith(b">"):
                    if rec_start >= 0:
                        hashes.append(int.from_bytes(hasher.digest(), "big"))
                        aa_lens.append(cur_aa)
                        byte_starts.append(rec_start)
                        byte_lens.append(pos - rec_start)
                    rec_start = pos
                    hasher = hashlib.blake2b(digest_size=8)
                    cur_aa = 0
                else:
                    hasher.update(_aa_bytes_from_ascii(s_b))
                    cur_aa += len(s_b)
            else:
                s = ln.decode("utf-8", errors="ignore").strip()
                if not s:
                    continue
                if s.startswith(">"):
                    if rec_start >= 0:
                        hashes.append(int.from_bytes(hasher.digest(), "big"))
                        aa_lens.append(cur_aa)
                        byte_starts.append(rec_start)
                        byte_lens.append(pos - rec_start)
                    rec_start = pos
                    hasher = hashlib.blake2b(digest_size=8)
                    cur_aa = 0
                else:
                    aa_b = _aa_bytes_from_str(s)
                    hasher.update(aa_b)
                    cur_aa += len(aa_b)
        if rec_start >= 0:
            end_pos = fh.tell()
            hashes.append(int.from_bytes(hasher.digest(), "big"))
            aa_lens.append(cur_aa)
            byte_starts.append(rec_start)
            byte_lens.append(end_pos - rec_start)

        n = len(hashes)
        if n == 0:
            yield 0, []
            return

        h_np = np.frombuffer(hashes, dtype=np.uint64)
        l_np = np.frombuffer(aa_lens, dtype=np.int64)
        s_np = np.frombuffer(byte_starts, dtype=np.int64)
        bl_np = np.frombuffer(byte_lens, dtype=np.int64)

        order = (
            np.arange(n, dtype=np.int64)
            if (n <= 1 or bool(np.all(h_np[:-1] <= h_np[1:])))
            else np.argsort(h_np, kind="stable")
        )

        # Disambiguate ONLY tied 64-bit hashes using exact _execution._order tie-breaker:
        # (aa_len, name, t_aa_bytes).
        h_ord = h_np[order]
        links = h_ord[1:] == h_ord[:-1]
        if links.any():
            bounds = np.flatnonzero(np.diff(np.r_[False, links, False])).reshape(-1, 2)
            for a_i, b_i in bounds:
                run = order[a_i : b_i + 1]
                # Read tied slice in file-offset order for sequential I/O.
                keys = {}
                for k_i in run[np.argsort(s_np[run], kind="stable")]:
                    ki = int(k_i)
                    fh.seek(int(s_np[ki]))
                    nm, sq = _parse_fasta_record_bytes(fh.read(int(bl_np[ki])), ki)
                    keys[ki] = (int(l_np[ki]), nm, _aa_bytes_from_str(sq))
                order[a_i : b_i + 1] = sorted((int(k_i) for k_i in run), key=lambda ki: keys[ki])

        # Pass 2: cut blocks at exact _execution._ranges boundaries and read each block
        # in ascending file-offset order for sequential disk throughput.
        offs = np.empty(n + 1, dtype=np.int64)
        offs[0] = 0
        np.cumsum(l_np[order], out=offs[1:])

        for bid, (lo, hi) in enumerate(_ranges(offs, int(block_aa_limit))):
            blk_ids = order[lo:hi]
            m = len(blk_ids)
            recs_ord: list[tuple[str, str] | None] = [None] * m
            read_perm = np.argsort(s_np[blk_ids], kind="stable")
            for pos_in_blk in read_perm:
                p_i = int(pos_in_blk)
                ki = int(blk_ids[p_i])
                fh.seek(int(s_np[ki]))
                recs_ord[p_i] = _parse_fasta_record_bytes(fh.read(int(bl_np[ki])), ki)
            yield bid, recs_ord  # type: ignore[misc]


def _sort_records_canonical(recs: list[tuple[bytes, str, str]]) -> list[tuple[str, str]]:
    """Sort `(digest_8b, name, seq)` tuples in exact `_execution._order` order."""
    if len(recs) <= 1:
        return [(r[1], r[2]) for r in recs]
    recs.sort(key=lambda r: (r[0], len(r[2]), r[1]))
    # Disambiguate rare duplicate (digest, len, name) by encoded AA bytes.
    i = 0
    n = len(recs)
    while i < n - 1:
        if recs[i][0] == recs[i + 1][0] and len(recs[i][2]) == len(recs[i + 1][2]) and recs[i][1] == recs[i + 1][1]:
            j = i + 1
            while j + 1 < n and recs[j + 1][0] == recs[i][0] and len(recs[j + 1][2]) == len(recs[i][2]) and recs[j + 1][1] == recs[i][1]:
                j += 1
            recs[i : j + 1] = sorted(recs[i : j + 1], key=lambda r: _aa_bytes_from_str(r[2]))
            i = j + 1
        else:
            i += 1
    return [(r[1], r[2]) for r in recs]


def _iter_radix_stream_blocks(
    seq_iter: Iterator[tuple[str, str]],
    block_aa_limit: int,
) -> Iterator[tuple[int, list[tuple[str, str]]]]:
    """Bounded-RAM 256-bucket radix canonical sorter for `.gz`, FASTQ, or `stdin` streams."""
    cap = int(block_aa_limit)
    small_buf: list[tuple[bytes, str, str]] = []
    acc_aa = 0
    spilled = False
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    bucket_paths: list[Path] = []
    bucket_fhs = []
    bucket_counts = [0] * 256

    def _write_rec(d8: bytes, nm: str, sq: str) -> None:
        b_idx = d8[0]
        nm_b = nm.encode("utf-8", errors="ignore")
        sq_b = sq.encode("utf-8", errors="ignore")
        fh = bucket_fhs[b_idx]
        fh.write(_REC_HDR.pack(d8, len(nm_b), len(sq_b)))
        fh.write(nm_b)
        fh.write(sq_b)
        bucket_counts[b_idx] += 1

    try:
        for nm, sq in seq_iter:
            d8 = _aa_digest_bytes(sq)
            if not spilled:
                if small_buf and acc_aa + len(sq) > cap:
                    spilled = True
                    tmp_dir = tempfile.TemporaryDirectory(prefix="parallax_makedb_radix_")
                    root = Path(tmp_dir.name)
                    bucket_paths = [root / f"b{i:03d}.bin" for i in range(256)]
                    bucket_fhs = [open(p, "wb", buffering=65536) for p in bucket_paths]
                    for pd8, pnm, psq in small_buf:
                        _write_rec(pd8, pnm, psq)
                    small_buf.clear()
                    _write_rec(d8, nm, sq)
                else:
                    small_buf.append((d8, nm, sq))
                    acc_aa += len(sq)
            else:
                _write_rec(d8, nm, sq)

        if not spilled:
            yield 0, _sort_records_canonical(small_buf)
            return

        for fh in bucket_fhs:
            fh.close()
        bucket_fhs.clear()

        bid = 0
        cur_recs: list[tuple[str, str]] = []
        cur_aa = 0
        for b_idx in range(256):
            cnt = bucket_counts[b_idx]
            bp = bucket_paths[b_idx]
            if cnt == 0:
                bp.unlink(missing_ok=True)
                continue
            b_recs: list[tuple[bytes, str, str]] = []
            with open(bp, "rb", buffering=1 << 20) as fh:
                for _ in range(cnt):
                    hdr = fh.read(_REC_HDR.size)
                    d8, nlen, slen = _REC_HDR.unpack(hdr)
                    nm = fh.read(nlen).decode("utf-8")
                    sq = fh.read(slen).decode("utf-8")
                    b_recs.append((d8, nm, sq))
            bp.unlink(missing_ok=True)
            for nm, sq in _sort_records_canonical(b_recs):
                L = len(sq)
                if cur_recs and cur_aa + L > cap:
                    yield bid, cur_recs
                    bid += 1
                    cur_recs = []
                    cur_aa = 0
                cur_recs.append((nm, sq))
                cur_aa += L
            del b_recs
        if cur_recs or bid == 0:
            yield bid, cur_recs
    finally:
        for fh in bucket_fhs:
            try:
                fh.close()
            except OSError:
                pass
        if tmp_dir is not None:
            tmp_dir.cleanup()


def iter_canonical_target_blocks(
    target_fasta: str | Path,
    block_aa_limit: int,
    iter_sequences_fn: Callable[[str | Path], Iterator[tuple[str, str]]],
) -> Iterator[tuple[int, list[tuple[str, str]]]]:
    """Yield `(block_id, recs_ord)` globally sorted & cut identically to `_execution`."""
    if _is_seekable_plain_fasta(target_fasta):
        yield from _iter_seekable_fasta_blocks(Path(target_fasta), int(block_aa_limit))
    else:
        yield from _iter_radix_stream_blocks(iter_sequences_fn(target_fasta), int(block_aa_limit))
