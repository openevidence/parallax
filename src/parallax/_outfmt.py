"""Unified BLAST+/DIAMOND/Foldseek --outfmt formatting, streaming A3M MSA emission,
magic-byte gzip I/O, and exact NCBI reading frames.

Zero torch / numba imports and zero pure-Python DP aligners: alignment strings
(`qaln`, `taln`) and step opcodes (`ops`) are emitted exclusively by PARALLAX's
native C++/CUDA DP traceback kernels.
"""
from __future__ import annotations

import gzip
import io
import math
import os
import re
import sys
import zlib
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .tables import BLOSUM62_NATS, get_codon_table


class InputFormatError(ValueError):
    """Raised when an input sequence file is not valid UTF-8 FASTA/FASTQ."""


DEFAULT_OUTFMT_COLS: tuple[str, ...] = (
    "qseqid", "sseqid", "pident", "length", "mismatch", "gapopen",
    "qstart", "qend", "sstart", "send", "evalue", "bitscore",
)

ALIGNMENT_OUTFMT_COLS: frozenset[str] = frozenset({
    "qaln", "qseq", "taln", "sseq", "cigar", "btop", "gaps", "positive", "ppos",
})

SUPPORTED_OUTFMT_COLS: set[str] = set(DEFAULT_OUTFMT_COLS) | {
    "qlen", "slen", "qcovhsp", "qcovs", "scovhsp",
    "frames", "qframe", "sframe",
    "stitle", "salltitles",
    "qaln", "qseq", "taln", "sseq",
    "cigar", "btop", "gaps", "positive", "ppos",
    "score", "n_fs", "frameshifts", "staxids",
}

HALFBIT_TO_NAT: float = math.log(2.0) / 2.0

_AA20 = "ACDEFGHIKLMNPQRSTVWY"
_AA_TO_IDX: dict[str, int] = {ch: i for i, ch in enumerate(_AA20)}
_B62_POS_MASK: np.ndarray = BLOSUM62_NATS > 0.0
_U8_TO_AA = "ACDEFGHIKLMNPQRSTVWY*X"
_DNA_RC_TRANS = str.maketrans("ACGTUacgtuNn", "TGCAAtgcaaNn")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def raw_nats_to_halfbits(score_nats: float) -> int:
    """Convert raw DP score in nats to uniform integer half-bit score units."""
    if not math.isfinite(score_nats) or score_nats <= 0.0:
        return 0
    return int(round(float(score_nats) / HALFBIT_TO_NAT))


def parse_outfmt(outfmt: str | list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    """Parse `--outfmt` specification into a validated tuple of columns or `("a3m",)`."""
    if outfmt is None or outfmt == "6":
        return DEFAULT_OUTFMT_COLS
    if isinstance(outfmt, str):
        stripped = outfmt.strip()
        if not stripped or stripped == "6":
            return DEFAULT_OUTFMT_COLS
        if stripped.lower() == "a3m":
            return ("a3m",)
        cols = tuple(stripped.split())
    else:
        cols = tuple(outfmt)
        if len(cols) == 1 and str(cols[0]).strip().lower() == "a3m":
            return ("a3m",)
    if cols and cols[0] == "6":
        cols = cols[1:]
    if not cols:
        return DEFAULT_OUTFMT_COLS
    bad = [c for c in cols if c not in SUPPORTED_OUTFMT_COLS]
    if bad:
        raise ValueError(
            f"Unsupported outfmt column(s): {bad}. "
            f"Supported: {sorted(SUPPORTED_OUTFMT_COLS)} (or 'a3m')"
        )
    return cols


def is_a3m_outfmt(cols: tuple[str, ...] | list[str]) -> bool:
    return len(cols) == 1 and cols[0] == "a3m"


def needs_alignment_cols(cols: tuple[str, ...] | list[str]) -> bool:
    return is_a3m_outfmt(cols) or any(c in ALIGNMENT_OUTFMT_COLS for c in cols)


def needs_title_cols(cols: tuple[str, ...] | list[str]) -> bool:
    return any(c in ("stitle", "salltitles") for c in cols)


def needs_score_col(cols: tuple[str, ...] | list[str]) -> bool:
    return "score" in cols


def dna_frame(start_1b: int, end_1b: int, seq_len_nt: int) -> int:
    """Exact NCBI BLAST+ reading frame in {+1, +2, +3, -1, -2, -3} from 1-based nt coords."""
    if int(start_1b) <= int(end_1b):
        return ((int(start_1b) - 1) % 3) + 1
    return -(((int(seq_len_nt) - int(start_1b)) % 3) + 1)


def format_frame_signed(frame: int) -> str:
    f = int(frame)
    return f"+{f}" if f > 0 else str(f)


def format_tblastn_frames(sstart_1b: int, send_1b: int, slen_nt: int) -> str:
    """Exact NCBI BLAST+ tblastn `frames`: `0/+1..0/+3` or `0/-1..0/-3`."""
    sf = dna_frame(sstart_1b, send_1b, slen_nt)
    return f"0/{format_frame_signed(sf)}"


def format_tblastx_frames(
    qstart_1b: int, qend_1b: int, qlen_nt: int,
    sstart_1b: int, send_1b: int, slen_nt: int,
) -> str:
    """Exact NCBI BLAST+ tblastx `frames`: `{±1,±2,±3}/{±1,±2,±3}`."""
    qf = dna_frame(qstart_1b, qend_1b, qlen_nt)
    sf = dna_frame(sstart_1b, send_1b, slen_nt)
    return f"{format_frame_signed(qf)}/{format_frame_signed(sf)}"


def sanitize_tsv_text(s: str) -> str:
    """Replace embedded tabs and line breaks with spaces so TSV column count never shifts."""
    if not s:
        return ""
    return s.replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()


def _parse_frames_pair(frames_val: str | int) -> tuple[int, int]:
    s = str(frames_val).strip()
    if "/" in s:
        a, b = s.split("/", 1)
        return int(a), int(b)
    return int(s), 0


def compute_cigar_btop_from_aln(qaln: str, taln: str) -> tuple[str, str, int, int, float]:
    """Compute `(cigar, btop, gaps, positive, ppos)` purely from native `(qaln, taln)`.

    Never mutates core 12-column statistics (`pident`, `length`, `mismatch`, `gapopen`).
    CIGAR convention (BLAST+/Foldseek/DIAMOND):
      - `M`: aligned residue pair (match or mismatch)
      - `I`: insertion in query (`qaln != '-'`, `taln == '-'`)
      - `D`: deletion in query / insertion in target (`qaln == '-'`, `taln != '-'`)
    """
    n = min(len(qaln), len(taln))
    if n == 0:
        return "", "", 0, 0, 0.0
    cigar_parts: list[str] = []
    btop_parts: list[str] = []
    cur_op = ""
    cur_len = 0
    id_run = 0
    gaps = 0
    positive = 0
    for k in range(n):
        qc = qaln[k]
        tc = taln[k]
        if qc == "-":
            op = "D"
            gaps += 1
            if id_run:
                btop_parts.append(str(id_run))
                id_run = 0
            btop_parts.append(f"-{tc}")
        elif tc == "-":
            op = "I"
            gaps += 1
            if id_run:
                btop_parts.append(str(id_run))
                id_run = 0
            btop_parts.append(f"{qc}-")
        else:
            op = "M"
            qi = _AA_TO_IDX.get(qc, -1)
            ti = _AA_TO_IDX.get(tc, -1)
            if qi >= 0 and ti >= 0:
                if qi == ti:
                    id_run += 1
                    positive += 1
                else:
                    if id_run:
                        btop_parts.append(str(id_run))
                        id_run = 0
                    btop_parts.append(f"{qc}{tc}")
                    if _B62_POS_MASK[qi, ti]:
                        positive += 1
            else:
                if id_run:
                    btop_parts.append(str(id_run))
                    id_run = 0
                btop_parts.append(f"{qc}{tc}")
        if op == cur_op:
            cur_len += 1
        else:
            if cur_op:
                cigar_parts.append(f"{cur_len}{cur_op}")
            cur_op = op
            cur_len = 1
    if cur_op:
        cigar_parts.append(f"{cur_len}{cur_op}")
    if id_run:
        btop_parts.append(str(id_run))
    ppos = 100.0 * positive / max(1, n)
    return "".join(cigar_parts), "".join(btop_parts), gaps, positive, ppos


def attach_alignment_fields(hit: dict, qaln: str, taln: str) -> None:
    """Attach derived alignment display columns (`qaln`, `taln`, `cigar`, `btop`, `gaps`, `positive`, `ppos`)."""
    cigar, btop, gaps, positive, ppos = compute_cigar_btop_from_aln(qaln, taln)
    hit["qaln"] = qaln
    hit["qseq"] = qaln
    hit["taln"] = taln
    hit["sseq"] = taln
    hit["cigar"] = cigar
    hit["btop"] = btop
    hit["gaps"] = gaps
    hit["positive"] = positive
    hit["ppos"] = ppos


def _union_interval_len(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    ordered = sorted(intervals)
    tot = 0
    cur_lo, cur_hi = ordered[0]
    for lo, hi in ordered[1:]:
        if lo <= cur_hi + 1:
            if hi > cur_hi:
                cur_hi = hi
        else:
            tot += cur_hi - cur_lo + 1
            cur_lo, cur_hi = lo, hi
    tot += cur_hi - cur_lo + 1
    return tot


def populate_union_qcovs(hits: list[dict], key_fn=None) -> None:
    """Compute exact union `qcovs` across all emitted HSPs per `(query, target)`."""
    if not hits:
        return
    groups: dict[object, list[dict]] = {}
    for h in hits:
        k = key_fn(h) if key_fn is not None else (h.get("qseqid", ""), h.get("sseqid", ""))
        groups.setdefault(k, []).append(h)
    for grp in groups.values():
        qlen = max(1, int(grp[0].get("qlen", 1)))
        ivs = [
            (min(int(h["qstart"]), int(h["qend"])), max(int(h["qstart"]), int(h["qend"])))
            for h in grp
        ]
        cov = min(100.0, 100.0 * _union_interval_len(ivs) / float(qlen))
        for h in grp:
            h["qcovs"] = cov


def format_hit_line(hit: dict, cols: tuple[str, ...] = DEFAULT_OUTFMT_COLS) -> str:
    """Format one hit dict into a tab-separated line with exact unified precision & clamping."""
    parts: list[str] = []
    for c in cols:
        if c == "pident":
            v = hit["pident"]
            parts.append(v if isinstance(v, str) else f"{float(v):.2f}")
        elif c == "evalue":
            v = hit["evalue"]
            parts.append(v if isinstance(v, str) else f"{float(v):.2e}")
        elif c == "bitscore":
            v = hit["bitscore"]
            parts.append(v if isinstance(v, str) else f"{float(v):.1f}")
        elif c == "qcovhsp":
            if "qcovhsp" in hit and hit["qcovhsp"] is not None:
                v = hit["qcovhsp"]
                val = min(100.0, float(v))
            else:
                ql = max(1, int(hit.get("qlen", 1)))
                val = min(100.0, 100.0 * (abs(int(hit["qend"]) - int(hit["qstart"])) + 1) / ql)
            parts.append(f"{val:.2f}")
        elif c == "qcovs":
            if "qcovs" in hit and hit["qcovs"] is not None:
                val = min(100.0, float(hit["qcovs"]))
            elif "qcovhsp" in hit and hit["qcovhsp"] is not None:
                val = min(100.0, float(hit["qcovhsp"]))
            else:
                ql = max(1, int(hit.get("qlen", 1)))
                val = min(100.0, 100.0 * (abs(int(hit["qend"]) - int(hit["qstart"])) + 1) / ql)
            parts.append(f"{val:.2f}")
        elif c == "scovhsp":
            if "scovhsp" in hit and hit["scovhsp"] is not None:
                val = min(100.0, float(hit["scovhsp"]))
            else:
                sl = max(1, int(hit.get("slen", 1)))
                val = min(100.0, 100.0 * (abs(int(hit["send"]) - int(hit["sstart"])) + 1) / sl)
            parts.append(f"{val:.2f}")
        elif c == "ppos":
            v = hit.get("ppos", 0.0)
            parts.append(v if isinstance(v, str) else f"{float(v):.2f}")
        elif c in ("stitle", "salltitles"):
            val_s = hit.get("stitle", hit.get("salltitles", hit.get("sseqid", "")))
            parts.append(sanitize_tsv_text(str(val_s)))
        elif c == "qframe":
            if "qframe" in hit and hit["qframe"] is not None:
                parts.append(str(int(hit["qframe"])))
            else:
                parts.append(str(_parse_frames_pair(hit.get("frames", "0"))[0]))
        elif c == "sframe":
            if "sframe" in hit and hit["sframe"] is not None:
                parts.append(str(int(hit["sframe"])))
            else:
                parts.append(str(_parse_frames_pair(hit.get("frames", "0"))[1]))
        elif c in ("n_fs", "frameshifts"):
            parts.append(str(int(hit.get("n_fs", hit.get("frameshifts", 0)))))
        elif c == "score":
            if "score" in hit and hit["score"] is not None:
                parts.append(str(int(hit["score"])))
            else:
                # Fallback only if caller didn't supply raw DP score
                parts.append(str(int(round(float(hit["bitscore"]) * 2.0))))
        elif c in ("qaln", "qseq"):
            parts.append(str(hit.get("qaln", hit.get("qseq", ""))))
        elif c in ("taln", "sseq"):
            parts.append(str(hit.get("taln", hit.get("sseq", ""))))
        elif c == "staxids":
            parts.append(str(hit.get("staxids", "N/A")))
        else:
            parts.append(str(hit.get(c, "")))
    return "\t".join(parts)


# =============================================================================
# Magic-byte gzip detection (works on .bgz, symlinks, stdin, 1-byte FIFOs!)
# =============================================================================
class _PrefixRawStream(io.RawIOBase):
    """Non-seeking raw stream wrapper prepending peeked magic bytes."""

    def __init__(self, prefix: bytes, raw: io.RawIOBase, close_raw: bool = True):
        self._buf = bytearray(prefix)
        self._raw = raw
        self._close_raw = close_raw

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        mv = memoryview(b).cast("B")
        n = len(mv)
        if n == 0:
            return 0
        if self._buf:
            take = min(n, len(self._buf))
            mv[:take] = self._buf[:take]
            del self._buf[:take]
            return take
        data = self._raw.read(n)
        if not data:
            return 0
        mv[: len(data)] = data
        return len(data)

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            rest = self._raw.read()
            out = bytes(self._buf) + (rest or b"")
            self._buf.clear()
            return out
        if self._buf:
            take = min(size, len(self._buf))
            out = bytes(self._buf[:take])
            del self._buf[:take]
            if take < size:
                more = self._raw.read(size - take)
                if more:
                    out += more
            return out
        return self._raw.read(size) or b""

    def close(self) -> None:
        if not self.closed:
            super().close()
            if self._close_raw:
                self._raw.close()


def _read_exact_prefix(raw, n: int = 2) -> bytes:
    """Read up to `n` bytes even from 1-byte-chunked FIFOs or pipes."""
    chunks: list[bytes] = []
    got = 0
    while got < n:
        c = raw.read(n - got)
        if not c:
            break
        chunks.append(c)
        got += len(c)
    return b"".join(chunks)


_ASCII_WS = b" \t\n\r\x0b\x0c"
_ASCII_WS_DELETE = dict.fromkeys(_ASCII_WS)


def strip_sequence_whitespace(line):
    """Drop every ASCII whitespace character of a sequence line, inside it as well as at its ends.

    Text and byte readers share one definition, so both index a record identically.
    """
    if line.isalpha():
        return line
    return line.translate(None, _ASCII_WS) if isinstance(line, bytes) else line.translate(_ASCII_WS_DELETE)


def open_text_in(path: str | Path) -> tuple[io.TextIOBase, bool]:
    """Open FASTA/FASTQ input with true `\x1f\x8b` gzip magic-byte detection."""
    if str(path) == "-":
        raw = sys.stdin.buffer
        prefix = _read_exact_prefix(raw, 2)
        stream = io.BufferedReader(_PrefixRawStream(prefix, raw, close_raw=False))
        if prefix == b"\x1f\x8b":
            return io.TextIOWrapper(gzip.GzipFile(fileobj=stream, mode="rb"), encoding="utf-8", errors="strict", newline=None), True
        return io.TextIOWrapper(stream, encoding="utf-8", errors="strict", newline=None), False
    raw = open(Path(path), "rb", buffering=0)
    try:
        prefix = _read_exact_prefix(raw, 2)
        if raw.seekable():
            raw.seek(0)
            if prefix == b"\x1f\x8b":
                return io.TextIOWrapper(gzip.GzipFile(fileobj=io.BufferedReader(raw), mode="rb"), encoding="utf-8", errors="strict", newline=None), True
            return io.TextIOWrapper(io.BufferedReader(raw), encoding="utf-8", errors="strict", newline=None), True
        stream = io.BufferedReader(_PrefixRawStream(prefix, raw, close_raw=True))
        if prefix == b"\x1f\x8b":
            return io.TextIOWrapper(gzip.GzipFile(fileobj=stream, mode="rb"), encoding="utf-8", errors="strict", newline=None), True
        return io.TextIOWrapper(stream, encoding="utf-8", errors="strict", newline=None), True
    except Exception:
        raw.close()
        raise


def open_text_out(path: str | Path) -> tuple[io.TextIOBase, bool]:
    if str(path) == "-":
        return sys.stdout, False
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".gz":
        return gzip.open(p, "wt", encoding="utf-8"), True
    return open(p, "wt", encoding="utf-8"), True


def iter_sequences_with_titles_strict(path: str | Path) -> Iterator[tuple[str, str, str]]:
    """Stream `(seqid, seq, full_title)` from FASTA/FASTQ, raising `InputFormatError` on non-FASTA garbage."""
    fh, close = open_text_in(path)
    try:
        first_line = ""
        try:
            for raw in fh:
                s = raw.strip()
                if s:
                    first_line = s
                    break
        except (UnicodeDecodeError, OSError, EOFError, gzip.BadGzipFile, zlib.error) as exc:
            raise InputFormatError(f"Input {path} is not valid UTF-8/gzip FASTA/FASTQ: {exc}") from exc

        if not first_line:
            return
        if first_line.startswith(">"):
            hdr = first_line[1:].strip()
            title = sanitize_tsv_text(hdr) if hdr else "seq_0"
            name = hdr.split()[0] if hdr else "seq_0"
            buf: list[str] = []
            idx = 0
            try:
                for raw in fh:
                    s = raw.strip()
                    if not s:
                        continue
                    if s.startswith(">"):
                        yield name, "".join(buf), title
                        idx += 1
                        hdr = s[1:].strip()
                        title = sanitize_tsv_text(hdr) if hdr else f"seq_{idx}"
                        name = hdr.split()[0] if hdr else f"seq_{idx}"
                        buf = []
                    else:
                        buf.append(strip_sequence_whitespace(s))
            except (UnicodeDecodeError, OSError, EOFError, gzip.BadGzipFile, zlib.error) as exc:
                raise InputFormatError(f"Corrupt FASTA input in {path}: {exc}") from exc
            yield name, "".join(buf), title
        elif first_line.startswith("@"):
            idx = 0
            cur_hdr = first_line
            try:
                while True:
                    if not cur_hdr.startswith("@"):
                        raise InputFormatError(f"Malformed FASTQ record header in {path}: {cur_hdr[:40]!r}")
                    hdr = cur_hdr[1:].strip()
                    title = sanitize_tsv_text(hdr) if hdr else f"seq_{idx}"
                    name = hdr.split()[0] if hdr else f"seq_{idx}"
                    seq_parts: list[str] = []
                    saw_plus = False
                    for raw in fh:
                        s = raw.strip()
                        if s.startswith("+"):
                            saw_plus = True
                            break
                        if s:
                            seq_parts.append(strip_sequence_whitespace(s))
                    if not saw_plus:
                        raise InputFormatError(f"Truncated or malformed FASTQ record at sequence {idx} in {path}")
                    seq = "".join(seq_parts)
                    q_need = len(seq)
                    q_got = 0
                    while q_got < q_need:
                        q_ln = fh.readline()
                        if not q_ln:
                            raise InputFormatError(f"Truncated FASTQ quality block at sequence {idx} in {path}")
                        q_got += len(strip_sequence_whitespace(q_ln))
                    if q_got != q_need:
                        raise InputFormatError(
                            f"FASTQ quality length {q_got} differs from sequence length {q_need} "
                            f"at sequence {idx} ({name}) in {path}"
                        )
                    yield name, seq, title
                    idx += 1
                    nxt = ""
                    for raw in fh:
                        s = raw.strip()
                        if s:
                            nxt = s
                            break
                    if not nxt:
                        break
                    cur_hdr = nxt
            except InputFormatError:
                raise
            except (UnicodeDecodeError, OSError, EOFError, gzip.BadGzipFile, zlib.error) as exc:
                raise InputFormatError(f"Corrupt FASTQ input in {path}: {exc}") from exc
        else:
            raise InputFormatError(
                f"Input {path} is not valid FASTA/FASTQ (expected '>' or '@', got {first_line[:32]!r})."
            )
    finally:
        if close:
            fh.close()


def iter_sequences_strict(path: str | Path) -> Iterator[tuple[str, str]]:
    for nm, sq, _ in iter_sequences_with_titles_strict(path):
        yield nm, sq


# =============================================================================
# Streaming, Standards-Compliant A3M MSA Emission (Zero Unbounded RAM!)
# =============================================================================
def _sanitize_a3m_match_char(ch: str) -> str:
    c = ch.upper()
    if c == "*" or c not in _AA_TO_IDX:
        return "X"
    return c


def _sanitize_a3m_ins_char(ch: str) -> str:
    c = ch.upper()
    if c == "*" or c not in _AA_TO_IDX:
        return "x"
    return c.lower()


def _sanitize_a3m_master(seq: str) -> str:
    return "".join(_sanitize_a3m_match_char(c) for c in seq if c not in ("-", " ", "\t", "\r", "\n"))


def build_protein_a3m_block(qseqid: str, qseq: str, hits: list[dict]) -> str:
    """Build one HH-suite/ColabFold-compliant A3M block for a protein query."""
    if not hits:
        return ""
    master = _sanitize_a3m_master(qseq)
    qlen = len(master)
    if qlen == 0:
        return ""
    lines = [f">{sanitize_tsv_text(qseqid)}", master]
    for h in hits:
        p_frags = h.get("_prot_frags")
        if p_frags:
            out: list[str] = []
            col = 0
            for frag_q0, qa_f, ta_f in p_frags:
                if not qa_f or len(qa_f) != len(ta_f):
                    continue
                target_col = max(col, min(qlen, int(frag_q0)))
                if target_col > col:
                    out.append("-" * (target_col - col))
                    col = target_col
                for qc, tc in zip(qa_f, ta_f):
                    if qc == "-":
                        if tc != "-":
                            out.append(_sanitize_a3m_ins_char(tc))
                    else:
                        if col < qlen:
                            out.append("-" if tc == "-" else _sanitize_a3m_match_char(tc))
                            col += 1
            if col < qlen:
                out.append("-" * (qlen - col))
        else:
            qaln = str(h.get("qaln", ""))
            taln = str(h.get("taln", ""))
            if not qaln or len(qaln) != len(taln):
                continue
            qs_1b = max(1, min(qlen, int(h["qstart"])))
            out = ["-" * (qs_1b - 1)]
            col = qs_1b - 1
            for qc, tc in zip(qaln, taln):
                if qc == "-":
                    if tc != "-":
                        out.append(_sanitize_a3m_ins_char(tc))
                else:
                    if col < qlen:
                        out.append("-" if tc == "-" else _sanitize_a3m_match_char(tc))
                        col += 1
            if col < qlen:
                out.append("-" * (qlen - col))
        sid = sanitize_tsv_text(str(h.get("sseqid", "")))
        ev = float(h["evalue"])
        bs = float(h["bitscore"])
        lines.append(f">{sid}\t{ev:.2e}\t{bs:.1f}")
        lines.append("".join(out))
    return "\n".join(lines) + "\n"


def _translate_dna_strand_interleaved(dna: str, is_rc: bool, genetic_code: int) -> str:
    lut = get_codon_table(genetic_code)
    s = dna.upper().translate(_DNA_RC_TRANS)[::-1] if is_rc else dna.upper()
    L = len(s)
    if L < 3:
        return ""
    base_map = np.full(128, 4, dtype=np.uint8)
    base_map[ord("A")] = 0
    base_map[ord("C")] = 1
    base_map[ord("G")] = 2
    base_map[ord("T")] = 3
    base_map[ord("U")] = 3
    raw = np.frombuffer(s.encode("ascii", "replace"), dtype=np.uint8)
    b = base_map[np.minimum(raw, 127)]
    n_cod = L - 2
    b0, b1, b2 = b[:n_cod], b[1 : n_cod + 1], b[2 : n_cod + 2]
    valid = (b0 < 4) & (b1 < 4) & (b2 < 4)
    idx = np.where(valid, (b0.astype(np.int32) << 4) | (b1.astype(np.int32) << 2) | b2.astype(np.int32), 64)
    aa_u8 = np.where(idx < 64, lut[np.minimum(idx, 63)], 21)
    return "".join(_U8_TO_AA[int(x)] if int(x) < 22 else "X" for x in aa_u8)


def build_blastx_a3m_blocks(
    qseqid: str,
    qdna: str,
    hits: list[dict],
    genetic_code: int = 1,
) -> list[tuple[str, str]]:
    """Build locus-grouped, frameshift-register-safe A3M blocks for a DNA query.

    1. Groups hits by `(strand, overlapping nucleotide locus)` so distant genes
       on a bacterial contig produce separate clean locus MSAs instead of one
       giant dash-filled alignment.
    2. Projects every aligned residue using its exact genomic strand nucleotide
       position (from native step opcodes `ops` when present), keeping downstream
       A3M columns in exact genomic codon register even across `-1/+1` nt
       frameshifts (`n_fs > 0`).
    """
    if not hits or len(qdna) < 3:
        return []
    L_nt = len(qdna)
    by_strand: dict[int, list[dict]] = {0: [], 1: []}
    for h in hits:
        qaln = str(h.get("qaln", ""))
        taln = str(h.get("taln", ""))
        if not qaln or len(qaln) != len(taln):
            continue
        qs_1b = int(h["qstart"])
        qe_1b = int(h["qend"])
        strand = 0 if qs_1b <= qe_1b else 1
        by_strand[strand].append(h)

    blocks: list[tuple[str, str]] = []
    for strand in (0, 1):
        shits = by_strand[strand]
        if not shits:
            continue
        strand_aa = _translate_dna_strand_interleaved(qdna, bool(strand), genetic_code)
        if not strand_aa:
            continue
        # Convert each hit to 0-based strand-oriented interval [s0, s1]
        items: list[tuple[int, int, dict]] = []
        for h in shits:
            if "s_qstart" in h and "s_qend" in h and h["s_qstart"] is not None and h["s_qend"] is not None:
                s0 = max(0, int(h["s_qstart"]))
                s1 = min(L_nt - 1, int(h["s_qend"]) - 1)
            else:
                qs_1b, qe_1b = int(h["qstart"]), int(h["qend"])
                if strand == 0:
                    s0, s1 = max(0, qs_1b - 1), min(L_nt - 1, qe_1b - 1)
                else:
                    s0, s1 = max(0, L_nt - qs_1b), min(L_nt - 1, L_nt - qe_1b)
            if s1 >= s0:
                items.append((s0, s1, h))
        if not items:
            continue

        # Merge ONLY overlapping nucleotide loci (never bridge distant genes!)
        items.sort(key=lambda x: (x[0], x[1]))
        loci: list[tuple[int, int, list[tuple[int, int, dict]]]] = []
        for s0, s1, h in items:
            if not loci or s0 > loci[-1][1]:
                loci.append((s0, s1, [(s0, s1, h)]))
            else:
                prev_lo, prev_hi, grp = loci[-1]
                grp.append((s0, s1, h))
                loci[-1] = (prev_lo, max(prev_hi, s1), grp)

        for loc_idx, (loc_lo, loc_hi, grp) in enumerate(loci):
            # Canonical phase from the strongest hit in this locus
            grp_sorted = sorted(grp, key=lambda x: (float(x[2]["evalue"]), -float(x[2]["bitscore"]), str(x[2].get("sseqid", ""))))
            has_spliced_a3m = any(h_it[2].get("_exon_alns") for h_it in grp_sorted)
            top_s0 = grp_sorted[0][0]
            ph0 = top_s0 % 3
            fr_signed = (ph0 + 1) if strand == 0 else -(ph0 + 1)
            loc_tag = f"{sanitize_tsv_text(qseqid)}_f{fr_signed:+d}" if len(loci) == 1 else f"{sanitize_tsv_text(qseqid)}_f{fr_signed:+d}_loc{loc_idx + 1}"

            if has_spliced_a3m:
                # Build exon-only master strictly from coding exon intervals (NEVER translating raw introns!):
                # 1. Collect spliced exon intervals first (carrying hit rank so top-scoring hit sets phase!).
                # 2. Only include unspliced hit intervals that do NOT bridge across an existing spliced intron gap.
                sp_ivs: list[tuple[int, int, int, int]] = []
                unsp_ivs: list[tuple[int, int, int, int]] = []
                for h_rank_i, (h_s0_i, h_s1_i, h_i) in enumerate(grp_sorted):
                    ex_alns_i = h_i.get("_exon_alns")
                    if ex_alns_i:
                        for eq0, eq1, _, _, _ in ex_alns_i:
                            if eq1 > eq0:
                                sp_ivs.append((int(eq0), int(eq1), int(eq0) % 3, h_rank_i))
                    else:
                        unsp_ivs.append((int(h_s0_i), int(h_s1_i) + 1, int(h_s0_i) % 3, h_rank_i))
                def _merge_ranked_ivs(ivs_in: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
                    ivs_s = sorted(ivs_in, key=lambda x: (x[0], x[1], x[3]))
                    out_m: list[tuple[int, int, int, int]] = []
                    for iv_lo, iv_hi, iv_ph, iv_rk in ivs_s:
                        if not out_m or iv_lo > out_m[-1][1]:
                            out_m.append((iv_lo, iv_hi, iv_ph, iv_rk))
                        else:
                            plo, phi, pph, prk = out_m[-1]
                            best_ph, best_rk = (iv_ph, iv_rk) if iv_rk < prk else (pph, prk)
                            out_m[-1] = (plo, max(phi, iv_hi), best_ph, best_rk)
                    return out_m
                sp_merged = _merge_ranked_ivs(sp_ivs)
                intron_gaps = [(sp_merged[k][1], sp_merged[k + 1][0]) for k in range(len(sp_merged) - 1) if sp_merged[k + 1][0] > sp_merged[k][1]]
                safe_unsp = [
                    iv for iv in unsp_ivs
                    if not any(iv[0] < g_lo and iv[1] > g_hi for g_lo, g_hi in intron_gaps)
                ]
                merged_ex = [(lo, hi, ph) for lo, hi, ph, _ in _merge_ranked_ivs(sp_ivs + safe_unsp)]
                master_parts: list[str] = []
                ex_map: list[tuple[int, int, int, int, int]] = []
                M = 0
                for iv_lo, iv_hi, iv_ph in merged_ex:
                    e_lo = iv_lo - ((iv_lo - iv_ph) % 3)
                    if e_lo < iv_ph:
                        e_lo = iv_ph
                    e_max = min(len(strand_aa) - 1, max(e_lo, iv_hi - 3))
                    if e_max < e_lo:
                        continue
                    part_s = _sanitize_a3m_master(strand_aa[e_lo : e_max + 1 : 3])
                    if not part_s:
                        continue
                    ex_map.append((e_lo, e_max + 3, iv_ph, M, len(part_s)))
                    master_parts.append(part_s)
                    M += len(part_s)
                if M == 0:
                    continue
                master = "".join(master_parts)
                lines = [f">{loc_tag}", master]
                for h_s0, _h_s1, h in grp_sorted:
                    segs = h.get("_exon_alns") or [(h_s0, _h_s1 + 1, str(h["qaln"]), str(h["taln"]), h.get("_aln_ops"))]
                    out_chars: list[str] = []
                    cur_col = 0
                    prev_emitted_col = -1
                    for seg_q0, _seg_q1, qaln, taln, ops in segs:
                        nt_pos = int(seg_q0)
                        seen_q = False
                        ex_idx = 0
                        for ei_k, (elo_k, ehi_k, _eph_k, _cs_k, _nc_k) in enumerate(ex_map):
                            if nt_pos < ehi_k:
                                ex_idx = ei_k
                                break
                        for c_i in range(len(qaln)):
                            qc = qaln[c_i]
                            tc = taln[c_i]
                            op = int(ops[c_i]) if (ops is not None and c_i < len(ops)) else (4 if qc == "-" else (5 if tc == "-" else 1))
                            if qc == "-":
                                if tc != "-":
                                    out_chars.append(_sanitize_a3m_ins_char(tc))
                                continue
                            if seen_q:
                                nt_pos += 2 if op == 2 else (4 if op == 3 else 3)
                            seen_q = True
                            while ex_idx + 1 < len(ex_map) and nt_pos >= ex_map[ex_idx][1]:
                                ex_idx += 1
                            e_lo, _e_hi, _e_ph, col_base, n_ec = ex_map[ex_idx]
                            rel_c = (nt_pos - e_lo) // 3
                            if rel_c < 0:
                                if tc != "-":
                                    out_chars.append(_sanitize_a3m_ins_char(tc))
                                continue
                            col = (col_base + n_ec - 1) if rel_c >= n_ec else (col_base + rel_c)
                            if col <= prev_emitted_col:
                                if tc != "-":
                                    out_chars.append(_sanitize_a3m_ins_char(tc))
                                continue
                            if col > cur_col:
                                out_chars.append("-" * (col - cur_col))
                                cur_col = col
                            out_chars.append("-" if tc == "-" else _sanitize_a3m_match_char(tc))
                            cur_col += 1
                            prev_emitted_col = col
                    if cur_col < M:
                        out_chars.append("-" * (M - cur_col))
                    sid = sanitize_tsv_text(str(h.get("sseqid", "")))
                    ev = float(h["evalue"])
                    bs = float(h["bitscore"])
                    lines.append(f">{sid}\t{ev:.2e}\t{bs:.1f}")
                    lines.append("".join(out_chars))
                blocks.append((loc_tag, "\n".join(lines) + "\n"))
                continue

            span_lo = loc_lo - ((loc_lo - ph0) % 3)
            if span_lo < ph0:
                span_lo = ph0
            # Master covers all codon starts in [span_lo .. loc_hi] with step 3
            max_cod_start = min(len(strand_aa) - 1, loc_hi)
            if max_cod_start < span_lo:
                continue
            master_raw = strand_aa[span_lo : max_cod_start + 1 : 3]
            master = _sanitize_a3m_master(master_raw)
            M = len(master)
            if M == 0:
                continue

            lines = [f">{loc_tag}", master]

            for h_s0, _h_s1, h in grp_sorted:
                qaln = str(h["qaln"])
                taln = str(h["taln"])
                ops = h.get("_aln_ops")
                # Compute exact 0-based strand codon-start nt position for each alignment column
                nt_pos = h_s0
                out_chars: list[str] = []
                cur_col = 0
                prev_emitted_col = -1
                seen_q = False
                n_cols = len(qaln)
                for c_i in range(n_cols):
                    qc = qaln[c_i]
                    tc = taln[c_i]
                    op = int(ops[c_i]) if (ops is not None and c_i < len(ops)) else (4 if qc == "-" else (5 if tc == "-" else 1))
                    if qc == "-":
                        # Target insertion relative to query -> lowercase A3M insertion
                        if tc != "-":
                            out_chars.append(_sanitize_a3m_ins_char(tc))
                        continue
                    # Advance genomic nt position for every query column after the first
                    # (independent of whether earlier columns fell upstream of span_lo).
                    if seen_q:
                        if op == 2:
                            nt_pos += 2
                        elif op == 3:
                            nt_pos += 4
                        else:
                            nt_pos += 3
                    seen_q = True
                    col = (nt_pos - span_lo) // 3
                    if col < 0:
                        if tc != "-":
                            out_chars.append(_sanitize_a3m_ins_char(tc))
                        continue
                    if col >= M:
                        if cur_col < M:
                            out_chars.append("-" * (M - cur_col))
                            cur_col = M
                        if tc != "-":
                            out_chars.append(_sanitize_a3m_ins_char(tc))
                        continue
                    if col == prev_emitted_col:
                        # -1 nt frameshift landed two residues in the same master codon slot:
                        # emit extra residue as lowercase insertion to preserve exact register!
                        if tc != "-":
                            out_chars.append(_sanitize_a3m_ins_char(tc))
                        continue
                    if col > cur_col:
                        out_chars.append("-" * (col - cur_col))
                        cur_col = col
                    out_chars.append("-" if tc == "-" else _sanitize_a3m_match_char(tc))
                    cur_col += 1
                    prev_emitted_col = col

                if cur_col < M:
                    out_chars.append("-" * (M - cur_col))
                sid = sanitize_tsv_text(str(h.get("sseqid", "")))
                ev = float(h["evalue"])
                bs = float(h["bitscore"])
                lines.append(f">{sid}\t{ev:.2e}\t{bs:.1f}")
                lines.append("".join(out_chars))

            blocks.append((loc_tag, "\n".join(lines) + "\n"))
    return blocks


class A3MStreamWriter:
    """Chunk-streaming A3M writer (O(1) RAM across query chunks).

    - Directory target (`out_path` ends with `/` or is an existing dir):
      writes one `.a3m` file per query/locus block with collision-safe filenames.
    - Single file / stdout (`-`): streams blocks directly separated by `\x00`
      (standard HH-suite / ColabFold / MMseqs2 multi-A3M format; single-block
      files contain no trailing NUL).
    """

    def __init__(self, out_path: str | Path | None, keep_in_mem: bool = False):
        self.out_path = out_path
        self.keep_in_mem = bool(keep_in_mem)
        self.blocks_mem: list[str] = []
        self.n_blocks = 0
        self._is_dir = False
        self._dir_path: Path | None = None
        self._used_names: dict[str, int] = {}
        self._fh: io.TextIOBase | None = None
        self._close_fh = False
        if out_path is not None and str(out_path) != "-":
            s = str(out_path)
            p = Path(out_path)
            if s.endswith(("/", os.sep)) or (p.exists() and p.is_dir()):
                self._is_dir = True
                self._dir_path = p
                p.mkdir(parents=True, exist_ok=True)
            else:
                self._fh, self._close_fh = open_text_out(p)
        elif out_path is not None and str(out_path) == "-":
            self._fh, self._close_fh = sys.stdout, False

    def write_block(self, name_hint: str, block_text: str) -> None:
        if not block_text:
            return
        if self._is_dir and self._dir_path is not None:
            stem = _SAFE_FILENAME_RE.sub("_", name_hint).strip("._") or f"query_{self.n_blocks}"
            cnt = self._used_names.get(stem, 0)
            self._used_names[stem] = cnt + 1
            fname = f"{stem}.a3m" if cnt == 0 else f"{stem}__{cnt}.a3m"
            (self._dir_path / fname).write_text(block_text, encoding="utf-8")
        elif self._fh is not None:
            if self.n_blocks > 0:
                self._fh.write("\x00")
            self._fh.write(block_text)
        if self.keep_in_mem:
            self.blocks_mem.append(block_text)
        self.n_blocks += 1

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.flush()
            finally:
                if self._close_fh:
                    self._fh.close()
                self._fh = None

    def __enter__(self) -> "A3MStreamWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
