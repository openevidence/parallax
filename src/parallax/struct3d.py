"""Protein structure search: build, open and query structure databases (.pxdb).

The engine is a portable C++17 library (csrc/parallax_struct3d.cpp) that needs only the C-alpha trace and
the sequence. Databases are single files that stay on disk; searching keeps a small index in memory.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Iterable, Iterator, NamedTuple

import numpy as np

_ABI = 2
_MAGIC = b"PXS3DB"          # and two digits for the format; the engine refuses other formats
_HERE = Path(__file__).resolve().parent
_BASIS_FILE = _HERE / "_data" / "structure_basis.npz"
_BASIS_FIELDS = ("w1_mu", "w1_w", "w2_mu", "w2_w", "codebook", "null_mean", "null_logvar", "null_scale", "null_law",
                 "chain_mu", "chain_sd", "chain_mean", "chain_logsd", "chain_bounds", "torsion_logdensity")
_lib: ctypes.CDLL | None = None


def _library_paths() -> list[Path]:
    name = "libparallax_struct3d" + (".dylib" if sys.platform == "darwin" else ".so")
    from ._native_loader import _native_cache_dir
    return [_HERE / name, _HERE / "_native" / name, _native_cache_dir(create=False) / name]


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    p, s, i, q, d = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int64, ctypes.c_double
    chains = [p, i, i, p, p, p, p, i]
    for name, res, args in (
        ("s3_error", s, []), ("s3_threads", None, [i]), ("s3_isa", i, [i]), ("s3_basis_size", q, []),
        ("s3_encode", p, [s, p, *chains, s, q]), ("s3_link", i, [p]), ("s3_open", p, [s]), ("s3_close", None, [p]),
        ("s3_size", i, [p]), ("s3_groups", i, [p]), ("s3_names", q, [p, p]), ("s3_timing", None, [p, p]), ("s3_sequence", i, [p, i, p]),
        ("s3_search", p, [p, *chains, i, d, i, i, p, p]), ("s3_free", None, [p]), ("s3_count", q, [p, p, p]), ("s3_fetch", None, [p, p, p, p, p, p]),
        ("s3_pairs", i, [p, *chains, *chains, p, q, p, p]), ("s3_descriptors", q, [*chains, i, p]),
        ("s3_read", p, [p, q, p, p, p, i, i, p]), ("s3_read_fetch", None, [p] * 7),
    ):
        f = getattr(lib, name)
        f.restype, f.argtypes = res, args
    return lib


def library() -> ctypes.CDLL:
    """The native library, loaded once."""
    global _lib
    if _lib is None:
        for path in _library_paths():
            if path.is_file():
                lib = ctypes.CDLL(str(path))
                if getattr(lib, "s3_abi", None) is not None and lib.s3_abi() == _ABI:
                    _lib = _bind(lib)
                    return _lib
        raise RuntimeError("The structure-search library is missing. Install a prebuilt wheel, or run `parallax build-native` (needs a C++17 compiler).")
    return _lib


def _fail() -> RuntimeError:
    return RuntimeError(library().s3_error().decode(errors="replace"))


def _ptr(a: np.ndarray | None):
    return None if a is None else a.ctypes.data


class Chains(NamedTuple):
    """Chains stored end to end. off has one more element than there are chains."""
    xyz: np.ndarray          # [residues, 3] C-alpha atoms, or [residues, atoms >= 2, 3] with C-alpha second
    aa: np.ndarray           # [residues] uint8 in ACDEFGHIKLMNPQRSTVWY order, 20 = unknown
    brk: np.ndarray          # [residues] uint8, 1 where the chain is interrupted before the residue
    off: np.ndarray          # [chains + 1] int64
    names: list[str]
    origin: np.ndarray | None = None      # [chains, 3] float64, what was subtracted from the coordinates of each chain

    def _args(self) -> tuple:
        f64 = self.xyz.dtype == np.float64
        x = np.ascontiguousarray(self.xyz, np.float64 if f64 else np.float32)
        aa, brk, off = (np.ascontiguousarray(a, t) for a, t in ((self.aa, np.uint8), (self.brk, np.uint8), (self.off, np.int64)))
        r = len(x)
        if x.ndim not in (2, 3) or x.shape[-1] != 3 or (x.ndim == 3 and x.shape[1] < 2):
            raise ValueError("xyz must have shape [residues, 3] or [residues, atoms, 3] with at least two atoms")
        if aa.shape != (r,) or brk.shape != (r,) or off.ndim != 1 or len(off) < 1 or off[0] < 0 or off[-1] > r or (np.diff(off) < 0).any():
            raise ValueError("aa, brk and off do not match xyz")
        org = None if self.origin is None else np.ascontiguousarray(self.origin, np.float64)
        if org is not None and org.shape != (len(off) - 1, 3):
            raise ValueError("origin needs three values per chain")
        arrays = (x, aa, brk, off, org)                             # the caller keeps them alive
        return (_ptr(x), int(f64), 1 if x.ndim == 2 else x.shape[1], _ptr(org), _ptr(aa), _ptr(brk), _ptr(off), len(off) - 1), arrays

    def subset(self, idx: Iterable[int]) -> "Chains":
        idx = np.asarray(idx, np.int64)
        n = np.diff(self.off)[idx]
        off = np.r_[0, np.cumsum(n)].astype(np.int64)
        r = np.repeat(self.off[idx] - off[:-1], n) + np.arange(off[-1])
        return Chains(self.xyz[r], self.aa[r], self.brk[r], off, [self.names[i] for i in idx] if len(self.names) else [], None if self.origin is None else self.origin[idx])


def pack_basis(z) -> np.ndarray:
    """Flatten the arrays of a basis file into the order the library reads."""
    v = np.concatenate([np.asarray(z[k], np.float64).ravel() for k in _BASIS_FIELDS])
    if len(v) != library().s3_basis_size() or not np.isfinite(v).all():
        raise RuntimeError("The structure basis file is damaged or from another version.")
    return v


def load_basis() -> np.ndarray:
    with np.load(_BASIS_FILE) as z:
        return pack_basis(z)


class Hits(NamedTuple):
    """Hits of a batch, grouped by query and best first."""
    query: np.ndarray        # [hits] int64
    target: np.ndarray       # [hits] int32, database index
    values: np.ndarray       # [hits, 20]: score, evalue, bits, pair score, TM(query), TM(target), RMSD, lDDT, rotation (9), translation (3)
    ranges: np.ndarray       # [hits, 8]: target, target length, qstart, qend, tstart, tend (0-based, inclusive), identities, aligned
    pairs: np.ndarray        # [aligned residues, 2] query and target residue
    pair_off: np.ndarray     # [hits + 1]


def _encode(path: str | os.PathLike, chains: Chains, threads: int | None = None, basis: np.ndarray | None = None) -> int:
    """First stage of a build, the only one that reads the chains."""
    lib = library()
    lib.s3_threads(threads or 0)
    args, _keep = chains._args()
    basis = load_basis() if basis is None else basis
    names = "\n".join(str(n).replace("\n", " ") for n in chains.names).encode("utf-8") if len(chains.names) else b"\n" * (args[-1] - 1)
    h = lib.s3_encode(os.fspath(path).encode(), basis.ctypes.data, *args, names, len(names))
    if not h:
        raise _fail()
    return h


class StructureIndex:
    """An open structure database. Use `StructureIndex.build` or `StructureIndex.open`."""

    def __init__(self, handle: int, path: str):
        self._h, self.path = handle, path
        lib = library()
        self.n = lib.s3_size(handle)
        buf = np.empty(max(1, lib.s3_names(handle, None)), np.uint8)
        size = lib.s3_names(handle, buf.ctypes.data)
        self.names = buf[:size].tobytes().decode("utf-8").split("\n") if size else [""] * self.n
        self.stats: dict[str, float] = {}

    @classmethod
    def build(cls, path: str | os.PathLike, chains: Chains, threads: int | None = None, basis: np.ndarray | None = None) -> "StructureIndex":
        h = _encode(path, chains, threads, basis)
        return cls._linked(h, path)

    @classmethod
    def _linked(cls, h: int, path: str | os.PathLike) -> "StructureIndex":
        lib = library()
        if lib.s3_link(h):
            err = _fail()
            lib.s3_close(h)
            raise err
        return cls(h, os.fspath(path))

    @classmethod
    def open(cls, path: str | os.PathLike) -> "StructureIndex":
        h = library().s3_open(os.fspath(path).encode())
        if not h:
            raise _fail()
        return cls(h, os.fspath(path))

    @property
    def groups(self) -> int:
        """Number of groups of near-identical entries."""
        return library().s3_groups(self._handle())

    def _handle(self) -> int:
        if not self._h:
            raise ValueError("the structure database is closed")
        return self._h

    def build_times(self) -> np.ndarray:
        t = np.zeros(8)
        library().s3_timing(self._handle(), t.ctypes.data)
        return t

    def sequence(self, i: int) -> np.ndarray:
        L = library().s3_sequence(self._handle(), int(i), None)
        if L < 0:
            raise _fail()
        out = np.empty(L, np.uint8)
        library().s3_sequence(self._handle(), int(i), _ptr(out))
        return out

    def search(self, chains: Chains, max_hits: int = 500, evalue: float = 10.0, threads: int | None = None,
               hide: np.ndarray | None = None, alignments: bool = True, superpose: bool = True, scores_only: bool = False) -> Hits:
        """Search every chain. hide optionally names one database entry per query to leave out.

        superpose=False leaves the TM-scores, RMSD, lDDT and superposition at zero, which is faster.
        alignments=False leaves out the aligned residues; `ranges` is filled all the same. scores_only=True leaves
        `ranges` at zero beyond the target and its length, which is faster still.
        """
        return self._search(chains, max_hits, evalue, threads, hide, 0 if scores_only else 2 if superpose else 1, bool(alignments) and not scores_only)[0]

    def _search(self, chains: Chains, max_hits: int, evalue: float, threads: int | None, hide: np.ndarray | None, detail: int,
                pairs: bool, gaps: bool = False) -> tuple[Hits, np.ndarray | None]:
        """Hits and, with `gaps`, for each the residues left out inside its alignment and the stretches of them."""
        lib = library()
        h = self._handle()
        lib.s3_threads(threads or 0)
        args, _keep = chains._args()
        n = args[-1]
        if hide is not None:
            hide = np.ascontiguousarray(hide, np.int32)
            if hide.shape != (n,):
                raise ValueError("hide needs one entry per query")
        tm = np.zeros(5)
        r = lib.s3_search(h, *args, int(max_hits), float(evalue), detail, int(pairs), _ptr(hide), tm.ctypes.data)
        if not r:
            raise _fail()
        try:
            count, aligned = np.zeros(max(1, n), np.int32), ctypes.c_int64()
            m = lib.s3_count(r, count.ctypes.data, ctypes.byref(aligned))
            values, ranges = np.empty((m, 20)), np.empty((m, 8), np.int32)
            a, b = (np.empty(aligned.value if pairs else 0, np.int32) for _ in range(2))
            g = np.empty((m, 2), np.int32) if gaps else None
            lib.s3_fetch(r, _ptr(values), _ptr(ranges), _ptr(a) if pairs else None, _ptr(b) if pairs else None, _ptr(g))
        finally:
            lib.s3_free(r)
        self.stats = dict(zip(("encode_s", "scan_s", "align_s", "report_s", "aligned_pairs"), tm.tolist()))
        pair_off = np.r_[0, np.cumsum(ranges[:, 7])].astype(np.int64) if pairs else np.zeros(m + 1, np.int64)
        return Hits(np.repeat(np.arange(n), count[:n]), ranges[:, 0].copy(), values, ranges, np.stack([a, b], 1), pair_off), g

    def close(self) -> None:
        if self._h:
            library().s3_close(self._h)
            self._h = 0

    def __enter__(self) -> "StructureIndex":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        if getattr(self, "_h", 0) and _lib is not None:
            self.close()


def pair_evidence(a: Chains, b: Chains, pairs: np.ndarray, basis: np.ndarray | None = None, threads: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Evidence [pairs, 5] (superposition, its mirror control, contacts, sequence, score) and covered residues [pairs, 2]."""
    lib = library()
    lib.s3_threads(threads or 0)
    pairs = np.ascontiguousarray(pairs, np.int32).reshape(-1, 2)
    out, cover = np.empty((len(pairs), 5), np.float32), np.empty((len(pairs), 2), np.uint64)
    basis = load_basis() if basis is None else basis
    x, y = a._args(), b._args()
    if lib.s3_pairs(basis.ctypes.data, *x[0], *y[0], _ptr(pairs), len(pairs), _ptr(out), _ptr(cover)):
        raise _fail()
    return out, cover


def descriptors(chains: Chains, kind: str = "residue") -> np.ndarray:
    """Raw descriptors, one row per "residue", per "block" of four residues or per "chain", or torsion bins. Used to fit the basis."""
    lib = library()
    args, _keep = chains._args()
    k = ("residue", "block", "chain", "torsion").index(kind)
    m = lib.s3_descriptors(*args, k, None)
    if m < 0:
        raise _fail()
    out = np.empty((m, (96, 96, 117, 2)[k]), np.float32)
    lib.s3_descriptors(*args, k, _ptr(out))
    return out


def is_structure_db(path: str | os.PathLike | None) -> bool:
    try:
        with open(os.fspath(path), "rb") as fh:
            return fh.read(len(_MAGIC)) == _MAGIC
    except (OSError, TypeError):
        return False


def _native_reader(workers: int):
    """The native structure reader for iter_centred_chains, or None without the library."""
    from ._structure_io import _residue_table
    try:
        lib = library()
    except RuntimeError:
        return None
    table = _residue_table()

    def read(blobs: list[bytes], kinds: list[int], least: int):
        lib.s3_threads(max(1, workers))
        blob = b"".join(blobs) + b"\0"
        off = np.r_[0, np.cumsum([len(b) for b in blobs])].astype(np.int64)
        kind, size = np.array(kinds, np.uint8), np.zeros(3, np.int64)
        h = lib.s3_read(table, len(table), blob, _ptr(off), _ptr(kind), len(blobs), least, _ptr(size))
        if not h:
            raise _fail()
        nc, nr, nt = (int(v) for v in size)
        per, lens, origin = np.empty(len(blobs), np.int32), np.empty(nc, np.int64), np.empty((nc, 3))
        xyz, aa, text = np.empty((nr, 3, 3), np.float32), np.empty(nr, np.uint8), ctypes.create_string_buffer(nt + 1)
        lib.s3_read_fetch(h, _ptr(per), _ptr(lens), _ptr(origin), _ptr(xyz), _ptr(aa), text)
        return per, lens, origin, xyz, aa, text.raw[:nt].decode("ascii")
    return read


def read_chains(source: str | os.PathLike, workers: int = 1) -> Chains:
    """Read every chain of a structure file, folder or archive. Names carry the title after a tab."""
    from ._structure_io import iter_centred_chains
    names, origin, lengths = [], [], []
    blocks, xyz, aa, held = [], [], [], 0

    def flush():                                                # gather in blocks, so that little is held twice
        nonlocal xyz, aa, held
        blocks.append((np.concatenate(xyz), np.concatenate(aa)))
        xyz, aa, held = [], [], 0

    for name, o, x, a in iter_centred_chains(source, _native_reader(workers), workers=workers):
        names.append(name)
        origin.append(o)
        xyz.append(x)
        aa.append(a)
        lengths.append(len(a))
        held += len(a)
        if held >= 1 << 18:
            flush()
    if xyz:
        flush()
    off = np.r_[0, np.cumsum(lengths, dtype=np.int64)].astype(np.int64)
    X, A = np.empty((off[-1], 3, 3), np.float32), np.empty(off[-1], np.uint8)
    at = 0
    while blocks:
        x, a = blocks.pop(0)
        X[at:at + len(a)], A[at:at + len(a)] = x, a
        at += len(a)
    brk = np.zeros(off[-1], np.uint8)                           # the engine finds breaks from distances
    brk[off[:-1]] = 1
    return Chains(X, A, brk, off, names, np.array(origin).reshape(-1, 3))


def makedb(source: str | os.PathLike, out: str | os.PathLike, threads: int | None = None, quiet: bool = False) -> int:
    """Build a structure database; returns the number of chains."""
    chains = read_chains(source, workers=threads or os.cpu_count() or 1)
    n = len(chains.names)
    if n == 0:
        raise ValueError(f"no protein chain found in {source}")
    tmp = f"{os.fspath(out)}.tmp{os.getpid()}"
    try:
        residues = int(chains.off[-1])
        h = _encode(tmp, chains, threads)
        del chains                                              # not needed while the chains are compared
        StructureIndex._linked(h, tmp).close()
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    if not quiet:
        print(f"[PARALLAX structures] {n:,d} chains, {residues:,d} residues -> {out}", file=sys.stderr)
    return n


_STRUCTURE_COLS = ("tmscore", "qtmscore", "ttmscore", "lddt", "rmsd", "u", "t")
_SCORE_COLS = {"qseqid", "sseqid", "stitle", "salltitles", "evalue", "bitscore", "score", "qlen", "slen"}   # need no alignment
_SEQUENCE_ONLY = {"frames", "qframe", "sframe", "n_fs", "frameshifts", "staxids"}


def _columns(outfmt) -> tuple[str, ...]:
    from ._outfmt import parse_outfmt
    words = outfmt.split() if isinstance(outfmt, str) else list(outfmt or [])
    extra = [w for w in words if w in _STRUCTURE_COLS]
    if extra:
        words = words[1:] if words[0] == "6" else words
        rest = [w for w in words if w not in _STRUCTURE_COLS]
        if rest:
            parse_outfmt(rest)
        cols = tuple(words)
    else:
        cols = parse_outfmt(outfmt)
    bad = [c for c in cols if c in _SEQUENCE_ONLY]
    if bad:
        raise ValueError(f"column(s) {bad} do not apply to structure search")
    return cols


def _alignment(q: str, t: str, pairs: np.ndarray) -> tuple[str, str]:
    """Aligned strings; stretches skipped on both sides are written as gaps, first in the query."""
    a, b, i, j = [], [], pairs[0, 0], pairs[0, 1]
    for x, y in pairs.tolist():
        a += ["-" * (y - j), q[i:x], q[x]]
        b += [t[j:y], "-" * (x - i), t[y]]
        i, j = x + 1, y + 1
    return "".join(a), "".join(b)


def _records(hits: Hits, chains: Chains, index: StructureIndex, strings: bool, pose: bool = True) -> Iterator[dict]:
    from .tables import AA_ALPHABET
    letters = np.frombuffer((AA_ALPHABET + "X").encode(), np.uint8)
    text = lambda a: letters[np.minimum(a, 20)].tobytes().decode()
    last, q = -1, ""
    jump = np.diff(hits.pairs, axis=0, prepend=hits.pairs[:1]) - 1      # unaligned residues between neighbours
    if len(jump):
        jump[hits.pair_off[:-1][np.diff(hits.pair_off) > 0]] = 0
    owner = np.repeat(np.arange(len(hits.query)), np.diff(hits.pair_off))
    skipped = np.bincount(owner, jump.sum(1), len(hits.query)).astype(np.int64).tolist()
    opened = np.bincount(owner, (jump > 0).sum(1), len(hits.query)).astype(np.int64).tolist()
    for k, (i, v, r) in enumerate(zip(hits.query.tolist(), hits.values, hits.ranges.tolist())):
        qlen = int(chains.off[i + 1] - chains.off[i])
        qn, tn = chains.names[i].split("\t"), index.names[r[0]].split("\t")
        if not r[7]:                                           # scores only
            yield dict(qseqid=qn[0], sseqid=tn[0], stitle=tn[-1], salltitles=tn[-1], evalue=float(v[1]), bitscore=float(v[2]),
                       score=float(v[0]), qlen=qlen, slen=r[1])
            continue
        n, length = r[7], r[7] + skipped[k]
        h = dict(
            qseqid=qn[0], sseqid=tn[0], stitle=tn[-1], salltitles=tn[-1], pident=100.0 * r[6] / length, length=length, mismatch=n - r[6],
            gapopen=opened[k], gaps=length - n, qstart=r[2] + 1, qend=r[3] + 1, sstart=r[4] + 1, send=r[5] + 1, evalue=float(v[1]),
            bitscore=float(v[2]), score=float(v[0]), qlen=qlen, slen=r[1], qcovhsp=100.0 * (r[3] - r[2] + 1) / qlen,
            qcovs=100.0 * (r[3] - r[2] + 1) / qlen, scovhsp=100.0 * (r[5] - r[4] + 1) / r[1], tmscore=float(v[4] + v[5]) / 2,
            qtmscore=float(v[4]), ttmscore=float(v[5]), rmsd=float(v[6]), lddt=float(v[7]),
        )
        if pose:
            h["u"], h["t"] = ",".join(f"{x:.4f}" for x in v[8:17]), ",".join(f"{x:.3f}" for x in v[17:20])
        if strings:
            pairs = hits.pairs[hits.pair_off[k]:hits.pair_off[k + 1]]
            from ._outfmt import attach_alignment_fields
            if i != last:
                last, q = i, text(chains.aa[chains.off[i]:chains.off[i + 1]])
            qaln, taln = _alignment(q, text(index.sequence(r[0])), pairs)
            attach_alignment_fields(h, qaln, taln)
        yield h


_FORMAT = {"evalue": "{:.2e}", "bitscore": "{:.1f}", "pident": "{:.2f}", "score": "{:.2f}", "rmsd": "{:.2f}", "ppos": "{:.2f}",
           "qcovhsp": "{:.1f}", "qcovs": "{:.1f}", "scovhsp": "{:.1f}", "tmscore": "{:.4f}", "qtmscore": "{:.4f}", "ttmscore": "{:.4f}", "lddt": "{:.4f}"}
_TABLE_COLS = _SCORE_COLS | {"pident", "length", "mismatch", "gapopen", "qstart", "qend", "sstart", "send", "qcovhsp", "qcovs", "scovhsp",
                             "tmscore", "qtmscore", "ttmscore", "rmsd", "lddt"}


def _names(names: list[str], last: bool = False) -> np.ndarray:
    """The identifier of every chain, or its title."""
    out = np.empty(len(names), object)
    out[:] = [s.rpartition("\t")[2] if last else s.partition("\t")[0] for s in names]
    return out


def _table(hits: Hits, gaps: np.ndarray, chains: Chains, names: dict[str, np.ndarray], cols: tuple[str, ...]) -> str:
    """The lines `_records` gives for columns among _TABLE_COLS, worked out a column at a time."""
    v, r = hits.values, hits.ranges.astype(np.int64)
    qlen = np.diff(chains.off)[hits.query]
    n, length = r[:, 7], r[:, 7] + gaps[:, 0]
    make = {
        "qseqid": lambda: _names(chains.names)[hits.query], "sseqid": lambda: names["sseqid"][r[:, 0]],
        "stitle": lambda: names["stitle"][r[:, 0]], "salltitles": lambda: names["stitle"][r[:, 0]],
        "evalue": lambda: v[:, 1], "bitscore": lambda: v[:, 2], "score": lambda: v[:, 0], "qlen": lambda: qlen, "slen": lambda: r[:, 1],
        "pident": lambda: 100.0 * r[:, 6] / length, "length": lambda: length, "mismatch": lambda: n - r[:, 6],
        "gapopen": lambda: gaps[:, 1], "qstart": lambda: r[:, 2] + 1, "qend": lambda: r[:, 3] + 1,
        "sstart": lambda: r[:, 4] + 1, "send": lambda: r[:, 5] + 1,
        "qcovhsp": lambda: 100.0 * (r[:, 3] - r[:, 2] + 1) / qlen, "qcovs": lambda: 100.0 * (r[:, 3] - r[:, 2] + 1) / qlen,
        "scovhsp": lambda: 100.0 * (r[:, 5] - r[:, 4] + 1) / r[:, 1], "tmscore": lambda: (v[:, 4] + v[:, 5]) / 2,
        "qtmscore": lambda: v[:, 4], "ttmscore": lambda: v[:, 5], "rmsd": lambda: v[:, 6], "lddt": lambda: v[:, 7],
    }
    columns = [map(_FORMAT[c].format if c in _FORMAT else str, make[c]().tolist()) for c in cols]
    return "".join(line + "\n" for line in map("\t".join, zip(*columns)))


_BATCH = 256       # queries searched and written at a time; results do not depend on it


def search_structures(query: str | os.PathLike, target: str | os.PathLike, out: str | os.PathLike | None = None, evalue: float = 10.0,
                      max_target_seqs: int = 500, outfmt: str | list[str] | None = None, threads: int | None = None, quiet: bool = False) -> list[dict] | None:
    """Search structures against a structure database, or against structure files directly.

    With out=None the hits are returned as a list of dictionaries; otherwise they are written to a table
    ("-" for standard output) in BLAST tabular format, or as A3M alignments with outfmt="a3m".
    """
    import tempfile
    from ._outfmt import A3MStreamWriter, build_protein_a3m_block, is_a3m_outfmt, needs_alignment_cols, open_text_out
    from .tables import AA_ALPHABET
    cols = _columns(outfmt)
    a3m = is_a3m_outfmt(cols)
    strings = a3m or needs_alignment_cols(cols) or out is None
    superpose = out is None or any(c in _STRUCTURE_COLS for c in cols)
    aligned = strings or superpose or not _SCORE_COLS.issuperset(cols)
    chains = read_chains(query, workers=threads or os.cpu_count() or 1)
    n = len(chains.names)
    with tempfile.TemporaryDirectory(prefix="parallax_") as tmp:
        if not is_structure_db(target):
            db = os.path.join(tmp, "target.pxdb")
            makedb(target, db, threads=threads, quiet=True)
        else:
            db = target
        found, total = [], 0
        writer = A3MStreamWriter(out) if a3m and out is not None else None
        fh, close = open_text_out(out) if out is not None and not a3m else (None, False)
        try:
            with StructureIndex.open(db) as index:
                table = fh is not None and not strings and _TABLE_COLS.issuperset(cols)
                names = {"sseqid": _names(index.names), "stitle": _names(index.names, True)} if table else None
                for a in range(0, n, _BATCH):
                    part = chains.subset(range(a, min(n, a + _BATCH)))
                    if table:
                        hits, gaps = index._search(part, max_target_seqs, evalue, threads, None, 2 if superpose else int(aligned), False, True)
                        total += len(hits.query)
                        fh.write(_table(hits, gaps, part, names, cols))
                        continue
                    hits = index.search(part, max_target_seqs, evalue, threads, alignments=aligned, superpose=superpose, scores_only=not aligned)
                    total += len(hits.query)
                    records = _records(hits, part, index, strings, out is None or "u" in cols or "t" in cols)
                    if out is None:
                        found += records
                    elif writer is not None:
                        by_query: dict[int, list[dict]] = {}
                        for i, h in zip(hits.query.tolist(), records):
                            by_query.setdefault(i, []).append(h)
                        for i in range(len(part.names)):
                            seq = "".join((AA_ALPHABET + "X")[c] for c in part.aa[part.off[i]:part.off[i + 1]])
                            name = part.names[i].split("\t")[0]
                            writer.write_block(name, build_protein_a3m_block(name, seq, by_query.get(i, [])))
                    else:
                        fh.writelines("\t".join(_FORMAT.get(c, "{}").format(h[c]) for c in cols) + "\n" for h in records)
        finally:
            if writer is not None:
                writer.close()
            if close:
                fh.close()
    if not quiet:
        print(f"[PARALLAX structures] {n:,d} queries -> {total:,d} hits", file=sys.stderr)
    return found if out is None else None
