"""Reader for protein structures: PDB and mmCIF files, gzipped or not, folders and tar archives.

Returns the polypeptide chains of the first model with their sequence and N, CA and C atoms. Needs only NumPy.
"""
from __future__ import annotations

import gzip
import itertools
import math
import multiprocessing
import os
import stat
import tarfile
from pathlib import Path
from typing import Iterable, Iterator, NamedTuple

import numpy as np

from .tables import protein_to_aa_idx

# Standard 20 three-letter codes + wwPDB canonical modified amino-acid parent mapping
THREE_TO_ONE: dict[str, str] = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    # Modified residues -> canonical parent AA
    "MSE": "M", "FME": "M", "MHO": "M", "SME": "M",
    "CSO": "C", "CME": "C", "CSD": "C", "OCS": "C", "CSS": "C", "CYX": "C", "CSX": "C", "SEC": "C",
    "SEP": "S", "SVA": "S",
    "TPO": "T",
    "PTR": "Y", "TYS": "Y",
    "KCX": "K", "LLP": "K", "MLY": "K", "MLZ": "K", "ALY": "K", "PYL": "K",
    "HYP": "P",
    "PCA": "E", "CGU": "E",
    "IAS": "D", "BHD": "D",
    "NEP": "H", "HIP": "H", "HID": "H", "HIE": "H", "HSD": "H", "HSE": "H", "HSP": "H",
    "ABA": "A", "AIB": "A", "DAL": "A",
    "NLE": "L", "MLE": "L",
    "NVA": "V",
    "ORN": "K",
    "UNK": "X",
}

NUCLEIC_COMP_IDS: frozenset[str] = frozenset({
    "A", "C", "G", "U", "I", "DA", "DC", "DG", "DT", "DI", "DU", "N", "DN",
    "AMP", "CMP", "GMP", "UMP", "ATP", "CTP", "GTP", "UTP",
})

SOLVENT_COMP_IDS: frozenset[str] = frozenset({"HOH", "WAT", "DOD", "H2O", "SO4", "PO4"})

_STRUCT_EXTS: tuple[str, ...] = (
    ".pdb.gz", ".cif.gz", ".mmcif.gz", ".ent.gz",
    ".pdb", ".cif", ".mmcif", ".ent",
)
_TAR_EXTS: tuple[str, ...] = (".tar.gz", ".tgz", ".tar")

class StructureChain(NamedTuple):
    """One polypeptide chain."""
    name: str
    title: str
    seq: str
    aa: np.ndarray            # uint8 [L], 0..19 in ACDEFGHIKLMNPQRSTVWY order, 20 for anything else
    xyz: np.ndarray           # float64 [L, 3, 3]: N, CA, C; NaN where an atom is missing
    res_num: np.ndarray       # int32 [L], author numbering


def split_chain_selector(spec: str | Path) -> tuple[Path, str | None]:
    """Split optional `path.cif:B` chain selector while preserving Windows drive letters & existing paths."""
    s = str(spec)
    p_full = Path(s)
    if p_full.exists():
        return p_full, None
    if ":" in s:
        left, right = s.rsplit(":", 1)
        if right and "/" not in right and "\\" not in right and Path(left).exists():
            return Path(left), right
    return p_full, None


def _strip_struct_stem(filename: str) -> str:
    low = filename.lower()
    for ext in _STRUCT_EXTS:
        if low.endswith(ext):
            stem = filename[: len(filename) - len(ext)]
            if ext.startswith(".ent") and len(stem) == 7 and stem.lower().startswith("pdb"):
                return stem[3:]
            return stem
    return filename


def _is_regular_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except OSError:
        return False


def _peek_bytes(path: Path, n: int = 2048) -> bytes:
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            return b""
        with path.open("rb") as fh:
            raw = fh.read(n)
        if raw[:2] == b"\x1f\x8b":
            try:
                with gzip.open(path, "rb") as gfh:
                    return gfh.read(n)
            except OSError:
                return b""
        return raw
    except OSError:
        return b""


def _looks_like_pdb_or_cif_bytes(head: bytes) -> bool:
    if not head:
        return False
    if head.startswith(b">") or head.startswith(b"@") or head[:4] == b"PBX\x01":
        return False
    for ln in head.splitlines()[:32]:
        s = ln.lstrip()
        if not s or s.startswith(b"#"):
            continue
        if s.startswith(b"data_") or s.startswith(b"_atom_site.") or s.startswith(b"loop_"):
            return True
        rec6 = ln[:6]
        if rec6 in (b"ATOM  ", b"HETATM", b"HEADER", b"TITLE ", b"COMPND", b"REMARK", b"MODEL ", b"EXPDTA", b"CRYST1"):
            return True
    return False


def is_structure_input(path: str | Path | None) -> bool:
    """Return True if `path` is a 3D structure file, archive (.tar/.tar.gz), directory, or structure list."""
    if path is None or str(path) == "-":
        return False
    p, _ = split_chain_selector(path)
    if not p.exists():
        low = p.name.lower()
        return low.endswith(_STRUCT_EXTS) or low.endswith(_TAR_EXTS)
    if p.is_dir():
        # Distinguish a .pxdb directory (has manifest.json or blocks/ or t_aa.npy) from a structure folder
        if (p / "manifest.json").is_file() or (p / "t_aa.npy").is_file() or (p / "blocks").is_dir():
            return False
        checked = 0
        for root, dirs, files in os.walk(p):
            dirs.sort()
            for fn in sorted(files):
                if fn.startswith("."):
                    continue
                low = fn.lower()
                if low.endswith(_STRUCT_EXTS) or low.endswith(_TAR_EXTS):
                    return True
                fp = Path(root) / fn
                if checked < 8 and _looks_like_pdb_or_cif_bytes(_peek_bytes(fp, 1024)):
                    return True
                checked += 1
                if checked >= 32:
                    return False
        return False
    try:
        if not stat.S_ISREG(p.stat().st_mode):
            return False
    except OSError:
        return False
    low = p.name.lower()
    if low.endswith(_TAR_EXTS):
        return True
    if low.endswith(_STRUCT_EXTS):
        return True
    head = _peek_bytes(p, 2048)
    if _looks_like_pdb_or_cif_bytes(head):
        return True
    return False


def _decode_hy36_int(s: str) -> int:
    """Parse standard integer or wwPDB hybrid-36 residue sequence number."""
    st = s.strip()
    if not st:
        return 0
    try:
        return int(st)
    except ValueError:
        try:
            return int(st, 36)
        except ValueError:
            return 0


_ATOMS = ("N", "CA", "C")
Residue = tuple[int, str, dict[str, tuple[float, float, float]]]      # number, one-letter code, atoms


def _chains(stem: str, title: str, chains: dict[str, dict[tuple, Residue]], chain_filter: str | None, min_residues: int) -> list[StructureChain]:
    kept = [(cid, [r for r in res.values() if "CA" in r[2]]) for cid, res in chains.items()]
    kept = [(cid, res) for cid, res in kept if len(res) >= max(1, min_residues)]
    out = []
    for cid, res in kept:
        seq = "".join(r[1] for r in res)
        nan = (math.nan,) * 3
        xyz = np.array([[r[2].get(a, nan) for a in _ATOMS] for r in res], np.float64)
        name = f"{stem}_{cid.strip() or 'A'}" if len(kept) > 1 or chain_filter is not None else stem
        out.append(StructureChain(name, title or name, seq, np.minimum(protein_to_aa_idx(seq), 20), xyz, np.array([r[0] for r in res], np.int32)))
    return out


def parse_pdb_text(
    text: str,
    stem: str,
    chain_filter: str | None = None,
    min_residues: int = 5,
) -> list[StructureChain]:
    """Parse wwPDB fixed-column PDB / ASTRAL .ent text into StructureChain objects."""
    title_parts: list[str] = []

    # chain_id -> OrderedDict-like list of residues keyed by (res_seq_str, ins_code)
    chains_map: dict[str, dict[tuple, Residue]] = {}
    saw_model = False

    for line in text.splitlines():
        rec = line[:6]
        if rec == "MODEL ":
            if saw_model:
                break
            saw_model = True
            continue
        if rec == "ENDMDL":
            if saw_model or chains_map:
                break
            continue
        if rec == "TITLE ":
            title_parts.append(line[10:80].strip())
            continue
        if rec not in ("ATOM  ", "HETATM"):
            continue
        if len(line) < 54:
            continue

        atom_name = line[12:16].strip()
        if atom_name not in _ATOMS:
            continue
        res_name = line[17:20].strip().upper()
        if res_name in SOLVENT_COMP_IDS or res_name in NUCLEIC_COMP_IDS:
            continue
        one_aa = THREE_TO_ONE.get(res_name)
        if one_aa is None:
            if rec == "HETATM":
                continue
            one_aa = "X"

        chain_id = line[21] if len(line) > 21 else " "
        if chain_filter is not None and chain_id.strip() != chain_filter.strip():
            continue

        res_seq_s = line[22:26]
        ins_c = line[26] if len(line) > 26 else " "
        rkey = (res_seq_s, ins_c)

        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        res = chains_map.setdefault(chain_id, {})
        if rkey not in res:
            res[rkey] = (_decode_hy36_int(res_seq_s), one_aa, {})
        res[rkey][2].setdefault(atom_name, (x, y, z))          # the first alternate location is kept
    return _chains(stem, " ".join(t for t in title_parts if t), chains_map, chain_filter, min_residues)


def _tokenize_cif_row(line: str) -> list[str]:
    """Fast tokenizer for single-line mmCIF `_atom_site` rows (handles unquoted and ' / \" quoted tokens)."""
    if "'" not in line and '"' not in line:
        return line.split()
    out: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        while i < n and line[i] <= " ":
            i += 1
        if i >= n:
            break
        ch = line[i]
        if ch in ("'", '"'):
            q = ch
            i += 1
            start = i
            while i < n:
                if line[i] == q and (i + 1 == n or line[i + 1] <= " "):
                    break
                i += 1
            out.append(line[start:i])
            i += 1
        else:
            start = i
            while i < n and line[i] > " ":
                i += 1
            out.append(line[start:i])
    return out


def parse_mmcif_text(
    text: str,
    stem: str,
    chain_filter: str | None = None,
    min_residues: int = 5,
) -> list[StructureChain]:
    """Parse PDBx/mmCIF text into StructureChain objects (zero external dependencies)."""
    lines = text.splitlines()
    n_lines = len(lines)
    title = ""

    atom_cols: list[str] = []
    i = 0
    chains_map: dict[str, dict[tuple, Residue]] = {}
    first_model_num: str | None = None

    while i < n_lines:
        raw = lines[i]
        s = raw.strip()
        if not s or s.startswith("#"):
            i += 1
            continue
        if s.startswith(";"):
            i += 1
            while i < n_lines and not lines[i].startswith(";"):
                i += 1
            i += 1
            continue
        low = s.lower()
        if low.startswith("_struct.title"):
            rest = s[len("_struct.title"):].strip()
            if rest and not rest.startswith(";"):
                title = rest.strip("'\"")
            elif i + 1 < n_lines and lines[i + 1].startswith(";"):
                i += 1
                t_buf = [lines[i][1:].strip()]
                i += 1
                while i < n_lines and not lines[i].startswith(";"):
                    t_buf.append(lines[i].strip())
                    i += 1
                title = " ".join(x for x in t_buf if x)
            i += 1
            continue

        if low == "loop_":
            i += 1
            hdrs: list[str] = []
            while i < n_lines:
                hs = lines[i].strip()
                if not hs or hs.startswith("#"):
                    i += 1
                    continue
                if hs.startswith("_"):
                    hdrs.append(hs)
                    i += 1
                else:
                    break
            if hdrs and all(h.lower().startswith("_atom_site.") for h in hdrs):
                atom_cols = [h.split(".", 1)[1].strip() for h in hdrs]
                col_idx = {c: k for k, c in enumerate(atom_cols)}
                n_cols = len(atom_cols)

                idx_group = col_idx.get("group_PDB")
                idx_atom = col_idx.get("label_atom_id", col_idx.get("auth_atom_id"))
                idx_comp = col_idx.get("label_comp_id", col_idx.get("auth_comp_id"))
                idx_auth_ch = col_idx.get("auth_asym_id")
                idx_lbl_ch = col_idx.get("label_asym_id")
                idx_auth_seq = col_idx.get("auth_seq_id")
                idx_lbl_seq = col_idx.get("label_seq_id")
                idx_ins = col_idx.get("pdbx_PDB_ins_code")
                idx_model = col_idx.get("pdbx_PDB_model_num")
                idx_x = col_idx.get("Cartn_x")
                idx_y = col_idx.get("Cartn_y")
                idx_z = col_idx.get("Cartn_z")

                if None in (idx_atom, idx_comp, idx_x, idx_y, idx_z):
                    continue

                while i < n_lines:
                    row_line = lines[i]
                    rs = row_line.strip()
                    if not rs or rs.startswith("#"):
                        i += 1
                        continue
                    if rs.startswith("_") or rs.lower() == "loop_" or rs.lower().startswith("data_"):
                        break
                    if rs.startswith(";"):
                        i += 1
                        while i < n_lines and not lines[i].startswith(";"):
                            i += 1
                        i += 1
                        continue
                    toks = _tokenize_cif_row(row_line)
                    # Handle rare wrapped _atom_site rows
                    while len(toks) < n_cols and i + 1 < n_lines:
                        nxt_l = lines[i + 1].strip()
                        if not nxt_l or nxt_l.startswith("#") or nxt_l.startswith("_") or nxt_l.lower() == "loop_":
                            break
                        i += 1
                        if nxt_l.startswith(";"):
                            val_m = [nxt_l[1:]]
                            i += 1
                            while i < n_lines and not lines[i].startswith(";"):
                                val_m.append(lines[i])
                                i += 1
                            toks.append("\n".join(val_m))
                        else:
                            toks.extend(_tokenize_cif_row(nxt_l))

                    i += 1
                    if len(toks) < n_cols:
                        continue

                    if idx_model is not None:
                        mnum = toks[idx_model]
                        if first_model_num is None:
                            first_model_num = mnum
                        elif mnum != first_model_num:
                            continue

                    grp = toks[idx_group] if idx_group is not None else "ATOM"
                    if grp not in ("ATOM", "HETATM"):
                        continue

                    aname = toks[idx_atom]
                    if aname not in _ATOMS:
                        continue

                    comp = toks[idx_comp].upper()
                    if comp in SOLVENT_COMP_IDS or comp in NUCLEIC_COMP_IDS:
                        continue
                    one_aa = THREE_TO_ONE.get(comp)
                    if one_aa is None:
                        if grp == "HETATM":
                            continue
                        one_aa = "X"

                    ch_id = (
                        toks[idx_auth_ch]
                        if (idx_auth_ch is not None and toks[idx_auth_ch] not in (".", "?"))
                        else (toks[idx_lbl_ch] if idx_lbl_ch is not None else "A")
                    )
                    if chain_filter is not None and ch_id != chain_filter:
                        continue

                    seq_s = (
                        toks[idx_auth_seq]
                        if (idx_auth_seq is not None and toks[idx_auth_seq] not in (".", "?"))
                        else (toks[idx_lbl_seq] if idx_lbl_seq is not None else "0")
                    )
                    lbl_s = toks[idx_lbl_seq] if (idx_lbl_seq is not None and toks[idx_lbl_seq] not in (".", "?")) else seq_s
                    ic_raw = toks[idx_ins] if idx_ins is not None else ""
                    ic = "" if ic_raw in (".", "?") else ic_raw
                    rkey = (lbl_s, seq_s, ic)

                    try:
                        x = float(toks[idx_x])
                        y = float(toks[idx_y])
                        z = float(toks[idx_z])
                    except ValueError:
                        continue
                    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                        continue
                    res = chains_map.setdefault(ch_id, {})
                    if rkey not in res:
                        res[rkey] = (_decode_hy36_int(seq_s), one_aa, {})
                    res[rkey][2].setdefault(aname, (x, y, z))
                continue
            continue
        i += 1
    return _chains(stem, title, chains_map, chain_filter, min_residues)


def parse_structure_bytes(
    raw: bytes,
    filename: str,
    chain_filter: str | None = None,
    min_residues: int = 5,
) -> list[StructureChain]:
    """Parse raw or gzip-compressed PDB/mmCIF bytes into StructureChain objects."""
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    text = raw.decode("utf-8", errors="replace")
    stem = _strip_struct_stem(Path(filename).name)

    # Detect mmCIF vs PDB from content first, falling back to extension
    is_cif = False
    for ln in text.splitlines()[:48]:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if s.lower().startswith("data_") or s.lower().startswith("loop_") or s.lower().startswith("_atom_site."):
            is_cif = True
            break
        if ln[:6] in ("ATOM  ", "HETATM", "HEADER", "TITLE ", "MODEL ", "REMARK", "EXPDTA"):
            is_cif = False
            break
    else:
        low = filename.lower()
        is_cif = low.endswith((".cif", ".mmcif", ".cif.gz", ".mmcif.gz"))

    if is_cif:
        return parse_mmcif_text(text, stem=stem, chain_filter=chain_filter, min_residues=min_residues)
    return parse_pdb_text(text, stem=stem, chain_filter=chain_filter, min_residues=min_residues)


def parse_structure_file(
    path: str | Path,
    chain_filter: str | None = None,
    min_residues: int = 5,
) -> list[StructureChain]:
    p, sel = split_chain_selector(path)
    if not _is_regular_file(p):
        return []
    eff_chain = chain_filter if chain_filter is not None else sel
    raw = p.read_bytes()
    return parse_structure_bytes(raw, p.name, chain_filter=eff_chain, min_residues=min_residues)


class _Source(NamedTuple):
    key: str                  # sorts the sources
    name: str                 # file name the chains are named after
    data: bytes | str | Path  # contents, or the file to read them from


def _is_structure_name(name: str, head: bytes) -> bool:
    return not name.startswith(".") and (name.lower().endswith(_STRUCT_EXTS) or _looks_like_pdb_or_cif_bytes(head))


def _sources(path: Path) -> Iterator[_Source]:
    if path.is_dir():
        top = os.fspath(path)
        for root, dirs, files in os.walk(top):
            dirs.sort()
            sub = os.path.relpath(root, top)
            sub = "" if sub == os.curdir else sub.replace(os.sep, "/") + "/"
            for fn in sorted(files):
                if fn.startswith("."):
                    continue
                fp = os.path.join(root, fn)
                try:
                    if not stat.S_ISREG(os.stat(fp).st_mode):
                        continue
                except OSError:
                    continue
                rel, low = sub + fn, fn.lower()
                if low.endswith(_TAR_EXTS):
                    yield from (s._replace(key=f"{rel}/{s.key}") for s in _sources(Path(fp)))
                elif low.endswith(_STRUCT_EXTS) or _looks_like_pdb_or_cif_bytes(_peek_bytes(Path(fp), 1024)):
                    yield _Source(rel, fn, fp)
    elif path.name.lower().endswith(_TAR_EXTS):
        with tarfile.open(path, "r|*") as tf:                  # read front to back, one member in memory
            for m in tf:
                fh = tf.extractfile(m) if m.isfile() else None
                if fh is not None:
                    data, fn = fh.read(), m.name.rsplit("/", 1)[-1]
                    if _is_structure_name(fn, gzip.decompress(data)[:1024] if data[:2] == b"\x1f\x8b" else data[:1024]):
                        yield _Source(m.name, fn, data)
    elif _is_regular_file(path):
        yield _Source(path.name, path.name, path)


def _contents(s: _Source) -> bytes:
    if isinstance(s.data, bytes):
        return s.data
    with open(s.data, "rb") as fh:
        return fh.read()


def _parse_source(job: tuple[_Source, str | None, int]) -> tuple[str, str, list[StructureChain]]:
    s, sel, min_residues = job
    data = _contents(s)
    return s.key, _strip_struct_stem(s.name), parse_structure_bytes(data, s.name, chain_filter=sel, min_residues=min_residues)


def iter_structure_chains(source: str | Path, min_residues: int = 5, workers: int = 1) -> Iterator[StructureChain]:
    """Yield the chains of a file, folder or archive. workers > 1 parses in that many processes.

    Files of an archive come in archive order, others sorted by path. Chains from files that share a name in
    different folders are named with the folder in front.
    """
    path, sel = split_chain_selector(source)
    if not path.exists():
        raise FileNotFoundError(f"no such structure file or folder: {path}")
    seen: dict[str, str] = {}

    def named(parsed: Iterable[tuple[str, str, list[StructureChain]]]) -> Iterator[StructureChain]:
        for key, stem, chains in parsed:
            prefix = _prefix(seen, key, stem)
            if prefix:
                chains = [c._replace(name=prefix + c.name) for c in chains]
            yield from chains

    yield from named(_parsed(((s, sel, min_residues) for s in _sources(path)), workers))


def _prefix(seen: dict[str, str], key: str, stem: str) -> str:
    """What goes in front of the names of chains from a file whose name another file already took."""
    if seen.setdefault(stem, key) != key and "/" in key:
        return key.rsplit("/", 1)[0].replace("/", "_") + "_"
    return ""


def _parsed(jobs: Iterator[tuple[_Source, str | None, int]], workers: int) -> Iterator[tuple[str, str, list[StructureChain]]]:
    first = list(itertools.islice(jobs, 64))                   # a few files are not worth starting processes for
    if workers <= 1 or len(first) < 64:
        yield from map(_parse_source, itertools.chain(first, jobs))
        return
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(workers) as pool:
        # imap would read the whole archive ahead; a window keeps a bounded number of files in memory
        window = itertools.chain(first, jobs)
        while batch := list(itertools.islice(window, 256 * workers)):
            yield from pool.imap(_parse_source, batch, 16)


def _residue_table() -> bytes:
    """Residue names for the native reader: name, tab, code (255 for those skipped), newline."""
    rows = [(k, int(min(protein_to_aa_idx(v)[0], 20))) for k, v in THREE_TO_ONE.items()]
    rows += [(k, 255) for k in sorted(SOLVENT_COMP_IDS | NUCLEIC_COMP_IDS)]
    return b"".join(k.encode() + b"\t" + bytes([c]) + b"\n" for k, c in rows)


def _titled(name: str, title: str) -> str:
    return name + "\t" + " ".join(title.split()) if title != name else name


def _centred(c: StructureChain) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    # centred in double precision, so single precision loses nothing wherever the structure lies
    origin = np.round(c.xyz[:, 1].mean(0))
    return _titled(c.name, c.title), origin, (c.xyz - origin).astype(np.float32), c.aa


def _native_batch(read, batch: list[_Source], min_residues: int) -> list:
    """(stem, [(name, title, origin, xyz, aa)]) of each source, or None where the native reader declines."""
    blobs, kinds = [], []
    for s in batch:
        low = s.name.lower()
        cif = 2 if low.endswith((".cif", ".mmcif", ".cif.gz", ".mmcif.gz")) else 0
        if not isinstance(s.data, bytes) and not low.endswith(".gz"):
            blobs.append(os.fsencode(s.data))
            kinds.append(cif | 1)
            continue
        data = _contents(s)
        blobs.append(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data)
        kinds.append(cif)
    per, lens, origin, xyz, aa, text = read(blobs, kinds, min_residues)
    lines = iter(text.split("\n"))
    off = np.r_[0, np.cumsum(lens)].tolist()
    out, k = [], 0
    for s, count in zip(batch, per.tolist()):
        if count < 0:
            out.append(None)
            continue
        stem, title, got = _strip_struct_stem(s.name), next(lines), []
        base = stem if isinstance(s.data, str) else _strip_struct_stem(Path(s.name).name)
        for _ in range(count):
            cid = next(lines)
            name = f"{base}_{cid or 'A'}" if count > 1 else base
            got.append((name, title or name, origin[k].copy(), xyz[off[k]:off[k + 1]], aa[off[k]:off[k + 1]]))
            k += 1
        out.append((stem, got))
    return out


def iter_centred_chains(source: str | Path, read, min_residues: int = 5, workers: int = 1) -> Iterator[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """The chains of iter_structure_chains as (name with title, origin, centred float32 coordinates, aa).

    read(blobs, kinds, min_residues) parses a batch natively. Files it declines go through the parser above. If it
    declines most files of a batch, the rest is read there too, in parallel."""
    path, sel = split_chain_selector(source)
    if read is None or sel is not None or not path.exists():
        for c in iter_structure_chains(source, min_residues, workers):
            yield _centred(c)
        return
    seen: dict[str, str] = {}

    def plain(parsed):
        for key, stem, chains in parsed:
            prefix = _prefix(seen, key, stem)
            for c in chains:
                yield _centred(c._replace(name=prefix + c.name) if prefix else c)

    sources = _sources(path)
    while batch := list(itertools.islice(sources, 512)):
        parsed = _native_batch(read, batch, min_residues)
        rest = [(s, None, min_residues) for s, p in zip(batch, parsed) if p is None]
        if 2 * len(rest) > len(batch) and len(rest) >= 64:
            yield from plain(_parsed(((s, None, min_residues) for s in itertools.chain(batch, sources)), workers))
            return
        late = map(_parse_source, rest)
        for s, p in zip(batch, parsed):
            if p is None:
                yield from plain([next(late)])
                continue
            stem, got = p
            prefix = _prefix(seen, s.key, stem)
            for name, title, origin, xyz, aa in got:
                yield _titled(prefix + name, title), origin, xyz, aa
