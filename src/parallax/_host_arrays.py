"""Internal precompiled C++ array & Layer-2 MGF kernels (-fno-fast-math -ffp-contract=off).
Stock Numba modules remain the fallback when libparallax_arrays is unavailable."""
from __future__ import annotations
from ._device import backend, fetch as to_host, send as to_device
from pathlib import Path
import ctypes as C
import sys
import numpy as np
from . import tables as t, dp as d, evalue as e

_I, _L, _D, _P = C.c_int32, C.c_int64, C.c_double, C.c_void_p
ARRAYS_ABI_VERSION = 13
_EXT = ".dylib" if sys.platform == "darwin" else ".so"


def _load_arrays_cdll():
    from ._native_loader import _native_cache_dir
    cache_dir = _native_cache_dir(create=False)
    cands = (
        Path(__file__).parent / f"libparallax_arrays{_EXT}",
        Path(__file__).parent / "_native" / f"libparallax_arrays{_EXT}",
        cache_dir / f"libparallax_arrays{_EXT}",
    )
    for cand in cands:
        if not cand.exists():
            continue
        try:
            cand_lib = C.CDLL(str(cand))
        except OSError:
            continue
        abi_fn = getattr(cand_lib, "parallax_arrays_abi_version", None)
        if abi_fn is None:
            continue
        abi_fn.restype = _I
        if int(abi_fn()) >= ARRAYS_ABI_VERSION:
            return cand_lib
    raise AttributeError(f"no libparallax_arrays with ABI >= {ARRAYS_ABI_VERSION}")


try:
    lib = _load_arrays_cdll()
    for name, types in [
        ("two_strand", [_L] + [_P] * 4 + [_I] + [_P] * 4),
        ("comp_bias_batch", [_L] + [_P] * 5 + [_D, _P, _I, _D, _D, _L, _I, _I, _P]),
        ("tau_batch", [_L] + [_P] * 5 + [_I, _I, _P]),
        ("locus_sums", [_L, _L] + [_P] * 5),
        ("area_single", [_L, _P, _P, _D, _D, _I, _I, _P]),
        ("area_batch", [_L] + [_P] * 4 + [_D, _L, _D, _D, _I, _P]),
        ("survivors_v11", [_L] + [_P] * 14 + [_I, _I, _D, _D, _P, _P, _P]),
        ("set_rvq_conf_lut_cpp", [_P]),
        ("evo_mgf_two_sided_cpp", [_L, _L, _L, _I] + [_P] * 12 + [_I] + [_P] * 4 + [_D, _D, _I, _P]),
        ("joint_mgf_two_sided_cpp", [_L, _L, _L, _I] + [_P] * 9 + [_I] + [_P] * 6 + [_I, _P, _I] + [_P] * 5 + [_D, _D, _P, _D, _I, _P]),
        ("tau_3di_pairs_cpp", [_L, _L, _L] + [_P] * 10 + [_I, _P, _P, _P]),
        ("evo_mgf_prescreen_cpp", [_L, _L, _L, _I] + [_P] * 13 + [_I] + [_P] * 4 + [_I, _P]),
        ("joint_mgf_query_precomp_cpp", [_L, _I] + [_P] * 8 + [_I, _P, _I] + [_P] * 3 + [_D, _D, _P, _I] + [_P] * 5),
        ("joint_mgf_target_solve_cpp", [_L, _L, _I] + [_P] * 10 + [_I, _P, _I] + [_P] * 4 + [_D, _P, _D, _P, _P, _P]),
        ("target_seq_digests_u64_cpp", [_L, _P, _P, _P, _P]),
        ("henikoff_3di_profiles_batch_cpp", [_I] + [_P] * 15 + [_D, _D] + [_P] * 4),
    ]:
        f = getattr(lib, name)
        f.restype = None
        f.argtypes = types
except (OSError, AttributeError):
    lib = None


def ptr(x):
    return 0 if (x is None or len(x) == 0) else x.ctypes.data


def array(x, tp, n=None):
    return (
        isinstance(x, np.ndarray)
        and x.ndim == 1
        and x.dtype == np.dtype(tp)
        and x.flags.c_contiguous
        and x.flags.aligned
        and (n is None or len(x) == n)
    )


def bounded(a, n):
    return not len(a) or (int(a.min()) >= 0 and int(a.max()) < n)


def offsets_ok(a, limit=None):
    if not (array(a, "i8") and len(a) >= 1 and int(a[0]) >= 0):
        return False
    if limit is not None and int(a[-1]) > limit:
        return False
    return bool(np.all(a[1:] >= a[:-1]))


def dna_to_2strand_codons(dna_seq, genetic_code=1):
    if lib is None:
        return t.dna_to_2strand_codons(dna_seq, genetic_code)
    a = np.frombuffer(dna_seq.encode("ascii", errors="ignore"), dtype="u1")
    codons = t.get_codon_table(genetic_code)
    if len(a) < 3 or not array(codons, "u1") or len(codons) < 64:
        return t.dna_to_2strand_codons(dna_seq, genetic_code)
    out = tuple(np.empty(len(a) - 2, dtype="u1") for _ in range(4))
    lib.two_strand(len(a), ptr(a), ptr(t._BASE_MAP), ptr(t._COMP_BASE), ptr(codons), t.UNK_IDX, *map(ptr, out))
    return out


def _bias(o, a, s, m, step, target, q_prof=None):
    if (
        lib is None
        or not offsets_ok(o, len(a))
        or not array(a, "u1")
        or not array(s, "u1", len(a))
        or m.shape != (20, 20)
        or m.dtype != np.float32
        or not m.flags.c_contiguous
        or not m.flags.aligned
    ):
        if target:
            return d.compute_target_3di_bias_u8(o, a, s, m)
        return d.compute_3di_comp_bias_cpu(o, a, s, m, q_stride=step, q_3di_prof_flat=q_prof)
    pi0_f64, mu_glob, half_w = d.derive_3di_ka_equilibrium(m)
    has_prof = int(
        (not target)
        and (q_prof is not None)
        and isinstance(q_prof, np.ndarray)
        and q_prof.ndim == 2
        and q_prof.shape == (len(a), 20)
    )
    qp_c = np.ascontiguousarray(q_prof, dtype=np.int8) if has_prof else None
    out = np.zeros(len(a), dtype="u1" if target else "f4")
    lib.comp_bias_batch(
        len(o) - 1, ptr(o), ptr(a), ptr(s), ptr(m), ptr(pi0_f64), float(mu_glob),
        ptr(qp_c) if has_prof else 0, has_prof, 1.0 / float(t.PROF_3DI_SCALE),
        float(d._COMP_BIAS_PRIOR_MASS), half_w, step, int(target), ptr(out),
    )
    return out


def compute_3di_comp_bias_cpu(o, a, s, m, q_stride=3, q_3di_prof_flat=None):
    return _bias(o, a, s, m, 1 if q_stride == 1 else 3, False, q_prof=q_3di_prof_flat)


def compute_target_3di_bias_u8(o, a, s, m, *, device=None):
    if (str(device).startswith('cuda') and d._CUDA_LIB is not None
            and 1 < len(o) <= 2**31 and offsets_ok(o, len(a)) and len(a)
            and o[0] == 0 and o[-1] == len(a)
            and array(a, 'u1') and array(s, 'u1', len(a))
            and m.shape == (20, 20) and m.dtype == np.float32 and m.flags.c_contiguous):
        from ._stream import upload
        xp = backend(device)
        with xp.cuda.device(device):
            if not xp.cuda.is_current_stream_capturing():
                budget = d._get_cuda_l2_sm(xp.cuda.current_device())[0]
                _, mu, radius = d.derive_3di_ka_equilibrium(m)
                try:
                    args = tuple(upload(x, device, budget) for x in (o, a, s, m.reshape(-1)))
                    out = xp.empty(len(a), dtype=xp.uint8, device=device)
                    rc = d._CUDA_LIB.parallax_cuda_target_bias(
                        len(o)-1, *(x.data_ptr() for x in args), mu, d._COMP_BIAS_PRIOR_MASS,
                        radius, out.data_ptr(), xp.cuda.current_stream(device).cuda_stream)
                    if rc:
                        raise RuntimeError(f'CUDA target bias failed with error {rc}')
                    return to_host(out)
                except xp.cuda.OutOfMemoryError:
                    pass
    return _bias(o, a, s, m, 1, True, q_prof=None)


def compute_tau_batch_cpu(o, a, is_protein=False):
    if lib is None or not array(a, "u1") or not offsets_ok(o, len(a)):
        return e.compute_tau_batch_cpu(o, a, is_protein)
    out = np.empty(len(o) - 1, "f4")
    lib.tau_batch(len(out), ptr(o), ptr(a), 0, 0, 0, 1 if is_protein else 3, e._AA_CARDINALITY, ptr(out))
    return out


def compute_tau_pairs_cpu(q, u, l, o, a, is_protein=False):
    if (
        lib is None
        or not all(array(x, "i4", len(q)) for x in (q, u, l))
        or not array(a, "u1")
        or not offsets_ok(o, len(a))
        or not bounded(q, len(o) - 1)
        or (len(q) and (int(u.min()) < 0 or int(l.min()) < 0 or bool(np.any((o[q + 1] - o[q] - u) < l))))
    ):
        return e.compute_tau_pairs_cpu(q, u, l, o, a, is_protein)
    out = np.empty(len(q), "f4")
    lib.tau_batch(len(out), ptr(o), ptr(a), ptr(q), ptr(u), ptr(l), 1 if is_protein else 3, e._AA_CARDINALITY, ptr(out))
    return out


def locus_sums(starts, ids, weights, matrix):
    if (lib is None or not array(ids, 'i8') or not array(weights, 'f8', len(ids))
            or not offsets_ok(starts, len(ids)) or not bounded(ids, len(matrix))
            or matrix.ndim != 2 or matrix.dtype != np.float32
            or not matrix.flags.c_contiguous or not matrix.flags.aligned
            or not len(matrix) or not matrix.shape[1]):
        return None
    n, dim = len(starts)-1, matrix.shape[1]
    result = np.empty((n, dim), np.float64)
    lib.locus_sums(n, dim, ptr(starts), ptr(ids), ptr(weights), ptr(matrix), ptr(result))
    return result


def edge_corrected_area_batch_single(q, target, k, h, protein, *, parallel=True):
    if lib is None or not array(q, 'f8') or not array(target, 'f8', len(q)):
        return e.edge_corrected_area_batch_single(q, target, k, h, protein)
    out = np.empty(len(q), dtype=np.float64)
    lib.area_single(len(q), ptr(q), ptr(target), float(k), float(h), int(protein), int(parallel), ptr(out))
    return out


def compute_pair_areas_batch_numba(q, t_idx, l, o, total, n, k, h, is_protein=False):
    if (
        lib is None
        or not array(q, "i4")
        or not array(t_idx, "i4", len(q))
        or not array(l, "i4")
        or not offsets_ok(o)
        or not bounded(t_idx, len(o) - 1)
        or not bounded(q, len(l) * (1 if is_protein else 2))
    ):
        return e.compute_pair_areas_batch_numba(q, t_idx, l, o, total, n, k, h, is_protein)
    out = np.empty(len(q), "f8")
    lib.area_batch(len(out), ptr(q), ptr(t_idx), ptr(l), ptr(o), float(total), int(n), float(k), float(h), int(is_protein), ptr(out))
    return out


def score_survivors_batch_numba(nom, q, t_idx, w, o, fe, fj, re, rj, tau, y, y3, ae, aj, *args):
    # v0.11.0 signature: 10 cal floats, use_joint, is_protein, optional m_eff (default 2.0)
    cal = np.asarray(args[:10], dtype="f8")
    joint, protein = bool(args[10]), bool(args[11])
    m_eff = float(args[12]) if len(args) > 12 else 2.0
    if (
        lib is None
        or not array(nom, "i8")
        or not array(t_idx, "i4")
        or not array(w, "i4", len(t_idx))
        or not offsets_ok(o)
        or not bounded(nom, len(t_idx))
        or not bounded(t_idx, len(o) - 1)
        or not all(array(a, "f4", len(t_idx)) for a in (fe, fj, tau))
        or not all(array(a, "f4", len(nom)) for a in (re, rj, y, y3))
        or not all(array(a, "f8", len(t_idx)) for a in (ae, aj))
        or cal[3] <= 0.0
        or (joint and cal[8] <= 0.0)
    ):
        return e.score_survivors_batch_numba(nom, q, t_idx, w, o, fe, fj, re, rj, tau, y, y3, ae, aj, *args)
    out = tuple(np.empty(len(nom), dtype=dtype) for dtype in ("f8", "f4", "u1"))
    buf = (nom, t_idx, w, o, fe, fj, re, rj, tau, y, y3, ae, aj, cal)
    lib.survivors_v11(len(nom), *map(ptr, buf), int(joint), int(protein), m_eff, float(e._EXP_UNDERFLOW), *map(ptr, out))
    return out


_SELECT_ROWS = getattr(lib, "parallax_select_rows", None) if lib is not None else None
if _SELECT_ROWS is not None:
    _SELECT_ROWS.argtypes = [_L] * 5 + [_P] * 5
    _SELECT_ROWS.restype = _I
_STRICT_LABEL_ORDER = getattr(lib, "parallax_strict_label_order", None) if lib is not None else None
if _STRICT_LABEL_ORDER is not None:
    _STRICT_LABEL_ORDER.argtypes = [_L, _L, C.c_char_p, _P, _P]
    _STRICT_LABEL_ORDER.restype = _I


class NameColumn:
    """UTF-8 tape shared by tie comparison, profile construction and output."""
    def __init__(self, tape, offsets):
        self.tape, self.offsets = tape, offsets
        self.offsets.flags.writeable = False

    @classmethod
    def read(cls, path):
        # The text stream translates CRLF/CR and validates the file encoding
        # before we publish any index, exactly as in a line-by-line read.
        with path.open() as file:
            text = file.read()
        if text.isascii() and text.endswith('\n'):
            buf = text.encode('ascii')
            raw = np.frombuffer(buf, dtype=np.uint8)
            ends = np.flatnonzero(raw == 10).astype(np.int64, copy=False)
            # An internal identifier may contain spaces or control characters.
            # A byte above ASCII space at both ends proves strip() is a no-op.
            if (len(ends) and ends[0] and raw[0] > 32 and (raw[ends[:-1]+1] > 32).all()
                    and (raw[ends-1] > 32).all()):
                off = np.empty(len(ends)+1, dtype=np.int64)
                off[0] = 0
                off[1:] = ends - np.arange(len(ends), dtype=np.int64)
                return cls(buf.replace(b'\n', b''), off)
        return [s for line in text.split('\n') if (s := line.strip())]

    def slice_rows(self, start: int, stop: int) -> "NameColumn":
        b0 = int(self.offsets[start])
        b1 = int(self.offsets[stop])
        return NameColumn(self.tape[b0:b1], self.offsets[start:stop + 1] - b0)

    def __len__(self):
        return len(self.offsets)-1

    def __getitem__(self, row):
        if isinstance(row, slice):
            return [self[i] for i in range(*row.indices(len(self)))]
        i = row.__index__()
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        return self.tape[self.offsets[i]:self.offsets[i+1]].decode()

    def increasing(self, tied):
        if _STRICT_LABEL_ORDER is None or len(tied) != len(self) - 1:
            return False
        linked = np.ascontiguousarray(tied, np.uint8)
        return bool(_STRICT_LABEL_ORDER(len(self), len(self.tape), self.tape, self.offsets.ctypes.data, linked.ctypes.data))


def target_names(block):
    """Internal read-only access. Do not materialize a public name list."""
    return block._name_data if hasattr(block, '_name_data') else block.names


def target_titles(block):
    """Internal read-only access to persisted target titles, falling back to names."""
    td = getattr(block, '_title_data', None)
    if td is not None:
        return td
    tl = getattr(block, 'titles', None)
    if tl is not None:
        return tl
    return target_names(block)


_TNAMES_BYTES_CACHE: list[tuple[list[str], bytes, np.ndarray]] = []


def _encode_names_cached(nl: list[str], cache_it: bool = False) -> tuple[bytes, np.ndarray]:
    if isinstance(nl, NameColumn):
        return nl.tape, nl.offsets
    if cache_it:
        for obj, buf_c, off_c in _TNAMES_BYTES_CACHE:
            if obj is nl and len(off_c) == len(nl) + 1:
                return buf_c, off_c
    enc = [s.encode("utf-8") for s in nl]
    buf = b"".join(enc)
    off = np.zeros(len(enc) + 1, dtype=np.int64)
    if enc:
        np.cumsum([len(s) for s in enc], out=off[1:])
    if cache_it:
        if len(_TNAMES_BYTES_CACHE) >= 8:
            _TNAMES_BYTES_CACHE.pop(0)
        _TNAMES_BYTES_CACHE.append((nl, buf, off))
    return buf, off


def write_blastp_def12_tsv_fast(
    out_path: str, append_mode: bool,
    q_idx: np.ndarray, b_idx: np.ndarray | None, t_idx: np.ndarray,
    tb9: np.ndarray, ev_arr: np.ndarray, bits_arr: np.ndarray,
    q_names: list[str], all_t_names: tuple[list[str], ...],
) -> bool:
    if lib is None or not hasattr(lib, "write_blastp_def12_tsv"):
        return False
    fn = lib.write_blastp_def12_tsv
    if fn.argtypes is None:
        fn.argtypes = [
            C.c_char_p, C.c_int32, C.c_int64,
            C.c_void_p, C.c_void_p, C.c_void_p,
            C.c_void_p, C.c_void_p, C.c_void_p,
            C.c_char_p, C.c_void_p,
            C.c_char_p, C.c_void_p, C.c_void_p,
        ]
        fn.restype = C.c_int32
    q_buf, q_off = _encode_names_cached(q_names, cache_it=False)
    blk_base = np.zeros(len(all_t_names), dtype=np.int64)
    if len(all_t_names) == 1:
        t_buf, t_off = _encode_names_cached(all_t_names[0], cache_it=True)
    else:
        # The writer only needs identifiers referenced by this chunk. Do not
        # re-encode and join the entire database for every query batch.
        ends = np.cumsum([len(nl) for nl in all_t_names], dtype=np.int64)
        blk_base[1:] = ends[:-1]
        ids = np.asarray(t_idx, dtype=np.int64)
        if b_idx is not None:
            ids = ids + blk_base[b_idx]
        unique, t_idx = np.unique(ids, return_inverse=True)
        if len(unique) > np.iinfo(np.int32).max:
            return False
        block = np.searchsorted(ends, unique, side="right")
        local = unique - blk_base[block]
        names = [all_t_names[b][t] for b, t in zip(block.tolist(), local.tolist())]
        t_buf, t_off = _encode_names_cached(names)
        b_idx = None
    q_i = np.ascontiguousarray(q_idx, dtype=np.int32)
    b_i = np.ascontiguousarray(b_idx, dtype=np.int32) if b_idx is not None else None
    t_i = np.ascontiguousarray(t_idx, dtype=np.int32)
    tb_c = np.ascontiguousarray(tb9, dtype=np.int32)
    ev_c = np.ascontiguousarray(ev_arr, dtype=np.float64)
    bs_c = np.ascontiguousarray(bits_arr, dtype=np.float64)
    rc = int(fn(
        out_path.encode("utf-8"), 1 if append_mode else 0, int(len(q_i)),
        q_i.ctypes.data, b_i.ctypes.data if b_i is not None else 0, t_i.ctypes.data,
        tb_c.ctypes.data, ev_c.ctypes.data, bs_c.ctypes.data,
        q_buf, q_off.ctypes.data, t_buf, t_off.ctypes.data, blk_base.ctypes.data,
    ))
    if rc == -2:
        raise OSError('Could not finish writing tabular output')
    return rc == 0


def rank_hits_topk_fast(
    pass_i: np.ndarray, nom_idx: np.ndarray, pair_q: np.ndarray, group_shift: int,
    ev_arr: np.ndarray, bits_arr: np.ndarray, max_k: int,
) -> np.ndarray | None:
    if lib is None or not hasattr(lib, "rank_hits_topk_cpp") or len(pass_i) < 16384:
        return None
    fn = lib.rank_hits_topk_cpp
    if fn.argtypes is None:
        fn.argtypes = [
            C.c_int64, C.c_int32, C.c_int32,
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_int32,
            C.c_void_p, C.c_void_p, C.c_void_p,
        ]
        fn.restype = C.c_int64
    pi_c = np.ascontiguousarray(pass_i, dtype=np.int64)
    ni_c = np.ascontiguousarray(nom_idx, dtype=np.int64)
    pq_c = np.ascontiguousarray(pair_q, dtype=np.int32)
    ev_c = np.ascontiguousarray(ev_arr, dtype=np.float64)
    bs_c = np.ascontiguousarray(bits_arr, dtype=np.float64)
    n_groups = int(pq_c[ni_c[pi_c]].max() >> group_shift) + 1
    out = np.empty(len(pi_c), dtype=np.int64)
    n_out = int(fn(
        int(len(pi_c)), n_groups, int(max_k),
        pi_c.ctypes.data, ni_c.ctypes.data, pq_c.ctypes.data, int(group_shift),
        ev_c.ctypes.data, bs_c.ctypes.data, out.ctypes.data,
    ))
    return out[:n_out]


def fast_unique_int32_inverse(arr: np.ndarray, max_val_hint: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """O(P + V) sorted unique + int64 inverse for non-negative int32 arrays (100% identical to np.unique)."""
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64)
    if lib is not None and hasattr(lib, "unique_int32_inverse_cpp") and n >= 32768:
        a = np.ascontiguousarray(arr, dtype=np.int32)
        if max_val_hint is None:
            mn = int(a.min())
            mx = int(a.max()) + 1
        else:
            mn = 0
            mx = int(max_val_hint)
            if mx <= 0 or int(a.min()) < 0 or int(a.max()) >= mx:
                mn = -1
        if mn >= 0 and mx <= 4_000_000:
            fn = lib.unique_int32_inverse_cpp
            if fn.argtypes is None:
                fn.argtypes = [C.c_int64, C.c_int32, C.c_void_p, C.c_void_p, C.c_void_p]
                fn.restype = C.c_int64
            out_u = np.empty(min(n, mx), dtype=np.int32)
            out_inv = np.empty(n, dtype=np.int64)
            nu = int(fn(int(n), int(mx), a.ctypes.data, out_u.ctypes.data, out_inv.ctypes.data))
            return out_u[:nu].copy(), out_inv
    u, inv = np.unique(arr, return_inverse=True)
    return u.astype(np.int32, copy=False), inv.astype(np.int64, copy=False)


def target_seq_digests_u64(t_offsets: np.ndarray, t_aa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute order-independent 128-bit (h0, h1) uint64 content digests for all sequences in OpenMP C++."""
    off = np.ascontiguousarray(t_offsets, dtype=np.int64)
    aa = np.ascontiguousarray(t_aa, dtype=np.uint8)
    n = max(0, len(off) - 1)
    h0 = np.empty(n, dtype=np.uint64)
    h1 = np.empty(n, dtype=np.uint64)
    if n == 0:
        return h0, h1
    if lib is not None and hasattr(lib, "target_seq_digests_u64_cpp"):
        lib.target_seq_digests_u64_cpp(n, ptr(off), ptr(aa), ptr(h0), ptr(h1))
        return h0, h1
    import hashlib
    for i in range(n):
        dig = hashlib.blake2b(memoryview(aa[int(off[i]):int(off[i + 1])]), digest_size=16).digest()
        h0[i] = int.from_bytes(dig[:8], "little")
        h1[i] = int.from_bytes(dig[8:16], "little")
    return h0, h1


def henikoff_3di_profiles_batch_fast(
    job_q_base: np.ndarray, job_q_len: np.ndarray, job_out_base: np.ndarray,
    job_seed_off: np.ndarray, seed_col_off: np.ndarray,
    col_qp: np.ndarray, col_ta: np.ndarray, col_ts: np.ndarray, col_cp: np.ndarray, col_tc: np.ndarray,
    q_aa: np.ndarray, q_3di: np.ndarray, q_prof: np.ndarray, q_conf: np.ndarray,
    exp_beta_m3di: np.ndarray, beta: float, prof_scale: float,
    out_3di: np.ndarray, out_prof: np.ndarray, out_conf: np.ndarray,
    out_upd_mask: np.ndarray | None = None,
) -> bool:
    """OpenMP C++ batch True-Henikoff (1994) + beta=LAM_REF_JOINT 3Di profile builder. Returns True if C++ ran."""
    if lib is None or not hasattr(lib, "henikoff_3di_profiles_batch_cpp"):
        return False
    n_jobs = int(len(job_q_base))
    if n_jobs == 0:
        return True
    jb = np.ascontiguousarray(job_q_base, dtype=np.int64)
    jl = np.ascontiguousarray(job_q_len, dtype=np.int32)
    jo = np.ascontiguousarray(job_out_base, dtype=np.int64)
    jso = np.ascontiguousarray(job_seed_off, dtype=np.int32)
    sco = np.ascontiguousarray(seed_col_off, dtype=np.int64)
    cqp = np.ascontiguousarray(col_qp, dtype=np.int32)
    cta = np.ascontiguousarray(col_ta, dtype=np.uint8)
    cts = np.ascontiguousarray(col_ts, dtype=np.uint8)
    ccp = np.ascontiguousarray(col_cp, dtype=np.float32)
    ctc = np.ascontiguousarray(col_tc, dtype=np.float32)
    qa = np.ascontiguousarray(q_aa, dtype=np.uint8)
    q3 = np.ascontiguousarray(q_3di, dtype=np.uint8)
    qp = np.ascontiguousarray(q_prof, dtype=np.int8)
    qc = np.ascontiguousarray(q_conf, dtype=np.float32)
    em = np.ascontiguousarray(exp_beta_m3di, dtype=np.float64)
    um_ptr = ptr(out_upd_mask) if out_upd_mask is not None else 0
    lib.henikoff_3di_profiles_batch_cpp(
        n_jobs,
        ptr(jb), ptr(jl), ptr(jo), ptr(jso), ptr(sco),
        ptr(cqp), ptr(cta), ptr(cts), ptr(ccp), ptr(ctc),
        ptr(qa), ptr(q3), ptr(qp), ptr(qc),
        ptr(em), float(beta), float(prof_scale),
        ptr(out_3di), ptr(out_prof), ptr(out_conf), um_ptr,
    )
    return True


def merge_profile_hits_fast(first, previous, refined, active, profile, digests, rounds, cutoff, k, final_names=None):
    """Reduce sorted hit columns by query without materializing a pooled traceback matrix."""
    fn = getattr(lib, "merge_profile_hits", None)
    if fn is None or not array(active, 'i4') or k <= 0:
        return None
    nq, na = len(active), len(profile["refined_q"])
    if nq >= 2**31 or len(digests) >= 2**31 or not np.array_equal(active[active >= 0], np.arange(na)):
        return None
    # The native table is a plain array of eight pointers per source, including
    # prefix starts. Hold each of its NumPy owners until the native call returns.
    def starts(sizes):
        out = np.zeros(len(sizes)+1, dtype=np.int64)
        np.cumsum(sizes, dtype=np.int64, out=out[1:])
        return out

    width = first[5].shape[1]
    if width not in (4, 9):
        return None

    def allocate(n):
        return tuple(np.empty((n, width) if i == 5 else n, dtype=dt)
                     for i, dt in enumerate(('i4', 'i4', 'i4', 'f8', 'f4', 'i4', 'i4')))

    def group(h, n):
        if h is None:
            h = allocate(0)
        q, b, t, ev, bits, tb, length = h[:7]
        if not (all(array(a, 'i4', len(q)) for a in (q,b,t,length)) and array(ev,'f8',len(q))
                and array(bits,'f4',len(q)) and tb.shape == (len(q),width) and tb.dtype == np.int32
                and tb.flags.c_contiguous and tb.flags.aligned and bounded(q, n)
                and not np.any(q[1:] < q[:-1]) and np.all(np.isfinite(ev)) and np.all(np.isfinite(bits))):
            return None
        return (np.searchsorted(q, np.arange(n+1, dtype=np.int32)).astype(np.int64), *h[:7])

    old = group(first, nq)
    prev = old if previous[0] is first[0] else group(previous, nq)
    new = group(refined, na)
    if old is None or prev is None or new is None:
        return None
    sizes = np.diff(prev[0]); use = active >= 0
    sizes[use] = np.diff(old[0])[use] + np.diff(new[0])
    off = starts(np.minimum(sizes, k))
    out = allocate(int(off[-1]))
    sources = (_P * 24)(*map(ptr, (*prev, *old, *new)))
    dest = (_P * 8)(*map(ptr, (off, *out)))
    target_off = starts([len(d[0]) for d in digests])
    if not all(array(v, 'u8', len(d[0])) for d in digests for v in d):
        return None
    h0, h1 = digests[0] if len(digests) == 1 else (np.concatenate(c) for c in zip(*digests))
    loci = profile['loci_by_ai']
    seed_off, hashes, loc_off, bounds, floors = loci.native(profile['self_dig_by_ai'])
    if not (array(seed_off, 'i8', na+1) and offsets_ok(seed_off, len(hashes))
            and hashes.shape == (len(hashes), 2) and hashes.dtype == np.uint64
            and hashes.flags.c_contiguous and hashes.flags.aligned
            and array(loc_off, 'i8', na+1) and offsets_ok(loc_off, len(floors))
            and np.all(np.diff(loc_off)>0) and array(floors, 'f8')
            and bounds.shape == (len(floors), 2) and bounds.dtype == np.int32
            and bounds.flags.c_contiguous and bounds.flags.aligned):
        return None
    args = (active, target_off, h0, h1, seed_off, hashes, loc_off, bounds, floors)
    if final_names is not None:
        if len(digests) != 1 or len(final_names) != len(h0):
            return None
        buf, index = _encode_names_cached(final_names, cache_it=True)
    else:
        buf = index = None
    fn.argtypes = [_I, _I, _I, _D, _D] + [_P]*11 + [C.c_char_p, _P]
    fn.restype = _L
    n_out = fn(nq, len(digests), width, rounds, cutoff, *map(ptr, args), sources, dest,
               buf, ptr(index) if index is not None else 0)
    return tuple(a[:n_out] for a in out) if n_out >= 0 else None


def gather_aligned_columns_fast(target, offsets, aa, states, lut, source, dest, q, t):
    """Gather ragged traceback slots; `source` need not be monotone."""
    fn = getattr(lib, 'gather_aligned_columns', None)
    n = len(target)
    if (fn is None or not array(target, 'i4') or not offsets_ok(offsets, len(aa))
            or not array(aa, 'u1') or not array(states, 'u1', len(aa)) or not array(lut, 'f4', 8)
            or not array(q, 'i4') or not array(t, 'i4', len(q)) or not array(source, 'i8', n+1)
            or not array(dest, 'i8', n+1) or not offsets_ok(dest) or dest[0] != 0):
        return None
    out = tuple(np.empty(int(dest[-1]), dtype=dt) for dt in ('i4', 'u1', 'u1', 'f4'))
    fn.argtypes = [_L] * 3 + [_P] * 13
    fn.restype = _I
    if fn(n, len(offsets)-1, len(q), *map(ptr, (offsets, aa, states, lut, target, source, dest, q, t, *out))):
        raise ValueError('Invalid aligned column span or target position')
    return out


def partition_bounds(q, bound, nq, k):
    """Stable query-local upper-bound partition for reverse scoring."""
    fn = getattr(lib, 'partition_bounds', None)
    if (fn is not None and 0 < nq < 2**31-1 and 0 < k < 2**63
            and array(q, 'i4') and array(bound, 'f8', len(q))):
        order = np.empty(len(q), dtype=np.int64)
        fn.argtypes = [_L, _I, _L, _P, _P, _P]
        fn.restype = _L
        split = fn(len(q), nq, k, ptr(q), ptr(bound), ptr(order))
        if split == len(q):
            return None
        if split >= 0:
            return order[:split], order[split:]
    counts = np.bincount(q, minlength=nq)
    if len(q) == 0 or int(counts.max()) <= k:
        return None
    order = np.lexsort((bound, q))
    starts = np.cumsum(counts, dtype=np.int64) - counts
    first = np.arange(len(q)) - starts[q[order]] < k
    return order[first], order[~first]

def merge_translated_hits_fast(first, previous, refined, qi, profile, digests, rounds, cutoff, k, hsps):
    from ._compact import Chains
    fn = getattr(lib, 'merge_translated_hits', None)
    tables = previous, first, refined
    if fn is None or not all(isinstance(t, Chains) for t in tables):
        return None
    nq, na, nt = len(first), len(qi), len(target_names(first.block))
    if not (0 < nq < 2**31 and 0 < nt < 2**31 and 0 < hsps and 0 < k and hsps*k < 2**63):
        return None
    if (len(previous) != nq or len(refined) != na or len(profile['loci_by_ai']) != na
            or len(profile['self_digs_by_ai']) != na or not na or not bounded(np.asarray(qi), nq)
            or len(set(qi)) != na or not all(array(h, 'u8', nt) for h in digests)):
        return None
    def matrix(x, dtype, width, n):
        return x.dtype == np.dtype(dtype) and x.shape == (n, width) and x.flags.c_contiguous and x.flags.aligned
    for h in tables:
        n = len(h.rows)
        if (h.block is not first.block or not offsets_ok(h.starts, n) or len(h.starts) != len(h)+1
                or not matrix(h.rows, 'i4', 15, n) or not matrix(h.scores, 'f8', 2, n)
                or not np.all(np.isfinite(h.scores))):
            return None
    active = np.full(nq, -1, dtype=np.int32)
    active[qi] = np.arange(na, dtype=np.int32)
    lengths = np.ascontiguousarray(first.lengths, dtype=np.int64)
    if not array(lengths, 'i8', nq) or not bounded(lengths, 2**32):
        return None
    loc_off = [0]; seed_off = [0]; seeds = []; bounds = []; floor = []
    for loci, own in zip(profile['loci_by_ai'], profile['self_digs_by_ai']):
        for locus in loci:
            bounds.append((locus['strand'], locus['s_lo'], locus['s_hi']))
            floor.append(locus['guarantor_floor'])
            seeds.extend(own); seeds.extend(locus['seed_digests'])
            seed_off.append(len(seeds))
        loc_off.append(len(bounds))
    b = np.asarray(bounds, dtype=np.int64)
    d = np.asarray(seeds, dtype=np.uint64)
    if b.shape != (len(bounds), 3) or (seeds and d.shape != (len(seeds), 2)):
        return None
    names, names_off = _encode_names_cached(target_names(first.block), cache_it=True)
    sizes = np.diff(previous.starts)
    sizes[qi] = np.minimum(k*hsps, np.diff(first.starts)[qi] + np.diff(refined.starts))
    cap = np.zeros(nq+1, dtype=np.int64); np.cumsum(sizes, out=cap[1:])
    starts = np.empty_like(cap)
    rows = np.empty((cap[-1], 15), dtype=np.int32)
    scores = np.empty((cap[-1], 2), dtype=np.float64)
    args = (active, lengths, np.asarray(loc_off, dtype=np.int64), b, np.asarray(floor, dtype=np.float64),
            np.asarray(seed_off, dtype=np.int64), d, *digests)
    inputs = (_P * 9)(*(ptr(x) for h in tables for x in (h.starts,h.rows,h.scores)))
    fn.argtypes = [_I, _I, _L, _L, _D, _D] + [_P]*9 + [C.c_char_p] + [_P]*6
    fn.restype = _L
    n = fn(nq, nt, k, hsps, rounds, cutoff, *map(ptr, args), names, ptr(names_off), inputs,
           ptr(cap), ptr(starts), ptr(rows), ptr(scores))
    if n < 0:
        return None
    return Chains(first.block, first.names, lengths, starts, rows[:n], scores[:n])

# The extensions are optional. Bind once before the library is used by any
# query worker; an earlier library falls back to the same Python ordering.
for _name, _signature, _returns in (
    ('parallax_three_paths', [_L, _D, _P, _P, _P], _D),
    ('parallax_add_vectors', [_L, _L] + [_P]*5, None),
    ('parallax_rank_named_hits', [_L, _I, _I, _L] + [_P]*7, _L),
    ('parallax_seed_rows', [_I, _I, _I, _D] + [_P]*10, None),
    ('parallax_merge_lists', [_L, _I, _I, _I, _I, _L, _P, _P, _P, _L, _P, _P, _P, _P], _I),
):
    _method = getattr(lib, _name, None)
    if _method is not None:
        _method.argtypes = _signature
        _method.restype = _returns


class _LabelView(C.Structure):
    _fields_ = [('letters', C.c_char_p), ('offsets', _P), ('count', _L), ('h0', _P), ('h1', _P)]


def _label_views(names, digests=None):
    if not 0 < len(names) < 2**31 or (digests is not None and len(digests) != len(names)):
        return None
    views = (_LabelView * len(names))()
    views.owners = []
    for bi, column in enumerate(names):
        nt = len(column)
        if digests is not None:
            d = digests[bi]
            if len(d) != 2 or not all(array(v, 'u8', nt) for v in d):
                return None
            h0, h1 = d
        else:
            h0 = h1 = None
        try:
            text, offsets = _encode_names_cached(column)
        except (UnicodeError, AttributeError):
            return None
        if not isinstance(text, bytes) or not offsets_ok(offsets, len(text)) or len(offsets) != nt+1:
            return None
        views.owners.append((text, offsets, h0, h1))
        views[bi] = _LabelView(text, ptr(offsets), nt, ptr(h0), ptr(h1))
    return views


def rank_named_hits(q, block, target, ev, bits, names, nq, k):
    """Return row indices ordered by (query, E, -bits, name, original row)."""
    fn = getattr(lib, 'parallax_rank_named_hits', None)
    if (fn is None or not (0 < nq < 2**31 and 0 < k < 2**63)
            or not all(array(a, 'i4', len(q)) for a in (q, block, target))
            or not array(ev, 'f8', len(q)) or not array(bits, 'f4', len(q))):
        return None
    index = np.empty(len(q), np.int64)
    if not len(q):
        return index
    views = _label_views(names)
    if views is None:
        return None
    n = fn(len(q), nq, len(names), k, *map(ptr, (q,block,target,ev,bits)), views, ptr(index))
    return index[:n] if n >= 0 else None


def profile_seed_rows(q, target, ev, bits, h, query_digest, cap, inclusion, names, block=None):
    """Exact profile row identities; -1 counts retry the decimal ordering in Python."""
    fn = getattr(lib, 'parallax_seed_rows', None)
    nq = len(query_digest[0])
    if (fn is None or not (0 < nq < 2**31 and 0 < cap < 2**31)
            or not array(q, 'i4') or not bounded(q, nq) or np.any(q[1:] < q[:-1])
            or not array(target, 'i4', len(q)) or not array(ev, 'f8', len(q)) or not array(bits, 'f4', len(q))
            or not np.all(np.isfinite(bits)) or not np.all(np.isfinite(ev))
            or len(query_digest) != 2 or not all(array(a, 'u8', nq) for a in query_digest)):
        return None
    if block is None:
        names, h = (names,), (h,)
    elif not array(block, 'i4', len(q)):
        return None
    views = _label_views(names, h)
    if views is None:
        return None
    starts = np.searchsorted(q, np.arange(nq+1, dtype=np.int32)).astype(np.int64)
    rows = np.empty((nq, cap), dtype=np.int64)
    counts = np.empty(nq, dtype=np.int32)
    fn(nq, len(names), cap, inclusion, *map(ptr, (starts, target, ev, bits, *query_digest)),
       views, ptr(block), ptr(rows), ptr(counts))
    return rows, counts


class _RowColumns(C.Structure):
    _fields_ = [(key, _P) for key in ('block','target','value','hi','lo')]


def prototype_union(ids, scores, source, scale, origin, loci, digests):
    """Collapse compact prototype hits without expanding shared or absent rows."""
    fn = getattr(lib, 'parallax_prototype_union', None)
    if fn is None:
        return None
    hi, lo = digests
    if not (loci > 0 and array(source, 'i8') and len(source) % loci == 0
            and array(scale, 'f4', len(source)) and array(hi, 'u8')
            and array(lo, 'u8', len(hi)) and ids.ndim == 2 and scores.shape == ids.shape
            and ids.dtype == np.int32 and scores.dtype == np.float32
            and all(a.flags.c_contiguous and a.flags.aligned for a in (ids, scores))):
        return None
    rows, k = ids.shape
    slots = len(source) // loci
    if not (len(hi) > 0 and 0 < k <= k * slots < 2**31):
        return None
    out = np.empty((loci, k), np.int32), np.empty((loci, k), np.float32)
    fn.argtypes = [_L, _L, _I, _L, _L, C.c_float] + [_P] * 8
    fn.restype = _I
    ok = fn(loci, slots, k, rows, len(hi), float(origin),
            *map(ptr, (ids, scores, source, scale, hi, lo, *out)))
    return out if ok else None


def merge_lists(prev, block, ids, values, k, offsets, digests):
    """Merge complete, possibly strided lists; None leaves the caller's inputs intact."""
    fn = getattr(lib, 'parallax_merge_lists', None)
    if fn is None:
        return None
    height, width = ids.shape
    prior = prev[0].shape[1] if prev else 0
    if not (0 < height and 0 < width and 0 < k <= prior+width < 2**31
            and 0 <= block < 2**31 and ids.shape == values.shape):
        return None
    types = ['i4','i4','f4']
    h0 = h1 = None
    targets = -1
    if digests is not None:
        h0, h1 = digests[block]
        targets = len(h0)
        if not (array(h0, 'u8') and array(h1, 'u8', targets)):
            return None
        types += ['u8','u8']
        offsets = None
    if offsets is not None and (not array(offsets, 'i8') or block >= len(offsets)):
        return None
    if prev and (len(prev) != len(types) or not all(
            a.shape == (height,prior) and a.flags.c_contiguous and a.flags.aligned and a.dtype == dt
            for a, dt in zip(prev, types))):
        return None
    ids = np.require(ids, np.int32, ('C', 'A'))
    values = np.require(values, np.float32, ('C', 'A'))
    new = tuple(np.empty((height,k), dt) for dt in types)
    old_c, new_c = _RowColumns(*map(ptr,prev)), _RowColumns(*map(ptr,new))
    ok = fn(height, prior, width, k, block, targets, ptr(ids), ptr(values), ptr(offsets),
            0 if offsets is None else len(offsets), ptr(h0), ptr(h1), C.byref(old_c), C.byref(new_c))
    return new if ok else None

def gather_aligned_dual_columns_fast(target, offsets, aa, states, lut, vq, pq4, source, dest, q, t):
    """Gather ragged traceback slots including optional 256-VQ posterior-3Di & 4x256 PQ4 token codes."""
    fn = getattr(lib, 'gather_aligned_dual_columns', None)
    n = len(target)
    has_tok = (vq is not None and pq4 is not None and len(vq) == len(aa) and len(pq4) == len(aa))
    pq4_i4 = pq4.view(np.int32) if (has_tok and isinstance(pq4, np.ndarray) and pq4.dtype == np.uint32) else pq4
    if (fn is None or not array(target, 'i4') or not offsets_ok(offsets, len(aa))
            or not array(aa, 'u1') or not array(states, 'u1', len(aa)) or not array(lut, 'f4', 8)
            or (has_tok and (not array(vq, 'u1', len(aa)) or not array(pq4_i4, 'i4', len(aa))))
            or not array(q, 'i4') or not array(t, 'i4', len(q)) or not array(source, 'i8', n + 1)
            or not array(dest, 'i8', n + 1) or not offsets_ok(dest) or dest[0] != 0):
        return None
    out = tuple(np.empty(int(dest[-1]), dtype=dt) for dt in ('i4', 'u1', 'u1', 'f4', 'u1', 'i4', 'u1'))
    fn.argtypes = [_L] * 3 + [_P] * 18
    fn.restype = _I
    vq_p = ptr(vq) if has_tok else 0
    pq_p = ptr(pq4_i4) if has_tok else 0
    if fn(n, len(offsets) - 1, len(q), ptr(offsets), ptr(aa), ptr(states), ptr(lut), vq_p, pq_p,
          ptr(target), ptr(source), ptr(dest), ptr(q), ptr(t), *map(ptr, out)):
        raise ValueError('Invalid aligned dual column span or target position')
    return out


def henikoff_dual_profiles_batch_fast(
    job_q_base: np.ndarray, job_q_len: np.ndarray, job_out_base: np.ndarray,
    job_seed_off: np.ndarray, seed_col_off: np.ndarray,
    col_qp: np.ndarray, col_ta: np.ndarray, col_ts: np.ndarray, col_cp: np.ndarray, col_tc: np.ndarray,
    col_vq: np.ndarray | None, col_pq4: np.ndarray | None, col_hts: np.ndarray | None,
    q_aa: np.ndarray, q_3di: np.ndarray, q_prof: np.ndarray, q_conf: np.ndarray,
    exp_beta_m3di: np.ndarray, beta: float, prof_scale: float,
    out_3di: np.ndarray, out_prof: np.ndarray, out_conf: np.ndarray,
    out_upd_mask: np.ndarray | None = None,
    *,
    q_z: np.ndarray | None = None,
    q_tok_enc: np.ndarray | None = None,
    rep_mask: np.ndarray | None = None,
    c256_f32: np.ndarray | None = None,
    pq_cb_f32: np.ndarray | None = None,
    mu_conf_rev: float = 0.454634,
    c_cal_val: float = 0.72,
    out_z: np.ndarray | None = None,
    out_tok_conf: np.ndarray | None = None,
    out_tok_enc: np.ndarray | None = None,
) -> bool:
    """OpenMP C++ batch Dual-Scale KA-Root (256-VQ soft-c256 3Di + 64-D vMF spherical resultant) profile builder."""
    fn = getattr(lib, "henikoff_dual_profiles_batch_cpp", None)
    if fn is None:
        return False
    n_jobs = int(len(job_q_base))
    if n_jobs == 0:
        return True
    jb = np.ascontiguousarray(job_q_base, dtype=np.int64)
    jl = np.ascontiguousarray(job_q_len, dtype=np.int32)
    jo = np.ascontiguousarray(job_out_base, dtype=np.int64)
    jso = np.ascontiguousarray(job_seed_off, dtype=np.int32)
    sco = np.ascontiguousarray(seed_col_off, dtype=np.int64)
    cqp = np.ascontiguousarray(col_qp, dtype=np.int32)
    cta = np.ascontiguousarray(col_ta, dtype=np.uint8)
    cts = np.ascontiguousarray(col_ts, dtype=np.uint8)
    ccp = np.ascontiguousarray(col_cp, dtype=np.float32)
    ctc = np.ascontiguousarray(col_tc, dtype=np.float32)
    cvq = np.ascontiguousarray(col_vq, dtype=np.uint8) if col_vq is not None else None
    cpq = np.ascontiguousarray(col_pq4, dtype=np.int32) if col_pq4 is not None else None
    chts = np.ascontiguousarray(col_hts, dtype=np.uint8) if col_hts is not None else None
    qa = np.ascontiguousarray(q_aa, dtype=np.uint8)
    q3 = np.ascontiguousarray(q_3di, dtype=np.uint8)
    qp = np.ascontiguousarray(q_prof, dtype=np.int8)
    qc = np.ascontiguousarray(q_conf, dtype=np.float32)
    qz = np.ascontiguousarray(q_z, dtype=np.int8) if q_z is not None else None
    qte = np.ascontiguousarray(q_tok_enc, dtype=np.uint8) if q_tok_enc is not None else None
    rm = np.ascontiguousarray(rep_mask, dtype=np.uint8) if rep_mask is not None else None
    em = np.ascontiguousarray(exp_beta_m3di, dtype=np.float64)
    c256 = np.ascontiguousarray(c256_f32, dtype=np.float32) if c256_f32 is not None else None
    pqcb = np.ascontiguousarray(pq_cb_f32, dtype=np.float32) if pq_cb_f32 is not None else None

    fn.argtypes = [_I] + [_P] * 23 + [_D] * 4 + [_P] * 7
    fn.restype = None
    fn(
        n_jobs,
        ptr(jb), ptr(jl), ptr(jo), ptr(jso), ptr(sco),
        ptr(cqp), ptr(cta), ptr(cts), ptr(ccp), ptr(ctc),
        ptr(cvq) if cvq is not None else 0,
        ptr(cpq) if cpq is not None else 0,
        ptr(chts) if chts is not None else 0,
        ptr(qa), ptr(q3), ptr(qp), ptr(qc),
        ptr(qz) if qz is not None else 0,
        ptr(qte) if qte is not None else 0,
        ptr(rm) if rm is not None else 0,
        ptr(em),
        ptr(c256) if c256 is not None else 0,
        ptr(pqcb) if pqcb is not None else 0,
        float(beta), float(prof_scale), float(mu_conf_rev), float(c_cal_val),
        ptr(out_3di), ptr(out_prof), ptr(out_conf),
        ptr(out_upd_mask) if out_upd_mask is not None else 0,
        ptr(out_z) if out_z is not None else 0,
        ptr(out_tok_conf) if out_tok_conf is not None else 0,
        ptr(out_tok_enc) if out_tok_enc is not None else 0,
    )
    return True


def raw_moments(starts, index, cb, weight, phi, lengths):
    fn = getattr(lib, 'parallax_raw_moments', None)
    if fn is None or cb.ndim != 3 or not all(cb.shape) or index.shape != (len(weight), cb.shape[0]):
        return None
    if (not len(index) or cb.shape[0]*cb.shape[2] > np.getbufsize() or index.dtype != np.uint8 or (cb.shape[1] < 256 and index.size and int(index.max()) >= cb.shape[1])
            or not offsets_ok(starts, len(index)) or np.shape(phi) != (len(index),)
            or np.shape(lengths) != (len(index),) or np.shape(weight) != (len(index),)):
        return None
    weights = [np.ascontiguousarray(x, dtype=np.float64) for x in (weight, phi, lengths)]
    index = np.ascontiguousarray(index)
    cb = np.ascontiguousarray(cb, dtype=np.float32)
    n = len(starts) - 1
    sums = np.empty((n, cb.shape[0]*cb.shape[2]), dtype=np.float64)
    statistics = np.empty((n, 4), dtype=np.float64)
    fn.argtypes = [_L] * 4 + [_P] * 8
    fn.restype = None
    fn(n, *cb.shape, *map(ptr, (starts, index, cb, *weights, sums, statistics)))
    return sums, statistics


def folded_prefix(toff,t3,c_lut,chunk):
    fn=getattr(lib,'folded_prefix',None)
    if (fn is None or chunk<=0 or not offsets_ok(toff,len(t3)) or
        not array(t3,'u1') or not array(c_lut,'f4',8)):
        return None
    fn.argtypes=[_L,_L,_P,_P,_P,_P]
    fn.restype=None
    out=np.empty(len(toff)-1,np.float64)
    fn(len(out),chunk,ptr(toff),ptr(t3),ptr(c_lut),ptr(out))
    return out


def fold_plan(target, count):
    # The 32K rows are the existing whitening GEMM geometry. Keeping the
    # final short tile unchanged is required for the same FP32 products.
    width = 32768
    ut, inv = fast_unique_int32_inverse(target, max_val_hint=count)
    fn = getattr(lib, 'parallax_fold_scatter', None)
    if fn is not None and array(inv, 'i8') and len(inv) and inv.min() >= 0 and inv.max() < len(ut):
        order = np.empty(len(inv), np.int64)
        stops = np.empty((len(ut) + width - 1) // width, np.int64)
        fn.argtypes = [_L]*3 + [_P]*3
        fn.restype = None
        fn(len(inv), width, len(stops), ptr(inv), ptr(order), ptr(stops))
    else:
        buckets = inv // width
        order = np.argsort(buckets, kind='stable')
        stops = np.cumsum(np.bincount(buckets))
    return ut, inv, width, order, stops


def fold_frames(ids, scores, label, value):
    fn = getattr(lib, 'parallax_fold_frames', None)
    if fn is None or ids.ndim != 2 or label.ndim != 2:
        return False
    n, k = label.shape
    if (n <= 0 or k <= 0 or ids.shape != (n, 3*k) or scores.shape != ids.shape
            or not all(a.dtype == dtype and a.flags.c_contiguous and a.flags.aligned
                       for a, dtype in ((ids,'i4'), (scores,'f4'), (label,'i4')))
            or not np.isfinite(scores).all() or not label.flags.writeable):
        return False
    if value is not None and (value.shape!=label.shape or value.dtype!='f4'
            or not value.flags.c_contiguous or not value.flags.writeable or not value.flags.aligned):
        return False
    fn.argtypes = [_L, _L]+[_P]*4
    fn.restype = None
    fn(n, k, ptr(ids), ptr(scores), ptr(label), ptr(value))
    return True


def frame_path(emissions, penalty):
    fn = getattr(lib, 'parallax_frame_path', None)
    if (fn is None or emissions.ndim != 2 or emissions.shape[0] != 3 or not emissions.shape[1]
            or not np.isfinite(penalty) or not np.isfinite(emissions).all()):
        return None
    n = emissions.shape[1]
    emissions = np.ascontiguousarray(emissions, dtype=np.float64)
    path = np.empty(n, np.int64)
    pred = np.empty((n, 3), np.uint8)
    fn.argtypes = [_L, _P, _D, _P, _P]
    fn.restype = _D
    score = fn(n, ptr(emissions), penalty, ptr(pred), ptr(path))
    return score, path


def cluster_windows(h, cap, slope):
    fn = getattr(lib, 'parallax_cluster_windows', None)
    n = len(h.si)
    parts = (h.si, h.target, h.off, h.span, h.ev, h.bits, h.trace)
    if (fn is None or not n or not 0 <= cap <= np.iinfo(np.int64).max
            or not 0. < slope < np.iinfo(np.int32).max
            or not all(array(a, tp, n) for a, tp in zip(parts, ['i4']*4+['f8','f4']))
            or not (h.trace.dtype == np.int32 and h.trace.shape == (n, 9)
                    and h.trace.flags.c_contiguous and h.trace.flags.aligned)
            or int(h.off.min()) < 0 or int(h.span.min()) < 0
            or int(h.off.max())+int(h.span.max()) > np.iinfo(np.int32).max
            or not np.isfinite(h.ev).all() or not np.isfinite(h.bits).all()):
        return None
    q = h.si >> 1
    if (q[1:] < q[:-1]).any():
        return None
    start = np.r_[0, np.flatnonzero(q[1:] != q[:-1]) + 1, n].astype('i8')
    out = [np.empty(n, dtype) for dtype in ('i8','i8','i4','i4','u1')]
    fn.argtypes = [_L, _P, _L, _D] + [_P]*12
    fn.restype = _L
    count = fn(len(start)-1, ptr(start), cap, slope, *map(ptr, (*parts, *out)))
    if count < 0:
        return None
    w, rank, lo, width, flag = out
    multi = np.flatnonzero(flag[:count])
    return w[:count], rank[:count], multi, lo[multi], width[multi]


def segment_order(group, *, hits=None, source=None, path=None, reflected=None):
    fn = getattr(lib, 'parallax_segment_order', None)
    n = len(group)
    if (fn is None or not n or not (array(group, 'i4') or array(group, 'i8'))
            or np.any(group[1:] < group[:-1])):
        return None
    size = side = trace = offset = keep = None
    ev = bits = ti = start = span = None
    cap = 0
    if reflected is not None:
        ti, start, span = reflected
        if (not array(ti, 'i4', n) or not array(start, 'i8', n)
                or not array(span, 'i4', n)):
            return None
    else:
        ev, bits = hits.ev, hits.bits
        if (not array(source, 'i8', n) or not array(ev, 'f8') or not array(bits, 'f4', len(ev))
                or not bounded(source, len(ev)) or not np.isfinite(ev).all() or not np.isfinite(bits).all()):
            return None
        if path is not None:
            trace, offset, limit, lens = path
            side = hits.si
            if (not array(side, 'i4', len(ev)) or not bounded(side, 2*len(lens))
                    or not array(offset, 'i4', n) or not array(lens, 'i4')
                    or trace.shape != (n, 9) or trace.dtype != np.int32
                    or not trace.flags.c_contiguous or not trace.flags.aligned):
                return None
            size = lens.astype('i8')
            cap = min(n, max(1, int(limit)))
            keep = np.ones(n, np.bool_)
    starts = np.r_[0, np.flatnonzero(group[1:] != group[:-1]) + 1, n].astype('i8')
    order = np.empty(n, 'i8')
    fn.argtypes = [_L] + [_P]*8 + [_L] + [_P]*5
    fn.restype = _I
    fn(len(starts)-1, *map(ptr, (starts, source, ev, bits, size, side, trace, offset)),
       cap, *map(ptr, (ti, start, span, order, keep)))
    return order if keep is None else order[keep]

def trace_rank(group, target, values, visited, valid, limit, factor=1.):
    """Mark unvisited rows whose optimistic E-value can still enter the prefix."""
    n = len(group)
    if not n:
        return np.empty(0, bool)
    fn = getattr(lib, 'parallax_trace_rank', None)
    grouped = not np.any(group[1:] < group[:-1])
    if (fn is not None and grouped and array(values, 'f8', n) and np.isfinite(values).all()
            and array(visited, '?', n) and array(valid, '?', n)
            and (target is None or array(target, 'i4', n) or array(target, 'i8', n))
            and np.isfinite(factor)):
        starts = np.r_[0, np.flatnonzero(group[1:] != group[:-1])+1, n].astype('i8')
        source = None if target is None else np.ascontiguousarray(target, np.int64)
        pending = np.empty(n, bool)
        fn.argtypes = [_L] + [_P]*5 + [_L, _D, _P]
        fn.restype = _I
        if fn(len(starts)-1, *map(ptr, (starts, source, values, visited, valid)),
              min(n+1, max(int(limit), 0)), factor, ptr(pending)):
            return pending
    ok = np.flatnonzero(visited & valid)
    if target is not None and len(ok):
        ix = ok[np.lexsort((values[ok], target[ok], group[ok]))]
        a, b = ix[:-1], ix[1:]
        ok = ix[np.r_[True, (group[a] != group[b]) | (target[a] != target[b])]]
    scores = ok[np.lexsort((values[ok], group[ok]))]
    cut = {}
    if len(scores) and limit > 0:
        keys = group[scores]
        starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1])+1, len(keys)]
        for a,b in zip(starts, starts[1:]):
            if b-a >= limit:
                cut[keys[a]] = factor * values[scores[a+limit-1]]
    pending = ~visited & (values <= np.fromiter((cut.get(q, np.inf) for q in group), np.float64, n))
    if target is not None and np.any(pending):
        keys = set(zip(group[pending], target[pending]))
        pending = ~visited & np.fromiter((x in keys for x in zip(group, target)), bool, n)
    return pending


def work_order(width, height):
    fn = getattr(lib, 'parallax_work_order', None)
    widths = np.ascontiguousarray(width, dtype=np.int64)
    if fn is not None and array(widths, 'i8') and array(height, 'i4', len(widths)):
        order = np.empty(len(widths), np.int64)
        fn.restype = _I
        fn.argtypes = [_L, _P, _P, _P]
        if fn(len(order), ptr(widths), ptr(height), ptr(order)):
            return order
    return np.argsort(-(widths*height), kind='stable')


def fold_survival(z, nu, scale, log_beta, device=None):
    fn = getattr(lib, 'parallax_fold_survival', None)
    if (fn is None or not array(z, 'f8') or not np.isfinite(z).all()
            or not np.isfinite([nu, scale, log_beta]).all()):
        return None
    fn.argtypes = [_L, _P, _D, _D, _D, _P]
    fn.restype = None
    out = np.empty_like(z)

    if device is not None and str(device).startswith('cuda') and 0<len(z)<2**31:
        from .dp import _CUDA_LIB
        kernel = getattr(_CUDA_LIB, 'parallax_cuda_fold_cf', None)
        finish = getattr(lib, 'parallax_fold_log_tail', None)
        xp = backend(device)
        if kernel is not None and finish is not None and xp.cuda.is_available():
            fractions = None
            try:
                with xp.cuda.device(device):
                    from .dp import _get_cuda_l2_sm
                    stream = xp.cuda.current_stream(device)
                    l2, _ = _get_cuda_l2_sm(stream.device.index)
                    rows = max(1, l2 // (2*z.itemsize))
                    fractions = np.empty_like(z)
                    kernel.argtypes = [_I, _P, _D, _D, _P, _P]
                    kernel.restype = _I
                    for a in range(0, len(z), rows):
                        x = to_device(z[a:a+rows], device)
                        cf = xp.empty_like(x)
                        rc = kernel(len(x), x.data_ptr(), nu, scale, cf.data_ptr(), stream.cuda_stream)
                        if rc:
                            raise RuntimeError(f'Fold fraction evaluation failed: {rc}')
                        fractions[a:a+rows] = to_host(cf)
                        del x, cf
            except xp.cuda.OutOfMemoryError:
                fractions = None
            if fractions is not None:
                finish.argtypes = [_L,_P,_D,_D,_D,_P,_P]
                finish.restype = None
                finish(len(z), ptr(z), nu, scale, log_beta, ptr(out), ptr(fractions))
                return out
    fn(len(z), ptr(z), nu, scale, log_beta, ptr(out))
    return out


def three_paths(emission, cost):
    """Best path and value for a uniform switch cost between three states."""
    a = np.require(emission, dtype=np.float64, requirements=['A', 'C'])
    if a.ndim != 2 or a.shape[0] != 3:
        raise ValueError('Expected an emission matrix with three rows')
    n = a.shape[1]
    back = np.empty((n, 3), dtype=np.uint8)
    path = np.empty(n, dtype=np.int64)
    fn = getattr(lib, 'parallax_three_paths', None)
    if fn is not None:
        return fn(n, cost, ptr(a), ptr(back), ptr(path)), path
    scores = np.zeros(3, dtype=np.float64)
    for k in range(n):
        best = int(np.argmax(scores))
        change = scores[best] - cost
        for p in range(3):
            stay = scores[p] >= change
            scores[p] = (scores[p] if stay else change) + a[p, k]
            back[k, p] = p if stay else best
    end = p = int(np.argmax(scores))
    for k in range(n - 1, -1, -1):
        path[k] = p
        p = int(back[k, p])
    return scores[end], path


def add_vectors(total, rows, valid, weights, values):
    """Add complete weighted rows with unbuffered, ordered double rounding."""
    fn = getattr(lib, 'parallax_add_vectors', None)
    n = len(rows)
    if (fn is not None and total.ndim == values.ndim == 2
            and total.dtype == values.dtype == np.float64
            and total.flags.writeable and values.shape == (n, total.shape[1])
            and all(a.flags.c_contiguous and a.flags.aligned for a in (values, total))
            and array(valid, np.bool_, n) and array(weights, np.float64, n)
            and array(rows, np.int64) and bounded(rows, len(total))
            and not any(np.may_share_memory(total, a) for a in (rows, valid, weights, values))):
        fn(n, total.shape[1], ptr(rows), ptr(valid), ptr(weights), ptr(values), ptr(total))
        return
    np.add.at(total, rows[valid], weights[valid, None] * values[valid])
