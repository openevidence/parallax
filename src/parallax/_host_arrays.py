"""Internal precompiled C++ array & Layer-2 MGF kernels (-fno-fast-math -ffp-contract=off).
Stock Numba modules remain the fallback when libparallax_arrays is unavailable."""
from __future__ import annotations
from pathlib import Path
import ctypes as C
import sys
import numpy as np
from . import tables as t, dp as d, evalue as e

_I, _L, _D, _P = C.c_int32, C.c_int64, C.c_double, C.c_void_p
ARRAYS_ABI_VERSION = 7
_EXT = ".dylib" if sys.platform == "darwin" else ".so"
try:
    lib = C.CDLL(str(Path(__file__).parent / "_native" / f"libparallax_arrays{_EXT}"))
    _abi_fn = getattr(lib, "parallax_arrays_abi_version", None)
    if _abi_fn is None:
        raise AttributeError("stale libparallax_arrays ABI < 7")
    _abi_fn.restype = _I
    if int(_abi_fn()) < ARRAYS_ABI_VERSION:
        raise AttributeError("stale libparallax_arrays ABI < 7")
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
        ("tau_3di_pairs_cpp", [_L, _L, _L] + [_P] * 10 + [_I, _P]),
        ("evo_mgf_prescreen_cpp", [_L, _L, _L, _I] + [_P] * 13 + [_I] + [_P] * 4 + [_I, _P]),
        ("joint_mgf_query_precomp_cpp", [_L, _I] + [_P] * 8 + [_I, _P, _I] + [_P] * 3 + [_D, _D, _P, _I] + [_P] * 5),
        ("joint_mgf_target_solve_cpp", [_L, _L, _I] + [_P] * 10 + [_I, _P, _I] + [_P] * 4 + [_D, _P, _D, _P]),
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
        import torch
        from ._stream import upload
        with torch.cuda.device(device):
            if not torch.cuda.is_current_stream_capturing():
                budget = d._get_cuda_l2_sm(torch.cuda.current_device())[0]
                _, mu, radius = d.derive_3di_ka_equilibrium(m)
                try:
                    args = tuple(upload(x, device, budget) for x in (o, a, s, m.reshape(-1)))
                    out = torch.empty(len(a), dtype=torch.uint8, device=device)
                    rc = d._CUDA_LIB.parallax_cuda_target_bias(
                        len(o)-1, *(x.data_ptr() for x in args), mu, d._COMP_BIAS_PRIOR_MASS,
                        radius, out.data_ptr(), torch.cuda.current_stream(device).cuda_stream)
                    if rc:
                        raise RuntimeError(f'CUDA target bias failed with error {rc}')
                    return out.cpu().numpy()
                except torch.cuda.OutOfMemoryError:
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


_TNAMES_BYTES_CACHE: list[tuple[list[str], bytes, np.ndarray]] = []


def _encode_names_cached(nl: list[str], cache_it: bool = False) -> tuple[bytes, np.ndarray]:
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
    nq, na, nt = len(first), len(qi), len(first.block.names)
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
    names, names_off = _encode_names_cached(first.block.names, cache_it=True)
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

def profile_seed_rows(q, target, ev, bits, h, query_digest, cap, inclusion, names):
    """Exact row identities for grouped, single-block profiles; -1 counts mean retry."""
    fn = getattr(lib, 'profile_seed_rows', None)
    nq, nt = len(query_digest[0]), len(h[0])
    if (fn is None or not (0 < nq < 2**31 and 0 < nt < 2**31 and 0 < cap < 2**31)
            or not array(q, 'i4') or not bounded(q, nq) or np.any(q[1:] < q[:-1])
            or not array(target, 'i4', len(q)) or not array(ev, 'f8', len(q)) or not array(bits, 'f4', len(q))
            or not np.all(np.isfinite(bits)) or not np.all(np.isfinite(ev))
            or len(h) != 2 or len(query_digest) != 2 or not all(array(a, 'u8', nt) for a in h)
            or not all(array(a, 'u8', nq) for a in query_digest)):
        return None
    starts = np.searchsorted(q, np.arange(nq+1, dtype=np.int32)).astype(np.int64)
    rows = np.empty((nq, cap), dtype=np.int64)
    counts = np.empty(nq, dtype=np.int32)
    fn.restype = None
    if len(names) != nt:
        return None
    buf, off = _encode_names_cached(names, cache_it=True)
    fn.argtypes = [_I, _I, _I, _D] + [_P]*8 + [C.c_char_p, _P, _P, _P]
    fn(nq, nt, cap, inclusion, *map(ptr, (starts, target, ev, bits, *h, *query_digest)),
       buf, ptr(off), ptr(rows), ptr(counts))
    return rows, counts
