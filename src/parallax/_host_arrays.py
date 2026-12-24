"""Internal precompiled C++ array & Layer-2 MGF kernels (-fno-fast-math -ffp-contract=off).
Stock Numba modules remain the fallback when libparallax_arrays is unavailable."""
from __future__ import annotations
from pathlib import Path
import ctypes as C
import sys
import numpy as np
from . import tables as t, dp as d, evalue as e

_I, _L, _D, _P = C.c_int32, C.c_int64, C.c_double, C.c_void_p
_EXT = ".dylib" if sys.platform == "darwin" else ".so"
try:
    lib = C.CDLL(str(Path(__file__).parent / "_native" / f"libparallax_arrays{_EXT}"))
    _abi_fn = getattr(lib, "parallax_arrays_abi_version", None)
    if _abi_fn is None:
        raise AttributeError("stale libparallax_arrays ABI < 5")
    _abi_fn.restype = _I
    if int(_abi_fn()) < 5:
        raise AttributeError("stale libparallax_arrays ABI < 5")
    for name, types in [
        ("two_strand", [_L] + [_P] * 4 + [_I] + [_P] * 4),
        ("comp_bias_batch", [_L] + [_P] * 5 + [_D, _P, _I, _D, _D, _L, _I, _I, _P]),
        ("tau_batch", [_L] + [_P] * 5 + [_I, _I, _P]),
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


def compute_target_3di_bias_u8(o, a, s, m):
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
        bufs = []; offs = []; cur_t = 0; cur_b = 0
        for bi, nl in enumerate(all_t_names):
            blk_base[bi] = cur_t
            tb, to = _encode_names_cached(nl, cache_it=True)
            bufs.append(tb)
            offs.append(to[:-1] + cur_b)
            cur_t += len(nl); cur_b += len(tb)
        t_buf = b"".join(bufs)
        t_off = np.concatenate(offs + [np.array([cur_b], dtype=np.int64)])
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
