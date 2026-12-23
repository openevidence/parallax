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
        raise AttributeError("stale libparallax_arrays ABI < 2")
    _abi_fn.restype = _I
    if int(_abi_fn()) < 2:
        raise AttributeError("stale libparallax_arrays ABI < 2")
    for name, types in [
        ("two_strand", [_L] + [_P] * 4 + [_I] + [_P] * 4),
        ("comp_bias_batch", [_L] + [_P] * 4 + [_L, _D, _I, _I, _P]),
        ("tau_batch", [_L] + [_P] * 5 + [_I, _D, _I, _P]),
        ("area_batch", [_L] + [_P] * 4 + [_D, _L, _D, _D, _I, _P]),
        ("survivors_v11", [_L] + [_P] * 14 + [_I, _I, _D, _D, _P, _P, _P]),
        ("set_rvq_conf_lut_cpp", [_P]),
        ("evo_mgf_two_sided_cpp", [_L, _L, _L, _I] + [_P] * 12 + [_I] + [_P] * 4 + [_D, _D, _I, _P]),
        ("joint_mgf_two_sided_cpp", [_L, _L, _L, _I] + [_P] * 9 + [_I] + [_P] * 6 + [_I, _P, _I] + [_P] * 5 + [_D, _D, _P, _D, _I, _P]),
        ("tau_3di_pairs_cpp", [_L, _L, _L] + [_P] * 10 + [_I, _P]),
        ("evo_mgf_prescreen_cpp", [_L, _L, _L, _I] + [_P] * 13 + [_I] + [_P] * 4 + [_I, _P]),
        ("joint_mgf_query_precomp_cpp", [_L, _I] + [_P] * 7 + [_I, _P, _I] + [_P] * 3 + [_D, _D, _P, _I] + [_P] * 3),
        ("joint_mgf_target_solve_cpp", [_L, _L, _I] + [_P] * 10 + [_I, _P, _I] + [_P] * 4 + [_D, _P, _D, _P]),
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


def _bias(o, a, s, m, h, scale, step, target):
    if (
        lib is None
        or not offsets_ok(o, len(a))
        or not array(a, "u1")
        or not array(s, "u1", len(a))
        or m.shape != (20, 20)
        or m.dtype != np.float32
        or not m.flags.c_contiguous
        or not m.flags.aligned
        or not (0 <= h < 2 ** 31)
        or not (0 <= scale <= 1)
        or (len(s) and int(np.max((s & 31) if target else s)) >= 20)
    ):
        if target:
            return d.compute_target_3di_bias_u8(o, a, s, m, h, scale)
        return d.compute_3di_comp_bias_cpu(o, a, s, m, h, scale, step)
    out = np.zeros(len(a), dtype="u1" if target else "f4")
    lib.comp_bias_batch(len(o) - 1, ptr(o), ptr(a), ptr(s), ptr(m), h, scale, step, int(target), ptr(out))
    return out


def compute_3di_comp_bias_cpu(o, a, s, m, half_win=20, scale=0.95, q_stride=3):
    return _bias(o, a, s, m, half_win, scale, 1 if q_stride == 1 else 3, False)


def compute_target_3di_bias_u8(o, a, s, m, half_win=20, scale=0.95):
    return _bias(o, a, s, m, half_win, scale, 1, True)


def compute_tau_batch_cpu(o, a, is_protein=False):
    if lib is None or not array(a, "u1") or not offsets_ok(o, len(a)):
        return e.compute_tau_batch_cpu(o, a, is_protein)
    out = np.empty(len(o) - 1, "f4")
    lib.tau_batch(len(out), ptr(o), ptr(a), 0, 0, 0, 1 if is_protein else 3, e._BG_COLLISION_PROB, 8, ptr(out))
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
    lib.tau_batch(len(out), ptr(o), ptr(a), ptr(q), ptr(u), ptr(l), 1 if is_protein else 3, e._BG_COLLISION_PROB, 8, ptr(out))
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
