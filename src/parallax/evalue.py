"""PARALLAX v0.8 Continuous 3-Layer Significance & E-Value Engine.
  Layer 1: Altschul-Gish finite-length edge-corrected area + continuous Bartlett repeat-excess tau_LR(Q)
  Layer 2: Ungated Dirichlet-shrunk pairwise Yu-Altschul & continuous Product-MGF compositional adjustment
  Layer 3: Uniform 2-strand per-hit Q vs rev(T) local null subtraction + Bonferroni union bound
"""

from __future__ import annotations
import ctypes as _ctypes
import math
from pathlib import Path as _Path
import numpy as np
from ._fallback import njit, prange
from .tables import AA_BG_PROBS, BLOSUM62_NATS, PROF_3DI_SCALE, CALIBRATED_W_3DI_MAX, MAT3DI_NATS, CALIBRATED_W_3DI_MAX


@njit(cache=True)
def _mgf_root_bisect(pi_q: np.ndarray, t_pssm: np.ndarray) -> float:
    Lt = t_pssm.shape[0]
    exp_s = 0.0
    for j in range(Lt):
        re = 0.0
        for a in range(20): re += pi_q[a] * t_pssm[j, a]
        exp_s += re
    exp_s /= float(Lt)
    if exp_s >= -1e-6: return 0.05
    lo = 0.02; hi = 3.0
    for _ in range(36):
        mid = 0.5 * (lo + hi); mgf = 0.0
        for j in range(Lt):
            rm = 0.0
            for a in range(20):
                v = mid * t_pssm[j, a]
                if v > 25.0: v = 25.0
                rm += pi_q[a] * math.exp(v)
            mgf += rm
        if mgf / float(Lt) > 1.0: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)


def _mgf_root_20x20(pi_q: np.ndarray, pi_t: np.ndarray, mat: np.ndarray) -> float:
    exp_s = float(np.sum((pi_q[:, None] * pi_t[None, :]) * mat))
    if exp_s >= -1e-6: return 0.05
    lo, hi = 0.02, 3.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        mgf = float(np.sum((pi_q[:, None] * pi_t[None, :]) * np.exp(mid * mat)))
        if mgf > 1.0: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)


def _compute_analytical_b62_entropy() -> float:
    bg = AA_BG_PROBS.astype(np.float64)
    lam = _mgf_root_20x20(bg, bg, BLOSUM62_NATS)
    p_hom = (bg[:, None] * bg[None, :]) * np.exp(lam * BLOSUM62_NATS)
    return float(np.sum(p_hom * (lam * BLOSUM62_NATS)))


def _compute_analytical_joint_entropy(
    alpha: float = 0.58,
    bg3: np.ndarray | None = None,
) -> float:
    bg_a = AA_BG_PROBS.astype(np.float64)
    if bg3 is None:
        bg_3 = np.full(20, 0.05, dtype=np.float64)
    else:
        bg_3 = np.asarray(bg3, dtype=np.float64).copy()
        bg_3 = np.maximum(bg_3, 1e-12); bg_3 /= bg_3.sum()
    m3_mat = MAT3DI_NATS
    om = 1.0 - alpha
    lo, hi = 0.02, 3.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        ma = float(np.sum((bg_a[:, None] * bg_a[None, :]) * np.exp(mid * om * BLOSUM62_NATS)))
        m3 = float(np.sum((bg_3[:, None] * bg_3[None, :]) * np.exp(mid * alpha * m3_mat)))
        if ma * m3 > 1.0: hi = mid
        else: lo = mid
    lam = 0.5 * (lo + hi)
    wa = (bg_a[:, None] * bg_a[None, :]) * np.exp(lam * om * BLOSUM62_NATS)
    w3 = (bg_3[:, None] * bg_3[None, :]) * np.exp(lam * alpha * m3_mat)
    ha = float(np.sum(wa * (lam * om * BLOSUM62_NATS)) / max(1e-12, float(np.sum(wa))))
    h3 = float(np.sum(w3 * (lam * alpha * m3_mat)) / max(1e-12, float(np.sum(w3))))
    return ha + h3


BLOSUM62_REL_ENTROPY_NATS: float = _compute_analytical_b62_entropy()
JOINT_REL_ENTROPY_NATS: float = _compute_analytical_joint_entropy(CALIBRATED_W_3DI_MAX)


@njit(cache=True)
def _smooth_eff_len(L: float, mu_hsp: float) -> float:
    """Exact Gaussian renewal expectation E[max(0, L - X)] for X ~ N(mu_hsp, mu_hsp).

    Smooth C-infinity, strictly positive, strictly increasing in L, asymptotically L - mu_hsp
    for L >> mu_hsp (Altschul-Gish 1996 / Sheetlin-Park-Spouge 2005), eliminating discontinuous
    hard clamps (0.72, 0.50, 5.0, 100.0) on short reads and small databases.
    """
    if mu_hsp <= 1e-6:
        return max(1.0, L)
    sig = math.sqrt(max(1.0, mu_hsp))
    z = (L - mu_hsp) / sig
    tail = L / (L + mu_hsp)
    if z > 8.0:
        return (L - mu_hsp) + tail
    if z < -8.0:
        return tail
    phi = 0.3989422804014327 * math.exp(-0.5 * z * z)
    Phi = 0.5 * (1.0 + math.erf(z * 0.7071067811865475))
    return (L - mu_hsp) * Phi + sig * phi + tail


@njit(cache=True)
def _assembly_areas(query_lengths, strand_lengths, copies, total, k0, entropy):
    """One renewal length per query; add the available alignment starts at every pair of ends."""
    result = np.empty(len(query_lengths), dtype=np.float64)
    for i in range(len(query_lengths)):
        q = max(1.0, float(query_lengths[i]))
        mu = math.log(max(1.0, k0 * q * total)) / max(1e-6, entropy)
        starts = 0.0
        for j in range(len(strand_lengths)):
            starts += copies[j] * _smooth_eff_len(strand_lengths[j], mu)
        result[i] = 2.0 * _smooth_eff_len(q, mu) * starts
    return result


class TranslatedSubjectSpace:
    """Effective search area of a nucleotide assembly searched with protein queries.

    A frameshift alignment can start on either strand. Use the raw translated
    size of the *whole* assembly to compute the edge loss, then sum the
    available starts after correcting each original record separately. A
    contig is neither the average subject nor a new test for each tile.
    No protein in the submitted batch contributes to another's area.
    """

    def __init__(self, nt_lengths):
        nt = np.fromiter(nt_lengths, dtype=np.int64)
        nt = nt[nt >= 3]  # no complete codon otherwise
        sizes, self.copies = np.unique(nt, return_counts=True)
        self.strand_lengths = sizes.astype(np.float64) / 3.0
        self.total = float(nt.sum()) * (2.0 / 3.0)
        self._offsets = None
        self._tables = {}

    def areas(self, target_ids, offsets, k0, entropy):
        # The inner search is transposed: target_ids index the query proteins.
        # Cache at most one protein block, not one array per candidate or tile.
        if self._offsets is None or self._offsets.shape != offsets.shape or self._offsets.ctypes.data != offsets.ctypes.data:
            self._offsets = offsets
            self._lengths, self._inverse = np.unique(np.diff(offsets), return_inverse=True)
            self._tables.clear()
        key = (k0, entropy)
        if key not in self._tables:
            self._tables[key] = _assembly_areas(
                self._lengths, self.strand_lengths, self.copies, self.total, k0, entropy,
            )[self._inverse]
        return self._tables[key][target_ids]


@njit(cache=True)
def edge_corrected_area(
    q_len: float, db_total_aa: float, db_n_targets: int,
    K0: float, h_entropy: float, is_protein: bool = False,
) -> float:
    """Clamp-free smooth renewal-theory Altschul-Gish finite-length edge-corrected area L_eff * N_eff."""
    n_t = max(1, db_n_targets)
    N_db = max(1.0, db_total_aa)
    L_frame = max(1.0, q_len if is_protein else (q_len / 3.0))
    n_strands = 1.0 if is_protein else 2.0
    raw_prod = max(1.0, K0 * (n_strands * L_frame) * N_db)
    l_hsp = max(0.0, math.log(raw_prod) / max(1e-6, h_entropy))
    L_eff = n_strands * _smooth_eff_len(L_frame, l_hsp)
    mean_t = N_db / float(n_t)
    N_eff = float(n_t) * _smooth_eff_len(mean_t, l_hsp)
    return L_eff * N_eff




@njit(cache=True, parallel=True)
def edge_corrected_area_batch_single(
    q_lens: np.ndarray, t_lens: np.ndarray, K0: float, h_entropy: float, is_protein: bool
) -> np.ndarray:
    """Bit-exact vectorized batch of edge_corrected_area(q_len[i], t_len[i], 1, K0, h_entropy, is_protein)."""
    n = len(q_lens)
    out = np.empty(n, dtype=np.float64)
    n_strands = 1.0 if is_protein else 2.0
    inv_h = 1.0 / max(1e-6, h_entropy)
    for i in prange(n):
        L_frame = max(1.0, q_lens[i] if is_protein else (q_lens[i] / 3.0))
        N_db = max(1.0, t_lens[i])
        raw_prod = max(1.0, K0 * (n_strands * L_frame) * N_db)
        l_hsp = max(0.0, math.log(raw_prod) * inv_h)
        L_eff = n_strands * _smooth_eff_len(L_frame, l_hsp)
        N_eff = _smooth_eff_len(N_db, l_hsp)
        out[i] = L_eff * N_eff
    return out


@njit(cache=True)
def pair_edge_corrected_area(
    q_len: float, t_aa_len: float, db_total_aa: float, db_n_targets: int,
    K0: float, h_entropy: float, is_protein: bool = False,
) -> float:
    """Per-target Bonferroni edge-corrected area N_db * L_eff(Q) * L_eff(T_i).

    Matches `edge_corrected_area` identically when `t_aa_len == db_total_aa / db_n_targets`
    and preserves exact expected false-positive count `sum_i P(E_i <= alpha) = alpha` while
    preventing long random targets from outranking shorter true homologs.
    """
    n_t = max(1, db_n_targets)
    N_db = max(1.0, db_total_aa)
    L_frame = max(1.0, q_len if is_protein else (q_len / 3.0))
    n_strands = 1.0 if is_protein else 2.0
    raw_prod = max(1.0, K0 * (n_strands * L_frame) * N_db)
    l_hsp = max(0.0, math.log(raw_prod) / max(1e-6, h_entropy))
    L_eff = n_strands * _smooth_eff_len(L_frame, l_hsp)
    return L_eff * float(n_t) * _smooth_eff_len(max(1.0, t_aa_len), l_hsp)


@njit(parallel=True, cache=True)
def compute_pair_areas_batch_numba(
    pair_q: np.ndarray, pair_t: np.ndarray, q_lens: np.ndarray, t_offsets: np.ndarray,
    db_total_aa: float, db_n_targets: int, K0: float, h_entropy: float, is_protein: bool = False,
) -> np.ndarray:
    """Vectorized per-pair Bonferroni edge-corrected search-space area for `pair_q[k], pair_t[k]`."""
    P = pair_q.shape[0]
    out = np.empty(P, dtype=np.float64)
    n_t = max(1, db_n_targets)
    N_db = max(1.0, db_total_aa)
    n_strands = 1.0 if is_protein else 2.0
    inv_h = 1.0 / max(1e-6, h_entropy)
    for k in prange(P):
        si = int(pair_q[k])
        qi = si if is_protein else (si >> 1)
        ti = int(pair_t[k])
        ql = float(q_lens[qi])
        tl = float(t_offsets[ti + 1] - t_offsets[ti])
        L_frame = max(1.0, ql if is_protein else (ql / 3.0))
        raw_prod = max(1.0, K0 * (n_strands * L_frame) * N_db)
        l_hsp = max(0.0, math.log(raw_prod) * inv_h)
        out[k] = (n_strands * _smooth_eff_len(L_frame, l_hsp)) * float(n_t) * _smooth_eff_len(max(1.0, tl), l_hsp)
    return out


@njit(parallel=True, cache=True)
def compute_swapped_tblastn_areas_batch_numba(
    pair_q: np.ndarray, pair_t: np.ndarray, orig_s_nt_lens: np.ndarray, t_offsets: np.ndarray,
    n_subj_aa: float, n_subj_strands: int, K0: float, h_entropy: float,
) -> np.ndarray:
    """Exact Altschul-Gish tblastn pair area for swapped search(subject_tiles, query_prot_idx):
    protein query length `tl` vs nucleotide subject strand length `orig_s_nt_lens[qi] / 3.0`
    against `(n_subj_aa = 2/3 * N_subj_nt, n_subj_strands = 2 * N_subj_seqs)`.
    Matches `pair_edge_corrected_area(tl, sl/3, n_subj_aa, n_subj_strands, K0, h, True)` to 1e-15.
    """
    P = pair_q.shape[0]
    out = np.empty(P, dtype=np.float64)
    n_str = float(max(1, n_subj_strands))
    N_db = max(1.0, n_subj_aa)
    inv_h = 1.0 / max(1e-6, h_entropy)
    for k in prange(P):
        qi = int(pair_q[k]) >> 1
        ti = int(pair_t[k])
        ql_prot = max(1.0, float(t_offsets[ti + 1] - t_offsets[ti]))
        sl_aa = max(1.0, float(orig_s_nt_lens[qi]) / 3.0)
        raw_prod = max(1.0, K0 * ql_prot * N_db)
        l_hsp = max(0.0, math.log(raw_prod) * inv_h)
        out[k] = _smooth_eff_len(ql_prot, l_hsp) * n_str * _smooth_eff_len(sl_aa, l_hsp)
    return out


@njit(parallel=True, cache=True)
def compute_tblastx_areas_batch_numba(
    pair_q: np.ndarray, pair_t: np.ndarray, orig_q_nt_lens: np.ndarray, orig_t_nt_lens: np.ndarray,
    n_subj_aa: float, n_subj_frames: int, K0: float, h_entropy: float, swapped_dir2: bool,
) -> np.ndarray:
    """Exact symmetric bidirectional Altschul-Gish tblastx pair area (all 36 frame pairs):
    2 query fsw3 strands of length `Lq_nt / 3.0` vs `n_subj_frames = 6 * N_subj_seqs` subject
    reading frames of length `Ls_nt / 3.0` and total subject translated residues `n_subj_aa = 2.0 * N_subj_nt`.
    Matches `pair_edge_corrected_area(Lq_nt, Ls_nt/3, 2*N_subj_nt, 6*N_subj_seqs, K0, h, False)` to 1e-15
    in both Direction 1 (`swapped_dir2=False`) and Direction 2 (`swapped_dir2=True`).
    """
    P = pair_q.shape[0]
    out = np.empty(P, dtype=np.float64)
    n_fr = float(max(1, n_subj_frames))
    N_db = max(1.0, n_subj_aa)
    inv_h = 1.0 / max(1e-6, h_entropy)
    for k in prange(P):
        qi = int(pair_q[k]) >> 1
        ti = int(pair_t[k])
        if swapped_dir2:
            lq_aa = max(1.0, float(orig_t_nt_lens[ti]) / 3.0)
            ls_aa = max(1.0, float(orig_q_nt_lens[qi]) / 3.0)
        else:
            lq_aa = max(1.0, float(orig_q_nt_lens[qi]) / 3.0)
            ls_aa = max(1.0, float(orig_t_nt_lens[ti]) / 3.0)
        raw_prod = max(1.0, K0 * (2.0 * lq_aa) * N_db)
        l_hsp = max(0.0, math.log(raw_prod) * inv_h)
        out[k] = (2.0 * _smooth_eff_len(lq_aa, l_hsp)) * n_fr * _smooth_eff_len(ls_aa, l_hsp)
    return out


_AA_CARDINALITY: int = len(AA_BG_PROBS)


@njit(cache=True)
def _cbrt_exact_nb(x: float) -> float:
    """Exact IEEE-754 cube root matching C++ std::cbrt on all exact cubes via 1 Newton refinement step."""
    if x <= 0.0:
        return 0.0
    y = x ** (1.0 / 3.0)
    return (2.0 * y + x / (y * y)) / 3.0


@njit(cache=True)
def _fft_radix2_inplace_nb(re: np.ndarray, im: np.ndarray, invert: bool) -> None:
    """In-place iterative Cooley-Tukey radix-2 complex FFT matching C++ host_arrays.cpp IEEE-754 float64."""
    n = re.shape[0]
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            tr = re[i]; re[i] = re[j]; re[j] = tr
            ti = im[i]; im[i] = im[j]; im[j] = ti
    length = 2
    sign = 1.0 if invert else -1.0
    while length <= n:
        half = length >> 1
        ang = sign * (2.0 * math.pi / float(length))
        wlen_r = math.cos(ang)
        wlen_i = math.sin(ang)
        i = 0
        while i < n:
            wr = 1.0
            wi = 0.0
            for k in range(half):
                u_idx = i + k
                v_idx = u_idx + half
                ur = re[u_idx]; ui = im[u_idx]
                vr = re[v_idx] * wr - im[v_idx] * wi
                vi = re[v_idx] * wi + im[v_idx] * wr
                re[u_idx] = ur + vr; im[u_idx] = ui + vi
                re[v_idx] = ur - vr; im[v_idx] = ui - vi
                nwr = wr * wlen_r - wi * wlen_i
                wi = wr * wlen_i + wi * wlen_r
                wr = nwr
            i += length
        length <<= 1
    if invert:
        inv_n = 1.0 / float(n)
        for i in range(n):
            re[i] *= inv_n
            im[i] *= inv_n


@njit(cache=True)
def _andrews_sublattice_fejer_frame(q_aa: np.ndarray, ph: int, step: int, n_alpha: int) -> float:
    """Orthogonal sample-mean-centered sublattice Andrews (1991, Eq. 6.2 & 6.4) Fejér-Bartlett tau_LR.

    Decomposes sequence self-similarity orthogonally into:
      1. Zero-lag Hilbert-Schmidt pair-collision concentration above uniform 1/|A| using the exact
         unbiased multinomial U-statistic S2_hat = sum_a c_a(c_a - 1) / (n(n - 1)), ensuring exact
         symmetry across all |A| = 20 homopolymers (tau = |A| = 20) while leaving skewed globular
         domains near 1.0 (avoiding double-penalization with Layer-2 Yu-Altschul MGF).
      2. Sample-mean-centered process u_t = e_{a_t} - pi_hat (so |r_k| <= 1.0 and i.i.d. sequences of
         any composition have zero non-zero-lag expectation, preventing O(N) whole-contig leakage),
         evaluated via O(N log N) packed complex radix-2 FFT for n_tot > 256 across every period
         sublattice d*Z (1 <= d <= n_tot - 2) with Andrews plug-in bandwidth
         B_d = min((n_tot - 1)/d, cbrt((3/2) * (n/d) * 4 * rho_d^2 / (1 - rho_d^2)^2))
         and C^0-continuous Bochner-positive-definite support M_d = min((n_tot - 1)//d, int(B_d) + 1).
    """
    L = q_aa.shape[0]
    n_tot = ((L - ph + step - 1) // step) if step > 1 else L
    if n_tot < 4:
        return 1.0

    cnt = np.zeros(20, dtype=np.float64)
    n = 0.0
    for ii in range(n_tot):
        a = int(q_aa[ph + step * ii])
        if a < 20:
            cnt[a] += 1.0
            n += 1.0
    if n < 4.0:
        return 1.0

    f_alpha = float(n_alpha)
    p_u = 1.0 / f_alpha
    pi_hat = np.empty(20, dtype=np.float64)
    s2_num = 0.0
    sum_pi2 = 0.0
    sum_pi3 = 0.0
    for a in range(20):
        ca = cnt[a]
        s2_num += ca * (ca - 1.0)
        pa = ca / n
        pi_hat[a] = pa
        pa2 = pa * pa
        sum_pi2 += pa2
        sum_pi3 += pa2 * pa

    s2_hat = s2_num / (n * (n - 1.0))
    delta_c = s2_hat - p_u if s2_hat > p_u else 0.0
    one_m_s2 = 1.0 - s2_hat if s2_hat < 1.0 else 0.0
    var_c = (2.0 * p_u * (1.0 - p_u)) / (n * (n - 1.0)) + (4.0 * delta_c * one_m_s2) / n
    dc2 = delta_c * delta_c
    w_c = dc2 / (dc2 + var_c + 1e-30)
    norm_dc = delta_c / (1.0 - p_u)
    tau_comp = 1.0 + (f_alpha - 1.0) * w_c * (norm_dc * norm_dc)

    s0 = 1.0 - sum_pi2
    if s0 <= 1e-9:
        return tau_comp
    gamma0 = n * s0
    v_pair = sum_pi2 - 2.0 * sum_pi3 + sum_pi2 * sum_pi2
    if v_pair < 1e-12:
        v_pair = 1e-12

    C = np.zeros(n_tot, dtype=np.float64)
    P = np.zeros(n_tot, dtype=np.float64)
    C[0] = gamma0
    P[0] = n

    if n_tot <= 256:
        for k in range(1, n_tot):
            pairs = 0.0
            ip_sum = 0.0
            for ii in range(n_tot - k):
                a1 = int(q_aa[ph + step * ii])
                a2 = int(q_aa[ph + step * (ii + k)])
                if a1 < 20 and a2 < 20:
                    pairs += 1.0
                    m_ind = 1.0 if a1 == a2 else 0.0
                    ip_sum += m_ind - pi_hat[a1] - pi_hat[a2] + sum_pi2
            C[k] = ip_sum
            P[k] = pairs
    else:
        n_fft = 1
        while n_fft < 2 * n_tot:
            n_fft <<= 1
        acc_re = np.zeros(n_fft, dtype=np.float64)
        acc_im = np.zeros(n_fft, dtype=np.float64)
        buf_re = np.zeros(n_fft, dtype=np.float64)
        buf_im = np.zeros(n_fft, dtype=np.float64)
        for c in range(10):
            a_ev = 2 * c
            a_od = 2 * c + 1
            p_ev = pi_hat[a_ev]
            p_od = pi_hat[a_od]
            for ii in range(n_tot):
                aa = int(q_aa[ph + step * ii])
                if aa < 20:
                    buf_re[ii] = (1.0 if aa == a_ev else 0.0) - p_ev
                    buf_im[ii] = (1.0 if aa == a_od else 0.0) - p_od
                else:
                    buf_re[ii] = 0.0
                    buf_im[ii] = 0.0
            for ii in range(n_tot, n_fft):
                buf_re[ii] = 0.0
                buf_im[ii] = 0.0
            _fft_radix2_inplace_nb(buf_re, buf_im, False)
            for f in range(n_fft):
                acc_re[f] += buf_re[f] * buf_re[f] + buf_im[f] * buf_im[f]
        _fft_radix2_inplace_nb(acc_re, acc_im, True)
        for k in range(1, n_tot):
            C[k] = acc_re[k]

        for ii in range(n_tot):
            buf_re[ii] = 1.0 if int(q_aa[ph + step * ii]) < 20 else 0.0
            buf_im[ii] = 0.0
        for ii in range(n_tot, n_fft):
            buf_re[ii] = 0.0
            buf_im[ii] = 0.0
        _fft_radix2_inplace_nb(buf_re, buf_im, False)
        for f in range(n_fft):
            buf_re[f] = buf_re[f] * buf_re[f] + buf_im[f] * buf_im[f]
            buf_im[f] = 0.0
        _fft_radix2_inplace_nb(buf_re, buf_im, True)
        for k in range(1, n_tot):
            P[k] = math.floor(buf_re[k] + 0.5)

    ev_mult = max(1.0, 2.0 * math.log(n))
    best_rep = 0.0
    for d in range(1, n_tot - 1):
        pd = P[d]
        cd = C[d]
        if pd < 2.0 or cd <= 0.0:
            continue
        n_sub = n / float(d)
        if n_sub < 2.0:
            break
        rd = cd / (pd * s0)
        if rd > 1.0:
            rd = 1.0
        var_rd = ev_mult * v_pair / (pd * s0 * s0)
        r2 = rd * rd
        rho_bound_d = n_sub / (n_sub + 1.0)
        rho_d = rd * r2 / (r2 + var_rd)
        if rho_d > rho_bound_d:
            rho_d = rho_bound_d
        om = 1.0 - rho_d * rho_d
        alpha_d = (4.0 * rho_d * rho_d) / (om * om)
        max_m_real = float(n_tot - 1) / float(d)
        B_d = min(max_m_real, _cbrt_exact_nb(1.5 * n_sub * alpha_d))
        if B_d <= 1e-6:
            continue
        M_d = min((n_tot - 1) // d, int(B_d) + 1)
        acc_g = 0.0
        var_acc = 0.0
        for m_step in range(1, M_d + 1):
            w = 1.0 - float(m_step) / (B_d + 1.0)
            if w > 0.0:
                lag = m_step * d
                pl = P[lag]
                if pl >= 1.0:
                    coef = 2.0 * w / gamma0
                    acc_g += coef * C[lag]
                    var_acc += (coef * coef) * pl * v_pair
        if acc_g > 0.0:
            var_eff = ev_mult * var_acc
            a2 = acc_g * acc_g
            rep_d = acc_g * a2 / (a2 + var_eff)
            if rep_d > best_rep:
                best_rep = rep_d

    return tau_comp + best_rep


@njit(cache=True)
def compute_query_bartlett_tau(q_aa: np.ndarray) -> float:
    """3-frame translated-DNA continuous sublattice Andrews Fejér-Bartlett variance factor tau_LR(Q) >= 1.0."""
    if q_aa.shape[0] < 9:
        return 1.0
    max_tau = 1.0
    for ph in range(3):
        t = _andrews_sublattice_fejer_frame(q_aa, ph, 3, _AA_CARDINALITY)
        if t > max_tau:
            max_tau = t
    return max_tau


@njit(cache=True)
def compute_protein_bartlett_tau(q_aa: np.ndarray) -> float:
    """Stride-1 protein continuous sublattice Andrews Fejér-Bartlett variance factor tau_LR(Q) >= 1.0."""
    if q_aa.shape[0] < 4:
        return 1.0
    return _andrews_sublattice_fejer_frame(q_aa, 0, 1, _AA_CARDINALITY)


@njit(parallel=True, cache=True)
def compute_tau_batch_cpu(q_offsets: np.ndarray, q_aa_flat: np.ndarray, is_protein: bool = False) -> np.ndarray:
    S = q_offsets.shape[0] - 1
    out = np.ones(S, dtype=np.float32)
    for si in prange(S):
        sl = q_aa_flat[q_offsets[si] : q_offsets[si + 1]]
        out[si] = compute_protein_bartlett_tau(sl) if is_protein else compute_query_bartlett_tau(sl)
    return out


@njit(parallel=True, cache=True)
def compute_tau_pairs_cpu(
    pair_q_idx: np.ndarray, pair_q_off: np.ndarray, pair_q_len: np.ndarray,
    q_offsets: np.ndarray, q_aa_flat: np.ndarray, is_protein: bool = False,
) -> np.ndarray:
    """Compute per-window continuous Bartlett tau_LR directly on each aligned window (fixes contig dilution!)."""
    P = pair_q_idx.shape[0]
    out = np.ones(P, dtype=np.float32)
    for k in prange(P):
        si = int(pair_q_idx[k])
        qs = int(q_offsets[si]) + int(pair_q_off[k])
        Lq = int(pair_q_len[k])
        sl = q_aa_flat[qs : qs + Lq]
        out[k] = compute_protein_bartlett_tau(sl) if is_protein else compute_query_bartlett_tau(sl)
    return out


@njit(cache=True)
def solve_yu_altschul_lambda(
    q_aa_slice: np.ndarray, t_pssm: np.ndarray, aa_bg: np.ndarray, lam0: float, is_protein: bool = False,
) -> float:
    """Ungated Dirichlet-shrunk pairwise Yu-Altschul compositional lambda with exact convexity short-circuit."""
    Lt = t_pssm.shape[0]
    if Lt <= 0: return lam0
    q_cnt = np.zeros(20, dtype=np.float64); n_q = 0.0
    for i in range(q_aa_slice.shape[0]):
        a = int(q_aa_slice[i])
        if a < 20: q_cnt[a] += 1.0; n_q += 1.0
    if n_q <= 0.0: return lam0
    l_eff_q = n_q if is_protein else (n_q / 3.0)
    sq = math.sqrt(max(1.0, l_eff_q))
    beta = sq / (l_eff_q + sq)
    pi_q = np.empty(20, dtype=np.float64); bg64 = np.empty(20, dtype=np.float64)
    for a in range(20):
        bg64[a] = float(aa_bg[a])
        pi_q[a] = (1.0 - beta) * (q_cnt[a] / n_q) + beta * bg64[a]
    lam_star_bg = _mgf_root_bisect(bg64, t_pssm)
    if lam_star_bg <= 1e-6: return lam0
    mgf_at_bg = 0.0
    for j in range(Lt):
        for a in range(20):
            v = lam_star_bg * t_pssm[j, a]
            if v > 25.0: v = 25.0
            mgf_at_bg += pi_q[a] * math.exp(v)
    if mgf_at_bg / float(Lt) <= 1.0: return lam0
    lam_star_qt = _mgf_root_bisect(pi_q, t_pssm)
    ratio = min(1.0, max(0.05, lam_star_qt / lam_star_bg))
    return lam0 * ratio


@njit(parallel=True, cache=True)
def _solve_yu_altschul_batch_cpu_nb(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat,
    rvq_cb, b62, aa_bg, lam0: float, is_protein: bool, rvq_lut,
) -> np.ndarray:
    P = pair_q_idx.shape[0]
    has_t3 = t_3di_flat.shape[0] == t_aa_flat.shape[0]
    out = np.empty(P, dtype=np.float32)
    for k in prange(P):
        si = pair_q_idx[k]; ti = pair_t_idx[k]
        qs = q_offsets[si] + pair_q_off[k]; qe = qs + pair_q_len[k]
        ts = t_offsets[ti]; te = t_offsets[ti + 1]; Lt = te - ts
        if Lt <= 0 or qe <= qs:
            out[k] = lam0; continue
        t_pssm = np.empty((Lt, 20), dtype=np.float32)
        n_valid_t = 0
        for j in range(Lt):
            ta = int(t_aa_flat[ts + j])
            if ta >= 20: continue
            rg = float(rvq_lut[(int(t_3di_flat[ts + j]) >> 5) & 7]) if has_t3 else 1.0
            rc = int(t_rvq_flat[ts + j])
            r0 = rc & 15; r1 = (rc >> 4) & 15; r2 = (rc >> 8) & 15; r3 = (rc >> 12) & 15
            for a in range(20):
                t_pssm[n_valid_t, a] = b62[ta, a] + rg * (rvq_cb[0, r0, a] + rvq_cb[1, r1, a] + rvq_cb[2, r2, a] + rvq_cb[3, r3, a])
            n_valid_t += 1
        if n_valid_t <= 0:
            out[k] = lam0; continue
        t_pssm = t_pssm[:n_valid_t]
        out[k] = solve_yu_altschul_lambda(q_aa_flat[qs:qe], t_pssm, aa_bg, lam0, is_protein)
    return out


def solve_yu_altschul_batch_cpu(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, t_offsets, t_aa_flat, t_rvq_flat,
    rvq_cb, b62, aa_bg, lam0: float, is_protein: bool = False,
    t_3di_flat: np.ndarray | None = None,
) -> np.ndarray:
    t3_nb = t_3di_flat if (t_3di_flat is not None and len(t_3di_flat) == len(t_aa_flat)) else np.empty(0, dtype=np.uint8)
    return _solve_yu_altschul_batch_cpu_nb(
        pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, t_offsets, t_aa_flat, t3_nb, t_rvq_flat,
        rvq_cb, b62, aa_bg, float(lam0), bool(is_protein), _ACTIVE_MGF_RVQ_LUT,
    )


_SCALAR_ROOT_CACHE: dict[tuple, float] = {}


def _product_mgf_root(pi_qa, pi_ta, b62, pi_q3, pi_t3, m3di_sh, al: float) -> float:
    key = (
        "prod", float(al),
        np.ascontiguousarray(pi_qa, dtype=np.float64).tobytes(),
        np.ascontiguousarray(pi_ta, dtype=np.float64).tobytes(),
        np.ascontiguousarray(b62, dtype=np.float64).tobytes(),
        np.ascontiguousarray(pi_q3, dtype=np.float64).tobytes(),
        np.ascontiguousarray(pi_t3, dtype=np.float64).tobytes(),
        np.ascontiguousarray(m3di_sh, dtype=np.float64).tobytes(),
    )
    cached = _SCALAR_ROOT_CACHE.get(key)
    if cached is not None:
        return cached
    val = _product_mgf_root_uncached(pi_qa, pi_ta, b62, pi_q3, pi_t3, m3di_sh, al)
    if len(_SCALAR_ROOT_CACHE) >= 256:
        _SCALAR_ROOT_CACHE.clear()
    _SCALAR_ROOT_CACHE[key] = val
    return val


def _product_mgf_root_uncached(pi_qa, pi_ta, b62, pi_q3, pi_t3, m3di_sh, al: float) -> float:
    om = 1.0 - al; ea = 0.0; e3 = 0.0
    for a in range(20):
        for b in range(20):
            ea += pi_qa[a] * pi_ta[b] * b62[a, b]
            e3 += pi_q3[a] * pi_t3[b] * m3di_sh[a, b]
    if om * ea + al * e3 >= -1e-6: return 0.05
    lo = 0.02; hi = 3.0
    for _ in range(36):
        mid = 0.5 * (lo + hi); ma = 0.0; m3 = 0.0
        for a in range(20):
            for b in range(20):
                ma += pi_qa[a] * pi_ta[b] * math.exp(mid * om * b62[a, b])
                m3 += pi_q3[a] * pi_t3[b] * math.exp(mid * al * m3di_sh[a, b])
        if ma * m3 > 1.0: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)


# Reference roots outside the pair loops are scalar, one per background.
# Only the Numba pair loop needs a compiled specialization.
_product_mgf_root_nb = njit(cache=True)(_product_mgf_root_uncached)


@njit(parallel=True, cache=True)
def solve_joint_product_mgf_ya_batch(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di, aa_bg_f64, bg3_f64, is_protein=False,
):
    """Exact ungated continuous Product-MGF compositional adjustment for the joint channel.
    Uses pair-specific Dirichlet-shrunk AA (pqa, pta) and 3Di (pq3, pt3) compositions
    and the exact DP bidirectional compositional bias `mean_bias` (no duplicate 0.5 scaling).
    """
    P = pair_q_idx.shape[0]
    out = np.ones(P, dtype=np.float32)
    has_tb = t_bias_flat.shape[0] == t_3di_flat.shape[0]

    N_G = 59  # alpha in [0.00, 0.58] step 0.01
    lam_bg_lut = np.empty(N_G, dtype=np.float64)
    exp_a_lut = np.empty((N_G, 20, 20), dtype=np.float64)
    exp3_lut = np.empty((N_G, 20, 20), dtype=np.float64)
    for gi in range(N_G):
        al_g = 0.01 * gi
        lb = _product_mgf_root_nb(aa_bg_f64, aa_bg_f64, b62, bg3_f64, bg3_f64, m3di, al_g)
        lam_bg_lut[gi] = lb
        for a in range(20):
            for b in range(20):
                va = lb * (1.0 - al_g) * float(b62[a, b])
                if va > 25.0: va = 25.0
                exp_a_lut[gi, a, b] = math.exp(va)
                v3 = lb * al_g * float(m3di[a, b])
                if v3 > 25.0: v3 = 25.0
                exp3_lut[gi, a, b] = math.exp(v3)

    for k in prange(P):
        si = int(pair_q_idx[k]); ti = int(pair_t_idx[k])
        qs = int(q_offsets[si]) + int(pair_q_off[k]); Lq = int(pair_q_len[k])
        ts = int(t_offsets[ti]); te = int(t_offsets[ti + 1]); Lt = te - ts
        if Lt <= 0 or Lq <= 0: continue

        step_p = 1 if is_protein else 3
        if is_protein:
            best_ph = 0
        else:
            best_ph = 0; best_al = -1.0
            for ph in range(3):
                s_al = 0.0
                for pos in range(ph, Lq, 3):
                    if int(q_aa_flat[qs + pos]) < 20:
                        s_al += float(q_alpha_flat[qs + pos])
                if s_al > best_al: best_al = s_al; best_ph = ph

        qa_cnt = np.zeros(20, dtype=np.float64)
        q3_cnt = np.zeros(20, dtype=np.float64)
        q_n = 0.0; al_sum = 0.0; qb_sum = 0.0
        for pos in range(best_ph, Lq, step_p):
            p = qs + pos
            qa_i = int(q_aa_flat[p])
            if qa_i < 20:
                qa_cnt[qa_i] += 1.0
                q3_v = int(q_3di_flat[p]) & 0x1F
                if q3_v < 20:
                    q3_cnt[q3_v] += 1.0
                q_n += 1.0
                al_sum += float(q_alpha_flat[p])
                qb_sum += float(q_bias_flat[p])
        if q_n <= 0.0: continue

        bq = math.sqrt(q_n) / (q_n + math.sqrt(q_n))
        pqa = np.empty(20, dtype=np.float64); pq3 = np.empty(20, dtype=np.float64)
        for a in range(20):
            pqa[a] = (1.0 - bq) * (qa_cnt[a] / q_n) + bq * aa_bg_f64[a]
            pq3[a] = (1.0 - bq) * (q3_cnt[a] / q_n) + bq * bg3_f64[a]

        ta_cnt = np.zeros(20, dtype=np.float64)
        t3_cnt = np.zeros(20, dtype=np.float64)
        t_n = 0.0; tb_sum = 0.0
        for j in range(ts, te):
            ta_i = int(t_aa_flat[j])
            if ta_i < 20:
                ta_cnt[ta_i] += 1.0
                t3_s = int(t_3di_flat[j]) & 0x1F
                if t3_s < 20: t3_cnt[t3_s] += 1.0
                t_n += 1.0
                if has_tb: tb_sum += float(t_bias_flat[j]) * 0.02
        if t_n <= 0.0: continue

        bt = math.sqrt(t_n) / (t_n + math.sqrt(t_n))
        pta = np.empty(20, dtype=np.float64); pt3 = np.empty(20, dtype=np.float64)
        for a in range(20):
            pta[a] = (1.0 - bt) * (ta_cnt[a] / t_n) + bt * aa_bg_f64[a]
            pt3[a] = (1.0 - bt) * (t3_cnt[a] / t_n) + bt * bg3_f64[a]

        al_bar = min(0.58, max(0.0, al_sum / q_n))
        gi = int(round(al_bar * 100.0))
        if gi < 0: gi = 0
        elif gi >= N_G: gi = N_G - 1
        al_g = 0.01 * gi
        lam_bg_al = lam_bg_lut[gi]

        # Exact DP compositional bias subtracted from m3di: 0.5*(qb + tb) if has_tb else qb!
        mean_bias = (0.5 * (qb_sum / q_n + tb_sum / t_n)) if has_tb else (qb_sum / q_n)

        ma_raw = 0.0; m3_raw = 0.0
        for a in range(20):
            pa_q = pqa[a]; p3_q = pq3[a]
            for b in range(20):
                ma_raw += pa_q * pta[b] * exp_a_lut[gi, a, b]
                m3_raw += p3_q * pt3[b] * exp3_lut[gi, a, b]
        mgf_at_bg = ma_raw * m3_raw * math.exp(-lam_bg_al * al_g * mean_bias)
        if mgf_at_bg <= 1.0: continue

        m_sh = m3di - mean_bias
        lam_qt = _product_mgf_root_nb(pqa, pta, b62, pq3, pt3, m_sh, al_g)
        out[k] = min(1.0, max(0.30, lam_qt / max(0.05, lam_bg_al)))
    return out


@njit(parallel=True, cache=True)
def _pair_log_area_numba(
    pqi: np.ndarray, ptl: np.ndarray, qn: np.ndarray,
    N_db: float, n_t: int, K_cur: float, inv_h: float, is_protein: bool,
) -> np.ndarray:
    P = pqi.shape[0]
    out = np.empty(P, dtype=np.float64)
    n_str = 1.0 if is_protein else 2.0
    for k in prange(P):
        ql = qn[pqi[k]]
        L_fr = max(1.0, ql if is_protein else (ql / 3.0))
        lh = max(0.0, math.log(max(1.0, K_cur * (n_str * L_fr) * N_db)) * inv_h)
        lq_e = n_str * _smooth_eff_len(L_fr, lh) * float(n_t)
        lt_e = _smooth_eff_len(max(1.0, ptl[k]), lh)
        out[k] = math.log(max(1e-12, lq_e * lt_e))
    return out


class EValueCalibrator:
    """Altschul-Gish edge-corrected Gumbel EVD calibrator (robust Gumbel IQR order-statistic estimator)."""

    def __init__(
        self, lam0: float = 0.89, K0: float = 0.18, fs_pen: float = 4.2,
        h_entropy: float = BLOSUM62_REL_ENTROPY_NATS,
        lam_rev: float | None = None, K_rev: float | None = None,
    ):
        self.lam0 = float(lam0)
        self.K0 = float(K0)
        self.fs_pen = float(fs_pen)
        self.h_entropy = float(h_entropy)
        self.lam_rev = float(lam0 if lam_rev is None else lam_rev)
        self.K_rev = float(K0 if K_rev is None else K_rev)

    def fit_from_null_scores(
        self, null_max_scores: np.ndarray, q_nt_lens: np.ndarray,
        db_total_aa: int, db_n_targets: int = 100, is_protein: bool = False,
    ) -> "EValueCalibrator":
        """Exact Gumbel upper-quantile (Q50/Q90) order-statistic estimator.
        Uses 100% of null draws without post-hoc tail trimming; anchoring lambda on Q50/Q90
        avoids left-tail censoring distortion while keeping a 10% right-tail breakdown point.
        """
        s = np.asarray(null_max_scores, dtype=np.float64)
        qn = np.asarray(q_nt_lens, dtype=np.float64)
        y50 = -math.log(-math.log(0.50))
        y90 = -math.log(-math.log(0.90))
        dy = y90 - y50  # ln(ln(2) / ln(10/9)) = 1.8838624...
        lam = max(0.08, min(1.50, self.lam0))
        K_cur = max(1e-10, self.K0)
        for _ in range(16):
            areas = np.array([
                edge_corrected_area(float(ql), float(db_total_aa), db_n_targets, K_cur, self.h_entropy, is_protein)
                for ql in qn
            ], dtype=np.float64)
            u = s - np.log(np.maximum(1.0, areas)) / lam
            q50, q90 = np.quantile(u, [0.50, 0.90])
            lam = max(0.08, min(1.50, dy / max(1e-6, float(q90 - q50))))
            mu_u = float(q50) - y50 / lam
            K_cur = math.exp(lam * mu_u)
        self.lam0 = float(lam)
        self.K0 = float(K_cur)
        return self

    def fit_from_null_pairs_per_target(
        self, n_queries: int, pair_qi: np.ndarray, pair_z: np.ndarray, pair_tlen: np.ndarray,
        q_nt_lens: np.ndarray, db_total_aa: int, db_n_targets: int, is_protein: bool = False,
    ) -> "EValueCalibrator":
        """Exact upper-half (U >= median) conditional Gumbel MLE for per-target Bonferroni E-values.

        Conditioning on U >= Q50 eliminates left-tail z=0 censoring bias while fitting the full upper
        tail without an arbitrary upper-quantile choice (exact closed-form K = ln(2) * exp(lam * Q50)).
        """
        Nq = int(n_queries)
        if Nq <= 0 or len(pair_qi) == 0:
            return self
        pqi = np.ascontiguousarray(pair_qi, dtype=np.int64)
        pz = np.ascontiguousarray(pair_z, dtype=np.float64)
        ptl = np.ascontiguousarray(pair_tlen, dtype=np.float64)
        qn = np.ascontiguousarray(q_nt_lens, dtype=np.float64)
        n_t = max(1, int(db_n_targets))
        N_db = max(1.0, float(db_total_aa))
        inv_h = 1.0 / max(1e-6, self.h_entropy)
        ln2 = math.log(2.0)
        lam = max(0.08, min(1.50, self.lam0))
        K_cur = max(1e-10, self.K0)
        for _ in range(12):
            log_area = _pair_log_area_numba(pqi, ptl, qn, N_db, n_t, K_cur, inv_h, is_protein)
            cand_u = pz - log_area / lam
            u = np.full(Nq, -np.inf, dtype=np.float64)
            np.maximum.at(u, pqi, cand_u)
            no_hit = ~np.isfinite(u)
            if np.any(no_hit):
                u[no_hit] = np.array([
                    -math.log(max(1.0, edge_corrected_area(float(qn[i]), N_db, n_t, K_cur, self.h_entropy, is_protein))) / lam
                    for i in np.nonzero(no_hit)[0]
                ], dtype=np.float64)
            q50 = float(np.median(u))
            x = u[u >= q50] - q50
            if len(x) < 4 or float(np.max(x)) <= 1e-8:
                break
            sx = float(np.sum(x))
            nx = float(len(x))
            best_ll = -1e30
            best_lam = lam
            for lt in np.linspace(0.08, 1.40, 133):
                ll = nx * math.log(float(lt)) - float(lt) * sx - ln2 * float(np.sum(np.exp(-float(lt) * x)))
                if ll > best_ll:
                    best_ll = ll
                    best_lam = float(lt)
            for lt in np.linspace(max(0.08, best_lam - 0.015), min(1.40, best_lam + 0.015), 31):
                ll = nx * math.log(float(lt)) - float(lt) * sx - ln2 * float(np.sum(np.exp(-float(lt) * x)))
                if ll > best_ll:
                    best_ll = ll
                    best_lam = float(lt)
            lam = best_lam
            K_cur = ln2 * math.exp(lam * q50)
        self.lam0 = float(lam)
        self.K0 = float(K_cur)
        return self
    def fit_rev_pairwise_mle(
        self, rev_scores_2d: np.ndarray, q_nt_lens: np.ndarray, t_aa_lens: np.ndarray, is_protein: bool = False,
    ) -> "EValueCalibrator":
        """Exact untrimmed Gumbel MLE on pairwise (Q, rev(T)) scores for unbiased Layer-3 null medians."""
        s = np.asarray(rev_scores_2d, dtype=np.float64).ravel()
        qn = np.repeat(np.asarray(q_nt_lens, dtype=np.float64), len(t_aa_lens))
        tl = np.tile(np.asarray(t_aa_lens, dtype=np.float64), len(q_nt_lens))
        step = max(1, len(s) // 6000)
        while step > 1 and math.gcd(step, len(t_aa_lens)) != 1:
            step += 1
        s_sub = s[::step]; q_sub = qn[::step]; t_sub = tl[::step]
        K_cur = 0.05; best_lam = 0.85
        for _ in range(5):
            areas = np.array([
                edge_corrected_area(float(q_sub[i]), float(t_sub[i]), 1, K_cur, self.h_entropy, is_protein)
                for i in range(len(s_sub))
            ], dtype=np.float64)
            best_ll = -1e30
            for lam in np.linspace(0.10, 1.50, 141):
                z = areas * np.exp(-lam * s_sub)
                K_hat = float(len(s_sub)) / max(1e-30, float(np.sum(z)))
                ll = float(np.sum(np.log(max(1e-30, K_hat * lam)) + np.log(areas) - lam * s_sub - K_hat * z))
                if ll > best_ll: best_ll = ll; best_lam = float(lam)
            K_cur = float(len(s_sub)) / max(1e-30, float(np.sum(areas * np.exp(-best_lam * s_sub))))
        self.lam_rev = float(best_lam)
        self.K_rev = float(K_cur)
        return self

    def expected_null_median(self, q_len: float, t_aa_len: float, is_protein: bool = False) -> float:
        area_pair = edge_corrected_area(float(q_len), float(t_aa_len), 1, self.K_rev, self.h_entropy, is_protein)
        return max(0.0, (math.log(max(1e-12, self.K_rev * area_pair)) - math.log(math.log(2.0))) / self.lam_rev)

    def compute_evalue(
        self, raw_score: float, q_nt_len: int, db_total_aa: int,
        tau_lr: float = 1.0, lam_ya: float | None = None, rev_score: float = 0.0,
        t_aa_len: int = 200, db_n_targets: int = 1, is_protein: bool = False,
    ) -> tuple[float, float]:
        lam_markov = self.lam0 / math.sqrt(max(1.0, tau_lr))
        lam_final = lam_markov if lam_ya is None else (lam_ya / math.sqrt(max(1.0, tau_lr)))
        mu_rev = self.expected_null_median(float(q_nt_len), float(t_aa_len), is_protein)
        delta_rev = max(0.0, rev_score - mu_rev)
        score_corr = max(0.0, raw_score - delta_rev)
        area = pair_edge_corrected_area(float(q_nt_len), float(t_aa_len), float(db_total_aa), db_n_targets, self.K0, self.h_entropy, is_protein)
        ex = lam_final * score_corr
        ev = 0.0 if ex > _EXP_UNDERFLOW else (self.K0 * area * math.exp(-ex))
        bitscore = (ex - math.log(max(1e-30, self.K0))) / math.log(2.0)
        return ev, max(0.0, bitscore)

    def to_dict(self) -> dict:
        return {
            "lam0": self.lam0, "K0": self.K0, "fs_pen": self.fs_pen, "h_entropy": self.h_entropy,
            "lam_rev": self.lam_rev, "K_rev": self.K_rev,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EValueCalibrator":
        return cls(
            lam0=d["lam0"], K0=d["K0"], fs_pen=d.get("fs_pen", 4.2),
            h_entropy=d.get("h_entropy", BLOSUM62_REL_ENTROPY_NATS),
            lam_rev=d.get("lam_rev"), K_rev=d.get("K_rev"),
        )


from ._native_loader import load_native_cpu_lib as _load_cpu_lib

_EV_CPP_LIB = None
_lib = _load_cpu_lib()
if _lib is not None:
    try:
        if hasattr(_lib, "solve_yu_altschul_batch_cpp") and hasattr(_lib, "solve_joint_product_mgf_ya_cpp"):
            _lib.solve_yu_altschul_batch_cpp.argtypes = [
                _ctypes.c_int32,
                _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p,
                _ctypes.c_void_p, _ctypes.c_void_p,
                _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p,
                _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p,
                _ctypes.c_float, _ctypes.c_int32, _ctypes.c_void_p,
            ]
            _lib.solve_yu_altschul_batch_cpp.restype = None
            _lib.solve_joint_product_mgf_ya_cpp.argtypes = [
                _ctypes.c_int32,
                _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p,
                _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p,
                _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p,
                _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p,
                _ctypes.c_int32, _ctypes.c_void_p,
            ]
            _lib.solve_joint_product_mgf_ya_cpp.restype = None
            _EV_CPP_LIB = _lib
    except OSError:
        _EV_CPP_LIB = None


_LAM_GRID_EVO = np.geomspace(0.15, 2.20, 44).astype(np.float64)
_LAM_GRID_JNT = np.geomspace(0.15, 2.80, 44).astype(np.float64)


def _mgf_root_20x20_exact(pi_a: np.ndarray, pi_b: np.ndarray, mat: np.ndarray) -> float:
    key = (
        "20x20",
        np.ascontiguousarray(pi_a, dtype=np.float64).tobytes(),
        np.ascontiguousarray(pi_b, dtype=np.float64).tobytes(),
        np.ascontiguousarray(mat, dtype=np.float64).tobytes(),
    )
    cached = _SCALAR_ROOT_CACHE.get(key)
    if cached is not None:
        return cached
    val = _mgf_root_20x20_exact_uncached(pi_a, pi_b, mat)
    if len(_SCALAR_ROOT_CACHE) >= 256:
        _SCALAR_ROOT_CACHE.clear()
    _SCALAR_ROOT_CACHE[key] = val
    return val


def _mgf_root_20x20_exact_uncached(pi_a: np.ndarray, pi_b: np.ndarray, mat: np.ndarray) -> float:
    e = 0.0
    for a in range(20):
        for b in range(20):
            e += pi_a[a] * pi_b[b] * float(mat[a, b])
    if e >= -1e-6:
        return 0.05
    lo = 0.02
    hi = 3.0
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        m = 0.0
        for a in range(20):
            for b in range(20):
                v = mid * float(mat[a, b])
                if v > 25.0:
                    v = 25.0
                m += pi_a[a] * pi_b[b] * math.exp(v)
        if m > 1.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


@njit(cache=True)
def _quad_log_mgf_root(x0: float, y0: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Exact root in [x0, x1] of the 3-point quadratic through (x0,y0),(x1,y1),(x2,y2) where y0<=0<y1."""
    u0 = x0 - x1
    u2 = x2 - x1
    d0 = (y0 - y1) / u0
    d2 = (y2 - y1) / u2
    a = (d2 - d0) / (u2 - u0)
    b = d0 - a * u0
    c = y1
    if abs(a) < 1e-12:
        return x1 - c / max(1e-15, abs(b)) * (1.0 if b >= 0.0 else -1.0)
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return x0 + (-y0 / max(1e-15, y1 - y0)) * (x1 - x0)
    sq = math.sqrt(disc)
    r1 = (-b + sq) / (2.0 * a)
    r2 = (-b - sq) / (2.0 * a)
    if u0 <= r1 <= 0.0:
        return x1 + r1
    if u0 <= r2 <= 0.0:
        return x1 + r2
    return x0 + (-y0 / max(1e-15, y1 - y0)) * (x1 - x0)


_ACTIVE_MGF_RVQ_LUT = np.ones(8, dtype=np.float32)


def set_mgf_rvq_conf_lut(lut8: np.ndarray | None) -> np.ndarray:
    """Set the active 8-entry target-confidence RVQ shrinkage LUT for CPU/GPU Layer-2 MGF."""
    global _ACTIVE_MGF_RVQ_LUT
    arr = np.ones(8, dtype=np.float32) if lut8 is None else np.ascontiguousarray(lut8, dtype=np.float32).reshape(8)
    _ACTIVE_MGF_RVQ_LUT = arr
    from ._host_arrays import lib as _arr_lib, ptr as _arr_ptr
    if _arr_lib is not None and hasattr(_arr_lib, "set_rvq_conf_lut_cpp"):
        _arr_lib.set_rvq_conf_lut_cpp(_arr_ptr(arr))
    return arr

@njit(parallel=True, cache=True)
def _precompute_target_evo_mgf(uniq_t, t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, rvq_cb, b62, aa_bg, lam_grid, rvq_lut):
    U = uniq_t.shape[0]
    G = lam_grid.shape[0]
    bg_col = np.zeros((20, G), dtype=np.float64)
    for g in range(G):
        lg = lam_grid[g]
        for a in range(20):
            s = 0.0
            for b in range(20):
                v = lg * float(b62[b, a])
                if v > 25.0:
                    v = 25.0
                s += float(aa_bg[b]) * math.exp(v)
            bg_col[a, g] = s
    E_T = np.empty((U, 20, G), dtype=np.float64)
    for u in prange(U):
        ti = int(uniq_t[u])
        ts = int(t_offsets[ti])
        te = int(t_offsets[ti + 1])
        acc = np.zeros((20, G), dtype=np.float64)
        n_v = 0.0
        for j in range(ts, te):
            ta = int(t_aa_flat[j])
            if ta >= 20:
                continue
            n_v += 1.0
            rc = int(t_rvq_flat[j])
            r0 = rc & 15
            r1 = (rc >> 4) & 15
            r2 = (rc >> 8) & 15
            r3 = (rc >> 12) & 15
            rg = float(rvq_lut[(int(t_3di_flat[j]) >> 5) & 7]) if t_3di_flat.shape[0] == t_aa_flat.shape[0] else 1.0
            for a in range(20):
                s_ja = float(b62[ta, a]) + rg * (
                    float(rvq_cb[0, r0, a])
                    + float(rvq_cb[1, r1, a])
                    + float(rvq_cb[2, r2, a])
                    + float(rvq_cb[3, r3, a])
                )
                for g in range(G):
                    v = lam_grid[g] * s_ja
                    if v > 25.0:
                        v = 25.0
                    acc[a, g] += math.exp(v)
        if n_v <= 0.0:
            for a in range(20):
                for g in range(G):
                    E_T[u, a, g] = bg_col[a, g]
        else:
            st = math.sqrt(max(1.0, n_v))
            bt = st / (n_v + st)
            inv_n = (1.0 - bt) / n_v
            for a in range(20):
                for g in range(G):
                    E_T[u, a, g] = inv_n * acc[a, g] + bt * bg_col[a, g]
    return E_T


@njit(parallel=True, cache=True)
def _solve_evo_two_sided_quad(
    pair_q_idx, pair_t_inv, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, E_T, aa_bg, lam_grid, lam_ref, lam0, is_protein,
):
    P = pair_q_idx.shape[0]
    G = lam_grid.shape[0]
    out = np.empty(P, dtype=np.float32)
    for k in prange(P):
        si = int(pair_q_idx[k])
        u = int(pair_t_inv[k])
        qs = int(q_offsets[si]) + int(pair_q_off[k])
        qe = qs + int(pair_q_len[k])
        if qe <= qs:
            out[k] = lam0
            continue
        q_cnt = np.zeros(20, dtype=np.float64)
        n_q = 0.0
        for i in range(qs, qe):
            a = int(q_aa_flat[i])
            if a < 20:
                q_cnt[a] += 1.0
                n_q += 1.0
        if n_q <= 0.0:
            out[k] = lam0
            continue
        l_eff_q = n_q if is_protein else (n_q / 3.0)
        sq = math.sqrt(max(1.0, l_eff_q))
        bq = sq / (l_eff_q + sq)
        pi_q = np.empty(20, dtype=np.float64)
        for a in range(20):
            pi_q[a] = (1.0 - bq) * (q_cnt[a] / n_q) + bq * float(aa_bg[a])
        ms = np.empty(G, dtype=np.float64)
        for g in range(G):
            s = 0.0
            for a in range(20):
                s += pi_q[a] * E_T[u, a, g]
            ms[g] = s
        if ms[0] > 1.0:
            lam_star = lam_grid[0] * 0.5
        else:
            lam_star = lam_grid[G - 1]
            for g in range(1, G):
                if ms[g] > 1.0:
                    y0 = math.log(max(ms[g - 1], 1e-15))
                    y1 = math.log(max(ms[g], 1e-15))
                    if g + 1 < G:
                        y2 = math.log(max(ms[g + 1], 1e-15))
                        lam_star = _quad_log_mgf_root(lam_grid[g - 1], y0, lam_grid[g], y1, lam_grid[g + 1], y2)
                    elif g - 2 >= 0:
                        ym = math.log(max(ms[g - 2], 1e-15))
                        lam_star = _quad_log_mgf_root(lam_grid[g - 1], y0, lam_grid[g], y1, lam_grid[g - 2], ym)
                    else:
                        lam_star = lam_grid[g - 1] + (-y0 / max(1e-15, y1 - y0)) * (lam_grid[g] - lam_grid[g - 1])
                    break
        out[k] = lam0 * max(0.05, lam_star / lam_ref)
    return out


@njit(cache=True)
def _seq_rho_lags_nw(arr, start: int, length: int, step: int, K_max: int):
    """Normalized lag-1..K_max discrete state autocorrelation (zero tuning constants)."""
    rho = np.zeros(K_max, dtype=np.float64)
    n_res = (length + step - 1) // step if step > 1 else length
    if n_res < 6 or K_max <= 0:
        return rho
    cnt = np.zeros(20, dtype=np.float64)
    n_v = 0.0
    for idx in range(n_res):
        v = int(arr[start + idx * step]) & 0x1F
        if v < 20:
            cnt[v] += 1.0
            n_v += 1.0
    if n_v < 6.0:
        return rho
    p_rand = 0.0
    for a in range(20):
        pa = cnt[a] / n_v
        p_rand += pa * pa
    denom = max(1e-6, 1.0 - p_rand)
    mk = min(K_max, n_res // 2)
    for lag in range(1, mk + 1):
        m = 0.0
        tot = 0.0
        for idx in range(n_res - lag):
            v1 = int(arr[start + idx * step]) & 0x1F
            v2 = int(arr[start + (idx + lag) * step]) & 0x1F
            if v1 < 20 and v2 < 20:
                tot += 1.0
                if v1 == v2:
                    m += 1.0
        if tot >= 4.0:
            r = (m / tot - p_rand) / denom
            if r > 0.0:
                rho[lag - 1] = r
    return rho


@njit(parallel=True, cache=True)
def compute_symmetric_bartlett_tau_3di_pairs(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_3di_flat, t_offsets, t_3di_flat, is_protein: bool,
) -> np.ndarray:
    """Exact symmetric pairwise Bartlett 3Di variance factor with Newey-West bandwidth."""
    P = pair_q_idx.shape[0]
    out = np.ones(P, dtype=np.float32)
    step = 1 if is_protein else 3
    for k in prange(P):
        si = int(pair_q_idx[k])
        ti = int(pair_t_idx[k])
        qs = int(q_offsets[si]) + int(pair_q_off[k])
        Lq = int(pair_q_len[k])
        ts = int(t_offsets[ti])
        Lt = int(t_offsets[ti + 1]) - ts
        nq = (Lq + step - 1) // step if step > 1 else Lq
        n_min = min(nq, Lt)
        if n_min < 6:
            continue
        # Automatic Newey-West / Andrews Bartlett lag bandwidth: floor(4 * (n / 100)^(2/9))
        K_bw = max(1, int(4.0 * ((float(n_min) / 100.0) ** (2.0 / 9.0))))
        rq = _seq_rho_lags_nw(q_3di_flat, qs, Lq, step, K_bw)
        rt = _seq_rho_lags_nw(t_3di_flat, ts, Lt, 1, K_bw)
        tau = 1.0
        for lag in range(K_bw):
            w = 1.0 - float(lag + 1) / float(K_bw + 1)
            tau += 2.0 * w * rq[lag] * rt[lag]
        out[k] = tau
    return out


@njit(parallel=True, cache=True)
def _precompute_target_joint_mgf(
    uniq_t, t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat,
    rvq_cb, b62, aa_bg, bg3, al: float, lam_grid, rvq_lut,
):
    U = uniq_t.shape[0]
    G = lam_grid.shape[0]
    om = 1.0 - al
    has_tb = t_bias_flat.shape[0] == t_3di_flat.shape[0]
    has_rvq = (t_rvq_flat.shape[0] == t_aa_flat.shape[0]) and (rvq_cb.shape[0] == 4)
    bg_aa = np.zeros((20, G), dtype=np.float64)
    for g in range(G):
        lg_a = om * lam_grid[g]
        for a in range(20):
            s = 0.0
            for b in range(20):
                v = lg_a * float(b62[b, a])
                if v > 25.0:
                    v = 25.0
                s += float(aa_bg[b]) * math.exp(v)
            bg_aa[a, g] = s
    E_Ta = np.empty((U, 20, G), dtype=np.float64)
    P_T3 = np.empty((U, 20, G), dtype=np.float64)
    for u in prange(U):
        ti = int(uniq_t[u])
        ts = int(t_offsets[ti])
        te = int(t_offsets[ti + 1])
        acc_a = np.zeros((20, G), dtype=np.float64)
        acc_3 = np.zeros((20, G), dtype=np.float64)
        n_v = 0.0
        for j in range(ts, te):
            ta = int(t_aa_flat[j])
            if ta >= 20:
                continue
            n_v += 1.0
            t3 = int(t_3di_flat[j]) & 0x1F
            tb = (float(t_bias_flat[j]) * 0.02) if has_tb else 0.0
            for g in range(G):
                vb = (-0.5 * al * lam_grid[g] * tb) if has_tb else 0.0
                if vb > 25.0:
                    vb = 25.0
                elif vb < -25.0:
                    vb = -25.0
                if t3 < 20:
                    acc_3[t3, g] += math.exp(vb)
            if has_rvq:
                rg = float(rvq_lut[(int(t_3di_flat[j]) >> 5) & 7])
                rc = int(t_rvq_flat[j])
                r0 = rc & 15
                r1 = (rc >> 4) & 15
                r2 = (rc >> 8) & 15
                r3 = (rc >> 12) & 15
                for a in range(20):
                    s_ja = float(b62[ta, a]) + rg * (
                        float(rvq_cb[0, r0, a])
                        + float(rvq_cb[1, r1, a])
                        + float(rvq_cb[2, r2, a])
                        + float(rvq_cb[3, r3, a])
                    )
                    for g in range(G):
                        v = om * lam_grid[g] * s_ja
                        if v > 25.0:
                            v = 25.0
                        acc_a[a, g] += math.exp(v)
            else:
                for a in range(20):
                    s_ja = float(b62[ta, a])
                    for g in range(G):
                        v = om * lam_grid[g] * s_ja
                        if v > 25.0:
                            v = 25.0
                        acc_a[a, g] += math.exp(v)
        if n_v <= 0.0:
            for a in range(20):
                for g in range(G):
                    E_Ta[u, a, g] = bg_aa[a, g]
                    P_T3[u, a, g] = bg3[a]
        else:
            st = math.sqrt(max(1.0, n_v))
            bt = st / (n_v + st)
            inv_n = (1.0 - bt) / n_v
            for a in range(20):
                for g in range(G):
                    E_Ta[u, a, g] = inv_n * acc_a[a, g] + bt * bg_aa[a, g]
                    P_T3[u, a, g] = inv_n * acc_3[a, g] + bt * bg3[a]
    return E_Ta, P_T3


@njit(parallel=True, cache=True)
def _precompute_query_joint_mgf(
    uq_idx, uq_off, uq_len,
    q_offsets, q_aa_flat, q_3di_flat, q_prof_flat, q_bias_flat, has_prof: bool, has_tb: bool,
    m3di, aa_bg, bg3, al: float, inv_prof_scale: float, lam_grid, is_protein: bool,
):
    UQ = uq_idx.shape[0]
    G = lam_grid.shape[0]
    PI_Q = np.zeros((UQ, 20), dtype=np.float64)
    E_Q3 = np.zeros((UQ, 20, G), dtype=np.float64)
    Q_OK = np.zeros(UQ, dtype=np.uint8)
    bg_3 = np.zeros((20, G), dtype=np.float64)
    for g in range(G):
        lg3 = al * lam_grid[g]
        for c in range(20):
            s = 0.0
            for d in range(20):
                v = lg3 * float(m3di[d, c])
                if v > 25.0:
                    v = 25.0
                s += float(bg3[d]) * math.exp(v)
            bg_3[c, g] = s
    qb_mult = 0.5 if has_tb else 1.0
    step_p = 1 if is_protein else 3
    for qi in prange(UQ):
        si = int(uq_idx[qi])
        qs = int(q_offsets[si]) + int(uq_off[qi])
        Lq = int(uq_len[qi])
        if Lq <= 0:
            continue
        qa_cnt = np.zeros(20, dtype=np.float64)
        e_q3 = np.zeros((20, G), dtype=np.float64)
        n_q = 0.0
        for pos in range(0, Lq, step_p):
            p = qs + pos
            qa_i = int(q_aa_flat[p])
            if qa_i >= 20:
                continue
            n_q += 1.0
            qa_cnt[qa_i] += 1.0
            qb = qb_mult * float(q_bias_flat[p])
            if has_prof:
                for c in range(20):
                    s3 = float(q_prof_flat[p, c]) * inv_prof_scale - qb
                    for g in range(G):
                        v = al * lam_grid[g] * s3
                        if v > 25.0:
                            v = 25.0
                        elif v < -25.0:
                            v = -25.0
                        e_q3[c, g] += math.exp(v)
            else:
                q3i = int(q_3di_flat[p]) & 0x1F
                for c in range(20):
                    s3 = (float(m3di[q3i, c]) if q3i < 20 else 0.0) - qb
                    for g in range(G):
                        v = al * lam_grid[g] * s3
                        if v > 25.0:
                            v = 25.0
                        elif v < -25.0:
                            v = -25.0
                        e_q3[c, g] += math.exp(v)
        if n_q <= 0.0:
            continue
        sq = math.sqrt(max(1.0, n_q))
        bq = sq / (n_q + sq)
        inv_n = (1.0 - bq) / n_q
        for a in range(20):
            PI_Q[qi, a] = (1.0 - bq) * (qa_cnt[a] / n_q) + bq * float(aa_bg[a])
            for g in range(G):
                E_Q3[qi, a, g] = inv_n * e_q3[a, g] + bq * bg_3[a, g]
        Q_OK[qi] = 1
    return PI_Q, E_Q3, Q_OK


@njit(parallel=True, cache=True)
def _solve_joint_two_sided_quad_factored(
    pair_q_inv, pair_t_inv, PI_Q, E_Q3, Q_OK, E_Ta, P_T3, lam_grid, lam_ref: float,
):
    P = pair_q_inv.shape[0]
    G = lam_grid.shape[0]
    out = np.ones(P, dtype=np.float32)
    for k in prange(P):
        uq = int(pair_q_inv[k])
        if Q_OK[uq] == 0:
            continue
        ut = int(pair_t_inv[k])
        lam_star = lam_grid[G - 1]
        prev_m = 0.0
        for g in range(G):
            ma = 0.0
            m3 = 0.0
            for a in range(20):
                ma += PI_Q[uq, a] * E_Ta[ut, a, g]
                m3 += E_Q3[uq, a, g] * P_T3[ut, a, g]
            cur_m = ma * m3
            if g == 0:
                if cur_m > 1.0:
                    lam_star = lam_grid[0] * 0.5
                    break
                prev_m = cur_m
            elif cur_m > 1.0:
                y0 = math.log(max(prev_m, 1e-15))
                y1 = math.log(max(cur_m, 1e-15))
                if g + 1 < G:
                    ma2 = 0.0; m32 = 0.0
                    for a in range(20):
                        ma2 += PI_Q[uq, a] * E_Ta[ut, a, g + 1]
                        m32 += E_Q3[uq, a, g + 1] * P_T3[ut, a, g + 1]
                    y2 = math.log(max(ma2 * m32, 1e-15))
                    lam_star = _quad_log_mgf_root(lam_grid[g - 1], y0, lam_grid[g], y1, lam_grid[g + 1], y2)
                elif g - 2 >= 0:
                    ma2 = 0.0; m32 = 0.0
                    for a in range(20):
                        ma2 += PI_Q[uq, a] * E_Ta[ut, a, g - 2]
                        m32 += E_Q3[uq, a, g - 2] * P_T3[ut, a, g - 2]
                    ym = math.log(max(ma2 * m32, 1e-15))
                    lam_star = _quad_log_mgf_root(lam_grid[g - 1], y0, lam_grid[g], y1, lam_grid[g - 2], ym)
                else:
                    lam_star = lam_grid[g - 1] + (-y0 / max(1e-15, y1 - y0)) * (lam_grid[g] - lam_grid[g - 1])
                break
            else:
                prev_m = cur_m
        out[k] = max(0.15, lam_star / lam_ref)
    return out


def _unique_query_windows(pair_q_idx, pair_q_off, pair_q_len):
    if len(pair_q_idx) >= 32768 and not np.any(pair_q_off):
        from ._host_arrays import fast_unique_int32_inverse
        uq_i, inv_q = fast_unique_int32_inverse(pair_q_idx)
        # Verify each unique q_idx has a single length (always true in blastp!)
        first_pos = np.empty(len(uq_i), dtype=np.int64)
        first_pos[inv_q] = np.arange(len(pair_q_idx), dtype=np.int64)
        if np.array_equal(pair_q_len, pair_q_len[first_pos[inv_q]]):
            return (
                np.ascontiguousarray(uq_i, dtype=np.int32),
                np.zeros(len(uq_i), dtype=np.int32),
                np.ascontiguousarray(pair_q_len[first_pos], dtype=np.int32),
                np.ascontiguousarray(inv_q, dtype=np.int64),
            )
    q_triples = np.ascontiguousarray(np.stack((
        pair_q_idx.astype(np.int64), pair_q_off.astype(np.int64), pair_q_len.astype(np.int64)
    ), axis=1))
    q_keys = q_triples.view(np.dtype((np.void, q_triples.dtype.itemsize * 3))).ravel()
    _, uq_first, inv_q = np.unique(q_keys, return_index=True, return_inverse=True)
    return (
        np.ascontiguousarray(pair_q_idx[uq_first], dtype=np.int32),
        np.ascontiguousarray(pair_q_off[uq_first], dtype=np.int32),
        np.ascontiguousarray(pair_q_len[uq_first], dtype=np.int32),
        np.ascontiguousarray(inv_q, dtype=np.int64),
    )





def compute_evo_prescreen_lam_need(
    scale: np.ndarray,
    evalue: float,
    den: np.ndarray,
    lam_ref: float,
) -> np.ndarray:
    """Exact log-space required lambda for evolutionary MGF convexity pre-screen.

    Caps the required exponent at ``700.0`` (matching ``math.exp(-700)`` underflow
    in Layer 2/3) and floors ``scale`` at ``1e-300`` so neither large-database
    ``evalue == 0.0`` overflows nor tiny-database ``scale < 1.0`` over-prunes.
    """
    sc_arr = np.asarray(scale, dtype=np.float64)
    ev = float(evalue)
    if ev > 0.0:
        log_sc = np.log(np.maximum(1e-300, sc_arr))
        num = np.minimum(700.0, np.maximum(0.0, log_sc - math.log(ev)))
    else:
        num = np.full(sc_arr.shape, 700.0, dtype=np.float64)
    return (num / np.asarray(den, dtype=np.float64)) * float(lam_ref)


def _screen_on_device(q_gpu, t_gpu, uq, targets, inverse, need, grid, rvq, b62, bg, protein):
    """Two checkpoints, same libm tables and order of operations as the C++ screen."""
    import ctypes as ct
    import torch
    from .dp import _CUDA_LIB
    fn = getattr(_CUDA_LIB, 'parallax_cuda_evo_screen', None)
    if fn is None:
        return None
    # argtypes/restype bound once at _CUDA_LIB init in dp.py
    uq_idx, uq_off, uq_len, inv_q = uq
    dev = t_gpu['t_aa'].device

    def host_exp(x):
        return np.fromiter(map(math.exp, x.ravel()), dtype=np.float64, count=x.size).reshape(x.shape)

    eb = host_exp(np.minimum(25., grid[:, None, None] * b62[None, :, :]))
    bg_mgf = np.zeros((len(grid), 20), dtype=np.float64)
    for a in range(20):
        bg_mgf += bg[a] * eb[:, a, :]
    if rvq is not None:
        lambdas = (_ACTIVE_MGF_RVQ_LUT[:, None].astype(np.float64) * grid[None, :])[:, :, None, None]
        er = [host_exp(lambdas * tile) for tile in rvq]
    else:
        er = [np.empty(1, dtype=np.float64)] * 4
    with torch.cuda.device(dev):
        def send(x):
            return torch.from_numpy(np.ascontiguousarray(x)).to(dev)
        args = [send(inv_q), send(inverse), send(uq_idx), send(uq_off), send(uq_len),
                q_gpu['s_offsets'], q_gpu['q_aa'], send(targets), t_gpu['t_offsets'], t_gpu['t_aa'],
                t_gpu.get('t_3di'), t_gpu.get('t_rvq')]
        tables = [send(x) for x in (eb, *er, bg_mgf, bg, grid + 1e-4, need)]
        pi = torch.empty((len(uq_idx),20), dtype=torch.float64, device=dev)
        ok = torch.empty(len(uq_idx), dtype=torch.uint8, device=dev)
        et = torch.empty((len(targets),len(grid),20), dtype=torch.float64, device=dev)
        keep = torch.empty(len(need), dtype=torch.bool, device=dev)
        rc = fn(len(need), len(uq_idx), len(targets), len(grid),
                *(v.data_ptr() if v is not None else 0 for v in args), int(rvq is not None),
                *(v.data_ptr() for v in tables), 1.0001, int(protein),
                pi.data_ptr(), ok.data_ptr(), et.data_ptr(), keep.data_ptr(),
                torch.cuda.current_stream(dev).cuda_stream)
        if rc:
            raise RuntimeError(f"CUDA moment screen failed with error {rc}")
        return keep.cpu().numpy()


def prescreen_evo_mgf_survivors(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len, lam_need,
    q_offsets, q_aa_flat, t_offsets, t_aa_flat, t_rvq_flat,
    rvq_cb, b62, aa_bg, is_protein: bool = False,
    t_3di_flat: np.ndarray | None = None, *, q_gpu=None, t_gpu=None,
) -> np.ndarray:
    """Exact 2-checkpoint convexity pre-screen: returns bool mask of pairs that may satisfy lam_e >= lam_need."""
    P = int(pair_q_idx.shape[0])
    if P == 0:
        return np.empty(0, dtype=bool)
    from ._host_arrays import lib as _arr_lib, ptr as _arr_ptr
    if _arr_lib is None or not hasattr(_arr_lib, "evo_mgf_prescreen_cpp"):
        return np.ones(P, dtype=bool)
    bg64 = np.ascontiguousarray(aa_bg, dtype=np.float64)
    b62_f64 = np.ascontiguousarray(b62, dtype=np.float64)
    uq_idx, uq_off, uq_len, inv_q64 = _unique_query_windows(pair_q_idx, pair_q_off, pair_q_len)
    from ._host_arrays import fast_unique_int32_inverse
    uniq_t, inv_t = fast_unique_int32_inverse(pair_t_idx)
    uniq_t64 = np.ascontiguousarray(uniq_t, dtype=np.int64)
    inv_t64 = np.ascontiguousarray(inv_t, dtype=np.int64)
    ln64 = np.ascontiguousarray(lam_need, dtype=np.float64)
    qo64 = np.ascontiguousarray(q_offsets, dtype=np.int64)
    qa8 = np.ascontiguousarray(q_aa_flat, dtype=np.uint8)
    to64 = np.ascontiguousarray(t_offsets, dtype=np.int64)
    ta8 = np.ascontiguousarray(t_aa_flat, dtype=np.uint8)
    has_rvq = (t_rvq_flat is not None and len(t_rvq_flat) == len(ta8) and rvq_cb is not None and rvq_cb.shape[0] == 4)
    trvq16 = np.ascontiguousarray(t_rvq_flat, dtype=np.uint16) if has_rvq else np.empty(0, dtype=np.uint16)
    rcb32 = np.ascontiguousarray(rvq_cb, dtype=np.float32) if has_rvq else np.zeros((1, 16, 20), dtype=np.float32)
    ck = np.ascontiguousarray(np.array([_LAM_GRID_EVO[24], _LAM_GRID_EVO[30]], dtype=np.float64))
    if q_gpu is not None and t_gpu is not None:
        import torch
        try:
            gpu = _screen_on_device(
                q_gpu, t_gpu, (uq_idx, uq_off, uq_len, inv_q64), uniq_t64, inv_t64, ln64,
                ck, rcb32 if has_rvq else None, b62_f64, bg64, is_protein,
            )
            if gpu is not None:
                return gpu
        except torch.cuda.OutOfMemoryError:
            pass  # The original host checkpoint test has the same inputs.
    surv = np.ones(P, dtype=np.uint8)
    t38 = (t_3di_flat if (t_3di_flat is not None and t_3di_flat.dtype == np.uint8 and t_3di_flat.flags.c_contiguous)
           else (np.ascontiguousarray(t_3di_flat, dtype=np.uint8) if t_3di_flat is not None else np.empty(0, dtype=np.uint8)))
    t3_ptr = _arr_ptr(t38) if len(t38) == len(ta8) else 0
    if hasattr(_arr_lib, "set_rvq_conf_lut_cpp"):
        _arr_lib.set_rvq_conf_lut_cpp(_arr_ptr(_ACTIVE_MGF_RVQ_LUT))
    _arr_lib.evo_mgf_prescreen_cpp(
        P, len(uq_idx), len(uniq_t64), len(ck),
        _arr_ptr(inv_q64), _arr_ptr(inv_t64), _arr_ptr(ln64),
        _arr_ptr(uq_idx), _arr_ptr(uq_off), _arr_ptr(uq_len),
        _arr_ptr(qo64), _arr_ptr(qa8),
        _arr_ptr(uniq_t64), _arr_ptr(to64), _arr_ptr(ta8), t3_ptr, _arr_ptr(trvq16), int(has_rvq),
        _arr_ptr(rcb32), _arr_ptr(b62_f64), _arr_ptr(bg64),
        _arr_ptr(ck), int(bool(is_protein)),
        _arr_ptr(surv),
    )
    return surv.astype(bool)


def solve_yu_altschul_batch_fast(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, t_offsets, t_aa_flat, t_rvq_flat,
    rvq_cb, b62, aa_bg, lam0: float, is_protein: bool = False,
    t_3di_flat: np.ndarray | None = None,
) -> np.ndarray:
    """Two-sided RVQ-aware Karlin-Altschul MGF ratio (fixed lam_ref, G=44 quadratic, exact B62 symmetry)."""
    P = int(pair_q_idx.shape[0])
    if P == 0:
        return np.empty(0, dtype=np.float32)
    bg64 = np.ascontiguousarray(aa_bg, dtype=np.float64)
    b62_f64 = np.ascontiguousarray(b62, dtype=np.float64)
    lam_ref = float(_mgf_root_20x20_exact(bg64, bg64, b62_f64))
    uniq_t, inv_t = np.unique(pair_t_idx, return_inverse=True)
    uniq_t64 = np.ascontiguousarray(uniq_t, dtype=np.int64)
    inv_t64 = np.ascontiguousarray(inv_t, dtype=np.int64)
    from ._host_arrays import lib as _arr_lib, ptr as _arr_ptr
    if _arr_lib is not None and hasattr(_arr_lib, "evo_mgf_two_sided_cpp"):
        uq_idx, uq_off, uq_len, inv_q64 = _unique_query_windows(pair_q_idx, pair_q_off, pair_q_len)
        qo64 = np.ascontiguousarray(q_offsets, dtype=np.int64)
        qa8 = np.ascontiguousarray(q_aa_flat, dtype=np.uint8)
        to64 = np.ascontiguousarray(t_offsets, dtype=np.int64)
        ta8 = t_aa_flat if (t_aa_flat.dtype == np.uint8 and t_aa_flat.flags.c_contiguous) else np.ascontiguousarray(t_aa_flat, dtype=np.uint8)
        has_rvq = (t_rvq_flat is not None and len(t_rvq_flat) == len(ta8) and rvq_cb is not None and rvq_cb.shape[0] == 4)
        trvq16 = (t_rvq_flat if (t_rvq_flat.dtype == np.uint16 and t_rvq_flat.flags.c_contiguous) else np.ascontiguousarray(t_rvq_flat, dtype=np.uint16)) if has_rvq else np.empty(0, dtype=np.uint16)
        rcb32 = np.ascontiguousarray(rvq_cb, dtype=np.float32) if has_rvq else np.zeros((1, 16, 20), dtype=np.float32)
        grid64 = np.ascontiguousarray(_LAM_GRID_EVO, dtype=np.float64)
        out = np.empty(P, dtype=np.float32)
        t38 = (t_3di_flat if (t_3di_flat is not None and t_3di_flat.dtype == np.uint8 and t_3di_flat.flags.c_contiguous)
               else (np.ascontiguousarray(t_3di_flat, dtype=np.uint8) if t_3di_flat is not None else np.empty(0, dtype=np.uint8)))
        t3_ptr = _arr_ptr(t38) if len(t38) == len(ta8) else 0
        if hasattr(_arr_lib, "set_rvq_conf_lut_cpp"):
            _arr_lib.set_rvq_conf_lut_cpp(_arr_ptr(_ACTIVE_MGF_RVQ_LUT))
        _arr_lib.evo_mgf_two_sided_cpp(
            P, len(uq_idx), len(uniq_t64), len(grid64),
            _arr_ptr(inv_q64), _arr_ptr(inv_t64),
            _arr_ptr(uq_idx), _arr_ptr(uq_off), _arr_ptr(uq_len),
            _arr_ptr(qo64), _arr_ptr(qa8),
            _arr_ptr(uniq_t64), _arr_ptr(to64), _arr_ptr(ta8), t3_ptr, _arr_ptr(trvq16), int(has_rvq),
            _arr_ptr(rcb32), _arr_ptr(b62_f64), _arr_ptr(bg64),
            _arr_ptr(grid64), float(lam_ref), float(lam0), int(bool(is_protein)),
            _arr_ptr(out),
        )
        return out
    t3_nb = t_3di_flat if (t_3di_flat is not None and len(t_3di_flat) == len(t_aa_flat)) else np.empty(0, dtype=np.uint8)
    rcb_nb = np.ascontiguousarray(rvq_cb, dtype=np.float32) if rvq_cb is not None else np.zeros((4, 16, 20), dtype=np.float32)
    trvq_nb = t_rvq_flat if (t_rvq_flat is not None and len(t_rvq_flat) == len(t_aa_flat)) else np.zeros(len(t_aa_flat), dtype=np.uint16)
    E_T = _precompute_target_evo_mgf(
        uniq_t64, t_offsets, t_aa_flat, t3_nb, trvq_nb,
        rcb_nb, b62_f64, bg64, _LAM_GRID_EVO, _ACTIVE_MGF_RVQ_LUT,
    )
    return _solve_evo_two_sided_quad(
        pair_q_idx, inv_t64, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, E_T, bg64, _LAM_GRID_EVO, lam_ref, float(lam0), bool(is_protein),
    )


def solve_joint_product_mgf_ya_fast(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
    t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, b62, m3di, aa_bg_f64, bg3_f64,
    is_protein: bool = False,
    q_3di_prof_flat: np.ndarray | None = None,
    t_rvq_flat: np.ndarray | None = None,
    rvq_cb: np.ndarray | None = None,
    w_3di: float | None = None,
    target_budget_bytes: int = 0,
) -> np.ndarray:
    """Two-sided q_3di_prof + t_rvq Product-MGF ratio combined with Newey-West symmetric Bartlett tau_3di(Q,T)."""
    P = int(pair_q_idx.shape[0])
    if P == 0:
        return np.empty(0, dtype=np.float32)
    al = float(CALIBRATED_W_3DI_MAX if w_3di is None else w_3di)
    bg64 = np.ascontiguousarray(aa_bg_f64, dtype=np.float64)
    bg3 = np.ascontiguousarray(bg3_f64, dtype=np.float64)
    b62_f64 = np.ascontiguousarray(b62, dtype=np.float64)
    m3_f64 = np.ascontiguousarray(m3di, dtype=np.float64)
    lam_ref = float(_product_mgf_root(bg64, bg64, b62_f64, bg3, bg3, m3_f64, al))
    tb_arr = t_bias_flat if (t_bias_flat is not None and len(t_bias_flat) == len(t_3di_flat)) else np.empty(0, dtype=np.uint8)
    trvq_arr = t_rvq_flat if (t_rvq_flat is not None and len(t_rvq_flat) == len(t_aa_flat)) else np.empty(0, dtype=np.uint16)
    rcb_arr = rvq_cb if (rvq_cb is not None and rvq_cb.shape[0] == 4) else np.zeros((1, 16, 20), dtype=np.float32)
    uniq_t, inv_t = np.unique(pair_t_idx, return_inverse=True)
    uniq_t64 = np.ascontiguousarray(uniq_t, dtype=np.int64)
    inv_t64 = np.ascontiguousarray(inv_t, dtype=np.int64)
    has_prof = (q_3di_prof_flat is not None) and (q_3di_prof_flat.shape[0] == q_aa_flat.shape[0])
    qp_arr = q_3di_prof_flat if has_prof else np.zeros((1, 20), dtype=np.int8)
    has_tb = len(tb_arr) == len(t_3di_flat)
    uq_idx, uq_off, uq_len, inv_q64 = _unique_query_windows(pair_q_idx, pair_q_off, pair_q_len)
    from ._host_arrays import lib as _arr_lib, ptr as _arr_ptr
    if _arr_lib is not None and hasattr(_arr_lib, "set_rvq_conf_lut_cpp"):
        _arr_lib.set_rvq_conf_lut_cpp(_arr_ptr(_ACTIVE_MGF_RVQ_LUT))
    if _arr_lib is not None and hasattr(_arr_lib, "joint_mgf_query_precomp_cpp") and hasattr(_arr_lib, "tau_3di_pairs_cpp"):
        qo64 = np.ascontiguousarray(q_offsets, dtype=np.int64)
        qa8 = np.ascontiguousarray(q_aa_flat, dtype=np.uint8)
        q38 = np.ascontiguousarray(q_3di_flat, dtype=np.uint8)
        qp8 = np.ascontiguousarray(qp_arr, dtype=np.int8)
        qb32 = np.ascontiguousarray(q_bias_flat, dtype=np.float32)
        to64 = np.ascontiguousarray(t_offsets, dtype=np.int64)
        has_rvq = (len(trvq_arr) == len(t_aa_flat)) and (rcb_arr.shape[0] == 4)
        rcb32 = np.ascontiguousarray(rcb_arr, dtype=np.float32)
        grid64 = np.ascontiguousarray(_LAM_GRID_JNT, dtype=np.float64)
        G = len(grid64)
        # Precompute query stats ONCE across all target tiles!
        qal32 = np.ascontiguousarray(q_alpha_flat, dtype=np.float32)
        PI_Q = np.zeros((len(uq_idx), 20), dtype=np.float64)
        E_Q3 = np.zeros((len(uq_idx), G, 20), dtype=np.float64)
        Q_OK = np.zeros(len(uq_idx), dtype=np.uint8)
        uq_off_eff = np.empty_like(uq_off)
        uq_len_eff = np.empty_like(uq_len)
        _arr_lib.joint_mgf_query_precomp_cpp(
            len(uq_idx), G, _arr_ptr(uq_idx), _arr_ptr(uq_off), _arr_ptr(uq_len),
            _arr_ptr(qo64), _arr_ptr(qa8), _arr_ptr(q38), _arr_ptr(qal32), _arr_ptr(qp8), int(has_prof),
            _arr_ptr(qb32), int(has_tb), _arr_ptr(m3_f64), _arr_ptr(bg64), _arr_ptr(bg3),
            float(al), float(1.0 / PROF_3DI_SCALE), _arr_ptr(grid64), int(bool(is_protein)),
            _arr_ptr(PI_Q), _arr_ptr(E_Q3), _arr_ptr(Q_OK), _arr_ptr(uq_off_eff), _arr_ptr(uq_len_eff),
        )
        # Keep zero-copy views on read-only mmap target arrays (no full-array copy!) and tile with MADV_DONTNEED!
        from . import _stream as _st
        ta8 = t_aa_flat if (t_aa_flat.dtype == np.uint8 and t_aa_flat.flags.c_contiguous) else np.ascontiguousarray(t_aa_flat, dtype=np.uint8)
        t38 = t_3di_flat if (t_3di_flat.dtype == np.uint8 and t_3di_flat.flags.c_contiguous) else np.ascontiguousarray(t_3di_flat, dtype=np.uint8)
        trvq16 = (trvq_arr if (trvq_arr.dtype == np.uint16 and trvq_arr.flags.c_contiguous) else np.ascontiguousarray(trvq_arr, dtype=np.uint16)) if has_rvq else np.empty(0, dtype=np.uint16)
        tb8 = (tb_arr if (tb_arr.dtype == np.uint8 and tb_arr.flags.c_contiguous) else np.ascontiguousarray(tb_arr, dtype=np.uint8)) if has_tb else np.empty(0, dtype=np.uint8)
        maps = [m for m in (_st._mapping(x) for x in (ta8, t38, trvq16, tb8)) if m is not None]
        y3 = np.empty(P, dtype=np.float32)
        tau3 = np.empty(P, dtype=np.float32)
        b_aa = max(1, target_budget_bytes // 5) if (target_budget_bytes > 0 and maps and int(to64[-1]) > max(1, target_budget_bytes // 5)) else 0
        if b_aa > 0:
            keys = to64[pair_t_idx] // b_aa
            perm = np.argsort(keys, kind="stable")
            ks = keys[perm]
            bnds = np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1, P]
            for a0, b0 in zip(bnds[:-1], bnds[1:]):
                tk = perm[a0:b0]
                ut_sub, it_sub = np.unique(pair_t_idx[tk], return_inverse=True)
                ut_s64 = np.ascontiguousarray(ut_sub, dtype=np.int64)
                it_s64 = np.ascontiguousarray(it_sub, dtype=np.int64)
                iq_s64 = np.ascontiguousarray(inv_q64[tk], dtype=np.int64)
                y_sub = np.empty(len(tk), dtype=np.float32)
                t_sub = np.empty(len(tk), dtype=np.float32)
                _arr_lib.joint_mgf_target_solve_cpp(
                    len(tk), len(ut_s64), G, _arr_ptr(iq_s64), _arr_ptr(it_s64),
                    _arr_ptr(PI_Q), _arr_ptr(E_Q3), _arr_ptr(Q_OK),
                    _arr_ptr(ut_s64), _arr_ptr(to64), _arr_ptr(ta8), _arr_ptr(t38),
                    _arr_ptr(trvq16), int(has_rvq), _arr_ptr(tb8), int(has_tb),
                    _arr_ptr(rcb32), _arr_ptr(b62_f64), _arr_ptr(bg64), _arr_ptr(bg3),
                    float(al), _arr_ptr(grid64), float(lam_ref), _arr_ptr(y_sub),
                )
                _arr_lib.tau_3di_pairs_cpp(
                    len(tk), len(uq_idx), len(ut_s64), _arr_ptr(iq_s64), _arr_ptr(it_s64),
                    _arr_ptr(uq_idx), _arr_ptr(uq_off_eff), _arr_ptr(uq_len_eff),
                    _arr_ptr(qo64), _arr_ptr(q38), _arr_ptr(ut_s64), _arr_ptr(to64), _arr_ptr(t38),
                    int(bool(is_protein)), _arr_ptr(t_sub),
                )
                y3[tk] = y_sub
                tau3[tk] = t_sub
                for m in maps:
                    _st._forget(m)
        else:
            _arr_lib.joint_mgf_target_solve_cpp(
                P, len(uniq_t64), G, _arr_ptr(inv_q64), _arr_ptr(inv_t64),
                _arr_ptr(PI_Q), _arr_ptr(E_Q3), _arr_ptr(Q_OK),
                _arr_ptr(uniq_t64), _arr_ptr(to64), _arr_ptr(ta8), _arr_ptr(t38),
                _arr_ptr(trvq16), int(has_rvq), _arr_ptr(tb8), int(has_tb),
                _arr_ptr(rcb32), _arr_ptr(b62_f64), _arr_ptr(bg64), _arr_ptr(bg3),
                float(al), _arr_ptr(grid64), float(lam_ref), _arr_ptr(y3),
            )
            _arr_lib.tau_3di_pairs_cpp(
                P, len(uq_idx), len(uniq_t64), _arr_ptr(inv_q64), _arr_ptr(inv_t64),
                _arr_ptr(uq_idx), _arr_ptr(uq_off_eff), _arr_ptr(uq_len_eff),
                _arr_ptr(qo64), _arr_ptr(q38), _arr_ptr(uniq_t64), _arr_ptr(to64), _arr_ptr(t38),
                int(bool(is_protein)), _arr_ptr(tau3),
            )
            for m in maps:
                _st._forget(m)
        return (np.minimum(1.0, y3) / np.sqrt(np.maximum(1.0, tau3))).astype(np.float32)
    E_Ta, P_T3 = _precompute_target_joint_mgf(
        uniq_t64, t_offsets, t_aa_flat, t_3di_flat, trvq_arr, tb_arr,
        rcb_arr, b62_f64, bg64, bg3, al, _LAM_GRID_JNT, _ACTIVE_MGF_RVQ_LUT,
    )
    PI_Q, E_Q3, Q_OK = _precompute_query_joint_mgf(
        uq_idx, uq_off, uq_len,
        q_offsets, q_aa_flat, q_3di_flat, qp_arr, q_bias_flat, has_prof, has_tb,
        m3_f64, bg64, bg3, al, float(1.0 / PROF_3DI_SCALE), _LAM_GRID_JNT, bool(is_protein),
    )
    y3 = _solve_joint_two_sided_quad_factored(
        inv_q64, inv_t64, PI_Q, E_Q3, Q_OK,
        E_Ta, P_T3, _LAM_GRID_JNT, lam_ref,
    )
    tau3 = compute_symmetric_bartlett_tau_3di_pairs(
        pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
        q_offsets, q_3di_flat, t_offsets, t_3di_flat, bool(is_protein),
    )
    return (np.minimum(1.0, y3) / np.sqrt(np.maximum(1.0, tau3))).astype(np.float32)

_EXP_UNDERFLOW = 700.0


def clamped_exp_evalue(scale: np.ndarray | float, ex: np.ndarray) -> np.ndarray:
    """Evaluate scale * exp(-ex) in float64 with exact 0.0 underflow when ex > _EXP_UNDERFLOW,
    matching score_survivors_batch_numba so ev_nom <= ev_l2 <= ev_final holds monotonically."""
    ex_f64 = np.asarray(ex, dtype=np.float64)
    return np.where(
        ex_f64 > _EXP_UNDERFLOW,
        0.0,
        np.asarray(scale, dtype=np.float64) * np.exp(-np.minimum(_EXP_UNDERFLOW, ex_f64)),
    )


@njit(parallel=True, cache=True)
def score_survivors_batch_numba(
    nom_idx: np.ndarray,
    pair_q: np.ndarray,
    pair_t: np.ndarray,
    pair_win_len: np.ndarray,
    t_offsets: np.ndarray,
    sc_evo: np.ndarray,
    sc_jnt: np.ndarray,
    rev_evo_s: np.ndarray,
    rev_jnt_s: np.ndarray,
    tau_per_pair: np.ndarray,
    lam_ya_ratio: np.ndarray,
    lam_3d_ratio: np.ndarray,
    areas_e: np.ndarray,
    areas_j: np.ndarray,
    lam_e: float, K_e: float, h_e: float, lam_re: float, K_re: float,
    lam_j: float, K_j: float, h_j: float, lam_rj: float, K_rj: float,
    use_joint: bool,
    is_protein: bool,
    m_eff: float = 2.0,
):
    M = nom_idx.shape[0]
    out_ev = np.empty(M, dtype=np.float64)
    out_bits = np.empty(M, dtype=np.float32)
    out_ch_j = np.zeros(M, dtype=np.uint8)
    bonf = max(1.0, min(3.0, float(m_eff))) if use_joint else 1.0
    bit_pen = math.log(bonf) / math.log(2.0) if use_joint else 0.0
    inv_ln2 = 1.0 / math.log(2.0)
    log_ln2 = math.log(math.log(2.0))
    log_Ke = math.log(max(1e-30, K_e))
    log_Kj = math.log(max(1e-30, K_j))

    for ii in prange(M):
        k = int(nom_idx[ii])
        si = int(pair_q[k])
        qi = si if is_protein else (si >> 1)
        ti = int(pair_t[k])
        t_len = float(t_offsets[ti + 1] - t_offsets[ti])
        # Match reverse-DP window length exactly (eliminates +1.9..+8.3 nat contig bias!)
        q_len_rev = float(pair_win_len[k])
        tau = float(tau_per_pair[k])
        inv_sq = 1.0 / math.sqrt(max(1.0, tau))
        yr = float(lam_ya_ratio[ii])

        ae_pair = edge_corrected_area(q_len_rev, t_len, 1, K_re, h_e, is_protein)
        mu_re = max(0.0, (math.log(max(1e-12, K_re * ae_pair)) - log_ln2) / lam_re)
        sc_e_c = max(0.0, float(sc_evo[k]) - max(0.0, float(rev_evo_s[ii]) - mu_re))
        le_f = lam_e * yr * inv_sq
        ex_e = le_f * sc_e_c
        ev_e = 0.0 if ex_e > _EXP_UNDERFLOW else (bonf * K_e * areas_e[k] * math.exp(-ex_e))
        b_e = max(0.0, (ex_e - log_Ke) * inv_ln2 - bit_pen)

        if use_joint:
            y3 = float(lam_3d_ratio[ii])
            aj_pair = edge_corrected_area(q_len_rev, t_len, 1, K_rj, h_j, is_protein)
            mu_rj = max(0.0, (math.log(max(1e-12, K_rj * aj_pair)) - log_ln2) / lam_rj)
            sc_j_c = max(0.0, float(sc_jnt[k]) - max(0.0, float(rev_jnt_s[ii]) - mu_rj))
            lj_f = lam_j * y3 * inv_sq
            ex_j = lj_f * sc_j_c
            ev_j = 0.0 if ex_j > _EXP_UNDERFLOW else (bonf * K_j * areas_j[k] * math.exp(-ex_j))
            b_j = max(0.0, (ex_j - log_Kj) * inv_ln2 - bit_pen)
            if ev_j < ev_e or (ev_j == ev_e and b_j > b_e):
                out_ev[ii] = ev_j; out_bits[ii] = b_j; out_ch_j[ii] = 1
            else:
                out_ev[ii] = ev_e; out_bits[ii] = b_e; out_ch_j[ii] = 0
        else:
            out_ev[ii] = ev_e; out_bits[ii] = b_e; out_ch_j[ii] = 0
    return out_ev, out_bits, out_ch_j

_CUDA_MGF_INIT = False
_CUDA_EVO_MGF_FN = None
_CUDA_JNT_Q_FN = None
_CUDA_JNT_T_FN = None
_CUDA_EVO_GRID = _CUDA_JNT_GRID = None


def _init_cuda_mgf():
    global _CUDA_EVO_GRID, _CUDA_JNT_GRID
    global _CUDA_MGF_INIT, _CUDA_EVO_MGF_FN, _CUDA_JNT_Q_FN, _CUDA_JNT_T_FN
    if _CUDA_MGF_INIT:
        return
    _CUDA_MGF_INIT = True
    try:
        import ctypes as _ct
        from .dp import _CUDA_LIB as clib
        if clib is not None and hasattr(clib, "parallax_cuda_evo_mgf"):
            _L, _I, _D, _P = _ct.c_int64, _ct.c_int32, _ct.c_double, _ct.c_void_p
            clib.parallax_cuda_evo_mgf.argtypes = [_L, _L, _L, _I] + [_P] * 12 + [_I] + [_P] * 8 + [_D, _D, _I] + [_P] * 5
            clib.parallax_cuda_evo_mgf.restype = _I
            clib.parallax_cuda_joint_mgf_query.argtypes = [_L, _I] + [_P] * 8 + [_I, _P, _I] + [_P] * 5 + [_D, _I] + [_P] * 5 + [_I, _P, _P]
            clib.parallax_cuda_joint_mgf_query.restype = _I
            clib.parallax_cuda_joint_mgf_tile.argtypes = [_L, _L, _I, _I] + [_P] * 12 + [_I, _P, _I] + [_P] * 9 + [_D] + [_P] * 8
            clib.parallax_cuda_joint_mgf_tile.restype = _I
            _CUDA_EVO_MGF_FN = clib.parallax_cuda_evo_mgf
            _CUDA_JNT_Q_FN = clib.parallax_cuda_joint_mgf_query
            _CUDA_JNT_T_FN = clib.parallax_cuda_joint_mgf_tile
            if hasattr(clib, 'parallax_cuda_evo_mgf_grid') and hasattr(clib, 'parallax_cuda_joint_mgf_tile_grid'):
                evo = clib.parallax_cuda_evo_mgf_grid
                jnt = clib.parallax_cuda_joint_mgf_tile_grid
                evo.argtypes = [*_CUDA_EVO_MGF_FN.argtypes, _D]
                jnt.argtypes = [*_CUDA_JNT_T_FN.argtypes, _D]
                evo.restype = jnt.restype = _I
                _CUDA_EVO_GRID, _CUDA_JNT_GRID = evo, jnt
    except Exception:
        pass


def _mgf_stencil(grid, reference, q_gpu, t_gpu, codebook, b62, bg, al=0., m3=None, bg3=None):
    """Return a certified prefix test and an exact interpolation stencil.

    Before the upper exponent caps bind, each nonnegative mixture, and the
    joint product, is log-convex. The lower clamp is also log-convex (max
    with a constant). Two points safely below 1 therefore exclude any first
    crossing between them. Width affects traffic only: ambiguous or unbracketed
    pairs are replayed over the complete original grid.
    """
    joint = m3 is not None
    if not (0 <= al <= 1 and np.all(bg >= 0) and (not joint or np.all(bg3 >= 0))):
        return grid, 0.
    bound = np.max(np.abs(b62))
    if codebook is not None:
        rvq = np.asarray(codebook, dtype=np.float64)
        bound += np.max(np.abs(_ACTIVE_MGF_RVQ_LUT)) * np.max(np.abs(rvq), axis=(1, 2)).sum()
    bound *= 1. - al
    if joint:
        bound = max(bound, al * max(np.max(np.abs(m3)), 128. / PROF_3DI_SCALE))
        if not len(q_gpu['q_bias']) or not (float(q_gpu['q_bias'].amin()) >= 0.):
            return grid, 0.
    # Two target sums and at most one query sum enter the product. Use
    # the entire packed lengths as upper bounds, plus the substitution
    # tables for elementary operations. Allow error on both endpoints and
    # the omitted value. A loose bound just sends more pairs to replay.
    n = 2 * len(t_gpu['t_aa']) + len(q_gpu['q_aa']) + 2 * b62.size
    guard = 4. * n * np.finfo(np.float64).eps
    if not (bound * grid[-1] < 25. - guard and guard < 1.):
        return grid, 0.
    ref = int(np.searchsorted(grid, reference))
    # Eleven columns fit a single sweep of a 220-thread target block,
    # including one sentinel. Joint ratios are truncated at 1 *before*
    # autocorrelation: no root above reference can change the result.
    width = 220 // b62.shape[-1] - 1
    end = ref + (1 if joint else width // 2)
    start = end + 1 - width
    if not (1 < start < ref < end < len(grid)):
        return grid, 0.
    return np.r_[grid[0], grid[start:end + 1]], guard


def _replay_mgf(solve, pairs, fixed, grid_fn):
    """Drop all first-sweep workspaces before the (usually small) replay."""
    out = solve(*pairs, *fixed, grid_fn=grid_fn)
    if out is not None and grid_fn is not None:
        replay = np.flatnonzero(out < 0)
        if len(replay):
            out[replay] = solve(*(p[replay] for p in pairs), *fixed, grid_fn=None)
    return out


def solve_yu_altschul_batch_cuda(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_gpu: dict, t_gpu: dict, rvq_cb, b62, aa_bg, lam0: float, is_protein: bool = False,
) -> np.ndarray | None:
    """Exact FP64 GPU two-sided RVQ-aware evo MGF (0 host mmap reads, <=250 MB VRAM tiled)."""
    _init_cuda_mgf()
    if _CUDA_EVO_MGF_FN is None or q_gpu is None or t_gpu is None:
        return None
    return _replay_mgf(
        _evo_mgf_batch, (pair_q_idx, pair_t_idx, pair_q_off, pair_q_len),
        (q_gpu, t_gpu, rvq_cb, b62, aa_bg, lam0, is_protein), _CUDA_EVO_GRID,
    )


class _MomentPairs:
    """A pair is independent once both of its marginals have been built.

    Group pairs by target slab and restore input order once. On device, the
    permutation, inverse indices, and output stay resident across all slabs.
    Host mode copies one slab at a time when device space is constrained.
    """
    def __init__(self, dev, windows, targets, width, offsets, order, iq, it, output):
        self.dev = dev
        self.windows, self.targets, self.width = windows, targets, width
        self.offsets, self.order, self.iq, self.it, self.output = offsets, order, iq, it, output

    def __iter__(self):
        import torch
        for lo, (a,b) in enumerate(zip(self.offsets[:-1], self.offsets[1:])):
            t0 = lo * self.width
            targets = self.targets[t0:t0+self.width]
            ut = torch.from_numpy(np.ascontiguousarray(targets, dtype=np.int64)).to(self.dev)
            if isinstance(self.output, np.ndarray):
                pick = self.order[a:b]
                iq = torch.from_numpy(self.iq[pick]).to(self.dev)
                it = torch.from_numpy(self.it[pick] - t0).to(self.dev)
                dest = torch.empty(len(pick), dtype=torch.float32, device=self.dev)
                yield t0, ut, iq, it, dest
                self.output[pick] = dest.cpu().numpy()
            else:
                yield t0, ut, self.iq[a:b], self.it[a:b], self.output[a:b]

    def result(self):
        if isinstance(self.output, np.ndarray):
            return self.output
        import torch
        return torch.empty_like(self.output).scatter_(0, self.order, self.output).cpu().numpy()


def _device_moment_pairs(dev, width, q, t, off, length, bits):
    import torch
    # Lossless field widths are derived from this batch, never from a limit
    # on valid sequence lengths. No hash collisions or unstable rank choices.
    bo, bl = bits
    def send(x):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.int64, device=dev)
    keys = send(q)
    keys.bitwise_left_shift_(bo).bitwise_or_(send(off))
    keys.bitwise_left_shift_(bl).bitwise_or_(send(length))
    unique, iq = torch.unique(keys, return_inverse=True)
    del keys
    u = unique.cpu().numpy()
    windows = ((u >> (bl+bo)).astype(np.int32),
               ((u >> bl) & ((1 << bo)-1)).astype(np.int32), (u & ((1 << bl)-1)).astype(np.int32))
    by_t, order = torch.sort(torch.from_numpy(np.ascontiguousarray(t)).to(dev))
    uniq, it, counts = torch.unique_consecutive(by_t, return_inverse=True, return_counts=True)
    del by_t
    bins = counts.cumsum(0)[width-1::width].cpu().tolist()
    if not bins or bins[-1] != len(q):
        bins.append(len(q))
    it.remainder_(width)
    output = torch.empty(len(q), device=dev, dtype=torch.float32)
    return _MomentPairs(dev, windows, uniq.cpu().numpy(), width, [0, *bins], order,
                        iq.index_select(0, order), it, output)


def _moment_pairs(dev, width, q, t, off, length):
    import torch
    fields = (q, off, length)
    bits = tuple(int(x.max()).bit_length() for x in fields)
    # The sort and unique scans use input, output, indices and a temporary
    # frame for each key. Leave space for the moment tensors on this device.
    free, _ = torch.cuda.mem_get_info(dev)
    if (sum(bits) <= 63 and all(x.min() >= 0 for x in fields)
            and len(q) * 8 * np.dtype('i8').itemsize <= free // 2):
        try:
            return _device_moment_pairs(dev, width, q, t, off, length, bits[1:])
        except torch.cuda.OutOfMemoryError:
            pass
    from ._host_arrays import fast_unique_int32_inverse
    uq, uo, ul, iq = _unique_query_windows(q, off, length)
    ut, it = fast_unique_int32_inverse(t)
    idx = it // width
    order = np.argsort(idx, kind='stable')
    offsets = np.r_[0, np.cumsum(np.bincount(idx))]
    return _MomentPairs(dev, (uq,uo,ul), ut, width, offsets, order, iq, it, np.empty(len(q), np.float32))


def _evo_mgf_batch(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_gpu: dict, t_gpu: dict, rvq_cb, b62, aa_bg, lam0: float, is_protein: bool = False,
    *, grid_fn,
) -> np.ndarray:
    P = int(pair_q_idx.shape[0])
    if P == 0:
        return np.empty(0, dtype=np.float32)
    import torch
    dev = t_gpu["t_aa"].device
    bg64 = np.ascontiguousarray(aa_bg, dtype=np.float64)
    b62_f64 = np.ascontiguousarray(b62, dtype=np.float64)
    lam_ref = float(_mgf_root_20x20_exact(bg64, bg64, b62_f64))
    grid = np.ascontiguousarray(_LAM_GRID_EVO, dtype=np.float64)
    has_rvq = ("t_rvq" in t_gpu) and (len(t_gpu["t_rvq"]) == len(t_gpu["t_aa"])) and (rvq_cb is not None) and (rvq_cb.shape[0] == 4)

    # Precompute tiny L2-resident exp tables on CPU (~0.05 ms) and upload once (~450 KB)!
    guard = 0.
    if grid_fn is not None and lam0 > 0.:
        grid, guard = _mgf_stencil(
            grid, lam_ref, q_gpu, t_gpu, rvq_cb if has_rvq else None, b62_f64, bg64,
        )
    launch = grid_fn if guard else _CUDA_EVO_MGF_FN
    extra = (guard,) if guard else ()
    G = len(grid)
    Eb = np.exp(np.minimum(25.0, grid[:, None, None] * b62_f64[None, :, :]))  # (G, 20_ta, 20_a)
    bg_mgf = np.einsum("b,gba->ga", bg64, Eb)
    with torch.cuda.device(dev):
        stream = torch.cuda.current_stream(dev).cuda_stream
        Eb_d = torch.from_numpy(np.ascontiguousarray(Eb)).to(dev)
        bg_mgf_d = torch.from_numpy(np.ascontiguousarray(bg_mgf)).to(dev)
        aa_bg_d = torch.from_numpy(bg64).to(dev)
        grid_d = torch.from_numpy(grid).to(dev)
        if has_rvq:
            rcb = np.asarray(rvq_cb, dtype=np.float64)
            _l_tc = (_ACTIVE_MGF_RVQ_LUT.astype(np.float64)[:, None] * grid[None, :])[:, :, None, None]
            Er = [torch.from_numpy(np.ascontiguousarray(np.exp(_l_tc * rcb[c][None, None, :, :]))).to(dev) for c in range(4)]
        else:
            Er = [torch.empty(1, dtype=torch.float64, device=dev) for _ in range(4)]

        layout = _moment_pairs(dev, 16384, pair_q_idx, pair_t_idx, pair_q_off, pair_q_len)
        uq_idx, uq_off, uq_len = layout.windows
        UQ = len(uq_idx)
        uq_idx_d = torch.from_numpy(uq_idx).to(dev)
        uq_off_d = torch.from_numpy(uq_off).to(dev)
        uq_len_d = torch.from_numpy(uq_len).to(dev)
        PI_Q_d = torch.empty((UQ, 20), dtype=torch.float64, device=dev)
        Q_OK_d = torch.empty(UQ, dtype=torch.uint8, device=dev)

        for t0, ut_d, iq_d, it_d, out_d in layout:
            E_T_d = torch.empty((len(ut_d), G, 20), dtype=torch.float64, device=dev)
            rc = launch(
                len(out_d), UQ, len(ut_d), G, iq_d.data_ptr(), it_d.data_ptr(),
                uq_idx_d.data_ptr(), uq_off_d.data_ptr(), uq_len_d.data_ptr(),
                q_gpu["s_offsets"].data_ptr(), q_gpu["q_aa"].data_ptr(),
                ut_d.data_ptr(), t_gpu["t_offsets"].data_ptr(), t_gpu["t_aa"].data_ptr(),
                t_gpu["t_3di"].data_ptr() if ("t_3di" in t_gpu and len(t_gpu["t_3di"]) == len(t_gpu["t_aa"])) else 0,
                t_gpu["t_rvq"].data_ptr() if has_rvq else 0, int(has_rvq),
                Eb_d.data_ptr(), Er[0].data_ptr(), Er[1].data_ptr(), Er[2].data_ptr(), Er[3].data_ptr(),
                bg_mgf_d.data_ptr(), aa_bg_d.data_ptr(), grid_d.data_ptr(),
                float(lam_ref), float(lam0), int(bool(is_protein)),
                PI_Q_d.data_ptr(), Q_OK_d.data_ptr(), E_T_d.data_ptr(), out_d.data_ptr(), stream, *extra,
            )
            if rc != 0:
                raise RuntimeError(f"parallax_cuda_evo_mgf failed: {rc}")
            del E_T_d
        return layout.result()


def solve_joint_product_mgf_ya_cuda(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets_cpu, t_offsets_cpu,
    q_gpu: dict, t_gpu: dict, rvq_cb, b62, m3di, aa_bg_f64, bg3_f64,
    is_protein: bool = False, w_3di: float | None = None,
) -> np.ndarray | None:
    """Exact FP64 GPU two-sided joint Product-MGF + factored Newey-West Bartlett tau_3di."""
    _init_cuda_mgf()
    if _CUDA_JNT_Q_FN is None or _CUDA_JNT_T_FN is None or q_gpu is None or t_gpu is None:
        return None
    return _replay_mgf(
        _joint_mgf_batch, (pair_q_idx, pair_t_idx, pair_q_off, pair_q_len),
        (q_offsets_cpu, t_offsets_cpu, q_gpu, t_gpu, rvq_cb, b62, m3di, aa_bg_f64, bg3_f64,
         is_protein, w_3di), _CUDA_JNT_GRID,
    )


def _joint_mgf_batch(
    pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
    q_offsets_cpu, t_offsets_cpu,
    q_gpu: dict, t_gpu: dict, rvq_cb, b62, m3di, aa_bg_f64, bg3_f64,
    is_protein: bool = False, w_3di: float | None = None,
    *, grid_fn,
) -> np.ndarray:
    P = int(pair_q_idx.shape[0])
    if P == 0:
        return np.empty(0, dtype=np.float32)
    import torch
    dev = t_gpu["t_aa"].device
    al = float(CALIBRATED_W_3DI_MAX if w_3di is None else w_3di)
    om = 1.0 - al
    bg64 = np.ascontiguousarray(aa_bg_f64, dtype=np.float64)
    bg3 = np.ascontiguousarray(bg3_f64, dtype=np.float64)
    b62_f64 = np.ascontiguousarray(b62, dtype=np.float64)
    m3_f64 = np.ascontiguousarray(m3di, dtype=np.float64)
    lam_ref = float(_product_mgf_root(bg64, bg64, b62_f64, bg3, bg3, m3_f64, al))
    grid = np.ascontiguousarray(_LAM_GRID_JNT, dtype=np.float64)
    has_prof = ("q_3di_prof" in q_gpu) and (len(q_gpu["q_3di_prof"]) == len(q_gpu["q_aa"]))
    has_rvq = ("t_rvq" in t_gpu) and (len(t_gpu["t_rvq"]) == len(t_gpu["t_aa"])) and (rvq_cb is not None) and (rvq_cb.shape[0] == 4)
    has_tb = ("t_bias" in t_gpu) and (len(t_gpu["t_bias"]) == len(t_gpu["t_3di"]))

    guard = 0.
    if grid_fn is not None:
        grid, guard = _mgf_stencil(
            grid, lam_ref, q_gpu, t_gpu, rvq_cb if has_rvq else None, b62_f64, bg64, al, m3_f64, bg3,
        )
    launch = grid_fn if guard else _CUDA_JNT_T_FN
    extra = (guard,) if guard else ()
    G = len(grid)
    Eb = np.exp(np.minimum(25.0, (om * grid)[:, None, None] * b62_f64[None, :, :]))
    bg_aa = np.einsum("b,gba->ga", bg64, Eb)
    Em3 = np.exp(np.minimum(25.0, (al * grid)[:, None, None] * m3_f64[None, :, :]))
    bg_3 = np.einsum("b,gba->ga", bg3, Em3)
    Eqprof = np.exp((al * grid)[:, None] * (np.arange(-128, 128, dtype=np.float64)[None, :] / PROF_3DI_SCALE))
    Etb = np.exp(np.clip(-0.5 * (al * grid)[:, None] * (np.arange(256, dtype=np.float64)[None, :] * 0.02), -25.0, 25.0))

    with torch.cuda.device(dev):
        layout = _moment_pairs(dev, 8192, pair_q_idx, pair_t_idx, pair_q_off, pair_q_len)
    uq_idx, uq_off, uq_len = layout.windows
    UQ = len(uq_idx)
    step = 1 if is_protein else 3
    q_nres = ((uq_len + step - 1) // step).astype(np.int32) if step > 1 else uq_len.astype(np.int32)
    q_starts = (q_offsets_cpu[uq_idx] + uq_off).astype(np.int64)
    uniq_t = layout.targets
    UT_all = len(uniq_t)
    t_lens_all = (t_offsets_cpu[uniq_t + 1] - t_offsets_cpu[uniq_t]).astype(np.int32)
    max_n = int(min(int(q_nres.max()) if UQ else 1, int(t_lens_all.max()) if UT_all else 1))
    kmax = max(1, int(4.0 * ((max(1, max_n) / 100.0) ** (2.0 / 9.0))))

    with torch.cuda.device(dev):
        torch.cuda.empty_cache()
        stream = torch.cuda.current_stream(dev).cuda_stream
        Eb_d = torch.from_numpy(np.ascontiguousarray(Eb)).to(dev)
        Em3_d = torch.from_numpy(np.ascontiguousarray(Em3)).to(dev)
        Eqprof_d = torch.from_numpy(np.ascontiguousarray(Eqprof)).to(dev)
        Etb_d = torch.from_numpy(np.ascontiguousarray(Etb)).to(dev)
        bg_aa_d = torch.from_numpy(np.ascontiguousarray(bg_aa)).to(dev)
        bg_3_d = torch.from_numpy(np.ascontiguousarray(bg_3)).to(dev)
        aa_bg_d = torch.from_numpy(bg64).to(dev)
        bg3_d = torch.from_numpy(bg3).to(dev)
        grid_d = torch.from_numpy(grid).to(dev)
        if has_rvq:
            rcb = np.asarray(rvq_cb, dtype=np.float64)
            _l_tc = (_ACTIVE_MGF_RVQ_LUT.astype(np.float64)[:, None] * (om * grid)[None, :])[:, :, None, None]
            Er = [torch.from_numpy(np.ascontiguousarray(np.exp(_l_tc * rcb[c][None, None, :, :]))).to(dev) for c in range(4)]
        else:
            Er = [torch.empty(1, dtype=torch.float64, device=dev) for _ in range(4)]

        uq_idx_d = torch.from_numpy(uq_idx).to(dev)
        uq_off_d = torch.from_numpy(uq_off).to(dev)
        uq_len_d = torch.from_numpy(uq_len).to(dev)
        q_starts_d = torch.from_numpy(q_starts).to(dev)
        q_nres_d = torch.from_numpy(q_nres).to(dev)
        PI_Q_d = torch.empty((UQ, 20), dtype=torch.float64, device=dev)
        E_Q3_d = torch.empty((UQ, G, 20), dtype=torch.float64, device=dev)
        Q_OK_d = torch.empty(UQ, dtype=torch.uint8, device=dev)
        RQ_d = torch.empty((UQ, kmax), dtype=torch.float64, device=dev)

        q_lens_3di_d = uq_len_d.clone()
        rc = _CUDA_JNT_Q_FN(
            UQ, G, uq_idx_d.data_ptr(), uq_off_d.data_ptr(), uq_len_d.data_ptr(),
            q_gpu["s_offsets"].data_ptr(), q_gpu["q_aa"].data_ptr(), q_gpu["q_3di"].data_ptr(),
            q_gpu["q_alpha"].data_ptr() if "q_alpha" in q_gpu else 0,
            q_gpu["q_3di_prof"].data_ptr() if has_prof else 0, int(has_prof),
            q_gpu["q_bias"].data_ptr(), int(has_tb),
            Eqprof_d.data_ptr(), Em3_d.data_ptr(), aa_bg_d.data_ptr(), bg_3_d.data_ptr(),
            grid_d.data_ptr(), float(al), int(bool(is_protein)),
            PI_Q_d.data_ptr(), E_Q3_d.data_ptr(), Q_OK_d.data_ptr(),
            q_starts_d.data_ptr(), q_lens_3di_d.data_ptr(), int(kmax), RQ_d.data_ptr(), stream,
        )
        if rc != 0:
            raise RuntimeError(f"parallax_cuda_joint_mgf_query failed: {rc}")

        for t0, ut_d, iq_d, it_d, out_d in layout:
            t1 = t0 + len(ut_d)
            ut_sub = uniq_t[t0:t1]
            ts_d = torch.from_numpy(np.ascontiguousarray(t_offsets_cpu[ut_sub], dtype=np.int64)).to(dev)
            tl_d = torch.from_numpy(np.ascontiguousarray(t_lens_all[t0:t1], dtype=np.int32)).to(dev)
            E_Ta_d = torch.empty((t1 - t0, G, 20), dtype=torch.float64, device=dev)
            P_T3_d = torch.empty((t1 - t0, G, 20), dtype=torch.float64, device=dev)
            RT_d = torch.empty((t1 - t0, kmax), dtype=torch.float64, device=dev)
            tmp_y3_d = torch.empty(len(out_d), dtype=torch.float32, device=dev)
            rc = launch(
                len(out_d), t1 - t0, G, int(kmax), iq_d.data_ptr(), it_d.data_ptr(),
                PI_Q_d.data_ptr(), E_Q3_d.data_ptr(), Q_OK_d.data_ptr(),
                q_nres_d.data_ptr(), RQ_d.data_ptr(),
                ut_d.data_ptr(), t_gpu["t_offsets"].data_ptr(), t_gpu["t_aa"].data_ptr(),
                t_gpu["t_3di"].data_ptr(), t_gpu["t_rvq"].data_ptr() if has_rvq else 0, int(has_rvq),
                t_gpu["t_bias"].data_ptr() if has_tb else 0, int(has_tb),
                Eb_d.data_ptr(), Er[0].data_ptr(), Er[1].data_ptr(), Er[2].data_ptr(), Er[3].data_ptr(),
                Etb_d.data_ptr(), bg_aa_d.data_ptr(), bg3_d.data_ptr(), grid_d.data_ptr(),
                float(lam_ref),
                E_Ta_d.data_ptr(), P_T3_d.data_ptr(), ts_d.data_ptr(), tl_d.data_ptr(),
                RT_d.data_ptr(), tmp_y3_d.data_ptr(), out_d.data_ptr(), stream, *extra,
            )
            if rc != 0:
                raise RuntimeError(f"parallax_cuda_joint_mgf_tile failed: {rc}")
            del E_Ta_d, P_T3_d, RT_d, tmp_y3_d
        return layout.result()
