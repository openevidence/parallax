"""Universal PQ-64 Fisher-Rao Geodesic Midpoint Fold-Manifold Whitening & Zero-Dilution 3-Channel Harmonic Corroboration.

Mathematical formulation (zero tuning knobs, zero .pxdb index format changes):
  1. Universal unlabeled PQ-64 Fisher-Rao geodesic midpoint feature map W_qtr = Sigma_{LW,PQ}^{-1/4},
     stored via its float16 low-rank + Wiener-floor decomposition W_qtr = c_iso * I + U_r diag(d_r) U_r^T.
  2. Multi-domain-safe sub-window query pooling: protein queries longer than 350 AA (WINDOW_SIZE_NT // 3)
     are evaluated across both their full-sequence embedding and overlapping 350-AA (step 175-AA) sub-windows
     extracted directly from the encoder hidden states, preventing polyprotein mean-pooling dilution.
  3. 3-Channel Local + Corroborated Envelope E_final = min(E_evo, E_{J,local}, E_{J,corrob}):
     preserves the pure-local 3Di alignment channel E_{J,local} (zero sensitivity loss when global B == 0,
     e.g. AB-vs-CB multi-domain chimeras or frameshifted reads) alongside the Harmonic Mean corroborated
     channel E_{J,corrob} (Delta_x = 2AB/(A+B)), with Bonferroni 3-channel multiplicity m_eff = 3.0 and upper-tail
     calibrated (lam_c, K_c) fitted on unlabeled reversed sequences.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from ._fallback import njit, prange
import torch

from .quantize import PQ_K, _pq_accumulate, _pq_rank_tile, _pq_choose, encode_pq60, fit_pq60

UNIV_FOLD_FILENAME = "univ_pq_fr_v12.npz"
SUBWIN_AA = 350
SUBSTEP_AA = 175
_EXP_UNDERFLOW = 700.0


@njit(cache=True)
def _cf_betacf_scalar(a_v: float, b_v: float, x_v: float) -> float:
    qab = a_v + b_v
    qap = a_v + 1.0
    qam = a_v - 1.0
    c = 1.0
    d = 1.0 - qab * x_v / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 80):
        m2 = 2.0 * m
        aa = m * (b_v - m) * x_v / ((qam + m2) * (a_v + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a_v + m) * (qab + m) * x_v / ((a_v + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
    return h


@njit(cache=True)
def _student_t_neg_log_surv2_scalar(z_val: float, nu_f: float, s_scale: float, log_beta: float) -> float:
    if z_val <= 0.0:
        return 0.0
    u = z_val / s_scale
    a = 0.5 * nu_f
    b = 0.5
    u2 = u * u
    x = nu_f / (nu_f + u2)
    thresh = (a + 1.0) / (a + b + 2.0)
    log_x = -math.log1p(u2 / nu_f)
    omx = max(1e-300, u2 / (nu_f + u2))
    if x < thresh:
        cf1 = _cf_betacf_scalar(a, b, x)
        log_ix = a * log_x + b * math.log(omx) - log_beta + math.log(max(1e-300, cf1 / a))
        return max(0.0, -log_ix)
    cf2 = _cf_betacf_scalar(b, a, omx)
    ix_comp = math.exp(b * math.log(omx) + a * log_x - log_beta) * (cf2 / b)
    if ix_comp >= 1.0 - 1e-16:
        ix_comp = 1.0 - 1e-16
    elif ix_comp < 0.0:
        ix_comp = 0.0
    return max(0.0, -math.log1p(-ix_comp))


@njit(parallel=True, cache=True)
def _student_t_neg_log_surv2_batch(z_arr: np.ndarray, nu_f: float, s_scale: float, log_beta: float) -> np.ndarray:
    n = len(z_arr)
    out = np.empty(n, dtype=np.float64)
    for i in prange(n):
        out[i] = _student_t_neg_log_surv2_scalar(float(z_arr[i]), nu_f, s_scale, log_beta)
    return out


def _cf_betacf_py(a_v: float, b_v: float, x_v: float) -> float:
    qab = a_v + b_v
    qap = a_v + 1.0
    qam = a_v - 1.0
    c = 1.0
    d = 1.0 - qab * x_v / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b_v - m) * x_v / ((qam + m2) * (a_v + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a_v + m) * (qab + m) * x_v / ((a_v + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    return h


def _student_t_neg_log_surv2_py(z_val: float, nu_f: float, s_scale: float, log_beta: float) -> float:
    if z_val <= 0.0:
        return 0.0
    u = z_val / s_scale
    u2 = u * u
    x = nu_f / (nu_f + u2)
    a = 0.5 * nu_f
    b = 0.5
    thresh = (a + 1.0) / (a + b + 2.0)
    log_x = -math.log1p(u2 / nu_f)
    omx = max(1e-300, u2 / (nu_f + u2))
    if x < thresh:
        cf1 = _cf_betacf_py(a, b, x)
        log_ix = a * log_x + b * math.log(omx) - log_beta + math.log(max(1e-300, cf1 / a))
        return max(0.0, -log_ix)
    cf2 = _cf_betacf_py(b, a, omx)
    ix_comp = math.exp(b * math.log(omx) + a * log_x - log_beta) * (cf2 / b)
    if ix_comp >= 1.0 - 1e-16:
        ix_comp = 1.0 - 1e-16
    if ix_comp <= 0.0:
        return 0.0
    return max(0.0, -math.log1p(-ix_comp))


def student_t_neg_log_surv2(z: np.ndarray, nu: float) -> np.ndarray:
    """Zero-allocation Numba @njit -ln(2 * P(T_nu >= u)) for standardized z >= 0 (<1e-11 err vs scipy)."""
    za = np.ascontiguousarray(z, dtype=np.float64)
    if za.size == 0:
        return np.empty(0, dtype=np.float64)
    nu_f = max(2.05, float(nu))
    s = math.sqrt((nu_f - 2.0) / nu_f)
    a = 0.5 * nu_f
    log_beta = math.lgamma(a) + math.lgamma(0.5) - math.lgamma(a + 0.5)
    if za.size == 1:
        return np.array([_student_t_neg_log_surv2_py(float(za.item()), nu_f, s, log_beta)])
    return _student_t_neg_log_surv2_batch(za, nu_f, s, log_beta)


def _fit_student_t_nu_mle(z_null: np.ndarray) -> float:
    zt = torch.from_numpy(np.ascontiguousarray(z_null, dtype=np.float64))

    def _nll(log_d: float) -> float:
        nu = 2.05 + math.exp(log_d)
        s = math.sqrt((nu - 2.0) / nu)
        u2 = (zt / s) ** 2
        ll = (
            math.lgamma(0.5 * (nu + 1.0))
            - math.lgamma(0.5 * nu)
            - 0.5 * math.log(math.pi * nu)
            - math.log(s)
            - 0.5 * (nu + 1.0) * torch.log1p(u2 / nu)
        )
        return -float(ll.mean().item())

    lo, hi = math.log(0.10), math.log(200.0)
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = hi - gr * (hi - lo)
    x2 = lo + gr * (hi - lo)
    f1, f2 = _nll(x1), _nll(x2)
    for _ in range(50):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - gr * (hi - lo)
            f1 = _nll(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + gr * (hi - lo)
            f2 = _nll(x2)
    return 2.05 + math.exp(0.5 * (lo + hi))


def build_blastp_subwindow_spans(q_aa_lens: np.ndarray) -> tuple[list[list[tuple[int, int, int]]] | None, int, np.ndarray, np.ndarray, np.ndarray]:
    """Build 350-AA (step 175-AA) sub-window spans ONLY for long multi-domain queries (L > 350 AA).
    Returns (sub_spans_or_None, n_sub_out, sub_q_idx, sub_s0, sub_s1).
    """
    Nq = len(q_aa_lens)
    if Nq == 0 or int(np.max(q_aa_lens)) <= SUBWIN_AA:
        return None, 0, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    spans: list[list[tuple[int, int, int]]] = [[] for _ in range(Nq)]
    sq_i, sq_0, sq_1 = [], [], []
    for qi in range(Nq):
        L = int(q_aa_lens[qi])
        if L > SUBWIN_AA:
            pos = 0
            while pos < L:
                en = min(L, pos + SUBWIN_AA)
                slot = len(sq_i)
                spans[qi].append((slot, pos, en))
                sq_i.append(qi); sq_0.append(pos); sq_1.append(en)
                if en == L:
                    break
                pos += SUBSTEP_AA
    return (
        spans,
        len(sq_i),
        np.array(sq_i, dtype=np.int32),
        np.array(sq_0, dtype=np.int32),
        np.array(sq_1, dtype=np.int32),
    )


def fit_universal_pq_fr_whitener(
    emb_raw_corpus: np.ndarray,
    q_fwd_raw: np.ndarray,
    t_rev_raw: np.ndarray,
    model_sha256: str,
    device: str = "cuda",
) -> dict:
    """Fit compact exact low-rank + Wiener-floor Fisher-Rao midpoint W_qtr and Student-t_nu null."""
    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    E_raw = np.ascontiguousarray(emb_raw_corpus, dtype=np.float32)
    n_u, D = E_raw.shape
    mu_raw = E_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    X_c = E_raw - mu_raw[None, :]
    X_c /= np.maximum(1e-8, np.linalg.norm(X_c, axis=1, keepdims=True))

    canon_ord = np.arange(n_u, dtype=np.int64)
    cb_pq = fit_pq60(X_c, device=str(dev), canon_order=canon_ord)
    codes_pq = encode_pq60(X_c, cb_pq, device=str(dev))
    M, K, ds = cb_pq.shape
    cb_t = torch.from_numpy(cb_pq).to(dev, dtype=torch.float32)
    m_off = (torch.arange(M, device=dev, dtype=torch.int64) * K).unsqueeze(0)
    codes_t = torch.from_numpy(codes_pq).to(dev, dtype=torch.int64)
    X_pq = cb_t.reshape(M * K, ds)[(codes_t + m_off).reshape(-1)].reshape(n_u, D).to(torch.float64)

    pq_mse_vec = float(torch.mean(torch.sum((X_pq - torch.from_numpy(X_c).to(dev, dtype=torch.float64)) ** 2, dim=1)).item())
    mu_c_t = X_pq.mean(dim=0)
    Xc0 = X_pq - mu_c_t.unsqueeze(0)
    S = (Xc0.T @ Xc0) / float(n_u)
    S = 0.5 * (S + S.T)

    tr_S = float(torch.trace(S).item())
    mu_lw = tr_S / float(D)
    eye = torch.eye(D, dtype=torch.float64, device=dev)
    diff_S = S - mu_lw * eye
    d2 = float((diff_S * diff_S).sum().item()) / float(D)
    norms2 = (Xc0 * Xc0).sum(dim=1)
    term1 = float((norms2 * norms2).sum().item())
    term2 = float(((Xc0 @ S) * Xc0).sum().item())
    s_frob2 = float((S * S).sum().item())
    b_bar2 = max(0.0, (term1 - 2.0 * term2 + float(n_u) * s_frob2) / (float(n_u) * float(n_u) * float(D)))
    delta_lw = min(1.0, b_bar2 / max(1e-18, d2)) if d2 > 1e-18 else 1.0

    Sigma_lw = (1.0 - delta_lw) * S + delta_lw * mu_lw * eye
    evals, evecs = torch.linalg.eigh(Sigma_lw)
    wiener_floor = max(1e-6, pq_mse_vec / float(D))
    c_iso = float(wiener_floor ** -0.25)

    active = torch.nonzero(evals > wiener_floor * (1.0 + 1e-6), as_tuple=False).squeeze(-1)
    if active.numel() > 0:
        ev_act = evals.index_select(0, active)
        U_r = evecs.index_select(1, active).cpu().numpy().astype(np.float16)
        d_r = ((ev_act ** -0.25) - c_iso).cpu().numpy().astype(np.float32)
    else:
        U_r = np.zeros((D, 1), dtype=np.float16)
        d_r = np.zeros(1, dtype=np.float32)
    mu_c = mu_c_t.cpu().numpy().astype(np.float32)

    U_f32 = U_r.astype(np.float32)
    def _apply_w(arr_c: np.ndarray) -> np.ndarray:
        x0 = arr_c - mu_c[None, :]
        proj = (x0 @ U_f32) * d_r[None, :]
        w = c_iso * x0 + (proj @ U_f32.T)
        w /= np.maximum(1e-8, np.linalg.norm(w, axis=1, keepdims=True))
        return w

    qp_c = np.ascontiguousarray(q_fwd_raw, dtype=np.float32) - mu_raw[None, :]
    qp_c /= np.maximum(1e-8, np.linalg.norm(qp_c, axis=1, keepdims=True))
    tr_c = np.ascontiguousarray(t_rev_raw, dtype=np.float32) - mu_raw[None, :]
    tr_c /= np.maximum(1e-8, np.linalg.norm(tr_c, axis=1, keepdims=True))
    tr_codes = encode_pq60(tr_c, cb_pq, device=str(dev))
    tr_pq = cb_t.reshape(M * K, ds)[(torch.from_numpy(tr_codes).to(dev, dtype=torch.int64) + m_off).reshape(-1)].reshape(len(tr_c), D).cpu().numpy()

    wq = _apply_w(qp_c)
    wt = _apply_w(tr_pq)
    cos_null = (wq @ wt.T).ravel().astype(np.float64)
    mu_rev_cos = float(cos_null.mean())
    cs = cos_null - mu_rev_cos
    sigma_rev = float(np.sqrt(np.mean(cs * cs)))
    nu_mle = _fit_student_t_nu_mle(cs / max(1e-8, sigma_rev))

    return {
        "model_sha256": np.array(str(model_sha256)),
        "hidden_size": np.array(int(D), dtype=np.int32),
        "mu_raw": mu_raw,
        "mu_c": mu_c,
        "c_iso": np.array(c_iso, dtype=np.float32),
        "U_r": U_r,
        "pq_centroids_univ": cb_pq.astype(np.float16),
        "d_r": d_r,
        "mu_rev_cos": np.array(mu_rev_cos, dtype=np.float64),
        "sigma_rev": np.array(sigma_rev, dtype=np.float64),
        "nu_mle": np.array(nu_mle, dtype=np.float64),
        "lam_c_bp": np.array(0.165, dtype=np.float64),
        "K_c_bp": np.array(1.0e-6, dtype=np.float64),
        "lam_c_bx": np.array(0.174, dtype=np.float64),
        "K_c_bx": np.array(1.0e-6, dtype=np.float64),
        "m_eff_3ch_bp": np.array(3.0, dtype=np.float64),
        "m_eff_3ch_bx": np.array(3.0, dtype=np.float64),
    }


class UniversalFoldManifold:
    """CPU & GPU compatible Universal PQ-64 Fisher-Rao Midpoint + 3-Channel Corroboration engine."""

    def __init__(self, npz_path: str | Path, expected_sha256: str = "", expected_dim: int = 0):
        z = np.load(npz_path, allow_pickle=False)
        stored_sha = str(z["model_sha256"].item()) if "model_sha256" in z.files else ""
        stored_dim = int(z["hidden_size"].item()) if "hidden_size" in z.files else int(z["mu_raw"].shape[0])
        if expected_sha256 and stored_sha and stored_sha != expected_sha256:
            raise ValueError(f"Fold whitener SHA mismatch: {stored_sha} != {expected_sha256}")
        if expected_dim and stored_dim != expected_dim:
            raise ValueError(f"Fold whitener dim mismatch: {stored_dim} != {expected_dim}")
        self.model_sha256 = stored_sha
        self.dim = stored_dim
        self.mu_raw_np = np.array(z["mu_raw"], dtype=np.float32, copy=True)
        self.mu_c_np = np.array(z["mu_c"], dtype=np.float32, copy=True)
        self.c_iso = float(z["c_iso"].item())
        self.U_r_np = np.array(z["U_r"], dtype=np.float32, copy=True)
        self.d_r_np = np.array(z["d_r"], dtype=np.float32, copy=True)
        self.pq_centroids_univ = np.array(z["pq_centroids_univ"], dtype=np.float32, copy=True) if "pq_centroids_univ" in z.files else None
        self.mu_rev_cos = float(z["mu_rev_cos"].item())
        self.sigma_rev = float(z["sigma_rev"].item())
        self.nu_mle = float(z["nu_mle"].item())
        for req_k in ("lam_c_bp", "K_c_bp", "lam_c_bx", "K_c_bx", "m_eff_3ch_bp", "m_eff_3ch_bx"):
            if req_k not in z.files:
                raise ValueError(f"Fold whitener npz missing required key: {req_k}")
        self.lam_c_bp = float(z["lam_c_bp"].item())
        self.K_c_bp = float(z["K_c_bp"].item())
        self.lam_c_bx = float(z["lam_c_bx"].item())
        self.K_c_bx = float(z["K_c_bx"].item())
        self.m_eff_3ch_bp = float(z["m_eff_3ch_bp"].item())
        self.m_eff_3ch_bx = float(z["m_eff_3ch_bx"].item())
        z_ceil = (1.0 - self.mu_rev_cos) / max(1e-8, self.sigma_rev)
        self.b_max = float(student_t_neg_log_surv2(np.array([z_ceil], dtype=np.float64), self.nu_mle)[0])
        self._dev_tensors: dict[str, dict] = {}

    def corrob_cal(self, is_protein: bool) -> tuple[float, float, float]:
        if is_protein:
            return self.lam_c_bp, self.K_c_bp, max(1.0, min(3.0, self.m_eff_3ch_bp))
        return self.lam_c_bx, self.K_c_bx, max(1.0, min(3.0, self.m_eff_3ch_bx))

    def _get_dev(self, device: str | torch.device) -> tuple[torch.device, dict]:
        use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
        dev = torch.device(device if use_cuda else "cpu")
        # 'cuda' and the tensors' 'cuda:N' denote the same active device.
        if use_cuda and dev.index is None:
            dev = torch.device('cuda', torch.cuda.current_device())
        key = str(dev)
        if key not in self._dev_tensors:
            self._dev_tensors[key] = {
                "mu_raw": torch.from_numpy(self.mu_raw_np).to(dev),
                "mu_c": torch.from_numpy(self.mu_c_np).to(dev),
                "U_r": torch.from_numpy(self.U_r_np).to(dev),
                "d_r": torch.from_numpy(self.d_r_np).to(dev),
            }
        return dev, self._dev_tensors[key]

    def _apply_w_torch(self, x_centered_unit: torch.Tensor, dt: dict) -> torch.Tensor:
        x0 = x_centered_unit - dt["mu_c"]
        proj = torch.matmul(x0, dt["U_r"]) * dt["d_r"]
        return self.c_iso * x0 + torch.matmul(proj, dt["U_r"].T)

    def _apply_w_linear(self, x: torch.Tensor, dt: dict) -> torch.Tensor:
        proj = torch.matmul(x, dt["U_r"]) * dt["d_r"]
        return self.c_iso * x + torch.matmul(proj, dt["U_r"].T)

    def supports_block(self, blk) -> bool:
        if blk is None or getattr(blk, "pq_centroids", None) is None or getattr(blk, "t_pq", None) is None:
            return False
        if len(blk.t_pq) == 0 or len(blk.t_pq) != int(getattr(blk, "n_targets", 0)):
            return False
        if blk.pq_centroids.ndim != 3 or blk.t_pq.ndim != 2:
            return False
        M, _, ds = blk.pq_centroids.shape
        return (M * ds == self.dim) and (blk.t_pq.shape[1] == M)

    def _get_blk(self, blk, device: str | torch.device) -> tuple[torch.device, dict, dict] | None:
        if not self.supports_block(blk):
            return None
        M, K, ds = blk.pq_centroids.shape
        dev, dt = self._get_dev(device)
        cache = getattr(blk, "_fm_cache", None)
        if cache is None:
            cache = {}
            setattr(blk, "_fm_cache", cache)
        bkey = (id(self), str(dev))
        if bkey not in cache:
            cb = torch.from_numpy(np.array(blk.pq_centroids, dtype=np.float32, copy=True)).to(dev)
            tpq_u8 = torch.from_numpy(np.array(blk.t_pq, dtype=np.uint8, copy=True)).to(dev)
            m_off = (torch.arange(M, device=dev, dtype=torch.int64) * K).unsqueeze(0)
            cb_flat = cb.reshape(M * K, ds)
            N = int(tpq_u8.shape[0])
            r_T = torch.empty(N, dtype=torch.float32, device=dev)
            CHUNK = 32768
            for s in range(0, N, CHUNK):
                e = min(N, s + CHUNK)
                codes = tpq_u8[s:e].to(torch.int64)
                xb = cb_flat[(codes + m_off).reshape(-1)].reshape(e - s, self.dim)
                wb = self._apply_w_torch(xb, dt)
                r_T[s:e] = torch.clamp(torch.linalg.norm(wb, dim=1), min=1e-6)
            cache[bkey] = {"cb": cb, "cb_flat": cb_flat, "m_off": m_off, "tpq_u8": tpq_u8, "r_T": r_T, "inv_r_T": 1.0 / r_T}
        return dev, dt, cache[bkey]

    def whiten_queries(
        self, q_raw_np: np.ndarray, device: str | torch.device, frame_weights: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev, dt = self._get_dev(device)
        qt = torch.from_numpy(np.array(q_raw_np, dtype=np.float32, copy=True)).to(dev)
        valid = torch.linalg.norm(qt, dim=-1) > 1e-6
        qc = qt - dt["mu_raw"]
        qc = qc / torch.clamp(torch.linalg.norm(qc, dim=-1, keepdim=True), min=1e-8)
        wq = self._apply_w_torch(qc, dt)
        wq = wq / torch.clamp(torch.linalg.norm(wq, dim=-1, keepdim=True), min=1e-8)
        if frame_weights is not None:
            fw = torch.from_numpy(np.array(frame_weights, dtype=np.float32, copy=True)).to(dev)
            wq = wq * fw.unsqueeze(-1)
        return wq, valid

    def dense_topk_blastp(self, q_pooled_raw: np.ndarray, blk, top_k: int, device: str | torch.device = "cuda", return_scores: bool = False):
        res = self._get_blk(blk, device)
        if res is None or len(q_pooled_raw) == 0 or top_k <= 0:
            e_i = np.empty((len(q_pooled_raw), 0), dtype=np.int32)
            return (e_i, np.empty((len(q_pooled_raw), 0), dtype=np.float32)) if return_scores else e_i
        dev, dt, bg = res
        N = int(bg["tpq_u8"].shape[0])
        k_eff = min(N, int(top_k))
        wq, valid = self.whiten_queries(q_pooled_raw, dev)
        Nq = wq.shape[0]
        out_all = np.full((Nq, k_eff), -1, dtype=np.int32)
        out_sc = np.full((Nq, k_eff), -1e9, dtype=np.float32) if return_scores else None
        Q_CHUNK = 2048
        T_CHUNK = 32768
        # A normalized target block does not depend on a query row. Keep
        # several running lists in one device-cache budget and rotate the
        # two loops. GEMM shapes, reduction order, ties and result order are
        # unchanged, including for the last partial tile.
        if not k_eff:
            return (out_all, out_sc) if return_scores else out_all
        group_rows = Q_CHUNK
        if dev.type == 'cuda' and Nq > Q_CHUNK:
            from .dp import _get_cuda_l2_sm
            with torch.cuda.device(dev):
                budget = _get_cuda_l2_sm(torch.cuda.current_device())[0]
            per_row = k_eff * (np.dtype('i8').itemsize + np.dtype('f4').itemsize)
            group_rows *= max(1, budget // (Q_CHUNK * per_row))
        for base in range(0, Nq, group_rows):
            rows = [slice(q, min(Nq, q + Q_CHUNK))
                    for q in range(base, min(Nq, base + group_rows), Q_CHUNK)]
            best = [None] * len(rows)
            for s in range(0, N, T_CHUNK):
                e = min(N, s + T_CHUNK)
                codes = bg["tpq_u8"][s:e].to(torch.int64)
                xb = bg["cb_flat"][(codes + bg["m_off"]).reshape(-1)].reshape(e - s, self.dim)
                wt = self._apply_w_torch(xb, dt) / bg["r_T"][s:e].unsqueeze(1)
                del codes, xb
                kc = min(k_eff, e - s)
                for j, q in enumerate(rows):
                    sc = torch.matmul(wq[q], wt.T)
                    cs, ci = torch.topk(sc, kc, dim=1, largest=True, sorted=False)
                    del sc
                    ci = ci + s
                    if not s and kc < k_eff:
                        shape = (len(cs), k_eff)
                        best[j] = (torch.full(shape, -1e9, dtype=cs.dtype, device=dev),
                                   torch.zeros(shape, dtype=ci.dtype, device=dev))
                    if best[j] is not None:
                        ms = torch.cat([best[j][0], cs], dim=1)
                        mi = torch.cat([best[j][1], ci], dim=1)
                        cs, pos = torch.topk(ms, k_eff, dim=1, largest=True, sorted=False)
                        ci = torch.gather(mi, 1, pos)
                        del ms, mi, pos
                    best[j] = cs, ci
                    del cs, ci
                del wt
            for q, (bs, bi) in zip(rows, best):
                scores, order = torch.sort(bs, dim=1, descending=True)
                ids = torch.gather(bi, 1, order)
                ids.masked_fill_(~valid[q].unsqueeze(1), -1)
                out_all[q] = ids.cpu().numpy().astype(np.int32)
                if out_sc is not None:
                    scores.masked_fill_(~valid[q].unsqueeze(1), -1e9)
                    out_sc[q] = scores.cpu().numpy()
            del best, bs, bi, scores, order, ids
        return (out_all, out_sc) if return_scores else out_all

    @torch.no_grad()
    def whiten_targets_by_idx(self, blk, lti_list: list[int] | np.ndarray, device: str | torch.device = "cuda") -> np.ndarray:
        """Decode and whiten ONLY the requested target indices onto unit S^{d-1} (0 ProstT5 calls, 0 full-block cache)."""
        if not self.supports_block(blk) or len(lti_list) == 0:
            return np.zeros((len(lti_list), self.dim), dtype=np.float32)
        dev, dt = self._get_dev(device)
        idx_arr = np.asarray(lti_list, dtype=np.int64)
        M, K, ds = blk.pq_centroids.shape
        codes_np = np.ascontiguousarray(blk.t_pq[idx_arr], dtype=np.uint8)
        cb_np = np.ascontiguousarray(blk.pq_centroids, dtype=np.float32).reshape(M * K, ds)
        m_off = (np.arange(M, dtype=np.int64) * K)[None, :]
        xb_np = cb_np[(codes_np.astype(np.int64) + m_off).reshape(-1)].reshape(len(idx_arr), self.dim)
        xb = torch.from_numpy(np.ascontiguousarray(xb_np, dtype=np.float32)).to(dev)
        wb = self._apply_w_torch(xb, dt)
        wt = wb / torch.clamp(torch.linalg.norm(wb, dim=1, keepdim=True), min=1e-6)
        return wt.cpu().numpy().astype(np.float32, copy=False)

    @torch.no_grad()
    def dense_topk_whitened(
        self,
        wq_unit_np: np.ndarray,
        blk,
        top_k: int,
        device: str | torch.device = "cuda",
        return_scores: bool = False,
        blk_digs: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        """Exact asymmetric whitened PQ-LUT top-K retrieval on S^{d-1} (zero 1024-dim target decoding).

        Uses symmetric W_qtr = c_iso*I + U_r diag(d_r) U_r^T:
          cos(wq, W(x_b)/r_T) = ((W_qtr wq)^T x_b - (W_qtr wq)^T mu_c) / r_T
        When blk_digs=(h0, h1) is provided, boundary ties at 6-decimal quantization are broken
        in one vectorized GPU int64 topk using the block's cached 128-bit (h0, h1) rank array
        (zero per-row GPU-to-CPU loops; exact 128-bit digest order for all distinct sequences).
        """
        res = self._get_blk(blk, device)
        Nq = int(len(wq_unit_np))
        if res is None or Nq == 0 or top_k <= 0:
            e_i = np.empty((Nq, 0), dtype=np.int32)
            return (e_i, np.empty((Nq, 0), dtype=np.float32)) if return_scores else e_i
        dev, dt, bg = res
        tpq_u8 = bg["tpq_u8"]
        cb = bg["cb"]
        inv_r_T = bg["inv_r_T"]
        M, K_pq, ds = cb.shape
        N = int(tpq_u8.shape[0])
        k_eff = min(N, int(top_k))
        use_gpu = (dev.type == "cuda")

        # Cache per-block inverse lexicographic 128-bit digest rank (N - 1 - rank) on device (4 B/target, ~2.2 MB for 558k).
        # Cleared automatically when ParallaxBlock.release_transient() clears blk._fm_cache.
        inv_rank_d = None
        if blk_digs is not None and N < (1 << 31):
            h0_b, h1_b = blk_digs
            dig_key = (id(h0_b), id(h1_b), N)
            if bg.get("dig_key") != dig_key:
                ord_d = np.lexsort((h1_b, h0_b))
                inv_r = np.empty(N, dtype=np.int32)
                inv_r[ord_d] = np.arange(N - 1, -1, -1, dtype=np.int32)
                bg["dig_inv_rank"] = torch.from_numpy(inv_r).to(dev)
                bg["dig_key"] = dig_key
            inv_rank_d = bg["dig_inv_rank"]

        wq = torch.from_numpy(np.array(wq_unit_np, dtype=np.float32, copy=True)).to(dev)
        wn = torch.linalg.norm(wq, dim=-1, keepdim=True)
        valid = wn.squeeze(-1) > 1e-6
        wq = wq / torch.clamp(wn, min=1e-8)
        # Transform queries in fixed-size 256-row padded groups on CUDA (so cuBLAS GEMM tiling
        # never depends on wave splits), and in float64 on CPU so Apple Silicon AMX / BLAS
        # row-position FMA ordering never introduces 1-ULP float32 drift across splits.
        _Q_GRP = 256
        if not use_gpu:
            wq64 = wq.to(torch.float64)
            U64 = dt["U_r"].to(torch.float64)
            d64 = dt["d_r"].to(torch.float64)
            mu64 = dt["mu_c"].to(torch.float64)
            v_q_all = (self.c_iso * wq64 + torch.matmul(torch.matmul(wq64, U64) * d64, U64.T)).to(torch.float32)
            b_q_all = torch.matmul(v_q_all.to(torch.float64), mu64).to(torch.float32)
        else:
            v_q_all = torch.empty_like(wq)
            b_q_all = torch.empty(Nq, dtype=torch.float32, device=dev)
            for _g0 in range(0, Nq, _Q_GRP):
                _g1 = min(Nq, _g0 + _Q_GRP)
                _gn = _g1 - _g0
                if _gn == _Q_GRP:
                    _vg = self._apply_w_linear(wq[_g0:_g1], dt)
                    v_q_all[_g0:_g1] = _vg
                    b_q_all[_g0:_g1] = torch.matmul(_vg, dt["mu_c"])
                else:
                    _wp = torch.zeros((_Q_GRP, wq.shape[1]), dtype=torch.float32, device=dev)
                    _wp[:_gn] = wq[_g0:_g1]
                    _vg = self._apply_w_linear(_wp, dt)
                    v_q_all[_g0:_g1] = _vg[:_gn]
                    b_q_all[_g0:_g1] = torch.matmul(_vg, dt["mu_c"])[:_gn]

        out_all = np.full((Nq, k_eff), -1, dtype=np.int32)
        out_sc = np.full((Nq, k_eff), -1e9, dtype=np.float32) if return_scores else None

        t_chunk = min(N, 65_536 if use_gpu else 32_768)
        q_chunk = max(1, min(Nq, (16_000_000 if use_gpu else 8_000_000) // max(1, t_chunk)))
        grp = 16 if (M % 16 == 0) else 15

        for qs in range(0, Nq, q_chunk):
            qe = min(Nq, qs + q_chunk)
            bq = qe - qs
            val_sub = valid[qs:qe]
            vq_sub = v_q_all[qs:qe].reshape(bq, M, ds)
            bq_sub = b_q_all[qs:qe].unsqueeze(1)
            if not use_gpu:
                lut_flat = torch.einsum("qmd,mkd->qmk", vq_sub.to(torch.float64), cb.to(torch.float64)).contiguous().reshape(bq, M * K_pq).to(torch.float32)
            else:
                lut_flat = torch.empty((bq, M * K_pq), dtype=torch.float32, device=dev)
                for _l0 in range(0, bq, _Q_GRP):
                    _l1 = min(bq, _l0 + _Q_GRP)
                    _ln = _l1 - _l0
                    if _ln == _Q_GRP:
                        lut_flat[_l0:_l1] = torch.einsum("qmd,mkd->qmk", vq_sub[_l0:_l1], cb).contiguous().reshape(_ln, M * K_pq)
                    else:
                        _vp = torch.zeros((_Q_GRP, M, ds), dtype=torch.float32, device=dev)
                        _vp[:_ln] = vq_sub[_l0:_l1]
                        lut_flat[_l0:_l1] = torch.einsum("qmd,mkd->qmk", _vp, cb)[:_ln].contiguous().reshape(_ln, M * K_pq)

            if inv_rank_d is not None:
                best_k = torch.full((bq, k_eff), -(1 << 62), dtype=torch.int64, device=dev)
                best_s = torch.full((bq, k_eff), -1e9, dtype=torch.float32, device=dev)
                best_i = torch.zeros((bq, k_eff), dtype=torch.int64, device=dev)
                for s in range(0, N, t_chunk):
                    e = min(N, s + t_chunk)
                    bt = e - s
                    sc, key = _pq_rank_tile(lut_flat, tpq_u8[s:e], grp, bq_sub,
                                            inv_r_T[s:e], inv_rank_d[s:e])
                    kc = min(k_eff, bt)
                    ck, cs, pos = _pq_choose(key, sc, kc)
                    ci_g = pos + s
                    if s == 0 and kc == k_eff:
                        best_k, best_s, best_i = ck, cs, ci_g
                    else:
                        mk = torch.cat([best_k, ck], dim=1)
                        ms = torch.cat([best_s, cs], dim=1)
                        mi = torch.cat([best_i, ci_g], dim=1)
                        best_k, mpos = torch.topk(mk, k_eff, dim=1, largest=True, sorted=False)
                        best_s = torch.gather(ms, 1, mpos)
                        best_i = torch.gather(mi, 1, mpos)
                _, ord_f = torch.sort(best_k, dim=1, descending=True)
                best_i = torch.gather(best_i, 1, ord_f)
                best_i.masked_fill_(~val_sub.unsqueeze(1), -1)
                out_all[qs:qe] = best_i.cpu().numpy().astype(np.int32)
                if out_sc is not None:
                    best_s = torch.gather(best_s, 1, ord_f)
                    best_s.masked_fill_(~val_sub.unsqueeze(1), -1e9)
                    out_sc[qs:qe] = best_s.cpu().numpy().astype(np.float32)
            else:
                best_s = torch.full((bq, k_eff), -1e9, dtype=torch.float32, device=dev)
                best_i = torch.zeros((bq, k_eff), dtype=torch.int64, device=dev)
                for s in range(0, N, t_chunk):
                    e = min(N, s + t_chunk)
                    bt = e - s
                    s_raw = _pq_accumulate(lut_flat, tpq_u8[s:e], grp)
                    sc = (s_raw - bq_sub) * inv_r_T[s:e].unsqueeze(0)
                    kc = min(k_eff, bt)
                    cs, ci = torch.topk(sc, kc, dim=1, largest=True, sorted=False)
                    ci_g = ci + s
                    if s == 0 and kc == k_eff:
                        best_s, best_i = cs, ci_g
                    else:
                        ms = torch.cat([best_s, cs], dim=1)
                        mi = torch.cat([best_i, ci_g], dim=1)
                        best_s, mpos = torch.topk(ms, k_eff, dim=1, largest=True, sorted=False)
                        best_i = torch.gather(mi, 1, mpos)
                best_s, ord_f = torch.sort(best_s, dim=1, descending=True, stable=True)
                best_i = torch.gather(best_i, 1, ord_f)
                best_i.masked_fill_(~val_sub.unsqueeze(1), -1)
                out_all[qs:qe] = best_i.cpu().numpy().astype(np.int32)
                if out_sc is not None:
                    best_s.masked_fill_(~val_sub.unsqueeze(1), -1e9)
                    out_sc[qs:qe] = best_s.cpu().numpy().astype(np.float32)
        return (out_all, out_sc) if return_scores else out_all

    def _score_sparse_device(self, wq, valid, wt, pair_q, inverse, lengths, target_lengths,
                             confidence, c_cal, sub_info=None):
        """Reduce the actual hits on GPU without copying a hidden vector per hit."""
        from .dp import _CUDA_LIB
        import ctypes as ct
        fn = getattr(_CUDA_LIB, 'parallax_cuda_fold_pairs', None)
        n = len(pair_q)
        if (fn is None or not wq.is_cuda or wq.shape[-1] % 128 or n == 0 or n >= 2**31
                or wq.ndim not in (2, 3) or len(wt) >= 2**31 or wt.ndim != 2
                or wq.shape[-1] != wt.shape[-1] or valid.shape != wq.shape[:-1]
                or (wq.ndim == 3 and wq.shape[1] != 3) or valid.dtype != torch.bool
                or wq.dtype != torch.float32 or wt.dtype != torch.float32
                or any(not t.is_contiguous() or t.device != wq.device for t in (wq, valid, wt))
                or len(inverse) != n or lengths.shape != (n,) or len(target_lengths) != len(wt)
                or lengths.dtype != np.int32 or pair_q.shape != (n,) or inverse.shape != (n,)
                or len(wq) >= 2**31 or pair_q.min() < 0 or pair_q.max() >= len(wq)
                or inverse.min() < 0 or inverse.max() >= len(wt)
                or (confidence is not None and confidence.shape != tuple(valid.shape))):
            return None
        dev = wq.device
        def send(a, dt):
            return torch.from_numpy(np.ascontiguousarray(a, dtype=dt)).to(dev)

        with torch.cuda.device(dev):
            try:
                q_off = p_off = w_sub = v_sub = sub_len = sub_cf = None
                extra = 0
                if sub_info is not None and len(sub_info.get('sub_pooled', ())):
                    ids = sub_info['sub_q_idx']
                    if (wq.ndim != 2 or any(len(sub_info[k]) != len(ids)
                            for k in ('sub_lens', 'sub_conf', 'sub_pooled'))
                            or np.any(ids[1:] < ids[:-1]) or ids[0] < 0 or ids[-1] >= len(wq)):
                        return None
                    w_sub, v_sub = self.whiten_queries(sub_info['sub_pooled'], dev)
                    if (w_sub.shape != (len(ids), self.dim) or not w_sub.is_contiguous()
                            or not v_sub.is_contiguous() or w_sub.dtype != torch.float32):
                        return None
                    starts = np.searchsorted(ids, np.arange(len(wq)+1, dtype=np.int32))
                    offsets = np.empty(n+1, dtype=np.int64)
                    offsets[0] = 0
                    np.cumsum(np.diff(starts)[pair_q], dtype=np.int64, out=offsets[1:])
                    extra = int(offsets[-1])
                    q_off = send(starts, np.int64)
                    p_off = send(offsets, np.int64)
                    sub_len = send(sub_info['sub_lens'], np.float64)
                    sub_cf = send(sub_info['sub_conf'], np.float64)
                args = (send(pair_q, np.int32), send(inverse, np.int32), send(lengths, np.int32),
                        send(target_lengths, np.int64), wq, valid, wt,
                        send(confidence, np.float64) if confidence is not None else None,
                        w_sub, v_sub, sub_len, sub_cf, q_off, p_off)
                dots = torch.empty(n+extra, dtype=torch.float32, device=dev)
                frames = torch.empty(n, dtype=torch.uint8, device=dev)
                b = torch.empty(n, dtype=torch.float64, device=dev)
            except torch.cuda.OutOfMemoryError:
                return None
            nu = max(2.05, self.nu_mle)
            scale = math.sqrt((nu-2.) / nu)
            a = .5 * nu
            lb = math.lgamma(a) + math.lgamma(.5) - math.lgamma(a+.5)
            # argtypes/restype bound once at _CUDA_LIB init in dp.py
            rc = fn(n, self.dim, 1 if wq.ndim == 2 else 3,
                    *(a.data_ptr() if a is not None else 0 for a in args),
                    self.mu_rev_cos, max(1e-8, self.sigma_rev), nu, scale, lb, max(.1, float(c_cal)),
                    dots.data_ptr(), frames.data_ptr(), b.data_ptr(), torch.cuda.current_stream(dev).cuda_stream)
            if rc:
                raise RuntimeError(f'CUDA fold evidence failed with error {rc}')
            return b.cpu().numpy()

    def compute_pair_b_nats_blastp(
        self, pair_q: np.ndarray, pair_t: np.ndarray, pair_q_aa_len: np.ndarray,
        t_offsets: np.ndarray, q_pooled_raw: np.ndarray | None, blk,
        q_fold_conf: np.ndarray | None = None, c_cal: float = 0.6901,
        sub_info: dict | None = None,
        device: str | torch.device = "cuda",
    ) -> np.ndarray:
        P = len(pair_q)
        if P == 0 or q_pooled_raw is None or len(q_pooled_raw) == 0:
            return np.zeros(P, dtype=np.float64)
        res = self._get_blk(blk, device)
        if res is None:
            return np.zeros(P, dtype=np.float64)
        dev, dt, bg = res
        wq, valid = self.whiten_queries(q_pooled_raw, dev)
        from ._host_arrays import fast_unique_int32_inverse
        ut_np, inv_np = fast_unique_int32_inverse(pair_t, max_val_hint=int(bg['tpq_u8'].shape[0]))
        ut = torch.from_numpy(ut_np).to(dev, dtype=torch.int64)
        Nu = len(ut_np)
        wt_u = torch.empty((Nu, self.dim), dtype=torch.float32, device=dev)
        for s in range(0, Nu, 32768):
            e = min(Nu, s + 32768)
            uts = ut[s:e]
            codes = bg["tpq_u8"].index_select(0, uts).to(torch.int64)
            xb = bg["cb_flat"][(codes + bg["m_off"]).reshape(-1)].reshape(e - s, self.dim)
            wt_u[s:e] = self._apply_w_torch(xb, dt) / bg["r_T"].index_select(0, uts).unsqueeze(1)

        if dev.type == "cuda":
            scores = self._score_sparse_device(
                wq, valid, wt_u, pair_q, inv_np, pair_q_aa_len, np.diff(t_offsets)[ut_np],
                q_fold_conf, c_cal, sub_info,
            )
            if scores is not None:
                return scores
        cos_g = torch.empty(P, dtype=torch.float32, device=dev)
        P_CHUNK = 262144
        for ps in range(0, P, P_CHUNK):
            pe = min(P, ps + P_CHUNK)
            pq_t = torch.from_numpy(pair_q[ps:pe]).to(dev, dtype=torch.int64, non_blocking=True)
            inv_t = torch.from_numpy(inv_np[ps:pe]).to(dev, dtype=torch.int64, non_blocking=True)
            cos = (wq.index_select(0, pq_t) * wt_u.index_select(0, inv_t)).sum(dim=1)
            cos_g[ps:pe] = torch.where(valid.index_select(0, pq_t), torch.clamp(cos, -1.0, 1.0), torch.zeros_like(cos))
        cos_all = cos_g.cpu().numpy()

        ql = np.maximum(1.0, pair_q_aa_len.astype(np.float64))
        tl = np.maximum(1.0, (t_offsets[pair_t + 1] - t_offsets[pair_t]).astype(np.float64))
        rho = np.sqrt(np.minimum(ql, tl) / np.maximum(ql, tl))
        if q_fold_conf is not None and len(q_fold_conf) > 0:
            phi = np.minimum(1.0, np.maximum(0.0, q_fold_conf[pair_q].astype(np.float64)) / max(0.1, float(c_cal)))
            rho = rho * phi
        z = (cos_all.astype(np.float64) - self.mu_rev_cos) / max(1e-8, self.sigma_rev)
        b_full = rho * student_t_neg_log_surv2(z, self.nu_mle)

        # Multi-domain sub-window evaluation for queries with L_Q > SUBWIN_AA (zero cost when absent!)
        if sub_info is not None and len(sub_info.get("sub_pooled", ())) > 0:
            sub_p = sub_info["sub_pooled"]
            sub_q = sub_info["sub_q_idx"]
            sub_len = sub_info["sub_lens"].astype(np.float64)
            sub_cf = sub_info["sub_conf"].astype(np.float64)
            w_sub, v_sub = self.whiten_queries(sub_p, dev)
            # Group sub-window indices per query
            Nq = len(q_pooled_raw)
            q_starts = np.searchsorted(sub_q, np.arange(Nq, dtype=np.int32), side="left")
            q_ends = np.searchsorted(sub_q, np.arange(Nq, dtype=np.int32), side="right")
            has_sub_mask = (q_ends[pair_q] > q_starts[pair_q])
            if np.any(has_sub_mask):
                idx_long = np.nonzero(has_sub_mask)[0]
                # Expand (pair_idx, sub_slot) pairs for long queries only
                counts = (q_ends[pair_q[idx_long]] - q_starts[pair_q[idx_long]]).astype(np.int64)
                rep_p = np.repeat(idx_long, counts)
                # Build flat sub_slot indices
                base_s0 = q_starts[pair_q[idx_long]].astype(np.int32)
                c_end = np.cumsum(counts, dtype=np.int64)
                c_beg = c_end - counts
                sub_slots = (np.repeat(base_s0, counts) + (np.arange(len(rep_p), dtype=np.int64) - np.repeat(c_beg, counts))).astype(np.int32)
                cos_sw_g = torch.empty(len(rep_p), dtype=torch.float32, device=dev)
                inv_rep = inv_np[rep_p]
                for ps in range(0, len(rep_p), P_CHUNK):
                    pe = min(len(rep_p), ps + P_CHUNK)
                    sw_t = torch.from_numpy(sub_slots[ps:pe]).to(dev, dtype=torch.int64, non_blocking=True)
                    it_t = torch.from_numpy(inv_rep[ps:pe]).to(dev, dtype=torch.int64, non_blocking=True)
                    c_v = (w_sub.index_select(0, sw_t) * wt_u.index_select(0, it_t)).sum(dim=1)
                    cos_sw_g[ps:pe] = torch.where(v_sub.index_select(0, sw_t), torch.clamp(c_v, -1.0, 1.0), torch.zeros_like(c_v))
                cos_sw = cos_sw_g.cpu().numpy()
                wl = np.maximum(1.0, sub_len[sub_slots])
                tl_rep = tl[rep_p]
                rho_sw = np.sqrt(np.minimum(wl, tl_rep) / np.maximum(wl, tl_rep))
                phi_sw = np.minimum(1.0, np.maximum(0.0, sub_cf[sub_slots]) / max(0.1, float(c_cal)))
                z_sw = (cos_sw.astype(np.float64) - self.mu_rev_cos) / max(1e-8, self.sigma_rev)
                b_sw = (rho_sw * phi_sw) * student_t_neg_log_surv2(z_sw, self.nu_mle)
                # Exact union-bound multiplicity charge across full + n_sub windows (zero tuning constants)
                ln_nwin = np.log(1.0 + counts.astype(np.float64))
                b_full[idx_long] = np.maximum(0.0, b_full[idx_long] - ln_nwin)
                b_sw = np.maximum(0.0, b_sw - np.repeat(ln_nwin, counts))
                np.maximum.at(b_full, rep_p, b_sw)
        return b_full

    def compute_pair_b_nats_blastx(
        self, pair_wid: np.ndarray, pair_t: np.ndarray, pair_win_nt_len: np.ndarray,
        t_offsets: np.ndarray, win_emb_raw: np.ndarray | None,
        win_frame_conf: np.ndarray | None, c_cal: float, blk,
        device: str | torch.device = "cuda",
    ) -> np.ndarray:
        P = len(pair_wid)
        if P == 0 or win_emb_raw is None or win_emb_raw.size == 0:
            return np.zeros(P, dtype=np.float64)
        res = self._get_blk(blk, device)
        if res is None:
            return np.zeros(P, dtype=np.float64)
        dev, dt, bg = res
        W = len(win_emb_raw)
        wq, valid = self.whiten_queries(win_emb_raw, dev, frame_weights=None)

        from ._host_arrays import fast_unique_int32_inverse
        ut_np, inv_np = fast_unique_int32_inverse(pair_t, max_val_hint=int(bg['tpq_u8'].shape[0]))
        ut = torch.from_numpy(ut_np).to(dev, dtype=torch.int64)
        Nu = len(ut_np)
        wt_u = torch.empty((Nu, self.dim), dtype=torch.float32, device=dev)
        for s in range(0, Nu, 32768):
            e = min(Nu, s + 32768)
            uts = ut[s:e]
            codes = bg["tpq_u8"].index_select(0, uts).to(torch.int64)
            xb = bg["cb_flat"][(codes + bg["m_off"]).reshape(-1)].reshape(e - s, self.dim)
            wt_u[s:e] = self._apply_w_torch(xb, dt) / bg["r_T"].index_select(0, uts).unsqueeze(1)

        if dev.type == "cuda":
            scores = self._score_sparse_device(
                wq, valid, wt_u, pair_wid, inv_np, pair_win_nt_len, np.diff(t_offsets)[ut_np],
                win_frame_conf, c_cal,
            )
            if scores is not None:
                return scores
        cos_all = np.empty(P, dtype=np.float32)
        best_f = np.zeros(P, dtype=np.int32)
        P_CHUNK = 65536
        for ps in range(0, P, P_CHUNK):
            pe = min(P, ps + P_CHUNK)
            pw_t = torch.from_numpy(pair_wid[ps:pe]).to(dev, dtype=torch.int64)
            inv_t = torch.from_numpy(inv_np[ps:pe]).to(dev, dtype=torch.int64)
            wq_p = wq.index_select(0, pw_t)
            val_p = valid.index_select(0, pw_t)
            wt_p = wt_u.index_select(0, inv_t)
            cos3 = (wq_p * wt_p.unsqueeze(1)).sum(dim=2)
            cos3 = torch.where(val_p, torch.clamp(cos3, -1.0, 1.0), torch.full_like(cos3, -2.0))
            mv, mf = cos3.max(dim=1)
            cos_all[ps:pe] = torch.where(mv > -1.5, mv, torch.zeros_like(mv)).cpu().numpy()
            best_f[ps:pe] = mf.cpu().numpy().astype(np.int32)

        ql = np.maximum(1.0, pair_win_nt_len.astype(np.float64) / 3.0)
        tl = np.maximum(1.0, (t_offsets[pair_t + 1] - t_offsets[pair_t]).astype(np.float64))
        rho = np.sqrt(np.minimum(ql, tl) / np.maximum(ql, tl))
        if win_frame_conf is not None and len(win_frame_conf) == W:
            c_win_best = win_frame_conf[pair_wid, best_f].astype(np.float64)
            phi = np.minimum(1.0, np.maximum(0.0, c_win_best) / max(0.1, float(c_cal)))
            rho = rho * phi
        z = (cos_all.astype(np.float64) - self.mu_rev_cos) / max(1e-8, self.sigma_rev)
        return rho * student_t_neg_log_surv2(z, self.nu_mle)


def harmonic_upper_bound(x_j: np.ndarray, b_nats: np.ndarray | float) -> np.ndarray:
    """Exact monotone upper bound x_j + (2 * x_j * B) / (x_j + B) for x_j >= 0, B >= 0."""
    xp = np.maximum(0.0, np.asarray(x_j, dtype=np.float64))
    bp = np.maximum(0.0, np.asarray(b_nats, dtype=np.float64))
    return xp + (2.0 * xp * bp) / np.maximum(1e-12, xp + bp)


def merge_corroborated_channel(
    ev_arr: np.ndarray,
    bits_arr: np.ndarray,
    chj_arr: np.ndarray,
    nom_idx: np.ndarray,
    pair_win_len: np.ndarray,
    t_offsets: np.ndarray,
    pair_t: np.ndarray,
    sc_jnt: np.ndarray,
    rev_jnt_s: np.ndarray,
    tau_per_pair: np.ndarray,
    lam_3d_ratio: np.ndarray,
    b_nats_sub: np.ndarray,
    p_areas_c_sub: np.ndarray,
    lam_c: float,
    K_c: float,
    h_j: float,
    lam_rj: float,
    K_rj: float,
    bonf_3ch: float,
    is_protein: bool,
    edge_corrected_area_fn,
    *, scratch_bytes=0, _independent=False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 3rd channel E_{J,corrob} on nom_idx and take exact envelope min(min(E_evo, E_{J,local}), E_{J,corrob})."""
    if len(nom_idx) == 0 or not np.any(b_nats_sub > 0.0):
        return ev_arr, bits_arr, chj_arr
    # Only a pair's own lengths, scores and calibrated constants enter the
    # envelope. Keep the twenty simultaneous FP64 temporaries in cache; do
    # not materialize them for the entire encounter table on the host.
    budget = scratch_bytes // (20 * np.dtype('f8').itemsize)
    if 0 < budget < len(nom_idx):
        out = tuple(np.empty_like(x) for x in (ev_arr, bits_arr, chj_arr))
        from ._host_arrays import lib
        from ._stream import independent_slices

        def one(i):
            part = merge_corroborated_channel(
                ev_arr[i], bits_arr[i], chj_arr[i], nom_idx[i], pair_win_len, t_offsets, pair_t, sc_jnt,
                rev_jnt_s[i], tau_per_pair, lam_3d_ratio[i], b_nats_sub[i], p_areas_c_sub[i],
                lam_c, K_c, h_j, lam_rj, K_rj, bonf_3ch, is_protein, edge_corrected_area_fn,
                _independent=lib is not None,
            )
            for col, values in zip(out, part):
                col[i] = values

        if lib is not None:
            independent_slices(len(nom_idx), budget, one)
        else:
            for start in range(0, len(nom_idx), budget):
                one(slice(start, start + budget))
        return out
    s_pt = pair_t[nom_idx]
    s_tl = (t_offsets[s_pt + 1] - t_offsets[s_pt]).astype(np.float64)
    pwl = pair_win_len[nom_idx].astype(np.float64)
    log_ln2 = math.log(math.log(2.0))
    from ._host_arrays import edge_corrected_area_batch_single
    aj_v = edge_corrected_area_batch_single(
        np.ascontiguousarray(pwl, dtype=np.float64),
        np.ascontiguousarray(s_tl, dtype=np.float64),
        float(K_rj), float(h_j), bool(is_protein), parallel=not _independent,
    )
    mu_rj_arr = np.maximum(0.0, (np.log(np.maximum(1e-12, float(K_rj) * aj_v)) - log_ln2) / float(lam_rj))

    s_sc_j = sc_jnt[nom_idx].astype(np.float64)
    sc_j_c = np.maximum(0.0, s_sc_j - np.maximum(0.0, rev_jnt_s.astype(np.float64) - mu_rj_arr))
    inv_sq = 1.0 / np.sqrt(np.maximum(1.0, tau_per_pair[nom_idx].astype(np.float64)))
    eff_lam_c = np.maximum(1e-6, float(lam_c) * lam_3d_ratio.astype(np.float64) * inv_sq)

    a_nats = eff_lam_c * np.maximum(0.0, sc_j_c - mu_rj_arr)
    b_pos = np.maximum(0.0, b_nats_sub.astype(np.float64))
    dx_nats = (2.0 * a_nats * b_pos) / np.maximum(1e-12, a_nats + b_pos)
    ex_c = eff_lam_c * sc_j_c + dx_nats

    scale_c = float(bonf_3ch) * float(K_c) * np.asarray(p_areas_c_sub, dtype=np.float64)
    ev_c = np.where(ex_c > _EXP_UNDERFLOW, 0.0, scale_c * np.exp(-np.minimum(_EXP_UNDERFLOW, ex_c)))
    inv_ln2 = 1.0 / math.log(2.0)
    bit_pen = math.log2(max(1.0, float(bonf_3ch)))
    log_Kc = math.log(max(1e-30, float(K_c)))
    bits_c = np.maximum(0.0, (ex_c - log_Kc) * inv_ln2 - bit_pen)

    win = (b_pos > 0.0) & ((ev_c < ev_arr) | ((ev_c == ev_arr) & (bits_c > bits_arr)))
    if not np.any(win):
        return ev_arr, bits_arr, chj_arr
    ev_out = np.where(win, ev_c, ev_arr)
    bits_out = np.where(win, bits_c.astype(np.float32), bits_arr).astype(np.float32)
    chj_out = np.where(win, np.uint8(1), chj_arr)
    return ev_out, bits_out, chj_out


def fit_universal_fold_calibration_end_to_end(
    val_proteins_fasta: str | Path,
    models,
    n_corpus: int = 20000,
    n_rev_targets: int = 2000,
    n_null_queries: int = 3000,
    seed: int = 4242,
    save_npz_path: str | Path | None = None,
) -> dict:
    """Self-contained unlabeled calibration of UniversalFoldManifold + 3rd-channel (lam_c, K_c) + m_eff_3ch in [2.0, 3.0].

    Preserves alp_dual_v12.json local alignment calibrators 100% untouched!
    """
    import tempfile as _tempfile
    from . import engine as _eng, evalue as _ev, modes as _modes, tables as _tbl

    recs = [(nm, s.strip().upper()) for nm, s in _eng.read_sequences(val_proteins_fasta) if len(s.strip()) >= 60]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(recs))

    n_t = min(int(n_rev_targets), max(100, len(recs) // 3))
    n_q = min(int(n_null_queries), max(64, (len(recs) - n_t) // 2))
    n_u = min(int(n_corpus), len(recs))

    aa_corp = [_tbl.protein_to_aa_idx(recs[i][1][:512]) for i in perm[:n_u]]
    emb_chunks = []
    for cs in range(0, n_u, 4096):
        _, _, _, _, c_pool = models.runner.encode_aa_list(aa_corp[cs : cs + 4096], need_pssm=False, need_pooled=True, need_top2_conf=False)
        emb_chunks.append(c_pool)
    corp_emb = np.concatenate(emb_chunks, axis=0)

    t_rev_recs = [(f"r{k}", recs[vi][1][::-1]) for k, vi in enumerate(perm[:n_t])]
    bins = [(60, 120), (120, 180), (180, 250), (250, 350)]
    by_bin: list[list[str]] = [[] for _ in bins]
    for vi in perm[n_t:]:
        sq = recs[vi][1]
        L = len(sq)
        for bi, (lo_b, hi_b) in enumerate(bins):
            if lo_b <= L < hi_b and len(by_bin[bi]) < (n_q // 4 + 16):
                by_bin[bi].append(sq)
                break
    q_pool_intact: list[str] = []
    for r_i in range(max((len(b) for b in by_bin), default=0)):
        for bi in range(len(bins)):
            if r_i < len(by_bin[bi]) and len(q_pool_intact) < n_q:
                q_pool_intact.append(by_bin[bi][r_i])
    for vi in perm[n_t:]:
        if len(q_pool_intact) >= n_q:
            break
        q_pool_intact.append(recs[vi][1][:512])
    q_fwd_recs = [(f"q{k}", sq) for k, sq in enumerate(q_pool_intact[:n_q])]

    q_aa_l = [_tbl.protein_to_aa_idx(sq[:512]) for _, sq in q_fwd_recs]
    t_aa_l = [_tbl.protein_to_aa_idx(sq[:512]) for _, sq in t_rev_recs]
    _, _, _, _, qp_raw = models.runner.encode_aa_list(q_aa_l, need_pssm=False, need_pooled=True, need_top2_conf=False)
    _, _, _, _, tr_raw = models.runner.encode_aa_list(t_aa_l, need_pssm=False, need_pooled=True, need_top2_conf=False)

    univ_d = fit_universal_pq_fr_whitener(corp_emb, qp_raw, tr_raw, models.model_sha256, device=str(models.device))

    codon_tbl = _tbl.get_codon_table(1)
    aa2c: list[list[str]] = [[] for _ in range(20)]
    bases = "ACGT"
    for ci in range(64):
        aa = int(codon_tbl[ci])
        if aa < 20:
            aa2c[aa].append(bases[ci >> 4] + bases[(ci >> 2) & 3] + bases[ci & 3])

    def _bt(ps: str) -> str:
        return "".join(aa2c[i][int(rng.integers(len(aa2c[i])))] for ch in ps if (i := _tbl.AA_ALPHABET.find(ch)) >= 0 and aa2c[i])

    old_fm = getattr(models, "fold_manifold", None)
    with _tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        t_fa = td / "trev.faa"; qp_fa = td / "qfwd.faa"; qx_fa = td / "qfwd.fna"
        t_fa.write_text("".join(f">{nm}\n{sq}\n" for nm, sq in t_rev_recs))
        qp_fa.write_text("".join(f">{nm}\n{sq}\n" for nm, sq in q_fwd_recs))
        qx_fa.write_text("".join(f">{nm}\n{_bt(sq[:350])}\n" for nm, sq in q_fwd_recs))

        tmp_init_npz = td / UNIV_FOLD_FILENAME
        np.savez_compressed(tmp_init_npz, **univ_d)
        models.fold_manifold = UniversalFoldManifold(tmp_init_npz, expected_sha256=models.model_sha256, expected_dim=models.runner.hidden_size)
        cal_ix = _eng.index(t_fa, td / "trev.pxdb", models=models, quiet=True)
        q_map = {nm: i for i, (nm, _) in enumerate(q_fwd_recs)}
        outfmt_s = "qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qlen slen"

        try:
            for tag, is_p, q_fa, cal_j_loc, cal_e_obj in [
                ("bp", True, qp_fa, models.cal_joint_blastp, models.cal_evo_blastp),
                ("bx", False, qx_fa, models.cal_joint, models.cal_evo),
            ]:
                q_lens_arr = np.array([len(sq) if is_p else len(sq[:350]) * 3 for _, sq in q_fwd_recs], dtype=np.float64)
                cal_c = _ev.EValueCalibrator(cal_j_loc.lam0, cal_j_loc.K0, cal_j_loc.fs_pen, cal_j_loc.h_entropy, cal_j_loc.lam_rev, cal_j_loc.K_rev)

                # Step 1: Exact direct bisection on lam_c (keeping K_c == cal_j_loc.K0 for exact Nt scale invariance!)
                # Evaluates the ACTUAL nonlinear E_{J,corrob} output on the unlabeled reversed-target null (zero proxy error!),
                # finding the largest lam_c <= cal_j_loc.lam0 satisfying P_null(E_c <= tau) <= tau across 4 upper-tail decades!
                K_fixed = float(cal_j_loc.K0)
                tail_taus = (0.1, 0.01, 0.001, 0.0001)
                tail_exp = tuple(len(q_fwd_recs) * (1.0 - math.exp(-t_v)) for t_v in tail_taus)

                def _eval_lam_valid(lam_try: float) -> bool:
                    univ_d[f"lam_c_{tag}"] = np.array(lam_try, dtype=np.float64)
                    univ_d[f"K_c_{tag}"] = np.array(K_fixed, dtype=np.float64)
                    univ_d[f"m_eff_3ch_{tag}"] = np.array(1.0, dtype=np.float64)
                    tmp_npz = td / UNIV_FOLD_FILENAME
                    np.savez_compressed(tmp_npz, **univ_d)
                    models.fold_manifold = UniversalFoldManifold(tmp_npz, expected_sha256=models.model_sha256, expected_dim=models.runner.hidden_size)
                    tsv_c = td / f"cal_{tag}.tsv"
                    old_ke, old_le = cal_e_obj.K0, cal_e_obj.lam0
                    old_kj, old_lj = cal_j_loc.K0, cal_j_loc.lam0
                    cal_e_obj.K0, cal_e_obj.lam0 = 1e30, 1e-6
                    cal_j_loc.K0, cal_j_loc.lam0 = 1e30, 1e-6
                    try:
                        if is_p:
                            _modes.blastp(q_fa, cal_ix, out_tsv=tsv_c, models=models, evalue=0.1, max_target_seqs=50, outfmt=outfmt_s, return_hits=False, quiet=True)
                        else:
                            _eng.search(q_fa, cal_ix, out_tsv=tsv_c, models=models, evalue=0.1, max_target_seqs=50, outfmt=outfmt_s, use_dense_prefilter=True, return_hits=False, quiet=True)
                    finally:
                        cal_e_obj.K0, cal_e_obj.lam0 = old_ke, old_le
                        cal_j_loc.K0, cal_j_loc.lam0 = old_kj, old_lj
                    best_q: dict[str, float] = {}
                    for ln in tsv_c.read_text().splitlines():
                        if not ln.strip():
                            continue
                        c = ln.split("\t")
                        ev_v = float(c[10])
                        if c[0] not in best_q or ev_v < best_q[c[0]]:
                            best_q[c[0]] = ev_v
                    vals = list(best_q.values())
                    for t_v, e_v in zip(tail_taus, tail_exp):
                        if sum(1 for v in vals if v <= t_v) > e_v:
                            return False
                    return True

                lo_l, hi_l = 0.08, float(cal_j_loc.lam0)
                for _ in range(8):
                    mid_l = 0.5 * (lo_l + hi_l)
                    if _eval_lam_valid(mid_l):
                        lo_l = mid_l
                    else:
                        hi_l = mid_l
                cal_c.lam0, cal_c.K0 = round(lo_l, 4), K_fixed

                univ_d[f"lam_c_{tag}"] = np.array(cal_c.lam0, dtype=np.float64)
                univ_d[f"K_c_{tag}"] = np.array(cal_c.K0, dtype=np.float64)

                # Exact 3-channel Bonferroni multiplicity M = 3.0 for min(E_evo, E_{J,local}, E_{J,corrob}) (analogous to M = 2.0 for 2 channels)
                univ_d[f"m_eff_3ch_{tag}"] = np.array(3.0, dtype=np.float64)
        finally:
            models.fold_manifold = old_fm

    if save_npz_path is not None:
        np.savez_compressed(save_npz_path, **univ_d)
        models.fold_manifold = UniversalFoldManifold(save_npz_path, expected_sha256=models.model_sha256, expected_dim=models.runner.hidden_size)
    return univ_d
