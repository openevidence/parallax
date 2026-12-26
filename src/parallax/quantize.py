"""RVQ-4x16 PSSM residual quantization (2 B/res) and PQ-60 dense embedding compression (60 B/target)."""

from __future__ import annotations
import numpy as np
import torch


def fit_rvq_4x16(residuals: np.ndarray, n_iters: int = 25, seed: int = 42, device: str = "cuda") -> np.ndarray:
    """Fit 4-stage x 16-centroid Residual Vector Quantizer on (N, 20) float32 residuals."""
    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    N = residuals.shape[0]
    rng = np.random.default_rng(seed)
    if N > 400_000:
        sub = residuals[rng.choice(N, 400_000, replace=False)]
    else:
        sub = residuals
    x = torch.from_numpy(np.ascontiguousarray(sub, dtype=np.float32)).to(dev)
    cb = np.zeros((4, 16, 20), dtype=np.float32)
    rem = x.clone()
    for st in range(4):
        idx = torch.from_numpy(rng.choice(rem.shape[0], 16, replace=(rem.shape[0] < 16))).to(dev)
        c = rem[idx].clone()
        for _ in range(n_iters):
            d2 = torch.cdist(rem, c, p=2.0)
            a = d2.argmin(dim=1)
            for k in range(16):
                m = a == k
                if m.any():
                    c[k] = rem[m].mean(dim=0)
        cb[st] = c.cpu().numpy()
        d2 = torch.cdist(rem, c, p=2.0)
        rem = rem - c[d2.argmin(dim=1)]
    return cb


@torch.no_grad()
def encode_rvq_4x16(residuals: np.ndarray, codebooks: np.ndarray, device: str = "cuda", batch: int = 131_072) -> np.ndarray:
    """Pack 4 x 4-bit RVQ codes into a single uint16 per residue (2 B/res)."""
    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    cb_t = torch.from_numpy(np.ascontiguousarray(codebooks, dtype=np.float32)).to(dev)
    N = residuals.shape[0]
    out = np.empty(N, dtype=np.uint16)
    for s in range(0, N, batch):
        e = min(N, s + batch)
        rem = torch.from_numpy(np.ascontiguousarray(residuals[s:e], dtype=np.float32)).to(dev)
        packed = torch.zeros(e - s, dtype=torch.int32, device=dev)
        for st in range(4):
            c = cb_t[st]
            a = torch.cdist(rem, c, p=2.0).argmin(dim=1)
            packed |= (a.to(torch.int32) << (4 * st))
            rem = rem - c[a]
        out[s:e] = packed.cpu().numpy().astype(np.uint16)
    return out


# -----------------------------------------------------------------------------
# Dense Embedding Product Quantizer (M=60 for 480-d backward compat, M=64 for 640/1024/1280-d)
PQ_M = 60
PQ_K = 256
PQ_TILE = 32_768
RVQ_TILE = 524_288
_FIT_ROWS = 120_000
_FIT_GROUP = 12


def _float_tensor(values):
    # A one-row slice of a reversed matrix can be C-contiguous yet have
    # a negative leading stride. Flatten in logical order before the view.
    a = np.asarray(values, dtype=np.float32)
    return torch.from_numpy(a.ravel()).view(a.shape)


def _cuda_assignment():
    """Fused row kernel on installations with the optional CUDA compiler."""
    try:
        from ._assignment import nearest
    except ModuleNotFoundError as exc:
        if exc.name != "triton":
            raise
        return None
    return nearest


def pq_workspace(shape: tuple[int, int], m: int, *, fit: bool) -> int:
    """Peak temporary tensor bytes for fitting or assigning one PQ tile."""
    n, d = map(int, shape)
    row = np.dtype(np.float32).itemsize
    codebook = PQ_K * (d + m)
    if fit:
        if n <= PQ_K:
            return 0
        rows, sub = min(n, _FIT_ROWS), min(m, _FIT_GROUP)
        # Input, one product, one extra plane of norms, reductions and int64 assignments.
        words = codebook + rows * (d + (sub + 1) * PQ_K + 3 * sub)
    elif _cuda_assignment() is not None:
        # One temporary for the squared norms, or the input and compact
        # output of one tile. No row-by-centroid score matrix is written.
        words = codebook + max(codebook, min(n, PQ_TILE) * (d + m))
    else:
        # The input and its transpose overlap; only the latter coexists with the product.
        rows = min(n, PQ_TILE)
        words = codebook + rows * max(2 * d, d + m * PQ_K, (PQ_K + 3) * m)
    return row * words


def pq_m_for_dim(D: int) -> int:
    """Return PQ subspace count M dividing D cleanly (60 for 480-d, 64 for 640/1024/1280-d)."""
    if D % 60 == 0:
        return 60
    if D % 64 == 0:
        return 64
    for m in range(64, 0, -1):
        if D % m == 0:
            return m
    return 1


@torch.no_grad()
def fit_pq60(
    emb_c: np.ndarray,
    n_iters: int = 15,
    seed: int = 42,
    device: str = "cuda",
    canon_order: np.ndarray | None = None,
) -> np.ndarray:
    """Fit M-subspace Product Quantizer centroids deterministically (zero RNG, order- & seed-invariant).

    Rows are ordered canonically (by caller-provided sequence order `canon_order` or deterministic
    float64-stable projection fallback), subsampled and initialized by uniform stride, and updated
    via deterministic CPU float64 sums (eliminating CUDA atomic `index_add_` non-determinism).
    """
    del seed  # Fully deterministic: invariant to seed choice
    N, D = emb_c.shape
    M = pq_m_for_dim(D)
    ds = D // M
    if N == 0:
        return np.zeros((M, PQ_K, ds), dtype=np.float32)
    if canon_order is not None and len(canon_order) == N:
        emb_ord = np.ascontiguousarray(emb_c[canon_order], dtype=np.float32)
    else:
        # Deterministic content fallback when called standalone without sequence keys
        proj = emb_c.astype(np.float64, copy=False) @ np.linspace(1.0, 2.0, D, dtype=np.float64)
        ord_idx = np.argsort(proj, kind="mergesort")
        emb_ord = np.ascontiguousarray(emb_c[ord_idx], dtype=np.float32)
    if N <= PQ_K:
        cb = np.zeros((M, PQ_K, ds), dtype=np.float32)
        sub = emb_ord.reshape(N, M, ds).transpose(1, 0, 2)
        cb[:, :N, :] = sub
        return cb
    n_fit = min(N, _FIT_ROWS)
    idx_sub = np.linspace(0, N - 1, n_fit, dtype=np.int64) if N > n_fit else np.arange(N, dtype=np.int64)
    use_gpu = str(device).startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_gpu else "cpu")
    x_cpu = np.ascontiguousarray(emb_ord[idx_sub], dtype=np.float32).reshape(n_fit, M, ds)
    x_m_cpu = np.ascontiguousarray(x_cpu.transpose(1, 0, 2), dtype=np.float32)  # (M, n_fit, ds)
    init_idx = np.linspace(0, n_fit - 1, PQ_K, dtype=np.int64)
    c_cpu = np.ascontiguousarray(x_m_cpu[:, init_idx, :], dtype=np.float32)  # (M, PQ_K, ds)

    x_m_dev = torch.from_numpy(x_m_cpu).to(dev)
    c_dev = torch.from_numpy(c_cpu).to(dev)
    for _ in range(n_iters):
        for m0 in range(0, M, _FIT_GROUP):
            m1 = min(M, m0 + _FIT_GROUP)
            xm = x_m_dev[m0:m1]
            cm = c_dev[m0:m1]
            x2 = (xm * xm).sum(dim=-1, keepdim=True)
            c2 = (cm * cm).sum(dim=-1).unsqueeze(1)
            # Preserve both the matrix reduction and (x² + c²) - 2·dot.
            # Adding the two norms separately changes assignments at ties.
            dist = torch.bmm(xm, cm.transpose(1, 2))
            dist.mul_(-2.)
            for i in range(m1 - m0):
                dist[i].add_(x2[i] + c2[i])
            assign_np = dist.argmin(dim=-1).cpu().numpy()
            del dist, x2, c2
            # Deterministic float64 cluster accumulation on CPU (zero CUDA atomic nondeterminism!)
            for mi in range(m1 - m0):
                a_i = assign_np[mi]
                cnt = np.bincount(a_i, minlength=PQ_K).astype(np.float64)
                x_sub = x_m_cpu[m0 + mi].astype(np.float64)
                s_v = np.zeros((PQ_K, ds), dtype=np.float64)
                np.add.at(s_v, a_i, x_sub)
                nz = cnt > 0
                c_cpu[m0 + mi, nz] = (s_v[nz] / cnt[nz, None]).astype(np.float32)
            c_dev[m0:m1].copy_(torch.from_numpy(c_cpu[m0:m1]).to(dev))
    return c_cpu.astype(np.float32)

@torch.no_grad()
def encode_pq60(emb_c: np.ndarray, centroids: np.ndarray, device: str = "cuda", batch: int = PQ_TILE) -> np.ndarray:
    """Encode centered L2-normalized (N, D) float32 embeddings into (N, M) uint8 PQ codes."""
    N, D = emb_c.shape
    M = int(centroids.shape[0])
    ds = D // M
    if N == 0:
        return np.empty((0, M), dtype=np.uint8)
    use_gpu = str(device).startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_gpu else "cpu")
    c_t = _float_tensor(centroids).to(dev)
    c2 = (c_t * c_t).sum(dim=-1)
    assign = _cuda_assignment() if use_gpu else None
    out = np.empty((N, M), dtype=np.uint8)
    for s in range(0, N, batch):
        e = min(N, s + batch)
        xb = _float_tensor(emb_c[s:e]).to(dev).reshape(e - s, M, ds)
        if assign is not None:
            out[s:e] = assign(xb, c_t, c2).cpu().numpy()
            del xb
            continue
        xm = xb.permute(1, 0, 2).contiguous()
        # Retain the complete batched product shape: changing even the
        # number of subspaces can change GPU dot rounding at a midpoint.
        # Apply both pointwise operations in its own storage and discard
        # it before the next batch.
        del xb
        dist = torch.bmm(xm, c_t.transpose(1, 2))
        del xm
        dist.mul_(-2.0).add_(c2.unsqueeze(1))
        out[s:e] = dist.argmin(dim=-1).transpose(0, 1).to(torch.uint8).cpu().numpy()
        del dist
    return out


import ctypes as _ctypes
_PQ_CUDA_FN = _PQ_RANK = _PQ_CHOOSE = None
try:
    from .dp import _CUDA_LIB as _PQ_CUDA_LIB
    if _PQ_CUDA_LIB is not None and hasattr(_PQ_CUDA_LIB, "parallax_cuda_pq_lut"):
        _PQ_CUDA_LIB.parallax_cuda_pq_lut.argtypes = [_ctypes.c_int] * 4 + [_ctypes.c_void_p] * 4
        _PQ_CUDA_LIB.parallax_cuda_pq_lut.restype = _ctypes.c_int
        _PQ_CUDA_FN = _PQ_CUDA_LIB.parallax_cuda_pq_lut
        _PQ_RANK = _PQ_CUDA_LIB.parallax_cuda_pq_rank
        _PQ_RANK.argtypes = [_ctypes.c_int] * 4 + [_ctypes.c_void_p] * 8
        _PQ_RANK.restype = _ctypes.c_int
        _PQ_CHOOSE = _PQ_CUDA_LIB.parallax_cuda_pq_choose
        _PQ_CHOOSE.argtypes = [_ctypes.c_int] * 3 + [_ctypes.c_void_p] * 6
        _PQ_CHOOSE.restype = _ctypes.c_int
except Exception:
    _PQ_CUDA_FN = _PQ_RANK = _PQ_CHOOSE = None


def _pq_rank_tile(lut, codes, group, bias, norm, rank):
    """Return the FP32 scores and exact lexicographic int64 keys together."""
    nt, m = codes.shape
    nq = lut.shape[0]
    dev = lut.device
    if (lut.is_cuda and _PQ_RANK is not None and PQ_K == 256 and group in (15, 16)
            and 0 < nq <= 65535 and 0 < nt < 2**31 - 256 and 0 < m < 2**31 // 256
            and all(x.device == dev and x.is_contiguous() for x in (lut, bias, norm, rank))
            and lut.shape == (nq, m * 256) and bias.numel() == nq and norm.numel() == nt
            and rank.numel() == nt and codes.device == dev and codes.dtype == torch.uint8
            and lut.dtype == bias.dtype == norm.dtype == torch.float32 and rank.dtype == torch.int32):
        with torch.cuda.device(dev):
            transposed = codes.T.contiguous()
            scores = torch.empty((nq, nt), dtype=torch.float32, device=dev)
            keys = torch.empty((nq, nt), dtype=torch.int64, device=dev)
            args = transposed, lut, bias, norm, rank, scores, keys
            rc = _PQ_RANK(nq, nt, m, group, *(x.data_ptr() for x in args),
                          torch.cuda.current_stream(dev).cuda_stream)
            if rc:
                raise RuntimeError(f"CUDA product-code ranking failed with error {rc}")
            return scores, keys
    scores = (_pq_accumulate(lut, codes, group) - bias) * norm.unsqueeze(0)
    rounded = torch.round(scores.to(torch.float64) * 1e6).to(torch.int64)
    return scores, (rounded << 31) + rank.to(torch.int64).unsqueeze(0)


def _pq_choose(key, scores, keep):
    """Select rows of *unique* score/rank pairs; no approximate ties."""
    n, width = key.shape
    if (_PQ_CHOOSE is not None and key.is_cuda and scores.device == key.device
            and scores.shape == key.shape and key.is_contiguous() and scores.is_contiguous()
            and key.dtype == torch.int64 and scores.dtype == torch.float32
            and 0 < n < 2**31 and 0 < keep <= min(256, width) and width < 2**31 - 256):
        with torch.cuda.device(key.device):
            out = tuple(torch.empty((n, keep), dtype=d, device=key.device)
                        for d in (torch.int64, torch.float32, torch.int64))
            rc = _PQ_CHOOSE(n, width, keep, key.data_ptr(), scores.data_ptr(),
                            *(x.data_ptr() for x in out), torch.cuda.current_stream(key.device).cuda_stream)
            if rc:
                raise RuntimeError(f"CUDA product-code selection failed with error {rc}")
            return out
    keys, pos = torch.topk(key, keep, dim=1, largest=True, sorted=False)
    return keys, torch.gather(scores, 1, pos), pos


def _pq_accumulate(lut: torch.Tensor, codes_u8_bt_m: torch.Tensor, group: int) -> torch.Tensor:
    """Sum PQ LUT scores: coalesced CUDA kernel on GPU, stock flat gather on CPU."""
    bt, n_sub = codes_u8_bt_m.shape
    nq = lut.shape[0]
    if lut.is_cuda and lut.dtype == torch.float32 and _PQ_CUDA_FN is not None and group in (15, 16) and PQ_K == 256:
        codes_t = codes_u8_bt_m.T.contiguous()
        dev = lut.device
        with torch.cuda.device(dev):
            scores = torch.empty((nq, bt), dtype=torch.float32, device=dev)
            stream = torch.cuda.current_stream(dev).cuda_stream
            for start in range(0, nq, 65535):
                rc = _PQ_CUDA_FN(
                    min(65535, nq - start), bt, n_sub, group,
                    codes_t.data_ptr(), lut[start:].data_ptr(), scores[start:].data_ptr(), stream,
                )
                if rc:
                    raise RuntimeError(f"CUDA product-code accumulation failed with error {rc}")
        return scores
    # Stock flat gather fallback (fastest on CPU & non-divisible M)
    m_off = (torch.arange(n_sub, device=lut.device, dtype=torch.int64) * PQ_K).unsqueeze(0)
    t_idx_flat = codes_u8_bt_m.to(torch.int64) + m_off
    if not lut.is_cuda:
        lut64 = lut.to(torch.float64)
        scores64 = torch.zeros((nq, bt), dtype=torch.float64, device=lut.device)
        for m0 in range(0, n_sub, group):
            m1 = min(n_sub, m0 + group)
            idx_sl = t_idx_flat[:, m0:m1].reshape(-1)
            scores64 += lut64[:, idx_sl].reshape(nq, bt, m1 - m0).sum(dim=2)
        return scores64.to(torch.float32)
    scores = torch.zeros((nq, bt), dtype=torch.float32, device=lut.device)
    for m0 in range(0, n_sub, group):
        m1 = min(n_sub, m0 + group)
        idx_sl = t_idx_flat[:, m0:m1].reshape(-1)
        scores += lut[:, idx_sl].reshape(nq, bt, m1 - m0).sum(dim=2)
    return scores


@torch.no_grad()
def pq60_topk_cosine(
    q_emb: np.ndarray,
    t_codes_u8: np.ndarray,
    centroids: np.ndarray,
    top_k: int,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Memory-bounded asymmetric PQ top-K cosine retrieval (supports any M dividing D)."""
    Q, D = q_emb.shape
    N = t_codes_u8.shape[0]
    K = min(int(top_k), N)
    if Q == 0 or K <= 0:
        return np.empty((Q, 0), dtype=np.int32), np.empty((Q, 0), dtype=np.float32)
    M = int(centroids.shape[0])
    ds = D // M
    use_gpu = str(device).startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_gpu else "cpu")
    c_t = torch.from_numpy(np.ascontiguousarray(centroids, dtype=np.float32)).to(dev)

    t_chunk = min(N, 262_144 if use_gpu else 65_536)
    q_chunk = max(1, min(Q, (32_000_000 if use_gpu else 16_000_000) // max(1, t_chunk)))
    out_idx = np.empty((Q, K), dtype=np.int32)
    out_sc = np.empty((Q, K), dtype=np.float32)
    m_off = (torch.arange(M, device=dev, dtype=torch.int64) * PQ_K).unsqueeze(0)

    for qs in range(0, Q, q_chunk):
        qe = min(Q, qs + q_chunk)
        bq = qe - qs
        qb = torch.from_numpy(np.ascontiguousarray(q_emb[qs:qe], dtype=np.float32)).to(dev).reshape(bq, M, ds)
        lut = torch.einsum("qmd,mkd->qmk", qb, c_t).contiguous()
        lut_flat = lut.reshape(bq, M * PQ_K)

        best_val = None
        best_idx = None
        for ts in range(0, N, t_chunk):
            te = min(N, ts + t_chunk)
            bt = te - ts
            tc = torch.from_numpy(np.array(t_codes_u8[ts:te], dtype=np.uint8, copy=True)).to(dev, non_blocking=True)
            scores = _pq_accumulate(lut_flat, tc, 16 if (M % 16 == 0) else 15)
            k_loc = min(K, bt)
            tv, ti = torch.topk(scores, k=k_loc, dim=1)
            ti = ti + ts
            if best_val is None:
                best_val, best_idx = tv, ti
            else:
                mv = torch.cat([best_val, tv], dim=1)
                mi = torch.cat([best_idx, ti], dim=1)
                best_val, pos = torch.topk(mv, k=K, dim=1)
                best_idx = torch.gather(mi, 1, pos)
        out_idx[qs:qe] = best_idx.cpu().numpy().astype(np.int32)
        out_sc[qs:qe] = best_val.cpu().numpy().astype(np.float32)
    return out_idx, out_sc


@torch.no_grad()
def pq60_topk_windows_cosine(
    win_emb_c: np.ndarray,
    win_valid: np.ndarray,
    t_codes_u8: np.ndarray,
    centroids: np.ndarray,
    top_k: int,
    device: str = "cuda",
    return_scores: bool = False,
):
    """Memory-bounded asymmetric PQ top-K per DNA window, taking max over 3 reading frames."""
    W, _, D = win_emb_c.shape
    N = t_codes_u8.shape[0]
    K = min(int(top_k), N)
    if W == 0 or K <= 0:
        e_i = np.empty((W, 0), dtype=np.int32)
        return (e_i, np.empty((W, 0), dtype=np.float32)) if return_scores else e_i
    M = int(centroids.shape[0])
    ds = D // M
    use_gpu = str(device).startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_gpu else "cpu")
    c_t = torch.from_numpy(np.ascontiguousarray(centroids, dtype=np.float32)).to(dev)

    t_chunk = min(N, 262_144 if use_gpu else 65_536)
    w_chunk = max(1, min(W, (10_000_000 if use_gpu else 4_000_000) // max(1, t_chunk)))
    out_idx = np.empty((W, K), dtype=np.int32)
    out_sc = np.empty((W, K), dtype=np.float32) if return_scores else None
    m_off = (torch.arange(M, device=dev, dtype=torch.int64) * PQ_K).unsqueeze(0)

    for ws in range(0, W, w_chunk):
        we = min(W, ws + w_chunk)
        cw = we - ws
        qb = torch.from_numpy(np.ascontiguousarray(win_emb_c[ws:we].reshape(cw * 3, M, ds), dtype=np.float32)).to(dev)
        lut_flat = torch.einsum("qmd,mkd->qmk", qb, c_t).contiguous().reshape(cw * 3, M * PQ_K)
        vm = torch.from_numpy(np.ascontiguousarray(win_valid[ws:we], dtype=bool)).to(dev).unsqueeze(-1)

        best_val = None
        best_idx = None
        for ts in range(0, N, t_chunk):
            te = min(N, ts + t_chunk)
            bt = te - ts
            tc = torch.from_numpy(np.array(t_codes_u8[ts:te], dtype=np.uint8, copy=True)).to(dev, non_blocking=True)
            scores = _pq_accumulate(lut_flat, tc, 16 if (M % 16 == 0) else 15)
            w_sc = scores.view(cw, 3, bt).masked_fill(~vm, -1e4).max(dim=1).values
            k_loc = min(K, bt)
            tv, ti = torch.topk(w_sc, k=k_loc, dim=1)
            ti = ti + ts
            if best_val is None:
                best_val, best_idx = tv, ti
            else:
                mv = torch.cat([best_val, tv], dim=1)
                mi = torch.cat([best_idx, ti], dim=1)
                best_val, pos = torch.topk(mv, k=K, dim=1)
                best_idx = torch.gather(mi, 1, pos)
        out_idx[ws:we] = best_idx.cpu().numpy().astype(np.int32)
        if out_sc is not None:
            out_sc[ws:we] = best_val.cpu().numpy().astype(np.float32)
    return (out_idx, out_sc) if return_scores else out_idx


@torch.no_grad()
def encode_rvq_4x16_tensor(residuals_gpu: torch.Tensor, cb_gpu: torch.Tensor, batch: int = RVQ_TILE) -> torch.Tensor:
    """Zero-copy on-GPU RVQ 4x16 encoder returning int32 codes directly on GPU."""
    N = int(residuals_gpu.shape[0])
    dev = residuals_gpu.device
    out_i32 = torch.empty(N, dtype=torch.int32, device=dev)
    c_norm2 = (cb_gpu * cb_gpu).sum(dim=2)
    assign = _cuda_assignment() if dev.type == "cuda" else None
    cb_t = cb_gpu.transpose(1, 2).contiguous() if assign is None else None
    for s in range(0, N, batch):
        e = min(N, s + batch)
        rem = residuals_gpu[s:e].to(torch.float32)
        packed = torch.zeros(e - s, dtype=torch.int32, device=dev)
        for st in range(4):
            if assign is not None:
                a = assign(rem, cb_gpu[st:st+1], c_norm2[st:st+1]).flatten().long()
            else:
                scores = torch.addmm(c_norm2[st], rem, cb_t[st], beta=1.0, alpha=-2.0)
                a = scores.argmin(dim=1)
            packed |= (a.to(torch.int32) << (4 * st))
            if st < 3:
                rem = rem - cb_gpu[st][a]
        out_i32[s:e] = packed
    return out_i32
