"""Fixed-order binary32 assignment for both target codebooks.

A library product can change its reduction order (and even where the bias
is added) when an otherwise identical row moves to a shorter matrix. Choose
one operation order instead. There are no reductions across records: even
at a midpoint, the file layout and the set of other rows are immaterial.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _assign(X, C, Norm, Codes, N, M: tl.constexpr, K: tl.constexpr,
            D: tl.constexpr, SITES: tl.constexpr, ROWS: tl.constexpr):
    i = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    m = tl.program_id(1)
    j = tl.arange(0, SITES)
    p = (i * M + m) * D
    v = m * K + j
    dot = tl.full((ROWS, SITES), 0., tl.float32)
    for r in tl.static_range(D):
        x = tl.load(X + p + r, i < N, other=0.).to(tl.float32)
        y = tl.load(C + v * D + r, j < K, other=0.).to(tl.float32)
        dot = tl.fma(x[:, None], y[None, :], dot)
    b = tl.load(Norm + v, j < K, other=float("inf")).to(tl.float32)
    score = b[None, :] - 2. * dot
    # Match argmin: leftmost minimum, or the first NaN if any. An
    # inactive lane is never a candidate, including for a nonfinite row.
    score = tl.where(j[None, :] < K, score, float("inf"))
    nan = tl.min(tl.where(score != score, j[None, :], K), axis=1)
    best = tl.argmin(score, axis=1, tie_break_left=True)
    tl.store(Codes + i * M + m, tl.where(nan < K, nan, best), i < N)


def nearest(x, centers, norms):
    """Return one uint8 code per row and feature group, without a score tensor."""
    n = len(x)
    m, k, d = centers.shape
    if x.numel() != n * m * d or not 1 <= k <= 256:
        raise ValueError("The feature dimensions and byte codebook must agree")
    out = torch.empty((n, m), device=x.device, dtype=torch.uint8)
    if n:
        # Tile 16 candidate values per lane of the default four warps.
        # Neither scheduling constant participates in an arithmetic order.
        sites = triton.next_power_of_2(k)
        rows = 4 * 32 * 16 // sites
        with torch.cuda.device(x.device):
            _assign[(triton.cdiv(n, rows), m)](x.contiguous(), centers.contiguous(),
                                              norms.contiguous(), out, n, m, k, d, sites, rows,
                                              num_warps=4, enable_fp_fusion=False)
    return out
