"""Row-local stability certificates for float32 product quantizers.

A separated interval proves the same choice over every supported reduction
tree. An overlapping interval says nothing: such codes must be computed at
the original physical shape.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _proved(X, C, B, Code, Out, M: tl.constexpr, K: tl.constexpr, D: tl.constexpr,
            W: tl.constexpr, EPS: tl.constexpr, TINY: tl.constexpr, LIMIT: tl.constexpr,
            PROPOSE: tl.constexpr):
    # One complete feature group. No interaction across rows or launches.
    i = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, K)
    z = tl.arange(0, W)
    v = (i % M) * K + j
    xf = tl.load(X + i * D + z, z < D, other=0.)
    cf = tl.load(C + v[:, None] * D + z[None, :], z[None, :] < D, other=0.)
    bf = tl.load(B + v)
    x = xf.to(tl.float64)
    c = cf.to(tl.float64)
    b = bf.to(tl.float64)
    xmag = tl.abs(xf).to(tl.uint32, bitcast=True)
    cmag = tl.abs(cf).to(tl.uint32, bitcast=True)
    bmag = tl.abs(bf).to(tl.uint32, bitcast=True)
    # Exclude subnormal operands even on devices that flush them to zero.
    valid = ((xmag == 0) | (tl.abs(x) >= TINY)) & (tl.abs(x) <= LIMIT)
    vc = ((cmag == 0) | (tl.abs(c) >= TINY)) & (tl.abs(c) <= LIMIT)
    vb = ((bmag == 0) | (tl.abs(b) >= TINY)) & (tl.abs(b) <= LIMIT * LIMIT * D)
    ok = tl.min(valid.to(tl.int32), 0) & tl.min(tl.min(vc.to(tl.int32), 1) & vb.to(tl.int32), 0)
    terms = c * x[None, :]
    middle = b - 2. * tl.sum(terms, 1)
    scale = tl.abs(b) + 2. * tl.sum(tl.abs(terms), 1)
    # Each path has at most D + 3 rounded binary32 operations. One ulp
    # (twice round-to-nearest unit roundoff) also covers the binary64
    # reference, bound computation and interval endpoints. Two times
    # (2D+2) terms bounds a flush at every product, sum and epilogue,
    # with the factor two for the scale of the dot product.
    gamma: tl.constexpr = ((D + 3) * EPS) / (1. - (D + 3) * EPS)
    radius = gamma * scale + (4 * D + 4) * TINY * (1. + gamma)
    if PROPOSE:
        a = tl.argmin(middle, 0).to(tl.int32)
        tl.store(Code + i, a)
    else:
        a = tl.load(Code + i).to(tl.int32)
    win = tl.max(tl.where(j == a, middle + radius, -float("inf")), 0)
    other = tl.min(tl.where(j != a, middle - radius, float("inf")), 0)
    tl.store(Out + i, ok & (a >= 0) & (a < K) & (win < other))


def separated(x, c, n2, chosen, *, propose=False):
    """Check the existing squared norm minus twice the inner product."""
    m, k, d = c.shape
    n = x.shape[0]
    out = torch.empty((n, m), dtype=torch.bool, device=x.device)
    f = torch.finfo(torch.float32)
    # Keep all partial sums and scaled terms strictly below overflow.
    limit = float(2 ** math.floor(math.log2(math.sqrt(f.max / (4 * d)))))
    if propose and not chosen.is_contiguous():
        raise ValueError("chosen must be contiguous when propose=True")
    if n:
        with torch.cuda.device(x.device):
            _proved[(n * m,)](x.contiguous(), c.contiguous(), n2.contiguous(), chosen.contiguous(), out,
                              m, k, d, triton.next_power_of_2(d), f.eps, f.tiny, limit, propose,
                              num_warps=triton.cdiv(k, 32))
    return out


def residues(x, codebooks, packed):
    """Induct over the four selected residual steps, retaining their exact rounding."""
    norms = (codebooks * codebooks).sum(dim=-1)
    valid = torch.ones(len(x), device=x.device, dtype=torch.bool)
    for j, c in enumerate(codebooks):
        a = ((packed >> (4 * j)) & 15).long()
        valid &= separated(x, c[None, :, :], norms[j:j+1], a).ravel()
        if j + 1 < len(codebooks):
            x = x - c[a]
    return valid


def pooled_candidates(embeddings, centroids, device):
    """Propose only codes whose entire row is certified over FP32 reductions."""
    x = torch.from_numpy(embeddings).to(device)
    c = torch.from_numpy(centroids).to(device)
    chosen = torch.empty((len(x), len(c)), device=device, dtype=torch.uint8)
    good = separated(x, c, (c * c).sum(dim=-1), chosen, propose=True).all(dim=-1)
    return chosen.cpu().numpy(), good.cpu().numpy()


def certify_pooled(stable, embeddings, centroids, codes, device):
    from .quantize import PQ_TILE
    c = torch.from_numpy(centroids).to(device)
    n2 = (c * c).sum(dim=-1)
    for s in range(0, len(stable), PQ_TILE):
        part = slice(s, s + PQ_TILE)
        x = torch.from_numpy(embeddings[part]).to(device)
        a = torch.from_numpy(codes[part]).to(device)
        stable[part] &= separated(x, c, n2, a).all(dim=-1).cpu().numpy()
