#!/usr/bin/env python3
"""Fit the constants of the structure-search engine from unlabelled structures.

    python scripts/fit_structure_basis.py STRUCTURES -o src/parallax/_data/structure_basis.npz

The shipped file was made from the SCOPe40 2.08 domain structures with --assemble. The order of the files and
the way entries are split into chains decide which structures are sampled, so a new fit gives slightly
different constants and the same accuracy within about a point.

STRUCTURES is a directory or archive of structure files, or an .npz with xyz (or X), aa, brk, off and names.
No class label, homology table or benchmark result is read. The null distribution comes from decoys: the
same chains with the C-alpha trace and the sequence read from the other end, which keeps composition,
compactness and secondary-structure content but leaves no relatives. Steps:

1. whiten the residue and block descriptors, and quantize the block descriptors (k-means);
2. align real chains with decoys; regress the mean and variance of each evidence channel on chain length;
3. align real chains with a panel of real chains; learn to predict from a chain's own summary how it
   scores against unrelated structures;
4. fit the tail of the corrected decoy scores above their 99.9th percentile, which fixes P(z > s), and
   find the score at which a pair is as likely related as not when one pair in PRIOR is related;
5. measure how strongly the scores of two related chains against the same decoy correlate.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from parallax import struct3d as s3  # noqa: E402

NF, ND, PM, PK, NG, RG = 96, 32, 8, 16, 117, 36
PRIOR = 1000          # one pair in a thousand is related: the order found among domains of the PDB
SPAN = 8.0            # related pairs spread over about this range of scores above the noise
SQUASH = 10.0         # as in structure_null.hpp


def load(path: str) -> s3.Chains:
    if path.endswith(".npz"):
        z = np.load(path)
        x = z["xyz"] if "xyz" in z else z["X"]
        x = x[:, :3] if x.ndim == 3 else x
        return s3.Chains(x.astype(np.float64), z["aa"], z["brk"], z["off"].astype(np.int64), [str(n) for n in z["names"]] if "names" in z else [])
    return s3.read_chains(path)


def reverse(c: s3.Chains) -> s3.Chains:
    order = np.concatenate([np.arange(b - 1, a - 1, -1) for a, b in zip(c.off[:-1], c.off[1:])])
    brk = np.zeros(len(order), np.uint8)
    for a, b in zip(c.off[:-1], c.off[1:]):
        brk[a] = 1
        brk[a + 1:b] = c.brk[a + 1:b][::-1]
    return s3.Chains(c.xyz[order], c.aa[order], brk, c.off, [])


def whiten(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = f.astype(np.float64)
    mu = f.mean(0)
    sd = f.std(0) + 1e-6
    val, vec = np.linalg.eigh(np.cov(((f - mu) / sd).T, bias=True))
    val, vec = val[::-1][:ND], vec[:, ::-1][:, :ND]
    vec = vec * np.where(vec[np.abs(vec).argmax(0), np.arange(ND)] < 0, -1, 1)
    return mu, vec / np.sqrt(np.maximum(val, 0) + 1e-3) / sd[:, None]


def kmeans(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    c = x[[((x - x.mean(0)) ** 2).sum(1).argmin()]]
    d = np.full(len(x), np.inf)
    for _ in range(PK - 1):                                   # k-means++ seeding
        d = np.minimum(d, ((x - c[-1]) ** 2).sum(1))
        c = np.vstack([c, x[rng.choice(len(x), p=d / d.sum())]])
    for _ in range(25):
        a = ((x[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        c = np.stack([x[a == k].mean(0) if (a == k).any() else c[k] for k in range(PK)])
    return c


def covariates(la: np.ndarray, lb: np.ndarray, lo: float, hi: float) -> np.ndarray:
    a = np.clip(np.log(np.minimum(la, lb)), lo, hi)
    b = np.clip(np.log(np.maximum(la, lb)), lo, hi) - a
    a = a - 5
    return np.stack([np.ones_like(a), a, a * a, b, a * b], -1)


def channels(o: np.ndarray, la: np.ndarray, lb: np.ndarray) -> np.ndarray:
    r = (la.astype(float) * lb) ** 0.25
    return np.stack([(o[:, 0] - o[:, 1]) / r, o[:, 2] / r, o[:, 3]], -1).astype(float)


def all_pairs(n: int, m: int) -> np.ndarray:
    return np.stack(np.meshgrid(np.arange(n), np.arange(m), indexing="ij"), -1).reshape(-1, 2)


def tail(s: np.ndarray) -> tuple[float, float, float]:
    """Exponential excess over the 99.9th percentile; P(z > s) = 1 / (1 + exp(lambda (s - mu)))."""
    u = np.quantile(s, 0.999)
    lam = 1 / (s[s > u] - u).mean()
    return lam, u - np.log(0.999 / 0.001) / lam, u


def midpoint(lam: float, mu: float, span: float) -> float:
    """Score at which related pairs, spread evenly over `span`, are as dense as unrelated ones."""
    grid = np.linspace(0, 20, 20001)
    e = np.exp(lam * (grid - mu))
    return float(grid[np.flatnonzero((lam * e / (1 + e) ** 2 * PRIOR > 1 / span) & (grid > mu))[-1]])


def ridge(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Ridge regression with the penalty chosen on a held-out fifth; returns weights and constant."""
    test = rng.random(len(x)) < 0.2
    def solve(a, b, p):
        m, c = a.mean(0), b.mean()
        w = np.linalg.solve((a - m).T @ (a - m) + p * np.eye(a.shape[1]), (a - m).T @ (b - c))
        return np.r_[w, c - m @ w]
    score = {p: ((x[test] @ (w := solve(x[~test], y[~test], p))[:-1] + w[-1] - y[test]) ** 2).mean() for p in np.logspace(0, 5, 11)}
    return solve(x, y, min(score, key=score.get))


def torsion_density(bins: np.ndarray) -> np.ndarray:
    """Log density of (phi, psi) in bins of 10 degrees, smoothed over one bin, with one pseudo-count per bin."""
    b = bins[bins[:, 0] >= 0].astype(int)
    h = np.zeros((RG, RG))
    np.add.at(h, (b[:, 0], b[:, 1]), 1)
    g = np.minimum(np.arange(RG), RG - np.arange(RG))
    k = np.fft.fft(np.exp(-0.5 * g ** 2) / np.exp(-0.5 * g ** 2).sum())
    h = np.maximum(np.fft.ifft2(np.fft.fft2(h) * np.outer(k, k)).real, 0) + 1
    return np.log(h / h.sum())


def fit(c: s3.Chains, seed: int = 0, n_desc: int = 3000, n_pair: int = 3000, n_back: int = 10000, n_panel: int = 2000) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    length = np.diff(c.off)
    ok = np.flatnonzero(length >= 20)
    pick = lambda k: c.subset(np.sort(rng.choice(ok, min(k, len(ok)), replace=False)))
    take = pick(n_desc)
    w1, w2 = whiten(s3.descriptors(take)), whiten(s3.descriptors(take, "block"))
    z = np.clip((s3.descriptors(take, "block") - w2[0]) @ w2[1], -4, 4)
    z = z[rng.permutation(len(z))[:100_000]]
    code = np.stack([kmeans(z[:, m::PM], rng) for m in range(PM)])     # [PM, PK, ND / PM]
    out = dict(w1_mu=w1[0], w1_w=w1[1], w2_mu=w2[0], w2_w=w2[1], codebook=code, null_mean=np.zeros((3, 5)), null_logvar=np.zeros((3, 5)),
               null_scale=np.ones(3), null_law=np.array([0, 20, 0, 1, 0, 1, 1, 0, 0, 0.0]), chain_mu=np.zeros(NG), chain_sd=np.zeros(NG),
               chain_mean=np.zeros(2 * NG + 1), chain_logsd=np.zeros(2 * NG + 1), chain_bounds=np.zeros(4), torsion_logdensity=np.zeros((RG, RG)))

    out["torsion_logdensity"] = torsion_density(s3.descriptors(pick(n_back), "torsion"))

    # Everything below uses the C-alpha trace alone, which is what every input has.
    c = c._replace(xyz=c.xyz[:, 1]) if c.xyz.ndim == 3 else c

    # Channels against length, from decoys.
    real = pick(n_pair)
    decoy = reverse(real)
    n, L = len(real.off) - 1, np.diff(real.off)
    pr = all_pairs(n, n)
    pr = pr[pr[:, 0] != pr[:, 1]]                                      # a chain is not compared with its own reverse
    o, _ = s3.pair_evidence(decoy, real, pr, s3.pack_basis(out))
    la, lb = L[pr[:, 0]], L[pr[:, 1]]
    lo, hi = np.log(np.quantile(L, [0.001, 0.999]))
    x, y = covariates(la, lb, lo, hi), channels(o, la, lb)
    b = np.linalg.lstsq(x, y, rcond=None)[0]
    r = y - x @ b
    g = np.linalg.lstsq(x, np.log(r * r + 1e-2 * (r * r).mean(0)), rcond=None)[0]
    scale = np.exp(0.5 * x @ g)
    k = np.sqrt(((r / scale) ** 2).mean(0))
    total = (SQUASH * np.arcsinh(r / (k * scale) / SQUASH)).sum(1)
    law = np.array([lo, hi, total.mean(), total.std(), 0, 1, 1, 0, 0, 0.0])
    out.update(null_mean=b.T, null_logvar=g.T, null_scale=k, null_law=law)

    # Background of each chain against a panel of real chains. Relatives in the panel are discounted by the
    # probability that the pair is related, so the background is that of unrelated structures.
    lam, mu, u = tail((total - law[2]) / law[3])
    mid = midpoint(lam, mu, SPAN)
    back, panel = pick(n_back), pick(n_panel)
    zb = s3.pair_evidence(back, panel, all_pairs(len(back.off) - 1, len(panel.off) - 1), s3.pack_basis(out))[0][:, 4].reshape(len(back.off) - 1, -1)
    zb = np.maximum(zb, -5)
    m, s = zb.mean(1), zb.std(1)
    for _ in range(20):
        w = 1 / (1 + np.exp(lam * (zb - mid)))
        m = (w * zb).sum(1) / w.sum(1)
        s = np.sqrt((w * (zb - m[:, None]) ** 2).sum(1) / w.sum(1))
    f = s3.descriptors(back, "chain").astype(np.float64)
    fm, fs = f.mean(0), f.std(0)
    fs[fs < 1e-9] = 0
    q = np.clip((f - fm) / np.where(fs > 0, fs, 1), -4, 4) * (fs > 0)
    q = np.c_[q, q * q]
    cm, cs = ridge(q, m, rng), ridge(q, np.log(s), rng)
    pm, ps = q @ cm[:-1] + cm[-1], q @ cs[:-1] + cs[-1]
    print(f"background: correlation of prediction with measurement, mean {np.corrcoef(pm, m)[0, 1]:.3f}, log sd {np.corrcoef(ps, np.log(s))[0, 1]:.3f}")
    out.update(chain_mu=fm, chain_sd=fs, chain_mean=cm, chain_logsd=cs, chain_bounds=np.r_[np.quantile(pm, [0.001, 0.999]), np.quantile(ps, [0.001, 0.999])])

    # Law of the corrected score, from the same decoy pairs.
    s = s3.pair_evidence(decoy, real, pr, s3.pack_basis(out))[0][:, 4].astype(np.float64)
    fin = np.isfinite(s)
    law[4:6] = s[fin].mean(), s[fin].std()
    s = np.where(fin, (s - law[4]) / law[5], -5)
    lam, mu, u = tail(s)
    mid = midpoint(lam, mu, SPAN)
    law[6:8] = lam, mu

    # Correlation of two related chains over decoys.
    iu = np.stack(np.triu_indices(n, 1), 1)
    zr = s3.pair_evidence(real, real, iu, s3.pack_basis(out))[0][:, 4]
    dz = np.full((n, n), np.nan)
    dz[pr[:, 0], pr[:, 1]] = s
    dz -= np.nanmean(dz, 0)
    dz /= np.nanstd(dz, 0)
    rel = iu[zr > mid]
    rel = rel[rng.permutation(len(rel))[:5000]]
    rho = float(np.mean([np.nanmean(dz[:, i] * dz[:, j]) for i, j in rel]))
    law[8:] = rho, mid
    print(f"chains {n}, decoy pairs {len(s)}: lambda {lam:.3f} mu {mu:.3f} rho {rho:.3f} midpoint {mid:.2f}")
    print(f"share of real pairs above the midpoint {(zr > mid).mean():.4f}, of decoy pairs {(s > mid).mean():.5f}")
    for t in (2, 4, 6, 8, 10):
        print(f"  P(z > {t}): decoys {(s > t).mean():.2e}  law {1 / (1 + np.exp(lam * (t - mu))):.2e}")
    return out


def assemble(c: s3.Chains) -> s3.Chains:
    """The chains followed by every PDB chain of which at least two domains are present. Domains keep the coordinates of their entry."""
    parts: dict[str, list[int]] = {}
    for i, name in enumerate(c.names):
        name = name.split("\t")[0]
        if re.fullmatch(r"d\w{4}[a-zA-Z0-9]\d", name):
            parts.setdefault(name[1:6], []).append(i)
    groups = [g for g in parts.values() if len(g) > 1]
    if not groups:
        return c
    idx = np.concatenate(groups)
    s = c.subset(idx)
    xyz, whole = s.xyz.astype(np.float64), c.xyz.astype(np.float64)
    if c.origin is not None:                                   # undo the shift of each domain
        xyz += np.repeat(c.origin[idx], np.diff(s.off), 0)[:, None]
        whole += np.repeat(c.origin, np.diff(c.off), 0)[:, None]
    brk = s.brk.copy()
    brk[s.off[:-1][np.diff(s.off) > 0]] = 1
    ends = s.off[np.cumsum([len(g) for g in groups])]
    return s3.Chains(np.concatenate([whole, xyz]), np.concatenate([c.aa, s.aa]), np.concatenate([c.brk, brk]),
                     np.concatenate([c.off, c.off[-1] + ends]), list(c.names) + ["+".join(c.names[i] for i in g) for g in groups])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("structures")
    ap.add_argument("-o", "--out", default=str(s3._BASIS_FILE))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--assemble", action="store_true", help="also use whole chains, put back together from domains named as in SCOPe (d1abca1, d1abca2)")
    a = ap.parse_args()
    chains = load(a.structures)
    basis = fit(assemble(chains) if a.assemble else chains, a.seed)
    np.savez_compressed(a.out, **{k: np.asarray(v, np.float32 if k[0] in "wc" else np.float64) for k, v in basis.items()})


if __name__ == "__main__":
    main()
