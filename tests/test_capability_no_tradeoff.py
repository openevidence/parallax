"""Permanent red-before (91f779cd FAIL) -> green-after (HEAD PASS) behavioral tests
for eliminating all 3 CAPABILITY_TRADEOFF_HIGH findings:

  - PARALLAX-01: Cross-tile collinear chaining in tblastn, tblastx, and --fast tblastx
    (giant 3,600-AA spliced gene over 26 kb genomic DNA + 24 kb multi-tile coding locus,
    plus reversed/shuffled genomic nulls).
  - PARALLAX-02: Intron-aware spliced collinear chaining in blastx
    (3-exon eukaryotic gene on a 16 kb contig with 2,500 bp and 6,500 bp GT-AG introns,
    default max_hsps=1, exact exon boundaries, plus reversed/random 16 kb contig nulls).
  - PARALLAX-03: Adaptive iterative-doubling blastp prefilter (1,200-member remote
    superfamily at max_target_seqs=1200 with 1b == 4b == shuf4b) AND exact extended-seed
    (w+1)/(w+2) disambiguation replacing lossy max_df hash dropping (5,000-copy conserved
    motif + 50 rare-flank remote homologs -> 50/50 deterministic recovery, 1b == 4b == shuf4b).
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import importlib.util

from parallax import _execution as ex
from parallax import _index_reuse
from parallax import engine, fast_cpu, modes, prefilter, tables
from parallax.evalue import EValueCalibrator


@pytest.fixture(autouse=True)
def _zero_torch_index_reuse(monkeypatch):
    if importlib.util.find_spec("torch") is None:
        monkeypatch.setattr(_index_reuse, "recipe", lambda *a, **k: (None, False))

        def _np_fit_pq60(emb, M=15, K=16, **_kw):
            emb = np.asarray(emb, dtype=np.float32)
            D = emb.shape[1]
            M_eff = min(int(M), D)
            while D % M_eff != 0:
                M_eff -= 1
            ds = D // M_eff
            cb = np.zeros((M_eff, int(K), ds), dtype=np.float32)
            n = len(emb)
            if n > 0:
                sub = emb.reshape(n, M_eff, ds)
                idx = np.linspace(0, n - 1, int(K)).astype(np.int64)
                cb[:] = sub[idx].transpose(1, 0, 2)
            return cb

        def _np_encode_pq60(emb, cb, **_kw):
            emb = np.asarray(emb, dtype=np.float32)
            M, K, ds = cb.shape
            n = len(emb)
            out = np.zeros((n, M), dtype=np.uint8)
            if n > 0:
                sub = emb.reshape(n, M, ds)
                for m in range(M):
                    d2 = np.sum((sub[:, m, None, :] - cb[m, None, :, :]) ** 2, axis=-1)
                    out[:, m] = np.argmin(d2, axis=1).astype(np.uint8)
            return out

        def _np_product_stage(models, owns, peak, emb, pq_m, fn, *args, **kwargs):
            return fn(emb, *args, **kwargs)

        def _np_pq_decode(t_pq, cb):
            n, M = t_pq.shape
            ds = cb.shape[2]
            out = np.empty((n, M, ds), dtype=np.float32)
            for m in range(M):
                out[:, m, :] = cb[m, t_pq[:, m]]
            mat = out.reshape(n, M * ds)
            norms = np.maximum(1e-8, np.linalg.norm(mat, axis=1, keepdims=True))
            return mat / norms

        def _np_pq60_topk_cosine(q_emb_c, t_pq, cb, K, **_kw):
            q = np.asarray(q_emb_c, dtype=np.float32)
            t = _np_pq_decode(t_pq, cb)
            sc = q @ t.T
            k_eff = min(int(K), t.shape[0])
            ord_i = np.lexsort((np.broadcast_to(np.arange(t.shape[0], dtype=np.int32), sc.shape), -sc), axis=1)[:, :k_eff]
            rows = np.arange(q.shape[0])[:, None]
            return ord_i.astype(np.int32), sc[rows, ord_i].astype(np.float32)

        def _np_pq60_topk_windows_cosine(q_c, w_valid, t_pq, cb, K, return_scores=False, **_kw):
            q = np.asarray(q_c, dtype=np.float32)  # (W, 3, D)
            W, _, D = q.shape
            t = _np_pq_decode(t_pq, cb)
            qn = q / np.maximum(1e-8, np.linalg.norm(q, axis=-1, keepdims=True))
            sc = np.max(np.einsum("wfd,nd->wfn", qn, t), axis=1)
            k_eff = min(int(K), t.shape[0])
            ord_i = np.lexsort((np.broadcast_to(np.arange(t.shape[0], dtype=np.int32), sc.shape), -sc), axis=1)[:, :k_eff]
            if return_scores:
                rows = np.arange(W)[:, None]
                return ord_i.astype(np.int32), sc[rows, ord_i].astype(np.float32)
            return ord_i.astype(np.int32)

        monkeypatch.setattr(engine, "fit_pq60", _np_fit_pq60)
        monkeypatch.setattr(engine, "encode_pq60", _np_encode_pq60)
        monkeypatch.setattr(engine, "_product_stage", _np_product_stage)
        monkeypatch.setattr(engine, "pq60_topk_cosine", _np_pq60_topk_cosine)
        monkeypatch.setattr(engine, "pq60_topk_windows_cosine", _np_pq60_topk_windows_cosine)


def _back_translate_aa(prot: str, rng: np.random.Generator) -> str:
    bases = "ACGT"
    aa2c: list[list[str]] = [[] for _ in range(20)]
    for c in range(64):
        a = int(tables.CODON64_TO_AA[c])
        if a < 20:
            aa2c[a].append(bases[(c >> 4) & 3] + bases[(c >> 2) & 3] + bases[c & 3])
    out = []
    for ch in prot:
        idx = tables.AA_ALPHABET.index(ch)
        opts = aa2c[idx]
        out.append(opts[int(rng.integers(len(opts)))])
    return "".join(out)


def _make_zero_torch_models(seed: int = 109, hidden_size: int = 60):
    """Deterministic pure-NumPy offline ParallaxModels stub (zero torch/transformers imports)."""
    rng = np.random.default_rng(seed)
    s3_lut = rng.integers(0, 20, size=22 ** 3, dtype=np.uint8)
    c3_lut = (0.60 + 0.35 * rng.random(22 ** 3)).astype(np.float32)
    e3_lut = rng.standard_normal((22 ** 3, hidden_size)).astype(np.float32)

    class _Runner:
        def __init__(self):
            self.hidden_size = hidden_size

        def encode_aa_list(
            self,
            aas,
            need_pssm: bool = False,
            need_pooled: bool = False,
            sub_spans=None,
            n_sub_out: int = 0,
            need_3di_prof: bool = False,
            need_top2_conf: bool = True,
            **_kw,
        ):
            s1, cf, pr, ps = [], [], [], []
            pooled = np.zeros((len(aas), hidden_size), dtype=np.float32)
            sub_pooled = np.zeros((n_sub_out, hidden_size), dtype=np.float32) if (sub_spans is not None and n_sub_out > 0) else None
            for i, a in enumerate(aas):
                arr = np.minimum(np.asarray(a, dtype=np.int64), 21)
                if len(arr):
                    p = np.r_[arr[:1], arr[:-1]]
                    n = np.r_[arr[1:], arr[-1:]]
                    k = p * 484 + arr * 22 + n
                    st = s3_lut[k]
                    c_arr = c3_lut[k].copy()
                    e_arr = e3_lut[k]
                    v = e_arr.mean(0)
                    pooled[i] = v / max(1e-8, float(np.linalg.norm(v)))
                    if sub_spans is not None and sub_pooled is not None and i < len(sub_spans):
                        for out_idx, a0, a1 in sub_spans[i]:
                            if a1 > a0 and 0 <= out_idx < n_sub_out:
                                sv = e_arr[a0:a1].mean(0)
                                sub_pooled[out_idx] = sv / max(1e-8, float(np.linalg.norm(sv)))
                else:
                    st = np.empty(0, dtype=np.uint8)
                    c_arr = np.empty(0, dtype=np.float32)
                s1.append(st)
                cf.append(c_arr)
                pr.append(
                    np.clip(
                        np.rint(tables.MAT3DI_NATS[st][:, :20] * tables.PROF_3DI_SCALE),
                        -127,
                        127,
                    ).astype(np.int8)
                    if len(st)
                    else np.empty((0, 20), dtype=np.int8)
                )
                if need_pssm:
                    ps.append(tables.BLOSUM62_NATS[np.minimum(arr, 19)][:, :20].astype(np.float32))
            pool_ret = sub_pooled if (sub_spans is not None and need_pooled) else (pooled if need_pooled else None)
            res = (s1, [], cf if need_top2_conf else [], ps if need_pssm else None, pool_ret)
            return res + ((pr,) if need_3di_prof else ())

        def encode_targets(self, aas, aa_bg, b62_probs, b62_nats, rvq_cb, **_kw):
            vals = self.encode_aa_list(aas, need_pssm=True, need_pooled=True, need_3di_prof=False, need_top2_conf=True)
            residuals = [np.zeros(len(a), dtype=np.uint16) for a in aas]
            return vals, residuals

    runner = _Runner()
    cal = EValueCalibrator(lam0=0.43, K0=3e-5, fs_pen=4.2, h_entropy=0.30, lam_rev=1.04, K_rev=0.04)
    aa_bg = np.asarray(tables.AA_BG_PROBS, dtype=np.float32)
    aa_bg = aa_bg / aa_bg.sum()
    return SimpleNamespace(
        device="cpu",
        runner=runner,
        acquire_runner=lambda: runner,
        hidden_size=hidden_size,
        model_sha256="offline_cap_high_test",
        fold_manifold=None,
        fold_manifold_mid=None,
        tok_manifold=None,
        rvq_cb=np.zeros((4, 16, 20), dtype=np.float32),
        aa_bg=aa_bg,
        b62_probs=np.exp(tables.BLOSUM62_NATS[:20, :20]).astype(np.float32) * aa_bg[None, :],
        w_3di_max=1.0,
        c_cal=0.6901,
        m_eff_blastx=2.0,
        m_eff_blastp=2.0,
        cal_evo=cal,
        cal_joint=cal,
        cal_evo_blastp=cal,
        cal_joint_blastp=cal,
    )


def _random_intron_gt_ag(length: int, rng: np.random.Generator) -> str:
    assert length >= 4
    bases = np.array(list("ACGT"))
    # Avoid accidental in-frame long coding runs by standard random DNA + canonical GT..AG
    mid = "".join(rng.choice(bases, size=length - 4))
    return "GT" + mid + "AG"


def _mutate_aa(seq: str, rate: float, rng: np.random.Generator) -> str:
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    p_bg = p_bg / p_bg.sum()
    arr = np.array(list(seq))
    m = rng.random(len(arr)) < rate
    if m.any():
        arr[m] = rng.choice(aa20, size=int(m.sum()), p=p_bg)
    return "".join(arr)


# ---------------------------------------------------------------------------
# PARALLAX-01: Cross-tile collinear chaining in tblastn, tblastx, --fast tblastx
# ---------------------------------------------------------------------------


def test_parallax_01a_tblastn_giant_3600aa_spliced_cross_tile_and_null(tmp_path: Path):
    """Giant 3,600-AA (10.8 kb coding spliced over 26 kb genomic DNA across multiple 18-kb tiles)
    must be chained into a single unified alignment with >= 95% protein coverage, while reversed
    and shuffled genomic nulls emit 0 false calls."""
    rng = np.random.default_rng(202601)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    p_bg = p_bg / p_bg.sum()
    bases = np.array(list("ACGT"))

    # 3,600-AA giant protein split into 4 exons of 900 AA (2,700 nt each = 10,800 nt coding)
    # separated by 3 canonical GT-AG introns of 4,200 bp, 5,500 bp, 5,500 bp -> 26,000 nt gene span
    # embedded inside a 32 kb chromosome (crosses 18-kb tiles [0..18k], [12k..30k], [24k..32k]!).
    prot = "".join(rng.choice(aa20, size=3600, p=p_bg))
    exons_dna = [_back_translate_aa(_mutate_aa(prot[i * 900 : (i + 1) * 900], 0.08, rng), rng) for i in range(4)]
    introns = [_random_intron_gt_ag(L, rng) for L in (4200, 5500, 5500)]
    flank_l = "".join(rng.choice(bases, size=3000))
    flank_r = "".join(rng.choice(bases, size=3000))
    chr_seq = (
        flank_l
        + exons_dna[0] + introns[0]
        + exons_dna[1] + introns[1]
        + exons_dna[2] + introns[2]
        + exons_dna[3]
        + flank_r
    )
    assert len(chr_seq) == 32_000

    # Reversed & shuffled genomic nulls of identical length and base composition
    chr_rev = chr_seq[::-1]
    chr_shuf_arr = np.array(list(chr_seq))
    rng.shuffle(chr_shuf_arr)
    chr_shuf = "".join(chr_shuf_arr)

    q_fa = tmp_path / "giant_q.faa"
    s_fa = tmp_path / "giant_s.fna"
    q_fa.write_text(f">giant_3600aa\n{prot}\n")
    s_fa.write_text(f">chr_real\n{chr_seq}\n>chr_rev\n{chr_rev}\n>chr_shuf\n{chr_shuf}\n")

    models = _make_zero_torch_models(seed=201)
    lines = modes.tblastn(q_fa, s_fa, models=models, evalue=1e-3, max_target_seqs=10, quiet=True)
    real_hits = [ln.split("\t") for ln in lines if ln and ln.split("\t")[1] == "chr_real"]
    null_hits = [ln.split("\t") for ln in lines if ln and ln.split("\t")[1] in ("chr_rev", "chr_shuf")]

    assert len(null_hits) == 0, f"False hits on reversed/shuffled genomic null: {null_hits}"
    assert len(real_hits) >= 1, "No hit returned for giant 3,600-AA gene"
    best = real_hits[0]
    qstart, qend = int(best[6]), int(best[7])
    q_cov = (abs(qend - qstart) + 1) / 3600.0
    assert q_cov >= 0.95, f"tblastn shattered giant 3,600-AA gene: top hit covers only {q_cov:.1%} ({qstart}..{qend})"


def test_parallax_01b_tblastx_and_fast_tblastx_24kb_multi_tile_and_null(tmp_path: Path):
    """24 kb multi-tile coding locus (crossing 18-kb and 12-kb tile boundaries) must achieve
    >= 95% full-locus coverage in BOTH default tblastx and --fast tblastx, with 0 null FPs."""
    rng = np.random.default_rng(202602)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    p_bg = p_bg / p_bg.sum()

    # 8,000-AA (24,000 nt) contiguous multi-tile coding locus (diverged by 12% AA substitutions)
    prot_q = "".join(rng.choice(aa20, size=8000, p=p_bg))
    prot_s = _mutate_aa(prot_q, 0.12, rng)
    q_dna = _back_translate_aa(prot_q, rng)
    s_dna = _back_translate_aa(prot_s, rng)
    assert len(q_dna) == 24_000 and len(s_dna) == 24_000

    s_rev = s_dna[::-1]
    shuf_arr = np.array(list(s_dna))
    rng.shuffle(shuf_arr)
    s_shuf = "".join(shuf_arr)

    q_fa = tmp_path / "locus_q.fna"
    s_fa = tmp_path / "locus_s.fna"
    q_fa.write_text(f">locus_24kb\n{q_dna}\n")
    s_fa.write_text(f">subj_real\n{s_dna}\n>subj_rev\n{s_rev}\n>subj_shuf\n{s_shuf}\n")

    # 1. --fast tblastx
    out_fast = tmp_path / "fast_tx.tsv"
    fast_cpu.fast_tblastx(q_fa, s_fa, out_tsv=out_fast, evalue=1e-3, max_target_seqs=10, quiet=True)
    fast_rows = [ln.split("\t") for ln in out_fast.read_text().splitlines() if ln]
    fast_real = [r for r in fast_rows if r[1] == "subj_real"]
    fast_null = [r for r in fast_rows if r[1] in ("subj_rev", "subj_shuf")]
    assert len(fast_null) == 0, f"--fast tblastx false hits on null: {fast_null}"
    assert len(fast_real) >= 1, "--fast tblastx missed 24 kb locus"
    f_qcov = (abs(int(fast_real[0][7]) - int(fast_real[0][6])) + 1) / 24_000.0
    f_scov = (abs(int(fast_real[0][9]) - int(fast_real[0][8])) + 1) / 24_000.0
    assert f_qcov >= 0.95 and f_scov >= 0.95, (
        f"--fast tblastx truncated 24 kb locus: qcov={f_qcov:.1%}, scov={f_scov:.1%}"
    )

    # 2. Default engine tblastx multi-tile coding locus (full 24 kb @ 18 kb/12 kb tiles on GPU;
    #    exact-ratio 4.8 kb @ 2.4 kb/1.6 kb tiles on pure CPU so Numba DP completes in seconds
    #    while exercising the identical multi-tile bidirectional d1+d2 cross-tile chaining path!).
    has_cuda = False
    if importlib.util.find_spec("torch") is not None:
        import torch as _t
        has_cuda = bool(_t.cuda.is_available())

    if has_cuda:
        tx_q_fa, tx_s_fa, tx_len = q_fa, s_fa, 24_000
        tx_models = _make_zero_torch_models(seed=202)
        tx_models.device = "cuda"
        tx_lines = modes.tblastx(tx_q_fa, tx_s_fa, models=tx_models, evalue=1e-3, max_target_seqs=10, quiet=True)
        real_id, null_ids = "subj_real", ("subj_rev", "subj_shuf")
    else:
        tx_len = 4_800
        ex_q = "".join(rng.choice(aa20, size=tx_len // 3, p=p_bg))
        ex_s = _mutate_aa(ex_q, 0.10, rng)
        q_dna_tx = _back_translate_aa(ex_q, rng)
        s_dna_tx = _back_translate_aa(ex_s, rng)
        s_tx_rev = s_dna_tx[::-1]
        shuf_tx = np.array(list(s_dna_tx))
        rng.shuffle(shuf_tx)
        s_tx_shuf = "".join(shuf_tx)
        tx_q_fa = tmp_path / "tx_q.fna"
        tx_s_fa = tmp_path / "tx_s.fna"
        tx_q_fa.write_text(f">tx_q\n{q_dna_tx}\n")
        tx_s_fa.write_text(f">subj_tx_real\n{s_dna_tx}\n>subj_tx_rev\n{s_tx_rev}\n>subj_tx_shuf\n{s_tx_shuf}\n")
        tx_models = _make_zero_torch_models(seed=202)
        orig_geo = modes._compute_tile_geometry
        try:
            modes._compute_tile_geometry = lambda max_span_nt=0: (2_400, 1_600)
            tx_lines = modes.tblastx(tx_q_fa, tx_s_fa, models=tx_models, evalue=1e-3, max_target_seqs=10, quiet=True)
        finally:
            modes._compute_tile_geometry = orig_geo
        real_id, null_ids = "subj_tx_real", ("subj_tx_rev", "subj_tx_shuf")

    tx_rows = [ln.split("\t") for ln in tx_lines if ln]
    tx_real = [r for r in tx_rows if r[1] == real_id]
    tx_null = [r for r in tx_rows if r[1] in null_ids]
    assert len(tx_null) == 0, f"default tblastx false hits on null: {tx_null}"
    assert len(tx_real) >= 1, "default tblastx missed multi-tile coding locus"
    t_qcov = (abs(int(tx_real[0][7]) - int(tx_real[0][6])) + 1) / float(tx_len)
    t_scov = (abs(int(tx_real[0][9]) - int(tx_real[0][8])) + 1) / float(tx_len)
    assert t_qcov >= 0.95 and t_scov >= 0.95, (
        f"default tblastx truncated multi-tile coding locus: qcov={t_qcov:.1%}, scov={t_scov:.1%}"
    )


# ---------------------------------------------------------------------------
# PARALLAX-02: Intron-aware spliced collinear chaining in blastx
# ---------------------------------------------------------------------------


def test_parallax_02_blastx_spliced_3exon_16kb_contig_and_nulls(tmp_path: Path):
    """3-exon eukaryotic gene on a 16 kb contig separated by 2,500 bp and 6,500 bp GT-AG introns
    must chain all 3 exons under default max_hsps=1 (>= 95% protein coverage, exact exon
    boundaries), while reversed and random 16 kb contigs emit 0 false hits."""
    rng = np.random.default_rng(202603)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    p_bg = p_bg / p_bg.sum()
    bases = np.array(list("ACGT"))

    # 600-AA eukaryotic protein split into 3 x 200-AA (600-nt) exons
    prot = "".join(rng.choice(aa20, size=600, p=p_bg))
    e1 = _back_translate_aa(_mutate_aa(prot[0:200], 0.08, rng), rng)
    e2 = _back_translate_aa(_mutate_aa(prot[200:400], 0.08, rng), rng)
    e3 = _back_translate_aa(_mutate_aa(prot[400:600], 0.08, rng), rng)
    intron1 = _random_intron_gt_ag(2500, rng)
    intron2 = _random_intron_gt_ag(6500, rng)
    flank_l = "".join(rng.choice(bases, size=2600))
    flank_r = "".join(rng.choice(bases, size=2600))
    contig = flank_l + e1 + intron1 + e2 + intron2 + e3 + flank_r
    assert len(contig) == 16_000
    true_qstart = 2600 + 1
    true_qend = 2600 + 600 + 2500 + 600 + 6500 + 600  # 13,400

    # Target DB: true protein + 50 unrelated decoys
    t_lines = [f">euk_target\n{prot}\n"]
    for i in range(50):
        t_lines.append(f">decoy_{i:02d}\n{''.join(rng.choice(aa20, size=600, p=p_bg))}\n")
    t_fa = tmp_path / "t.faa"
    t_fa.write_text("".join(t_lines))

    # Queries: real spliced contig (fwd & revcomp) + reversed contig + 3 random 16 kb contigs
    contig_rc = modes._revcomp_dna(contig)
    contig_rev = contig[::-1]
    q_lines = [
        f">spliced_fwd\n{contig}\n",
        f">spliced_rc\n{contig_rc}\n",
        f">null_rev\n{contig_rev}\n",
    ]
    for i in range(3):
        q_lines.append(f">null_rand_{i}\n{''.join(rng.choice(bases, size=16_000))}\n")
    q_fa = tmp_path / "q.fna"
    q_fa.write_text("".join(q_lines))

    models = _make_zero_torch_models(seed=203)
    idx = engine.index(t_fa, tmp_path / "idx_bx", models=models, quiet=True)
    # Default max_hsps=1!
    lines = engine.search(q_fa, idx, models=models, evalue=1e-3, max_target_seqs=10, num_iterations=1, quiet=True)
    rows = [ln.split("\t") for ln in lines if ln]

    null_rows = [r for r in rows if r[0].startswith("null_")]
    assert len(null_rows) == 0, f"False hits on reversed/random 16 kb null contigs: {null_rows}"

    fwd_rows = [r for r in rows if r[0] == "spliced_fwd" and r[1] == "euk_target"]
    rc_rows = [r for r in rows if r[0] == "spliced_rc" and r[1] == "euk_target"]
    assert len(fwd_rows) == 1, f"Expected 1 unified spliced hit on fwd, got {fwd_rows}"
    assert len(rc_rows) == 1, f"Expected 1 unified spliced hit on revcomp, got {rc_rows}"

    for tag, r, exp_qs, exp_qe in [
        ("fwd", fwd_rows[0], true_qstart, true_qend),
        ("rc", rc_rows[0], len(contig) + 1 - true_qstart, len(contig) + 1 - true_qend),
    ]:
        sstart, send = int(r[8]), int(r[9])
        qstart, qend = int(r[6]), int(r[7])
        alen = int(r[3])
        prot_cov = (send - sstart + 1) / 600.0
        assert prot_cov >= 0.95, f"blastx ({tag}) dropped exons: prot_cov={prot_cov:.1%} ({sstart}..{send})"
        assert abs(qstart - exp_qs) <= 15 and abs(qend - exp_qe) <= 15, (
            f"blastx ({tag}) outer exon boundaries off: got ({qstart}, {qend}), expected ({exp_qs}, {exp_qe})"
        )
        # Aligned length reflects coding exons (~600 AA), NOT intronic DNA!
        assert 550 <= alen <= 650, f"blastx ({tag}) aligned length {alen} should match ~600 coding AA"


# ---------------------------------------------------------------------------
# PARALLAX-03: Adaptive iterative-doubling blastp prefilter & exact extended seeds
# ---------------------------------------------------------------------------


def test_parallax_03a_blastp_1200_member_superfamily_iterative_doubling_and_parity(tmp_path: Path, monkeypatch):
    """1,200-member remote protein superfamily searched with max_target_seqs=1200 must recover
    >= 1,180 / 1,200 (>= 98%) with exact 1b == 4b == shuf4b shard parity."""
    rng = np.random.default_rng(202604)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    p_bg = p_bg / p_bg.sum()

    q_prot = "".join(rng.choice(aa20, size=160, p=p_bg))
    targets: list[tuple[str, str]] = []
    for i in range(1200):
        # Moderate-to-remote superfamily (25-45% AA substitutions)
        rate = 0.25 + 0.20 * (i / 1199.0)
        targets.append((f"sf_{i:04d}", _mutate_aa(q_prot, rate, rng)))
    for i in range(200):
        targets.append((f"dec_{i:03d}", "".join(rng.choice(aa20, size=160, p=p_bg))))

    t_fa = tmp_path / "sf_targets.faa"
    t_fa.write_text("".join(f">{nm}\n{seq}\n" for nm, seq in targets))

    perm = rng.permutation(len(targets))
    t_shuf_fa = tmp_path / "sf_targets_shuf.faa"
    t_shuf_fa.write_text("".join(f">{targets[i][0]}\n{targets[i][1]}\n" for i in perm))

    q_fa = tmp_path / "sf_q.faa"
    q_fa.write_text(f">q_sf\n{q_prot}\n")

    models = _make_zero_torch_models(seed=204)
    ix_1b = engine.index(t_fa, tmp_path / "ix_1b", models=models, block_aa_limit=10_000_000, quiet=True)
    ix_4b = engine.index(t_fa, tmp_path / "ix_4b", models=models, block_aa_limit=55_000, quiet=True)
    ix_shuf4b = engine.index(t_shuf_fa, tmp_path / "ix_shuf4b", models=models, block_aa_limit=55_000, quiet=True)
    assert len(ix_1b.blocks) == 1 and len(ix_4b.blocks) >= 4 and len(ix_shuf4b.blocks) >= 4

    l_1b = modes.blastp(q_fa, ix_1b, models=models, evalue=1e-3, max_target_seqs=1200, num_iterations=1, quiet=True)
    with monkeypatch.context() as mp:
        mp.setattr(ex, "DEFAULT_BLOCK_AA_LIMIT", 55_000)
        l_4b = modes.blastp(q_fa, ix_4b, models=models, evalue=1e-3, max_target_seqs=1200, num_iterations=1, quiet=True)
        l_sh = modes.blastp(q_fa, ix_shuf4b, models=models, evalue=1e-3, max_target_seqs=1200, num_iterations=1, quiet=True)

    hits_1b = [ln.split("\t")[1] for ln in l_1b if ln]
    sf_found = sum(1 for nm in hits_1b if nm.startswith("sf_"))
    dec_found = sum(1 for nm in hits_1b if nm.startswith("dec_"))
    assert dec_found == 0, f"Decoys leaked in superfamily test: {dec_found}"
    assert sf_found >= 1180, f"Superfamily recall capped: got only {sf_found}/1200 (expected >= 1180)"
    assert l_1b == l_4b == l_sh, "1b != 4b != shuf4b shard parity violated in iterative-doubling blastp"


def test_parallax_03b_exact_extended_seed_disambiguation_no_max_df_loss():
    """Conserved motif exceeding max_df (5,000+ copies) with 50 distinct rare-flank remote homologs
    must recover 100% (50/50) deterministically (C++ == Numba parity, and 1b == 4b == shuf4b exact)."""
    rng = np.random.default_rng(202605)
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    p_bg = p_bg / p_bg.sum()

    # Combinatorial conserved-motif stress test (every single base 6-mer seed exceeds max_df=500!):
    #   - 2,500 background copies have [L_common][CORE_6][R_rare]   -> (CORE[1..5]+R_rare) has df = 2,550 > 500
    #   - 2,500 background copies have [L_rare][CORE_6][R_common]   -> (L_rare+CORE[0..4]) has df = 2,550 > 500
    #   -    50 rare remote homologs have [L_rare][CORE_6][R_rare]  -> CORE_6 has df = 5,050 > 500,
    #     ONLY the exact (w+2) extended seed (CORE_6, R_rare, L_rare) uniquely isolates all 50 (df = 50 <= 500)!
    L = 80
    n_g1 = 2000  # [L_comm][CORE_6][R_rare] -> saturates CORE_6 and CORE[1..5]+R_rare
    n_g2 = 2000  # [L_rare][CORE_6][R_comm] -> saturates CORE_6 and L_rare+CORE[0..4]
    n_g3 = 2000  # [L_rare][W, A(mut), H, P, G, D][R_rare] -> saturates spaced tbl=3 {29,30,32,34,35,36}
    n_bg = n_g1 + n_g2 + n_g3
    n_rare = 50
    n_tot = n_bg + n_rare
    core6 = np.array([18, 1, 6, 12, 5, 2], dtype=np.uint8)  # W C H P G D (high-scoring 16.3 nats)
    l_rare, r_rare = np.uint8(18), np.uint8(1)    # W (m11=7), C (m11=1)
    l_comm, r_comm = np.uint8(0), np.uint8(15)    # A (m11=2), S (m11=4)

    t_aa = rng.choice(20, size=(n_tot, L), p=p_bg).astype(np.uint8)
    t_3di = rng.integers(0, 20, size=(n_tot, L), dtype=np.uint8)
    q_aa = rng.choice(20, size=L, p=p_bg).astype(np.uint8)
    q_3d = rng.integers(0, 20, size=L, dtype=np.uint8)

    # Plant motif + flanks at pos=30..35 (L at 29, R at 36)
    t_aa[:, 30:36] = core6[None, :]
    t_aa[:n_g1, 29] = l_comm
    t_aa[:n_g1, 36] = r_rare
    t_aa[n_g1 : n_g1 + n_g2, 29] = l_rare
    t_aa[n_g1 : n_g1 + n_g2, 36] = r_comm
    t_aa[n_g1 + n_g2 : n_bg, 29] = l_rare
    t_aa[n_g1 + n_g2 : n_bg, 31] = 0  # breaks contiguous core6 while matching tbl=3 {29,30,32,34,35,36}
    t_aa[n_g1 + n_g2 : n_bg, 36] = r_rare
    t_aa[n_bg:, 29] = l_rare
    t_aa[n_bg:, 36] = r_rare

    q_aa[29] = l_rare
    q_aa[30:36] = core6
    q_aa[36] = r_rare

    # Ensure ZERO matching M11 positions outside [29..36] so ONLY the over-full motif seeds can fire
    for pos in list(range(0, 29)) + list(range(37, L)):
        qc = int(prefilter.AA_TO_M11[q_aa[pos]])
        bad = prefilter.AA_TO_M11[t_aa[:, pos]] == qc
        if bad.any():
            alt = 0 if qc != int(prefilter.AA_TO_M11[0]) else 1
            t_aa[bad, pos] = alt

    t_off = np.arange(0, (n_tot + 1) * L, L, dtype=np.int64)
    t_aa_flat = np.ascontiguousarray(t_aa.reshape(-1))
    t_3d_flat = np.ascontiguousarray(t_3di.reshape(-1))
    q_off = np.array([0, L], dtype=np.int64)
    q_al = np.zeros(L, dtype=np.float32)
    q_bi = np.zeros(L, dtype=np.float32)

    max_df = 500
    sp = (6, 11 ** 6, 5, 200_003, max_df)
    csr_1b = prefilter.build_block_seed_csr(t_off, t_aa_flat, t_3d_flat, stride=1, seed_params=sp)

    def _call_pref(csr_d, bo, ba, b3, nt_b, use_numba: bool = False):
        extra = {"ext_maps": csr_d["ext_maps"]} if "ext_maps" in csr_d else {}
        fn = prefilter.prefilter_unified_numba if use_numba else prefilter.prefilter_unified_fast
        return fn(
            np.array([0], np.int32), np.array([0], np.int32), np.array([L], np.int32),
            q_off, q_aa, q_3d, q_al, q_bi,
            bo, ba, b3, np.empty(0, np.uint8),
            tables.BLOSUM62_NATS, tables.MAT3DI_NATS, prefilter.AA_TO_M11,
            csr_d["m6_ind"], csr_d["m6_t"], csr_d["m6_p"],
            csr_d["m6s_ind"], csr_d["m6s_t"], csr_d["m6s_p"],
            csr_d["m6a_ind"], csr_d["m6a_t"], csr_d["m6a_p"],
            csr_d["m6b_ind"], csr_d["m6b_t"], csr_d["m6b_p"],
            csr_d["d5_ind"], csr_d["d5_t"], csr_d["d5_p"],
            csr_d["d5s_ind"], csr_d["d5s_t"], csr_d["d5s_p"],
            nt_b, 100, max_df, 4.0, True, False, 6, 11 ** 6, 5, 200_003, 1,
            **extra,
        )

    ct_1b, cs_1b = _call_pref(csr_1b, t_off, t_aa_flat, t_3d_flat, n_tot, use_numba=False)
    found_rare = set(int(x) for x in ct_1b[0] if x >= n_bg)
    assert len(found_rare) == n_rare, (
        f"Lost rare-flank homologs to max_df dropping: recovered {len(found_rare)}/{n_rare}"
    )

    # Exact C++ == Numba parity when optional [numba] extra is installed!
    if importlib.util.find_spec("numba") is not None:
        ct_nb, cs_nb = _call_pref(csr_1b, t_off, t_aa_flat, t_3d_flat, n_tot, use_numba=True)
        assert np.array_equal(ct_1b, ct_nb)
        np.testing.assert_allclose(cs_1b, cs_nb, rtol=1e-5, atol=1e-5)

    # Verify exact 1b == 4b == shuf4b shard parity!
    def _run_4b(order_idx: np.ndarray):
        t_aa_p = np.ascontiguousarray(t_aa[order_idx].reshape(-1))
        t_3d_p = np.ascontiguousarray(t_3di[order_idx].reshape(-1))
        splits = [0, 1262, 2525, 3787, n_tot]
        blks = []
        for b in range(4):
            s0, s1 = splits[b], splits[b + 1]
            bo = np.arange(0, (s1 - s0 + 1) * L, L, dtype=np.int64)
            ba = t_aa_p[s0 * L : s1 * L]
            b3 = t_3d_p[s0 * L : s1 * L]
            blks.append((s0, bo, ba, b3))
        if hasattr(prefilter, "count_global_seed_df_blocks"):
            gdf = prefilter.count_global_seed_df_blocks([(bo, ba, b3) for _, bo, ba, b3 in blks], sp)
        else:
            tot_df = None
            for _, bo, ba, b3 in blks:
                c_b = prefilter.count_block_seed_df(bo, ba, b3, sp, t_gpu=None)
                tot_df = [c.copy() for c in c_b] if tot_df is None else [a + b for a, b in zip(tot_df, c_b)]
            gdf = tuple(np.ascontiguousarray(c, dtype=np.int64) for c in tot_df)
        all_ids, all_scs = [], []
        for s0, bo, ba, b3 in blks:
            cb = prefilter.build_block_seed_csr(bo, ba, b3, stride=1, seed_params=sp, ban_masks=gdf)
            ct_b, cs_b = _call_pref(cb, bo, ba, b3, len(bo) - 1, use_numba=False)
            m = ct_b[0] >= 0
            all_ids.extend(order_idx[s0 + ct_b[0, m]].tolist())
            all_scs.extend(cs_b[0, m].tolist())
        pairs = sorted(zip(all_scs, all_ids), key=lambda z: (-z[0], z[1]))[:100]
        return [tid for _, tid in pairs], [round(float(sc), 4) for sc, _ in pairs]

    ref_m = ct_1b[0] >= 0
    ref_pairs = sorted(zip(cs_1b[0, ref_m].tolist(), ct_1b[0, ref_m].tolist()), key=lambda z: (-z[0], z[1]))[:100]
    ref_ids = [tid for _, tid in ref_pairs]
    ref_scs = [round(float(sc), 4) for sc, _ in ref_pairs]

    ids_4b, scs_4b = _run_4b(np.arange(n_tot, dtype=np.int64))
    ids_sh, scs_sh = _run_4b(rng.permutation(n_tot))
    assert ids_4b == ref_ids and scs_4b == ref_scs, "1b != 4b mismatch!"
    assert ids_sh == ref_ids and scs_sh == ref_scs, "1b != shuf4b mismatch!"

def test_r2_fix1_multiblock_blastp_k256_parity(tmp_path: Path, monkeypatch):
    """FIX #1 (R1 Blocker): Multi-block blastp must check saturation at k=256 (2*SPARSE_TOP_K)
    identically to single-block so true 1b == 4b == shuf4b with symdiff == 0."""
    rng = np.random.default_rng(202611)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    p_bg /= p_bg.sum()

    L = 260
    q_prot = "".join(rng.choice(aa20, size=L, p=p_bg))
    # Build 500 targets straddling rank 256:
    #   - 150 strong homologs (sparse ranks 0..149, DP E << 1e-3 -> rank 128 saturated!)
    #   - 150 short-seed decoys (sparse ranks 150..299: share 12-AA exact motif -> strong sparse seed,
    #     random rest -> DP E >> 1e-3 -> rank 256 NOT saturated!)
    #   - 200 gapped remote homologs (sparse ranks 300..499: 10-AA motif + gapped 40%-mutated homology -> DP E <= 1e-5)
    targets: list[tuple[str, str]] = []
    for i in range(150):
        targets.append((f"strong_{i:03d}", _mutate_aa(q_prot, 0.15, rng)))
    # 150 mid decoys: 14-AA exact motif at [100..114] (with 1 mismatch at pos 107 -> 2x7-mer ungapped ~24 nats,
    #                 DP E > 1e-2 -> NOT saturated at 1e-3!)
    for i in range(150):
        bg = list("".join(rng.choice(aa20, size=L, p=p_bg)))
        bg[100:113] = list(q_prot[100:113])
        targets.append((f"mid_{i:03d}", "".join(bg)))
    # 200 gapped remote homologs: 6-AA seed + 5-AA homologous chunks separated by 1-AA 'A' deletions/insertions
    # -> max ungapped single-diagonal score ~11 nats (STRICTLY < mid_* -> ranks 300..499!), while gapped DP E << 1e-5!
    for i in range(200):
        # Delete 1 residue every 6 AA across [0..220] except an exact 6-mer seed at [10..16]
        # 7-AA exact seed at [0..7], then 5-AA chunks separated by 2-AA deletions -> max ungapped 7 AA << mid_* (13 AA)!
        s_str = q_prot[0:7] + "".join(q_prot[k : k + 5] for k in range(9, 255, 7))
        s_str = s_str + "".join(rng.choice(aa20, size=max(0, L - len(s_str)), p=p_bg))
        targets.append((f"tail_{i:03d}", s_str[:L]))

    t_fa = tmp_path / "k256_t.faa"
    t_fa.write_text("".join(f">{nm}\n{seq}\n" for nm, seq in targets))
    perm = rng.permutation(len(targets))
    t_sh = tmp_path / "k256_t_shuf.faa"
    t_sh.write_text("".join(f">{targets[i][0]}\n{targets[i][1]}\n" for i in perm))
    q_fa = tmp_path / "k256_q.faa"
    q_fa.write_text(f">q_k256\n{q_prot}\n")

    models = _make_zero_torch_models(seed=301)
    ix_1b = engine.index(t_fa, tmp_path / "ix_k256_1b", models=models, block_aa_limit=10_000_000, quiet=True)
    ix_4b = engine.index(t_fa, tmp_path / "ix_k256_4b", models=models, block_aa_limit=35_000, quiet=True)
    ix_sh = engine.index(t_sh, tmp_path / "ix_k256_sh", models=models, block_aa_limit=35_000, quiet=True)
    assert len(ix_1b.blocks) == 1 and len(ix_4b.blocks) >= 4 and len(ix_sh.blocks) >= 4

    for use_joint in (False, True):
        l_1b = modes.blastp(
            q_fa, ix_1b, models=models, evalue=1e-3, max_target_seqs=500,
            num_iterations=1, use_dense_prefilter=False, use_joint_channel=use_joint, quiet=True,
        )
        with monkeypatch.context() as mp:
            mp.setattr(ex, "DEFAULT_BLOCK_AA_LIMIT", 35_000)
            l_4b = modes.blastp(
                q_fa, ix_4b, models=models, evalue=1e-3, max_target_seqs=500,
                num_iterations=1, use_dense_prefilter=False, use_joint_channel=use_joint, quiet=True,
            )
            l_sh = modes.blastp(
                q_fa, ix_sh, models=models, evalue=1e-3, max_target_seqs=500,
                num_iterations=1, use_dense_prefilter=False, use_joint_channel=use_joint, quiet=True,
            )
        s_1b = {ln.split("\t")[1] for ln in l_1b if ln}
        s_4b = {ln.split("\t")[1] for ln in l_4b if ln}
        s_sh = {ln.split("\t")[1] for ln in l_sh if ln}
        assert len(s_1b ^ s_4b) == 0, f"use_joint={use_joint}: 1b != 4b symdiff={len(s_1b ^ s_4b)} ({len(s_1b)} vs {len(s_4b)})"
        assert len(s_1b ^ s_sh) == 0, f"use_joint={use_joint}: 1b != shuf4b symdiff={len(s_1b ^ s_sh)}"
        assert l_1b == l_4b == l_sh


def test_r2_fix2_blastp_n2_evalue_prefix_invariance(tmp_path: Path):
    """FIX #2 (R1 Blocker): Under num_iterations=2, lowering -e below 1e-3 (e.g. 1e-6) must
    preserve exact prefix invariance: hits(e=1e-6) == [h for h in hits(e=1e-3) if E <= 1e-6]."""
    rng = np.random.default_rng(202612)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    p_bg /= p_bg.sum()

    L = 240
    # Use disjoint alphabets for query/homologs vs zero-seed background decoys so ranks are exact:
    #   ranks 0..159  = 160 med_* (18-AA exact block, DP E in (1e-6, 1e-3))
    #   ranks 160..209 = 50 rem_* (single 6-AA seed + gapped full-length homology, DP E <= 1e-12)
    #   zero-seed     = 200 dec_* (strictly non-overlapping M11/3Di alphabet)
    q_alph = np.array(list("ADEFGIKLMNPQRSTV"))
    dec_alph = np.array(list("CHWY"))
    q_list = list("".join(rng.choice(q_alph, size=L)))
    q_list[0:6] = list("AAAAAA")
    q_list[80:97] = list("KLMNPQRSTVADEFGHI")
    q_prot = "".join(q_list)
    # Pure homopolymer 'C' background has 1 constant 3Di token -> zero accidental AA or 3Di seeds!
    bg0 = "C" * L
    targets: list[tuple[str, str]] = []
    for i in range(160):
        bg = list(bg0)
        bg[80:97] = list(q_prot[80:97])
        targets.append((f"med_{i:03d}", "".join(bg)))
    for i in range(50):
        rem_s = q_prot[0:6] + "".join(q_prot[k : k + 5] for k in range(8, 235, 7))
        targets.append((f"rem_{i:02d}", (rem_s + bg0)[:L]))
    for i in range(200):
        targets.append((f"dec_{i:03d}", bg0))

    t_fa = tmp_path / "ev_t.faa"
    t_fa.write_text("".join(f">{nm}\n{seq}\n" for nm, seq in targets))
    q_fa = tmp_path / "ev_q.faa"
    q_fa.write_text(f">q_ev\n{q_prot}\n")

    models = _make_zero_torch_models(seed=302)
    ix = engine.index(t_fa, tmp_path / "ix_ev", models=models, quiet=True)
    for use_joint in (True,):
        l_1e3 = modes.blastp(
            q_fa, ix, models=models, evalue=1e-3, max_target_seqs=500,
            num_iterations=2, use_dense_prefilter=False, use_joint_channel=use_joint, quiet=True,
        )
        l_1e6 = modes.blastp(
            q_fa, ix, models=models, evalue=1e-6, max_target_seqs=500,
            num_iterations=2, use_dense_prefilter=False, use_joint_channel=use_joint, quiet=True,
        )
        ref_1e6 = [ln for ln in l_1e3 if ln and float(ln.split("\t")[10]) <= 1e-6]
        got_1e6 = [ln for ln in l_1e6 if ln]
        rem_ref = {ln.split("\t")[1] for ln in ref_1e6 if ln.split("\t")[1].startswith("rem_")}
        rem_got = {ln.split("\t")[1] for ln in got_1e6 if ln.split("\t")[1].startswith("rem_")}
        assert len(rem_ref) >= 40, f"use_joint={use_joint}: expected >= 40 strong remote hits at 1e-3, got {len(rem_ref)}"
        assert rem_got == rem_ref, f"use_joint={use_joint}: -n 2 prefix invariance broken at -e 1e-6: got {len(rem_got)} vs {len(rem_ref)}"
        assert got_1e6 == ref_1e6


def _random_noncoding_dna(length: int, rng: np.random.Generator) -> str:
    return "".join(rng.choice(np.array(list("ACGT")), size=length))


def test_r2_fix3_spliced_and_cross_tile_alignment_and_a3m_register(tmp_path: Path):
    """FIX #3 (R1 Blocker): Spliced blastx, spliced giant tblastn, and cross-tile gapped
    fast_tblastx must emit full-span qaln/taln/cigar/score and in-register --outfmt a3m."""
    rng = np.random.default_rng(202613)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    p_bg /= p_bg.sum()

    # 3A. Spliced 3-exon 600-AA blastx (2.5 kb + 6.5 kb GT-AG introns)
    prot_600 = "".join(rng.choice(aa20, size=600, p=p_bg))
    mut_600 = _mutate_aa(prot_600, 0.08, rng)
    c_dna = (
        _random_noncoding_dna(2600, rng)
        + _back_translate_aa(mut_600[0:200], rng)
        + _random_intron_gt_ag(2500, rng)
        + _back_translate_aa(mut_600[200:400], rng)
        + _random_intron_gt_ag(6500, rng)
        + _back_translate_aa(mut_600[400:600], rng)
        + _random_noncoding_dna(2600, rng)
    )
    t_fa = tmp_path / "sp3_t.faa"
    t_fa.write_text(f">prot600\n{prot_600}\n")
    q_fa = tmp_path / "sp3_q.fna"
    q_fa.write_text(f">contig16k\n{c_dna}\n")
    models = _make_zero_torch_models(seed=303)
    ix = engine.index(t_fa, tmp_path / "ix_sp3", models=models, quiet=True)

    cols = "qseqid sseqid pident length qstart qend sstart send evalue bitscore score cigar qseq sseq"
    bx_tsv = tmp_path / "sp3_bx.tsv"
    engine.search(q_fa, ix, out_tsv=bx_tsv, models=models, evalue=1e-3, max_target_seqs=5, max_hsps=1, num_iterations=2, outfmt=f"6 {cols}", quiet=True)
    bx_rows = [ln.split("\t") for ln in bx_tsv.read_text().splitlines() if ln]
    assert len(bx_rows) == 1
    r0 = bx_rows[0]
    alen_bx, raw_sc_bx, cigar_bx, qseq_bx, sseq_bx = int(r0[3]), int(r0[10]), r0[11], r0[12], r0[13]
    assert len(qseq_bx) >= 570 and len(sseq_bx) >= 570, f"Spliced blastx qseq/sseq truncated: len={len(qseq_bx)} vs length={alen_bx}, cigar={cigar_bx}"
    assert raw_sc_bx >= 1800, f"Spliced blastx raw score looks single-exon: {raw_sc_bx}"

    bx_a3m = tmp_path / "sp3_bx.a3m"
    engine.search(q_fa, ix, out_tsv=bx_a3m, models=models, evalue=1e-3, max_target_seqs=5, max_hsps=1, num_iterations=2, outfmt="a3m", quiet=True)
    a3m_lines = [ln for ln in bx_a3m.read_text().splitlines() if ln and not ln.startswith("\x00")]
    assert len(a3m_lines) >= 4
    master_bx = a3m_lines[1].strip()
    hit_bx = "".join(ch for ch in a3m_lines[3].strip() if not ch.islower())
    assert 570 <= len(master_bx) <= 630, f"Spliced blastx A3M master translated raw introns! len={len(master_bx)}"
    assert len(hit_bx) == len(master_bx)
    for ex_i, (a_c, b_c) in enumerate([(0, 190), (200, 390), (400, 580)]):
        b_c = min(b_c, len(master_bx))
        id_ex = sum(1 for x, y in zip(master_bx[a_c:b_c], hit_bx[a_c:b_c]) if x == y and x != "-") / max(1, b_c - a_c)
        assert id_ex >= 0.80, f"Spliced blastx A3M exon {ex_i+1} out of register: id={id_ex:.3f}"

    # 3B. Spliced 3,600-AA 4-exon modes.tblastn (full qseq/cigar + exon 1..4 A3M register!)
    prot_3600 = "".join(rng.choice(aa20, size=3600, p=p_bg))
    mut_3600 = _mutate_aa(prot_3600, 0.08, rng)
    chr_32k = (
        _random_noncoding_dna(3000, rng)
        + _back_translate_aa(mut_3600[0:900], rng) + _random_intron_gt_ag(4200, rng)
        + _back_translate_aa(mut_3600[900:1800], rng) + _random_intron_gt_ag(5500, rng)
        + _back_translate_aa(mut_3600[1800:2700], rng) + _random_intron_gt_ag(5500, rng)
        + _back_translate_aa(mut_3600[2700:3600], rng) + _random_noncoding_dna(3000, rng)
    )
    pq_fa = tmp_path / "tn_q.faa"
    pq_fa.write_text(f">giant3600\n{prot_3600}\n")
    cs_fa = tmp_path / "tn_s.fna"
    cs_fa.write_text(f">chr32k\n{chr_32k}\n")

    tn_tsv = tmp_path / "tn_aln.tsv"
    modes.tblastn(pq_fa, cs_fa, out_tsv=tn_tsv, models=models, evalue=1e-3, max_target_seqs=5, outfmt=f"6 {cols}", quiet=True)
    tn_r = [ln.split("\t") for ln in tn_tsv.read_text().splitlines() if ln][0]
    assert len(tn_r[12].replace("-", "")) >= 3400, f"tblastn qseq truncated: len={len(tn_r[12].replace('-', ''))}, cigar={tn_r[11]}"
    tn_a3m = tmp_path / "tn_aln.a3m"
    modes.tblastn(pq_fa, cs_fa, out_tsv=tn_a3m, models=models, evalue=1e-3, max_target_seqs=5, outfmt="a3m", quiet=True)
    tn_a3m_l = [ln for ln in tn_a3m.read_text().splitlines() if ln and not ln.startswith("\x00")]
    m_tn = tn_a3m_l[1].strip()
    h_tn = "".join(ch for ch in tn_a3m_l[3].strip() if not ch.islower())
    assert len(m_tn) == 3600 and len(h_tn) == 3600
    for ex_i, (a_c, b_c) in enumerate([(50, 850), (950, 1750), (1850, 2650), (2750, 3550)]):
        id_e = sum(1 for x, y in zip(m_tn[a_c:b_c], h_tn[a_c:b_c]) if x == y and x != "-") / float(b_c - a_c)
        assert id_e >= 0.80, f"tblastn A3M exon {ex_i+1} out of register: id={id_e:.3f}"

    # 3C. Cross-tile gapped 24-kb fast_tblastx (12-AA deletion + 9-AA insertion across tile seam!)
    prot_8k = "".join(rng.choice(aa20, size=8000, p=p_bg))
    mut_8k = _mutate_aa(prot_8k, 0.10, rng)
    subj_8k_aa = mut_8k[:2500] + mut_8k[2512:4200] + "".join(rng.choice(aa20, size=9, p=p_bg)) + mut_8k[4200:]
    q_8k = tmp_path / "tx_indel_q.fna"
    s_8k = tmp_path / "tx_indel_s.fna"
    q_8k.write_text(f">q8k\n{_back_translate_aa(prot_8k, rng)}\n")
    s_8k.write_text(f">s8k\n{_back_translate_aa(subj_8k_aa, rng)}\n")
    ftx_tsv = tmp_path / "tx_indel.tsv"
    fast_cpu.fast_tblastx(q_8k, s_8k, out_tsv=ftx_tsv, evalue=1e-3, max_target_seqs=5, outfmt=f"6 {cols}", quiet=True)
    ftx_r = [ln.split("\t") for ln in ftx_tsv.read_text().splitlines() if ln][0]
    qspan_aa = (abs(int(ftx_r[5]) - int(ftx_r[4])) + 1) // 3
    qng_len = len(ftx_r[12].replace("-", ""))
    assert qspan_aa - 2 <= qng_len <= qspan_aa, f"fast_tblastx lost codons at tile seam: qseq_ng={qng_len} vs qspan_aa={qspan_aa}"
    assert "X" not in ftx_r[12], f"Synthetic X leaked into fast_tblastx qseq: count={ftx_r[12].count('X')}"
    ftx_a3m = tmp_path / "tx_indel.a3m"
    fast_cpu.fast_tblastx(q_8k, s_8k, out_tsv=ftx_a3m, evalue=1e-3, max_target_seqs=5, outfmt="a3m", quiet=True)
    ftx_a3m_l = [ln for ln in ftx_a3m.read_text().splitlines() if ln and not ln.startswith("\x00")]
    m_tx = ftx_a3m_l[1].strip()
    h_tx = "".join(ch for ch in ftx_a3m_l[3].strip() if not ch.islower())
    assert len(h_tx) == len(m_tx)
    tail_id = sum(1 for x, y in zip(m_tx[6000:7500], h_tx[6000:7500]) if x == y and x != "-") / 1500.0
    assert tail_id >= 0.80, f"fast_tblastx C-terminal A3M register shifted! id={tail_id:.3f}"

    # 3D. Cross-tile fast_tblastx with 15-kb subject intron + 40-AA query gap
    ex1_q = "".join(rng.choice(aa20, size=800, p=p_bg))
    q_gap_aa = "".join(rng.choice(aa20, size=40, p=p_bg))
    ex2_q = "".join(rng.choice(aa20, size=760, p=p_bg))
    q_4g_dna = _back_translate_aa(ex1_q + q_gap_aa + ex2_q, rng)
    s_4g_dna = (
        _back_translate_aa(_mutate_aa(ex1_q, 0.07, rng), rng)
        + _random_intron_gt_ag(15000, rng)
        + _back_translate_aa(_mutate_aa(ex2_q, 0.07, rng), rng)
    )
    q_4g = tmp_path / "tx_4g_q.fna"
    s_4g = tmp_path / "tx_4g_s.fna"
    q_4g.write_text(f">q4g\n{q_4g_dna}\n")
    s_4g.write_text(f">s4g\n{s_4g_dna}\n")
    ftx_4g_a3m = tmp_path / "tx_4g.a3m"
    fast_cpu.fast_tblastx(q_4g, s_4g, out_tsv=ftx_4g_a3m, evalue=1e-3, max_target_seqs=5, outfmt="a3m", quiet=True)
    l_4g = [ln for ln in ftx_4g_a3m.read_text().splitlines() if ln and not ln.startswith("\x00")]
    m_4g = l_4g[1].strip()
    h_4g = "".join(ch for ch in l_4g[3].strip() if not ch.islower())
    assert len(h_4g) == len(m_4g)
    ex2_id_4g = sum(1 for x, y in zip(m_4g[850:1550], h_4g[850:1550]) if x == y and x != "-") / 700.0
    assert ex2_id_4g >= 0.80, f"fast_tblastx gapped cross-tile Exon-2 A3M out of register: id={ex2_id_4g:.3f}"


def test_r2_fix4_snap_splice_junction_all_phases_both_strands():
    """FIX #4 (R1 Blocker): snap_splice_junction must snap phase-0, phase-1, and phase-2
    canonical GT..AG and GC..AG introns cleanly on BOTH forward and reverse strands."""
    from parallax import _compact

    lut = np.full(256, 4, dtype=np.uint8)
    for ch, v in (("A", 0), ("C", 1), ("G", 2), ("T", 3)):
        lut[ord(ch)] = v
    comp = str.maketrans("ACGT", "TGCA")

    def _to_u8(seq: str) -> np.ndarray:
        return lut[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]

    for donor, acc, exp_rank in (("GT", "AG", 2), ("GC", "AG", 1)):
        for strand in (0, 1):
            for ph in (0, 1, 2):
                # Construct a 600-nt strand sequence with pure 'A' background (zero accidental GT/GC/AG!)
                # and plant canonical donor..acceptor intron at exact (d_true, a_true)
                gap_t = 0 if ph == 0 else 1
                q1_a, t1_a = 30, 9
                q0_b, t0_b = 530 + 3 * gap_t, 10 + gap_t
                d_true = q1_a + ph
                a_true = q0_b - (0 if ph == 0 else (3 - ph))
                seq_list = ["A"] * 600
                seq_list[d_true : d_true + 2] = list(donor)
                seq_list[a_true - 2 : a_true] = list(acc)
                strand_seq = "".join(seq_list)
                fwd_dna = strand_seq if strand == 0 else strand_seq[::-1].translate(comp)
                dna_u8 = _to_u8(fwd_dna)
                nd, nt1, na, nt0, sr = _compact.snap_splice_junction(q1_a, t1_a, q0_b, t0_b, dna_u8, 0, len(fwd_dna), strand)
                assert (nd, na, sr) == (d_true, a_true, exp_rank), (
                    f"{donor}..{acc} strand={strand} ph={ph} gap_t={gap_t}: "
                    f"expected ({d_true}, {a_true}, {exp_rank}), got ({nd}, {na}, {sr})"
                )
            # Also verify ph=1/2 NEVER hallucinates an extra codon when gap_t == 0!
            seq_list = ["A"] * 600
            seq_list[31:33] = list(donor)
            seq_list[526:528] = list(acc)
            strand_seq = "".join(seq_list)
            fwd_dna = strand_seq if strand == 0 else strand_seq[::-1].translate(comp)
            dna_u8 = _to_u8(fwd_dna)
            nd, nt1, na, nt0, sr = _compact.snap_splice_junction(30, 9, 530, 10, dna_u8, 0, len(fwd_dna), strand)
            assert sr == 0 and (nd, na) == (30, 530), f"Hallucinated split codon at gap_t=0: {(nd, na, sr)}"


def test_r2_fix5_fast_tblastn_giant_3600aa_4exon_recovery(tmp_path: Path):
    """FIX #5 (R1 Blocker): --fast tblastn must chain across >12 kb tiled subject chromosomes
    to recover >= 95% of a 3,600-AA 4-exon gene with 0 false hits on reversed/shuffled nulls."""
    rng = np.random.default_rng(202615)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    p_bg /= p_bg.sum()

    prot = "".join(rng.choice(aa20, size=3600, p=p_bg))
    mut = _mutate_aa(prot, 0.08, rng)
    chr_dna = (
        _random_noncoding_dna(3000, rng)
        + _back_translate_aa(mut[0:900], rng) + _random_intron_gt_ag(4200, rng)
        + _back_translate_aa(mut[900:1800], rng) + _random_intron_gt_ag(5500, rng)
        + _back_translate_aa(mut[1800:2700], rng) + _random_intron_gt_ag(5500, rng)
        + _back_translate_aa(mut[2700:3600], rng) + _random_noncoding_dna(3000, rng)
    )
    chr_rev = chr_dna[::-1]
    sh_arr = np.array(list(chr_dna))
    rng.shuffle(sh_arr)
    chr_shuf = "".join(sh_arr)

    q_fa = tmp_path / "ftn_q.faa"
    s_fa = tmp_path / "ftn_s.fna"
    q_fa.write_text(f">giant_3600\n{prot}\n")
    s_fa.write_text(f">chr_real\n{chr_dna}\n>chr_rev\n{chr_rev}\n>chr_shuf\n{chr_shuf}\n")

    out_tsv = tmp_path / "ftn_out.tsv"
    fast_cpu.fast_tblastn(q_fa, s_fa, out_tsv=out_tsv, evalue=1e-3, max_target_seqs=10, quiet=True)
    rows = [ln.split("\t") for ln in out_tsv.read_text().splitlines() if ln]
    real_r = [r for r in rows if r[1] == "chr_real"]
    null_r = [r for r in rows if r[1] in ("chr_rev", "chr_shuf")]
    assert len(null_r) == 0, f"fast_tblastn false hits on null: {null_r}"
    assert len(real_r) >= 1, "fast_tblastn missed 3,600-AA gene"
    qcov = (abs(int(real_r[0][7]) - int(real_r[0][6])) + 1) / 3600.0
    assert qcov >= 0.95, f"fast_tblastn truncated 3,600-AA 4-exon gene: qcov={qcov:.1%} ({real_r[0][6]}..{real_r[0][7]})"


def test_r2_fix6_fast_tblastx_preserves_nonoverlapping_paralogs_and_distinct_sseqids(tmp_path: Path):
    """FIX #6 (R1 Blocker): --fast tblastx must retain distinct non-overlapping paralogous loci
    on the same chromosome (matching modes.tblastx) and apply max_target_seqs by distinct sseqid."""
    rng = np.random.default_rng(202616)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    p_bg /= p_bg.sum()

    q_aa = "".join(rng.choice(aa20, size=500, p=p_bg))
    q_dna = _back_translate_aa(q_aa, rng)
    copy1 = _back_translate_aa(_mutate_aa(q_aa, 0.08, rng), rng)
    copy2 = _back_translate_aa(_mutate_aa(q_aa, 0.10, rng), rng)
    chr_2copy = _random_noncoding_dna(2000, rng) + copy1 + _random_noncoding_dna(18000, rng) + copy2 + _random_noncoding_dna(2000, rng)
    chr_other = _random_noncoding_dna(1000, rng) + _back_translate_aa(_mutate_aa(q_aa, 0.14, rng), rng) + _random_noncoding_dna(1000, rng)

    q_fa = tmp_path / "par_q.fna"
    s_fa = tmp_path / "par_s.fna"
    q_fa.write_text(f">q_par\n{q_dna}\n")
    s_fa.write_text(f">chr_2copy\n{chr_2copy}\n>chr_other\n{chr_other}\n")

    out_tsv = tmp_path / "par_ftx.tsv"
    fast_cpu.fast_tblastx(q_fa, s_fa, out_tsv=out_tsv, evalue=1e-3, max_target_seqs=2, quiet=True)
    rows = [ln.split("\t") for ln in out_tsv.read_text().splitlines() if ln]
    c2_rows = [r for r in rows if r[1] == "chr_2copy"]
    oth_rows = [r for r in rows if r[1] == "chr_other"]
    assert len(c2_rows) == 2, f"fast_tblastx collapsed 2 non-overlapping paralogs on chr_2copy to {len(c2_rows)}!"
    assert len(oth_rows) == 1, f"max_target_seqs=2 sliced HSPs instead of distinct sseqids: lost chr_other ({rows})"



def test_r3_fix1_erlang_sum_stat_nonnegative_and_zero_noise_inflation():
    """R3 FIX #1: erlang_chain_evalue_bits must evaluate the full exact Altschul-Gish (1996)
    Erlang tail sum ln(sum_{j=0}^{r-1} T^j / j!) / ln(2) >= 0 so weak noise hits never receive
    a negative Erlang penalty (free bit bonus)."""
    from parallax._chaining import chain_cross_tile_hsps, erlang_chain_evalue_bits

    # 1. Weak E=5.0 noise hits with small positive gain (+0.2 bits/transition): exact Erlang E >= 4.95, never < 1e-3!
    for r in (2, 3, 4, 5, 6, 8, 10):
        evs = [5.0] * r
        bits = [25.0] * r
        # Choose gap_areas & non_ov_fracs so each transition has gain_k = +0.2 bits (weak marginal noise)
        non_ov = [1.0] * r
        areas = [2.0 ** 24.8] * (r - 1)
        ev_c, bt_c, imp = erlang_chain_evalue_bits(evs, bits, areas, non_ov)
        assert ev_c >= 4.90, f"r={r}: negative Erlang penalty inflated E=5.0 noise to {ev_c:.3e} (bits={bt_c:.2f})"
        assert bt_c <= 25.05, f"r={r}: bitscore inflated from 25.0 to {bt_c:.2f}"

    # 2. End-to-end chain_cross_tile_hsps on 6 weak collinear E=5.0 noise HSPs separated by 2.5 kb
    #    (log2(gap_area) = 24.6 bits -> marginal +0.36-bit gain): MUST NOT inflate E < 5.0!
    weak_hits = []
    for i in range(6):
        qs = 1 + i * 2800
        ss = 1 + i * 2800
        weak_hits.append({
            "qseqid": "qn", "sseqid": "sn", "pident": 30.0, "length": 80, "mismatch": 56, "gapopen": 0,
            "qstart": qs, "qend": qs + 239, "sstart": ss, "send": ss + 239,
            "evalue": 5.0, "bitscore": 25.0, "qlen": 25000, "slen": 25000,
        })
    out_weak = chain_cross_tile_hsps(weak_hits, q_is_nuc=True)
    min_ev = min(float(h["evalue"]) for h in out_weak)
    assert min_ev >= 4.90, f"chain_cross_tile_hsps inflated 6 weak E=5.0 noise hits to E={min_ev:.3e}!"

    # 3. Genuine strong 4-exon chain still improves dramatically
    ev_s, bt_s, imp_s = erlang_chain_evalue_bits(
        [1e-25] * 4, [110.0] * 4, [4.0 * 3000.0] * 3, [1.0] * 4,
    )
    assert imp_s and ev_s < 1e-80 and bt_s > 300.0


def test_r3_fix2_role_symmetric_paralog_preservation_fast_tblastx_and_tblastn(tmp_path):
    """R3 FIX #2: fast_tblastx (BOTH 2-paralog subject AND role-swapped 2-paralog query) and
    fast_tblastn (2-paralog subject) must preserve both non-overlapping paralogous loci symmetrically
    at default settings (matching modes.tblastx / modes.tblastn), while explicit max_hsps=1 caps to 1."""
    rng = np.random.default_rng(202632)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    p_bg /= p_bg.sum()

    prot = "".join(rng.choice(aa20, size=500, p=p_bg))
    q_dna = _back_translate_aa(prot, rng)
    p1 = _back_translate_aa(_mutate_aa(prot, 0.08, rng), rng)
    p2 = _back_translate_aa(_mutate_aa(prot, 0.09, rng), rng)
    # 25 kb chromosome with two non-overlapping 1.5 kb paralogs at [2001..3500] and [21501..23000]
    chr_2par = (
        _random_noncoding_dna(2000, rng) + p1
        + _random_noncoding_dna(18000, rng) + p2
        + _random_noncoding_dna(2000, rng)
    )
    f_short_dna = tmp_path / "short.fna"
    f_short_prot = tmp_path / "short.faa"
    f_chr2 = tmp_path / "chr2.fna"
    f_short_dna.write_text(f">short_q\n{q_dna}\n")
    f_short_prot.write_text(f">short_p\n{prot}\n")
    f_chr2.write_text(f">chr_2par\n{chr_2par}\n")

    # 1. fast_tblastx: short query vs 25 kb 2-paralog subject -> 2/2
    o_tx_s = tmp_path / "tx_subj_par.tsv"
    fast_cpu.fast_tblastx(f_short_dna, f_chr2, out_tsv=o_tx_s, evalue=1e-3, max_target_seqs=5, quiet=True)
    r_tx_s = [ln.split("\t") for ln in o_tx_s.read_text().splitlines() if ln]
    assert len(r_tx_s) == 2, f"fast_tblastx (subject paralogs) dropped copy: got {len(r_tx_s)}"

    # 2. fast_tblastx ROLE-SWAPPED: 25 kb 2-paralog query vs short subject -> MUST ALSO keep 2/2!
    o_tx_q = tmp_path / "tx_query_par.tsv"
    fast_cpu.fast_tblastx(f_chr2, f_short_dna, out_tsv=o_tx_q, evalue=1e-3, max_target_seqs=5, quiet=True)
    r_tx_q = [ln.split("\t") for ln in o_tx_q.read_text().splitlines() if ln]
    assert len(r_tx_q) == 2, f"fast_tblastx role-swapped (query paralogs) dropped copy: got {len(r_tx_q)}"

    # 3. fast_tblastn: protein query vs 25 kb 2-paralog subject -> MUST ALSO keep 2/2!
    o_tn = tmp_path / "tn_subj_par.tsv"
    fast_cpu.fast_tblastn(f_short_prot, f_chr2, out_tsv=o_tn, evalue=1e-3, max_target_seqs=5, quiet=True)
    r_tn = [ln.split("\t") for ln in o_tn.read_text().splitlines() if ln]
    assert len(r_tn) == 2, f"fast_tblastn (subject paralogs) dropped copy: got {len(r_tn)}"

    # 4. Explicit max_hsps=1 caps cleanly to 1 hit in both
    o_tn1 = tmp_path / "tn_1.tsv"
    o_tx1 = tmp_path / "tx_1.tsv"
    fast_cpu.fast_tblastn(f_short_prot, f_chr2, out_tsv=o_tn1, evalue=1e-3, max_hsps=1, quiet=True)
    fast_cpu.fast_tblastx(f_chr2, f_short_dna, out_tsv=o_tx1, evalue=1e-3, max_hsps=1, quiet=True)
    assert len([ln for ln in o_tn1.read_text().splitlines() if ln]) == 1
    assert len([ln for ln in o_tx1.read_text().splitlines() if ln]) == 1


def test_r3_fix3a_phase12_ov_t_donor_snap_and_3b_imp_false_untrimmed_fallback(tmp_path):
    """R3 FIX #3a & #3b:
    - (3a) engine.py donor snap update must accept phase-1/2 ov_t > 0 snaps when trim_a == 0 and nd < ea[1]
      (12/12 donor snaps strictly outside GT/GC introns).
    - (3b) When erlang_chain_evalue_bits returns imp=False after splice-trimming ex_recs, the fallback
      must use the original untrimmed exon record so length/sstart/send match qseq/sseq strictly."""
    from parallax import _compact

    # 3a. Verify all 12 (donor in GT/GC, strand in 0/1, ph in 1/2, ov_t in 1/2) donor snaps update ea[1]
    lut = np.full(256, 4, dtype=np.uint8)
    for ch, v in (("A", 0), ("C", 1), ("G", 2), ("T", 3)):
        lut[ord(ch)] = v
    comp = str.maketrans("ACGT", "TGCA")

    def _to_u8(seq: str) -> np.ndarray:
        return lut[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]

    for donor, acc, exp_sr in (("GT", "AG", 2), ("GC", "AG", 1)):
        for strand in (0, 1):
            for ph in (1, 2):
                for ov_t in (1, 2):
                    # Exon A ends at raw q1 = 30 (t1 = 10); true donor sits at nd = 30 - (3 - ph) inside exon A's
                    # last codon so snap_splice_junction returns nd < 30 with nt1 == 10 (trim_a == 0)!
                    q1_a = 30
                    t1_a = 10
                    nd = q1_a - (3 - ph)
                    intron_len = 500
                    na = nd + intron_len
                    # Exon B starts at q0_b = na - ph - 3 * (ov_t - 1) so t0_b = t1_a - ov_t + 1
                    q0_b = na + (3 - ph) - 3 * ov_t
                    t0_b = t1_a - ov_t + 1
                    s_strand = list("A" * 700)
                    s_strand[nd : nd + 2] = list(donor)
                    s_strand[na - 2 : na] = list(acc)
                    s_fwd = "".join(s_strand) if strand == 0 else "".join(s_strand).translate(comp)[::-1]
                    dna_u8 = _to_u8(s_fwd)
                    nq1_a, nt1_a, nq0_b, nt0_b, sr_k = _compact.snap_splice_junction(
                        q1_a, t1_a, q0_b, t0_b, dna_u8, 0, len(s_fwd), strand,
                    )
                    assert sr_k == exp_sr and nq1_a == nd and nt1_a == t1_a, (
                        f"snap setup mismatch: got {(nq1_a, nt1_a, nq0_b, nt0_b, sr_k)} vs nd={nd}"
                    )
                    # Exercise real engine._select_and_trace_block behavioral splice-update path!
                    from parallax._compact import Clusters, Windows
                    blk_mock = SimpleNamespace(
                        block_id=0, n_targets=1, global_t_offset=0,
                        names=["t0"], titles=["t0"],
                        t_offsets=np.array([0, 40], dtype=np.int64),
                        t_lens=np.array([40], dtype=np.int32),
                    )
                    h_mock = Windows(
                        block=blk_mock,
                        si=np.array([strand, strand], dtype=np.int32),
                        target=np.array([0, 0], dtype=np.int32),
                        off=np.array([0, q0_b], dtype=np.int32),
                        span=np.array([60, 120], dtype=np.int32),
                        ev=np.array([1e-20, 1e-20], dtype=np.float64),
                        bits=np.array([80.0, 80.0], dtype=np.float32),
                        joint=np.array([False, False], dtype=bool),
                        trace=np.array([
                            [0, q1_a - 3, 1, t1_a, 10, 10, 0, 0, 0],
                            [0, 60 - 3, t0_b, t0_b + 19, 20, 20, 0, 0, 0],
                        ], dtype=np.int32),
                    )
                    c_mock = Clusters(
                        winners=np.array([0], dtype=np.int64),
                        rank=np.array([0], dtype=np.int64),
                        multi=np.array([], dtype=np.int64),
                        start=np.array([], dtype=np.int32),
                        length=np.array([], dtype=np.int32),
                        spliced={0: [(0, 0, 60, False), (1, q0_b, 120, False)]},
                    )
                    qd_mock = {
                        "q_names": ["q0"],
                        "q_nt_lens": np.array([len(s_fwd)], dtype=np.int32),
                        "q_dna_flat": dna_u8,
                        "q_dna_offsets": np.array([0, len(s_fwd)], dtype=np.int64),
                    }
                    idx_mock = SimpleNamespace(blocks=[blk_mock], has_tok_store=False)
                    orig_cl = _compact.clusters
                    try:
                        _compact.clusters = lambda *a, **k: c_mock
                        out_by_q = engine._chain_and_emit_chunk(
                            h_mock, qd_mock, None, None, None,
                            idx_mock, SimpleNamespace(rvq_cb=None), None, False,
                            max_target_seqs=5, max_hsps=1, packed=False,
                        )
                    finally:
                        _compact.clusters = orig_cl
                    out_rows = list(out_by_q)[0]
                    assert len(out_rows) == 1 and "_spliced_exons" in out_rows[0]
                    ex0_q1 = out_rows[0]["_spliced_exons"][0][3]
                    assert ex0_q1 == nd, f"donor={donor} strand={strand} ph={ph} ov_t={ov_t}: ex0_q1={ex0_q1} != nd={nd}"

    # 3b. End-to-end live _select_and_trace_block test when erlang_chain_evalue_bits returns imp=False
    #     after splice-trimming an overlapping 2-exon cluster -> fallback MUST keep untrimmed length/sstart/send!
    rng = np.random.default_rng(202633)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    p_bg /= p_bg.sum()
    prot = "".join(rng.choice(aa20, size=420, p=p_bg))
    # Exon 1 (weak/shorter 90 AA = prot[0:90]) + 4 kb intron + Exon 2 (stronger 220 AA overlapping prot[70:290])
    # Force imp=False via monkeypatch on _compact.erlang_chain_evalue_bits so splice trimming runs first,
    # then fallback triggers — on ea392583, ex_recs was mutated in-place so length dropped from 220 to 200!
    q_dna = (
        _random_noncoding_dna(300, rng)
        + _back_translate_aa(prot[0:90], rng)
        + _random_intron_gt_ag(4000, rng)
        + _back_translate_aa(prot[70:290], rng)
        + _random_noncoding_dna(300, rng)
    )
    q_fa = tmp_path / "imp_q.fna"
    t_fa = tmp_path / "imp_t.faa"
    q_fa.write_text(f">q_imp\n{q_dna}\n")
    t_fa.write_text(f">t_imp\n{prot}\n")
    models = _make_zero_torch_models(seed=333)
    ix = engine.index(t_fa, tmp_path / "ix_imp", models=models, quiet=True)
    orig_erl = _compact.erlang_chain_evalue_bits
    try:
        _compact.erlang_chain_evalue_bits = lambda evs, bts, ga, nov: (min(evs), max(bts), False)
        cols = "qseqid sseqid length sstart send qseq sseq cigar"
        out_tsv = tmp_path / "imp_out.tsv"
        engine.search(
            q_fa, ix, out_tsv=out_tsv, models=models, evalue=1e-3, max_target_seqs=5,
            max_hsps=1, num_iterations=1, outfmt=f"6 {cols}", quiet=True,
        )
    finally:
        _compact.erlang_chain_evalue_bits = orig_erl
    rows = [ln.split("\t") for ln in out_tsv.read_text().splitlines() if ln]
    assert len(rows) == 1
    r0 = rows[0]
    alen_r, ss_r, se_r, qseq_r, sseq_r = int(r0[2]), int(r0[3]), int(r0[4]), r0[5], r0[6]
    assert alen_r == len(qseq_r) == len(sseq_r), (
        f"imp=False fallback leaked trimmed coordinates: length={alen_r} vs len(qseq)={len(qseq_r)}, s={ss_r}..{se_r}"
    )


def test_r3_fix3c_dq1_register_12col_invariance_zero_x_and_spliced_target_del(tmp_path):
    """R3 FIX #3c:
    - (i) dq_gap == 1 (q_is_nuc=True) preserves exact cumulative nt advance (+1 nt) & _exon_alns without 'X'.
    - (ii) chain_cross_tile_hsps preserves bit-for-bit 12-column projection invariance (with vs without qseq)
      and injects ZERO synthetic 'X' residues on gapped cross-tile fast_tblastx.
    - (iii) Spliced blastx with a 25-AA inter-exon target deletion keeps length == len(qseq) == len(sseq)
      matching CIGAR sum and 12-column projection invariance."""
    import re
    from parallax._chaining import chain_cross_tile_hsps

    # (i) dq_gap == 1 (q_is_nuc=True): q=1..30 and q=32..61 (1-nt gap)
    h1 = {
        "qseqid": "q", "sseqid": "s", "pident": 100.0, "length": 10, "mismatch": 0, "gapopen": 0,
        "qstart": 1, "qend": 30, "sstart": 1, "send": 30, "evalue": 1e-20, "bitscore": 90.0,
        "qlen": 100, "slen": 100, "qaln": "ACDEFGHIKL", "taln": "ACDEFGHIKL",
        "_aln_ops": np.ones(10, dtype=np.uint8),
    }
    h2 = {
        "qseqid": "q", "sseqid": "s", "pident": 100.0, "length": 10, "mismatch": 0, "gapopen": 0,
        "qstart": 32, "qend": 61, "sstart": 32, "send": 61, "evalue": 1e-20, "bitscore": 90.0,
        "qlen": 100, "slen": 100, "qaln": "MNPQRSTVWY", "taln": "MNPQRSTVWY",
        "_aln_ops": np.ones(10, dtype=np.uint8),
    }
    ch_dq1 = chain_cross_tile_hsps([h1, h2], q_is_nuc=True)
    assert len(ch_dq1) == 1
    m1 = ch_dq1[0]
    assert "X" not in m1["qaln"], f"Synthetic 'X' injected into qaln: {m1['qaln']}"
    nt_adv = sum(2 if int(op) == 2 else (4 if int(op) == 3 else 3) for op in m1["_aln_ops"])
    assert nt_adv == 61, f"dq_gap=1 dropped 1 nt: cumulative nt_adv={nt_adv} != 61"
    assert [(a, b) for a, b, _, _, _ in m1["_exon_alns"]] == [(0, 30), (31, 61)]

    # (ii) 12-col vs +qseq projection invariance + ZERO synthetic 'X' on fast_tblastx 15-kb intron + 40-AA query gap
    rng = np.random.default_rng(202634)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    p_bg /= p_bg.sum()
    ex1_q = "".join(rng.choice(aa20, size=800, p=p_bg))
    q_gap_aa = "".join(rng.choice(aa20, size=40, p=p_bg))
    ex2_q = "".join(rng.choice(aa20, size=760, p=p_bg))
    q_4g = tmp_path / "q4g.fna"
    s_4g = tmp_path / "s4g.fna"
    q_4g.write_text(f">q4g\n{_back_translate_aa(ex1_q + q_gap_aa + ex2_q, rng)}\n")
    s_4g.write_text(
        f">s4g\n{_back_translate_aa(_mutate_aa(ex1_q, 0.07, rng), rng)}"
        f"{_random_intron_gt_ag(15000, rng)}"
        f"{_back_translate_aa(_mutate_aa(ex2_q, 0.07, rng), rng)}\n"
    )
    o_12 = tmp_path / "tx_12.tsv"
    o_ext = tmp_path / "tx_ext.tsv"
    fast_cpu.fast_tblastx(q_4g, s_4g, out_tsv=o_12, evalue=1e-3, max_target_seqs=5, quiet=True)
    ext_cols = "qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qseq sseq cigar"
    fast_cpu.fast_tblastx(q_4g, s_4g, out_tsv=o_ext, evalue=1e-3, max_target_seqs=5, outfmt=f"6 {ext_cols}", quiet=True)
    r_12 = [ln.split("\t") for ln in o_12.read_text().splitlines() if ln][0]
    r_ext = [ln.split("\t") for ln in o_ext.read_text().splitlines() if ln][0]
    assert r_ext[:12] == r_12, f"12-col projection invariance broken on gapped fast_tblastx: {r_12} != {r_ext[:12]}"
    assert "X" not in r_ext[12], f"Synthetic 'X' characters leaked into fast_tblastx qseq (count={r_ext[12].count('X')})"

    # (iii) Spliced blastx with 25-AA inter-exon target deletion: length == len(qseq) == len(sseq) == sum(cigar)!
    prot_del = "".join(rng.choice(aa20, size=625, p=p_bg))
    # Query encodes exons matching prot_del[0:200], prot_del[225:425] (25-AA target deletion!), prot_del[425:625]
    q_del_dna = (
        _random_noncoding_dna(500, rng)
        + _back_translate_aa(prot_del[0:200], rng)
        + _random_intron_gt_ag(2500, rng)
        + _back_translate_aa(prot_del[225:425], rng)
        + _random_intron_gt_ag(3500, rng)
        + _back_translate_aa(prot_del[425:625], rng)
        + _random_noncoding_dna(500, rng)
    )
    q_del_fa = tmp_path / "q_del.fna"
    t_del_fa = tmp_path / "t_del.faa"
    q_del_fa.write_text(f">q_del\n{q_del_dna}\n")
    t_del_fa.write_text(f">t_del\n{prot_del}\n")
    models = _make_zero_torch_models(seed=334)
    ix_del = engine.index(t_del_fa, tmp_path / "ix_del", models=models, quiet=True)
    bx_12 = tmp_path / "bx_del_12.tsv"
    bx_ext = tmp_path / "bx_del_ext.tsv"
    engine.search(q_del_fa, ix_del, out_tsv=bx_12, models=models, evalue=1e-3, max_target_seqs=5, max_hsps=1, num_iterations=1, quiet=True)
    engine.search(q_del_fa, ix_del, out_tsv=bx_ext, models=models, evalue=1e-3, max_target_seqs=5, max_hsps=1, num_iterations=1, outfmt=f"6 {ext_cols}", quiet=True)
    b12 = [ln.split("\t") for ln in bx_12.read_text().splitlines() if ln][0]
    bext = [ln.split("\t") for ln in bx_ext.read_text().splitlines() if ln][0]
    assert bext[:12] == b12, f"Spliced blastx 12-col invariance broken: {b12} != {bext[:12]}"
    alen_b = int(bext[3])
    qseq_b, sseq_b, cig_b = bext[12], bext[13], bext[14]
    cig_sum = sum(int(n) for n in re.findall(r"(\d+)[MIDFX]", cig_b))
    assert alen_b == len(qseq_b) == len(sseq_b) == cig_sum, (
        f"Spliced blastx length/qseq/cigar mismatch on 25-AA target deletion: "
        f"length={alen_b}, len(qseq)={len(qseq_b)}, len(sseq)={len(sseq_b)}, cigar={cig_b} (sum={cig_sum})"
    )


def test_r4_fix1_tandem_repeat_2d_box_skip_blastp_and_blastx(tmp_path):
    """R4 FIX #1: _score_page must skip a window only when a single 2D mask box covers BOTH
    query (< 6*stride left) AND target (< 6 AA left), preserving tandem-repeat HSPs under --max-hsps > 1."""
    from parallax import fast_cpu as fc, tables

    rng = np.random.default_rng(4242)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    dom = "".join(rng.choice(aa20, size=150))

    def _mut(s: str, rate: float) -> str:
        arr = list(s)
        for i in range(len(arr)):
            if rng.random() < rate:
                arr[i] = str(rng.choice(aa20))
        return "".join(arr)

    linker = "".join(rng.choice(aa20, size=60))
    tgt = _mut(dom, 0.08) + linker + _mut(dom, 0.10)  # 360 AA with 2 tandem copies

    t_fa = tmp_path / "t.faa"
    t_fa.write_text(f">tandem\n{tgt}\n")
    db = tmp_path / "t.pxdb"
    fc.makedb_aa_only(t_fa, db, quiet=True)

    # 1. blastp --fast --max-hsps 2 must recover BOTH repeats!
    qp_fa = tmp_path / "q.faa"
    qp_fa.write_text(f">q_dom\n{dom}\n")
    op = tmp_path / "bp.tsv"
    fc.fast_search(qp_fa, db, out_tsv=op, mode="blastp", evalue=1e-3, max_hsps=2, quiet=True)
    rp = [ln.split("\t") for ln in op.read_text().splitlines() if ln.strip()]
    assert len(rp) == 2, f"fast blastp --max-hsps 2 dropped tandem repeat #2: got {len(rp)} rows ({rp})"
    s_starts = sorted(int(r[8]) for r in rp)
    assert s_starts[0] <= 20 and s_starts[1] >= 200, f"Expected repeats at [1..150] & [211..360], got {s_starts}"

    # 2. blastx --fast --max-hsps 2 must also recover BOTH repeats!
    qx_fa = tmp_path / "q.fna"
    qx_fa.write_text(f">q_dna\n{_back_translate_aa(dom, rng)}\n")
    ox = tmp_path / "bx.tsv"
    fc.fast_search(qx_fa, db, out_tsv=ox, mode="blastx", evalue=1e-3, max_hsps=2, quiet=True)
    rx = [ln.split("\t") for ln in ox.read_text().splitlines() if ln.strip()]
    assert len(rx) == 2, f"fast blastx --max-hsps 2 dropped tandem repeat #2: got {len(rx)} rows ({rx})"
    sx_starts = sorted(int(r[8]) for r in rx)
    assert sx_starts[0] <= 20 and sx_starts[1] >= 200, f"Expected blastx repeats at [1..150] & [211..360], got {sx_starts}"


def test_r4_fix2_no_12kb_cliff_and_symmetric_paralogs_10kb_to_25kb(tmp_path):
    """R4 FIX #2: Eliminate the 12,000-bp window-count cliff in fast_tblastn & fast_tblastx so
    <= 12 kb spliced genes recover all exons (matching > 12 kb) and 10-25 kb tandem paralogs
    stay 100% role-swap symmetric."""
    from parallax import fast_cpu as fc, tables

    rng = np.random.default_rng(202699)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    prot = "".join(rng.choice(aa20, size=500))
    ex1 = _back_translate_aa(prot[:250], rng)
    ex2 = _back_translate_aa(prot[250:], rng)
    intron = "GT" + _random_noncoding_dna(3996, rng) + "AG"
    sp10 = _random_noncoding_dna(2000, rng) + ex1 + intron + ex2 + _random_noncoding_dna(2500, rng)  # 10 kb <= 12 kb
    sp13 = sp10 + _random_noncoding_dna(3000, rng)  # 13 kb > 12 kb

    p_fa = tmp_path / "p.faa"
    p_fa.write_text(f">p500\n{prot}\n")
    s10_fa = tmp_path / "sp10.fna"
    s10_fa.write_text(f">sp10\n{sp10}\n")
    s13_fa = tmp_path / "sp13.fna"
    s13_fa.write_text(f">sp13\n{sp13}\n")
    q_dna = _back_translate_aa(prot, rng)
    q_fa = tmp_path / "q.fna"
    q_fa.write_text(f">qdna\n{q_dna}\n")

    # 1. 10 kb vs 13 kb spliced gene in fast_tblastn: ZERO 12-kb cliff!
    o10, o13 = tmp_path / "tn10.tsv", tmp_path / "tn13.tsv"
    fc.fast_tblastn(p_fa, s10_fa, out_tsv=o10, evalue=1e-3, quiet=True)
    fc.fast_tblastn(p_fa, s13_fa, out_tsv=o13, evalue=1e-3, quiet=True)
    r10 = [ln.split("\t") for ln in o10.read_text().splitlines() if ln.strip()]
    r13 = [ln.split("\t") for ln in o13.read_text().splitlines() if ln.strip()]
    assert len(r10) == 1 and len(r13) == 1
    cov10 = abs(int(r10[0][7]) - int(r10[0][6])) + 1
    cov13 = abs(int(r13[0][7]) - int(r13[0][6])) + 1
    assert cov10 >= 490 and cov13 >= 490, f"12-kb cliff in fast_tblastn: sp10 cov={cov10} vs sp13 cov={cov13}"

    # 2. 10 kb spliced gene in fast_tblastx: symmetric in BOTH query and subject orientations!
    otx_a, otx_b = tmp_path / "tx_sp_s.tsv", tmp_path / "tx_sp_q.tsv"
    fc.fast_tblastx(q_fa, s10_fa, out_tsv=otx_a, evalue=1e-3, quiet=True)
    fc.fast_tblastx(s10_fa, q_fa, out_tsv=otx_b, evalue=1e-3, quiet=True)
    ra = [ln.split("\t") for ln in otx_a.read_text().splitlines() if ln.strip()]
    rb = [ln.split("\t") for ln in otx_b.read_text().splitlines() if ln.strip()]
    assert len(ra) == 1 and len(rb) == 1
    assert abs(int(ra[0][7]) - int(ra[0][6])) + 1 >= 1450
    assert abs(int(rb[0][9]) - int(rb[0][8])) + 1 >= 1450

    # 3. 25-kb chromosome with 2 tandem paralogs 3 kb apart (same tile!) + 10-kb 2-paralog contig:
    #    100% symmetric 2/2 recovery across fast_tblastx (both dirs) AND fast_tblastn!
    p1 = "".join(rng.choice(aa20, size=500))
    def _m_aa(s: str, rate: float) -> str:
        a = list(s)
        for i in range(len(a)):
            if rng.random() < rate:
                a[i] = str(rng.choice(aa20))
        return "".join(a)

    par1 = _back_translate_aa(_m_aa(p1, 0.05), rng)
    par2 = _back_translate_aa(_m_aa(p1, 0.07), rng)
    chr25_tan = _random_noncoding_dna(2000, rng) + par1 + _random_noncoding_dna(3000, rng) + par2 + _random_noncoding_dna(17000, rng)
    chr10_par = _random_noncoding_dna(1000, rng) + par1 + _random_noncoding_dna(3000, rng) + par2 + _random_noncoding_dna(3000, rng)
    q1_fa = tmp_path / "q1.fna"
    q1_fa.write_text(f">q1\n{_back_translate_aa(p1, rng)}\n")
    p1_fa = tmp_path / "p1.faa"
    p1_fa.write_text(f">p1\n{p1}\n")
    c25_fa = tmp_path / "c25.fna"
    c25_fa.write_text(f">c25\n{chr25_tan}\n")
    c10_fa = tmp_path / "c10.fna"
    c10_fa.write_text(f">c10\n{chr10_par}\n")

    o_25_sq, o_25_qs = tmp_path / "tx25_sq.tsv", tmp_path / "tx25_qs.tsv"
    fc.fast_tblastx(q1_fa, c25_fa, out_tsv=o_25_sq, evalue=1e-3, quiet=True)
    fc.fast_tblastx(c25_fa, q1_fa, out_tsv=o_25_qs, evalue=1e-3, quiet=True)
    r25_sq = [ln.split("\t") for ln in o_25_sq.read_text().splitlines() if ln.strip()]
    r25_qs = [ln.split("\t") for ln in o_25_qs.read_text().splitlines() if ln.strip()]
    assert len(r25_sq) == 2 and len(r25_qs) == 2, f"25-kb same-tile tandem paralogs asymmetric: sq={len(r25_sq)} qs={len(r25_qs)}"

    o_tn10 = tmp_path / "tn10_par.tsv"
    fc.fast_tblastn(p1_fa, c10_fa, out_tsv=o_tn10, evalue=1e-3, quiet=True)
    r_tn10 = [ln.split("\t") for ln in o_tn10.read_text().splitlines() if ln.strip()]
    assert len(r_tn10) == 2, f"10-kb 2-paralog fast_tblastn collapsed to {len(r_tn10)}"


def test_r4_fix3_boolean_ban_mask_and_seed_weight_validation():
    """R4 FIX #3: Boolean ban_masks must prevent banned base keys from promoting into L1/L2
    extended CSR buckets, and invalid seed weights (w_m11 > 8 or w_3di > 6) must raise ValueError."""
    from parallax import prefilter as pf

    # Build 20 identical 30-AA targets so base keys exceed max_df=5
    seq = np.arange(30, dtype=np.uint8) % 20
    t_aa = np.tile(seq, 20)
    t_3d = np.tile(seq, 20)
    t_off = np.arange(0, 21 * 30, 30, dtype=np.int64)
    sp = (6, pf.N_M11_6, 5, pf.N_3DI_5, 5)

    # First build unbanned to see which M11 keys promoted
    csr_unb = pf.build_block_seed_csr(t_off, t_aa, t_3d, seed_params=sp)
    assert len(csr_unb["m6_t"]) > 0
    # Ban ALL base keys in table 0 via a boolean mask -> 0 postings must remain (zero leaked L1/L2 postings!)
    bm0 = np.ones(pf.N_M11_6, dtype=bool)
    csr_ban = pf.build_block_seed_csr(t_off, t_aa, t_3d, seed_params=sp, ban_masks=[bm0, None, None, None, None, None])
    assert int(csr_ban["m6_ind"][-1]) == 0 and len(csr_ban["m6_t"]) == 0, (
        f"Boolean ban_mask leaked {int(csr_ban['m6_ind'][-1])} postings into extended CSR buckets!"
    )

    # Out-of-bounds seed weights must fail cleanly with ValueError (never out-of-bounds C++/CUDA table read!)
    with pytest.raises(ValueError, match="Unsupported seed weights"):
        pf.build_block_seed_csr(t_off, t_aa, t_3d, seed_params=(9, 1 << 23, 5, pf.N_3DI_5, 100))
    with pytest.raises(ValueError, match="Unsupported seed weights"):
        pf.build_block_seed_csr(t_off, t_aa, t_3d, seed_params=(6, pf.N_M11_6, 7, 1 << 23, 100))


def test_r4_fix4_spliced_erlang_deducts_trim_a_and_non_ov_frac0():
    """R4 FIX #4: erlang_chain_evalue_bits must credit non_ov_fracs[0] on exon 0, and
    engine._chain_and_emit_chunk must deduct BOTH trim_a and trim_b across ALL exons (zero double-counting!)."""
    from types import SimpleNamespace
    from parallax import _compact, engine
    from parallax._chaining import erlang_chain_evalue_bits

    # 1. Direct Erlang unit check: non_ov_fracs[0] = 0.5 MUST reduce b_chain strictly vs 1.0!
    ev_full, b_full, _ = erlang_chain_evalue_bits([1e-30, 1e-30], [120.0, 120.0], [1000.0], [1.0, 1.0])
    ev_half, b_half, _ = erlang_chain_evalue_bits([1e-30, 1e-30], [120.0, 120.0], [1000.0], [0.5, 1.0])
    assert b_half < b_full - 50.0 and ev_half > ev_full * 1e10, (
        f"erlang_chain_evalue_bits ignored non_ov_fracs[0]: b_full={b_full:.2f} vs b_half={b_half:.2f}"
    )

    # 2. Behavioral _chain_and_emit_chunk check: 2 exons overlapping by ov_t = 10 AA (trim_a = 5, trim_b = 5)
    #    where Exon 0 has orig_lt = 20 -> non_ov_fracs[0] = 15/20 = 0.75 (NOT 1.0)!
    blk_m = SimpleNamespace(
        block_id=0, n_targets=1, global_t_offset=0,
        names=["t0"], titles=["t0"],
        t_offsets=np.array([0, 40], dtype=np.int64),
        t_lens=np.array([40], dtype=np.int32),
    )
    h_m = _compact.Windows(
        block=blk_m,
        si=np.array([0, 0], dtype=np.int32),
        target=np.array([0, 0], dtype=np.int32),
        off=np.array([0, 500], dtype=np.int32),
        span=np.array([60, 60], dtype=np.int32),
        ev=np.array([1e-20, 1e-20], dtype=np.float64),
        bits=np.array([80.0, 80.0], dtype=np.float32),
        joint=np.array([False, False], dtype=bool),
        trace=np.array([
            [0, 57, 0, 19, 20, 20, 0, 0, 0],    # Exon A: t=[0..19] (orig_lt=20)
            [0, 57, 10, 29, 20, 20, 0, 0, 0],   # Exon B: t=[10..29] (ov_t=10 -> trim_a=5, trim_b=5!)
        ], dtype=np.int32),
    )
    c_m = _compact.Clusters(
        winners=np.array([0], dtype=np.int64),
        rank=np.array([0], dtype=np.int64),
        multi=np.array([], dtype=np.int64),
        start=np.array([], dtype=np.int32),
        length=np.array([], dtype=np.int32),
        spliced={0: [(0, 0, 60, False), (1, 500, 60, False)]},
    )
    qd_m = {"q_names": ["q0"], "q_nt_lens": np.array([700], dtype=np.int32)}
    idx_m = SimpleNamespace(blocks=[blk_m], has_tok_store=False)
    orig_cl = _compact.clusters
    try:
        _compact.clusters = lambda *a, **k: c_m
        rows_out = list(engine._chain_and_emit_chunk(
            h_m, qd_m, None, None, None, idx_m, SimpleNamespace(rvq_cb=None),
            None, False, max_target_seqs=5, max_hsps=1, packed=False,
        ))[0]
    finally:
        _compact.clusters = orig_cl
    assert len(rows_out) == 1
    # Exact conservative bitscore with BOTH trim_a=5 (0.75*80=60) and trim_b=5 (0.75*80=60):
    # total raw <= 120 - log2(4*471) ~ 109.1 minus Erlang ~ 101.6 (NEVER ~121 from double-counting trim_a!)
    assert float(rows_out[0]["bitscore"]) < 110.0, (
        f"Double-counted trim_a on exon 0: bitscore={rows_out[0]['bitscore']:.2f} (expected < 110.0)"
    )


def test_r4_fix5_snap_splice_junction_phase12_zero_gap_zero_overlap():
    """R4 FIX #5: snap_splice_junction must snap canonical phase-1 & phase-2 GT..AG / GC..AG
    split codons on BOTH strands even when ov_t == 0 and gap_t == 0."""
    from parallax._compact import snap_splice_junction

    rc_map = str.maketrans("ACGT", "TGCA")
    enc = lambda s: np.frombuffer(
        s.encode("ascii").translate(bytes.maketrans(b"ACGT", b"\x00\x01\x02\x03")),
        dtype=np.uint8,
    )

    for donor, exp_rk in (("GT", 2), ("GC", 1)):
        for strand in (0, 1):
            for ph in (1, 2):
                # Case A: Exon A included the split codon (q1_a = 30, t1_a = 9), Exon B starts after it (q0_b = 530, t0_b = 10)
                # True intron sits at [d = 30 - 3 + ph, a = 530 - (3 - ph))!
                d_a = 30 - 3 + ph
                a_a = 530 - (3 - ph)
                seq_s = ["C"] * 700
                seq_s[d_a : d_a + 2] = list(donor)
                seq_s[a_a - 2 : a_a] = list("AG")
                s_fwd = "".join(seq_s) if strand == 0 else "".join(seq_s).translate(rc_map)[::-1]
                nd, nt1, na, nt0, sr = snap_splice_junction(30, 9, 530, 10, enc(s_fwd), 0, len(s_fwd), strand)
                assert sr == exp_rk and nd == d_a and na == a_a and nt1 == 8 and nt0 == 10, (
                    f"Case A (ov_t=0,gap_t=0) donor={donor} strand={strand} ph={ph}: got {(nd, nt1, na, nt0, sr)}"
                )

                # Case B: Exon B included the split codon (q1_a = 30, t1_a = 9), Exon B starts at q0_b = 530, t0_b = 10
                # True intron sits at [d = 30 + ph, a = 530 + ph)!
                d_b = 30 + ph
                a_b = 530 + ph
                seq_s2 = ["C"] * 700
                seq_s2[d_b : d_b + 2] = list(donor)
                seq_s2[a_b - 2 : a_b] = list("AG")
                s_fwd2 = "".join(seq_s2) if strand == 0 else "".join(seq_s2).translate(rc_map)[::-1]
                nd2, nt12, na2, nt02, sr2 = snap_splice_junction(30, 9, 530, 10, enc(s_fwd2), 0, len(s_fwd2), strand)
                assert sr2 == exp_rk and nd2 == d_b and na2 == a_b and nt12 == 9 and nt02 == 11, (
                    f"Case B (ov_t=0,gap_t=0) donor={donor} strand={strand} ph={ph}: got {(nd2, nt12, na2, nt02, sr2)}"
                )


def test_r4_fix6_chaining_bs_fmt_dq2_and_spliced_a3m_master_phase_intron_guard():
    """R4 FIX #6/#7/#9: chain_cross_tile_hsps must pop stale _bs_fmt and handle dq_gap == 2 on _aln_ops;
    build_blastx_a3m_blocks must take reading-frame phase from the top-scoring hit and never let an
    unspliced intron-bridging hit translate raw intron DNA into the spliced A3M master."""
    from parallax._chaining import chain_cross_tile_hsps
    from parallax._outfmt import build_blastx_a3m_blocks

    # 1. chain_cross_tile_hsps: pops stale _bs_fmt + exact dq_gap == 2 cumulative _aln_ops advance!
    qa1, ta1 = "ACDEFGHIKL", "ACDEFGHIKL"
    qa2, ta2 = "MNPQRSTVWY", "MNPQRSTVWY"
    h1 = {
        "qseqid": "q", "sseqid": "s", "pident": 100.0, "length": 10, "mismatch": 0, "gapopen": 0,
        "qstart": 1, "qend": 30, "sstart": 1, "send": 30, "evalue": 1e-20, "bitscore": 80.0,
        "qlen": 200, "slen": 200, "qaln": qa1, "taln": ta1, "_aln_ops": np.ones(10, dtype=np.uint8),
        "_bs_fmt": "80.0",
    }
    h2 = {
        "qseqid": "q", "sseqid": "s", "pident": 100.0, "length": 10, "mismatch": 0, "gapopen": 0,
        "qstart": 33, "qend": 62, "sstart": 31, "send": 60, "evalue": 1e-20, "bitscore": 80.0,
        "qlen": 200, "slen": 200, "qaln": qa2, "taln": ta2, "_aln_ops": np.ones(10, dtype=np.uint8),
        "_bs_fmt": "80.0",
    }
    out_c = chain_cross_tile_hsps([h1, h2], q_is_nuc=True)
    assert len(out_c) == 1
    assert "_bs_fmt" not in out_c[0], f"Stale _bs_fmt leaked onto chained hit: {out_c[0].get('_bs_fmt')}"
    ops_c = out_c[0]["_aln_ops"]
    nt_adv = sum(2 if int(o) == 2 else (4 if int(o) == 3 else 3) for o in ops_c if int(o) != 4)
    assert nt_adv == 62, f"dq_gap=2 dropped nucleotides: cumulative nt_adv={nt_adv} != 62"

    # 2. build_blastx_a3m_blocks:
    #    - Top-scoring spliced hit starts at frame 0 (pos 3..63, 363..423) -> coding exons = 20+20 = 40 AA, intron = 300 nt (100 AA)
    #    - Weaker earlier-starting spliced hit starts at pos 1..61 (frame 1!)
    #    - Weak unspliced hit spans across the intron (pos 30..390)!
    #    Master MUST use frame 0 (from top-scoring hit) and MUST NOT translate the 300-nt intron (len <= 45, NEVER >= 130)!
    dna_q = "ATG" * 160  # 480 nt; frame 0 translates to pure 'M', frame 1 to pure 'C' (TGC/TGA -> let's use GCT = Ala, frame 1 = CTG = Leu!)
    dna_q = "GCT" * 160  # frame 0 = 'A', frame 1 = 'L' (CTG), frame 2 = 'C' (TGC)
    h_top = {
        "qseqid": "qsp", "sseqid": "top_sp", "qstart": 4, "qend": 423, "evalue": 1e-60, "bitscore": 220.0,
        "qaln": "A" * 40, "taln": "A" * 40,
        "_exon_alns": [
            (3, 63, "A" * 20, "A" * 20, np.ones(20, dtype=np.uint8)),
            (363, 423, "A" * 20, "A" * 20, np.ones(20, dtype=np.uint8)),
        ],
    }
    h_weak_early = {
        "qseqid": "qsp", "sseqid": "weak_early", "qstart": 2, "qend": 61, "evalue": 1e-10, "bitscore": 55.0,
        "qaln": "L" * 20, "taln": "L" * 20,
        "_exon_alns": [(1, 61, "L" * 20, "L" * 20, np.ones(20, dtype=np.uint8))],
    }
    h_bridge = {
        "qseqid": "qsp", "sseqid": "weak_bridge", "qstart": 31, "qend": 390, "evalue": 1e-5, "bitscore": 38.0,
        "qaln": "A" * 120, "taln": "A" * 120,
    }
    blocks = build_blastx_a3m_blocks("qsp", dna_q, [h_top, h_weak_early, h_bridge])
    assert len(blocks) == 1
    master_seq = blocks[0][1].splitlines()[1]
    assert len(master_seq) <= 50, f"Unspliced bridging hit translated raw 300-nt intron into A3M master: len={len(master_seq)}"
    assert master_seq.startswith("AAAA"), f"Master took wrong frame from weaker earlier hit instead of top-scoring hit: {master_seq[:20]}"


def test_r5_max_hsps1_spliced_and_cross_tile_chaining_symmetry(tmp_path):
    """R5 FIX: max_hsps=1 in fast_tblastn & fast_tblastx must still run chain_exons_only
    multi-exon/multi-tile extraction before collapsing to 1 chained HSP per (query, subject),
    preserving >= 98% coverage and exact role-swap symmetry on <= 12 kb and > 12 kb loci."""
    from parallax import fast_cpu as fc, tables

    rng = np.random.default_rng(20260505)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))

    # Case 1: 3,600-AA 4-exon spliced gene (32 kb) under fast_tblastn(max_hsps=1) -> >= 98% coverage
    p3600 = "".join(rng.choice(aa20, size=3600))
    exons = [_back_translate_aa(p3600[k * 900 : (k + 1) * 900], rng) for k in range(4)]
    introns = ["GT" + _random_noncoding_dna(5996, rng) + "AG" for _ in range(3)]
    chr32 = _random_noncoding_dna(1500, rng) + exons[0] + introns[0] + exons[1] + introns[1] + exons[2] + introns[2] + exons[3] + _random_noncoding_dna(1500, rng)
    q36_fa = tmp_path / "p3600.faa"
    q36_fa.write_text(f">p3600\n{p3600}\n")
    s32_fa = tmp_path / "chr32.fna"
    s32_fa.write_text(f">chr32\n{chr32}\n")
    o1 = tmp_path / "tn36_h1.tsv"
    fc.fast_tblastn(q36_fa, s32_fa, out_tsv=o1, evalue=1e-3, max_hsps=1, quiet=True)
    r1 = [ln.split("\t") for ln in o1.read_text().splitlines() if ln.strip()]
    assert len(r1) == 1
    cov1 = (abs(int(r1[0][7]) - int(r1[0][6])) + 1) / 3600.0
    assert cov1 >= 0.98, f"fast_tblastn(max_hsps=1) 3600-AA 4-exon truncated: cov={cov1:.3f} ({r1[0][6]}..{r1[0][7]})"

    # Case 2: 24-kb multi-tile coding locus under fast_tblastx(max_hsps=1) -> >= 99% coverage
    p8000 = "".join(rng.choice(aa20, size=8000))
    d24_q = _back_translate_aa(p8000, rng)
    d24_s = _back_translate_aa(p8000, rng)
    q24_fa = tmp_path / "q24.fna"
    q24_fa.write_text(f">q24\n{d24_q}\n")
    s24_fa = tmp_path / "s24.fna"
    s24_fa.write_text(f">s24\n{d24_s}\n")
    o2 = tmp_path / "tx24_h1.tsv"
    fc.fast_tblastx(q24_fa, s24_fa, out_tsv=o2, evalue=1e-3, max_hsps=1, quiet=True)
    r2 = [ln.split("\t") for ln in o2.read_text().splitlines() if ln.strip()]
    assert len(r2) == 1
    cov2 = (abs(int(r2[0][7]) - int(r2[0][6])) + 1) / float(len(d24_q))
    assert cov2 >= 0.99, f"fast_tblastx(max_hsps=1) 24-kb multi-tile truncated: cov={cov2:.3f} ({r2[0][6]}..{r2[0][7]})"

    # Cases 3 & 4: 10-kb (<= 12 kb) 2-exon spliced gene (4-kb intron) under max_hsps=1
    #   - fast_tblastn(p500, sp10, max_hsps=1) -> >= 98% coverage
    #   - fast_tblastx(cdna, sp10, max_hsps=1) AND fast_tblastx(sp10, cdna, max_hsps=1) -> >= 98% BOTH ways!
    p500 = "".join(rng.choice(aa20, size=500))
    e1 = _back_translate_aa(p500[:250], rng)
    e2 = _back_translate_aa(p500[250:], rng)
    sp10 = _random_noncoding_dna(2000, rng) + e1 + ("GT" + _random_noncoding_dna(3996, rng) + "AG") + e2 + _random_noncoding_dna(2500, rng)
    cdna = _back_translate_aa(p500, rng)
    p5_fa = tmp_path / "p500.faa"
    p5_fa.write_text(f">p500\n{p500}\n")
    sp10_fa = tmp_path / "sp10.fna"
    sp10_fa.write_text(f">sp10\n{sp10}\n")
    cdna_fa = tmp_path / "cdna.fna"
    cdna_fa.write_text(f">cdna\n{cdna}\n")

    o3 = tmp_path / "tn10_h1.tsv"
    fc.fast_tblastn(p5_fa, sp10_fa, out_tsv=o3, evalue=1e-3, max_hsps=1, quiet=True)
    r3 = [ln.split("\t") for ln in o3.read_text().splitlines() if ln.strip()]
    assert len(r3) == 1
    cov3 = (abs(int(r3[0][7]) - int(r3[0][6])) + 1) / 500.0
    assert cov3 >= 0.98, f"fast_tblastn(max_hsps=1) 10-kb spliced truncated: cov={cov3:.3f}"

    o4a, o4b = tmp_path / "tx10_a_h1.tsv", tmp_path / "tx10_b_h1.tsv"
    fc.fast_tblastx(cdna_fa, sp10_fa, out_tsv=o4a, evalue=1e-3, max_hsps=1, quiet=True)
    fc.fast_tblastx(sp10_fa, cdna_fa, out_tsv=o4b, evalue=1e-3, max_hsps=1, quiet=True)
    r4a = [ln.split("\t") for ln in o4a.read_text().splitlines() if ln.strip()]
    r4b = [ln.split("\t") for ln in o4b.read_text().splitlines() if ln.strip()]
    assert len(r4a) == 1 and len(r4b) == 1
    cov4a = (abs(int(r4a[0][7]) - int(r4a[0][6])) + 1) / float(len(cdna))
    cov4b = (abs(int(r4b[0][9]) - int(r4b[0][8])) + 1) / float(len(cdna))
    assert cov4a >= 0.98 and cov4b >= 0.98, f"fast_tblastx(max_hsps=1) 10-kb role-swap asymmetric: cov_a={cov4a:.3f} cov_b={cov4b:.3f}"


class _CountingLib:
    """The native library, counting full masked alignments (the only per-window O(Lq * Lt) traceback)."""

    def __init__(self, lib):
        self._lib, self._calls = lib, []

    @property
    def masked_calls(self):
        return len(self._calls)

    def __getattr__(self, name):
        return getattr(self._lib, name)

    def fast_cpu_sw_b62_masked_hsp_one(self, *args):
        self._calls.append(1)  # atomic: alignments run on several threads
        return self._lib.fast_cpu_sw_b62_masked_hsp_one(*args)


def _megabase_two_paralog_chromosome(rng):
    """1 Mb with a 3-exon gene (6 kb introns, so exons sit in different windows) and an intronless paralog
    on the other strand 450 kb away. Returns (protein, coding DNA, chromosome, exon intervals, paralog interval)."""
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    prot = "".join(rng.choice(aa20, size=300, p=p_bg / p_bg.sum()))
    copy = _mutate_aa(prot, 0.08, rng)
    left, gene, exons = 300_000, "", []
    for k in range(3):
        exons.append((left + len(gene) + 1, left + len(gene) + 300))
        gene += _back_translate_aa(copy[100 * k : 100 * (k + 1)], rng)
        if k < 2:
            gene += _random_intron_gt_ag(6000, rng)
    paralog = _back_translate_aa(_mutate_aa(prot, 0.15, rng), rng)[::-1].translate(str.maketrans("ACGT", "TGCA"))
    chrom = _random_noncoding_dna(left, rng) + gene + _random_noncoding_dna(450_000, rng)
    par = (len(chrom) + 1, len(chrom) + len(paralog))
    chrom += paralog
    chrom += _random_noncoding_dna(1_000_000 - len(chrom), rng)
    return prot, _back_translate_aa(prot, rng), chrom, exons, par


def test_v151_fast_tblastn_and_tblastx_megabase_o1_secondary_windows(tmp_path, monkeypatch):
    """The search for further HSPs must follow the hits, not the length of the chromosome: a 1 Mb
    chromosome (111 windows, 222 strand windows) yields every exon and both paralogs from a handful of
    masked alignments. v1.5.0 aligned every window again for every HSP."""
    prot, cdna, chrom, exons, par = _megabase_two_paralog_chromosome(np.random.default_rng(20261231))
    paths = {}
    for name, seq in (("p.faa", prot), ("cdna.fna", cdna), ("chr.fna", chrom)):
        paths[name] = tmp_path / name
        paths[name].write_text(f">{name.split('.')[0]}\n{seq}\n")
    lib = _CountingLib(fast_cpu._load_seqcpu_lib())
    monkeypatch.setattr(fast_cpu, "_SEQCPU_LIB", lib)

    runs = (
        ("tblastn", fast_cpu.fast_tblastn, "p.faa", "chr.fna", (6, 7), (8, 9), 300),
        ("tblastx, chromosome as query", fast_cpu.fast_tblastx, "chr.fna", "cdna.fna", (8, 9), (6, 7), 900),
        ("tblastx, chromosome as subject", fast_cpu.fast_tblastx, "cdna.fna", "chr.fna", (6, 7), (8, 9), 900),
    )
    for label, search, query, subject, gene_cols, chr_cols, gene_len in runs:
        lib._calls.clear()
        out = tmp_path / "out.tsv"
        search(paths[query], paths[subject], out_tsv=out, evalue=1e-3, quiet=True)
        rows = [ln.split("\t") for ln in out.read_text().splitlines() if ln]
        spans = [sorted(int(r[c]) for c in chr_cols) for r in rows]
        gene_rows = [r for r, (lo, hi) in zip(rows, spans) if lo < exons[-1][1] and hi > exons[0][0]]
        par_rows = [r for r, (lo, hi) in zip(rows, spans) if lo < par[1] and hi > par[0]]
        assert len(gene_rows) == len(par_rows) == 1 and len(rows) == 2, f"{label}: {rows}"
        for r in (gene_rows[0], par_rows[0]):
            covered = abs(int(r[gene_cols[1]]) - int(r[gene_cols[0]])) + 1
            assert covered >= 0.97 * gene_len, f"{label}: only {covered}/{gene_len} of the gene: {r}"
        lo, hi = sorted(int(gene_rows[0][c]) for c in chr_cols)
        assert lo <= exons[0][0] + 15 and hi >= exons[-1][1] - 15, f"{label}: exon lost: {lo}..{hi} vs {exons}"
        assert 1 <= lib.masked_calls <= 25, f"{label}: {lib.masked_calls} masked alignments on a 1 Mb chromosome"


def test_v151_secondary_search_reaches_unnominated_tile_next_to_a_hit(tmp_path, monkeypatch):
    """An exon whose own window was never nominated is still found when that window touches a hit."""
    prot, _, chrom, exons, _ = _megabase_two_paralog_chromosome(np.random.default_rng(20261231))
    contig = chrom[290_000:330_000]
    p_fa, c_fa, out = tmp_path / "p.faa", tmp_path / "c.fna", tmp_path / "o.tsv"
    p_fa.write_text(f">p\n{prot}\n")
    c_fa.write_text(f">c\n{contig}\n")
    nominate = fast_cpu._nominate

    def only_first_exon(query, *args, **kwargs):
        rows = nominate(query, *args, **kwargs)
        keep = query.strand_wend[rows[0]] < exons[1][0] - 290_000 + 6000
        keep &= query.strand_wstart[rows[0]] < exons[0][1] - 290_000
        assert keep.any() and not keep.all()
        return tuple(col[keep] for col in rows)

    monkeypatch.setattr(fast_cpu, "_nominate", only_first_exon)
    fast_cpu.fast_tblastn(p_fa, c_fa, out_tsv=out, evalue=1e-3, quiet=True)
    rows = [ln.split("\t") for ln in out.read_text().splitlines() if ln]
    assert len(rows) == 1 and int(rows[0][7]) - int(rows[0][6]) + 1 >= 291, rows


def test_v151_unmasked_score_bounds_every_masked_score():
    """The parallel score-only pass must equal the unmasked traceback score, and masks may only lower it:
    this is what makes skipping a window with a smaller bound lossless."""
    lib, rng = fast_cpu._load_seqcpu_lib(), np.random.default_rng(151)
    dp_tables = tuple(np.ascontiguousarray(x, dtype=np.float64) for x in (
        fast_cpu.BLOSUM62_NATS, fast_cpu.AA_BG_PROBS, fast_cpu._LAM_GRID_EVO))
    for trial in range(24):
        stride = 3 if trial % 2 else 1
        t_aa = rng.integers(0, 20, size=int(rng.integers(20, 260)), dtype=np.uint8)
        q_aa = rng.integers(0, 22, size=int(rng.integers(60, 1500)), dtype=np.uint8)
        at, n = int(rng.integers(0, len(q_aa) // 3)), min(len(t_aa), len(q_aa) // (3 * stride))
        q_aa[at : at + n * stride : stride] = t_aa[:n]  # a planted match next to random letters
        ends = (np.array([0, len(q_aa)], np.int64), np.array([0, len(t_aa)], np.int64))
        zero, size, bound = np.zeros(1, np.int32), np.array([len(q_aa)], np.int32), np.empty(1, np.float32)
        ptr = fast_cpu._ptr
        lib.fast_cpu_sw_b62_batch(
            1, ptr(zero), ptr(zero), ptr(zero), ptr(size), ptr(ends[0]), ptr(q_aa), stride, ptr(ends[1]), ptr(t_aa), 0,
            fast_cpu.FAST_GO, fast_cpu.FAST_GE, fast_cpu.FAST_FS, fast_cpu.FAST_STOP_PEN, 0, ptr(bound))
        bound_i = int(np.rint(bound[0] / fast_cpu.HALFBIT_TO_NAT))
        boxes, last = [], None
        for _ in range(4):
            hit = fast_cpu._masked_hsp(lib, q_aa, t_aa, stride, boxes, False, dp_tables)
            if hit is None:
                break
            assert hit[0] == bound_i if last is None else hit[0] <= last, (trial, boxes, hit[0], last, bound_i)
            last = hit[0]
            boxes.append((int(hit[1][0]), int(hit[1][1]), int(hit[1][2]), int(hit[1][3])))


def test_v151_many_genes_vs_many_regions_follow_the_exons_on_any_thread_count(tmp_path, monkeypatch):
    """117 proteins against their 117 gene regions of 20 to 95 kb (up to 11 windows each) in one file. Every
    exon of every gene comes back from about one masked alignment per exon, identically on 1 and 4 threads."""
    rng = np.random.default_rng(117)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    prots, regions, spans = [], [], []
    for g in range(117):
        prot = "".join(rng.choice(aa20, size=180, p=p_bg / p_bg.sum()))
        size = 95_000 if g == 0 else int(rng.integers(20_000, 40_000))
        gap = (size - 540) // 4
        copy, seq = _mutate_aa(prot, 0.08, rng), _random_noncoding_dna(gap, rng)
        for k in range(3):
            seq += _back_translate_aa(copy[60 * k : 60 * (k + 1)], rng)
            seq += _random_intron_gt_ag(gap, rng) if k < 2 else _random_noncoding_dna(gap, rng)
        spans.append((gap + 1, 3 * gap + 540))
        prots.append(f">g{g}\n{prot}\n")
        regions.append(f">g{g}\n{seq}\n")
    p_fa, r_fa = tmp_path / "p.faa", tmp_path / "r.fna"
    p_fa.write_text("".join(prots))
    r_fa.write_text("".join(regions))
    lib = _CountingLib(fast_cpu._load_seqcpu_lib())
    monkeypatch.setattr(fast_cpu, "_SEQCPU_LIB", lib)
    threads = int(lib.fast_cpu_get_max_threads())
    texts = []
    try:
        for n in (1, 4):
            lib._calls.clear()
            out = tmp_path / f"o{n}.tsv"
            fast_cpu.fast_tblastn(p_fa, r_fa, out_tsv=out, evalue=1e-3, quiet=True, threads=n)
            texts.append(out.read_bytes())
            assert lib.masked_calls <= 2 * 3 * 117, f"{lib.masked_calls} masked alignments for 351 exons on {n} threads"
    finally:
        fast_cpu.set_fast_cpu_threads(threads)
    assert texts[0] == texts[1]
    covered: dict[str, set[int]] = {}
    for ln in texts[0].decode().splitlines():
        r = ln.split("\t")
        g = int(r[0][1:])
        lo, hi = sorted((int(r[8]), int(r[9])))
        if r[0] == r[1] and lo >= spans[g][0] - 60 and hi <= spans[g][1] + 60:
            covered.setdefault(r[0], set()).update(range(int(r[6]), int(r[7]) + 1))
    lost = {f"g{g}": len(covered.get(f"g{g}", ())) for g in range(117) if len(covered.get(f"g{g}", ())) < 0.95 * 180}
    assert not lost, f"genes with missing exons (residues covered of 180): {lost}"


def _reference_masked_hsp(q, t, stride, boxes, go, ge, fs, stop_pen):
    """Textbook cell-by-cell frameshift Gotoh with masked boxes: the ten summary fields, or None."""
    b62 = np.rint(tables.BLOSUM62_NATS / fast_cpu.HALFBIT_TO_NAT).astype(int)
    nq, nt, low = len(q), len(t), -(10 ** 8)
    H, F, code = np.zeros((nq, nt), int), np.full((nq, nt), low), np.zeros((nq, nt), int)
    best, end = 0, None
    for i in range(nq):
        e, e_ext = low, 0
        for j in range(nt):
            if any(a <= i <= b and c <= j <= d for a, b, c, d in boxes):
                e, e_ext = low, 0
                continue
            sub = int(b62[q[i], t[j]]) if q[i] < 20 and t[j] < 20 else (stop_pen if 20 in (q[i], t[j]) else -1)
            left = lambda back: int(H[i - back, j - 1]) if i >= back and j else 0
            diag, kind = left(stride) + sub, 1
            if stride == 3:
                for back, k in ((2, 2), (4, 3)):
                    if i >= back and left(back) + sub - fs > diag:
                        diag, kind = left(back) + sub - fs, k
            f_ext = 0
            if i >= stride:
                fresh, longer = int(H[i - stride, j]) - go, int(F[i - stride, j]) - ge
                F[i, j], f_ext = max(fresh, longer), int(longer > fresh)
            h, c = 0, 0
            for value, k in ((diag, kind), (e, 4), (int(F[i, j]), 5)):
                if value > h:
                    h, c = value, k
            H[i, j], code[i, j] = h, c | e_ext << 3 | f_ext << 4
            if h > best:
                best, end = h, (i, j)
            e, e_ext = max(h - go, e - ge), int(e - ge > h - go)
    if end is None:
        return None
    i, j = end
    first, n, same, gaps, shifts, mode = end, 0, 0, 0, 0, 0
    while i >= 0 and j >= 0:
        c = int(code[i, j])
        if mode == 0:
            if c & 7 == 0:
                break
            if c & 7 > 3:
                gaps, mode = gaps + 1, (c & 7) - 3
                continue
            first, n, same = (i, j), n + 1, same + int(q[i] == t[j] < 20)
            shifts += c & 7 != 1
            i, j = i - {1: stride, 2: 2, 3: 4}[c & 7], j - 1
        elif mode == 1:
            first, n, j, mode = (i, j), n + 1, j - 1, c >> 3 & 1
        else:
            first, n, i, mode = (i, j), n + 1, i - stride, 2 * (c >> 4 & 1)
    return [first[0], end[0], first[1], end[1], n, same, None, gaps, shifts, best]


@pytest.mark.parametrize("scalar", [0, 1])
def test_v151_vectorized_masked_kernel_matches_cell_by_cell_reference(scalar):
    lib, rng = fast_cpu._load_seqcpu_lib(), np.random.default_rng(1510 + scalar)
    dp_tables = tuple(np.ascontiguousarray(x, dtype=np.float64) for x in (
        fast_cpu.BLOSUM62_NATS, fast_cpu.AA_BG_PROBS, fast_cpu._LAM_GRID_EVO))
    penalties = (fast_cpu.FAST_GO, fast_cpu.FAST_GE, fast_cpu.FAST_FS, fast_cpu.FAST_STOP_PEN)
    seen = {"frameshift": 0, "gap": 0, "masked": 0}
    lib.fast_cpu_set_force_scalar(scalar)
    try:
        for trial in range(60):
            stride = 3 if trial % 3 else 1
            t = rng.integers(0, 22, size=int(rng.integers(1, 40)), dtype=np.uint8)
            q = rng.integers(0, 22, size=int(rng.integers(stride, 50 * stride)), dtype=np.uint8)
            pos = int(rng.integers(0, max(1, len(q) // 3)))
            for a in t:  # a diverged copy of the target with frameshifts and gaps
                if pos >= len(q):
                    break
                q[pos] = a
                pos += int(rng.choice([stride, 2 * stride, 2, 4] if stride == 3 else [1, 2], p=[.9, .02, .04, .04] if stride == 3 else [.95, .05]))
            boxes = []
            for _ in range(4):
                want = _reference_masked_hsp(q, t, stride, boxes, *penalties)
                got = fast_cpu._masked_hsp(lib, q, t, stride, boxes, False, dp_tables)
                if want is None:
                    assert got is None
                    break
                fields = [int(x) for x in got[1]]
                assert fields[:6] + fields[7:] == want[:6] + want[7:], (trial, stride, boxes)
                seen["frameshift"] += fields[8] > 0
                seen["gap"] += fields[7] > 0
                seen["masked"] += bool(boxes)
                # Mask only the middle of the hit, so later paths must bend around the box.
                third = (fields[1] - fields[0]) // 3
                boxes.append((fields[0] + third, fields[1] - third, fields[2], fields[3]))
    finally:
        lib.fast_cpu_set_force_scalar(0)
    assert min(seen.values()) >= 10, seen


def _written_path_totals(exons, traced, strings, t_aa, t_base):
    """The same totals counted from the written alignment, as v1.5.1 did for every spliced hit."""
    q_s, t_s, _, _, q0, q1, t0, t1 = engine._stitch_spliced_exons(exons, traced, strings, 0, t_aa, t_base)
    same = sum(a == b != "-" for a, b in zip(q_s, t_s))
    pairs = sum(a != "-" and b != "-" for a, b in zip(q_s, t_s))
    runs = [[c == "-" and (i == 0 or s[i - 1] != "-") for i, c in enumerate(s)] for s in (q_s, t_s)]
    return len(q_s), same, pairs - same, sum(map(sum, runs)), q0, q1, t0, t1


def test_v152_batched_exon_boxes_equal_the_written_spliced_alignment():
    """Tracing only the rectangle of each exon, for all hits at once, gives exactly the lengths, identities,
    gaps and ends of the alignment strings that v1.5.1 wrote one hit at a time from whole windows."""
    from parallax.dp import fsw3_trace_alignment_batch_fast, fsw3_trace_box_columns_batch_fast
    from parallax.tables import CALIBRATED_FS, CALIBRATED_GE, CALIBRATED_GO, CALIBRATED_STOP_PEN

    rng = np.random.default_rng(152)
    n_hits, q_all, t_all = 400, [], []
    for _ in range(n_hits):  # a diverged translated copy with substitutions, insertions, deletions and frameshifts
        t = rng.integers(0, 20, size=int(rng.integers(40, 160)), dtype=np.uint8)
        q = [rng.integers(0, 22, size=int(rng.integers(0, 60)), dtype=np.uint8)]
        for a in t:
            u = rng.random()
            if u < 0.06:
                continue
            codon = rng.integers(0, 22, size=3, dtype=np.uint8)
            codon[0] = a if rng.random() < 0.75 else rng.integers(0, 22)
            q.append(codon if u < 0.90 else (codon[:2] if u < 0.94 else np.concatenate((codon, rng.integers(0, 22, size=1 if u < 0.97 else 3, dtype=np.uint8)))))
        q_all.append(np.concatenate(q))
        t_all.append(np.where(rng.random(len(t)) < 0.02, 21, t).astype(np.uint8))
    off = lambda parts: np.r_[0, np.cumsum([len(p) for p in parts])].astype(np.int64)
    s_offsets, q_aa, t_offsets, t_aa = off(q_all), np.concatenate(q_all), off(t_all), np.concatenate(t_all)
    q_side = (s_offsets, q_aa, np.zeros_like(q_aa), np.zeros(len(q_aa), np.float32), np.zeros(len(q_aa), np.float32))
    t_side = (t_offsets, t_aa, np.zeros_like(t_aa), np.zeros(len(t_aa), np.uint16), np.zeros_like(t_aa))
    scoring = (np.zeros((4, 16, 20), np.float32), engine.BLOSUM62_NATS, engine.MAT3DI_NATS,
               CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS, CALIBRATED_STOP_PEN)

    tasks, want, seen, launches = [], [], {"clipped": 0, "frameshift": 0, "gap": 0, "joint": 0}, []
    for k in range(n_hits):
        n = len(q_all[k])
        cut = int(rng.integers(n // 3, 2 * n // 3))
        win = [(0, cut + int(rng.integers(0, 30))), (cut, n - cut)]  # two overlapping or touching windows
        pair = (np.full(2, k, np.int32), np.full(2, k, np.int32))
        tb, _, _, strings = fsw3_trace_alignment_batch_fast(
            *pair, np.array([w[0] for w in win], np.int32), np.array([w[1] for w in win], np.int32), *q_side, *t_side, *scoring)
        if (tb[:, 4] <= 0).any():
            continue
        traced = [(w[0] + int(r[0]), w[0] + int(r[1]) + 3, int(r[2]), int(r[3])) for w, r in zip(win, tb)]
        exons = []
        for w, (q0, q1, t0, t1) in zip(win, traced):  # splice sites trim or extend either end
            lo, hi = t0 + int(rng.integers(-2, 9)), t1 - int(rng.integers(-2, 9))
            exons.append((*w, q0, q1, lo, hi))
        tasks.append((k, k, bool(k % 2), exons, traced))
        want.append(_written_path_totals(exons, tb, strings, t_aa, int(t_offsets[k])))
        seen["clipped"] += any(e[4] > r[2] or e[5] < r[3] for e, r in zip(exons, traced))
        seen["frameshift"] += int(tb[:, 8].sum() > 0)
        seen["gap"] += want[-1][3] > 0
        seen["joint"] += bool(k % 2)

    def columns(pq, pt, po, pl, to, tl, joint):
        launches.append(len(pq))
        return fsw3_trace_box_columns_batch_fast(pq, pt, po, pl, to, tl, *q_side, *t_side, *scoring, q_stride=3)

    got = engine._trace_spliced_exons(tasks, columns, s_offsets, q_aa, t_offsets, t_aa)
    assert min(seen.values()) >= 100, seen
    assert len(launches) == 2 and sum(launches) == 2 * len(tasks)
    for task, a, b in zip(tasks, got, want):
        assert tuple(a) == tuple(b), (task, a, b)


def test_v152_spliced_search_traces_all_hits_in_one_batch(tmp_path, monkeypatch):
    """One 3-exon gene against 24 homologs: every homolog keeps its full multi-exon hit, and the number of
    exon tracebacks does not grow with the number of hits. v1.5.1 wrote alignment strings hit by hit."""
    rng = np.random.default_rng(1520)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    prot = "".join(rng.choice(aa20, size=540, p=p_bg / p_bg.sum()))
    dna = _random_noncoding_dna(400, rng)
    for k in range(3):
        dna += _back_translate_aa(prot[180 * k : 180 * (k + 1)], rng)
        dna += _random_intron_gt_ag(2200 + 900 * k, rng) if k < 2 else _random_noncoding_dna(400, rng)
    q_fa, t_fa, out = tmp_path / "q.fna", tmp_path / "t.faa", tmp_path / "o.tsv"
    q_fa.write_text(f">gene\n{dna}\n")
    t_fa.write_text("".join(f">t{i}\n{_mutate_aa(prot, 0.04 + 0.008 * i, rng)}\n" for i in range(24)))
    models = _make_zero_torch_models(seed=152)
    ix = engine.index(t_fa, tmp_path / "ix", models=models, quiet=True)

    calls = {"one_by_one": 0, "batched": 0}
    def counted(name, fn):
        def run(*args, **kwargs):
            calls[name] += 1
            return fn(*args, **kwargs)
        return run
    monkeypatch.setattr(engine, "fsw3_trace_alignment_batch_fast", counted("one_by_one", engine.fsw3_trace_alignment_batch_fast))
    if hasattr(engine, "fsw3_trace_box_columns_batch_fast"):
        monkeypatch.setattr(engine, "fsw3_trace_box_columns_batch_fast", counted("batched", engine.fsw3_trace_box_columns_batch_fast))
    engine.search(q_fa, ix, out_tsv=out, models=models, evalue=1e-3, max_target_seqs=50, max_hsps=1, num_iterations=1, quiet=True)
    rows = [ln.split("\t") for ln in out.read_text().splitlines() if ln]
    assert len(rows) == len({r[1] for r in rows}) == 24
    for r in rows:
        assert int(r[9]) - int(r[8]) + 1 >= 530 and 530 <= int(r[3]) <= 560, r
    assert calls["one_by_one"] + calls["batched"] <= 2, calls  # at most one launch per scoring channel


def _hit(q0, q1, s0, s1, bits, space_bits, *, qlen, slen, nuc=True, pid=90.0):
    length = (q1 - q0 + 1) // (3 if nuc else 1)
    return {"qseqid": "q", "sseqid": "s", "pident": pid, "length": length, "mismatch": 0, "gapopen": 0,
            "qstart": q0, "qend": q1, "sstart": s0, "send": s1, "evalue": 2.0 ** (space_bits - bits), "bitscore": bits,
            "qlen": qlen, "slen": slen}


def test_v153_chaining_chance_hits_makes_no_significant_hit():
    """200 chance hits per protein with E between 1 and 10 (the density measured on reversed genomes) must not
    add up to significance. v1.5.2 chained them into rows with E far below 1e-3."""
    from parallax._chaining import chain_cross_tile_hsps

    qlen, slen, log2_space = 300, 100_000, math.log2(300 * 100_000)
    small = {1e-3: 0, 1.0: 0}
    for seed in range(20):
        rng, hits = np.random.default_rng(seed), []
        for _ in range(200):
            n = int(rng.integers(20, 60))
            q0, s0 = int(rng.integers(1, qlen - n)), int(rng.integers(1, slen - 3 * n))
            # The score law is steeper than the E-value says: 200 hits at E <= 10, not 10.
            hits.append(_hit(q0, q0 + n - 1, s0, s0 + 3 * n - 1, log2_space - math.log2(10) * rng.beta(4, 1), log2_space,
                             qlen=qlen, slen=slen, nuc=False))
        ev = [h["evalue"] for h in chain_cross_tile_hsps(hits)]
        for e in small:
            small[e] += sum(x <= e for x in ev)
    assert small[1e-3] == 0 and small[1.0] <= 40, small


def test_v153_chain_keeps_gene_copies_in_its_gaps_and_strong_neighbours_apart():
    """A chain covers its exons, not its introns: a second copy of the middle exon inside the chain's span stays
    a hit of its own. Two strong hits are one gene only if chance cannot place them as close."""
    from parallax._chaining import chain_cross_tile_hsps

    L = 100_000

    def hit(q0, s0, n, bits):
        return _hit(q0, q0 + n - 1, s0, s0 + n - 1, bits, 2 * math.log2(L), qlen=L, slen=L)

    gene = [hit(20_001, 50_001, 600, 250.0), hit(21_000, 51_000, 600, 240.0), hit(22_000, 54_000, 600, 260.0)]
    copy = hit(21_010, 52_500, 560, 130.0)
    rows = sorted(chain_cross_tile_hsps([dict(h) for h in gene + [copy]], q_is_nuc=True), key=lambda h: h["evalue"])
    assert len(rows) == 2, rows
    assert rows[0]["qstart"] == 20_001 and rows[0]["qend"] == 22_599 and rows[0]["length"] == 600
    assert (rows[1]["qstart"], rows[1]["sstart"], rows[1]["bitscore"]) == (copy["qstart"], copy["sstart"], copy["bitscore"])

    genes = [hit(1_000 + 14_000 * k, 3_000 + 15_500 * k, 900, 300.0) for k in range(6)]
    rows = chain_cross_tile_hsps([dict(h) for h in genes], q_is_nuc=True)
    assert len(rows) == 6, [(h["qstart"], h["qend"], h["evalue"]) for h in rows]


def test_v153_gap_and_rank_counts_match_enumeration():
    from parallax._chaining import gap_choices, log2_closer_gaps, log2_rank

    for q_len, t_len in ((1, 1), (7, 50), (300, 20_000)):
        count = (1.0 / np.arange(1, q_len + 1)).sum() * (1.0 / np.arange(1, t_len + 1)).sum()
        assert abs(gap_choices(q_len, t_len) / count - 1.0) < 0.02, (q_len, t_len)
    for q_len, t_len in ((7, 50), (300, 2_000)):
        gaps = np.outer(np.arange(1, q_len + 1), np.arange(1, t_len + 1))
        for area in (1, 9, 120, q_len * t_len // 2, q_len * t_len):
            exact = np.log2((gaps <= area).sum())
            assert abs(float(log2_closer_gaps(area, q_len, t_len)) - exact) < 0.35, (q_len, t_len, area, exact)

    # Two windows report the strongest hit; it counts once.
    rank = log2_rank([90.0, 88.0, 50.0, 40.0], [0, 5, 500, 900], [99, 99, 560, 950], [0, 2, 300, 700], [33, 33, 320, 717])
    assert np.allclose(rank, np.log2([1, 1, 2, 3])), rank


def test_v153_tblastn_alignment_strings_hold_every_reported_exon(tmp_path):
    """Overlapping windows used to leave a second, incomplete chain with the same ends, whose exon list replaced
    the full one: ``qseq``/``sseq`` then showed gaps where ``length`` and ``pident`` counted aligned exons."""
    rng = np.random.default_rng(27)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    lengths = [int(x) for x in rng.integers(35, 90, size=7)]
    lengths[int(rng.integers(1, 6))] = int(rng.integers(150, 260))  # one exon longer than half a window
    cuts = np.cumsum([0] + lengths).tolist()
    prot = "".join(rng.choice(aa20, size=cuts[-1], p=p_bg / p_bg.sum()))
    introns = [int(x) for x in rng.integers(300, 1100, size=6)] + [0]
    dna = _random_noncoding_dna(900, rng)
    for a, b, intron in zip(cuts, cuts[1:], introns):
        dna += _back_translate_aa(_mutate_aa(prot[a:b], 0.05, rng), rng)
        dna += _random_intron_gt_ag(intron, rng) if intron else _random_noncoding_dna(900, rng)
    q_fa, s_fa, out = tmp_path / "p.faa", tmp_path / "s.fna", tmp_path / "o.tsv"
    q_fa.write_text(f">p\n{prot}\n")
    s_fa.write_text(f">s\n{dna}\n")
    modes.tblastn(q_fa, s_fa, out_tsv=out, models=_make_zero_torch_models(seed=153), evalue=1e-3, quiet=True,
                  outfmt="6 qstart qend length pident evalue qseq sseq")
    best = min((ln.split("\t") for ln in out.read_text().splitlines()), key=lambda r: float(r[4]))
    same = sum(a == b != "-" for a, b in zip(best[5], best[6]))
    assert int(best[1]) - int(best[0]) + 1 == len(prot) and same >= 0.9 * len(prot), (best[:5], same)
    assert abs(same - int(best[2]) * float(best[3]) / 100) <= 1.5, (best[:5], same)


def test_v153_fast_tblastx_long_by_long_searches_only_windows_with_evidence(tmp_path, monkeypatch):
    """Two 120 kb sequences that share three genes: further HSPs are scored in the few windows with evidence, not
    in every window that holds a chance seed match, and all genes come back."""
    rng = np.random.default_rng(1531)
    aa20 = np.array(list(tables.AA_ALPHABET[:20]))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    a, b, spans = "", "", []
    for k in range(3):
        prot = "".join(rng.choice(aa20, size=300, p=p_bg / p_bg.sum()))
        a += _random_noncoding_dna(30_000, rng)
        b += _random_noncoding_dna(26_000 + 3_000 * k, rng)
        spans.append((len(a) + 1, len(b) + 1))
        a += _back_translate_aa(prot, rng)
        b += _back_translate_aa(_mutate_aa(prot, 0.15, rng), rng)
    a += _random_noncoding_dna(120_000 - len(a), rng)
    b += _random_noncoding_dna(120_000 - len(b), rng)
    q_fa, s_fa, out = tmp_path / "a.fna", tmp_path / "b.fna", tmp_path / "o.tsv"
    q_fa.write_text(f">a\n{a}\n")
    s_fa.write_text(f">b\n{b}\n")
    lib, scored = fast_cpu._load_seqcpu_lib(), []

    class Counting:
        def __getattr__(self, name):
            fn = getattr(lib, name)
            if name not in ("fast_cpu_sw_b62_batch", "fast_cpu_sw_b62_masked_batch"):
                return fn
            return lambda *args: (scored.append(int(args[0])), fn(*args))[1]

    monkeypatch.setattr(fast_cpu, "_SEQCPU_LIB", Counting())
    fast_cpu.fast_tblastx(q_fa, s_fa, out_tsv=out, evalue=1e-3, quiet=True)
    rows = [ln.split("\t") for ln in out.read_text().splitlines()]
    for q0, s0 in spans:
        boxes = [(*sorted(map(int, r[6:8])), *sorted(map(int, r[8:10]))) for r in rows]
        assert any(a < q0 + 60 and b > q0 + 840 and c < s0 + 60 and d > s0 + 840 for a, b, c, d in boxes), (q0, s0, rows)
    # Per gene: its own and both adjacent query tiles on two strands, against up to four subject tiles and frames.
    assert 0 < sum(scored) <= 3 * 3 * 2 * 4, f"{sum(scored)} windows of 12 kb by 4,000 codons scored for 3 genes"


def test_v153_masked_batch_scores_equal_the_traceback_kernel():
    """The bulk scorer (8-bit, 16-bit or portable lanes) equals the masked traceback for any boxes, window size
    and score, on any number of threads; the traceback itself is checked against `_reference_masked_hsp`."""
    rng, ptr = np.random.default_rng(1532), lambda x: x.ctypes.data_as(ctypes.c_void_p)
    lib = fast_cpu._load_seqcpu_lib()
    dp_tables = tuple(np.ascontiguousarray(x, dtype=np.float64) for x in (
        fast_cpu.BLOSUM62_NATS, fast_cpu.AA_BG_PROBS, fast_cpu._LAM_GRID_EVO))
    for stride in (1, 3):
        qs, ts, boxes, want = [], [], [], []
        for k in range(120):
            Lq, Lt = (int(rng.integers(7000, 12000)), int(rng.integers(700, 1500))) if k % 12 == 0 else (int(rng.integers(3, 1500)), int(rng.integers(1, 300)))
            q, t = (rng.integers(0, 22, size=n, dtype=np.uint8) for n in (Lq, Lt))
            for _ in range(int(rng.integers(0, 4))):
                n, at, j = int(rng.integers(1, Lt + 1)), int(rng.integers(0, Lq)), 0
                while j < n and at < Lq:
                    q[at] = t[j]
                    at += stride if rng.random() < 0.95 else int(rng.choice([2, 4]) if stride == 3 else 2)
                    j += 1
            box = [(a, a + int(rng.integers(0, 1 + Lq // 4)), c, c + int(rng.integers(0, 1 + Lt // 3)))
                   for a, c in zip(rng.integers(0, Lq, size=k % 7).tolist(), rng.integers(0, Lt, size=k % 7).tolist())]
            hit = fast_cpu._masked_hsp(lib, q, t, stride, box, False, dp_tables)
            qs.append(q), ts.append(t), boxes.append(box), want.append(0 if hit is None else hit[0])
        off = [np.cumsum([0] + [len(x) for x in part], dtype=np.int64) for part in (qs, ts, boxes)]
        flat = np.asarray([x for box in boxes for x in box], dtype=np.int32).reshape(-1, 4)
        idx, got = np.arange(len(qs), dtype=np.int32), np.empty(len(qs), dtype=np.int32)
        q_all, t_all = np.concatenate(qs), np.concatenate(ts)
        lib.fast_cpu_sw_b62_masked_batch(
            len(qs), ptr(idx), ptr(idx), ptr(off[0]), ptr(q_all), stride, ptr(off[1]), ptr(t_all),
            fast_cpu.FAST_GO, fast_cpu.FAST_GE, fast_cpu.FAST_FS, fast_cpu.FAST_STOP_PEN, ptr(off[2]), ptr(flat), ptr(got))
        assert got.tolist() == want and max(want) > 255, [(k, a, b) for k, (a, b) in enumerate(zip(got.tolist(), want)) if a != b][:5]


def test_v153_dropped_chain_gives_its_other_members_back():
    """A chain is dropped as a repeat of a better hit. Its second member is reported by nothing else, so it
    must come back as a hit of its own, unchanged."""
    from parallax._chaining import chain_cross_tile_hsps, keep_distinct

    L = 100_000

    def hit(q0, s0, n, bits):
        return _hit(q0, q0 + n - 1, s0, s0 + n - 1, bits, 2 * math.log2(L), qlen=L, slen=L)

    long, copy = hit(1_000, 1_000, 9_000, 900.0), hit(10_200, 10_200, 900, 120.0)
    chain = chain_cross_tile_hsps([dict(long), dict(copy)], q_is_nuc=True)
    assert len(chain) == 1 and (chain[0]["qstart"], chain[0]["qend"]) == (1_000, 11_099), chain
    better = hit(1_000, 1_000, 9_000, 2_000.0)
    rows = keep_distinct([better, *chain])
    assert [(h["qstart"], h["qend"], h["evalue"]) for h in rows] == [
        (1_000, 9_999, better["evalue"]), (10_200, 11_099, copy["evalue"])], rows
    alone = keep_distinct(chain_cross_tile_hsps([dict(long), dict(copy)], q_is_nuc=True))
    assert len(alone) == 1 and not any(k == "_members" for k in alone[0])
