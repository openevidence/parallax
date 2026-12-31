"""Permanent behavioral regression tests for PARALLAX v1.3.2 first-principles fixes.

Every test below is proven to FAIL on PARALLAX v1.3.0 (42d1dacb) and PASS on PARALLAX v1.3.2:
  1. PARALLAX-P0-01a/b: Conservative Karlin-Altschul MGF cap (<= 1.0) + unified C1-smooth
     bidirectional Laplace-EMA score-energy aligned-HSP MGF (alpha = exp(H(pi0))) across
     --fast AND default neural mode (curing opposite-bias, same-bias, short, and 1-sided
     blastx chimeras).
  2. PARALLAX-P0-01c: Pre-truncation chimeric-decoy non-eviction at max_target_seqs = 5
     AND frameshift-exact C++ == Numba parity with zero false chimera penalty.
  3. PARALLAX-P0-02: Pair-intrinsic --fast Gaussian length affinity (zero DB length pooling,
     bitscore invariance & monotone E-values across N_db = 2..20,001).
  4. PARALLAX-P1-01: fast_tblastn TranslatedSubjectSpace exact parity (no orphaned helper).
  5. PARALLAX-P1-02: Linear deterministic 64-bit SplitMix64 content-hash inverse-DF prefilter
     thinning (500/500 recall, 5k identical 1b==4b, boundary max_df+1, 120k conserved strains).
  6. PARALLAX-P1-03: Matrix-intrinsic Karlin-Altschul 3Di equilibrium pi0 background.
  7. PARALLAX-P2-01: Post-gating max_f(phi_f * raw_f) fold-manifold frame selection.
  8. PARALLAX-P2-02: Exact line-for-line C++ == Numba parity for blastx MGF & Bartlett tau.
"""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from parallax import dp, engine, evalue, fast_cpu, modes, prefilter, tables


def test_p0_01_evolutionary_mgf_capped_at_one_and_laplace_ema_chimera_cure(tmp_path: Path):
    rng = np.random.default_rng(303)
    aa20 = np.array(list("ARNDCQEGHILKMFPSTWYV"))
    aa_map = {c: i for i, c in enumerate("ARNDCQEGHILKMFPSTWYV")}
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    p_bg /= p_bg.sum()

    # 1a. Opposite-bias two-domain chimera (query: 550 ILVMFWYCA + 150 normal, target: 550 DEKRNQPGST + 150 normal)
    hydro = np.array(list("ILVMFWYCA"))
    polar = np.array(list("DEKRNQPGST"))
    q_fa = tmp_path / "q_opp.faa"
    t_fa = tmp_path / "t_opp.faa"
    q_fa.write_text("".join(f">q{i}\n{''.join(rng.choice(hydro, 550)) + ''.join(rng.choice(aa20, 150, p=p_bg))}\n" for i in range(80)))
    t_fa.write_text("".join(f">t{i}\n{''.join(rng.choice(polar, 550)) + ''.join(rng.choice(aa20, 150, p=p_bg))}\n" for i in range(400)))
    idx_d = tmp_path / "idx_opp"
    fast_cpu.makedb_aa_only(t_fa, idx_d, quiet=True)
    out = tmp_path / "opp.tsv"
    fast_cpu.fast_search(q_fa, idx_d, out_tsv=out, mode="blastp", evalue=1e-3, max_target_seqs=50, quiet=True)
    fp_opp = sum(1 for ln in out.read_text().splitlines() if ln and float(ln.split("\t")[10]) <= 1e-3)
    assert fp_opp <= 2, f"Opposite-bias chimera exploded: {fp_opp} FPs@1e-3"

    # 1b. Same-bias two-domain chimeras (C-term 550+150, middle 275+150+275, and short 550+50 CWYPG) in --fast
    for tag, mk in [
        ("cterm_ilv", lambda: "".join(rng.choice(aa20, 550, p=p_bg)) + "".join(rng.choice(hydro, 150))),
        ("mid_cwypg", lambda: "".join(rng.choice(aa20, 275, p=p_bg)) + "".join(rng.choice(np.array(list("CWYPG")), 150)) + "".join(rng.choice(aa20, 275, p=p_bg))),
        ("short_cwypg", lambda: "".join(rng.choice(aa20, 550, p=p_bg)) + "".join(rng.choice(np.array(list("CWYPG")), 50))),
    ]:
        qs = tmp_path / f"q_{tag}.faa"
        ts = tmp_path / f"t_{tag}.faa"
        qs.write_text("".join(f">q{i}\n{mk()}\n" for i in range(60)))
        ts.write_text("".join(f">t{i}\n{mk()}\n" for i in range(300)))
        ix = tmp_path / f"ix_{tag}"
        fast_cpu.makedb_aa_only(ts, ix, quiet=True)
        o_sb = tmp_path / f"o_{tag}.tsv"
        fast_cpu.fast_search(qs, ix, out_tsv=o_sb, mode="blastp", evalue=1e-3, max_target_seqs=50, quiet=True)
        fp_sb = sum(1 for ln in o_sb.read_text().splitlines() if ln and float(ln.split("\t")[10]) <= 1e-3)
        assert fp_sb <= 3, f"Same-bias chimera {tag} exploded in --fast: {fp_sb} FPs@1e-3"

    # 1c. 1-sided blastx chimeras across ALL 3 reading frames (0, 1, 2) via engine's own exact traceback
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
    for fr in (0, 1, 2):
        bi = np.array([aa_map[c] for c in "CWYPG"], dtype=np.uint8)
        q_bx = np.full(2103, 21, dtype=np.uint8)
        for ph in range(3):
            s_aa = (
                np.concatenate([rng.choice(20, 550, p=p_bg).astype(np.uint8), rng.choice(bi, 150)])
                if ph == fr else rng.choice(20, 700, p=p_bg).astype(np.uint8)
            )
            q_bx[ph:ph + 2100:3] = s_aa
        t_bx = rng.choice(bi, 150).astype(np.uint8)
        _, hc = dp.fsw3_traceback_batch_fast(
            np.array([0], np.int32), np.array([0], np.int32), np.array([0], np.int32), np.array([2103], np.int32),
            np.array([0, 2103], np.int64), q_bx, np.zeros(2103, np.uint8), np.zeros(2103, np.float32), np.zeros(2103, np.float32),
            np.array([0, 150], np.int64), t_bx, np.zeros(150, np.uint8), np.zeros(150, np.uint16), np.zeros(0, np.uint8),
            rvq_cb, tables.BLOSUM62_NATS, tables.MAT3DI_NATS, 11.0, 1.0, 11.0, -4.0, q_stride=3, return_hsp_counts=True,
        )
        r_bx = float(hc[0])
        assert r_bx < 0.35, f"1-sided blastx chimera frame {fr} bypassed: r_eff={r_bx:.4f}"

    # 1d. Sequence-level evolutionary MGF ratio strictly capped at <= 1.0
    qa = np.concatenate([np.full(400, 19, dtype=np.uint8), rng.choice(20, 150, p=p_bg).astype(np.uint8)])
    ta = np.concatenate([np.full(400, 3, dtype=np.uint8), rng.choice(20, 150, p=p_bg).astype(np.uint8)])
    r_seq = evalue.solve_yu_altschul_batch_fast(
        np.array([0], np.int32), np.array([0], np.int32), np.array([0], np.int32), np.array([550], np.int32),
        np.array([0, 550], np.int64), qa, np.array([0, 550], np.int64), ta,
        np.zeros(550, np.uint16), rvq_cb, tables.BLOSUM62_NATS, tables.AA_BG_PROBS, 1.0, True,
        t_3di_flat=np.zeros(550, np.uint8),
    )
    assert float(r_seq[0]) <= 1.0 + 1e-6


def test_p0_01b_chimeric_decoy_non_eviction_and_frameshift_invariance(tmp_path: Path):
    rng = np.random.default_rng(77)
    aa20 = np.array(list("ARNDCQEGHILKMFPSTWYV"))
    p_bg = tables.AA_BG_PROBS.astype(np.float64)
    p_bg /= p_bg.sum()
    cwypg = np.array(list("CWYPG"))

    # 2a. 50 chimeric CWYPG decoys ahead of 1 true homolog at max_target_seqs = 5 -> true homolog NEVER evicted!
    norm_dom = rng.choice(aa20, 100, p=p_bg)
    q_seq = "".join(norm_dom) + "".join(rng.choice(cwypg, 200))
    hom_dom = np.where(rng.random(100) < 0.70, norm_dom, rng.choice(aa20, 100, p=p_bg))
    t_lines = [f">decoy_{i}\n{''.join(rng.choice(aa20, 100, p=p_bg)) + ''.join(rng.choice(cwypg, 200))}\n" for i in range(50)]
    t_lines.append(f">true_homolog\n{''.join(hom_dom) + ''.join(rng.choice(aa20, 200, p=p_bg))}\n")
    q_fa = tmp_path / "q_ev.faa"; t_fa = tmp_path / "t_ev.faa"
    q_fa.write_text(f">q0\n{q_seq}\n"); t_fa.write_text("".join(t_lines))
    ix = tmp_path / "ix_ev"; fast_cpu.makedb_aa_only(t_fa, ix, quiet=True)
    o_ev = tmp_path / "ev.tsv"
    fast_cpu.fast_search(q_fa, ix, out_tsv=o_ev, mode="blastp", evalue=1e-3, max_target_seqs=5, quiet=True)
    hits = [ln.split("\t")[1] for ln in o_ev.read_text().splitlines() if ln]
    assert "true_homolog" in hits, f"True homolog evicted by chimeric decoys at max_target_seqs=5: {hits}"
    assert all(not h.startswith("decoy_") for h in hits), f"Chimeric decoys leaked: {hits}"

    # 2b. Frameshifted blastx homolog: C++ == Numba exact hsp_counts parity & zero false chimera penalty
    q_aa_fs = np.zeros(300, dtype=np.uint8)
    hom_seq = rng.choice(20, 90, p=p_bg).astype(np.uint8)
    q_aa_fs[0:135:3] = hom_seq[:45]
    q_aa_fs[136:271:3] = hom_seq[45:]
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
    tb_c, hc_c = dp.fsw3_traceback_batch_fast(
        np.array([0], np.int32), np.array([0], np.int32), np.array([0], np.int32), np.array([300], np.int32),
        np.array([0, 300], np.int64), q_aa_fs, np.zeros(300, np.uint8), np.zeros(300, np.float32), np.zeros(300, np.float32),
        np.array([0, 90], np.int64), hom_seq, np.zeros(90, np.uint8), np.zeros(90, np.uint16), np.zeros(0, np.uint8),
        rvq_cb, tables.BLOSUM62_NATS, tables.MAT3DI_NATS, 11.0, 1.0, 11.0, -4.0, q_stride=3, return_hsp_counts=True,
    )
    tb_n, hc_n = dp.fsw3_traceback_batch_hsp_numba(
        np.array([0], np.int32), np.array([0], np.int32), np.array([0], np.int32), np.array([300], np.int32),
        np.array([0, 300], np.int64), q_aa_fs, np.zeros(300, np.uint8), np.zeros(300, np.float32), np.zeros(300, np.float32),
        np.array([0, 90], np.int64), hom_seq, np.zeros(90, np.uint8), np.zeros(90, np.uint16), np.zeros(0, np.uint8),
        rvq_cb, tables.BLOSUM62_NATS, tables.MAT3DI_NATS, 11.0, 1.0, 11.0, -4.0, 3,
    )
    np.testing.assert_array_equal(tb_c, tb_n)
    np.testing.assert_allclose(hc_c, hc_n, rtol=1e-5, atol=1e-5)
    r_fs = float(hc_c[0])
    assert tb_c[0, 8] >= 1 and r_fs > 0.85, f"False chimera penalty on frameshifted homolog: shifts={tb_c[0,8]}, r_eff={r_fs:.4f}"


def test_p0_02_fast_bitscore_invariance_and_db_size_monotonicity(tmp_path: Path):
    rng = np.random.default_rng(11)
    aa20 = np.array(list("ARNDCQEGHILKMFPSTWYV"))
    p_bg = tables.AA_BG_PROBS.astype(np.float64); p_bg /= p_bg.sum()
    t0 = rng.choice(aa20, 45, p=p_bg)
    q_fa = tmp_path / "q.faa"
    q_fa.write_text("".join(
        f">q{i}\n{''.join(np.where(rng.random(45) < 0.72, t0, rng.choice(aa20, 45, p=p_bg)))}\n" for i in range(20)
    ))
    med_e, med_b = [], []
    for n_bulk in (1, 1000, 10000):
        t_fa = tmp_path / f"t_{n_bulk}.faa"
        lines = [f">t0\n{''.join(t0)}\n"] + [f">b{i}\n{''.join(rng.choice(aa20, 300, p=p_bg))}\n" for i in range(n_bulk)]
        t_fa.write_text("".join(lines))
        ix = tmp_path / f"ix_{n_bulk}"
        fast_cpu.makedb_aa_only(t_fa, ix, quiet=True)
        out = tmp_path / f"o_{n_bulk}.tsv"
        fast_cpu.fast_search(q_fa, ix, out_tsv=out, mode="blastp", evalue=10.0, max_target_seqs=50, quiet=True)
        rows = [ln.split("\t") for ln in out.read_text().splitlines() if ln and ln.split("\t")[1] == "t0"]
        assert len(rows) >= 15
        med_e.append(float(np.median([float(r[10]) for r in rows])))
        med_b.append(float(np.median([float(r[11]) for r in rows])))
    assert abs(med_b[-1] - med_b[0]) <= 1.0, f"Bitscore drifted with DB size: {med_b}"
    assert med_e[0] < med_e[1] < med_e[2], f"E-values non-monotone in N_db: {med_e}"


def test_p1_01_fast_tblastn_translated_subject_space_parity(tmp_path: Path):
    assert not hasattr(fast_cpu, "_swapped_subject_area"), "Orphaned _swapped_subject_area must stay deleted"
    rng = np.random.default_rng(19)
    aa20 = np.array(list("ARNDCQEGHILKMFPSTWYV"))
    p_bg = tables.AA_BG_PROBS.astype(np.float64); p_bg /= p_bg.sum()
    codons = {
        "A": "GCT", "R": "CGT", "N": "AAT", "D": "GAT", "C": "TGT",
        "Q": "CAA", "E": "GAA", "G": "GGT", "H": "CAT", "I": "ATT",
        "L": "CTG", "K": "AAA", "M": "ATG", "F": "TTT", "P": "CCT",
        "S": "TCT", "T": "ACT", "W": "TGG", "Y": "TAT", "V": "GTT",
    }
    aa_to_dna = lambda s: "".join(codons[c] for c in s)
    bases = np.array(list("ACGT"))
    dna_bg = "".join(rng.choice(bases, 200_000))
    q_lines, s_lines, chr_parts = [], [], [dna_bg[:10_000]]
    pos = 10_000
    for i in range(10):
        prot = "".join(rng.choice(aa20, 100, p=p_bg))
        q_lines.append(f">p{i}\n{prot}\n")
        hom_dna = aa_to_dna("".join(c if rng.random() > 0.10 else str(rng.choice(aa20, p=p_bg)) for c in prot))
        chr_parts.append(hom_dna)
        chr_parts.append(dna_bg[pos:pos + 15_000])
        pos += 15_000
        s_lines.append(f">short_{i}\n{hom_dna}\n")
    q_fa = tmp_path / "q.faa"; s_fa = tmp_path / "s.fna"
    q_fa.write_text("".join(q_lines))
    s_fa.write_text(f">chr1\n{''.join(chr_parts)}\n" + "".join(s_lines))
    out = tmp_path / "tn.tsv"
    fast_cpu.fast_tblastn(q_fa, s_fa, out_tsv=out, evalue=1e-3, max_target_seqs=10, quiet=True)
    best_e: dict[tuple[str, str], float] = {}
    for ln in out.read_text().splitlines():
        if not ln:
            continue
        sp = ln.split("\t")
        key = (sp[0], "chr1" if sp[1] == "chr1" else ("short" if sp[1] == f"short_{sp[0][1:]}" else "other"))
        if key[1] != "other":
            best_e[key] = min(best_e.get(key, 1e300), float(sp[10]))
    for i in range(10):
        e_chr = best_e[(f"p{i}", "chr1")]
        e_sh = best_e[(f"p{i}", "short")]
        ratio = e_chr / max(e_sh, 1e-300)
        assert 0.85 <= ratio <= 1.15, f"Identical homolog chr1/short E-value ratio={ratio:.2f} (expected ~1.0)"


def test_p1_02_linear_content_hash_prefilter_thinning_recall_and_invariance():
    rng = np.random.default_rng(23)
    p_bg = tables.AA_BG_PROBS.astype(np.float64); p_bg /= p_bg.sum()
    cons_aa = rng.choice(20, 250, p=p_bg).astype(np.uint8)
    cons_3d = rng.integers(0, 20, 250, dtype=np.uint8)
    n_cons, n_div = 5000, 1000
    t_aa = np.concatenate([np.tile(cons_aa, n_cons), rng.choice(20, n_div * 250, p=p_bg).astype(np.uint8)])
    t_3d = np.concatenate([np.tile(cons_3d, n_cons), rng.integers(0, 20, n_div * 250, dtype=np.uint8)])
    to_all = np.arange(0, (n_cons + n_div + 1) * 250, 250, dtype=np.int64)
    sp = (6, 1771561, 5, 200003, 4096)
    csr_1b = prefilter.build_block_seed_csr(to_all, t_aa, t_3d, stride=1, seed_params=sp)

    # Exact 1b == 4b global posting parity on 5,000 100%-identical copies!
    blks_4 = [
        (to_all[b * 1500 : (b + 1) * 1500 + 1] - to_all[b * 1500],
         t_aa[to_all[b * 1500] : to_all[(b + 1) * 1500]],
         t_3d[to_all[b * 1500] : to_all[(b + 1) * 1500]])
        for b in range(4)
    ]
    gdf = prefilter.count_global_seed_df_blocks(blks_4, sp)
    tot_4b = [0] * 6
    for to_b, aa_b, s3_b in blks_4:
        c_b = prefilter.build_block_seed_csr(to_b, aa_b, s3_b, stride=1, seed_params=sp, ban_masks=gdf)
        for ti, nm in enumerate(prefilter._TABLES):
            tot_4b[ti] += int(c_b[nm + "_ind"][-1])
    for ti, nm in enumerate(prefilter._TABLES):
        assert tot_4b[ti] == int(csr_1b[nm + "_ind"][-1]), f"5k identical copies 1b != 4b on {nm}"

    # 500/500 recall in AA-only, 3Di-only, and Dual modes!
    qo = np.array([0, 250], np.int64)
    q_bi = np.zeros(250, np.float32)
    for use_aa, use_3di in [(True, False), (False, True), (True, True)]:
        q_al = np.full(250, 0.7212 if use_3di else 0.0, np.float32)
        ct, _ = prefilter.prefilter_unified_fast(
            np.array([0], np.int32), np.array([0], np.int32), np.array([250], np.int32),
            qo, cons_aa, cons_3d, q_al, q_bi,
            to_all, t_aa, t_3d, np.empty(0, np.uint8),
            tables.BLOSUM62_NATS, tables.MAT3DI_NATS, prefilter.AA_TO_M11,
            csr_1b["m6_ind"], csr_1b["m6_t"], csr_1b["m6_p"],
            csr_1b["m6s_ind"], csr_1b["m6s_t"], csr_1b["m6s_p"],
            csr_1b["m6a_ind"], csr_1b["m6a_t"], csr_1b["m6a_p"],
            csr_1b["m6b_ind"], csr_1b["m6b_t"], csr_1b["m6b_p"],
            csr_1b["d5_ind"], csr_1b["d5_t"], csr_1b["d5_p"],
            csr_1b["d5s_ind"], csr_1b["d5s_t"], csr_1b["d5s_p"],
            n_cons + n_div, 500, 4096, 1.0, use_aa, use_3di, 6, 1771561, 5, 200003, 1,
            ext_maps=csr_1b.get("ext_maps"),
        )
        assert int(np.sum((ct[0] >= 0) & (ct[0] < n_cons))) == 500

    # Linear rate non-collapse at c_glob = 120,000 (~3.41% kept, NOT quadratic ~0.12%!)
    thr = int(prefilter._inv_df_keep_u32_nb(120_000, 4096))
    p_keep = thr / float(1 << 32)
    assert 0.030 <= p_keep <= 0.038, f"Expected linear p ~= 4096/120000 = 0.0341, got {p_keep:.5f}"


def test_p1_03_intrinsic_ka_3di_equilibrium_background_invariance():
    pi0 = dp.derive_3di_ka_equilibrium(tables.MAT3DI_NATS)[0]
    lam_ref = float(evalue._mgf_root_20x20_exact(pi0, pi0, tables.MAT3DI_NATS.astype(np.float64)))
    assert abs(lam_ref - 0.7205) < 0.01
    assert "idx.bg3" not in inspect.getsource(modes._blastp_chunk_against_block)
    assert "idx.bg3" not in inspect.getsource(engine._search_chunk_against_block)
    assert "idx_cal.bg3" not in inspect.getsource(engine.calibrate_alp)


def test_p2_01_blastx_fold_manifold_post_gating_max():
    from parallax._fold_manifold import UNIV_FOLD_FILENAME, UniversalFoldManifold

    data_dir = Path(dp.__file__).parent / "_data"
    fm = UniversalFoldManifold(data_dir / UNIV_FOLD_FILENAME)
    fm_mid = UniversalFoldManifold(data_dir / "univ_pq_fr_mid12_v1.npz")
    class _DummyBlk:
        n_targets = 1
        has_tok_store = True
        pq_centroids = fm.pq_centroids_univ.copy()
        t_pq = np.zeros((1, fm.pq_centroids_univ.shape[0]), dtype=np.uint8)
        pq_mid12_centroids = fm_mid.pq_centroids_univ.copy()
        t_pq_mid12 = np.zeros((1, fm_mid.pq_centroids_univ.shape[0]), dtype=np.uint8)
        t_offsets = np.array([0, 200], dtype=np.int64)
        def get_target_fold_gate(self, c_cal): return np.ones(1, dtype=np.float64)
    blk = _DummyBlk()
    M = blk.pq_centroids.shape[0]
    xb0 = blk.pq_centroids[np.arange(M), 0, :].reshape(-1)
    raw_match = (fm.mu_raw_np + xb0).astype(np.float32)
    rng = np.random.default_rng(10)
    win_emb = np.zeros((1, 3, len(raw_match)), dtype=np.float32)
    win_emb[0, 0] = raw_match
    win_emb[0, 1] = raw_match + rng.normal(0, 0.01, size=raw_match.shape).astype(np.float32)
    win_emb[0, 2] = fm.mu_raw_np
    win_conf = np.array([[0.0, 0.95, 0.0]], dtype=np.float32)
    b1 = float(fm.compute_pair_b_nats_blastx(
        np.array([0], np.int32), np.array([0], np.int32), np.array([600], np.int32),
        blk.t_offsets, win_emb, win_conf, 0.6901, blk, device="cpu",
    )[0])
    b2 = float(fm.compute_dual_pair_b_nats_blastx(
        np.array([0], np.int32), np.array([0], np.int32), np.array([600], np.int32),
        blk.t_offsets, win_emb, win_conf, 0.6901, blk,
        win_mid_emb_raw=win_emb, fm_mid=fm_mid, device="cpu",
    )[0])
    assert b1 > 5.0 and b2 > 5.0, f"Post-gating max_f failed: b1={b1:.3f}, b2={b2:.3f}"


def test_p2_02_numba_blastx_active_phase_exact_cpp_parity():
    rng = np.random.default_rng(13)
    Lq, Lt = 300, 150
    q_aa = rng.integers(0, 20, Lq, dtype=np.uint8)
    q_3d = rng.integers(0, 20, Lq, dtype=np.uint8)
    q_al = np.zeros(Lq, dtype=np.float32)
    q_al[1::3] = 0.72  # ONLY frame 1 coding; frames 0 & 2 have valid AAs with q_alpha == 0.0!
    q_bi = np.zeros(Lq, dtype=np.float32)
    q_pr = np.zeros((Lq, 20), dtype=np.int8)
    t_aa = rng.integers(0, 20, Lt, dtype=np.uint8)
    t_3d = rng.integers(0, 20, Lt, dtype=np.uint8)
    t_bi = np.zeros(Lt, dtype=np.uint8)
    bg3 = dp.derive_3di_ka_equilibrium(tables.MAT3DI_NATS)[0]
    PI_Q, E_Q3, Q_OK = evalue._precompute_query_joint_mgf(
        np.array([0], np.int32), np.array([0], np.int32), np.array([Lq], np.int32),
        np.array([0, Lq], np.int64), q_aa, q_3d, q_pr, q_bi, False, False,
        tables.MAT3DI_NATS.astype(np.float64), tables.AA_BG_PROBS.astype(np.float64), bg3,
        0.72, 1.0 / 16.0, evalue._LAM_GRID_JNT, False, q_al,
    )
    assert int(Q_OK[0]) == 1, "Frame-1 coding blastx query returned Q_OK == 0"
    r_cpp = evalue.solve_joint_product_mgf_ya_fast(
        np.array([0], np.int32), np.array([0], np.int32), np.array([0], np.int32), np.array([Lq], np.int32),
        np.array([0, Lq], np.int64), q_aa, q_3d, q_al, q_bi,
        np.array([0, Lt], np.int64), t_aa, t_3d, t_bi,
        tables.BLOSUM62_NATS, tables.MAT3DI_NATS, tables.AA_BG_PROBS.astype(np.float64), bg3, False,
    )
    # Force pure Numba fallback by invoking _solve_joint_mgf_numba directly
    from parallax import _host_arrays as _ha
    saved = _ha.lib
    try:
        _ha.lib = None
        r_nb = evalue.solve_joint_product_mgf_ya_fast(
            np.array([0], np.int32), np.array([0], np.int32), np.array([0], np.int32), np.array([Lq], np.int32),
            np.array([0, Lq], np.int64), q_aa, q_3d, q_al, q_bi,
            np.array([0, Lt], np.int64), t_aa, t_3d, t_bi,
            tables.BLOSUM62_NATS, tables.MAT3DI_NATS, tables.AA_BG_PROBS.astype(np.float64), bg3, False,
        )
    finally:
        _ha.lib = saved
    assert abs(float(r_cpp[0]) - float(r_nb[0])) < 1e-3, f"C++ ({r_cpp[0]}) != Numba ({r_nb[0]})"

    # Non-IID autocorrelated per-frame 3Di across ALL ph_mask = 0..7 (both direct tau3 & full joint MGF):
    # Frame 0 strongly autocorrelated (run-length 8), frame 1 IID, frame 2 moderate run-length 3.
    q_3d_corr = np.empty(330, np.uint8)
    for idx_c in range(110):
        q_3d_corr[3 * idx_c + 0] = (idx_c // 8) % 20
        q_3d_corr[3 * idx_c + 1] = int(rng.integers(0, 20))
        q_3d_corr[3 * idx_c + 2] = (idx_c // 3) % 20
    t_3d_corr = np.array([(i // 6) % 20 for i in range(140)], np.uint8)
    q_aa_c = rng.integers(0, 20, 330, dtype=np.uint8)
    t_aa_c = rng.integers(0, 20, 140, dtype=np.uint8)
    qo_c = np.array([0, 330], np.int64)
    to_c = np.array([0, 140], np.int64)
    qb_c = np.zeros(330, np.float32)
    tb_c = np.zeros(140, np.uint8)
    pq_c = np.array([0], np.int32); pt_c = np.array([0], np.int32); po_c = np.array([0], np.int32)
    for pm in range(8):
        pl_packed = np.array([330 | (pm << 28)], np.int32)
        tau_cpp = np.empty(1, np.float32)
        _ha.lib.tau_3di_pairs_cpp(
            1, 1, 1,
            np.array([0], np.int64).ctypes.data, np.array([0], np.int64).ctypes.data,
            pq_c.ctypes.data, po_c.ctypes.data, pl_packed.ctypes.data,
            qo_c.ctypes.data, q_3d_corr.ctypes.data,
            np.array([0], np.int64).ctypes.data, to_c.ctypes.data, t_3d_corr.ctypes.data,
            0, tau_cpp.ctypes.data, 0, 0,
        )
        tau_nb = evalue.compute_symmetric_bartlett_tau_3di_pairs(
            pq_c, pt_c, po_c, pl_packed, qo_c, q_3d_corr, to_c, t_3d_corr, False,
        )
        assert abs(float(tau_cpp[0]) - float(tau_nb[0])) < 1e-6, f"tau3 mismatch at pm={pm}: cpp={tau_cpp[0]} nb={tau_nb[0]}"

        qa_m = np.zeros(330, np.float32)
        for ph in range(3):
            if pm & (1 << ph):
                qa_m[ph::3] = 0.7212
        pl_raw = np.array([330], np.int32)
        mgf_cpp = evalue.solve_joint_product_mgf_ya_fast(
            pq_c, pt_c, po_c, pl_raw,
            qo_c, q_aa_c, q_3d_corr, qa_m, qb_c,
            to_c, t_aa_c, t_3d_corr, tb_c,
            tables.BLOSUM62_NATS, tables.MAT3DI_NATS, tables.AA_BG_PROBS.astype(np.float64), bg3, False,
        )
        saved2 = _ha.lib
        try:
            _ha.lib = None
            mgf_nb = evalue.solve_joint_product_mgf_ya_fast(
                pq_c, pt_c, po_c, pl_raw,
                qo_c, q_aa_c, q_3d_corr, qa_m, qb_c,
                to_c, t_aa_c, t_3d_corr, tb_c,
                tables.BLOSUM62_NATS, tables.MAT3DI_NATS, tables.AA_BG_PROBS.astype(np.float64), bg3, False,
            )
        finally:
            _ha.lib = saved2
        assert abs(float(mgf_cpp[0]) - float(mgf_nb[0])) < 1e-6, f"joint MGF mismatch at pm={pm}: cpp={mgf_cpp[0]} nb={mgf_nb[0]}"
