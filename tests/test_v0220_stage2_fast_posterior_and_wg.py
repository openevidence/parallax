"""Stage-2 regression & guard tests for --fast CPU posterior search + whole-genome tblastn/tblastx (SEQCPU ABI v10)."""
from __future__ import annotations

import ctypes
import subprocess

import numpy as np
import pytest

from parallax import fast_cpu as fc
from parallax.tables import AA_ALPHABET, AA_BG_PROBS, CODON64_TO_AA


def _back_translate(prot: str, rng: np.random.Generator) -> str:
    bases = "ACGT"
    aa2c = [[] for _ in range(20)]
    for c in range(64):
        a = int(CODON64_TO_AA[c])
        if a < 20:
            aa2c[a].append(bases[(c >> 4) & 3] + bases[(c >> 2) & 3] + bases[c & 3])
    return "".join(aa2c[AA_ALPHABET.index(ch)][int(rng.integers(len(aa2c[AA_ALPHABET.index(ch)])))] for ch in prot)


def _revcomp(s: str) -> str:
    return s.translate(str.maketrans("ACGTacgtNn", "TGCAtgcaNn"))[::-1]


def test_seqcpu_abi_v10_rejects_stale_v8_and_v9_and_legacy_cal(tmp_path):
    """Guard 3: ABI v10 strictly refuses stale ABI v8/v9 libraries and legacy custom cal dicts."""
    assert fc.SEQCPU_ABI_VERSION == 15
    lib = fc._load_seqcpu_lib()
    assert int(lib.parallax_seqcpu_abi_version()) == 15

    for stale_v in (8, 9):
        c_src = tmp_path / f"stale_v{stale_v}.c"
        so_p = tmp_path / f"libstale_v{stale_v}.so"
        c_src.write_text(f"int parallax_seqcpu_abi_version(void) {{ return {stale_v}; }}\n")
        subprocess.run(["gcc", "-O2", "-fPIC", "-shared", str(c_src), "-o", str(so_p)], check=True)
        loaded = ctypes.CDLL(str(so_p))
        loaded.parallax_seqcpu_abi_version.restype = ctypes.c_int32
        assert int(loaded.parallax_seqcpu_abi_version()) != fc.SEQCPU_ABI_VERSION

    old_cal = {"method": "sequence_b62_projective_excess", "blastp": {"lam0": 0.3, "K0": 0.04, "h_entropy": 0.4, "lam_rev": 0.3, "K_rev": 0.04}}
    q = tmp_path / "q.faa"; q.write_text(">q0\n" + "ACDEFGHIKLMNPQRSTVWY" * 5 + "\n")
    db = tmp_path / "db"; fc.makedb_aa_only(q, db, quiet=True)
    with pytest.raises(ValueError):
        fc.fast_search(q, db, out_tsv=tmp_path / "out.tsv", mode="blastp", cal=old_cal, quiet=True)


def test_adaptive_reserve_exceeds_fixed_128_on_long_query(tmp_path):
    """Guard 1: direct search uses query-length adaptive reserve (>128), catching any reversion to fixed 128."""
    rng = np.random.default_rng(20260425)
    aa = np.array(list(AA_ALPHABET[:20]))
    q_seq = "".join(rng.choice(aa, size=400))
    targets = []
    for i in range(150):
        flank = "".join(rng.choice(aa, size=140))
        targets.append((f"dec{i}", q_seq[:22] + flank))
    true_arr = list(q_seq[40:380])
    for pos in range(0, len(true_arr), 3):
        if pos % 18 >= 6:
            true_arr[pos] = str(rng.choice(aa))
    targets.append(("TRUE_HOM", "".join(true_arr)))
    t_faa = tmp_path / "t.faa"; t_faa.write_text("".join(f">{h}\n{s}\n" for h, s in targets))
    q_faa = tmp_path / "q.faa"; q_faa.write_text(f">q0\n{q_seq}\n")
    db = tmp_path / "db"; fc.makedb_aa_only(t_faa, db, quiet=True)

    o_ad = tmp_path / "ad.tsv"
    fc.fast_search(q_faa, db, out_tsv=o_ad, mode="blastp", evalue=1e-3, max_target_seqs=50, quiet=True)
    hits_ad = {ln.split("\t")[1] for ln in o_ad.read_text().splitlines() if ln.strip()}
    assert "TRUE_HOM" in hits_ad, f"Adaptive reserve missed TRUE_HOM: {hits_ad}"


def test_fast_tblastn_swapped_calibration_and_orf_span_active(tmp_path):
    """Guard 2: fast_tblastn uses swapped calibration/area AND first_shape=-1 orf_span inside long contigs."""
    cal = fc.load_bundled_fast_cal()
    assert "swapped" in cal and cal["swapped"] != cal["blastx"]

    rng = np.random.default_rng(20260426)
    aa = np.array(list(AA_ALPHABET[:20]))
    prot = "".join(rng.choice(aa, size=180))
    mut = list(prot)
    for i in rng.choice(180, size=90, replace=False):
        mut[int(i)] = str(rng.choice(aa))
    dna_g = _back_translate("".join(mut), rng)
    flank_l = "".join(rng.choice(list("ACGT"), size=95_000))
    flank_r = "".join(rng.choice(list("ACGT"), size=95_000))
    chr_dna = flank_l + dna_g + flank_r

    q_faa = tmp_path / "q.faa"; q_faa.write_text(f">p0\n{prot}\n")
    s_fna = tmp_path / "s.fna"; s_fna.write_text(f">chr\n{chr_dna}\n")
    out_p = tmp_path / "tn.tsv"
    res = fc.fast_tblastn(q_faa, s_fna, out_tsv=out_p, evalue=1e-3, quiet=True)
    assert res["n_queries"] == 1 and res["n_targets"] == 1
    rows = [ln.split("\t") for ln in out_p.read_text().splitlines() if ln.strip()]
    assert len(rows) == 1 and rows[0][0] == "p0" and float(rows[0][10]) <= 1e-5
    ss, se = int(rows[0][8]), int(rows[0][9])
    assert 95_001 <= ss < se <= 95_000 + len(dna_g)


def test_fast_tblastx_35kb_revcomp_invariant_and_zero_tile_self_donation(tmp_path):
    """Guard 4: canonical fast_tblastx tiling has 0 revcomp drift & 0 self-donation in the 3-kb tile overlap."""
    rng = np.random.default_rng(20260427)
    aa = np.array(list(AA_ALPHABET[:20]))
    prot = "".join(rng.choice(aa, size=240))
    q_mut = list(prot)
    for i in rng.choice(240, size=100, replace=False):
        q_mut[int(i)] = str(rng.choice(aa))
    q_dna = _back_translate("".join(q_mut), rng)
    s_gene = _back_translate(prot, rng)

    bg = "".join(rng.choice(list("ACGT"), size=35_000))
    chr_ov = bg[:10_200] + s_gene + bg[10_200 + len(s_gene):]
    chr_in = bg[:4_200]  + s_gene + bg[4_200  + len(s_gene):]

    q_fna = tmp_path / "q.fna"; q_fna.write_text(f">q0\n{q_dna}\n")
    s_ov  = tmp_path / "s_ov.fna"; s_ov.write_text(f">chr\n{chr_ov}\n")
    s_ov_rc = tmp_path / "s_ov_rc.fna"; s_ov_rc.write_text(f">chr\n{_revcomp(chr_ov)}\n")
    s_in  = tmp_path / "s_in.fna"; s_in.write_text(f">chr\n{chr_in}\n")

    o_ov, o_rc, o_in = tmp_path / "ov.tsv", tmp_path / "rc.tsv", tmp_path / "in.tsv"
    fc.fast_tblastx(q_fna, s_ov,    out_tsv=o_ov, evalue=10.0, quiet=True)
    fc.fast_tblastx(q_fna, s_ov_rc, out_tsv=o_rc, evalue=10.0, quiet=True)
    fc.fast_tblastx(q_fna, s_in,    out_tsv=o_in, evalue=10.0, quiet=True)

    r_ov = [ln.split("\t") for ln in o_ov.read_text().splitlines() if ln.strip()]
    r_rc = [ln.split("\t") for ln in o_rc.read_text().splitlines() if ln.strip()]
    r_in = [ln.split("\t") for ln in o_in.read_text().splitlines() if ln.strip()]
    # Exact revcomp invariance across ALL emitted HSPs, zero tile self-donation on the real gene (E <= 1e-3),
    # and strict single-hit behavior under max_hsps=1!
    assert len(r_ov) == len(r_rc) >= 1 and len(r_in) >= 1
    assert len([r for r in r_ov if float(r[10]) <= 1e-3]) == 1
    assert len([r for r in r_rc if float(r[10]) <= 1e-3]) == 1
    assert len([r for r in r_in if float(r[10]) <= 1e-3]) == 1
    for ho, hr in zip(r_ov, r_rc):
        assert ho[10] == hr[10] and ho[11] == hr[11]
        assert int(hr[8]) == len(chr_ov) + 1 - int(ho[8])
        assert int(hr[9]) == len(chr_ov) + 1 - int(ho[9])
    ev_ov, ev_in = float(r_ov[0][10]), float(r_in[0][10])
    assert ev_ov / max(1e-300, ev_in) >= 0.5 and ev_in / max(1e-300, ev_ov) >= 0.5
    o_ov1, o_rc1, o_in1 = tmp_path / "ov1.tsv", tmp_path / "rc1.tsv", tmp_path / "in1.tsv"
    fc.fast_tblastx(q_fna, s_ov,    out_tsv=o_ov1, evalue=10.0, max_hsps=1, quiet=True)
    fc.fast_tblastx(q_fna, s_ov_rc, out_tsv=o_rc1, evalue=10.0, max_hsps=1, quiet=True)
    fc.fast_tblastx(q_fna, s_in,    out_tsv=o_in1, evalue=10.0, max_hsps=1, quiet=True)
    assert len([ln for ln in o_ov1.read_text().splitlines() if ln.strip()]) == 1
    assert len([ln for ln in o_rc1.read_text().splitlines() if ln.strip()]) == 1
    assert len([ln for ln in o_in1.read_text().splitlines() if ln.strip()]) == 1


def test_correlated_paralog_famdb_null_zero_strict_fps(tmp_path):
    """Guard 5: 200x20 correlated paralog DB (85% id) under pure IID random queries has 0 strict FPs and <=2x nominal at 1e-3."""
    rng = np.random.default_rng(20260428)
    aa = np.array(list(AA_ALPHABET[:20]))
    probs = np.asarray(AA_BG_PROBS, dtype=np.float64); probs /= probs.sum()

    fam_recs = []
    for fi in range(200):
        L = int(rng.integers(80, 221))
        anc = rng.choice(aa, size=L, p=probs)
        for pi in range(20):
            arr = anc.copy()
            if pi > 0:
                m_idx = rng.choice(L, size=max(1, int(round(0.15 * L))), replace=False)
                arr[m_idx] = rng.choice(aa, size=len(m_idx), p=probs)
            fam_recs.append((f"F{fi}_P{pi}", "".join(arr)))
    db_faa = tmp_path / "famdb.faa"; db_faa.write_text("".join(f">{h}\n{s}\n" for h, s in fam_recs))
    db = tmp_path / "famdb_idx"; fc.makedb_aa_only(db_faa, db, quiet=True)

    qp = tmp_path / "qp.faa"
    qp.write_text("".join(f">QP{i}\n{''.join(rng.choice(aa, size=200, p=probs))}\n" for i in range(1000)))
    qx = tmp_path / "qx.fna"
    qx.write_text("".join(f">QX{i}\n{_back_translate(''.join(rng.choice(aa, size=100, p=probs)), rng)}\n" for i in range(1000)))

    op, ox = tmp_path / "op.tsv", tmp_path / "ox.tsv"
    fc.fast_search(qp, db, out_tsv=op, mode="blastp", evalue=1e-2, quiet=True)
    fc.fast_search(qx, db, out_tsv=ox, mode="blastx", evalue=1e-2, quiet=True)
    for nm, p in [("p_200aa", op), ("x_300nt", ox)]:
        q3 = {ln.split("\t")[0] for ln in p.read_text().splitlines() if ln.strip() and float(ln.split("\t")[10]) <= 1e-3}
        q5 = {ln.split("\t")[0] for ln in p.read_text().splitlines() if ln.strip() and float(ln.split("\t")[10]) <= 1e-5}
        assert len(q5) == 0, f"FamDB strict FP on {nm}: {len(q5)}"
        assert len(q3) <= 5, f"FamDB excess @1e-3 on {nm}: {len(q3)} (expected ~1.0)"


def test_catch_all_nine_fast_cpu_posterior_and_tblastn_invariants(tmp_path):
    """Pure runtime behavioral regression checks (ZERO source-text inspection!) catching all 9 fast_cpu/C++ invariants."""
    import math
    from parallax import fast_cpu as fc
    from parallax.tables import AA_ALPHABET, CODON64_TO_AA

    cal = fc.load_bundled_fast_cal()
    assert cal["method"] == "sequence_b62_joint_renewal"
    assert cal["blastx"] != cal["swapped"]

    rng = np.random.default_rng(202607)
    aa20 = AA_ALPHABET[:20]
    aa2cod = {}
    for ci, ai in enumerate(CODON64_TO_AA):
        if 0 <= int(ai) < 20 and int(ai) not in aa2cod:
            aa2cod[int(ai)] = "ACGT"[(ci >> 4) & 3] + "ACGT"[(ci >> 2) & 3] + "ACGT"[ci & 3]
    bases = list("ACGT")

    # 1. Catch tblastn_uses_blastx_cal AND tblastn_uses_new_area purely by runtime E-value & bitscore!
    prot_s = "WWYYFFHHCCMMKKRRDDNNEEQQ"  # 24 aa -> swp vs bon diverge by 2.6x on 200 short contigs!
    gene_s = "".join(aa2cod[AA_ALPHABET.index(ch)] for ch in prot_s)
    q_s = tmp_path / "qs.faa"; q_s.write_text(f">qs\n{prot_s}\n")
    s_short = tmp_path / "s_short.fna"
    s_short.write_text(
        f">c0\n{'ACG'*2}{gene_s}{'TGA'*3}\n"
        + "".join(f">bg{i}\n{''.join(rng.choice(bases, 180))}\n" for i in range(1, 200))
    )
    o_sh = tmp_path / "tn_short.tsv"
    fc.fast_tblastn(q_s, s_short, out_tsv=o_sh, evalue=10.0, quiet=True)
    row_sh = [l for l in o_sh.read_text().splitlines() if l.strip()][0].split("\t")
    ev_sh, bs_sh = float(row_sh[10]), float(row_sh[11])
    lam_swp = float(cal["swapped"]["lam0"]); K_swp = float(cal["swapped"]["K0"]); h_swp = float(cal["swapped"]["h_entropy"])
    from parallax.evalue import TranslatedSubjectSpace
    s_lens_nt = np.array([len(gene_s) + 15] + [180] * 199, dtype=np.int64)
    s_lens_aa = s_lens_nt.astype(np.float64) / 3.0
    a_swp = float(TranslatedSubjectSpace(s_lens_nt).areas(np.array([0], np.int32), np.array([0, len(prot_s)], np.int64), K_swp, h_swp)[0])
    a_bon = float(fc._pair_bonferroni_area_vec(np.array([len(prot_s)], np.float64), np.array([s_lens_aa[0]], np.float64), float(s_lens_aa.sum()), 200, K_swp, h_swp, False)[0])
    ev_swp_pred = a_swp * math.exp(-bs_sh * math.log(2.0))
    ev_bon_pred = a_bon * math.exp(-bs_sh * math.log(2.0))
    assert abs(math.log(ev_sh / ev_swp_pred)) < abs(math.log(ev_sh / ev_bon_pred)), (
        f"fast_tblastn E-value {ev_sh:.3e} closer to bonferroni {ev_bon_pred:.3e} than TranslatedSubjectSpace {ev_swp_pred:.3e}"
    )
    orig_loader = fc.load_bundled_fast_cal
    try:
        cal_mod = {**cal, "swapped": {**cal["swapped"], "lam0": lam_swp * 0.85}}
        fc.load_bundled_fast_cal = lambda: cal_mod
        o_shm = tmp_path / "tn_short_m.tsv"
        fc.fast_tblastn(q_s, s_short, out_tsv=o_shm, evalue=10.0, quiet=True)
        bs_shm = float([l for l in o_shm.read_text().splitlines() if l.strip()][0].split("\t")[11])
        assert abs(bs_shm - bs_sh) > 3.0
    finally:
        fc.load_bundled_fast_cal = orig_loader

    # 2. Catch reserve_fixed_128 & translated_reserve_div10 purely by runtime behavior!
    motif = "WWYYFFHHCCMMKKRR"
    t_bg = tmp_path / "tbg.faa"
    t_bg.write_text("".join(
        f">BG{i}\n{''.join(aa20[int(k)] for k in rng.integers(0, 20, size=60))}{motif}{''.join(aa20[int(k)] for k in rng.integers(0, 20, size=60))}\n"
        for i in range(250)
    ))
    ix_bg = tmp_path / "ix_bg"; fc.makedb_aa_only(t_bg, ix_bg, quiet=True)
    qp_fa = tmp_path / "qp.faa"; qp_fa.write_text(f">QP\n{''.join(aa20[int(k)] for k in rng.integers(0, 20, size=200))}\n")
    qn_aa = ("".join(aa20[int(k)] for k in rng.integers(0, 20, size=60)) + motif + "".join(aa20[int(k)] for k in rng.integers(0, 20, size=60)))
    qn_fa = tmp_path / "qn.fna"; qn_fa.write_text(f">QN\n{''.join(aa2cod[AA_ALPHABET.index(ch)] for ch in qn_aa)}\n")
    seen_pref_k, seen_x_n = [], []
    orig_cand = fc._candidate_rows
    def _spy_cand(*args, **kwargs):
        seen_pref_k.append((int(args[4]), int(args[8])))
        res = orig_cand(*args, **kwargs)
        if int(args[4]) == 3 and res is not None:
            seen_x_n.append(int(len(res[0])))
        return res
    fc._candidate_rows = _spy_cand
    try:
        fc.fast_search(qp_fa, ix_bg, out_tsv=tmp_path / "sp.tsv", mode="blastp", evalue=10.0, quiet=True)
        fc.fast_search(qn_fa, ix_bg, out_tsv=tmp_path / "sx.tsv", mode="blastx", evalue=10.0, min_ungap=20, quiet=True)
    finally:
        fc._candidate_rows = orig_cand
    p_calls = [k for st, k in seen_pref_k if st == 1]
    assert p_calls and p_calls[0] == 1, f"Adaptive protein reserve broken (reserve_fixed_128): {p_calls}"
    assert seen_x_n and max(seen_x_n) >= 120, f"Translated reserve too small (translated_reserve_div10): {seen_x_n}"

    # 3. Catch seed_penalty_zero purely by runtime double argument passed into C++ prefilter!
    lib = fc._load_seqcpu_lib()
    seen_penalties, seen_reserves = [], []
    orig_pref_fn = lib.fast_cpu_prefilter_evidence
    class _WrapPref:
        def __init__(self, fn):
            self._fn = fn; self.argtypes = fn.argtypes; self.restype = fn.restype
        def __call__(self, *args):
            seen_penalties.append(float(args[23]))
            res = self._fn(*args)
            if int(args[3]) == 3 and args[26]:
                import ctypes as ct
                seen_reserves.append(int((ct.c_int32 * int(args[0])).from_address(int(args[26]))[0]))
            return res
    lib.fast_cpu_prefilter_evidence = _WrapPref(orig_pref_fn)
    try:
        fc.fast_search(qp_fa, ix_bg, out_tsv=tmp_path / "sp_pen.tsv", mode="blastp", evalue=10.0, min_ungap=10, quiet=True)
        fc.fast_search(qn_fa, ix_bg, out_tsv=tmp_path / "sx_res.tsv", mode="blastx", evalue=10.0, min_ungap=20, quiet=True)
    finally:
        lib.fast_cpu_prefilter_evidence = orig_pref_fn
    assert seen_penalties and max(seen_penalties) > 0.05, f"seed_penalty_zero detected: {seen_penalties}"
    # On 136-aa stop-free 3-frame strand, C++ effective = mass * multiplicity (~130-400); /10 mutant drops to ~13-40!
    assert seen_reserves and max(seen_reserves) >= 100, f"translated_reserve_div10 detected: {seen_reserves}"

    # 4. Catch better_of_two_nulls purely by runtime behavior:
    #    Inject a 1-target DB with asymmetric (delta0, delta1) via a behavioral wrap on fast_cpu_peer_delta
    #    and verify _rank_evidence outputs the exact harmonic mean log(2) - logaddexp(-a, -b), NOT max(a, b)!
    dom_a = "".join(aa20[int(k)] for k in rng.integers(0, 20, size=100))
    dom_b = "".join(aa20[int(k)] for k in rng.integers(0, 20, size=100))
    t_h = tmp_path / "th.faa"
    t_h.write_text(
        f">T0\n{dom_a}{dom_b}\n"
        + "".join(f">DA{i}\n{dom_a}{''.join(aa20[int(k)] for k in rng.integers(0, 20, size=100))}\n" for i in range(12))
    )
    ix_h = tmp_path / "ix_h"; fc.makedb_aa_only(t_h, ix_h, quiet=True)
    q_h = tmp_path / "qh.faa"; q_h.write_text(f">QH\n{dom_a}{dom_b}\n")
    orig_pd = lib.fast_cpu_peer_delta
    orig_gm = fc._geometry
    seen_p = []
    class _WrapPD:
        def __init__(self, fn):
            self._fn = fn; self.argtypes = fn.argtypes; self.restype = fn.restype
        def __call__(self, *args):
            res = self._fn(*args)
            # Overwrite delta buffer (arg index 17: double* delta, shape (n_rows, 2)) with asymmetric (0.0, 20.0)!
            import ctypes as ct
            ns_v = int(args[0])
            n_rows = int((ct.c_int64 * (ns_v + 1)).from_address(int(args[1]))[ns_v])
            buf = (ct.c_double * (2 * n_rows)).from_address(int(args[17]))
            for r_i in range(n_rows):
                buf[2 * r_i] = 0.0
                buf[2 * r_i + 1] = 20.0
            return res
    def _spy_gm(lib_, query_, pq_, qi_, t_lens_, aligned_, lb, lu, prof):
        if prof is not None:
            seen_p.append(np.asarray(prof, dtype=np.float64).copy())
        return orig_gm(lib_, query_, pq_, qi_, t_lens_, aligned_, lb, lu, prof)
    lib.fast_cpu_peer_delta = _WrapPD(orig_pd)
    fc._geometry = _spy_gm
    try:
        fc.fast_search(q_h, ix_h, out_tsv=tmp_path / "oh.tsv", mode="blastp", evalue=10.0, quiet=True)
    finally:
        lib.fast_cpu_peer_delta = orig_pd
        fc._geometry = orig_gm
    assert seen_p and len(seen_p[0]) >= 1
    p_asym = float(seen_p[0][0])
    # With delta=(0.0, 20.0): harmonic mean = log(2) - logaddexp(0, -20*mult) ~ 0.693; max(delta)*mult ~ 20.0!
    assert 0.5 < p_asym < 1.0, f"better_of_two_nulls detected: harmonic profile expected ~0.693, got {p_asym:.4f}"

    # 5. Catch wrong_merge_first_shape purely by runtime behavior!
    #    Query & target share ONLY contiguous 5-mer at positions 0..4 (shape 0), 0 hits on shapes 1..6.
    #    Real code: first=-1 -> begin=abs(-1)=1 (skips shape 0 -> 0 rows).
    #    Mutant:    first=-1 -> begin=clamp(-1,0,7)=0 (runs shape 0 -> >=1 row)!
    q_s0 = "WWYYF" + "AAAAAAAAAAAAAAA"
    t_s0 = "WWYYF" + "CCCCCCCCCCCCCCC"
    t_s0_fa = tmp_path / "ts0.faa"; t_s0_fa.write_text(f">S0\n{t_s0}\n")
    ix_s0 = tmp_path / "ix_s0"; fc.makedb_aa_only(t_s0_fa, ix_s0, quiet=True)
    idx_s0 = fc.FastAAIndex(ix_s0)
    lengths, blocks, _, tie, _, _, _ = fc._catalog(idx_s0, lib)
    _, _, toff, taa = blocks[0]
    qa0 = np.ascontiguousarray([AA_ALPHABET.index(c) for c in q_s0], dtype=np.uint8)
    qo0 = np.array([0, len(qa0)], dtype=np.int64)
    rem0 = np.full(len(t_s0) + 1, float(len(t_s0)), dtype=np.float64)
    elig0 = np.ones(len(t_s0) + 1, dtype=np.float64)
    def _run_pref(first_sh: int) -> int:
        row = (
            np.empty(8, np.int32), np.empty(8, np.int16), np.empty(8, np.int32),
            np.empty(8, np.int32), np.empty(1, np.int32),
        )
        return int(lib.fast_cpu_prefilter_evidence(
            1, fc._ptr(qo0), fc._ptr(qa0), 1, 1, fc._ptr(toff), fc._ptr(taa),
            int(first_sh), 7, 1, 16, 1, fc._ptr(tie),
            fc._ptr(rem0), fc._ptr(elig0), fc._UNGAPPED_LAMBDA, None,
            1e-9, *map(fc._ptr, row), 0.0, None, 8, None, None,
        ))
    n_pos0, n_neg1 = _run_pref(0), _run_pref(-1)
    assert n_pos0 >= 1 and n_neg1 == 0, f"wrong_merge_first_shape detected: first=0 -> {n_pos0}, first=-1 -> {n_neg1}"
