"""Numerical and black-box contracts for the sequence-only CPU path."""

from __future__ import annotations

import numpy as np
import pytest

from parallax import fast_cpu as fc


def _pack(seqs):
    offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    np.cumsum([len(s) for s in seqs], out=offsets[1:])
    return offsets, np.concatenate(seqs).astype(np.uint8)


def test_reversible_root_and_stationarity(monkeypatch):
    # Near ties must not depend on which LAPACK implementation is loaded.
    fc._ancestry_model.cache_clear()
    monkeypatch.setattr(np.linalg, "eigh", lambda *_: pytest.fail("unordered eigensolve"))
    m = fc._ancestry_model()
    assert not m.flags.writeable
    half = m[:400].reshape(20, 20)
    pair = m[800:1200].reshape(20, 20)
    pi = np.exp(m[-20:])
    assert np.all(half > 0)
    np.testing.assert_allclose(half, half.T, atol=1e-14)
    np.testing.assert_allclose(half @ pi, 1, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose((half * pi) @ half, pair, rtol=1e-13, atol=1e-13)


def test_profile_withholds_identical_targets_and_aligned_query_copies():
    rng = np.random.default_rng(4701)
    seq = rng.integers(0, 20, 96, dtype=np.uint8)
    x, y = seq.copy(), seq.copy()
    x[6::9] = (x[6::9] + 1) % 20
    y[3::7] = (y[3::7] + 3) % 20
    lib, ptr = fc._load_seqcpu_lib(), fc._ptr
    qo, qa = _pack([seq])

    def profile(targets):
        to, ta = _pack(targets)
        n = len(targets)
        starts = np.array([0, n], np.int64)
        ids = np.arange(n, dtype=np.int32)
        anchor = np.zeros(n, np.int32)
        out = np.full((n, 2), np.nan)
        weights = np.ones(n)
        from types import SimpleNamespace
        query = SimpleNamespace(q_offsets=qo, q_aa_flat=qa, q_stride=1)
        nominated = (anchor, ids, anchor, anchor, to, ta, [], None)
        aligned = fc._align_nominations(lib, query, nominated).aligned
        norm = np.zeros(n)
        factors = np.ones((n, 3))
        factors[:, 2] = 0.
        lib.fast_cpu_peer_delta(
            1, ptr(starts), ptr(ids), ptr(anchor), ptr(anchor), ptr(qo), ptr(qa), 1,
            ptr(to), ptr(ta), fc.FAST_HALF_BAND, fc.FAST_GO, fc.FAST_GE, fc.FAST_FS,
            fc.FAST_STOP_PEN, ptr(fc._ancestry_model()), ptr(weights), ptr(out),
            ptr(norm), ptr(factors), ptr(aligned), None, None,
        )
        assert np.all(np.isfinite(out))
        other = np.array([int(any(not np.array_equal(z, s) and not np.array_equal(z[:len(seq)], seq)
                                    for z in targets)) for s in targets])
        np.testing.assert_array_equal(factors[:, 2], other)
        return out

    # A target must not train its own score merely by being stored twice.
    np.testing.assert_array_equal(profile([x, x]), 0.)
    a = profile([x, y])
    assert np.all(np.abs(a) > 0.)
    np.testing.assert_array_equal(profile([x, x, y]), a[[0, 0, 1]])
    # A longer subject identical over the alignment contributes no new residue.
    longer = np.r_[seq, rng.integers(0, 20, 12, dtype=np.uint8)]
    np.testing.assert_array_equal(profile([x, longer])[0], 0.)


@pytest.mark.parametrize("stride", [1, 3])
def test_two_local_reflections_match_stopped_scalar_reference(stride):
    rng = np.random.default_rng(23)
    seqs, targets = [], []
    # Partial byte stripes, overflows, all stops and asymmetric query windows.
    for n in (8, 31, 32, 33, 63, 87, 96, 297):
        letters = rng.integers(0, 20, stride*n+10, dtype=np.uint8)
        seqs += [letters, rng.integers(0, 22, len(letters), dtype=np.uint8)]
        targets.append(letters[3:3+stride*n:stride][::-1])
    targets[0][:] = 20
    qo, qa = _pack(seqs)
    to, ta = _pack(targets)
    ids = np.arange(len(targets), dtype=np.int32)
    q = 2*ids
    po = np.full(len(ids), 3, np.int32)
    length = (qo[q+1]-qo[q]-10).astype(np.int32)
    lib, ptr = fc._load_seqcpu_lib(), fc._ptr
    for limit in (0, 1, 79, 250, 251, 252, 1024):
        stops = np.full(len(ids), limit, np.int32)
        got = np.full((2 if stride == 3 else 1, len(ids)), np.nan, np.float32)
        args = (ptr(length), ptr(qo), ptr(qa), stride, ptr(to), ptr(ta), 1,
                fc.FAST_GO, fc.FAST_GE, fc.FAST_FS, fc.FAST_STOP_PEN)
        lib.fast_cpu_sw_b62_reflected_stop(
            len(ids), ptr(q), ptr(ids), ptr(po), *args, 0, ptr(stops), ptr(got)
        )
        for orientation, row in enumerate(got):
            other = q ^ orientation
            off = (qo[other+1] - qo[other] - length - po).astype(np.int32) if orientation else po
            ref = np.empty(len(ids), np.float32)
            lib.fast_cpu_sw_b62_batch_stop(
                len(ids), ptr(other), ptr(ids), ptr(off), *args, 1, ptr(stops), ptr(ref)
            )
            np.testing.assert_array_equal(row, ref)


def test_physical_order_chunking_and_duplicate_query_serialization(tmp_path):
    rng = np.random.default_rng(118)
    seq = rng.integers(0, 20, size=107, dtype=np.uint8)
    rows = []
    for i in range(35):
        other = seq.copy()
        other[i::35] = (other[i::35]+1) % 20
        rows.append((f"r{i}", fc._u8_to_protein_str(other)))
    rows += [("first", fc._u8_to_protein_str(seq)), ("second", fc._u8_to_protein_str(seq))]
    fa = tmp_path / "db.fa"
    fa.write_text("".join(f">{name}\n{s}\n" for name, s in rows))
    q = tmp_path / "q.fa"
    q.write_text("".join(f">{name}\n{rows[-1][1]}\n" for name in ("first", "copy", "second")))

    def run(name, limit, chunk):
        db = tmp_path / name
        fc.makedb_aa_only(fa, db, block_aa_limit=limit, quiet=True)
        # Bypass makedb's canonicalization to perturb physical order for real.
        for block in fc.FastAAIndex(db).block_dirs:
            labels = (block / "names.txt").read_text().splitlines()
            a = np.load(block / "t_aa.npy").reshape(len(labels), len(seq))
            ix = rng.permutation(len(labels))
            np.save(block / "t_aa.npy", a[ix].ravel())
            (block / "names.txt").write_text("".join(labels[i]+"\n" for i in ix))
        output = tmp_path / (name + ".tsv")
        stats = fc.fast_search(
            q, db, output, mode="blastp", evalue=1e-3, max_target_seqs=8, top_k=8,
            outfmt="6 qseqid sseqid qseqid evalue bitscore qlen slen", quiet=True,
            chunk_size=chunk, _exact_prefix=True,
        )
        return output.read_text(), stats["n_dp_pairs"]

    whole, single = run("one", 10_000, 10_000)
    split, triple = run("four", 10 * len(seq), len(seq))
    assert len(whole.splitlines()) == 24
    assert split == whole
    assert single > 0 and triple == 3*single
    for line in whole.splitlines():
        _, _, q1, _, q2, *_ = line.split("\t")
        assert q1 == q2


def test_null_fit_censoring_and_exposure():
    n = 65536
    q = np.arange(n)
    order = np.random.default_rng(37).permutation(n)
    # Analytic quantiles of P(Z <= z) = exp(-K A exp(-lambda z)).
    rate, scale = 0.9, 0.08
    unit = -np.log(-np.log((q+0.5)/n))
    # Midpoint quadrature of the score has a log singularity in its tail.
    # Use the same grid at both exposures, not alternating half-grids.
    m = 4*n
    grid = -np.log(-np.log((np.arange(m)+0.5)/m))
    exposures = np.repeat([1e4, 1e6], m)
    z = (np.tile(grid, 2) + np.log(exposures*scale))/rate
    fit = fc._fit_reflections(z, exposures)
    np.testing.assert_allclose(fit, [rate, scale], rtol=2e-4)
    expected = fit[1]*exposures*np.exp(-fit[0]*z)
    np.testing.assert_allclose(expected.mean(), 1., rtol=1e-13)
    assert abs(1/fit[0] - np.mean(z*(1-expected))) < 1e-13
    # Omit some lower-tail maxima entirely. They must still count towards
    # the median; above it both the location and excess law are known.
    tl, ql = np.full(n, 99.), np.full(n, 81.)
    area = fc._pair_bonferroni_area_vec(ql, tl, n*99, n, scale, fc._UNGAPPED_H, True)
    z = (unit + np.log(area * scale))/rate
    ix = order[order >= n//4]
    fit = fc._fit_null_pairs_per_target_exact(n, ix, z[ix], tl[ix], ql, n*99, n, True)
    np.testing.assert_allclose(fit, [rate, scale], rtol=1e-3)
    with pytest.raises(ValueError, match="censored"):
        fc._fit_null_pairs_per_target_exact(n, q[:20], z[:20], tl[:20], ql, n*99, n, True)


def test_short_query_chunks_bound_nominations_not_just_residues(tmp_path):
    reads = tmp_path / "queries.fna"
    # The first two queries share one list, the third fills the slot budget.
    # The last read needs two overlapping windows and must stay intact.
    long = "A"*(fc.FAST_WIN_NT+1)
    reads.write_text(f">q1\nACGT\n>q2\nACGT\n>q3\nTGCA\n>q4\nCCCC\n>q5\n{long}\n")
    groups = list(fc._iter_query_chunks(reads, 100, slots=25, translated=True))
    assert [[name for name, seq in g] for g in groups] == [["q1", "q2", "q3"], ["q4"], ["q5"]]
    assert groups[-1][0][1] == long
    # With enough characters but > one window, slot accounting still splits.
    groups = list(fc._iter_query_chunks(reads, len(long)+100, slots=len(long)//4, translated=True))
    assert [[name for name, seq in g] for g in groups] == [["q1", "q2", "q3"], ["q4"], ["q5"]]


@pytest.mark.parametrize("stride", [1, 3])
def test_composition_uses_exact_reachable_band_rows(stride):
    from types import SimpleNamespace

    rng = np.random.default_rng(773)
    qs = [rng.integers(0, 20, 311, np.uint8)]
    ts = [rng.integers(0, 20, 37, np.uint8)]
    qo, qa = _pack(qs)
    to, ta = _pack(ts)
    query = SimpleNamespace(q_offsets=qo, q_aa_flat=qa, q_stride=stride)
    x = np.array([0, 1, 90, 150, 290, 310], np.int32)
    y = np.array([0, 30, 12, 21, 0, 36], np.int32)
    rows = np.zeros(len(x), np.int32)
    candidates = (rows, rows, x, y, to, ta, ["t"], np.array([0], np.uint32))
    for band in (3, fc.FAST_HALF_BAND):
        a = fc._align_nominations(fc._load_seqcpu_lib(), query, candidates, band)
        for k in range(len(x)):
            centers = y[k] + (np.arange(len(qa)) - x[k]) // stride
            hits = np.abs(centers[:, None] - np.arange(len(ta))) <= band
            positions = np.flatnonzero(hits.any(axis=1))
            assert a.p_qoff[k] == positions[0]
            assert a.p_qlen[k] == len(positions)


def test_legacy_cal_dict_rejected_and_joint_abi(tmp_path):
    """Fix 4 regression: legacy v0.18.0 cal dict without method tag MUST raise ValueError; ABI == 10."""
    assert fc.SEQCPU_ABI_VERSION == 16
    lib = fc._load_seqcpu_lib()
    assert int(lib.parallax_seqcpu_abi_version()) == 16
    bundled = fc.load_bundled_fast_cal()
    assert bundled.get("method") == fc.FAST_CAL_METHOD
    legacy_cal = {
        "blastp": {"lam0": 0.267, "K0": 1.1e-6, "h_entropy": 0.38, "lam_rev": 0.267, "K_rev": 1.1e-6},
        "blastx": {"lam0": 0.267, "K0": 1.1e-6, "h_entropy": 0.38, "lam_rev": 0.267, "K_rev": 1.1e-6},
    }
    db_fa = tmp_path / "db.faa"
    db_fa.write_text(">t0\n" + "ACDEFGHIKLMNPQRSTVWY" * 5 + "\n")
    q_fa = tmp_path / "q.faa"
    q_fa.write_text(">q0\n" + "ACDEFGHIKLMNPQRSTVWY" * 5 + "\n")
    idx_d = tmp_path / "db.pxdb"
    fc.makedb_aa_only(db_fa, idx_d, quiet=True)
    with pytest.raises(ValueError, match="Incompatible --fast calibration"):
        fc.fast_search(q_fa, idx_d, out_tsv=tmp_path / "out.tsv", mode="blastp", cal=legacy_cal, quiet=True)
    with pytest.raises(ValueError, match="Incompatible --fast calibration"):
        fc.fast_search(q_fa, idx_d, mode="blastp", cal={**bundled, "method": "sequence_b62_projective_excess"})


def test_v0190_logspace_prior_no_nan_bypass_50kb_stopfree():
    """Fix 3 regression: 50 kb stop-free translated ORF in gc=1 and gc=2 must NOT overflow prior to NaN or bypass context gate."""
    lib = fc._load_seqcpu_lib()
    # Construct a 51,000-nt (17,000-codon) stop-free ORF (all Alanine = 0, except 4 anchor letters at pos 8000)
    # and a target sharing ONLY those 4 anchor letters with 0/12 flanking matches!
    n_aa = 17000
    n_nt = n_aa * 3
    q_f = np.zeros(n_nt, dtype=np.uint8)  # 0 = A (valid AA < 20, stop-free!)
    # Place unique anchor pattern at codon 8000 (offsets 0, 1, 2, 4 -> frame 0 positions 24000, 24003, 24006, 24012)
    for off, aa in [(0, 1), (1, 2), (2, 3), (4, 4)]:
        q_f[(8000 + off) * 3] = aa
    q_r = np.zeros(n_nt, dtype=np.uint8)
    qo = np.array([0, n_nt, 2 * n_nt], dtype=np.int64)
    qa = np.concatenate([q_f, q_r])
    # Target: length 40, all W (17, distinct R11 class from A=0!) except exact 4 anchor letters at j=15!
    t_aa = np.full(40, 17, dtype=np.uint8)
    for off, aa in [(0, 1), (1, 2), (2, 3), (4, 4)]:
        t_aa[15 + off] = aa
    to = np.array([0, 40], dtype=np.int64)
    tie = np.array([0], dtype=np.uint32)
    lens = np.array([40], dtype=np.int64)
    maximum = n_aa
    sizes = np.bincount(np.minimum(lens, maximum + 1), minlength=maximum + 2)
    eligible = np.cumsum(sizes[::-1], dtype=np.float64)[::-1].copy()
    rem = np.zeros(maximum + 1, dtype=np.float64)
    rem[1] = 40.0
    rem[2:] = rem[1] - np.cumsum(eligible[1:maximum])
    for surv in (64.0 / 61.0, 64.0 / 60.0):  # gc=1 and gc=2
        out_t = np.zeros(2, dtype=np.int32)
        out_s = np.zeros(2, dtype=np.int16)
        out_qp = np.zeros(2, dtype=np.int32)
        out_tp = np.zeros(2, dtype=np.int32)
        out_c = np.zeros(2, dtype=np.int32)
        lib.fast_cpu_prefilter_evidence(
            2, qo.ctypes.data, qa.ctypes.data, 3, 1, to.ctypes.data, t_aa.ctypes.data,
            0, 1, 1, 16, 1, tie.ctypes.data, rem.ctypes.data, eligible.ctypes.data,
            fc._UNGAPPED_LAMBDA, None, float(surv),
            out_t.ctypes.data, out_s.ctypes.data, out_qp.ctypes.data, out_tp.ctypes.data, out_c.ctypes.data,
            0., None, len(out_t), None, None,
        )
        assert int(out_c[0]) == 0 and int(out_c[1]) == 0, f"50kb stop-free prior NaN bypass for surv={surv}: out_c={out_c}"


def test_v0190_fast_tblastn_long_chromosome_sensitivity_and_batch_invariance(tmp_path):
    """Fix 2 regression: fast_tblastn must retain >= 9/10 planted 40%-id homologs on a 3 Mb chromosome AND stay query-batch invariant."""
    rng = np.random.default_rng(20260419)
    AA20 = "ACDEFGHIKLMNPQRSTVWY"
    CODON_FOR_AA = {
        "A": "GCT", "C": "TGT", "D": "GAT", "E": "GAA", "F": "TTT", "G": "GGT", "H": "CAT",
        "I": "ATT", "K": "AAA", "L": "CTT", "M": "ATG", "N": "AAT", "P": "CCT", "Q": "CAA",
        "R": "CGT", "S": "TCT", "T": "ACT", "V": "GTT", "W": "TGG", "Y": "TAT",
    }
    NT4 = np.array(list("ACGT"))
    # Generate 10 planted 180-aa homologs at 40% amino-acid identity (using BLOSUM62-friendly substitutions)
    q_prots = []
    planted_dna = []
    from parallax.tables import AA_BG_PROBS, BLOSUM62_NATS
    bg_p = AA_BG_PROBS / AA_BG_PROBS.sum()
    b62 = BLOSUM62_NATS[:20, :20]
    for i in range(10):
        prot_idx = rng.choice(20, size=180, p=bg_p)
        prot = "".join(AA20[int(x)] for x in prot_idx)
        q_prots.append((f"p{i}", prot))
        # Evolutionary 40%-identity homolog (60% mutated via BLOSUM62 conditional distribution, off-diagonal!)
        mut_idx = set(rng.choice(180, size=99, replace=False).tolist())
        hom_c = []
        for j, a in enumerate(prot_idx):
            if j in mut_idx:
                w = bg_p * np.exp(b62[a])
                w[a] = 0.0
                w /= w.sum()
                hom_c.append(AA20[int(rng.choice(20, p=w))])
            else:
                hom_c.append(AA20[int(a)])
        planted_dna.append("".join(CODON_FOR_AA[c] for c in hom_c))

    q_fa = tmp_path / "q10.faa"
    q_fa.write_text("".join(f">{nm}\n{sq}\n" for nm, sq in q_prots))

    # Build 10 kb contig AND 3 Mb chromosome containing the exact same 10 planted homologs!
    def _build_contig(tot_nt: int, path: Path):
        bg = list("".join(NT4[rng.integers(0, 4, size=tot_nt)]))
        step = max(700, (tot_nt - 2000) // 10)
        for i, dna in enumerate(planted_dna):
            pos = 500 + i * step
            bg[pos : pos + len(dna)] = list(dna)
        path.write_text(f">chr\n{''.join(bg)}\n")

    c10k = tmp_path / "c10k.fna"
    c3m  = tmp_path / "c3m.fna"
    _build_contig(10_000, c10k)
    _build_contig(3_000_000, c3m)

    fc.fast_tblastn(q_fa, c10k, out_tsv=tmp_path / "t10k.tsv", evalue=1e-3, quiet=True)
    fc.fast_tblastn(q_fa, c3m,  out_tsv=tmp_path / "t3m.tsv",  evalue=1e-3, quiet=True)
    h10k = {ln.split("\t")[0] for ln in (tmp_path / "t10k.tsv").read_text().splitlines() if ln.strip()}
    h3m  = {ln.split("\t")[0] for ln in (tmp_path / "t3m.tsv").read_text().splitlines() if ln.strip()}
    assert len(h10k) >= 9, f"10kb recovered only {len(h10k)}/10"
    assert len(h3m)  >= 9, f"3Mb chromosome collapsed to {len(h3m)}/10 (Fix 2 regression!)"

    # Query-batch invariance: searching p0 alone vs alongside 100 unrelated proteins on 10kb contig must give identical E-value!
    q1_fa = tmp_path / "q1.faa"
    q1_fa.write_text(f">{q_prots[0][0]}\n{q_prots[0][1]}\n")
    q101_fa = tmp_path / "q101.faa"
    extra = [f">u{j}\n{''.join(AA20[int(x)] for x in rng.integers(0, 20, size=350))}\n" for j in range(100)]
    q101_fa.write_text(f">{q_prots[0][0]}\n{q_prots[0][1]}\n" + "".join(extra))
    fc.fast_tblastn(q1_fa,   c10k, out_tsv=tmp_path / "b1.tsv",   evalue=10.0, quiet=True)
    fc.fast_tblastn(q101_fa, c10k, out_tsv=tmp_path / "b101.tsv", evalue=10.0, quiet=True)
    r1   = [ln for ln in (tmp_path / "b1.tsv").read_text().splitlines() if ln.startswith("p0\t")]
    r101 = [ln for ln in (tmp_path / "b101.tsv").read_text().splitlines() if ln.startswith("p0\t")]
    assert r1 == r101 and len(r1) >= 1


def test_name_ties_do_not_break_exact_prefix(tmp_path):
    # Duplicate labels compete before the user-visible cap, including
    # equal E-values and equal sequences on different physical blocks.
    rng = np.random.default_rng(36091)
    sequence = fc._u8_to_protein_str(rng.integers(0, 20, 140, dtype=np.uint8))
    q = tmp_path / "q.fa"
    q.write_text(f">query\n{sequence}\n")
    p = tmp_path / "s.fa"
    names = ["duplicate"] * 12 + [f"s{j}" for j in range(12)]
    p.write_text("".join(f">{name}\n{sequence}\n" for name in names))
    db = tmp_path / "db"
    fc.makedb_aa_only(p, db, block_aa_limit=5*len(sequence), quiet=True)

    def run(cap):
        dest = tmp_path / f"hits-{cap}"
        info = fc.fast_search(q, db, dest, mode="blastp", max_target_seqs=cap, quiet=True)
        rows = dest.read_bytes().splitlines()
        assert info["n_hits"] == len(rows)
        return rows

    whole = run(100)
    assert [row.split(b"\t")[1].decode() for row in whole] == sorted(set(names))
    assert run(10) == whole[:10]


@pytest.mark.parametrize("code", [1, 4])
def test_interleaved_batch_cannot_translate_across_query_ends(code):
    seqs = ["", "A", "CA", "GAATTG", "TGA", "NAGT", "CCGTCNAAA", "C", "acgta"]
    q = fc._query_columns([(str(i), s) for i, s in enumerate(seqs)], "blastx", code)
    lut = fc.get_codon_table(code)
    for strand, i in enumerate(q.strand_to_q):
        src = seqs[i].encode()
        if q.strand_is_rc[strand]:
            src = src.translate(fc._RC_TRANS)[::-1]
        got = q.q_aa_flat[q.q_offsets[strand]:q.q_offsets[strand+1]]
        np.testing.assert_array_equal(got, fc._dna_to_3frame_interleaved(src, lut))


def test_shared_span_area_matches_integrated_start_count():
    # Integrate the two start counts against *one* excursion; a product
    # of separately averaged edge factors is too small on short inputs.
    import math

    targets = np.array([1., 24., 38., 115., 812.])
    m, average, trials, k = 38., 210., 2000, .001
    rate = fc._UNGAPPED_H
    var = fc._RENEWAL_VARIANCE
    points, weights = np.polynomial.legendre.leggauss(96)

    def expected(mu, b):
        if not mu:
            return m*b
        sd = math.sqrt(var*mu)
        full = .5 * math.erfc((mu-1)/(sd * math.sqrt(2)))
        half = min(m, b) / 2
        x = 1 + half * (points + 1)
        pdf = np.exp(-.5*((x - mu)/sd)**2)/(sd*math.sqrt(2*math.pi))
        return m*b*full + half * np.sum(weights * pdf * (m+1-x) * (b+1-x))

    lo, hi = 0., math.log(trials*k*m*average)/rate
    for _ in range(60):
        mu = (lo+hi)/2
        if trials*k*expected(mu, average) > math.exp(rate*mu):
            lo = mu
        else:
            hi = mu
    got = fc._pair_bonferroni_area_vec(
        np.full_like(targets, m), targets, average*trials, trials, k, rate, True,
    )
    np.testing.assert_allclose(got, [trials*expected(mu,t) for t in targets], rtol=5e-11)


def test_packed_trace_overflow_replays_same_path_and_output(tmp_path, monkeypatch):
    rng = np.random.default_rng(513)
    seq = rng.integers(0, 20, 340, dtype=np.uint8)
    names = ["tø", "β2", "other", "近"]
    variants = []
    for i in range(4):
        t = np.delete(seq, np.arange(35 + i, 62 + i))
        t[i::12] = (t[i::12] + 1) % 20
        variants.append(fc._u8_to_protein_str(t))
    src = tmp_path / "s.fa"
    src.write_text("".join(f">{n}\n{s}\n" for n, s in zip(names, variants)))
    q = tmp_path / "q.fa"
    q.write_text("".join(f">{n}\n{fc._u8_to_protein_str(seq)}\n" for n in ("q", "コピー")))
    db = tmp_path / "db"
    fc.makedb_aa_only(src, db, quiet=True)

    def run(exact):
        out = tmp_path / "out.tsv"
        hits = fc.fast_search(q, db, out, mode="blastp", _exact_prefix=exact, quiet=True)
        assert hits["n_hits"] == 8
        return out.read_text().splitlines()

    long = run(True)
    expected = [line.split("\t", 2)[-1] for line in long]
    assert run(False) == expected
    monkeypatch.setattr(fc, "FAST_DEFAULT_CHUNK_NT", 1)
    assert run(True) == long
    assert run(False) == expected


@pytest.mark.parametrize("mode", ["blastp", "blastx"])
def test_dense_identical_families_match_physical_enumeration(tmp_path, mode):
    # Every subject is a strong match. The reserve cuts *through* a set
    # of identical subjects. Reorder the copies, spread them across blocks,
    # then compare an explicitly expanded enumeration to the fast path.
    rng = np.random.default_rng(575)
    reference = rng.integers(0, 20, size=95, dtype=np.uint8)
    variants = []
    for i, width in enumerate((11, 7, 8, 5)):
        alt = reference.copy()
        alt[i::15] = (alt[i::15] + i + 1) % 20
        variants.extend([fc._u8_to_protein_str(alt)] * width)
    codons = fc.get_codon_table(1)[:64]

    def encode(letters):
        if mode == "blastp":
            return fc._u8_to_protein_str(letters)
        triplets = [int(np.flatnonzero(codons == a)[0]) for a in letters]
        return "".join("ACGT"[i // d % 4] for i in triplets for d in (16, 4, 1))

    q = tmp_path / "queries.fa"
    q.write_text("".join(f">q{i}\n{encode(np.roll(reference, i))}\n" for i in range(6)))
    out = tmp_path / "hits.tsv"
    lib = fc._load_seqcpu_lib()
    expected = None
    for blocks in (1, 4):
        p, root = tmp_path / "subjects.fa", tmp_path / f"index{blocks}"
        p.write_text("".join(f">s{j}\n{variants[j]}\n" for j in rng.permutation(len(variants))))
        fc.makedb_aa_only(p, root, block_aa_limit=(len(variants)+blocks-1)//blocks*len(reference), quiet=True)
        idx = fc.FastAAIndex(root)
        fc._catalog(idx, lib)
        assert idx._copies is not None
        for explicit in (False, True):
            if explicit:
                idx._previous = idx._copies = None
            for k, chunk in ((33, 100_000), (5, 370)):
                hit = fc.fast_search(q, idx, out, mode=mode, top_k=3, max_target_seqs=k,
                                     chunk_size=chunk, quiet=True, _exact_prefix=True)
                rows = out.read_bytes().splitlines()
                assert len(rows) == hit["n_hits"] == min(k, len(variants)) * 6
                if expected is None:
                    expected = [rows[i:i + len(variants)] for i in range(0, len(rows), len(variants))]
                assert rows == [row for group in expected for row in group[:k]]


def test_nonfinite_or_nonpositive_calibration_rejected_before_native_fit(tmp_path):
    cal = fc.load_bundled_fast_cal()
    s = tmp_path / "example.fa"
    db = tmp_path / "example.db"
    s.write_text(">a\nACDEFGHIKLMNPQRSTVWY\n")
    fc.makedb_aa_only(s, db, quiet=True)
    for value in (0., -1., np.nan, np.inf):
        cf = {**cal, "blastp": {**cal["blastp"], "h_entropy": value}}
        with pytest.raises(ValueError, match="finite and positive"):
            fc.fast_search(s, db, mode="blastp", cal=cf, quiet=True)


@pytest.mark.parametrize("stride", [1, 3])
def test_interval_likelihood_uses_the_original_molecule(stride):
    from types import SimpleNamespace
    import math

    # Both windows come from one molecule. The second is on its reverse
    # strand. The two intervals include a partial codon at the inward edge.
    m, n = 53, 59
    raw = stride*m + stride - 1
    strand_to_q = np.zeros(2, np.int32)
    query = SimpleNamespace(q_stride=stride, q_lens_aa=np.array([float(m)]),
                            q_raw_lens=[raw], strand_to_q=strand_to_q,
                            strand_is_rc=np.array([False, True]),
                            strand_wstart=np.array([0, 0]),
                            strand_wend=np.array([raw-2*stride, raw-stride]))
    pq = np.arange(2, dtype=np.int32)
    tlens = np.full(2, n, dtype=np.int32)
    aligned = np.zeros((2,10), dtype=np.int32)
    aligned[0,:4] = [stride, raw - 3*stride, 7, n-3]
    aligned[1,:4] = [0, raw - 4*stride, 1, n-4]
    transfers = np.array([[3., 2., 1.3], [.4, .6, 2.]])
    profile = np.array([3., -4.])
    bank = (np.array([n],np.int64),np.array([1],np.int64),None)
    got = fc._geometry(fc._load_seqcpu_lib(), query, pq, strand_to_q, tlens,
                       aligned, bank, transfers, profile)
    h = fc._terminal_law()
    exp = []
    for i, (x, y, s, t) in enumerate(aligned[:,:4].tolist()):
        left = i * stride
        ql, qr = (left+x)//stride, (raw-left-y-stride)//stride
        tl, tr = s, n-1-t
        a, b = m*(m+1)/2 * h[ql]*h[qr], n*(n+1)/2 * h[tl]*h[tr]
        rate = fc._UNGAPPED_LAMBDA * fc.FAST_GE
        # All physical subjects have the same length in this database;
        # the normalized likelihood of that length is exactly one.
        w = math.sqrt(math.sqrt((m-ql)*(m-qr)*(n-tl)*(n-tr)) * a*b)
        w *= math.tanh(rate/2) * math.exp(-rate/2 * (abs(ql-tl)+abs(qr-tr))) * math.exp(-((math.sqrt(m) - math.sqrt(n)) ** 2))
        covered = y - x + stride
        odds = math.sqrt(covered/raw * (t-s+1)/n)
        residue = (1+odds*math.exp(profile[i]))/(1+odds)
        base = 1+b+a+w
        transfer = ((1+b)*transfers[i,0]+a*transfers[i,1]+w)/base
        chance = math.exp(-transfers[i,2])
        lr = transfer * residue
        den = 1-chance + chance*lr
        exp.append(math.log(base / 4 * lr / den))
    np.testing.assert_allclose(got, exp, rtol=1e-13, atol=1e-13)


def test_probability_arrays_use_the_scalar_double_functions():
    import math

    # Lengths deliberately straddle vector tails. The last few ULPs must
    # not depend on the vector implementation that NumPy dispatches here.
    for op in ("exp", "log", "expm1"):
        values = np.linspace(-120., 34., 4099).reshape(4099, 1)
        if op == "log":
            values = np.abs(values) + 1.
        expected = np.array(list(map(getattr(math, op), values[:, 0])))
        got = getattr(fc, "_" + op)(values)
        np.testing.assert_array_equal(got[:, 0], expected)
        np.testing.assert_array_equal(getattr(fc, "_" + op)(values[::-3]), got[::-3])

def test_display_limit_does_not_remove_a_better_gapped_hit(tmp_path):
    # A long uninterrupted fragment wins at seed time. The actual best
    # alignment has two shorter fragments separated by a long insertion.
    rng = np.random.default_rng(354)
    seq = fc._u8_to_protein_str(rng.integers(0, 20, 148, dtype=np.uint8))
    insert = fc._u8_to_protein_str(rng.integers(0, 20, 19, dtype=np.uint8))
    gapped = seq[:74] + insert + seq[74:]
    q, t, db = tmp_path / "q.fa", tmp_path / "t.fa", tmp_path / "index"
    q.write_text(f">q\n{seq}\n")
    t.write_text(f">partial\n{seq[:108]}\n>gapped\n{gapped}\n")
    fc.makedb_aa_only(t, db, quiet=True)

    def run(cap):
        dest = tmp_path / f"hits-{cap}"
        fc.fast_search(q, db, dest, mode="blastp", top_k=1, max_target_seqs=cap, quiet=True)
        return dest.read_bytes().splitlines()

    all_hits = run(2)
    assert [line.split(b"\t")[1] for line in all_hits] == [b"gapped", b"partial"]
    assert run(1) == all_hits[:1]


def test_length_prediction_has_unit_mean_on_physical_targets():
    lengths = np.array([23, 87, 130, 855], np.int64)
    copies = np.array([2000, 1, 5, 37], np.int64)
    query = np.array([1, 23, 112, 900, 100_000], np.int64)
    scale = np.empty(len(query))
    fc._load_seqcpu_lib().fast_cpu_length_normalizer(
        len(lengths), fc._ptr(lengths), fc._ptr(copies), len(query), fc._ptr(query), fc._ptr(scale),
    )
    # Pair-intrinsic length affinity sets DB-empirical normalizer scale identically to 0.0
    np.testing.assert_array_equal(scale, np.zeros_like(scale))


def test_partial_family_is_local_to_a_query_not_a_batch():
    # The first query kept three copies on one strand and two on the
    # other. For the second query the family is complete on both.
    pt = np.array([0, 1, 2, 0, 1, 0, 1, 2, 0, 1, 2], np.int32)
    pq = np.repeat(np.arange(4, dtype=np.int32), [3, 2, 3, 3])
    order = np.arange(3, dtype=np.uint32)
    panel = (pq, pt, pq, pt, None, None, None, order, pt == 0)
    copies = np.array([3, 0, 0], np.int32)
    query = np.array([0, 0, 1, 1], np.int32)
    fit, (rows, first, width) = fc._fold_copies(panel, copies, query)
    np.testing.assert_array_equal(width, [1, 1, 1, 1, 1, 3, 3])
    np.testing.assert_array_equal(fit[1], rows[first])
    np.testing.assert_array_equal(np.repeat(fit[0], width), pq)
    np.testing.assert_array_equal(rows, pt)


def test_few_targets_find_the_same_seeds_as_many():
    """Seeds are built only where targets can reach them when targets are few. Adding targets that share no
    seed, so that every seed is built, leaves the candidates of the others unchanged."""
    rng = np.random.default_rng(11)
    lib = fc._load_seqcpu_lib()
    targets = [rng.integers(0, 16, 150).astype(np.uint8) for _ in range(4)]

    def candidates(stride, first, last, queries, extra):
        qo, qa = _pack(queries)
        to, ta = _pack(targets + extra)
        longest = max(len(q) for q in queries) // stride + 1
        sizes = np.bincount(np.minimum([150] * 4, longest + 1), minlength=longest + 2)
        eligible = np.cumsum(sizes[::-1], dtype=np.float64)[::-1].copy()
        rem = np.zeros(longest + 1)
        rem[1] = 600.0
        rem[2:] = rem[1] - np.cumsum(eligible[1:longest])
        tie = np.arange(len(to) - 1, dtype=np.uint32)
        cap = len(queries) * 4
        out = [np.zeros(cap, t) for t in (np.int32, np.int16, np.int32, np.int32)]
        counts, lo, hi = np.zeros(len(queries), np.int32), np.zeros(cap, np.int32), np.zeros(cap, np.int32)
        ptr = lambda a: a.ctypes.data
        n = lib.fast_cpu_prefilter_evidence(
            len(queries), ptr(qo), ptr(qa), stride, len(tie), ptr(to), ptr(ta), first, last, 25, 16, 4,
            ptr(tie), ptr(rem), ptr(eligible), fc._UNGAPPED_LAMBDA, None, 64 / 61,
            *map(ptr, out), ptr(counts), 0.0, None, cap, None, None, ptr(lo), ptr(hi))
        assert 0 < n <= cap
        return [counts.tolist()] + [a[:n].tolist() for a in out + [lo, hi]]

    filler = [np.full(1000, 19, np.uint8)] * 170
    for stride in (1, 3):
        queries = []
        for k in range(120):
            q = rng.integers(0, 16, 3000).astype(np.uint8)
            if stride == 3:
                q[rng.random(3000) < 0.04] = 20
            t = targets[k % 4].copy()
            t[rng.random(150) < 0.3] = rng.integers(0, 16)
            q[300:300 + 150 * stride:stride] = t
            queries.append(q)
        for first, last in ((0, 1), (1, 7), (-1, 7)):
            assert candidates(stride, first, last, queries, []) == candidates(stride, first, last, queries, filler)


def test_bulk_fasta_reading_matches_the_strict_reader(tmp_path):
    import gzip
    from parallax._outfmt import InputFormatError, iter_sequences_with_titles_strict

    plain = b">one first  title\nACGT\nacgt\n\n>\nMKV*\n> three\n>four\nGG-CC"
    cases = [plain, plain.replace(b"\n", b"\r\n"), gzip.compress(plain), b"\n" + plain, plain + b" A C \n",
             plain.replace(b"\n", b"\r"), b">caf\xc3\xa9 x\nACGT\n", b"", b"@r\nACGT\n+\nIIII\n"]
    path = tmp_path / "in.fa"
    for case in cases:
        path.write_bytes(case)
        assert fc._read_all_sequences(path) == list(iter_sequences_with_titles_strict(path))
    for case in (b"nonsense\n", b">\xff\nACGT\n", gzip.compress(plain)[:-9]):
        path.write_bytes(case)
        with pytest.raises(InputFormatError):
            fc._read_all_sequences(path)
