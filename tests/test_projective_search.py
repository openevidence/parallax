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
        lib.fast_cpu_peer_delta(
            1, ptr(starts), ptr(ids), ptr(anchor), ptr(anchor), ptr(qo), ptr(qa), 1,
            ptr(to), ptr(ta), fc.FAST_HALF_BAND, fc.FAST_GO, fc.FAST_GE, fc.FAST_FS,
            fc.FAST_STOP_PEN, ptr(fc._ancestry_model()), ptr(weights), ptr(out),
        )
        assert np.all(np.isfinite(out))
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


def test_v0190_legacy_cal_dict_rejected_and_abi_v8(tmp_path):
    """Fix 4 regression: legacy v0.18.0 cal dict without method tag MUST raise ValueError; ABI == 8."""
    assert fc.SEQCPU_ABI_VERSION == 8
    lib = fc._load_seqcpu_lib()
    assert int(lib.parallax_seqcpu_abi_version()) == 8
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


def test_peer_delta_zero_weight_and_unequal_weight_order_invariance():
    """Identical targets with zero or unequal weights must yield order-invariant
    leave-sequence-out peer deltas without zero-weight donor poisoning."""
    rng = np.random.default_rng(4701)
    seq = rng.integers(0, 20, 96, dtype=np.uint8)
    x, y = seq.copy(), seq.copy()
    x[6::9] = (x[6::9] + 1) % 20
    y[3::7] = (y[3::7] + 3) % 20
    lib, ptr = fc._load_seqcpu_lib(), fc._ptr
    model = fc._ancestry_model()
    qo, qa = _pack([seq])

    def run(targets, weights):
        to, ta = _pack(targets)
        n = len(targets)
        starts = np.array([0, n], np.int64)
        ids = np.arange(n, dtype=np.int32)
        anchor = np.zeros(n, np.int32)
        w = np.asarray(weights, np.float64)
        out = np.full((n, 2), np.nan, np.float64)
        lib.fast_cpu_peer_delta(
            1, ptr(starts), ptr(ids), ptr(anchor), ptr(anchor), ptr(qo), ptr(qa), 1,
            ptr(to), ptr(ta), fc.FAST_HALF_BAND, fc.FAST_GO, fc.FAST_GE, fc.FAST_FS,
            fc.FAST_STOP_PEN, ptr(model), ptr(w), ptr(out),
        )
        assert np.all(np.isfinite(out))
        return out

    ref_10 = run([x, y], [1.0, 0.0])
    ref_11 = run([x, y], [1.0, 1.0])
    assert np.all(np.abs(ref_10[1]) > 1.0)

    # Zero-weight duplicate placed before positive-weight duplicate must not poison donor voting.
    o_100 = run([x, x, y], [1.0, 0.0, 0.0])
    o_010 = run([x, x, y], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(o_100, o_010)
    np.testing.assert_array_equal(o_010[2], ref_10[1])

    o_101 = run([x, x, y], [1.0, 0.0, 1.0])
    o_011 = run([x, x, y], [0.0, 1.0, 1.0])
    np.testing.assert_array_equal(o_101, o_011)
    np.testing.assert_array_equal(o_011[2], ref_11[1])

    # Unequal positive weights on identical sequences must deterministically use the highest weight.
    o_hi_lo = run([x, x, y], [1.0, 0.2, 0.0])
    o_lo_hi = run([x, x, y], [0.2, 1.0, 0.0])
    np.testing.assert_array_equal(o_hi_lo, o_lo_hi)
    np.testing.assert_array_equal(o_lo_hi[2], ref_10[1])


def test_peer_delta_distinct_anchor_non_aliasing_and_cross_anchor_withholding():
    """Identical sequences at distinct anchors must neither alias cached results
    nor self-score across overlapping anchors, and an exact copy at one anchor
    must not suppress a non-exact copy at another anchor."""
    rng = np.random.default_rng(7002)
    dom_a = rng.integers(0, 20, 80, dtype=np.uint8)
    dom_b = rng.integers(0, 20, 80, dtype=np.uint8)
    q_two = np.concatenate([dom_a, np.zeros(40, np.uint8), dom_b])
    x_dom = dom_a.copy(); x_dom[5::8] = (x_dom[5::8] + 2) % 20
    y_dom = dom_a.copy(); y_dom[2::6] = (y_dom[2::6] + 4) % 20
    lib, ptr = fc._load_seqcpu_lib(), fc._ptr
    model = fc._ancestry_model()

    def run(qseq, targets, weights, qps, tps):
        qo, qa = _pack([qseq])
        to, ta = _pack(targets)
        n = len(targets)
        starts = np.array([0, n], np.int64)
        ids = np.arange(n, dtype=np.int32)
        qp = np.asarray(qps, np.int32)
        tp = np.asarray(tps, np.int32)
        w = np.asarray(weights, np.float64)
        out = np.full((n, 2), np.nan, np.float64)
        lib.fast_cpu_peer_delta(
            1, ptr(starts), ptr(ids), ptr(qp), ptr(tp), ptr(qo), ptr(qa), 1,
            ptr(to), ptr(ta), fc.FAST_HALF_BAND, fc.FAST_GO, fc.FAST_GE, fc.FAST_FS,
            fc.FAST_STOP_PEN, ptr(model), ptr(w), ptr(out),
        )
        assert np.all(np.isfinite(out))
        return out

    # Disjoint-domain anchors: second copy at dom_b must not copy dom_a's peer delta.
    o_two = run(q_two, [x_dom, x_dom, y_dom], [0.0, 0.0, 1.0], [10, 130, 10], [10, 10, 10])
    ref_a = run(q_two, [x_dom, y_dom], [0.0, 1.0], [10, 10], [10, 10])
    ref_b = run(q_two, [x_dom, y_dom], [0.0, 1.0], [130, 10], [10, 10])
    np.testing.assert_array_equal(o_two[0], ref_a[0])
    np.testing.assert_array_equal(o_two[1], ref_b[0])
    assert np.all(np.abs(o_two[0]) > 1.0) and np.all(o_two[1] == 0.0)

    # Overlapping shifted anchors for the same sequence must strictly withhold self-evidence.
    o_self = run(q_two, [x_dom, x_dom], [1.0, 0.0], [10, 14], [10, 14])
    np.testing.assert_array_equal(o_self, 0.0)
    o_ov = run(q_two, [x_dom, x_dom, y_dom], [1.0, 0.0, 1.0], [10, 14, 10], [10, 14, 10])
    o_ov_ref = run(q_two, [x_dom, y_dom], [0.0, 1.0], [14, 10], [14, 10])
    np.testing.assert_allclose(o_ov[1], o_ov_ref[0], atol=1e-12, rtol=1e-12)

    # Exact copy at dom_a must not prevent the non-exact alignment at dom_b from donating.
    dom_b_sim = dom_a.copy(); dom_b_sim[4::7] = (dom_b_sim[4::7] + 1) % 20
    q_ex = np.concatenate([dom_a, np.zeros(40, np.uint8), dom_b_sim])
    y_b = dom_b_sim.copy(); y_b[2::5] = (y_b[2::5] + 3) % 20
    o_ex = run(q_ex, [dom_a, dom_a, y_b], [1.0, 1.0, 0.0], [10, 130, 130], [10, 10, 10])
    o_ex_ref = run(q_ex, [dom_a, y_b], [1.0, 0.0], [130, 130], [10, 10])
    np.testing.assert_array_equal(o_ex[2], o_ex_ref[1])
    assert np.all(np.abs(o_ex[2]) > 1.0)


def test_projection_posterior_duplicate_weight_order_invariance():
    """Duplicate targets with unequal or zero weights must yield identical
    projection posteriors regardless of input row order, and an exact copy at
    one anchor must not suppress a non-exact copy at another anchor."""
    rng = np.random.default_rng(4702)
    seq = rng.integers(0, 20, 96, dtype=np.uint8)
    x = seq.copy(); x[6::9] = (x[6::9] + 1) % 20
    lib, ptr = fc._load_seqcpu_lib(), fc._ptr
    model = fc._ancestry_model()

    def run(qseq, targets, weights, qps=None, tps=None):
        qo, qa = _pack([qseq])
        to, ta = _pack(targets)
        n = len(targets)
        starts = np.array([0, n], np.int64)
        ids = np.arange(n, dtype=np.int32)
        qp = np.zeros(n, np.int32) if qps is None else np.asarray(qps, np.int32)
        tp = np.zeros(n, np.int32) if tps is None else np.asarray(tps, np.int32)
        w = np.asarray(weights, np.float64)
        surrogate = qa.copy()
        assoc = np.zeros(len(qseq), np.float64)
        lib.fast_cpu_projection_posterior(
            1, ptr(starts), ptr(ids), ptr(qp), ptr(tp), ptr(qo), ptr(qa), 1,
            ptr(to), ptr(ta), fc.FAST_HALF_BAND, fc.FAST_GO, fc.FAST_GE, fc.FAST_FS,
            fc.FAST_STOP_PEN, ptr(model), ptr(w), ptr(surrogate), ptr(assoc),
        )
        assert np.all(np.isfinite(assoc))
        return surrogate, assoc

    s_ref, a_ref = run(seq, [x], [1.0])
    assert float(a_ref.sum()) > 10.0
    s_hi, a_hi = run(seq, [x, x], [1.0, 0.2])
    s_lo, a_lo = run(seq, [x, x], [0.2, 1.0])
    s_z, a_z = run(seq, [x, x], [0.0, 1.0])
    for s_out, a_out in ((s_hi, a_hi), (s_lo, a_lo), (s_z, a_z)):
        np.testing.assert_array_equal(s_out, s_ref)
        np.testing.assert_array_equal(a_out, a_ref)

    # Exact copy at dom_a must not suppress non-exact copy at dom_b.
    dom_a = rng.integers(0, 20, 80, dtype=np.uint8)
    dom_b = dom_a.copy(); dom_b[4::7] = (dom_b[4::7] + 1) % 20
    q_ex = np.concatenate([dom_a, np.zeros(40, np.uint8), dom_b])
    s_ex, a_ex = run(q_ex, [dom_a, dom_a], [1.0, 1.0], qps=[10, 130], tps=[10, 10])
    s_b, a_b = run(q_ex, [dom_a], [1.0], qps=[130], tps=[10])
    np.testing.assert_array_equal(s_ex, s_b)
    np.testing.assert_array_equal(a_ex, a_b)
    assert float(a_ex.sum()) > 10.0
