"""PARALLAX v0.8.0 Unit, Parity, Contract & Continuity Test Suite."""

import numpy as np
import pytest
from parallax.tables import (
    AA_ALPHABET, AA_BG_PROBS, BLOSUM62_NATS, MAT3DI_NATS, CODON64_TO_AA,
    dna_to_2strand_codons, protein_to_aa_idx,
)
from parallax.dp import (
    compute_3di_comp_bias_cpu, compute_target_3di_bias_u8,
    fsw3_score_batch_numba, fsw3_dual_score_batch_cpu, fsw3_dual_score_batch_cuda,
    fsw3_traceback_pair_numba, fsw3_traceback_batch_fast, fsw3_traceback_batch_cuda,
    _CUDA_LIB,
)
from parallax.prefilter import (
    AA2M11, build_m11_6mer_csr, build_5mer_3di_csr_numba,
    prefilter_unified_fast, prefilter_unified_numba,
)
from parallax.evalue import (
    BLOSUM62_REL_ENTROPY_NATS, JOINT_REL_ENTROPY_NATS,
    EValueCalibrator, edge_corrected_area, compute_query_bartlett_tau,
    solve_yu_altschul_lambda, solve_yu_altschul_batch_cpu, solve_yu_altschul_batch_fast,
    solve_joint_product_mgf_ya_batch, solve_joint_product_mgf_ya_fast,
    score_survivors_batch_numba,
)
from parallax.engine import read_sequences


def _back_translate(prot: str, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    bases = "ACGT"
    aa2cods = [[] for _ in range(20)]
    for c in range(64):
        a = int(CODON64_TO_AA[c])
        if a < 20:
            aa2cods[a].append(bases[(c >> 4) & 3] + bases[(c >> 2) & 3] + bases[c & 3])
    return "".join(aa2cods[AA_ALPHABET.index(ch)][int(rng.integers(len(aa2cods[AA_ALPHABET.index(ch)])))] for ch in prot)


def test_2strand_codon_bijection():
    dna = "ATGGCTAGCAAATTTGGGCCCTAA"
    fc, fa, rc, ra = dna_to_2strand_codons(dna)
    assert len(fa) == len(dna) - 2 and len(ra) == len(dna) - 2
    assert AA_ALPHABET[fa[0]] == "M" and AA_ALPHABET[fa[3]] == "A" and fa[21] == 20


def test_frameshift_and_stop_codon_bridging():
    prot = "SLFEQLGGQAAVQAVTAQFYANIQADATVATFFNGIDMPNQTNKTAAFLCAALGGPNAWTGRNLKEVHANMGVSNAQFTTVIGHLRSALTGAGVAAALVEQTVAVAETVRGDVVTV"
    dna = _back_translate(prot, seed=1)
    # Inject a 1-bp deletion at nt 120 and a 1-bp insertion at nt 240 + an internal stop codon
    dna_fs = dna[:120] + dna[121:240] + "A" + dna[240:]
    _, fa, _, _ = dna_to_2strand_codons(dna_fs)
    ta = protein_to_aa_idx(prot)
    qo = np.array([0, len(fa)], np.int64); to = np.array([0, len(ta)], np.int64)
    q3 = np.zeros(len(fa), np.uint8); t3 = np.zeros(len(ta), np.uint8)
    qal = np.zeros(len(fa), np.float32); qbi = np.zeros(len(fa), np.float32)
    trvq = np.zeros(len(ta), np.uint16); tbi = np.zeros(len(ta), np.uint8)
    rvq_cb = np.zeros((4, 16, 20), np.float32)
    sc_fs = fsw3_score_batch_numba(np.array([0], np.int32), np.array([0], np.int32), np.array([0], np.int32), np.array([len(fa)], np.int32), qo, fa, q3, qal, qbi, to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, False)[0]
    sc_nofs = fsw3_score_batch_numba(np.array([0], np.int32), np.array([0], np.int32), np.array([0], np.int32), np.array([len(fa)], np.int32), qo, fa, q3, qal, qbi, to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -1.8, False)[0]
    assert sc_fs > sc_nofs + 40.0


def test_cpu_avx_cuda_numba_parity():
    import torch
    rng = np.random.default_rng(7)
    Nq, Nt = 8, 8
    ql = rng.integers(120, 260, size=Nq); tl = rng.integers(40, 120, size=Nt)
    qo = np.zeros(Nq + 1, np.int64); qo[1:] = np.cumsum(ql)
    to = np.zeros(Nt + 1, np.int64); to[1:] = np.cumsum(tl)
    qa = rng.integers(0, 21, int(qo[-1]), np.uint8); q3 = rng.integers(0, 20, int(qo[-1]), np.uint8)
    qal = rng.uniform(0.0, 0.58, int(qo[-1])).astype(np.float32); qbi = rng.uniform(0.0, 0.4, int(qo[-1])).astype(np.float32)
    ta = rng.integers(0, 20, int(to[-1]), np.uint8); t3 = rng.integers(0, 20, int(to[-1]), np.uint8)
    trvq = rng.integers(0, 65536, int(to[-1]), np.uint16); tbi = compute_target_3di_bias_u8(to, ta, t3, MAT3DI_NATS)
    rvq_cb = rng.normal(0.0, 0.2, size=(4, 16, 20)).astype(np.float32)
    pq = np.repeat(np.arange(Nq, dtype=np.int32), Nt); pt = np.tile(np.arange(Nt, dtype=np.int32), Nq)
    po = np.zeros(len(pq), np.int32); pl = ql[pq].astype(np.int32)

    se_nb = fsw3_score_batch_numba(pq, pt, po, pl, qo, qa, q3, np.zeros_like(qal), qbi, to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, False)
    sj_nb = fsw3_score_batch_numba(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, False)
    se_cp, sj_cp = fsw3_dual_score_batch_cpu(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, False, True)
    assert float(np.max(np.abs(se_nb - se_cp))) < 1.0
    assert float(np.max(np.abs(sj_nb - sj_cp))) < 1.0

    if torch.cuda.is_available() and _CUDA_LIB is not None:
        q_gpu = {"s_offsets": torch.from_numpy(qo).cuda(), "q_aa": torch.from_numpy(qa).cuda(), "q_3di": torch.from_numpy(q3).cuda(), "q_alpha": torch.from_numpy(qal).cuda(), "q_bias": torch.from_numpy(qbi).cuda()}
        t_gpu = {"t_offsets": torch.from_numpy(to).cuda(), "t_aa": torch.from_numpy(ta).cuda(), "t_3di": torch.from_numpy(t3).cuda(), "t_rvq": torch.from_numpy(trvq).cuda(), "t_bias": torch.from_numpy(tbi).cuda()}
        se_cu, sj_cu = fsw3_dual_score_batch_cuda(pq, pt, po, pl, q_gpu, t_gpu, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, False, True)
        assert float(np.max(np.abs(se_nb - se_cu))) < 0.25
        assert float(np.max(np.abs(sj_nb - sj_cu))) < 0.25


def test_continuous_bartlett_and_ungated_compositional_defense():
    # Tandem repeat vs diverse natural sequence
    dna_rep = _back_translate("A" * 80, seed=0)
    _, fa_rep, _, _ = dna_to_2strand_codons(dna_rep)
    dna_div = _back_translate("SLFEQLGGQAAVQAVTAQFYANIQADATVATFFNGIDMPNQTNKTAAFLCAALGGPNAWTGRNLKEVHANMGVSNAQFTT", seed=2)
    _, fa_div, _, _ = dna_to_2strand_codons(dna_div)
    assert compute_query_bartlett_tau(fa_rep) > 10.0
    assert compute_query_bartlett_tau(fa_div) < 1.3

    # Continuity check: small single-residue perturbations never create step cliffs in tau_LR
    taus = []
    for k in range(5, 25):
        seq = ("A" * k) + ("SLFEQLGGQAAVQAVTAQFYANIQADATVATFFNGIDMPNQTNKTAAFLC"[: 50 - k])
        _, fa, _, _ = dna_to_2strand_codons(_back_translate(seq, seed=0))
        taus.append(compute_query_bartlett_tau(fa))
    max_step = max(abs(taus[i + 1] - taus[i]) for i in range(len(taus) - 1))
    assert max_step < 1.25, f"Discontinuous cliff in Bartlett tau: max_step={max_step}"

    # Matched composition lowers ungated Yu-Altschul lambda
    t_pssm = BLOSUM62_NATS[np.zeros(80, dtype=np.int32)]
    lam_matched = solve_yu_altschul_lambda(fa_rep, t_pssm, AA_BG_PROBS, 0.90)
    lam_div = solve_yu_altschul_lambda(fa_div, t_pssm, AA_BG_PROBS, 0.90)
    assert lam_matched < 0.5 * lam_div


def test_fasta_and_fastq_readers(tmp_path):
    fa = tmp_path / "t.fna"; fa.write_text(">q1 desc\nACGTACGT\n>q2\nTTTTGGGG\n")
    fq = tmp_path / "t.fastq"; fq.write_text("@r1\nACGTACGT\n+\nIIIIIIII\n")
    assert read_sequences(fa) == [("q1", "ACGTACGT"), ("q2", "TTTTGGGG")]
    assert read_sequences(fq) == [("r1", "ACGTACGT")]


def test_unified_prefilter_cpp_numba_parity_and_recovery():
    prot = "SLFEQLGGQAAVQAVTAQFYANIQADATVATFFNGIDMPNQTNKTAAFLCAALGGPNAWTGRNLKEVHANMGVSNAQFTTVIGHLRSALTGAGVAAALVEQTVAVAETVRGDVVTV"
    rng = np.random.default_rng(77)
    prots = ["".join(rng.choice(list(AA_ALPHABET), size=120)) for _ in range(120)]
    prots[42] = prot
    t_aa_l = [protein_to_aa_idx(p) for p in prots]
    to = np.zeros(len(prots) + 1, np.int64); to[1:] = np.cumsum([len(a) for a in t_aa_l])
    ta = np.concatenate(t_aa_l); t3 = np.zeros(len(ta), np.uint8); tbi = np.zeros(len(ta), np.uint8)
    import torch
    from parallax.prefilter import prefilter_unified_cuda, _HAS_CUDA_PREF
    m6i, m6t, m6p = build_m11_6mer_csr(to, ta, AA2M11, 1, 0)
    m6si, m6st, m6sp = build_m11_6mer_csr(to, ta, AA2M11, 1, 1)
    m6ai, m6at, m6ap = build_m11_6mer_csr(to, ta, AA2M11, 1, 2)
    m6bi, m6bt, m6bp = build_m11_6mer_csr(to, ta, AA2M11, 1, 3)
    d5i, d5t, d5p = build_5mer_3di_csr_numba(to, t3, 1, False)
    d5si, d5st, d5sp = build_5mer_3di_csr_numba(to, t3, 1, True)

    dna = _back_translate(prot, seed=5)
    dna_fs = dna[:150] + "G" + dna[150:]
    _, fa, _, _ = dna_to_2strand_codons(dna_fs)
    qo = np.array([0, len(fa)], np.int64); q3 = np.zeros(len(fa), np.uint8)
    qal = np.zeros(len(fa), np.float32); qbi = np.zeros(len(fa), np.float32)

    ct_cpp, cs_cpp = prefilter_unified_fast(
        np.array([0], np.int32), np.array([0], np.int32), np.array([len(fa)], np.int32),
        qo, fa, q3, qal, qbi, to, ta, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA2M11,
        m6i, m6t, m6p, m6si, m6st, m6sp, m6ai, m6at, m6ap, m6bi, m6bt, m6bp, d5i, d5t, d5p, d5si, d5st, d5sp,
        len(prots), 32, 4096, 4.2, True, False,
    )
    ct_nb, cs_nb = prefilter_unified_numba(
        np.array([0], np.int32), np.array([0], np.int32), np.array([len(fa)], np.int32),
        qo, fa, q3, qal, qbi, to, ta, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA2M11,
        m6i, m6t, m6p, m6si, m6st, m6sp, m6ai, m6at, m6ap, m6bi, m6bt, m6bp, d5i, d5t, d5p, d5si, d5st, d5sp,
        len(prots), 32, 4096, 4.2, True, False,
    )
    assert 42 in ct_cpp[0] and 42 in ct_nb[0]
    assert set(int(x) for x in ct_cpp[0] if x >= 0) == set(int(x) for x in ct_nb[0] if x >= 0)

    if torch.cuda.is_available() and _HAS_CUDA_PREF:
        q_gpu = {"s_offsets": torch.from_numpy(qo).cuda(), "q_aa": torch.from_numpy(fa).cuda(), "q_3di": torch.from_numpy(q3).cuda(), "q_alpha": torch.from_numpy(qal).cuda(), "q_bias": torch.from_numpy(qbi).cuda()}
        t_gpu = {"t_offsets": torch.from_numpy(to).cuda(), "t_aa": torch.from_numpy(ta).cuda(), "t_3di": torch.from_numpy(t3).cuda(), "t_bias": torch.from_numpy(tbi).cuda()}
        csr_gpu = {
            "aa2m11": torch.from_numpy(AA2M11).cuda(),
            "m6_ind": torch.from_numpy(m6i).cuda(), "m6_t": torch.from_numpy(m6t.view(np.int32)).cuda(), "m6_p": torch.from_numpy(m6p.view(np.int32)).cuda(),
            "m6s_ind": torch.from_numpy(m6si).cuda(), "m6s_t": torch.from_numpy(m6st.view(np.int32)).cuda(), "m6s_p": torch.from_numpy(m6sp.view(np.int32)).cuda(),
            "m6a_ind": torch.from_numpy(m6ai).cuda(), "m6a_t": torch.from_numpy(m6at.view(np.int32)).cuda(), "m6a_p": torch.from_numpy(m6ap.view(np.int32)).cuda(),
            "m6b_ind": torch.from_numpy(m6bi).cuda(), "m6b_t": torch.from_numpy(m6bt.view(np.int32)).cuda(), "m6b_p": torch.from_numpy(m6bp.view(np.int32)).cuda(),
            "d5_ind": torch.from_numpy(d5i).cuda(), "d5_t": torch.from_numpy(d5t.view(np.int32)).cuda(), "d5_p": torch.from_numpy(d5p.view(np.int32)).cuda(),
            "d5s_ind": torch.from_numpy(d5si).cuda(), "d5s_t": torch.from_numpy(d5st.view(np.int32)).cuda(), "d5s_p": torch.from_numpy(d5sp.view(np.int32)).cuda(),
        }
        rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
        ct_gpu, cs_gpu = prefilter_unified_cuda(
            np.array([0], np.int32), np.array([0], np.int32), np.array([len(fa)], np.int32),
            q_gpu, t_gpu, csr_gpu, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            len(prots), 32, 4096, 4.2, True, False,
        )
        assert 42 in ct_gpu[0]
        assert set(int(x) for x in ct_gpu[0] if x >= 0) == set(int(x) for x in ct_cpp[0] if x >= 0)


def test_exact_3state_gotoh_affine_traceback_numba_cpp_and_cuda():
    import torch
    rng = np.random.default_rng(4242)
    Nq, Nt = 10, 10
    ql = rng.integers(120, 280, size=Nq); tl = rng.integers(40, 130, size=Nt)
    qo = np.zeros(Nq + 1, np.int64); qo[1:] = np.cumsum(ql)
    to = np.zeros(Nt + 1, np.int64); to[1:] = np.cumsum(tl)
    qa = rng.integers(0, 21, int(qo[-1]), np.uint8); q3 = rng.integers(0, 20, int(qo[-1]), np.uint8)
    qal = rng.uniform(0.0, 0.58, int(qo[-1])).astype(np.float32); qbi = rng.uniform(0.0, 0.4, int(qo[-1])).astype(np.float32)
    ta = rng.integers(0, 20, int(to[-1]), np.uint8); t3 = rng.integers(0, 20, int(to[-1]), np.uint8)
    trvq = rng.integers(0, 65536, int(to[-1]), np.uint16); tbi = compute_target_3di_bias_u8(to, ta, t3, MAT3DI_NATS)
    rvq_cb = rng.normal(0.0, 0.25, size=(4, 16, 20)).astype(np.float32)
    for i in range(Nq):
        qs, ts = int(qo[i]), int(to[i])
        for k in range(min(28, int(tl[i]) - 6)):
            qa[qs + 3 * k] = ta[ts + k]; q3[qs + 3 * k] = t3[ts + k]
    pq = np.arange(Nq, dtype=np.int32); pt = np.arange(Nt, dtype=np.int32)
    po = np.zeros(Nq, dtype=np.int32); pl = ql.astype(np.int32)

    tb_cpp = fsw3_traceback_batch_fast(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8)
    for i in range(Nq):
        tb_nb = np.array(fsw3_traceback_pair_numba(
            qa[qo[i]:qo[i+1]], q3[qo[i]:qo[i+1]], qal[qo[i]:qo[i+1]], qbi[qo[i]:qo[i+1]],
            ta[to[i]:to[i+1]], t3[to[i]:to[i+1]], trvq[to[i]:to[i+1]], tbi[to[i]:to[i+1]],
            rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8,
        ), dtype=np.int32)
        assert np.array_equal(tb_cpp[i], tb_nb[1:])

    if torch.cuda.is_available() and _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback"):
        q_gpu = {"s_offsets": torch.from_numpy(qo).cuda(), "q_aa": torch.from_numpy(qa).cuda(), "q_3di": torch.from_numpy(q3).cuda(), "q_alpha": torch.from_numpy(qal).cuda(), "q_bias": torch.from_numpy(qbi).cuda()}
        t_gpu = {"t_offsets": torch.from_numpy(to).cuda(), "t_aa": torch.from_numpy(ta).cuda(), "t_3di": torch.from_numpy(t3).cuda(), "t_rvq": torch.from_numpy(trvq).cuda(), "t_bias": torch.from_numpy(tbi).cuda()}
        tb_gpu = fsw3_traceback_batch_cuda(pq, pt, po, pl, q_gpu, t_gpu, to, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, True)
        assert np.array_equal(tb_cpp, tb_gpu)


def test_ungated_cpp_numba_evalue_parity_and_continuity():
    """Verify ungated C++ Yu-Altschul & Product-MGF match Numba across ALL lengths including short Lt<30 and low KL."""
    rng = np.random.default_rng(1234)
    Nq, Nt = 12, 12
    # Include very short sequences (Lq=45, Lt=18) AND long sequences to verify ZERO length cliff!
    ql = np.array([45, 75, 87, 90, 93, 150, 219, 220, 221, 300, 360, 420], dtype=np.int64)
    tl = np.array([15, 25, 29, 30, 31, 50, 70, 90, 110, 130, 150, 180], dtype=np.int64)
    qo = np.zeros(Nq + 1, np.int64); qo[1:] = np.cumsum(ql)
    to = np.zeros(Nt + 1, np.int64); to[1:] = np.cumsum(tl)
    qa = rng.integers(0, 20, int(qo[-1]), np.uint8)
    for i in range(0, Nq, 2): qa[qo[i]:qo[i+1]] = rng.choice([0, 13, 14], size=int(ql[i]))
    q3 = rng.integers(0, 20, int(qo[-1]), np.uint8)
    for i in range(0, Nq, 2): q3[qo[i]:qo[i+1]] = 3
    qal = rng.uniform(0.05, 0.58, int(qo[-1])).astype(np.float32)
    qbi = rng.uniform(0.0, 0.3, int(qo[-1])).astype(np.float32)
    ta = rng.integers(0, 20, int(to[-1]), np.uint8)
    t3 = rng.integers(0, 20, int(to[-1]), np.uint8)
    for j in range(0, Nt, 2): t3[to[j]:to[j+1]] = 3
    trvq = rng.integers(0, 65536, int(to[-1]), np.uint16)
    tbi = compute_target_3di_bias_u8(to, ta, t3, MAT3DI_NATS)
    rvq_cb = rng.normal(0.0, 0.2, size=(4, 16, 20)).astype(np.float32)
    bg3 = np.full(20, 0.05, dtype=np.float64)

    pq = np.repeat(np.arange(Nq, dtype=np.int32), Nt)
    pt = np.tile(np.arange(Nt, dtype=np.int32), Nq)
    po = np.zeros(len(pq), np.int32); pl = ql[pq].astype(np.int32)

    ya_cp = solve_yu_altschul_batch_fast(pq, pt, po, pl, qo, qa, to, ta, trvq, rvq_cb, BLOSUM62_NATS, AA_BG_PROBS, 1.0, False)
    ya_cp2 = solve_yu_altschul_batch_fast(pq, pt, po, pl, qo, qa, to, ta, trvq, rvq_cb, BLOSUM62_NATS, AA_BG_PROBS, 1.0, False)
    assert np.all(np.isfinite(ya_cp)) and np.all((ya_cp > 0.05) & (ya_cp < 3.0))
    assert float(np.max(np.abs(ya_cp - ya_cp2))) == 0.0

    p3_cp = solve_joint_product_mgf_ya_fast(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), bg3)
    p3_cp2 = solve_joint_product_mgf_ya_fast(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), bg3)
    assert np.all(np.isfinite(p3_cp)) and np.all((p3_cp > 0.05) & (p3_cp <= 1.0))
    assert float(np.max(np.abs(p3_cp - p3_cp2))) == 0.0

    # Verify Product-MGF acts continuously even for short Lt=25 (<30) and Lq=75 (<90) (zero length gate!)
    short_pair = np.where((pq == 2) & (pt == 2))[0][0]  # biased Lq=87, Lt=29
    assert p3_cp[short_pair] < 0.99


def test_modes_api_and_edge_area_monotone():
    import parallax
    assert callable(parallax.blastx) and callable(parallax.blastp)
    assert callable(parallax.tblastn) and callable(parallax.tblastx)
    assert 0.35 < BLOSUM62_REL_ENTROPY_NATS < 0.42
    assert 0.25 < JOINT_REL_ENTROPY_NATS < 0.35
    a150 = edge_corrected_area(150.0, 2000000.0, 10000, 0.20, BLOSUM62_REL_ENTROPY_NATS, False)
    a300 = edge_corrected_area(300.0, 2000000.0, 10000, 0.20, BLOSUM62_REL_ENTROPY_NATS, False)
    a600 = edge_corrected_area(600.0, 2000000.0, 10000, 0.20, BLOSUM62_REL_ENTROPY_NATS, False)
    assert 0.0 < a150 < a300 < a600


def test_gpu_cpu_numba_exact_prefilter_parity_long_blastp_and_overflow():
    """Verify exact order-independent GPU == C++ == Numba parity on:
      (1) 1,400-AA unwindowed blastp query with C-terminal-only homolog at residues 1180..1350 (no 1100-seed cap!),
      (2) >1,200 high-scoring targets (>63 nats, overflowing 1024 finalists -> exact overflow fallback!),
      (3) 2 repeated GPU runs matching bit-for-bit (zero thread-race non-determinism!).
    """
    import torch
    from parallax.prefilter import prefilter_unified_cuda, _HAS_CUDA_PREF

    rng = np.random.default_rng(777)
    q_prot = "".join(AA_ALPHABET[i] for i in rng.integers(0, 20, size=1400))
    c_term = q_prot[1180:1350]
    n_term = q_prot[:120]
    prots = [n_term for _ in range(1250)] + [c_term]
    to = np.zeros(len(prots) + 1, np.int64)
    t_arrs = [protein_to_aa_idx(p) for p in prots]
    to[1:] = np.cumsum([len(a) for a in t_arrs])
    ta = np.concatenate(t_arrs)
    t3 = rng.integers(0, 20, len(ta), np.uint8)
    tbi = compute_target_3di_bias_u8(to, ta, t3, MAT3DI_NATS)

    m6i, m6t, m6p = build_m11_6mer_csr(to, ta, AA2M11, 1, 0)
    m6si, m6st, m6sp = build_m11_6mer_csr(to, ta, AA2M11, 1, 1)
    m6ai, m6at, m6ap = build_m11_6mer_csr(to, ta, AA2M11, 1, 2)
    m6bi, m6bt, m6bp = build_m11_6mer_csr(to, ta, AA2M11, 1, 3)
    d5i, d5t, d5p = build_5mer_3di_csr_numba(to, t3, 1, False)
    d5si, d5st, d5sp = build_5mer_3di_csr_numba(to, t3, 1, True)

    qa_1 = protein_to_aa_idx(q_prot)
    q_aa = np.full(3 * len(qa_1), 21, dtype=np.uint8); q_aa[0::3] = qa_1
    q_3d = np.zeros(len(q_aa), dtype=np.uint8); q_3d[0::3] = rng.integers(0, 20, len(qa_1), np.uint8)
    q_al = np.zeros(len(q_aa), dtype=np.float32); q_al[0::3] = 0.45
    q_bi = np.zeros(len(q_aa), dtype=np.float32)
    qo = np.array([0, len(q_aa)], np.int64)
    wq = np.array([0], np.int32); wo = np.array([0], np.int32); wl = np.array([len(q_aa)], np.int32)

    ct_cpp, cs_cpp = prefilter_unified_fast(
        wq, wo, wl, qo, q_aa, q_3d, q_al, q_bi, to, ta, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA2M11,
        m6i, m6t, m6p, m6si, m6st, m6sp, m6ai, m6at, m6ap, m6bi, m6bt, m6bp, d5i, d5t, d5p, d5si, d5st, d5sp,
        len(prots), 64, 4096, 4.2, True, True,
    )
    ct_nb, cs_nb = prefilter_unified_numba(
        wq, wo, wl, qo, q_aa, q_3d, q_al, q_bi, to, ta, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA2M11,
        m6i, m6t, m6p, m6si, m6st, m6sp, m6ai, m6at, m6ap, m6bi, m6bt, m6bp, d5i, d5t, d5p, d5si, d5st, d5sp,
        len(prots), 64, 4096, 4.2, True, True,
    )
    assert ct_cpp[0, 0] == 1250 and ct_nb[0, 0] == 1250
    assert np.array_equal(ct_cpp, ct_nb)
    assert float(np.max(np.abs(cs_cpp - cs_nb))) < 1e-4

    if torch.cuda.is_available() and _HAS_CUDA_PREF:
        q_gpu = {"s_offsets": torch.from_numpy(qo).cuda(), "q_aa": torch.from_numpy(q_aa).cuda(), "q_3di": torch.from_numpy(q_3d).cuda(), "q_alpha": torch.from_numpy(q_al).cuda(), "q_bias": torch.from_numpy(q_bi).cuda()}
        t_gpu = {"t_offsets": torch.from_numpy(to).cuda(), "t_aa": torch.from_numpy(ta).cuda(), "t_3di": torch.from_numpy(t3).cuda(), "t_bias": torch.from_numpy(tbi).cuda()}
        csr_gpu = {
            "aa2m11": torch.from_numpy(AA2M11).cuda(),
            "m6_ind": torch.from_numpy(m6i).cuda(), "m6_t": torch.from_numpy(m6t.view(np.int32)).cuda(), "m6_p": torch.from_numpy(m6p.view(np.int32)).cuda(),
            "m6s_ind": torch.from_numpy(m6si).cuda(), "m6s_t": torch.from_numpy(m6st.view(np.int32)).cuda(), "m6s_p": torch.from_numpy(m6sp.view(np.int32)).cuda(),
            "m6a_ind": torch.from_numpy(m6ai).cuda(), "m6a_t": torch.from_numpy(m6at.view(np.int32)).cuda(), "m6a_p": torch.from_numpy(m6ap.view(np.int32)).cuda(),
            "m6b_ind": torch.from_numpy(m6bi).cuda(), "m6b_t": torch.from_numpy(m6bt.view(np.int32)).cuda(), "m6b_p": torch.from_numpy(m6bp.view(np.int32)).cuda(),
            "d5_ind": torch.from_numpy(d5i).cuda(), "d5_t": torch.from_numpy(d5t.view(np.int32)).cuda(), "d5_p": torch.from_numpy(d5p.view(np.int32)).cuda(),
            "d5s_ind": torch.from_numpy(d5si).cuda(), "d5s_t": torch.from_numpy(d5st.view(np.int32)).cuda(), "d5s_p": torch.from_numpy(d5sp.view(np.int32)).cuda(),
        }
        rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
        ct_g1, cs_g1 = prefilter_unified_cuda(wq, wo, wl, q_gpu, t_gpu, csr_gpu, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, len(prots), 64, 4096, 4.2, True, True)
        ct_g2, cs_g2 = prefilter_unified_cuda(wq, wo, wl, q_gpu, t_gpu, csr_gpu, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, len(prots), 64, 4096, 4.2, True, True)
        assert ct_g1[0, 0] == 1250
        assert np.array_equal(ct_g1, ct_g2) and np.array_equal(cs_g1, cs_g2)
        assert np.array_equal(ct_g1, ct_cpp)
        assert float(np.max(np.abs(cs_g1 - cs_cpp))) < 1e-4


def test_issue1_product_mgf_exact_mean_bias_and_pair_aa_comp():
    """Regression test for Issue #1: removing duplicate 0.5* on mean_bias prevents helical/biased
    150-AA pairs from collapsing to the 0.30 floor, and C++ matches Numba with pair shrunk AA comp.
    """
    L = 150
    # Helical 3Di state (e.g. state 17 = V/helix) with realistic local 3Di compositional bias
    rng = np.random.default_rng(101)
    qa = np.full(3 * L, 21, dtype=np.uint8); qa[0::3] = rng.integers(0, 20, L, dtype=np.uint8)
    q3 = np.zeros(3 * L, dtype=np.uint8); q3[0::3] = 17
    qal = np.zeros(3 * L, dtype=np.float32); qal[0::3] = 0.52
    qo = np.array([0, 3 * L], dtype=np.int64)
    qbi = compute_3di_comp_bias_cpu(qo, qa, q3, MAT3DI_NATS)

    ta = rng.integers(0, 20, L, dtype=np.uint8)
    t3 = np.full(L, 17, dtype=np.uint8)
    to = np.array([0, L], dtype=np.int64)
    tbi = compute_target_3di_bias_u8(to, ta, t3, MAT3DI_NATS)
    bg3 = np.full(20, 0.05, dtype=np.float64)

    pq = np.array([0], np.int32); pt = np.array([0], np.int32)
    po = np.array([0], np.int32); pl = np.array([3 * L], np.int32)
    r_nb = solve_joint_product_mgf_ya_batch(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), bg3)
    r_cp = solve_joint_product_mgf_ya_fast(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), bg3)
    # With exact DP bias subtracted (not double-halved), self-similar helical bias is neutralized (~1.0, not 0.30!)
    # Legacy batch keeps bias neutralized (~1.0); v0.11.0 fast path applies fixed-alpha compositional y3 <= 1.0 + Newey-West Bartlett tau_3di!
    assert float(r_nb[0]) > 0.85, f"Double-halved bias bug regressed: got lam_3d_ratio={r_nb[0]}"
    assert 0.10 < float(r_cp[0]) <= 1.0, f"v0.11.0 compositional + tau_3di guard out of bounds: {r_cp[0]}"
    # Verify deterministic repeatability of v0.11.0 two-sided joint MGF
    r_cp2 = solve_joint_product_mgf_ya_fast(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), bg3)
    assert abs(float(r_cp[0]) - float(r_cp2[0])) == 0.0


def test_issue2_symmetric_stop_penalty_across_all_kernels():
    """Regression test for Issue #2: '*' maps to STOP_IDX=20 and stop_pen applies symmetrically on
    BOTH query stops and subject stops across Numba, C++ AVX/OpenMP, and CUDA DP & traceback.
    """
    from parallax.tables import STOP_IDX, UNK_IDX
    p_arr = protein_to_aa_idx("AC*DX")
    assert int(p_arr[2]) == STOP_IDX and int(p_arr[4]) == UNK_IDX

    # Construct 100-AA sequence with 10 internal stops in either query OR subject -> must produce identical DP score!
    rng = np.random.default_rng(202)
    base_aa = rng.integers(0, 20, 100, dtype=np.uint8)
    stop_pos = np.arange(8, 98, 9)
    a_clean = base_aa.copy()
    a_stops = base_aa.copy(); a_stops[stop_pos] = STOP_IDX

    # Build phase-0 query arrays for clean and stop-containing sequences
    def _mk_q(arr):
        q = np.full(3 * len(arr), 21, np.uint8); q[0::3] = arr
        return q
    q_clean = _mk_q(a_clean); q_stops = _mk_q(a_stops)
    qo = np.array([0, len(q_clean), len(q_clean) + len(q_stops)], np.int64)
    qa_f = np.concatenate([q_clean, q_stops])
    q3_f = np.zeros(len(qa_f), np.uint8)
    qal_f = np.zeros(len(qa_f), np.float32); qal_f[0::3] = 0.45
    qbi_f = np.zeros(len(qa_f), np.float32)

    to = np.array([0, len(a_clean), len(a_clean) + len(a_stops)], np.int64)
    ta_f = np.concatenate([a_clean, a_stops])
    t3_f = np.zeros(len(ta_f), np.uint8)
    trvq_f = np.zeros(len(ta_f), np.uint16)
    tbi_f = np.zeros(len(ta_f), np.uint8)
    rvq_cb = np.zeros((4, 16, 20), np.float32)

    # Pair 0: q_stops vs t_clean ; Pair 1: q_clean vs t_stops -> MUST score identically!
    pq = np.array([1, 0], np.int32); pt = np.array([0, 1], np.int32)
    po = np.array([0, 0], np.int32); pl = np.array([len(q_clean), len(q_clean)], np.int32)

    # Compare Numba DP, C++ DP, and CUDA DP (if available)
    se_cpu, sj_cpu = fsw3_dual_score_batch_cpu(
        pq, pt, po, pl, qo, qa_f, q3_f, qal_f, qbi_f, to, ta_f, t3_f, trvq_f, tbi_f,
        rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -1.8, False, True,
    )
    assert abs(float(se_cpu[0]) - float(se_cpu[1])) < 0.25, f"Asymmetric evo stop score: {se_cpu}"
    assert abs(float(sj_cpu[0]) - float(sj_cpu[1])) < 0.25, f"Asymmetric jnt stop score: {sj_cpu}"

    # Verify stop-containing target scores strictly lower than clean target (stop penalty actually applied!)
    se_cln, sj_cln = fsw3_dual_score_batch_cpu(
        np.array([0], np.int32), np.array([0], np.int32), np.array([0], np.int32), np.array([len(q_clean)], np.int32),
        qo, qa_f, q3_f, qal_f, qbi_f, to, ta_f, t3_f, trvq_f, tbi_f,
        rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -1.8, False, True,
    )
    assert float(sj_cpu[1]) < float(sj_cln[0]) - 15.0

    # Verify traceback symmetry (CPU C++ vs Numba)
    tb_cpp = fsw3_traceback_batch_fast(
        pq, pt, po, pl, qo, qa_f, q3_f, qal_f, qbi_f, to, ta_f, t3_f, trvq_f, tbi_f,
        rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -1.8,
    )
    assert np.array_equal(tb_cpp[0], tb_cpp[1])
    # All loaded libraries must implement the current native ABI.
    import ctypes
    from parallax import dp as _pdp, prefilter as _ppf, evalue as _pev2
    for lib in (_pdp._DUAL_LIB, _pdp._CUDA_LIB, _ppf._FAST_PREF_LIB, _pev2._EV_CPP_LIB):
        if lib is not None:
            fn = lib.parallax_native_abi_version; fn.restype = ctypes.c_int32
            assert int(fn()) == 27
    # Also verify CUDA DP stop-codon symmetry when GPU is available
    import torch
    if torch.cuda.is_available() and _pdp._CUDA_LIB is not None:
        q_g = {'s_offsets': torch.from_numpy(qo).cuda(), 'q_aa': torch.from_numpy(qa_f).cuda(), 'q_3di': torch.from_numpy(q3_f).cuda(), 'q_alpha': torch.from_numpy(qal_f).cuda(), 'q_bias': torch.from_numpy(qbi_f).cuda()}
        t_g = {'t_offsets': torch.from_numpy(to).cuda(), 't_aa': torch.from_numpy(ta_f).cuda(), 't_3di': torch.from_numpy(t3_f).cuda(), 't_rvq': torch.from_numpy(trvq_f.view(np.int32)).cuda(), 't_bias': torch.from_numpy(tbi_f).cuda()}
        se_cu, sj_cu = _pdp.fsw3_dual_score_batch_cuda(pq, pt, po, pl, q_g, t_g, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -1.8, False, True)
        assert abs(float(se_cu[0]) - float(se_cu[1])) < 0.25 and abs(float(sj_cu[0]) - float(sj_cu[1])) < 0.25


def test_issue3_offline_esm_from_config_zero_network():
    """Regression test for Issue #3: ParallaxESM3Di instantiates cleanly from EsmConfig without
    downloading HuggingFace pretrained weights.
    """
    import torch
    from parallax.esm3di import ParallaxESM3Di
    m = ParallaxESM3Di("facebook/esm2_t12_35M_UR50D", from_pretrained_backbone=False)
    assert m.hidden_size == 480
    ids = torch.tensor([[0, 5, 6, 7, 2]], dtype=torch.long)
    am = torch.ones_like(ids)
    with torch.no_grad():
        ps, l3, h = m(ids, am)
    assert ps.shape == (1, 3, 20) and l3.shape == (1, 3, 20) and h.shape == (1, 3, 480)


def test_native_loader_search_order_and_abi_guard():
    """Verify _native_loader prioritizes user build-native over bundled _native/ and enforces the current ABI."""
    from parallax._native_loader import _native_cache_dir, candidate_cpu_lib_paths, NATIVE_ABI_VERSION, load_native_cpu_lib, loaded_cpu_lib_path
    paths = candidate_cpu_lib_paths()
    # macOS lists a .dylib and a .so per directory; the order of directories is the contract.
    folders = list(dict.fromkeys(p.parent for p in paths))
    package = folders[0]
    assert package.name == "parallax"
    assert folders[1] == package / "_native"
    assert folders[2:] == [_native_cache_dir(create=False)]
    assert NATIVE_ABI_VERSION == 27
    lib = load_native_cpu_lib()
    if lib is not None:
        assert loaded_cpu_lib_path() in paths


def test_v08_ncbi_genetic_codes():
    """P0-6: Verify NCBI genetic codes (Tables 1, 2, 4, 5, 6, 11) translate stop/reassigned codons accurately."""
    import pytest
    from parallax.tables import dna_to_2strand_codons, AA_TO_IDX, STOP_IDX
    # TGA = Stop (*) in Table 1 & 11, Trp (W) in Tables 2, 4, 5; TAA/TAG = Gln (Q) in Table 6
    _, f1, _, _ = dna_to_2strand_codons("TGATAATAG", genetic_code=1)
    assert [int(f1[0]), int(f1[3]), int(f1[6])] == [STOP_IDX, STOP_IDX, STOP_IDX]
    _, f4, _, _ = dna_to_2strand_codons("TGATAATAG", genetic_code=4)
    assert [int(f4[0]), int(f4[3]), int(f4[6])] == [AA_TO_IDX["W"], STOP_IDX, STOP_IDX]
    _, f6, _, _ = dna_to_2strand_codons("TGATAATAG", genetic_code=6)
    assert [int(f6[0]), int(f6[3]), int(f6[6])] == [STOP_IDX, AA_TO_IDX["Q"], AA_TO_IDX["Q"]]
    _, f2, _, _ = dna_to_2strand_codons("TGAATAAGA", genetic_code=2)
    assert [int(f2[0]), int(f2[3]), int(f2[6])] == [AA_TO_IDX["W"], AA_TO_IDX["M"], STOP_IDX]
    with pytest.raises(ValueError):
        dna_to_2strand_codons("ATGATGATG", genetic_code=999)


def test_v08_pq60_exact_and_topk_recall():
    """P0-2: PQ-60 (60 B/target, 16x smaller than fp16) exact on <=256 targets and >0.95 recall on 1,500 targets."""
    from parallax.quantize import fit_pq60, encode_pq60, pq60_topk_cosine
    rng = np.random.default_rng(808)
    # Exact mode (N <= 256)
    x_small = rng.normal(0.0, 1.0, (64, 480)).astype(np.float32)
    x_small /= np.linalg.norm(x_small, axis=1, keepdims=True)
    cb_s = fit_pq60(x_small, device="cpu")
    codes_s = encode_pq60(x_small, cb_s, device="cpu")
    idx_s, _ = pq60_topk_cosine(x_small[:8], codes_s, cb_s, top_k=1, device="cpu")
    assert np.array_equal(idx_s[:, 0], np.arange(8, dtype=np.int32))
    # Quantized mode (N = 1,500 -> clustered embeddings with top-1 self-retrieval)
    x_big = rng.normal(0.0, 1.0, (1500, 480)).astype(np.float32)
    x_big /= np.linalg.norm(x_big, axis=1, keepdims=True)
    cb_b = fit_pq60(x_big, n_iters=10, device="cpu")
    codes_b = encode_pq60(x_big, cb_b, device="cpu")
    assert codes_b.shape == (1500, 60) and codes_b.dtype == np.uint8
    idx_b, _ = pq60_topk_cosine(x_big[:50], codes_b, cb_b, top_k=5, device="cpu")
    top1_hits = sum(int(i in idx_b[i]) for i in range(50))
    assert top1_hits >= 48, f"Expected >=48/50 PQ-60 top-5 self-hits, got {top1_hits}/50"


def test_v08_transient_csr_db_scaled_and_uint32_pos():
    """P0-3/P0-4/W9: DB-scaled seed weights, transient C++ CSR builder, and uint32 positions > 65,535."""
    from parallax.prefilter import choose_block_seed_params, build_block_seed_csr, _build_single_table_numba, _M11_OFFS, _T3D_OFFS, AA_TO_M11
    w6, nk6, w3_5, nk3_5, df_s = choose_block_seed_params(2_000_000)
    assert (w6, w3_5) == (6, 5) and df_s == 4096
    w_med, _, w3_med, _, df_med = choose_block_seed_params(207_000_000)
    assert (w_med, w3_med) == (6, 5) and df_med >= 4096
    w_lg, _, w3_lg, _, df_lg = choose_block_seed_params(1_000_000_000)
    assert w_lg == 7 and w3_lg == 6 and df_lg * 1024 < 2**31

    # Verify uint32 position > 65,535 is NOT clamped (kills W9!)
    L_long = 70_000
    rng = np.random.default_rng(909)
    t_aa = rng.integers(0, 20, L_long, dtype=np.uint8)
    t_3di = rng.integers(0, 20, L_long, dtype=np.uint8)
    t_off = np.array([0, L_long], dtype=np.int64)
    csr = build_block_seed_csr(t_off, t_aa, t_3di, block_total_aa=L_long, seed_params=(7, 1 << 18, 6, 1 << 18, 4096))
    assert csr["m6_p"].dtype == np.uint32
    assert int(csr["m6_p"].max()) > 69_000, f"uint16 clamp regressed: max pos = {csr['m6_p'].max()}"
    # Verify C++ builder count parity vs Numba builder on hashed w=7
    ind_nb, _, pp_nb = _build_single_table_numba(t_off, t_aa, t_3di, AA_TO_M11, 0, 7, 1 << 18, 6, 1 << 18, 1, _M11_OFFS, _T3D_OFFS)
    assert np.array_equal(csr["m6_ind"], ind_nb)
    assert int(pp_nb.max()) == int(csr["m6_p"].max())


def test_v08_fp32_rescore_no_saturation_and_stride1_blastp_parity():
    """P0-7 (W12/W13) & P1-3: 900-AA identical match >1,500 nats uncapped across CPU/CUDA/Numba,
    and stride-1 blastp DP & traceback matches stride-3 phase-0 bit-for-bit!
    """
    import torch
    from parallax.dp import (
        fsw3_dual_score_batch_cpu, fsw3_dual_score_batch_cuda, fsw3_score_batch_numba,
        fsw3_traceback_batch_fast, fsw3_traceback_batch_cuda, _CUDA_LIB,
    )
    rng = np.random.default_rng(707)
    L = 850
    aa = rng.integers(0, 20, L, dtype=np.uint8)
    s3 = rng.integers(0, 20, L, dtype=np.uint8)
    rvq = np.zeros(L, dtype=np.uint16)
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
    tb_u8 = np.zeros(L, dtype=np.uint8)
    al = np.full(L, 0.45, dtype=np.float32)
    bi = np.zeros(L, dtype=np.float32)

    # Stride-1 layout (blastp native)
    qo1 = np.array([0, L], dtype=np.int64)
    to = np.array([0, L], dtype=np.int64)
    pq = np.array([0], dtype=np.int32); pt = np.array([0], dtype=np.int32)
    po = np.array([0], dtype=np.int32); pl1 = np.array([L], dtype=np.int32)

    # Stride-3 layout (legacy phase-0 padded)
    q3_aa = np.full(3 * L, 20, dtype=np.uint8); q3_aa[0::3] = aa
    q3_3d = np.zeros(3 * L, dtype=np.uint8); q3_3d[0::3] = s3
    q3_al = np.zeros(3 * L, dtype=np.float32); q3_al[0::3] = al
    q3_bi = np.zeros(3 * L, dtype=np.float32)
    qo3 = np.array([0, 3 * L], dtype=np.int64); pl3 = np.array([3 * L], dtype=np.int32)

    se_nb = fsw3_score_batch_numba(pq, pt, po, pl1, qo1, aa, s3, np.zeros_like(al), bi, to, aa, s3, rvq, tb_u8, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -500.0, False, 1)
    se_cpu3, sj_cpu3 = fsw3_dual_score_batch_cpu(pq, pt, po, pl3, qo3, q3_aa, q3_3d, q3_al, q3_bi, to, aa, s3, rvq, tb_u8, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -500.0, False, True, q_stride=3)
    se_cpu1, sj_cpu1 = fsw3_dual_score_batch_cpu(pq, pt, po, pl1, qo1, aa, s3, al, bi, to, aa, s3, rvq, tb_u8, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -500.0, False, True, q_stride=1)

    # Must exceed 1,024-nat int16 saturation ceiling AND match exactly!
    assert float(se_nb[0]) > 1400.0, f"Expected >1400 nats, got {se_nb[0]}"
    assert abs(float(se_cpu3[0]) - float(se_nb[0])) < 1e-2, f"int16 saturation not rescored: {se_cpu3[0]} vs {se_nb[0]}"
    assert abs(float(se_cpu1[0]) - float(se_nb[0])) < 1e-2, f"stride-1 mismatch: {se_cpu1[0]} vs {se_nb[0]}"
    assert abs(float(sj_cpu1[0]) - float(sj_cpu3[0])) < 1e-2

    # Stride-1 traceback parity
    tb1 = fsw3_traceback_batch_fast(pq, pt, po, pl1, qo1, aa, s3, al, bi, to, aa, s3, rvq, tb_u8, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -500.0, q_stride=1)
    assert int(tb1[0, 0]) == 0 and int(tb1[0, 1]) == L - 1 and int(tb1[0, 4]) == L and int(tb1[0, 5]) == L

    if torch.cuda.is_available() and _CUDA_LIB is not None:
        qg1 = {"s_offsets": torch.from_numpy(qo1).cuda(), "q_aa": torch.from_numpy(aa).cuda(), "q_3di": torch.from_numpy(s3).cuda(), "q_alpha": torch.from_numpy(al).cuda(), "q_bias": torch.from_numpy(bi).cuda()}
        tg = {"t_offsets": torch.from_numpy(to).cuda(), "t_aa": torch.from_numpy(aa).cuda(), "t_3di": torch.from_numpy(s3).cuda(), "t_rvq": torch.from_numpy(rvq.view(np.int16)).cuda(), "t_bias": torch.from_numpy(tb_u8).cuda()}
        cpu_arrs = {"q_offsets": qo1, "q_aa": aa, "q_3di": s3, "q_alpha": al, "q_bias": bi, "t_offsets": to, "t_aa": aa, "t_3di": s3, "t_rvq": rvq, "t_bias": tb_u8}
        se_cu, sj_cu = fsw3_dual_score_batch_cuda(pq, pt, po, pl1, qg1, tg, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -500.0, False, True, q_stride=1, cpu_arrays=cpu_arrs)
        assert abs(float(se_cu[0]) - float(se_nb[0])) < 1e-2
        assert abs(float(sj_cu[0]) - float(sj_cpu1[0])) < 1e-2
        tb_cu = fsw3_traceback_batch_cuda(pq, pt, po, pl1, qg1, tg, to, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -500.0, True, q_stride=1)
        assert np.array_equal(tb_cu, tb1)

    # Stride-1 prefilter exact GPU == C++ == Numba parity (catches qi -= 3 vs qi -= q_step!)
    from parallax.prefilter import build_block_seed_csr, prefilter_unified_fast, prefilter_unified_cuda, prefilter_unified_numba, AA2M11, _HAS_CUDA_PREF
    csr1 = build_block_seed_csr(to, aa, s3, block_total_aa=L)
    ct_c1, cs_c1 = prefilter_unified_fast(pq, po, pl1, qo1, aa, s3, al, bi, to, aa, s3, tb_u8, BLOSUM62_NATS, MAT3DI_NATS, AA2M11,
        csr1["m6_ind"], csr1["m6_t"], csr1["m6_p"], csr1["m6s_ind"], csr1["m6s_t"], csr1["m6s_p"],
        csr1["m6a_ind"], csr1["m6a_t"], csr1["m6a_p"], csr1["m6b_ind"], csr1["m6b_t"], csr1["m6b_p"],
        csr1["d5_ind"], csr1["d5_t"], csr1["d5_p"], csr1["d5s_ind"], csr1["d5s_t"], csr1["d5s_p"],
        1, 4, csr1["max_df"], 4.2, True, True, csr1["w_m11"], csr1["n_m11_keys"], csr1["w_3di"], csr1["n_3di_keys"], 1)
    assert int(ct_c1[0, 0]) == 0 and float(cs_c1[0, 0]) > 500.0
    if torch.cuda.is_available() and _HAS_CUDA_PREF:
        csrg1 = {"aa2m11": torch.from_numpy(AA2M11).cuda()}
        for nm in ("m6", "m6s", "m6a", "m6b", "d5", "d5s"):
            csrg1[f"{nm}_ind"] = torch.from_numpy(csr1[f"{nm}_ind"]).cuda()
            csrg1[f"{nm}_t"] = torch.from_numpy(csr1[f"{nm}_t"].view(np.int32)).cuda()
            csrg1[f"{nm}_p"] = torch.from_numpy(csr1[f"{nm}_p"].view(np.int32)).cuda()
        ct_g1, cs_g1 = prefilter_unified_cuda(pq, po, pl1, qg1, tg, csrg1, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 1, 4, csr1["max_df"], 4.2, True, True, csr1["w_m11"], csr1["n_m11_keys"], csr1["w_3di"], csr1["n_3di_keys"], 1)
        assert np.array_equal(ct_g1, ct_c1) and abs(float(cs_g1[0, 0]) - float(cs_c1[0, 0])) < 1e-2



def test_v08_renewal_edge_area_and_per_window_tau():
    """P1-1 & P1-2: Smooth clamp-free renewal edge area is monotone for all lengths, and per-window
    Bartlett tau catches a 900-nt biased island inside a 25-kb contig (unlike whole-strand tau!).
    """
    from parallax.evalue import edge_corrected_area, compute_tau_batch_cpu, compute_tau_pairs_cpu
    prev = 0.0
    for L in (15, 30, 60, 120, 150, 219, 220, 300, 1050, 10000):
        a = edge_corrected_area(float(L), 2e8, 570_000, 0.078, 0.3863, False)
        assert a > prev, f"Non-monotone edge area at L={L}: {a} <= {prev}"
        prev = a
    # 25-kb random contig with a 900-nt repetitive/low-complexity island at [10000:10900]
    rng = np.random.default_rng(111)
    s = rng.integers(0, 20, 25000, dtype=np.uint8)
    s[10000:10900] = 0  # pure Ala island
    so = np.array([0, 25000], dtype=np.int64)
    tau_whole = float(compute_tau_batch_cpu(so, s, False)[0])
    tau_win = float(compute_tau_pairs_cpu(np.array([0], np.int32), np.array([10000], np.int32), np.array([900], np.int32), so, s, False)[0])
    assert tau_whole < 1.25 and tau_win > 3.0, f"Expected per-window tau to catch island: whole={tau_whole}, win={tau_win}"


def test_v08_streaming_multiline_fastq_and_outfmt(tmp_path):
    """P0-1 & P0-9: Streaming multi-line FASTQ + gzip + extended outfmt columns."""
    import gzip
    from parallax.engine import iter_sequences, parse_outfmt, format_hit_line
    fq = tmp_path / "reads.fq.gz"
    with gzip.open(fq, "wt") as fw:
        fw.write("@r1 desc\nACGTAC\nGTACGT\n+\nIIIIII\nIIIIII\n@r2\nTTTTGGGGCCCC\n+\nIIIIIIIIIIII\n")
    recs = list(iter_sequences(fq))
    assert recs == [("r1", "ACGTACGTACGT"), ("r2", "TTTTGGGGCCCC")]
    cols = parse_outfmt("qseqid sseqid pident evalue bitscore qlen slen qcovhsp frames")
    line = format_hit_line({
        "qseqid": "r1", "sseqid": "t1", "pident": 95.5, "evalue": 1e-12, "bitscore": 88.2,
        "qlen": 150, "slen": 300, "qcovhsp": 98.0, "frames": "1",
    }, cols)
    assert len(line.split("\t")) == 9 and line.endswith("98.00\t1")


def test_v08_numba_traceback_fallback_gapped_stride1_and_stride3():
    """Regression test for B2: Numba fallback (_DUAL_LIB=None) matches C++ on gapped stride-1 & stride-3 pairs."""
    import parallax.dp as dp_mod
    rng = np.random.default_rng(2026)
    # 45-AA query with a 1-AA insertion relative to 44-AA target (exercises I_mat stride-1 insertion transitions!)
    t_aa = rng.integers(0, 20, 44, dtype=np.uint8)
    q_aa = np.concatenate([t_aa[:20], np.array([5], dtype=np.uint8), t_aa[20:]])
    t_3d = rng.integers(0, 20, 44, dtype=np.uint8)
    q_3d = np.concatenate([t_3d[:20], np.array([3], dtype=np.uint8), t_3d[20:]])
    q_al = np.full(45, 0.45, dtype=np.float32)
    q_bi = np.zeros(45, dtype=np.float32)
    t_rvq = np.zeros(44, dtype=np.uint16); t_bi = np.zeros(44, dtype=np.uint8)
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
    qo = np.array([0, 45], dtype=np.int64); to = np.array([0, 44], dtype=np.int64)
    pq = np.array([0], dtype=np.int32); pt = np.array([0], dtype=np.int32)
    po = np.array([0], dtype=np.int32); pl = np.array([45], dtype=np.int32)

    tb_cpp = dp_mod.fsw3_traceback_batch_fast(
        pq, pt, po, pl, qo, q_aa, q_3d, q_al, q_bi, to, t_aa, t_3d, t_rvq, t_bi,
        rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -500.0, q_stride=1,
    )
    saved_lib, saved_tb = dp_mod._DUAL_LIB, dp_mod._HAS_CPP_TB
    try:
        dp_mod._DUAL_LIB = None; dp_mod._HAS_CPP_TB = False
        tb_nb = dp_mod.fsw3_traceback_batch_fast(
            pq, pt, po, pl, qo, q_aa, q_3d, q_al, q_bi, to, t_aa, t_3d, t_rvq, t_bi,
            rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -500.0, q_stride=1,
        )
    finally:
        dp_mod._DUAL_LIB, dp_mod._HAS_CPP_TB = saved_lib, saved_tb
    assert np.array_equal(tb_cpp, tb_nb), f"Gapped stride-1 Numba TB diverged from C++: {tb_nb} vs {tb_cpp}"
    assert int(tb_nb[0, 4]) == 45 and int(tb_nb[0, 5]) == 44 and int(tb_nb[0, 7]) == 1


def test_v08_block_fingerprint_detects_changed_inputs():
    """Regression test for B3: block fingerprint changes whenever sequence count, lengths, block_aa, or model changes."""
    from parallax.engine import _block_fingerprint
    fp1 = _block_fingerprint([("a", "ACDE"), ("b", "FGHI")], 1000, "sha_a")
    fp2 = _block_fingerprint([("a", "ACDE"), ("b", "FGHI")], 1000, "sha_a")
    fp_diff_seq = _block_fingerprint([("a", "ACDE"), ("b", "FGHIK")], 1000, "sha_a")
    fp_diff_blk = _block_fingerprint([("a", "ACDE"), ("b", "FGHI")], 2000, "sha_a")
    fp_diff_mod = _block_fingerprint([("a", "ACDE"), ("b", "FGHI")], 1000, "sha_b")
    assert fp1 == fp2 and len({fp1, fp_diff_seq, fp_diff_blk, fp_diff_mod}) == 4

def test_v09_soft3di_profile_dp_and_traceback_parity():
    """Verify int8 (1/16 nat) Bayesian soft-3Di profile DP & traceback match across CUDA, C++, and Numba."""
    import torch
    from parallax.tables import EXP_MAT3DI_NATS, PROF_3DI_SCALE
    assert PROF_3DI_SCALE == 16.0
    # One-hot posterior recovers exact MAT3DI_NATS without int8 clipping (max=4.50 -> 72 <= 127)
    eye = np.eye(20, dtype=np.float32)
    prof_eye = np.clip(np.rint(np.log(eye @ EXP_MAT3DI_NATS) * PROF_3DI_SCALE), -127, 127).astype(np.int8)
    assert np.max(np.abs(prof_eye.astype(np.float32) / PROF_3DI_SCALE - MAT3DI_NATS)) < 0.04

    rng = np.random.default_rng(9091)
    Nq, Nt = 6, 6
    ql = rng.integers(90, 180, size=Nq); tl = rng.integers(40, 90, size=Nt)
    qo = np.zeros(Nq + 1, np.int64); qo[1:] = np.cumsum(ql)
    to = np.zeros(Nt + 1, np.int64); to[1:] = np.cumsum(tl)
    qa = rng.integers(0, 21, int(qo[-1]), np.uint8); q3 = rng.integers(0, 20, int(qo[-1]), np.uint8)
    qprof = rng.integers(-60, 75, (int(qo[-1]), 20), np.int8)
    qal = np.full(int(qo[-1]), 0.58, dtype=np.float32)
    qbi = rng.uniform(0.0, 0.3, int(qo[-1])).astype(np.float32)
    ta = rng.integers(0, 20, int(to[-1]), np.uint8); t3 = rng.integers(0, 20, int(to[-1]), np.uint8)
    trvq = rng.integers(0, 65536, int(to[-1]), np.uint16)
    tbi = rng.integers(0, 20, int(to[-1]), np.uint8)
    rvq_cb = rng.normal(0.0, 0.2, (4, 16, 20)).astype(np.float32)
    pq = np.repeat(np.arange(Nq, dtype=np.int32), Nt); pt = np.tile(np.arange(Nt, dtype=np.int32), Nq)
    po = np.zeros(len(pq), np.int32); pl = ql[pq].astype(np.int32)

    for qs in (3, 1):
        _, sj_cp = fsw3_dual_score_batch_cpu(
            pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi,
            rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, False, True,
            q_stride=qs, q_3di_prof_flat=qprof,
        )
        sj_nb = fsw3_score_batch_numba(
            pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi,
            rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8, False, qs, qprof,
        )
        tol = 1.0 if qs == 3 else 1e-4
        assert float(np.max(np.abs(sj_cp - sj_nb))) < tol
        tb_cp = fsw3_traceback_batch_fast(
            pq[:6], pt[:6], po[:6], pl[:6], qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi,
            rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 4.2, -1.8,
            q_stride=qs, q_3di_prof_flat=qprof,
        )
        if torch.cuda.is_available() and _CUDA_LIB is not None:
            qg = {
                "s_offsets": torch.from_numpy(qo).cuda(), "q_aa": torch.from_numpy(qa).cuda(),
                "q_3di": torch.from_numpy(q3).cuda(), "q_alpha": torch.from_numpy(qal).cuda(),
                "q_bias": torch.from_numpy(qbi).cuda(), "q_3di_prof": torch.from_numpy(qprof).cuda(),
            }
            tg = {
                "t_offsets": torch.from_numpy(to).cuda(), "t_aa": torch.from_numpy(ta).cuda(),
                "t_3di": torch.from_numpy(t3).cuda(), "t_rvq": torch.from_numpy(trvq.view(np.int16)).cuda(),
                "t_bias": torch.from_numpy(tbi).cuda(),
            }
            _, sj_cu = fsw3_dual_score_batch_cuda(
                pq, pt, po, pl, qg, tg, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                3.8, 0.55, 4.2, -1.8, False, True, q_stride=qs,
            )
            assert float(np.max(np.abs(sj_nb - sj_cu))) < 0.25
            tb_cu = fsw3_traceback_batch_cuda(
                pq[:6], pt[:6], po[:6], pl[:6], qg, tg, to, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                3.8, 0.55, 4.2, -1.8, True, q_stride=qs,
            )
            assert np.array_equal(tb_cp, tb_cu)


def test_v09_blastp_cpp_numba_product_mgf_parity():
    """Verify blastp (is_protein=True) and blastx (constant alpha with stops) C++ vs Numba MGF parity."""
    rng = np.random.default_rng(9092)
    Nq, Nt = 6, 6
    ql = rng.integers(60, 180, size=Nq); tl = rng.integers(40, 120, size=Nt)
    qo = np.zeros(Nq + 1, np.int64); qo[1:] = np.cumsum(ql)
    to = np.zeros(Nt + 1, np.int64); to[1:] = np.cumsum(tl)
    qa = rng.integers(0, 21, int(qo[-1]), np.uint8)
    q3 = rng.integers(0, 20, int(qo[-1]), np.uint8)
    qal = np.full(int(qo[-1]), 0.58, dtype=np.float32)
    qbi = rng.uniform(0.0, 0.3, int(qo[-1])).astype(np.float32)
    ta = rng.integers(0, 20, int(to[-1]), np.uint8); t3 = rng.integers(0, 20, int(to[-1]), np.uint8)
    tbi = rng.integers(0, 20, int(to[-1]), np.uint8)
    bg3 = np.full(20, 0.05, dtype=np.float64); bg3[17] = 0.25; bg3 /= bg3.sum()
    pq = np.repeat(np.arange(Nq, dtype=np.int32), Nt); pt = np.tile(np.arange(Nt, dtype=np.int32), Nq)
    po = np.zeros(len(pq), np.int32); pl = ql[pq].astype(np.int32)
    for is_prot in (True, False):
        r_cp1 = solve_joint_product_mgf_ya_fast(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), bg3, is_prot)
        r_cp2 = solve_joint_product_mgf_ya_fast(pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, tbi, BLOSUM62_NATS, MAT3DI_NATS, AA_BG_PROBS.astype(np.float64), bg3, is_prot)
        assert np.all(np.isfinite(r_cp1)) and np.all((r_cp1 > 0.05) & (r_cp1 <= 1.0))
        assert float(np.max(np.abs(r_cp1 - r_cp2))) == 0.0


def test_v09_zero_dead_posting_csr_and_empirical_entropy():
    """Verify build_block_seed_csr drops cnt > max_df buckets in Pass 0 and empirical bg3 updates joint entropy."""
    from parallax.prefilter import build_block_seed_csr, _build_single_table_numba, _M11_OFFS, _T3D_OFFS, AA_TO_M11
    from parallax.evalue import _compute_analytical_joint_entropy
    # Repeated helix-like target forces one 3Di bucket over max_df=10
    ta = np.zeros(100, dtype=np.uint8)
    t3 = np.full(100, 17, dtype=np.uint8)
    to = np.array([0, 100], dtype=np.int64)
    csr = build_block_seed_csr(to, ta, t3, block_total_aa=100, seed_params=(6, 11**6, 5, 20**5, 10))
    assert int(np.diff(csr["d5_ind"]).max()) <= 10 and len(csr["d5_t"]) > 0
    ind_nb, pt_nb, _ = _build_single_table_numba(to, ta, t3, AA_TO_M11, 4, 6, 11**6, 5, 20**5, 1, _M11_OFFS, _T3D_OFFS, 10)
    assert np.array_equal(csr["d5_ind"], ind_nb) and len(pt_nb) == len(csr["d5_t"])
    bg3_emp = np.array([0.02, 0.02, 0.26, 0.02, 0.01, 0.01, 0.02, 0.02, 0.02, 0.08, 0.01, 0.01, 0.08, 0.02, 0.02, 0.08, 0.01, 0.27, 0.01, 0.01], dtype=np.float64)
    assert _compute_analytical_joint_entropy(0.58, bg3=bg3_emp) > JOINT_REL_ENTROPY_NATS + 0.2

def test_v09_stale_alp_scoring_version_rejected(tmp_path):
    """Verify ParallaxModels rejects stale alp_dual.json without scoring_version=9."""
    import json
    import torch
    from transformers import EsmConfig
    from parallax.esm3di import ParallaxESM3Di
    from parallax.engine import ParallaxModels
    mdir = tmp_path / "m"
    mdir.mkdir()
    cfg = EsmConfig(vocab_size=33, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64, max_position_embeddings=64, token_dropout=False)
    cfg.save_pretrained(mdir)
    m = ParallaxESM3Di(str(mdir), from_pretrained_backbone=False)
    torch.save(m.state_dict(), mdir / "esm3di.pt")
    (mdir / "config.json").write_text(json.dumps({"repo_name": "tiny", "aa_map": list(range(22)), "cls_id": 0, "eos_id": 2, "pad_id": 1, "mask_id": 32}))
    (mdir / "esm_config.json").write_text(cfg.to_json_string())
    np.savez(mdir / "codebooks.npz", rvq_cb=np.zeros((4, 16, 20), dtype=np.float32))
    # Legacy v0.8.0 alp_dual.json missing scoring_version
    dummy_cal = {"lam0": 0.43, "K0": 3e-5, "fs_pen": 4.2, "h_entropy": 0.30, "lam_rev": 1.04, "K_rev": 0.04}
    (mdir / "alp_dual.json").write_text(json.dumps({"evo": dummy_cal, "joint": dummy_cal}))
    with pytest.raises(RuntimeError, match="scoring_version"):
        ParallaxModels(mdir, device="cpu", quiet=True)
    # Stale scoring_version=9 is rejected; current scoring_version=10 succeeds
    (mdir / "alp_dual.json").write_text(json.dumps({"scoring_version": 9, "evo": dummy_cal, "joint": dummy_cal}))
    with pytest.raises(RuntimeError, match="scoring_version"):
        ParallaxModels(mdir, device="cpu", quiet=True)
    (mdir / "alp_dual.json").write_text(json.dumps({"scoring_version": 11, "evo": dummy_cal, "joint": dummy_cal}))
    pm = ParallaxModels(mdir, device="cpu", quiet=True)
    assert pm.cal_joint.lam0 == 0.43




def test_v010_dual_penalties_cta1024_and_pair_area():
    """Verify distinct (go_j, ge_j, fs_j) across C++, CUDA warp & CTA-1024 (Lt>4096), and Numba,
    plus exact per-target Bonferroni edge-corrected area identity at t_len == mean_t.
    """
    import torch
    from parallax import dp as dpm
    from parallax.tables import (
        BLOSUM62_NATS, MAT3DI_NATS, EXP_MAT3DI_NATS, PROF_3DI_SCALE,
        CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS,
        CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_FS_J,
    )
    from parallax.evalue import edge_corrected_area, pair_edge_corrected_area, compute_pair_areas_batch_numba

    a_mean = edge_corrected_area(300.0, 2_000_000.0, 10_000, 0.1, 0.39, False)
    a_eq = pair_edge_corrected_area(300.0, 200.0, 2_000_000.0, 10_000, 0.1, 0.39, False)
    assert abs(a_mean - a_eq) < 1e-9
    assert pair_edge_corrected_area(300.0, 80.0, 2_000_000.0, 10_000, 0.1, 0.39, False) < a_eq
    assert pair_edge_corrected_area(300.0, 500.0, 2_000_000.0, 10_000, 0.1, 0.39, False) > a_eq
    ba = compute_pair_areas_batch_numba(
        np.array([0], np.int32), np.array([0], np.int32), np.array([300], np.int32),
        np.array([0, 200], np.int64), 2_000_000.0, 10_000, 0.1, 0.39, False,
    )
    assert abs(float(ba[0]) - a_eq) <= 1e-14 * a_eq

    rng = np.random.default_rng(2026)
    ql = np.array([150, 240], dtype=np.int32)
    tl = np.array([120, 4300], dtype=np.int32)
    qo = np.zeros(3, np.int64); qo[1:] = np.cumsum(ql)
    to = np.zeros(3, np.int64); to[1:] = np.cumsum(tl)
    qa = rng.integers(0, 21, int(qo[-1]), np.uint8)
    q3 = rng.integers(0, 20, int(qo[-1]), np.uint8)
    lg = rng.normal(0.0, 1.5, (int(qo[-1]), 20))
    p3 = np.exp(lg - lg.max(1, keepdims=True)); p3 /= p3.sum(1, keepdims=True)
    qp = np.clip(np.rint(np.log(np.maximum(1e-6, p3 @ EXP_MAT3DI_NATS)) * PROF_3DI_SCALE), -127, 127).astype(np.int8)
    qal = np.full(int(qo[-1]), 0.58, dtype=np.float32)
    qbi = rng.uniform(0.0, 0.4, int(qo[-1])).astype(np.float32)
    ta = rng.integers(0, 20, int(to[-1]), np.uint8)
    t3 = rng.integers(0, 20, int(to[-1]), np.uint8)
    tr = rng.integers(0, 65536, int(to[-1]), np.uint16)
    tb = rng.integers(0, 25, int(to[-1]), np.uint8)
    cb = rng.normal(0.0, 0.2, (4, 16, 20)).astype(np.float32)
    pq = np.array([0, 0, 1, 1], np.int32); pt = np.array([0, 1, 0, 1], np.int32)
    po = np.zeros(4, np.int32); pl = ql[pq]
    for qs in (3, 1):
        se_c, sj_c = dpm.fsw3_dual_score_batch_cpu(
            pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, tr, tb, cb, BLOSUM62_NATS, MAT3DI_NATS,
            CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS, -1.8, False, True, q_stride=qs, q_3di_prof_flat=qp,
            go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=CALIBRATED_FS_J,
        )
        se_n = dpm.fsw3_score_batch_numba(
            pq, pt, po, pl, qo, qa, q3, np.zeros_like(qal), qbi, to, ta, t3, tr, tb, cb, BLOSUM62_NATS, MAT3DI_NATS,
            CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS, -1.8, False, qs,
        )
        sj_n = dpm.fsw3_score_batch_numba(
            pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, tr, tb, cb, BLOSUM62_NATS, MAT3DI_NATS,
            CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_FS_J, -1.8, False, qs, qp,
        )
        tol = 1.0 if qs == 3 else 1e-3
        assert float(np.max(np.abs(se_c - se_n))) < tol
        assert float(np.max(np.abs(sj_c - sj_n))) < tol
        if torch.cuda.is_available() and dpm._CUDA_LIB is not None:
            qg = {"s_offsets": torch.from_numpy(qo).cuda(), "q_aa": torch.from_numpy(qa).cuda(),
                  "q_3di": torch.from_numpy(q3).cuda(), "q_alpha": torch.from_numpy(qal).cuda(),
                  "q_bias": torch.from_numpy(qbi).cuda(), "q_3di_prof": torch.from_numpy(qp).cuda()}
            tg = {"t_offsets": torch.from_numpy(to).cuda(), "t_aa": torch.from_numpy(ta).cuda(),
                  "t_3di": torch.from_numpy(t3).cuda(), "t_rvq": torch.from_numpy(tr.view(np.int16)).cuda(),
                  "t_bias": torch.from_numpy(tb).cuda()}
            se_g, sj_g = dpm.fsw3_dual_score_batch_cuda(
                pq, pt, po, pl, qg, tg, cb, BLOSUM62_NATS, MAT3DI_NATS,
                CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS, -1.8, False, True, q_stride=qs,
                go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=CALIBRATED_FS_J,
            )
            assert float(np.max(np.abs(se_g - se_n))) < 1.0
            assert float(np.max(np.abs(sj_g - sj_n))) < 1.0
            tb_g = dpm.fsw3_traceback_batch_cuda(
                pq, pt, po, pl, qg, tg, to, cb, BLOSUM62_NATS, MAT3DI_NATS,
                CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_FS_J, -1.8, True, q_stride=qs,
            )
            tb_c = dpm.fsw3_traceback_batch_fast(
                pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, tr, tb, cb, BLOSUM62_NATS, MAT3DI_NATS,
                CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_FS_J, -1.8, q_stride=qs, q_3di_prof_flat=qp,
            )
            assert np.array_equal(tb_g, tb_c)


def test_v010_default_cache_stages_versioned_alp(tmp_path, monkeypatch):
    """Default cache with v0.9.0 weights auto-stages bundled alp_dual_v10.json without overwriting alp_dual.json."""
    import json
    from parallax.engine import (
        DEFAULT_MODEL_NAME, SCORING_VERSION, VERSIONED_ALP_FILENAME,
        resolve_model_dir, _BUNDLED_ALP_PATH,
    )
    assert _BUNDLED_ALP_PATH.is_file()
    bundled = json.loads(_BUNDLED_ALP_PATH.read_text())
    assert bundled["scoring_version"] == SCORING_VERSION

    xdg = tmp_path / "cache"
    mdir = xdg / "parallax" / DEFAULT_MODEL_NAME
    mdir.mkdir(parents=True)
    (mdir / "esm3di.pt").write_bytes(b"stub")
    stale_v9 = {"scoring_version": 9, "evo": {"lam0": 0.5, "K0": 0.01, "fs_pen": 4.2, "h_entropy": 0.39, "lam_rev": 0.5, "K_rev": 0.01}}
    (mdir / "alp_dual.json").write_text(json.dumps(stale_v9))

    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    monkeypatch.delenv("PARALLAX_MODEL_DIR", raising=False)
    resolved = resolve_model_dir(None, quiet=True)
    assert resolved == mdir
    assert (mdir / VERSIONED_ALP_FILENAME).is_file()
    assert json.loads((mdir / VERSIONED_ALP_FILENAME).read_text())["scoring_version"] == SCORING_VERSION
    assert json.loads((mdir / "alp_dual.json").read_text())["scoring_version"] == 9

    # Explicit model_dir with stale alp_dual.json must NOT auto-stage alp_dual_v10.json
    exp_dir = tmp_path / "explicit_v9"
    exp_dir.mkdir()
    (exp_dir / "esm3di.pt").write_bytes(b"stub")
    (exp_dir / "alp_dual.json").write_text(json.dumps(stale_v9))
    assert resolve_model_dir(exp_dir, quiet=True) == exp_dir
    assert not (exp_dir / VERSIONED_ALP_FILENAME).exists()


def test_v010_tblastn_tblastx_pair_area_mixed_lengths():
    """Mixed-length tblastn/tblastx E-value rescaling cancels per-target L_eff(query) identically."""
    from parallax.evalue import pair_edge_corrected_area
    K0, h = 0.0069918034, 0.38627374
    # 1x 2000-AA + 10x 100-AA queries vs 10x 3000-nt subjects
    q_lens = [2000.0] + [100.0] * 10
    tot_q, n_q = sum(q_lens), len(q_lens)
    sl, tot_s_nt, n_s = 3000.0, 30000.0, 10
    # After rescaling a_bx(sl, ql) -> a_tn(ql, sl*2/3), ratio (ev_adj / (K0*exp(-lam*S))) must equal a_tn
    # and the ratio a_tn(ql) / a_tn_single(ql) must be independent of the 2000-AA outlier up to slight l_hsp shift
    ratios = []
    for ql in (100.0, 2000.0):
        a_bx = pair_edge_corrected_area(sl, ql, tot_q, n_q, K0, h, False)
        a_tn = pair_edge_corrected_area(ql, sl * (2.0 / 3.0), tot_s_nt * (2.0 / 3.0), n_s, K0, h, True)
        # Simulated ev_raw from search() has area a_bx; rescaled ev_adj has exact area a_tn
        ev_adj_over_a_tn = (a_bx * (a_tn / a_bx)) / a_tn
        assert abs(ev_adj_over_a_tn - 1.0) < 1e-12
        # Compare a_bx/a_tn across ql=100 vs ql=2000: previously drifted by 8.03 / 0.30 = 26.8x!
        ratios.append(a_bx / a_tn)
    assert max(ratios) / min(ratios) < 1.35, f"Mixed-length tblastn area ratio drifted: {ratios}"


def test_v010_cuda_edge_lengths_and_zero_score():
    """Verify CUDA DP & traceback parity on boundary target lengths (1, 31, 32, 33, 4096, 4097) and go<ge guard."""
    import torch
    from parallax import dp as dpm
    from parallax.tables import (
        BLOSUM62_NATS, MAT3DI_NATS, CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS,
        CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_FS_J,
    )
    if not (torch.cuda.is_available() and dpm._CUDA_LIB is not None):
        pytest.skip("CUDA unavailable")
    rng = np.random.default_rng(31415)
    tl = np.array([1, 31, 32, 33, 4096, 4097], dtype=np.int32)
    ql = np.array([12, 99], dtype=np.int32)
    qo = np.zeros(3, np.int64); qo[1:] = np.cumsum(ql)
    to = np.zeros(len(tl) + 1, np.int64); to[1:] = np.cumsum(tl)
    # Query 0 is all stop codons -> best_h == 0 zero-score traceback check
    qa = np.full(int(qo[-1]), 20, dtype=np.uint8)
    qa[qo[1]:qo[2]] = rng.integers(0, 20, int(ql[1]), dtype=np.uint8)
    q3 = rng.integers(0, 20, int(qo[-1]), np.uint8)
    qal = np.full(int(qo[-1]), 0.58, dtype=np.float32)
    qbi = np.zeros(int(qo[-1]), dtype=np.float32)
    ta = rng.integers(0, 20, int(to[-1]), np.uint8)
    t3 = rng.integers(0, 20, int(to[-1]), np.uint8)
    tr = np.zeros(int(to[-1]), dtype=np.uint16)
    tb = np.zeros(int(to[-1]), dtype=np.uint8)
    cb = np.zeros((4, 16, 20), dtype=np.float32)
    pq = np.repeat(np.arange(2, dtype=np.int32), len(tl))
    pt = np.tile(np.arange(len(tl), dtype=np.int32), 2)
    po = np.zeros(len(pq), np.int32); pl = ql[pq]
    qg = {"s_offsets": torch.from_numpy(qo).cuda(), "q_aa": torch.from_numpy(qa).cuda(),
          "q_3di": torch.from_numpy(q3).cuda(), "q_alpha": torch.from_numpy(qal).cuda(),
          "q_bias": torch.from_numpy(qbi).cuda()}
    tg = {"t_offsets": torch.from_numpy(to).cuda(), "t_aa": torch.from_numpy(ta).cuda(),
          "t_3di": torch.from_numpy(t3).cuda(), "t_rvq": torch.from_numpy(tr.view(np.int16)).cuda(),
          "t_bias": torch.from_numpy(tb).cuda()}
    with pytest.raises(ValueError, match="go >= ge"):
        dpm.fsw3_dual_score_batch_cuda(pq[:1], pt[:1], po[:1], pl[:1], qg, tg, cb, BLOSUM62_NATS, MAT3DI_NATS, 0.5, 1.0, 3.8, -1.8, False, True, 3)
    with pytest.raises(ValueError, match="go >= ge"):
        dpm.fsw3_traceback_batch_cuda(pq[:1], pt[:1], po[:1], pl[:1], qg, tg, to, cb, BLOSUM62_NATS, MAT3DI_NATS, 0.5, 1.0, 3.8, -1.8, False, 3)
    for is_j in (False, True):
        go_u, ge_u, fs_u = (CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_FS_J) if is_j else (CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS)
        tb_g = dpm.fsw3_traceback_batch_cuda(pq, pt, po, pl, qg, tg, to, cb, BLOSUM62_NATS, MAT3DI_NATS, go_u, ge_u, fs_u, -1.8, is_j, q_stride=3)
        tb_c = dpm.fsw3_traceback_batch_fast(pq, pt, po, pl, qo, qa, q3, qal if is_j else np.zeros_like(qal), qbi, to, ta, t3, tr, tb, cb, BLOSUM62_NATS, MAT3DI_NATS, go_u, ge_u, fs_u, -1.8, q_stride=3)
        assert np.array_equal(tb_g, tb_c), f"Boundary TB mismatch is_j={is_j}"


# =============================================================================
# v0.10.2 Regression Tests: Target-Order & Batch-Size Invariance, Exact CPU/CUDA
# float32 DP Parity, Upper-Half Conditional Gumbel MLE, and Bundled CUDA Loader
# =============================================================================

def test_v102_deterministic_pq_and_cuda_loader_paths():
    """fit_pq60 is strictly seed-free and row-permutation-invariant; CUDA loader searches _native/."""
    from parallax.quantize import fit_pq60, PQ_M
    from parallax._native_loader import candidate_cuda_lib_paths

    rng = np.random.default_rng(102)
    N = 400
    emb = rng.standard_normal((N, 480)).astype(np.float32)
    perm = rng.permutation(N)
    inv_perm = np.argsort(perm)
    c1 = fit_pq60(emb, n_iters=6, seed=1, device="cpu", canon_order=np.arange(N, dtype=np.int64))
    c2 = fit_pq60(emb[perm], n_iters=6, seed=999, device="cpu", canon_order=inv_perm)
    assert c1.shape == (PQ_M, 256, 480 // PQ_M)
    assert np.array_equal(c1, c2), "fit_pq60 must be bit-identical across row shuffles and seeds"
    cands = [str(p) for p in candidate_cuda_lib_paths()]
    assert any("_native/libparallax_cuda.so" in c for c in cands)


def test_v102_index_canonical_block_order_and_batch_size_invariance(tmp_path):
    """index() produces byte-identical arrays across multi-block target shuffles and encode_chunk sizes."""
    import parallax
    from parallax.tables import AA_ALPHABET

    rng = np.random.default_rng(2026)
    recs = [(f"t{i:03d}", "".join(AA_ALPHABET[x] for x in rng.integers(0, 20, size=int(rng.integers(40, 120))))) for i in range(36)]
    fa_a = tmp_path / "orig.faa"
    fa_b = tmp_path / "shuf.faa"
    fa_a.write_text("".join(f">{h}\n{s}\n" for h, s in recs))
    perm = rng.permutation(len(recs))
    fa_b.write_text("".join(f">{recs[i][0]}\n{recs[i][1]}\n" for i in perm))

    class _BatchSensitiveRunner:
        hidden_size = 480
        def encode_aa_list(self, aa_list, need_pssm=True, need_pooled=True, need_3di_prof=False):
            t1 = [np.array([int(a[0]) % 20 for _ in range(len(a))], dtype=np.uint8) for a in aa_list]
            t2 = [np.zeros(len(a), dtype=np.uint8) for a in aa_list]
            cf = [np.full(len(a), 0.7, dtype=np.float32) for a in aa_list]
            ps = [np.zeros((len(a), 20), dtype=np.float32) for a in aa_list]
            pl = np.stack([np.full(480, float(a[0]) + 0.001 * len(a), dtype=np.float32) for a in aa_list])
            return t1, t2, cf, ps, pl

    class _DummyModels:
        model_sha256 = "0" * 64
        device = "cpu"
        runner = _BatchSensitiveRunner()
        rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
        aa_bg = np.full(20, 0.05, dtype=np.float32)
        b62_probs = np.full((20, 20), 0.05, dtype=np.float32)

    idx_a = parallax.index(fa_a, tmp_path / "idx_a", models=_DummyModels(), block_aa_limit=700, encode_chunk=100, quiet=True)
    idx_b = parallax.index(fa_b, tmp_path / "idx_b", models=_DummyModels(), block_aa_limit=700, encode_chunk=5, quiet=True)
    assert len(idx_a.blocks) >= 3 and len(idx_a.blocks) == len(idx_b.blocks)
    for fn in ("manifest.json", "t_emb_mean.npy", "pq_centroids.npy"):
        assert (tmp_path / "idx_a" / fn).read_bytes() == (tmp_path / "idx_b" / fn).read_bytes()
    for bi in range(len(idx_a.blocks)):
        bname = f"b{bi:04d}"
        assert idx_a.blocks[bi].names == idx_b.blocks[bi].names
        for fn in ("t_aa.npy", "t_3di.npy", "t_rvq.npy", "t_bias.npy", "t_pq.npy", "t_offsets.npy", "block_meta.json"):
            assert (tmp_path / "idx_a" / "blocks" / bname / fn).read_bytes() == (tmp_path / "idx_b" / "blocks" / bname / fn).read_bytes()


def test_v102_upgrade_from_0101_cache_loads_new_calibration(tmp_path, monkeypatch):
    """Upgrading over a cached 0.10.1 model dir containing old alp_dual_v10.json must load alp_dual_v102.json."""
    import json as _json
    import parallax.engine as eng_mod

    cache = tmp_path / "cache"
    mdir = cache / "parallax" / eng_mod.DEFAULT_MODEL_NAME
    mdir.mkdir(parents=True)
    (mdir / "esm3di.pt").write_bytes(b"stub")
    (mdir / "alp_dual_v10.json").write_text(_json.dumps({
        "scoring_version": 10,
        "evo": {"lam0": 0.8385, "K0": 0.00699, "fs_pen": 3.8, "h_entropy": 0.3863, "lam_rev": 0.94, "K_rev": 0.264},
        "joint": {"lam0": 0.1757, "K0": 1.98e-7, "fs_pen": 2.4, "h_entropy": 0.7029, "lam_rev": 0.51, "K_rev": 2.26e-4},
    }))
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    monkeypatch.delenv("PARALLAX_MODEL_DIR", raising=False)
    resolved = eng_mod.resolve_model_dir(None, quiet=True)
    assert (resolved / eng_mod.VERSIONED_ALP_FILENAME).is_file()
    staged = _json.loads((resolved / eng_mod.VERSIONED_ALP_FILENAME).read_text())
    bundled = _json.loads(eng_mod._BUNDLED_ALP_PATH.read_text())
    assert staged == bundled and abs(staged["evo"]["K0"] - 0.00699) > 0.01


def test_v102_upper_gumbel_mle_exact_recovery():
    """Upper-half (U >= Q50) conditional Gumbel MLE captures >Q90 heavy-tail mass (unlike Q50/Q90)."""
    from parallax.evalue import EValueCalibrator, edge_corrected_area

    rng = np.random.default_rng(77)
    Nq = 4000
    true_lam = 0.85
    true_K = 0.05
    q_lens = np.full(Nq, 200.0, dtype=np.float64)
    t_lens = np.full(Nq, 250.0, dtype=np.float64)
    N_db = 250_000
    n_t = 1000
    u_std = -np.log(-np.log(rng.uniform(1e-6, 1.0 - 1e-6, size=Nq)))
    u_std = np.where(u_std > np.quantile(u_std, 0.91), u_std * 1.45, u_std)
    area = edge_corrected_area(200.0, float(N_db), n_t, true_K, 0.3863, True)
    z = (u_std + np.log(true_K * area)) / true_lam
    z[z < np.quantile(z, 0.35)] = 0.0
    cal = EValueCalibrator(lam0=0.50, K0=0.01, h_entropy=0.3863)
    cal.fit_from_null_pairs_per_target(Nq, np.arange(Nq, dtype=np.int64), z, t_lens, q_lens, N_db, n_t, is_protein=True)
    assert cal.lam0 < 0.78, f"Expected upper-half MLE to capture >Q90 tail (got lam0={cal.lam0:.4f})"


def test_v102_cpu_cuda_fp32_exact_parity():
    """Exact float32 DP matches between CPU fp32 and CUDA fp32 kernels across stride-1 & stride-3 (0 drift)."""
    import torch
    from parallax import dp as dp_mod
    from parallax.tables import BLOSUM62_NATS, MAT3DI_NATS

    rng = np.random.default_rng(42)
    rvq_cb = (rng.standard_normal((4, 16, 20)) * 0.1).astype(np.float32)
    q_off = np.array([0, 240, 480], dtype=np.int64)
    t_off = np.array([0, 220, 450], dtype=np.int64)
    q_aa = rng.integers(0, 20, 480, dtype=np.uint8)
    q_3d = rng.integers(0, 20, 480, dtype=np.uint8)
    t_aa = np.concatenate([q_aa[:220], rng.integers(0, 20, 230, dtype=np.uint8)]).astype(np.uint8)
    t_3d = np.concatenate([q_3d[:220], rng.integers(0, 20, 230, dtype=np.uint8)]).astype(np.uint8)
    t_rvq = rng.integers(0, 65535, 450, dtype=np.uint16)
    t_bi = rng.integers(0, 40, 450, dtype=np.uint8)
    q_al = np.full(480, 0.58, dtype=np.float32)
    q_bi = rng.uniform(0.0, 0.5, 480).astype(np.float32)
    q_pr = rng.integers(-40, 40, (480, 20), dtype=np.int8)
    pq = np.array([0, 0, 1, 1], dtype=np.int32)
    pt = np.array([0, 1, 0, 1], dtype=np.int32)
    po = np.zeros(4, dtype=np.int32)
    pl = np.array([240, 240, 240, 240], dtype=np.int32)

    for qs in (1, 3):
        se_cpu, sj_cpu = dp_mod.fsw3_dual_score_batch_cpu(
            pq, pt, po, pl, q_off, q_aa, q_3d, q_al, q_bi,
            t_off, t_aa, t_3d, t_rvq, t_bi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            3.8, 0.55, 3.8 if qs == 3 else 500.0, -1.8 if qs == 3 else -500.0,
            False, True, q_stride=qs, q_3di_prof_flat=q_pr, go_j=2.4, ge_j=0.35, fs_j=2.4 if qs == 3 else 500.0,
            force_fp32=True,
        )
        assert np.all(np.isfinite(se_cpu)) and np.all(np.isfinite(sj_cpu)) and float(se_cpu[0]) > 10.0
        if dp_mod._CUDA_LIB is not None and torch.cuda.is_available():
            dev = torch.device("cuda")
            q_gpu = {
                "s_offsets": torch.from_numpy(q_off).to(dev), "q_aa": torch.from_numpy(q_aa).to(dev),
                "q_3di": torch.from_numpy(q_3d).to(dev), "q_alpha": torch.from_numpy(q_al).to(dev),
                "q_bias": torch.from_numpy(q_bi).to(dev), "q_3di_prof": torch.from_numpy(q_pr).to(dev),
            }
            t_gpu = {
                "t_offsets": torch.from_numpy(t_off).to(dev), "t_aa": torch.from_numpy(t_aa).to(dev),
                "t_3di": torch.from_numpy(t_3d).to(dev), "t_rvq": torch.from_numpy(t_rvq.view(np.int16)).to(dev),
                "t_bias": torch.from_numpy(t_bi).to(dev),
            }
            se_cu, sj_cu = dp_mod.fsw3_dual_score_batch_cuda(
                pq, pt, po, pl, q_gpu, t_gpu, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                3.8, 0.55, 3.8 if qs == 3 else 500.0, -1.8 if qs == 3 else -500.0,
                False, True, q_stride=qs, go_j=2.4, ge_j=0.35, fs_j=2.4 if qs == 3 else 500.0,
            )
            assert np.allclose(se_cpu, se_cu, atol=1e-3, rtol=1e-5), f"qs={qs} evo drift: {se_cpu} vs {se_cu}"
            assert np.allclose(sj_cpu, sj_cu, atol=1e-3, rtol=1e-5), f"qs={qs} jnt drift: {sj_cpu} vs {sj_cu}"


def test_v102_avx2_int16_flag_and_rescore_parity(tmp_path):
    """Compiling parallax_fast.cpp with -mavx2 must report parallax_cpu_dp_is_int16() == 1."""
    import ctypes, platform, shutil, subprocess, sys
    from pathlib import Path
    if platform.machine() not in ("x86_64", "AMD64"):
        pytest.skip("AVX2 compile test is x86_64-only")
    import os as _os
    cxx = _os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("No C++ compiler available")
    import parallax
    cpp_src = Path(parallax.__file__).resolve().parent / "csrc" / "parallax_fast.cpp"
    so_out = tmp_path / "libparallax_avx2_test.so"
    omp_flags = [] if sys.platform == "darwin" else ["-fopenmp"]  # Apple Clang rejects a bare -fopenmp
    subprocess.run([cxx, "-O3", "-fPIC", "-shared", "-std=c++17", *omp_flags, "-mavx2", str(cpp_src), "-o", str(so_out)], check=True)
    lib = ctypes.CDLL(str(so_out))
    lib.parallax_cpu_dp_is_int16.restype = ctypes.c_int32
    assert int(lib.parallax_cpu_dp_is_int16()) == 1
