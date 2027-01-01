"""Behavioral, cross-ISA parity, multi-gap chain, MGF composition, and Titin memory tests for SEQCPU ABI 12."""
from __future__ import annotations

import ctypes
import hashlib
import shutil
import subprocess
from pathlib import Path
import numpy as np

from parallax import fast_cpu as fc
from parallax.tables import AA_ALPHABET, BLOSUM62_NATS


_CODON_FOR_AA = {
    "A": "GCT", "C": "TGT", "D": "GAT", "E": "GAA", "F": "TTT",
    "G": "GGT", "H": "CAT", "I": "ATT", "K": "AAA", "L": "CTT",
    "M": "ATG", "N": "AAT", "P": "CCT", "Q": "CAA", "R": "CGT",
    "S": "TCT", "T": "ACT", "V": "GTT", "W": "TGG", "Y": "TAT",
}


def _aa_to_cds(seq: str) -> str:
    return "".join(_CODON_FOR_AA[ch] for ch in seq)


def _read_tsv_rows(path: Path) -> list[dict]:
    rows = []
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        p = ln.split("\t")
        rows.append({
            "qseqid": p[0], "sseqid": p[1], "pident": float(p[2]), "length": int(p[3]),
            "qstart": int(p[6]), "qend": int(p[7]), "sstart": int(p[8]), "send": int(p[9]),
            "evalue": float(p[10]), "bitscore": float(p[11]),
        })
    return rows


def test_derived_fano_and_unseeded_band_quantities():
    """Verify exact derived PG(2, 2) and Karlin-Altschul affine unseeded-flank band values."""
    lib = fc._load_seqcpu_lib()
    assert int(lib.parallax_seqcpu_abi_version()) == 15
    assert fc.FAST_N_SHAPES == 2 * 2 + 2 + 1 == 7
    b_min = int(np.min(np.rint(BLOSUM62_NATS.astype(float) / fc.HALFBIT_TO_NAT)))
    assert fc.FAST_XDROP == (-b_min) * ((fc.FAST_N_SHAPES + 1) - 4) == 16
    assert fc.FAST_UNSEEDED_BAND == (fc.FAST_MIN_UNGAP + fc.FAST_XDROP - 1 - fc.FAST_GO) // fc.FAST_GE == 35


def test_domain_insertion_intron_and_multiblock_invariance(tmp_path: Path):
    """End-to-end blastp & blastx --fast recover 120-AA domain insertions & 360-nt introns with 1b == 4b == shuf4b bit-exactness."""
    rng = np.random.default_rng(20261226)
    aa20 = np.array(list(AA_ALPHABET[:20]))
    dom1 = "".join(rng.choice(aa20, size=95))
    dom2 = "".join(rng.choice(aa20, size=95))
    ins120 = "".join(rng.choice(aa20, size=120))

    q_prot = dom1 + dom2
    t_spliced = dom1 + ins120 + dom2
    decoys = [(f"dec_{i}", "".join(rng.choice(aa20, size=220))) for i in range(60)]
    all_t = [("target_ins120", t_spliced)] + decoys

    t_fa = tmp_path / "t.faa"
    t_fa.write_text("".join(f">{nm}\n{sq}\n" for nm, sq in all_t))
    t_shuf = tmp_path / "t_shuf.faa"
    perm = rng.permutation(len(all_t))
    t_shuf.write_text("".join(f">{all_t[i][0]}\n{all_t[i][1]}\n" for i in perm))

    ix_1b = tmp_path / "ix_1b"; fc.makedb_aa_only(t_fa, ix_1b, quiet=True)
    ix_4b = tmp_path / "ix_4b"; fc.makedb_aa_only(t_fa, ix_4b, block_aa_limit=3500, quiet=True)
    ix_s4 = tmp_path / "ix_s4"; fc.makedb_aa_only(t_shuf, ix_s4, block_aa_limit=3500, quiet=True)

    q_fa = tmp_path / "q.faa"
    q_fa.write_text(f">q_two_dom\n{q_prot}\n")

    tsvs = []
    for tag, ix in (("1b", ix_1b), ("4b", ix_4b), ("s4", ix_s4)):
        p = tmp_path / f"bp_{tag}.tsv"
        fc.fast_search(q_fa, ix, out_tsv=p, mode="blastp", evalue=1e-3, quiet=True)
        rows = _read_tsv_rows(p)
        assert rows and rows[0]["sseqid"] == "target_ins120"
        assert rows[0]["qstart"] <= 5 and rows[0]["qend"] >= 186
        assert rows[0]["sstart"] <= 5 and rows[0]["send"] >= 306
        tsvs.append(hashlib.sha256(p.read_bytes()).hexdigest())
    assert tsvs[0] == tsvs[1] == tsvs[2], f"Multi-block TSV drift: {tsvs}"

    # Translated blastx with 360-nt retained intron + frameshift inside domain 2!
    intron_nt = "".join(rng.choice(np.array(list("ACGT")), size=360))
    cds2 = _aa_to_cds(dom2)
    q_dna = _aa_to_cds(dom1) + intron_nt + cds2[:120] + "A" + cds2[120:]
    qx_fa = tmp_path / "qx.fna"
    qx_fa.write_text(f">qx_intron_fs\n{q_dna}\n")
    t_clean_fa = tmp_path / "t_clean.faa"
    t_clean_fa.write_text(f">t_clean\n{q_prot}\n" + "".join(f">{nm}\n{sq}\n" for nm, sq in decoys))
    ix_clean = tmp_path / "ix_clean"; fc.makedb_aa_only(t_clean_fa, ix_clean, quiet=True)
    px = tmp_path / "bx_intron.tsv"
    fc.fast_search(qx_fa, ix_clean, out_tsv=px, mode="blastx", evalue=1e-3, quiet=True)
    rx = _read_tsv_rows(px)
    assert rx and rx[0]["sseqid"] == "t_clean"
    assert rx[0]["sstart"] <= 5 and rx[0]["send"] >= 186


def test_multi_gap_stepping_stone_chains_recovered_end_to_end(tmp_path: Path):
    """3-segment 2-gap stepping-stone chains span all 3 motifs end-to-end."""
    rng = np.random.default_rng(9911)
    aa20 = np.array(list(AA_ALPHABET[:20]))
    m1 = "WYFHWYFHWY"
    m2 = "HWCYHWCYHW"
    dom3 = "".join(rng.choice(aa20, size=100))
    gap1 = "A" * 35
    gap2 = "G" * 35

    q_seq = m1 + m2 + dom3
    t_seq = m1 + gap1 + m2 + gap2 + dom3
    decoys = [(f"d_{i}", "".join(rng.choice(aa20, size=200))) for i in range(40)]

    t_fa = tmp_path / "t_chain.faa"
    t_fa.write_text(f">t_2gap\n{t_seq}\n" + "".join(f">{nm}\n{sq}\n" for nm, sq in decoys))
    q_fa = tmp_path / "q_chain.faa"
    q_fa.write_text(f">q_2gap\n{q_seq}\n")
    ix = tmp_path / "ix_chain"; fc.makedb_aa_only(t_fa, ix, quiet=True)

    p = tmp_path / "chain.tsv"
    fc.fast_search(q_fa, ix, out_tsv=p, mode="blastp", evalue=1e-3, quiet=True)
    rows = _read_tsv_rows(p)
    assert rows and rows[0]["sseqid"] == "t_2gap"
    assert rows[0]["qstart"] == 1 and rows[0]["qend"] == len(q_seq)
    assert rows[0]["sstart"] == 1 and rows[0]["send"] == len(t_seq)


def test_biased_blastx_motif_mgf_composition_not_diluted(tmp_path: Path):
    """A 60-AA Glu/Asp/Lys-rich biased motif inside a 5,580-nt balanced blastx query remains MGF-suppressed (0 false calls at 1e-3)."""
    rng = np.random.default_rng(4500)
    aa20 = np.array(list(AA_ALPHABET[:20]))
    edk = np.array(["E", "D", "K"])
    t_motif = "".join(rng.choice(edk, size=60))
    q_motif_arr = list(t_motif)
    for fi in rng.choice(60, size=25, replace=False):
        q_motif_arr[int(fi)] = str(rng.choice(edk))
    q_motif = "".join(q_motif_arr)

    flank_l = "".join(rng.choice(aa20, size=900))
    flank_r = "".join(rng.choice(aa20, size=900))
    q_nt = _aa_to_cds(flank_l + q_motif + flank_r)
    assert len(q_nt) == 5580

    decoys = [(f"bg_{i}", "".join(rng.choice(aa20, size=200))) for i in range(200)]
    t_fa = tmp_path / "t_bias.faa"
    t_fa.write_text(f">biased_edk\n{t_motif}\n" + "".join(f">{nm}\n{sq}\n" for nm, sq in decoys))
    q_fa = tmp_path / "q_bias.fna"
    q_fa.write_text(f">long_balanced_with_edk_island\n{q_nt}\n")
    ix = tmp_path / "ix_bias"; fc.makedb_aa_only(t_fa, ix, quiet=True)

    p = tmp_path / "bias.tsv"
    fc.fast_search(q_fa, ix, out_tsv=p, mode="blastx", evalue=1e-3, quiet=True)
    bad = [r for r in _read_tsv_rows(p) if r["sseqid"] == "biased_edk"]
    assert not bad, f"MGF composition window diluted biased blastx hit into E<=1e-3: {bad}"


def test_arm64_no_avx2_compile_and_500_pair_bit_exact_parity(tmp_path: Path):
    """Compile parallax_seqcpu.cpp with -DPARALLAX_DISABLE_RUNTIME_AVX2 -Werror and verify 0/500 cross-ISA diffs across blastp & blastx."""
    gpp = shutil.which("g++")
    assert gpp is not None
    csrc = Path(fc.__file__).resolve().parent / "csrc" / "parallax_seqcpu.cpp"
    so_noavx = tmp_path / "libseqcpu_noavx2.so"
    subprocess.check_call([
        gpp, "-O3", "-fPIC", "-shared", "-std=c++17",
        "-fno-fast-math", "-ffp-contract=off",
        "-DPARALLAX_DISABLE_RUNTIME_AVX2",
        "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
        str(csrc), "-o", str(so_noavx), "-pthread",
    ])
    lib_avx = fc._load_seqcpu_lib()
    lib_arm = ctypes.CDLL(str(so_noavx))
    assert int(lib_arm.parallax_seqcpu_abi_version()) == 15
    assert int(lib_arm.parallax_seqcpu_has_avx2()) == 0

    f_arm = lib_arm.fast_cpu_local_alignment
    f_arm.argtypes = lib_avx.fast_cpu_local_alignment.argtypes
    f_arm.restype = None

    rng = np.random.default_rng(20260808)
    for trial in range(500):
        step = 1 if (trial % 2 == 0) else 3
        lq_aa = int(rng.integers(30, 140))
        lt = int(rng.integers(30, 160))
        lq = lq_aa * step
        q = rng.integers(0, 20, size=lq, dtype=np.uint8)
        t = rng.integers(0, 20, size=lt, dtype=np.uint8)
        if trial % 3 == 0:
            m = min(18, lq_aa // 3, lt // 3)
            for k in range(m):
                t[k] = q[k * step]
                t[lt - 1 - k] = q[(lq_aa - 1 - k) * step]
        if trial % 7 == 0:
            q[rng.integers(0, lq)] = 20
            t[rng.integers(0, lt)] = 21

        qo = np.array([0, lq], dtype=np.int64)
        to = np.array([0, lt], dtype=np.int64)
        pq = np.array([0], dtype=np.int32)
        pt = np.array([0], dtype=np.int32)
        aq = np.array([int(rng.integers(0, lq))], dtype=np.int32)
        at = np.array([int(rng.integers(0, lt))], dtype=np.int32)
        b_val = -1 if (trial % 5 == 0) else int(rng.integers(12, 95))
        bands = np.array([b_val], dtype=np.int32)

        out_avx = np.zeros((1, 10), dtype=np.int32)
        out_arm = np.zeros((1, 10), dtype=np.int32)
        sc_a, sc_b = np.zeros(1, np.float32), np.zeros(1, np.float32)
        tau_a, tau_b = np.zeros(1, np.float64), np.zeros(1, np.float64)
        lo_a, lo_b = np.zeros(1, np.int32), np.zeros(1, np.int32)
        ln_a, ln_b = np.zeros(1, np.int32), np.zeros(1, np.int32)

        lib_avx.fast_cpu_local_alignment(
            1, fc._ptr(pq), fc._ptr(pt), fc._ptr(aq), fc._ptr(at),
            fc._ptr(qo), fc._ptr(q), step, fc._ptr(to), fc._ptr(t),
            35, 11, 1, 15, -4, fc._ptr(sc_a), fc._ptr(tau_a), fc._ptr(lo_a), fc._ptr(ln_a),
            fc._ptr(out_avx), None, None, fc._ptr(bands),
        )
        f_arm(
            1, fc._ptr(pq), fc._ptr(pt), fc._ptr(aq), fc._ptr(at),
            fc._ptr(qo), fc._ptr(q), step, fc._ptr(to), fc._ptr(t),
            35, 11, 1, 15, -4, fc._ptr(sc_b), fc._ptr(tau_b), fc._ptr(lo_b), fc._ptr(ln_b),
            fc._ptr(out_arm), None, None, fc._ptr(bands),
        )
        np.testing.assert_array_equal(out_avx, out_arm, err_msg=f"AVX2 vs ARM64 mismatch at trial={trial}, step={step}, b={b_val}")


def test_titin_10k_griewank_and_swapped_topk_none_multi_gene(tmp_path: Path):
    """Verify active-band Titin L=35,000 Griewank RAM bound (<40 MB vs 138 MB dense) & direct swapped top_k=None recovery (220/220 vs 128)."""
    import subprocess, sys
    rng = np.random.default_rng(10000)

    # Half 1: Isolated subprocess VmHWM check on wide-band Titin L=35,000, band=2000 (kills un-checkpointed BASE 138 MB & naive full-Lt ckpt 86 MB!)
    titin_script = (
        "import numpy as np, resource; from parallax import fast_cpu as fc\n"
        "rng = np.random.default_rng(10000); lib = fc._load_seqcpu_lib(); L = 35000\n"
        "q = rng.integers(0, 20, size=L, dtype=np.uint8)\n"
        "t = np.concatenate([q[:17500], rng.integers(0, 20, size=150, dtype=np.uint8), q[17500:]])\n"
        "qo = np.array([0, len(q)], dtype=np.int64); to = np.array([0, len(t)], dtype=np.int64)\n"
        "z0 = np.array([0], dtype=np.int32); b_arr = np.array([2000], dtype=np.int32)\n"
        "sc = np.zeros(1, np.float32); tau = np.zeros(1, np.float64); lo = np.zeros(1, np.int32); ln = np.zeros(1, np.int32); al = np.zeros((1, 10), np.int32)\n"
        "r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "lib.fast_cpu_local_alignment(1, fc._ptr(z0), fc._ptr(z0), fc._ptr(z0), fc._ptr(z0), fc._ptr(qo), fc._ptr(q), 1, fc._ptr(to), fc._ptr(t), 2000, 11, 1, 15, -4, fc._ptr(sc), fc._ptr(tau), fc._ptr(lo), fc._ptr(ln), fc._ptr(al), None, None, fc._ptr(b_arr))\n"
        "r1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "assert int(al[0, 0]) == 0 and int(al[0, 1]) == L - 1 and int(al[0, 2]) == 0 and int(al[0, 3]) == L + 150 - 1 and int(al[0, 9]) > 150000\n"
        "import sys as _sys\n"
        "div = (1024.0 * 1024.0) if _sys.platform == 'darwin' else 1024.0\n"
        "print(f'DMEM_MB={(r1 - r0) / div:.2f}')\n"
    )
    r_sub = subprocess.run([sys.executable, "-c", titin_script], capture_output=True, text=True, check=True)
    dmem_mb = float([ln.split("=")[1] for ln in r_sub.stdout.splitlines() if ln.startswith("DMEM_MB=")][0])
    assert dmem_mb < 40.0, f"Active-band Griewank Titin L=35k,b=2000 exceeded 40 MB bound: {dmem_mb:.2f} MB"

    # Half 2: Direct swapped fast_search(..., top_k=None, max_target_seqs=1) on 220 weak sub-floor mini-genes (kills BASE FAST_TOP_K=128 truncation!)
    aa20 = np.array(list(AA_ALPHABET[:20]))
    genes = ["".join(rng.choice(aa20, size=14)) for _ in range(220)]
    contig = "ATG".join(_aa_to_cds(g) for g in genes)
    assert len(contig) < 12000
    q_genes = tmp_path / "genes220.faa"
    q_genes.write_text("".join(f">g_{i}\n{g}\n" for i, g in enumerate(genes)))
    s_contig = tmp_path / "contig.fna"
    s_contig.write_text(f">chr_mini\n{contig}\n")
    ix_sw = tmp_path / "ix_genes"
    fc.makedb_aa_only(q_genes, ix_sw, quiet=True)
    out_tb = tmp_path / "swapped_direct.tsv"
    st_sw = fc.fast_search(
        s_contig, ix_sw, mode="blastx", out_tsv=out_tb, evalue=10.0,
        max_target_seqs=1, top_k=None, _subject_lengths=np.array([len(contig)], dtype=np.int64), quiet=True,
    )
    assert int(st_sw["n_dp_pairs"]) > 160, (
        f"Swapped top_k=None cap truncated DP pairs to {st_sw['n_dp_pairs']}/220 (<= 128) when max_target_seqs=1!"
    )
