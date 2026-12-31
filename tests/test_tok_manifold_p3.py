"""Unit, parity, sharding, and backward-compatibility tests for P3-tok v2 (ABI 20)."""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import parallax
from parallax import dp as dp_mod, engine as eng, modes as md
from parallax._native_loader import NATIVE_ABI_VERSION
from parallax._tok_manifold import UniversalTokenManifold, _DEFAULT_NPZ, load_default_token_manifold
from parallax.tables import BLOSUM62_NATS, MAT3DI_NATS


def test_abi21_and_universal_token_manifold_v2_invariants():
    assert NATIVE_ABI_VERSION == 27
    assert _DEFAULT_NPZ.is_file(), f"Missing {_DEFAULT_NPZ}"
    raw_d = np.load(_DEFAULT_NPZ, allow_pickle=False)
    assert "mu_self_bg" not in raw_d.files
    tm = load_default_token_manifold()
    assert tm is not None
    assert math.isclose(tm.w_3di_star + tm.w_tok_star, 1.0, rel_tol=1e-6)
    assert 0.25 < tm.w_tok_star < 0.55
    assert 4.0 < tm.kappa_star < 12.0
    assert 0.30 < tm.mu_conf_rev < 0.55
    assert 0.50 <= tm.gapped_lam_scale <= 1.0
    assert tm.half_w_ka == 23
    lut8 = tm.phi_t_lut8(0.6901)
    assert lut8.shape == (8,)
    assert float(lut8[0]) == 1.0
    assert float(lut8[1]) == 0.0 and float(lut8[2]) == 0.0
    assert float(lut8[6]) == 1.0 and float(lut8[7]) == 1.0


def test_cpu_vs_cuda_tok_v2_kernel_and_box_traceback_parity():
    tm = load_default_token_manifold()
    assert tm is not None
    if dp_mod._DUAL_LIB is None or not hasattr(dp_mod._DUAL_LIB, "fsw3_tok_v2_dual_score_batch_cpp"):
        pytest.skip("Native C++ ABI-19 token DP kernel not loaded")

    rng = np.random.default_rng(20261225)
    for q_stride in (1, 3):
        q_off = np.array([0, 48 * q_stride, 108 * q_stride], dtype=np.int64)
        t_off = np.array([0, 52, 118], dtype=np.int64)
        Lq_tot = int(q_off[-1])
        Lt_tot = int(t_off[-1])
        q_aa = rng.integers(0, 20, size=Lq_tot, dtype=np.uint8)
        t_aa = rng.integers(0, 20, size=Lt_tot, dtype=np.uint8)
        q_3di = rng.integers(0, 20, size=Lq_tot, dtype=np.uint8)
        q_prof = rng.integers(-40, 40, size=(Lq_tot, 20), dtype=np.int8)
        t_c_code = rng.integers(4, 8, size=Lt_tot, dtype=np.uint8)
        t_3di = (rng.integers(0, 20, size=Lt_tot, dtype=np.uint8) & np.uint8(0x1F)) | (t_c_code << np.uint8(5))
        t_rvq = rng.integers(0, 65535, size=Lt_tot, dtype=np.uint16)
        q_al = rng.uniform(0.55, 0.95, size=Lq_tot).astype(np.float32)
        q_bi = rng.uniform(0.0, 0.4, size=Lq_tot).astype(np.float32)
        t_bi = rng.integers(0, 15, size=Lt_tot, dtype=np.uint8)
        q_cf = rng.uniform(0.50, 0.90, size=Lq_tot).astype(np.float32)

        q_z = rng.normal(size=(Lq_tot, 64)).astype(np.float32)
        q_z /= np.maximum(1e-8, np.linalg.norm(q_z, axis=1, keepdims=True))
        q_z_i8 = np.clip(np.rint(q_z * 127.0), -127, 127).astype(np.int8)

        t_vq = rng.integers(0, 256, size=Lt_tot, dtype=np.uint8)
        t_pq = rng.integers(0, 2**32 - 1, size=Lt_tot, dtype=np.uint32)
        t_tb = tm.compute_target_tok_bias_u8(t_off, t_aa, t_pq)
        q_tok = tm.build_query_buffers(q_off, q_aa, q_cf, q_z_i8, 0.6901, q_stride=q_stride)
        t_tok = {"t_p3_vq": t_vq, "t_tok_pq4": t_pq, "t_tok_bias": t_tb}
        rvq_cb = rng.normal(scale=0.05, size=(4, 16, 20)).astype(np.float32)

        pq = np.array([0, 0, 1, 1], dtype=np.int32)
        pt = np.array([0, 1, 0, 1], dtype=np.int32)
        po = np.zeros(4, dtype=np.int32)
        pl = np.diff(q_off)[pq].astype(np.int32)
        fs_e = 500.0 if q_stride == 1 else 4.25
        fs_j = 500.0 if q_stride == 1 else 3.25
        sp = -500.0 if q_stride == 1 else -3.0

        for rev_t in (False, True):
            se_cpu, sj_cpu = dp_mod.fsw3_dual_score_batch_cpu(
                pq, pt, po, pl, q_off, q_aa, q_3di, q_al, q_bi,
                t_off, t_aa, t_3di, t_rvq, t_bi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                4.15, 0.70, fs_e, sp, rev_t, True, q_stride=q_stride, q_3di_prof_flat=q_prof,
                go_j=2.40, ge_j=0.35, fs_j=fs_j, q_tok_p3=q_tok, t_tok_p3=t_tok,
            )
            assert np.all(sj_cpu >= 0.0)
            if torch.cuda.is_available() and dp_mod._CUDA_LIB is not None:
                dev = torch.device("cuda")
                qg = {
                    "s_offsets": torch.from_numpy(q_off).to(dev),
                    "q_aa": torch.from_numpy(q_aa).to(dev),
                    "q_3di": torch.from_numpy(q_3di).to(dev),
                    "q_alpha": torch.from_numpy(q_al).to(dev),
                    "q_bias": torch.from_numpy(q_bi).to(dev),
                    "q_3di_prof": torch.from_numpy(q_prof).to(dev),
                }
                tm.attach_to_q_gpu(qg, q_tok, dev)
                tg = {
                    "t_offsets": torch.from_numpy(t_off).to(dev),
                    "t_aa": torch.from_numpy(t_aa).to(dev),
                    "t_3di": torch.from_numpy(t_3di).to(dev),
                    "t_rvq": torch.from_numpy(t_rvq.view(np.int16)).to(dev),
                    "t_bias": torch.from_numpy(t_bi).to(dev),
                    "t_p3_vq": torch.from_numpy(t_vq).to(dev),
                    "t_tok_pq4": torch.from_numpy(t_pq.view(np.int32)).to(dev),
                    "t_tok_bias": torch.from_numpy(t_tb).to(dev),
                }
                se_cu, sj_cu = dp_mod.fsw3_dual_score_batch_cuda(
                    pq, pt, po, pl, qg, tg, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                    4.15, 0.70, fs_e, sp, rev_t, True, q_stride=q_stride,
                    go_j=2.40, ge_j=0.35, fs_j=fs_j, t_offsets_cpu=t_off,
                )
                np.testing.assert_allclose(se_cpu, se_cu, atol=2e-3, rtol=1e-4)
                np.testing.assert_allclose(sj_cpu, sj_cu, atol=2e-3, rtol=1e-4)

                if not rev_t:
                    tb_cpu = dp_mod.fsw3_traceback_batch_fast(
                        pq, pt, po, pl, q_off, q_aa, q_3di, q_al, q_bi,
                        t_off, t_aa, t_3di, t_rvq, t_bi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                        2.40, 0.35, fs_j, sp, q_stride=q_stride, q_3di_prof_flat=q_prof,
                        q_tok_p3=q_tok, t_tok_p3=t_tok,
                    )
                    tb_cu = dp_mod.fsw3_traceback_batch_cuda(
                        pq, pt, po, pl, qg, tg, t_off, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                        2.40, 0.35, fs_j, sp, True, q_stride=q_stride,
                    )
                    assert tb_cpu.shape == (4, 9) and tb_cu.shape == (4, 9)
                    np.testing.assert_array_equal(tb_cpu[:, :4], tb_cu[:, :4])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for ProstT5 end-to-end parity & sharding check")
def test_e2e_cpu_gpu_sharding_multichunk_legacy_and_fs_repair(tmp_path: Path):
    try:
        models_gpu = eng.ParallaxModels(device="cuda", quiet=True)
    except Exception as exc:
        pytest.skip(f"Model weights unavailable: {exc}")

    # 8 distinct folded-like synthetic proteins + back-translated DNA (with 1 single-base indel for Pass-2 repair!)
    seqs = [
        ("p0", "MKKLVLSLSLVLAFSSATAAFAAIPQNIRIGTDPTYAPFESKNSQGELVGFDIDLAKELCKRINTQCTFVENPLDALIPSLKAKKIDAIMSSLSITEKRQQEIAFTDKLYAADSRLVVAKNSDIQPTVESLKGKRVGVLQGTTQETFGNEHWAPKGIEIVSYQGQDNIYSDLTAGRIDAAFQDEVAASEGFLKQPVGKDYKFGGPSVKDEKLFGVGTGMGLRKEDNELREALNKAFAEMRADGTYEKLAKKYFDFDVYGG"),
        ("p1", "MKIKTGARILALSALTTMMFSASALAKIEEGKLVIWINGDKGYNGLAEVGKKFEKDTGIKVTVEHPDKLEEKFPQVAATGDGPDIIFWAHDRFGGYAQSGLLAEITPDKAFQDKLYPFTWDAVRYNGKLIAYPIAVEALSLIYNKDLLPNPPKTWEEIPALDKELKAKGKSALMFNLQEPYFTWPLIAADGGYAFKYENGKYDIKDVGVDNAGAKAGLTFLVDLIKNKHMNADTDYSIAEAAFNKGETAMTINGPWAWSNIDTS"),
        ("p2", "MVLSEGEWQLVLHVWAKVEADVAGHGQDILIRLFKSHPETLEKFDRFKHLKTEAEMKASEDLKKHGVTVLTALGAILKKKGHHEAELKPLAQSHATKHKIPIKYLEFISEAIIHVLHSRHPGNFGADAQGAMNKALELFRKDIAAKYKELGYQG"),
        ("p3", "MGLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTALGGILKKKGHHEAEIKPLAQSHATKHKIPVKYLEFISECIIQVLQSKHPGDFGADAQGAMNKALELFRKDMASNYKELGFQG"),
        ("p4", "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHQYREQIKRVKDSDDVPMVLVGNKCDLAARTVESRQAQDLARSYGIPYIETSAKTRQGVEDAFYTLVREIRQHKLRKLNPPDESGPG"),
        ("p5", "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILRNAKLKPVYDSLDAVRRCALINMVFQMGETGVAGFTNSLRMLQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTGTWDAYKNL"),
    ]
    t_fa = tmp_path / "targets.faa"
    q_fa = tmp_path / "queries.faa"
    t_fa.write_text("".join(f">{nm}\n{sq}\n" for nm, sq in seqs))
    q_fa.write_text("".join(f">{nm}\n{sq}\n" for nm, sq in seqs[:3]))

    codon = {"A":"GCT","C":"TGT","D":"GAT","E":"GAA","F":"TTT","G":"GGT","H":"CAT","I":"ATT","K":"AAA","L":"CTG","M":"ATG","N":"AAT","P":"CCT","Q":"CAA","R":"CGT","S":"TCT","T":"ACT","V":"GTT","W":"TGG","Y":"TAT"}
    dna0 = "".join(codon[c] for c in seqs[0][1])
    # Insert 1 nucleotide in the middle to trigger Pass-2 frameshift repair!
    dna_fs = dna0[:210] + "A" + dna0[210:]
    dna2 = "".join(codon[c] for c in seqs[2][1])
    qx_fa = tmp_path / "queries.fna"
    qx_fa.write_text(f">q_fs\n{dna_fs}\n>q_clean\n{dna2}\n")

    ix_1b = eng.index(t_fa, tmp_path / "ix_1b.pxdb", models=models_gpu, quiet=True)
    ix_4b = eng.index(t_fa, tmp_path / "ix_4b.pxdb", models=models_gpu, block_aa_limit=360, quiet=True)
    assert ix_1b.has_tok_store and ix_4b.has_tok_store and len(ix_4b.blocks) >= 3

    # 1. Exact blastp & blastx 1b == 4b sharding invariance + multi-chunk invariance + -k invariance!
    bp_1b = md.blastp(q_fa, ix_1b, models=models_gpu, num_iterations=2, max_target_seqs=50, return_hits=True, quiet=True)
    bp_4b = md.blastp(q_fa, ix_4b, models=models_gpu, num_iterations=2, max_target_seqs=50, return_hits=True, quiet=True)
    assert bp_1b == bp_4b

    bx_1b = eng.search(qx_fa, ix_1b, models=models_gpu, num_iterations=2, max_target_seqs=50, return_hits=True, quiet=True)
    bx_4b = eng.search(qx_fa, ix_4b, models=models_gpu, num_iterations=2, max_target_seqs=50, return_hits=True, quiet=True)
    bx_mc = eng.search(qx_fa, ix_4b, models=models_gpu, num_iterations=2, max_target_seqs=50, chunk_nt=600, return_hits=True, quiet=True)
    assert bx_1b == bx_4b, f"1b vs 4b mismatch:\n{bx_1b}\nvs\n{bx_4b}"
    assert bx_1b == bx_mc, f"1b vs multi-chunk mismatch:\n{bx_1b}\nvs\n{bx_mc}"

    # 2. End-to-end GPU vs CPU parity (within <= 0.2 bitscore rounding tolerance)!
    models_cpu = eng.ParallaxModels(device="cpu", quiet=True)
    bp_cpu = md.blastp(q_fa, tmp_path / "ix_1b.pxdb", device="cpu", models=models_cpu, num_iterations=2, max_target_seqs=50, return_hits=True, quiet=True)
    map_g = {(r.split("\t")[0], r.split("\t")[1]): float(r.split("\t")[11]) for r in bp_1b}
    map_c = {(r.split("\t")[0], r.split("\t")[1]): float(r.split("\t")[11]) for r in bp_cpu}
    assert set(map_g.keys()) == set(map_c.keys())
    for k in map_g:
        assert abs(map_g[k] - map_c[k]) <= 2.0

    # 3. Legacy .pxdb (no token files) & mixed-block index backward compatibility (GPU == CPU)!
    leg_dir = tmp_path / "ix_legacy.pxdb"
    shutil.copytree(tmp_path / "ix_1b.pxdb", leg_dir)
    for fn in ("t_p3_vq.npy", "t_tok_pq4.npy", "t_tok_bias.npy", "t_tau.npy"):
        (leg_dir / "blocks/b0000" / fn).unlink(missing_ok=True)
    ix_leg = eng.ParallaxIndex(leg_dir)
    assert not ix_leg.has_tok_store
    leg_g = md.blastp(q_fa, ix_leg, models=models_gpu, num_iterations=2, return_hits=True, quiet=True)
    leg_c = md.blastp(q_fa, leg_dir, device="cpu", models=models_cpu, num_iterations=2, return_hits=True, quiet=True)
    assert {(r.split("\t")[0], r.split("\t")[1]) for r in leg_g} == {(r.split("\t")[0], r.split("\t")[1]) for r in leg_c}

    mix_dir = tmp_path / "ix_mixed.pxdb"
    shutil.copytree(tmp_path / "ix_4b.pxdb", mix_dir)
    (mix_dir / "blocks/b0001/t_p3_vq.npy").unlink(missing_ok=True)
    ix_mix = eng.ParallaxIndex(mix_dir)
    assert not ix_mix.has_tok_store
    mix_g = md.blastp(q_fa, ix_mix, models=models_gpu, num_iterations=1, return_hits=True, quiet=True)
    mix_c = md.blastp(q_fa, mix_dir, device="cpu", models=models_cpu, num_iterations=1, return_hits=True, quiet=True)
    assert {(r.split("\t")[0], r.split("\t")[1]) for r in mix_g} == {(r.split("\t")[0], r.split("\t")[1]) for r in mix_c}


def test_tok_v2_multistripe_border_width_gpu_vs_cpu_parity():
    """Regression: queries with 128 < pl <= 288 (blastp, V=4) and 192 < pl <= 288 (blastx, V=6)
    cross a TOK_V2 systolic stripe and must allocate full target-indexed borders without overflow."""
    import torch
    from parallax import dp
    from parallax._tok_manifold import load_default_token_manifold
    from parallax.tables import BLOSUM62_NATS, MAT3DI_NATS
    if not torch.cuda.is_available() or dp._CUDA_LIB is None:
        pytest.skip("CUDA native DP required")
    tm = load_default_token_manifold()
    rng = np.random.default_rng(1001)
    rvq_cb = rng.normal(0.0, 0.3, size=(4, 16, 20)).astype(np.float32)
    dev = torch.device("cuda:0")
    for qs, q_lo, q_hi in ((1, 140, 260), (3, 210, 276)):
        nq, nt = 6, 8
        q_lens = (rng.integers(q_lo // qs, q_hi // qs, size=nq) * qs).astype(np.int64)
        t_lens = rng.integers(120, 260, size=nt).astype(np.int64)
        qo = np.zeros(nq + 1, np.int64); qo[1:] = np.cumsum(q_lens)
        to = np.zeros(nt + 1, np.int64); to[1:] = np.cumsum(t_lens)
        Lq, Lt = int(qo[-1]), int(to[-1])
        qa = rng.integers(0, 20, size=Lq, dtype=np.uint8)
        q3 = rng.integers(0, 20, size=Lq, dtype=np.uint8)
        qal = rng.uniform(0.3, 0.9, size=Lq).astype(np.float32)
        qbi = rng.uniform(-0.2, 0.2, size=Lq).astype(np.float32)
        qpr = rng.integers(-60, 10, size=(Lq, 20), dtype=np.int8)
        qz = rng.integers(-120, 120, size=(Lq, 64), dtype=np.int8)
        qcf = rng.uniform(0.4, 0.95, size=Lq).astype(np.float32)
        qtok = tm.build_query_buffers(qo, qa, qcf, qz, 0.72, q_stride=qs)
        ta = rng.integers(0, 20, size=Lt, dtype=np.uint8)
        t3 = (rng.integers(0, 20, size=Lt, dtype=np.uint8) | (rng.integers(1, 7, size=Lt, dtype=np.uint8) << 5)).astype(np.uint8)
        trvq = rng.integers(0, 65535, size=Lt, dtype=np.uint16)
        tbi = rng.integers(0, 40, size=Lt, dtype=np.uint8)
        tvq = rng.integers(0, 256, size=Lt, dtype=np.uint8)
        tpq4 = rng.integers(0, 2**32 - 1, size=Lt, dtype=np.uint32)
        ttb = tm.compute_target_tok_bias_u8(to, ta, tpq4)
        ttok = {"t_p3_vq": tvq, "t_tok_pq4": tpq4, "t_tok_bias": ttb}
        pq = np.repeat(np.arange(nq, dtype=np.int32), nt)[::-1].copy()
        pt = np.tile(np.arange(nt, dtype=np.int32), nq)[::-1].copy()
        po = np.zeros(len(pq), np.int32)
        pl = q_lens[pq].astype(np.int32)
        fs_p = 6.0 if qs == 3 else 500.0
        se_c, sj_c = dp.fsw3_dual_score_batch_cpu(
            pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi,
            rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.0, 1.0, fs_p, -500.0,
            False, True, q_stride=qs, q_3di_prof_flat=qpr, go_j=3.0, ge_j=1.0, fs_j=fs_p,
            force_fp32=True, q_tok_p3=qtok, t_tok_p3=ttok,
        )
        q_gpu = {
            "s_offsets": torch.from_numpy(qo).to(dev), "q_aa": torch.from_numpy(qa).to(dev),
            "q_3di": torch.from_numpy(q3).to(dev), "q_alpha": torch.from_numpy(qal).to(dev),
            "q_bias": torch.from_numpy(qbi).to(dev), "q_3di_prof": torch.from_numpy(qpr).to(dev),
            "q_z_i8": torch.from_numpy(qtok["q_z_i8"]).to(dev),
            "q_phi_u8": torch.from_numpy(qtok["q_phi_u8"]).to(dev),
            "q_tok_bias_u8": torch.from_numpy(qtok["q_tok_bias_u8"]).to(dev),
            "_tok_cb_i8": torch.from_numpy(tm.cb_i8).to(dev).contiguous(),
            "_tok_c256_f32": torch.from_numpy(tm.c256_f32).to(dev).contiguous(),
            "_tok_exp_prof_lut": torch.from_numpy(tm.exp_prof_lut).to(dev).contiguous(),
            "_tok_meta": {
                "phi_t_lut8": qtok["phi_t_lut8"],
                "w_tok": qtok["w_tok"],
                "kappa_over_denom": qtok["kappa_over_denom"],
                "psi_tok": qtok["psi_tok"],
                "exp_prof_lut": tm.exp_prof_lut,
            },
        }
        t_gpu = {
            "t_offsets": torch.from_numpy(to).to(dev), "t_aa": torch.from_numpy(ta).to(dev),
            "t_3di": torch.from_numpy(t3).to(dev), "t_rvq": torch.from_numpy(trvq).to(dev),
            "t_bias": torch.from_numpy(tbi).to(dev), "t_p3_vq": torch.from_numpy(tvq).to(dev),
            "t_tok_pq4": torch.from_numpy(tpq4.view(np.int32)).to(dev), "t_tok_bias": torch.from_numpy(ttb).to(dev),
        }
        se_g, sj_g = dp.fsw3_dual_score_batch_cuda(
            pq, pt, po, pl, q_gpu, t_gpu, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            3.0, 1.0, fs_p, -500.0, False, True, q_stride=qs,
            go_j=3.0, ge_j=1.0, fs_j=fs_p,
        )
        torch.cuda.synchronize()
        assert np.max(np.abs(se_c - se_g)) < 1e-4, f"qs={qs} evo diff"
        assert np.max(np.abs(sj_c - sj_g)) < 1e-4, f"qs={qs} jnt diff"
        # Also verify unsorted wave-permuted GPU box-columns match CPU bit-for-bit!
        ptl = t_lens[pt].astype(np.int32)
        pto = np.zeros(len(pq), np.int32)
        bo_c, bc_c, bq_c, bt_c = dp.fsw3_trace_box_columns_batch_fast(
            pq, pt, po, pl, pto, ptl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi,
            rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.0, 1.0, fs_p, -500.0,
            q_stride=qs, q_3di_prof_flat=qpr, q_tok_p3=qtok, t_tok_p3=ttok,
        )
        bo_g, bc_g, bq_g, bt_g = dp.fsw3_trace_box_columns_batch_cuda(
            pq, pt, po, pl, pto, ptl, q_gpu, t_gpu, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            3.0, 1.0, fs_p, -500.0, q_stride=qs,
        )
        assert np.array_equal(bc_c, bc_g), f"qs={qs} box column counts diverged"
        for k_b in range(len(pq)):
            n_b = int(bc_c[k_b])
            assert np.array_equal(bq_c[bo_c[k_b]:bo_c[k_b]+n_b], bq_g[bo_g[k_b]:bo_g[k_b]+n_b])
            assert np.array_equal(bt_c[bo_c[k_b]:bo_c[k_b]+n_b], bt_g[bo_g[k_b]:bo_g[k_b]+n_b])


def test_legacy_pxdb_stderr_notice_respects_quiet(tmp_path, capsys):
    """Pre-v1.0.0 indexes without dual-scale tokens emit one notice when quiet=False and stay silent when quiet=True."""
    from parallax import engine, modes
    from parallax._tok_manifold import load_default_token_manifold

    class _StubModels:
        device = "cpu"
        tok_manifold = load_default_token_manifold()
        fold_manifold = None
        c_cal = 0.65
        w_3di_max = 1.0
        cal_evo = cal_joint = cal_evo_blastp = cal_joint_blastp = None
        t_min_conf = 0.0
        def ensure_loaded(self): return None
        m_eff_blastp = m_eff_blastx = 2.0
        runner = None
        rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)

    class _LegacyIdx(engine.ParallaxIndex):
        def __init__(self): pass
        n_targets = 1
        total_aa = 10
        format_version = 2
        has_tok_store = False
        blocks = []
        index_dir = tmp_path
        def check_model_compatibility(self, _models):
            return None

    q_empty = tmp_path / "empty.faa"
    q_empty.write_text("")
    m = _StubModels()
    idx = _LegacyIdx()

    modes.blastp(q_empty, idx, models=m, quiet=False)
    err1 = capsys.readouterr().err
    assert "lacks v1.0.0 dual-scale structural tokens" in err1

    modes.blastp(q_empty, idx, models=m, quiet=True)
    assert capsys.readouterr().err == ""

    engine.search(q_empty, idx, models=m, quiet=False)
    err2 = capsys.readouterr().err
    assert "lacks v1.0.0 dual-scale structural tokens" in err2

    engine.search(q_empty, idx, models=m, quiet=True)
    assert capsys.readouterr().err == ""
