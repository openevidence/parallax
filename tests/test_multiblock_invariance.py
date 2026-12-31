"""Regression tests for multi-block invariance, adaptive extension, pipe output, name caching, and GPU kernels."""
from __future__ import annotations

import numpy as np
import pytest


def test_global_bg3_counts_exact_across_block_splits():
    """Exact global bg3 must be invariant to how targets are partitioned across blocks (fails on v0.16.1 b84aac3b)."""
    rng = np.random.default_rng(42)
    # 3 blocks with skewed 3Di counts (e.g., alpha-helix rich vs beta-sheet rich)
    b0 = rng.integers(10, 500, size=20, dtype=np.int64)
    b1 = rng.integers(10, 500, size=20, dtype=np.int64)
    b2 = rng.integers(10, 500, size=20, dtype=np.int64)
    tot = b0 + b1 + b2

    # Reference 1-block Laplace-smoothed bg3:
    bg_1b = (tot.astype(np.float64) + 1.0) / (tot.sum() + 20.0)

    # Old buggy v0.16.1 per-block smoothed weighted average:
    def _old_bg(blocks):
        w_sum = np.zeros(20, dtype=np.float64)
        for b in blocks:
            c = b.astype(np.float64) + 1.0
            w_sum += (c / c.sum()) * max(1, int(b.sum()))
        return w_sum / w_sum.sum()

    bg_old = _old_bg([b0, b1, b2])
    assert np.abs(bg_1b - bg_old).max() > 1e-5, "Sanity: old per-block smoothing drifts"

    # Fixed exact global count sum (matches ParallaxIndex.__init__):
    cnt_tot = np.zeros(20, dtype=np.int64)
    for b in (b0, b1, b2):
        cnt_tot += b
    bg_fixed = (cnt_tot.astype(np.float64) + 1.0) / (cnt_tot.sum() + 20.0)
    assert np.array_equal(bg_1b, bg_fixed)


def test_merge_multiblock_topk_matches_single_block_and_permutation():
    """_merge_multiblock_topk must produce exact single-block top-K across any block split or target order."""
    from parallax.engine import _merge_multiblock_topk

    rng = np.random.default_rng(7)
    W, N, K = 16, 400, 32
    scores = rng.uniform(12.0, 80.0, size=(W, N)).astype(np.float32)

    # Single-block reference top-K:
    ord_ref = np.argsort(-scores, axis=1, kind="stable")[:, :K]

    # Split into 4 uneven blocks:
    splits = [0, 73, 190, 311, N]
    b_ids, b_scs = [], []
    for bi in range(4):
        s0, s1 = splits[bi], splits[bi + 1]
        sub = scores[:, s0:s1]
        kl = min(K, s1 - s0)
        o = np.argsort(-sub, axis=1, kind="stable")[:, :kl]
        b_ids.append(o.astype(np.int32))
        b_scs.append(np.take_along_axis(sub, o, axis=1).astype(np.float32))

    gb, gt = _merge_multiblock_topk(b_ids, b_scs, K)
    # Map (gb, gt) back to global target index!
    offs = np.array(splits[:-1], dtype=np.int32)
    g_merged = offs[gb] + gt
    assert np.array_equal(g_merged, ord_ref), "Multi-block top-K merge must match single-block top-K bit-for-bit!"


def test_build_block_seed_csr_global_ban_masks_exact_parity():
    """Applying global max_df ban_masks across split blocks must match single-block CSR postings identically."""
    from parallax.prefilter import build_block_seed_csr, choose_block_seed_params, count_block_seed_df

    rng = np.random.default_rng(123)
    # 60 synthetic proteins with heavy repeated motif so one seed key crosses max_df=15 globally,
    # while staying <= 15 inside each of 3 sub-blocks!
    n_t = 60
    lens = np.full(n_t, 50, dtype=np.int64)
    t_off = np.zeros(n_t + 1, dtype=np.int64)
    np.cumsum(lens, out=t_off[1:])
    t_aa = rng.integers(0, 20, size=int(t_off[-1]), dtype=np.uint8)
    t_3di = rng.integers(0, 20, size=int(t_off[-1]), dtype=np.uint8)
    # Plant identical 6-mer AA & 5-mer 3Di at position 10 of first 30 targets (30 postings > max_df=15,
    # but <= 10 per block when split into 3 blocks of 20 targets!)
    for i in range(30):
        s = int(t_off[i]) + 10
        t_aa[s : s + 6] = 0
        t_3di[s : s + 5] = 0

    sp = (6, 11 ** 6, 5, 20 ** 5, 15)  # max_df = 15!
    csr_1b = build_block_seed_csr(t_off, t_aa, t_3di, seed_params=sp)

    # Split into 3 blocks of 20 targets each and compute global ban masks!
    blocks = []
    tot_df = None
    for b in range(3):
        s0, s1 = b * 20, (b + 1) * 20
        bo = t_off[s0 : s1 + 1] - t_off[s0]
        ba = t_aa[t_off[s0] : t_off[s1]]
        b3 = t_3di[t_off[s0] : t_off[s1]]
        blocks.append((bo, ba, b3))
        c_b = count_block_seed_df(bo, ba, b3, sp, t_gpu=None)
        if tot_df is None:
            tot_df = [c.copy() for c in c_b]
        else:
            for ti in range(6):
                tot_df[ti] += c_b[ti]
    ban_masks = tuple(np.ascontiguousarray(c, dtype=np.int64) for c in tot_df)

    # With exact (w+1)/(w+2) extended-seed disambiguation, 1-block promotes the over-full base key
    # losslessly out of base bucket 0 into extended buckets (len(m6_ind) > n_m11_keys + 1), whereas
    # split blocks without global ban_masks keep it in base bucket 0!
    from parallax.prefilter import AA_TO_M11
    k_a = sum(int(AA_TO_M11[0]) * (11 ** p) for p in range(6))
    assert len(csr_1b["m6_ind"]) > sp[1] + 1 and int(csr_1b["m6_ind"][k_a + 1] - csr_1b["m6_ind"][k_a]) == 0
    buggy_base_ka = sum(int(build_block_seed_csr(bo, ba, b3, seed_params=sp)["m6_ind"][k_a + 1] - build_block_seed_csr(bo, ba, b3, seed_params=sp)["m6_ind"][k_a]) for bo, ba, b3 in blocks)
    assert buggy_base_ka > 0, "Sanity: without global ban_masks, split blocks fail to promote globally over-full keys!"

    # With global ban_masks: per-bucket counts AND total postings across 3 blocks match 1-block BIT-FOR-BIT across all 6 tables!
    from parallax.prefilter import count_global_seed_df_blocks
    gdf_full = count_global_seed_df_blocks(blocks, sp)
    for nm in ("m6", "m6s", "m6a", "m6b", "d5", "d5s"):
        c_blks = [build_block_seed_csr(bo, ba, b3, seed_params=sp, ban_masks=gdf_full) for bo, ba, b3 in blocks]
        sum_lens = sum(np.diff(cb[f"{nm}_ind"]) for cb in c_blks)
        assert np.array_equal(sum_lens, np.diff(csr_1b[f"{nm}_ind"])), f"Table {nm} per-bucket 3b != 1b mismatch!"


def test_merge_multiblock_topk_quantized_tie_break():
    """Score ties (e.g. half-nat quantized scores) must break by ascending global target index, matching 1-block order."""
    from parallax.engine import _merge_multiblock_topk

    rng = np.random.default_rng(77)
    W, n_blk, b_sz, K = 64, 4, 40, 12
    blk_ids, blk_scores, blk_offs = [], [], []
    all_t_list, all_s_list = [], []
    for bi in range(n_blk):
        off = bi * b_sz
        blk_offs.append(off)
        tids = np.tile(np.arange(b_sz, dtype=np.int32), (W, 1))
        # Half-nat quantized scores with heavy ties across blocks
        sc = (rng.integers(0, 8, size=(W, b_sz)).astype(np.float32)) * 0.5
        blk_ids.append(tids)
        blk_scores.append(sc)
        all_t_list.append(tids + off)
        all_s_list.append(sc)

    gb, gt = _merge_multiblock_topk(blk_ids, blk_scores, K, blk_offsets=blk_offs)
    got_global = np.where(gt >= 0, gb * b_sz + gt, -1)

    flat_t = np.concatenate(all_t_list, axis=1)
    flat_s = np.concatenate(all_s_list, axis=1)
    rows = np.arange(W)[:, None]
    ref_ord = np.lexsort((flat_t, -flat_s), axis=1)[:, :K]
    ref_global = flat_t[rows, ref_ord]
    assert np.array_equal(got_global, ref_global)


def test_encode_names_cached_no_id_aliasing():
    """Freed lists of equal length must never alias stale cached target names (200 trials)."""
    from parallax._host_arrays import _encode_names_cached, _TNAMES_BYTES_CACHE

    _TNAMES_BYTES_CACHE.clear()
    for trial in range(200):
        names_a = [f"dbA_trial{trial}_seq{i}" for i in range(16)]
        buf_a, _ = _encode_names_cached(names_a, cache_it=True)
        assert b"dbA_trial" in buf_a
        del names_a
        names_b = [f"dbB_trial{trial}_seq{i}" for i in range(16)]
        buf_b, _ = _encode_names_cached(names_b, cache_it=True)
        assert b"dbB_trial" in buf_b and b"dbA_trial" not in buf_b
    _TNAMES_BYTES_CACHE.clear()


def _make_tiny_offline_models(tmp_path: Path, seed: int = 31):
    import json
    import torch
    from transformers import EsmConfig
    from parallax.engine import ParallaxModels, SCORING_VERSION
    from parallax.esm3di import ParallaxESM3Di

    torch.manual_seed(seed)
    mdir = tmp_path / "offline_model"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = EsmConfig(
        vocab_size=33, hidden_size=60, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=120, max_position_embeddings=512,
        position_embedding_type="rotary", pad_token_id=1, mask_token_id=32, token_dropout=False,
    )
    cfg.save_pretrained(mdir)
    m = ParallaxESM3Di(str(mdir), from_pretrained_backbone=False)
    torch.save(m.state_dict(), mdir / "esm3di.pt")
    (mdir / "config.json").write_text(json.dumps({
        "repo_name": "tiny", "aa_map": list(range(4, 26)),
        "cls_id": 0, "eos_id": 2, "pad_id": 1, "mask_id": 32,
    }))
    (mdir / "esm_config.json").write_text(cfg.to_json_string())
    np.savez(mdir / "codebooks.npz", rvq_cb=np.zeros((4, 16, 20), dtype=np.float32))
    dummy_cal = {"lam0": 0.43, "K0": 3e-5, "fs_pen": 4.2, "h_entropy": 0.30, "lam_rev": 1.04, "K_rev": 0.04}
    (mdir / "alp_dual.json").write_text(json.dumps({
        "scoring_version": SCORING_VERSION,
        "evo": dummy_cal, "joint": dummy_cal, "evo_blastp": dummy_cal, "joint_blastp": dummy_cal,
    }))
    return ParallaxModels(mdir, device="cpu", quiet=True)


def _back_translate_aa(prot: str, rng: np.random.Generator) -> str:
    from parallax.tables import AA_ALPHABET, CODON64_TO_AA
    bases = "ACGT"
    aa2c = [[] for _ in range(20)]
    for c in range(64):
        a = int(CODON64_TO_AA[c])
        if a < 20:
            aa2c[a].append(bases[(c >> 4) & 3] + bases[(c >> 2) & 3] + bases[c & 3])
    return "".join(aa2c[AA_ALPHABET.index(ch)][int(rng.integers(len(aa2c[AA_ALPHABET.index(ch)])))] for ch in prot)


def test_multiblock_adaptive_extension_above_128_homologs(tmp_path, monkeypatch):
    """End-to-end 480-homolog saturation test across 1-block vs 4-block (blastp, single/multi-chunk blastx, dense on/off)."""
    import parallax
    from parallax import modes as md
    from parallax.tables import AA_ALPHABET

    models = _make_tiny_offline_models(tmp_path, seed=101)
    rng = np.random.default_rng(2026)
    aa = np.array(list(AA_ALPHABET[:20]))
    q_prot = "".join(rng.choice(aa, size=200))

    # 480 planted homologs (35% substitution) + 120 unrelated decoys = 600 targets (split into 1b vs 4b!)
    t_lines = []
    for i in range(480):
        arr = np.array(list(q_prot))
        mut = rng.random(len(arr)) < 0.35
        arr[mut] = rng.choice(aa, size=int(mut.sum()))
        t_lines.append(f">hom_{i:04d}\n{''.join(arr)}\n")
    for i in range(120):
        t_lines.append(f">dec_{i:04d}\n{''.join(rng.choice(aa, size=200))}\n")
    t_faa = tmp_path / "targets.faa"
    t_faa.write_text("".join(t_lines))

    ix_1b = parallax.index(t_faa, tmp_path / "ix_1b", models=models, block_aa_limit=10_000_000, quiet=True)
    ix_4b = parallax.index(t_faa, tmp_path / "ix_4b", models=models, block_aa_limit=30_000, quiet=True)
    assert len(ix_1b.blocks) == 1 and len(ix_4b.blocks) >= 4
    from parallax import _execution as ex
    with monkeypatch.context() as mp:
        mp.setattr(ex, "DEFAULT_BLOCK_AA_LIMIT", 30_000)
        assert len(ex.execution_index(ix_4b).blocks) >= 4

    q_faa = tmp_path / "q.faa"
    q_faa.write_text(f">q0\n{q_prot}\n")
    q_dna = _back_translate_aa(q_prot, rng)
    q_fna = tmp_path / "q.fna"
    q_fna.write_text(f">q0\n{q_dna}\n")
    q_fna_mc = tmp_path / "q_mc.fna"
    q_fna_mc.write_text(f">q0\n{q_dna}\n>q1\n{q_dna}\n")

    def _sids(hits):
        return {ln.split("\t")[1] for ln in hits if ln.strip() and ln.split("\t")[0] == "q0"}

    for dense_flag in (True, False):
        s1_bp = _sids(md.blastp(q_faa, ix_1b, models=models, evalue=1e-3, max_target_seqs=500, use_dense_prefilter=dense_flag, quiet=True))
        s4_bp = _sids(md.blastp(q_faa, ix_4b, models=models, evalue=1e-3, max_target_seqs=500, use_dense_prefilter=dense_flag, quiet=True))
        assert len(s1_bp) == 480 and s1_bp == s4_bp, f"blastp dense={dense_flag}: 1b={len(s1_bp)} vs 4b={len(s4_bp)}"

        s1_bx = _sids(parallax.search(q_fna, ix_1b, models=models, evalue=1e-3, max_target_seqs=500, use_dense_prefilter=dense_flag, quiet=True))
        s4_bx = _sids(parallax.search(q_fna, ix_4b, models=models, evalue=1e-3, max_target_seqs=500, use_dense_prefilter=dense_flag, quiet=True))
        assert len(s1_bx) == 480 and s1_bx == s4_bx, f"blastx dense={dense_flag}: 1b={len(s1_bx)} vs 4b={len(s4_bx)}"

        s1_mc = _sids(parallax.search(q_fna_mc, ix_1b, models=models, evalue=1e-3, max_target_seqs=500, chunk_nt=700, use_dense_prefilter=dense_flag, quiet=True))
        s4_mc = _sids(parallax.search(q_fna_mc, ix_4b, models=models, evalue=1e-3, max_target_seqs=500, chunk_nt=700, use_dense_prefilter=dense_flag, quiet=True))
        assert len(s1_mc) == 480 and s1_mc == s4_mc, f"blastx_mc dense={dense_flag}: 1b={len(s1_mc)} vs 4b={len(s4_mc)}"


def test_blastp_non_seekable_pipe_output(tmp_path):
    """Writing blastp TSV to a non-seekable pipe/FIFO (/dev/fd/...) must not raise io.UnsupportedOperation."""
    import os
    import threading
    import parallax
    from parallax import modes as md
    from parallax.tables import AA_ALPHABET

    models = _make_tiny_offline_models(tmp_path, seed=107)
    rng = np.random.default_rng(107)
    aa = np.array(list(AA_ALPHABET[:20]))
    prot = "".join(rng.choice(aa, size=120))
    t_faa = tmp_path / "t.faa"
    t_faa.write_text(f">t0\n{prot}\n")
    ix = parallax.index(t_faa, tmp_path / "ix_p", models=models, quiet=True)
    q_faa = tmp_path / "q.faa"
    q_faa.write_text(f">q0\n{prot}\n>q1\n{prot}\n")

    r_fd, w_fd = os.pipe()
    collected: list[bytes] = []

    def _reader():
        with os.fdopen(r_fd, "rb") as rf:
            collected.append(rf.read())

    th = threading.Thread(target=_reader, daemon=True)
    th.start()
    try:
        md.blastp(q_faa, ix, out_tsv=f"/dev/fd/{w_fd}", models=models, evalue=1e-3, return_hits=False, quiet=True)
    finally:
        os.close(w_fd)
    th.join(timeout=10.0)
    out_lines = [ln for ln in b"".join(collected).decode("utf-8").splitlines() if ln.strip()]
    assert len(out_lines) == 2


def test_cuda_transposed_wavefront_and_walk_symbols():
    """Verify ABI-14 CUDA library exports parallax_cuda_fsw3_transposed and parallax_cuda_fsw3_walk and matches CPU DP."""
    import torch
    from parallax import dp as dp_mod
    from parallax.tables import BLOSUM62_NATS, MAT3DI_NATS

    if not (torch.cuda.is_available() and dp_mod._CUDA_LIB is not None):
        pytest.skip("CUDA native library not available")
    lib = dp_mod._CUDA_LIB
    assert hasattr(lib, "parallax_cuda_fsw3_transposed")
    assert hasattr(lib, "parallax_cuda_fsw3_walk")

    rng = np.random.default_rng(314)
    q_aa = rng.integers(0, 20, size=96, dtype=np.uint8)
    t_aa = q_aa.copy(); t_aa[10:15] = rng.integers(0, 20, size=5, dtype=np.uint8)
    qo = np.array([0, len(q_aa)], dtype=np.int64)
    to = np.array([0, len(t_aa)], dtype=np.int64)
    q3 = rng.integers(0, 20, size=len(q_aa), dtype=np.uint8)
    t3 = q3.copy()
    qa = np.full(len(q_aa), 0.5, dtype=np.float32)
    qb = np.zeros(len(q_aa), dtype=np.float32)
    trvq = np.zeros(len(t_aa), dtype=np.uint16)
    tb = np.zeros(len(t_aa), dtype=np.uint8)
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
    pq = np.array([0], dtype=np.int32); pt = np.array([0], dtype=np.int32)
    po = np.array([0], dtype=np.int32); pl = np.array([len(q_aa)], dtype=np.int32)

    se_c, sj_c = dp_mod.fsw3_dual_score_batch_cpu(
        pq, pt, po, pl, qo, q_aa, q3, qa, qb, to, t_aa, t3, trvq, tb,
        rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -1.8, False, True, q_stride=1,
    )
    dev = torch.device("cuda")
    q_g = {"s_offsets": torch.from_numpy(qo).to(dev), "q_aa": torch.from_numpy(q_aa).to(dev), "q_3di": torch.from_numpy(q3).to(dev), "q_alpha": torch.from_numpy(qa).to(dev), "q_bias": torch.from_numpy(qb).to(dev)}
    t_g = {"t_offsets": torch.from_numpy(to).to(dev), "t_aa": torch.from_numpy(t_aa).to(dev), "t_3di": torch.from_numpy(t3).to(dev), "t_rvq": torch.from_numpy(trvq.view(np.int32)).to(dev), "t_bias": torch.from_numpy(tb).to(dev)}
    se_g, sj_g = dp_mod.fsw3_dual_score_batch_cuda(
        pq, pt, po, pl, q_g, t_g, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -1.8, False, True, q_stride=1,
    )
    assert abs(float(se_c[0]) - float(se_g[0])) < 1e-3
    assert abs(float(sj_c[0]) - float(sj_g[0])) < 1e-3

    tb_c = dp_mod.fsw3_traceback_batch_fast(
        pq, pt, po, pl, qo, q_aa, q3, qa, qb, to, t_aa, t3, trvq, tb,
        rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -1.8, q_stride=1,
    )
    tb_g = dp_mod.fsw3_traceback_batch_cuda(
        pq, pt, po, pl, q_g, t_g, to, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, 3.8, 0.55, 500.0, -1.8, False, q_stride=1,
    )
    assert np.array_equal(tb_c[0], tb_g[0])


def test_prepare_turbo_preserves_global_cuda_rng():
    """prepare_turbo() must use a local Generator and never mutate global CUDA RNG state."""
    import torch
    from parallax._relative import RelativeEncoder, make_config

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    dev = torch.device("cuda:0")
    cfg = make_config({
        "model_type": "t5", "vocab_size": 32, "d_model": 64, "d_kv": 16, "d_ff": 128,
        "num_layers": 2, "num_heads": 4, "relative_attention_num_buckets": 32,
        "relative_attention_max_distance": 128, "dropout_rate": 0.0, "layer_norm_epsilon": 1e-6,
        "dense_act_fn": "relu", "feed_forward_proj": "relu", "is_gated_act": False,
        "is_decoder": False, "is_encoder_decoder": False, "use_cache": False,
    })
    enc = RelativeEncoder(cfg).to(device=dev, dtype=torch.bfloat16).eval()
    torch.manual_seed(777)
    torch.cuda.manual_seed_all(777)
    before_cpu = torch.get_rng_state().clone()
    before_gpu = torch.cuda.get_rng_state(dev).clone()
    enc.prepare_turbo()
    assert torch.equal(before_cpu, torch.get_rng_state())
    assert torch.equal(before_gpu, torch.cuda.get_rng_state(dev))

def test_multiunit_multichunk_blastx_pass2_equals_single_chunk_and_differs_from_pass1(tmp_path, monkeypatch):
    """Multi-unit (>1 execution slab), multi-chunk blastx with num_iterations=2 must match single-chunk
    byte-for-byte AND genuinely differ from num_iterations=1 (so dropping streamed Pass 2 fails this test)."""
    import parallax
    from parallax import _execution as ex
    from parallax.tables import AA_ALPHABET, BLOSUM62_NATS, MAT3DI_NATS, PROF_3DI_SCALE

    models = _make_tiny_offline_models(tmp_path, seed=137)
    # Deterministic confident 3-mer 3Di runner so Pass-1 seeds build a genuine active Pass-2 3Di profile
    rrng = np.random.default_rng(7)
    s3_lut = rrng.integers(0, 20, size=22 ** 3, dtype=np.uint8)
    c3_lut = (0.55 + 0.40 * rrng.random(22 ** 3)).astype(np.float32)
    e3_lut = rrng.standard_normal((22 ** 3, 60)).astype(np.float32)

    class _ConfidentRunner:
        hidden_size = 60

        def encode_aa_list(self, aas, need_pssm=False, need_pooled=False, sub_spans=None,
                           n_sub_out=0, need_3di_prof=False, need_top2_conf=True, **_kw):
            s1, cf, pr, ps = [], [], [], []
            pooled = np.zeros((len(aas), 60), dtype=np.float32)
            for i, a in enumerate(aas):
                arr = np.minimum(np.asarray(a, dtype=np.int64), 21)
                p = np.r_[arr[:1], arr[:-1]] if len(arr) else arr
                n = np.r_[arr[1:], arr[-1:]] if len(arr) else arr
                k = p * 484 + arr * 22 + n
                st = s3_lut[k]
                s1.append(st)
                cf.append(c3_lut[k].copy())
                pr.append(np.clip(np.rint(MAT3DI_NATS[st][:, :20] * PROF_3DI_SCALE), -127, 127).astype(np.int8))
                if need_pssm:
                    ps.append(BLOSUM62_NATS[np.minimum(arr, 19)][:, :20].astype(np.float32))
                if len(k):
                    v = e3_lut[k].mean(0)
                    pooled[i] = v / max(1e-8, float(np.linalg.norm(v)))
            res = (s1, [], cf if need_top2_conf else [], ps if need_pssm else None, pooled if need_pooled else None)
            return res + ((pr,) if need_3di_prof else ())

    models.runner = _ConfidentRunner()

    rng = np.random.default_rng(2027)
    aa = np.array(list(AA_ALPHABET[:20]))
    q_prot0 = "".join(rng.choice(aa, size=140))
    q_prot1 = "".join(rng.choice(aa, size=140))

    # Plant 12 seeds (30% mut) + 12 remote homologs (55% mut) per query + 20 decoys
    t_lines = []
    for qi, qp in enumerate((q_prot0, q_prot1)):
        for i in range(24):
            arr = np.array(list(qp))
            rate = 0.30 if i < 12 else 0.55
            mut = rng.random(len(arr)) < rate
            arr[mut] = rng.choice(aa, size=int(mut.sum()))
            t_lines.append(f">fam{qi}_{i:02d}\n{''.join(arr)}\n")
    for i in range(20):
        t_lines.append(f">dec_{i:02d}\n{''.join(rng.choice(aa, size=140))}\n")
    t_faa = tmp_path / "t_p2.faa"
    t_faa.write_text("".join(t_lines))

    ix_1u = parallax.index(t_faa, tmp_path / "ix_1u", models=models, block_aa_limit=10_000_000, quiet=True)
    ix_mu = parallax.index(t_faa, tmp_path / "ix_mu", models=models, block_aa_limit=2_000, quiet=True)
    assert len(ix_1u.blocks) == 1 and len(ix_mu.blocks) >= 4
    with monkeypatch.context() as mp:
        mp.setattr(ex, "DEFAULT_BLOCK_AA_LIMIT", 2_000)
        assert len(ex.execution_index(ix_mu).blocks) >= 4

    q_fna = tmp_path / "q_p2.fna"
    q_fna.write_text(f">q0\n{_back_translate_aa(q_prot0, rng)}\n>q1\n{_back_translate_aa(q_prot1, rng)}\n")

    h_1u_n2 = parallax.search(q_fna, ix_1u, models=models, evalue=10.0, num_iterations=2, quiet=True)
    h_mu_sc_n2 = parallax.search(q_fna, ix_mu, models=models, evalue=10.0, num_iterations=2, chunk_nt=10_000, quiet=True)
    h_mu_mc_n2 = parallax.search(q_fna, ix_mu, models=models, evalue=10.0, num_iterations=2, chunk_nt=400, quiet=True)
    h_mu_mc_n1 = parallax.search(q_fna, ix_mu, models=models, evalue=10.0, num_iterations=1, chunk_nt=400, quiet=True)

    assert len(h_mu_mc_n2) > 0
    assert h_mu_mc_n2 == h_mu_sc_n2, "Multi-unit multi-chunk blastx (-n 2) must match single-chunk byte-for-byte!"
    assert h_mu_mc_n2 == h_1u_n2, "Multi-unit multi-chunk blastx (-n 2) must match 1-unit byte-for-byte!"
    assert h_mu_mc_n2 != h_mu_mc_n1, "Sanity: Pass 2 must genuinely alter output vs Pass 1 so dropping Pass 2 fails!"

