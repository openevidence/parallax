"""Regression & mathematical contract tests for whole-genome GPU tblastn/tblastx & wave-split invariance."""
from __future__ import annotations

import numpy as np
import pytest


def test_tblastx_area_charges_all_6_subject_frames_and_matches_scalar_d1_d2():
    """Deciding test for Fix 1: tblastx area must charge 2*N_nt residues & 6*N_seqs frames (36 frame-pairs)."""
    from parallax.evalue import (
        compute_swapped_tblastn_areas_batch_numba,
        compute_tblastx_areas_batch_numba,
        pair_edge_corrected_area,
    )

    k0, h = 0.17788, 0.38627
    n_subj_seqs = 20
    n_subj_nt = 200_000
    n_subj_aa_tx = 2.0 * float(n_subj_nt)
    n_subj_fr_tx = 6 * n_subj_seqs
    orig_q_nt = np.array([900, 3000, 12000], dtype=np.int32)
    orig_t_nt = np.array([10000, 200000, 50000], dtype=np.int32)
    pq = np.array([0, 2, 4], dtype=np.int32)
    pt = np.array([0, 1, 2], dtype=np.int32)

    a_d1 = compute_tblastx_areas_batch_numba(pq, pt, orig_q_nt, orig_t_nt, n_subj_aa_tx, n_subj_fr_tx, k0, h, False)
    # In Direction 2, query and subject indices swap: pq indexes orig_t_nt, pt indexes orig_q_nt.
    a_d2 = compute_tblastx_areas_batch_numba(
        np.array([0, 2, 4], dtype=np.int32),
        np.array([0, 1, 2], dtype=np.int32),
        orig_t_nt, orig_q_nt, n_subj_aa_tx, n_subj_fr_tx, k0, h, True,
    )
    for i in range(3):
        ref = pair_edge_corrected_area(
            float(orig_q_nt[i]), float(orig_t_nt[i]) / 3.0, n_subj_aa_tx, n_subj_fr_tx, k0, h, False,
        )
        assert abs(a_d1[i] / ref - 1.0) < 1e-12
        assert abs(a_d2[i] / ref - 1.0) < 1e-12

    # Swapped tblastn exactness
    t_off = np.array([0, 300, 1000, 2500], dtype=np.int64)
    a_tn = compute_swapped_tblastn_areas_batch_numba(
        pq, pt, orig_t_nt, t_off, float(n_subj_nt) * (2.0 / 3.0), 2 * n_subj_seqs, k0, h,
    )
    for i in range(3):
        ql = float(t_off[i + 1] - t_off[i])
        ref_tn = pair_edge_corrected_area(ql, float(orig_t_nt[i]) / 3.0, float(n_subj_nt) * (2.0 / 3.0), 2 * n_subj_seqs, k0, h, True)
        assert abs(a_tn[i] / ref_tn - 1.0) < 1e-12


def test_canonical_tiling_strand_symmetry_and_coordinate_mapping():
    """Deciding test for Fix 2: canonical tiling produces identical tiles on genome vs revcomp(genome)."""
    from parallax.modes import _map_tile_coords_to_orig, _revcomp_dna, _tile_long_nuc_records

    rng = np.random.default_rng(20260422)
    nt = np.array(list("ACGT"))
    seq = "".join(nt[rng.integers(0, 4, size=65_432)])
    rc = _revcomp_dna(seq)

    t_fwd, m_fwd, _ = _tile_long_nuc_records([("chr1", seq)], tile_nt=12_000, stride_nt=9_000)
    t_rev, m_rev, _ = _tile_long_nuc_records([("chr1", rc)],  tile_nt=12_000, stride_nt=9_000)
    assert [s for _, s in t_fwd] == [s for _, s in t_rev]

    # Coordinate round-trip on both strands: a hit at [a, b] on fwd maps to [L+1-a, L+1-b] on rc!
    L = len(seq)
    for (tid_f, _), (tid_r, _) in zip(t_fwd, t_rev):
        _, lf, tl, Lf, rcf = m_fwd[tid_f]
        _, lr, _,  Lr, rcr = m_rev[tid_r]
        assert lf == lr and Lf == Lr == L and rcf != rcr
        for cs, ce in [(100, 999), (tl - 10, 50)]:
            fs, fe = _map_tile_coords_to_orig(cs, ce, lf, L, rcf)
            rs, re = _map_tile_coords_to_orig(cs, ce, lr, L, rcr)
            assert rs == L + 1 - fs and re == L + 1 - fe


def test_dynamic_overlap_and_uncut_copy_dedup_preserves_long_genes_and_paralogs():
    """Deciding test for Fix 3: dynamic overlap covers 1,900-aa genes uncut, and dedup prefers uncut over better-E cut."""
    from parallax.modes import (
        _compute_tile_geometry, _dedup_nonoverlapping_subject_hsps,
        _is_tile_edge_cut, _tile_long_nuc_records,
    )

    tile_nt, stride_nt = _compute_tile_geometry(3 * 1900)
    L_chr = 120_000
    seq = "A" * L_chr
    tiled, tmeta, _ = _tile_long_nuc_records([("chr1", seq)], tile_nt=tile_nt, stride_nt=stride_nt)
    # Every 5,700-nt gene starting anywhere in [0, L_chr - 5700] must lie strictly interior to >= 1 tile!
    for g0 in range(0, L_chr - 5700, 1117):
        g1 = g0 + 5700
        assert any(left <= g0 and g1 <= left + tlen for _, (_, left, tlen, _, _) in tmeta.items())

    # Uncut full-length copy must beat an overlapping tile-edge-cut copy even with slightly worse E-value,
    # while a distinct paralog at another locus is preserved!
    assert _is_tile_edge_cut(1, 3000, left_0b=6000, tile_len_nt=12000, orig_len_nt=120000)
    assert not _is_tile_edge_cut(500, 6200, left_0b=6000, tile_len_nt=12000, orig_len_nt=120000)
    hits = [
        {"qseqid": "q1", "sseqid": "chr1", "qstart": 1, "qend": 1200, "sstart": 10000, "send": 13599, "evalue": 1e-182, "bitscore": 610.0, "_tile_cut": True},
        {"qseqid": "q1", "sseqid": "chr1", "qstart": 1, "qend": 1900, "sstart": 10000, "send": 15699, "evalue": 1e-180, "bitscore": 605.0, "_tile_cut": False},
        {"qseqid": "q1", "sseqid": "chr1", "qstart": 1, "qend": 1900, "sstart": 80000, "send": 85699, "evalue": 1e-175, "bitscore": 590.0, "_tile_cut": False},
    ]
    kept = _dedup_nonoverlapping_subject_hsps(hits, max_keep=10)
    assert len(kept) == 2
    assert kept[0]["send"] == 15699 and not kept[0]["_tile_cut"]
    assert kept[1]["sstart"] == 80000


def test_dense_topk_whitened_wave_split_invariant():
    """Deciding test for v0.21.0 P2 polish: dense_topk_whitened is bitwise identical across arbitrary query splits."""
    import torch
    from test_v0200_fm_barycenter_pillar1 import _make_synthetic_fm_and_block

    fm, blk, rng = _make_synthetic_fm_and_block(n_targets=400, seed=20260422)
    h0 = rng.integers(0, 1 << 62, size=blk.n_targets, dtype=np.uint64)
    h1 = rng.integers(0, 1 << 62, size=blk.n_targets, dtype=np.uint64)
    wq = rng.normal(0.0, 1.0, size=(310, fm.dim)).astype(np.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ti_full, ts_full = fm.dense_topk_whitened(wq, blk, top_k=64, device=dev, return_scores=True, blk_digs=(h0, h1))
    # Split at arbitrary non-256 boundaries (e.g. 17, 133, 160) — must match full call bit-for-bit!
    parts_i, parts_s = [], []
    for a, b in [(0, 17), (17, 150), (150, 310)]:
        pi, ps = fm.dense_topk_whitened(wq[a:b], blk, top_k=64, device=dev, return_scores=True, blk_digs=(h0, h1))
        parts_i.append(pi); parts_s.append(ps)
    assert np.array_equal(ti_full, np.vstack(parts_i))
    assert np.array_equal(ts_full, np.vstack(parts_s))


def test_dense_topk_windows_per_target_query_subset_and_block_invariant():
    """Deciding test for Fix 5: transposed dense retrieval is 100% invariant to other targets & block splits."""
    import types
    import torch
    from parallax.engine import ParallaxBlock

    rng = np.random.default_rng(20260423)
    M, K, ds = 16, 256, 16
    D = M * ds
    N, W = 90, 45
    cb = rng.normal(0.0, 0.25, size=(M, K, ds)).astype(np.float32)
    tpq = rng.integers(0, K, size=(N, M), dtype=np.uint8)
    wp = rng.normal(0.0, 1.0, size=(W, 3, D)).astype(np.float32)
    mu = rng.normal(0.0, 0.05, size=(D,)).astype(np.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def _mk(sub_tpq):
        b = object.__new__(ParallaxBlock)
        b.n_targets = len(sub_tpq); b.t_pq = sub_tpq; b.pq_centroids = cb; b.t_emb_mean = mu
        return b

    w_all, t_all = _mk(tpq).dense_topk_windows_per_target(wp, 12, device=dev)
    sub = np.array([3, 17, 42, 71, 88], dtype=np.int64)
    w_sub, t_sub = _mk(tpq[sub]).dense_topk_windows_per_target(wp, 12, device=dev)
    for loc_i, orig_i in enumerate(sub.tolist()):
        assert w_all[t_all == orig_i].tolist() == w_sub[t_sub == loc_i].tolist()


def test_tblastn_and_tblastx_positional_model_dir_is_fourth_arg():
    import inspect
    from parallax import modes as md
    assert list(inspect.signature(md.tblastn).parameters)[:4] == ["query_protein_fasta", "subject_nuc_fasta", "out_tsv", "model_dir"]
    assert list(inspect.signature(md.tblastx).parameters)[:4] == ["query_nuc_fasta", "subject_nuc_fasta", "out_tsv", "model_dir"]


def test_dedup_strong_cut_hit_never_displaced_by_weak_uncut_hit():
    from parallax import modes as md
    hits = [
        {"qseqid": "q1", "sseqid": "chr1", "qstart": 1, "qend": 500, "sstart": 100, "send": 1600, "evalue": 1e-250, "bitscore": 900.0, "_tile_cut": True},
        {"qseqid": "q1", "sseqid": "chr1", "qstart": 1, "qend": 500, "sstart": 120, "send": 1580, "evalue": 5.0, "bitscore": 25.0, "_tile_cut": False},
    ]
    kept = md._dedup_nonoverlapping_subject_hsps(hits, max_keep=None)
    assert len(kept) == 1 and kept[0]["evalue"] == 1e-250


def test_swapped_target_frontier_counts_distinct_chromosomes_not_tiles():
    from parallax import _compact
    fpt = np.zeros(12, dtype=np.int32)
    rec = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4], dtype=np.int32)
    assert _compact.target_frontier(fpt, rec, 5, shift=0) is None
    wanted, _ = _compact.target_frontier(fpt, rec, 3, shift=0)
    assert set(rec[wanted].tolist()) == {0, 1, 2} and int(np.sum(rec[wanted] == 0)) == 8


def test_blocker2_strong_cut_beats_weak_uncut_while_full_uncut_replaces_cut():
    """Verify zero-constant bitscore*span dominance: uncut full gene replaces slightly higher-scoring cut fragment,
    while a strong cut hit (E=1e-250) is never displaced by a weak uncut hit (E=5.0)."""
    from parallax.modes import _dedup_nonoverlapping_subject_hsps

    # Case A: uncut (1..1900, 605 bits) replaces overlapping cut (1..1200, 610 bits) since 605*1900 > 610*1200!
    hits_a = [
        {"qseqid": "q1", "sseqid": "chr1", "qstart": 1, "qend": 1200, "sstart": 10000, "send": 13599, "evalue": 1e-182, "bitscore": 610.0, "_tile_cut": True},
        {"qseqid": "q1", "sseqid": "chr1", "qstart": 1, "qend": 1900, "sstart": 10000, "send": 15699, "evalue": 1e-180, "bitscore": 605.0, "_tile_cut": False},
    ]
    kept_a = _dedup_nonoverlapping_subject_hsps(hits_a)
    assert len(kept_a) == 1 and kept_a[0]["qend"] == 1900 and not kept_a[0]["_tile_cut"]

    # Case B: strong cut (1..1200, E=1e-250, 800 bits) is NOT displaced by weak uncut (1..1900, E=5.0, 35 bits)!
    hits_b = [
        {"qseqid": "q1", "sseqid": "chr1", "qstart": 1, "qend": 1200, "sstart": 10000, "send": 13599, "evalue": 1e-250, "bitscore": 800.0, "_tile_cut": True},
        {"qseqid": "q1", "sseqid": "chr1", "qstart": 1, "qend": 1900, "sstart": 10000, "send": 15699, "evalue": 5.0,    "bitscore": 35.0,  "_tile_cut": False},
    ]
    kept_b = _dedup_nonoverlapping_subject_hsps(hits_b)
    assert len(kept_b) == 1 and kept_b[0]["qend"] == 1200 and kept_b[0]["bitscore"] == 800.0


def test_tblastx_engine_preserves_s_tile_to_rec_across_single_and_stream_paths(tmp_path, monkeypatch):
    """Real runtime test: engine.search preserves s_tile_to_rec (8th tuple item) in BOTH
    single-chunk (_prep_chunk) and multi-block multi-chunk streamed (_load_chunk_npz) paths."""
    from types import SimpleNamespace
    from parallax import engine as eng
    from parallax.evalue import EValueCalibrator
    from parallax.tables import AA_BG_PROBS, BLOSUM62_NATS

    fa = tmp_path / "q.fna"
    fa.write_text(">st0\n" + "ATG" * 20 + "\n>st1\n" + "ATG" * 20 + "\n")

    class _FakeRunner:
        hidden_size = 16
        def encode_aa_list(self, seqs, **kw):
            s3 = [np.zeros(len(s), dtype=np.uint8) for s in seqs]
            cf = [np.full(len(s), 0.9, dtype=np.float32) for s in seqs]
            po = None
            pr = [np.zeros((len(s), 20), dtype=np.int8) for s in seqs]
            return (s3, s3, cf, None, po, pr) if kw.get("need_3di_prof") else (s3, s3, cf, None, po)

    cal = EValueCalibrator(lam0=0.3, K0=0.05)
    models = SimpleNamespace(
        device="cpu", runner=_FakeRunner(), model_sha256="m", fold_manifold=None,
        rvq_cb=np.zeros((4, 16, 20), dtype=np.float32),
        aa_bg=np.asarray(AA_BG_PROBS, dtype=np.float32),
        b62_probs=np.exp(BLOSUM62_NATS[:20, :20]).astype(np.float32) * np.asarray(AA_BG_PROBS, dtype=np.float32)[None, :],
        w_3di_max=1.0, c_cal=0.6826, m_eff_blastx=2.0, m_eff_blastp=2.0,
        cal_evo=cal, cal_joint=cal, cal_evo_blastp=cal, cal_joint_blastp=cal,
    )

    def _mk_blk(bi):
        t_off = np.array([0, 20], dtype=np.int64)
        t_aa = np.zeros(20, dtype=np.uint8)
        t_3di = np.zeros(20, dtype=np.uint8)
        t_rvq = np.zeros(20, dtype=np.uint16)
        t_b = np.zeros(20, dtype=np.uint8)
        views = {"t_offsets": t_off, "t_aa": t_aa, "t_3di": t_3di, "t_rvq": t_rvq, "t_bias": t_b}
        return SimpleNamespace(
            block_id=bi, n_targets=1, total_aa=20, names=[f"t{bi}"],
            t_offsets=t_off, t_aa=t_aa, t_3di=t_3di, t_rvq=t_rvq, t_bias=t_b,
            t_pq=None, pq_centroids=None, t_emb_c=None, is_legacy_v1=False,
            _target_views=lambda v=views: v, get_host_arrays=lambda v=views: v,
            get_gpu_dp=lambda dev: None, get_gpu_csr=lambda *a, **k: None,
            get_transient_csr=lambda *a, **k: {"w_m11": 6, "n_m11_keys": 1, "w_3di": 5, "n_3di_keys": 1, "max_df": 100, **{f"{nm}_{s}": None for nm in ("m6", "m6s", "m6a", "m6b", "d5", "d5s") for s in ("ind", "t", "p")}},
            release_transient=lambda: None,
        )

    def _mk_idx(n_blks):
        blks = [_mk_blk(i) for i in range(n_blks)]
        ix = object.__new__(eng.ParallaxIndex)
        ix.blocks = blks; ix.n_targets = n_blks; ix.total_aa = 20 * n_blks
        ix.t_conf_packed = False; ix.t_emb_mean = np.zeros(16, dtype=np.float32)
        ix.pq_centroids = None; ix.bg3_counts = np.ones(20, dtype=np.int64)
        ix.model_sha256 = "m"; ix.format_version = 1; ix.is_legacy_v1 = False
        ix.scoring_version = eng.SCORING_VERSION; ix.n_blocks = n_blks
        ix.get_global_seed_ban_masks = lambda dev=None: None
        return ix

    seen_single, seen_stream = [], []
    active_mode = ["single"]
    def _spy_sbu(qdata, *a, **kw):
        ov = qdata.get("_nuc_area_override")
        (seen_single if active_mode[0] == "single" else seen_stream).append(ov)
        return None

    monkeypatch.setattr(eng, "_search_chunk_against_block", _spy_sbu)
    monkeypatch.setattr(eng, "prefilter_unified_fast", lambda *a, **kw: (np.zeros((len(a[0]), 1), dtype=np.int32), np.ones((len(a[0]), 1), dtype=np.float32)))

    t2r = {"st0": 0, "st1": 1}
    ov_in = ("tblastx", 1000.0, 4, {"st0": 60, "st1": 60}, {0: np.array([60], dtype=np.int32), 1: np.array([60], dtype=np.int32)}, True, 3, t2r)

    # Path 1: single-chunk (engine.py _prep_chunk)
    active_mode[0] = "single"
    eng.search(fa, _mk_idx(1), models=models, evalue=10.0, max_target_seqs=3, num_iterations=1, chunk_nt=10_000, use_dense_prefilter=False, quiet=True, _nuc_area_override=ov_in)
    assert seen_single, "Single-chunk _search_chunk_against_block was not invoked"
    for ov in seen_single:
        assert ov is not None and len(ov) == 8 and ov[7] == t2r, f"Single-chunk path dropped s_tile_to_rec: {ov}"

    # Path 2: multi-block + multi-chunk streamed (engine.py _load_chunk_npz)
    active_mode[0] = "stream"
    eng.search(fa, _mk_idx(2), models=models, evalue=10.0, max_target_seqs=3, num_iterations=1, chunk_nt=60, use_dense_prefilter=False, quiet=True, _nuc_area_override=ov_in)
    assert seen_stream, "Multi-block streamed _search_chunk_against_block was not invoked"
    for ov in seen_stream:
        assert ov is not None and len(ov) == 8 and ov[7] == t2r, f"Multi-chunk streamed path dropped s_tile_to_rec: {ov}"


def test_tblastx_dedup_uncut_replaces_cut_and_keeps_strong_cut(tmp_path, monkeypatch):
    """Real runtime test: modes.tblastx dedup replaces an overlapping edge-cut hit with a
    full-length uncut hit when bitscore*span dominates, while preserving strong cut hits."""
    from types import SimpleNamespace
    from parallax import modes as md

    q_fa = tmp_path / "q.fna"
    s_fa = tmp_path / "s.fna"
    # 24 kb subject produces 2 overlapping 18 kb tiles: __pxt0_0 [0..18000] and __pxt0_1 [12000..24000]!
    q_fa.write_text(">q_full\n" + "ATG" * 2000 + "\n>q_strong\n" + "ATG" * 2000 + "\n")
    s_fa.write_text(">chr1\n" + "ATG" * 8000 + "\n")

    def _fake_index(fasta_p, out_dir, **kw):
        recs = md.read_sequences(fasta_p)
        return SimpleNamespace(format_version=1, n_targets=len(recs), total_aa=sum(len(s) for _, s in recs), blocks=[SimpleNamespace(block_id=0, names=[nm for nm, _ in recs])])

    call_idx = [0]
    def _fake_search(qf, idx, **kw):
        ci = call_idx[0]; call_idx[0] += 1
        if ci == 0:
            q_tiles = [nm for nm, _ in md.read_sequences(qf)]
            q_full_t, q_strong_t = q_tiles[0], q_tiles[1]
            s_fids = idx.blocks[0].names
            t0_f = next(f for f in s_fids if f.startswith("__pxt0_0__f0_0"))
            t1_f = next(f for f in s_fids if f.startswith("__pxt0_1__f0_0"))
            # On tile 0 (0..18000 nt), aa 4801..6000 maps to tile nt 14401..18000 (edge cut!).
            # On tile 1 (12000..24000 nt), aa 801..2700 maps to tile nt 2401..8100 -> orig 14401..20100 (uncut!).
            return [
                f"{q_full_t}\t{t0_f}\t95.0\t1200\t10\t0\t1\t3600\t4801\t6000\t1e-182\t610.0",
                f"{q_full_t}\t{t1_f}\t95.0\t1900\t15\t0\t1\t5700\t801\t2700\t1e-180\t605.0",
                f"{q_strong_t}\t{t0_f}\t99.0\t1200\t0\t0\t1\t3600\t4801\t6000\t1e-250\t800.0",
                f"{q_strong_t}\t{t1_f}\t40.0\t1900\t400\t5\t1\t5700\t801\t2700\t5.0\t35.0",
            ]
        return []

    monkeypatch.setattr(md, "index", _fake_index)
    monkeypatch.setattr(md, "search", _fake_search)

    out_tsv = tmp_path / "tx_dedup.tsv"
    fake_models = SimpleNamespace(device="cpu", runner=None, model_sha256="m")
    lines = md.tblastx(q_fa, s_fa, out_tsv=out_tsv, models=fake_models, evalue=10.0, max_target_seqs=5, quiet=True)
    by_q = {}
    for ln in lines:
        c = ln.split("\t")
        by_q.setdefault(c[0], []).append((int(c[6]), int(c[7]), float(c[10]), float(c[11])))

    assert len(by_q["q_full"]) == 1, f"Expected single deduped row for q_full, got {by_q['q_full']}"
    assert by_q["q_full"][0][1] == 5700 and by_q["q_full"][0][3] == 605.0, f"tblastx failed to replace cut fragment with uncut full hit: {by_q['q_full']}"

    assert len(by_q["q_strong"]) == 1, f"Expected single deduped row for q_strong, got {by_q['q_strong']}"
    assert by_q["q_strong"][0][1] == 3600 and by_q["q_strong"][0][3] == 800.0, f"tblastx displaced strong cut hit with weak uncut hit: {by_q['q_strong']}"
