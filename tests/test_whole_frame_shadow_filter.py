"""Unit tests for parameter-free whole-frame non-coding shadow pruning and varlen encoder contracts."""
from __future__ import annotations

import numpy as np

from parallax import engine
from parallax.tables import STOP_IDX, get_codon_table


def test_short_reads_150bp_and_300bp_preserve_all_six_frames():
    """Reads <= 300 bp (<= 100 codons) cannot exceed ln(6 * N_cod) / (-ln(1 - p_stop)) and must keep all 6 frames."""
    rng = np.random.default_rng(11)
    p_s = float(np.sum(get_codon_table(1) == STOP_IDX)) / 64.0
    for n_cod in (30, 50, 100):
        f_coding = np.zeros(n_cod, dtype=np.uint8)
        f_shadows = [rng.choice([1, STOP_IDX], size=n_cod, p=[1.0 - p_s, p_s]).astype(np.uint8) for _ in range(5)]
        mask = engine._active_shadow_frames_6([f_coding] + f_shadows, p_s)
        assert mask == [True] * 6


def test_frameshifted_coding_genes_preserve_all_six_frames_unsplit():
    """Any internal stop codon in the dominant frame indicates a potential frameshift and keeps all 6 frames unsplit."""
    rng = np.random.default_rng(12)
    p_s = float(np.sum(get_codon_table(1) == STOP_IDX)) / 64.0
    for stop_pos in (15, 150, 285):
        f_fs = np.zeros(300, dtype=np.uint8)
        f_fs[stop_pos] = STOP_IDX
        f_others = [rng.choice([2, STOP_IDX], size=300, p=[1.0 - p_s, p_s]).astype(np.uint8) for _ in range(5)]
        mask = engine._active_shadow_frames_6([f_fs] + f_others, p_s)
        assert mask == [True] * 6


def test_intact_coding_gene_prunes_noncoding_shadows_code1_and_code4():
    """Intact coding genes (with optional terminal stop at fa[-1]) prune random non-coding shadow frames."""
    rng = np.random.default_rng(13)
    for gcode in (1, 4):
        p_s = float(np.sum(get_codon_table(gcode) == STOP_IDX)) / 64.0
        n_cod = 360
        f_cds = np.full(n_cod, 4, dtype=np.uint8)
        f_cds[-1] = STOP_IDX  # natural terminal stop codon
        kept_counts = []
        for _ in range(40):
            shadows = [rng.choice([3, STOP_IDX], size=n_cod, p=[1.0 - p_s, p_s]).astype(np.uint8) for _ in range(5)]
            m = engine._active_shadow_frames_6([f_cds] + shadows, p_s)
            assert m[0] is True
            kept_counts.append(sum(m))
        assert float(np.mean(kept_counts)) < 1.35


def test_overlapping_archaeal_gene_preserved_on_long_orf():
    """An overlapping >=155-AA stop-free ORF in another frame exceeds the intrinsic shadow survival bound and is kept."""
    rng = np.random.default_rng(14)
    p_s = float(np.sum(get_codon_table(1) == STOP_IDX)) / 64.0
    f_main = np.zeros(600, dtype=np.uint8)
    f_overlap = np.full(600, STOP_IDX, dtype=np.uint8)
    f_overlap[120:280] = 5  # 160-AA overlapping ORF
    shadows = [rng.choice([2, STOP_IDX], size=600, p=[1.0 - p_s, p_s]).astype(np.uint8) for _ in range(4)]
    f_tail_ov = np.full(600, STOP_IDX, dtype=np.uint8)
    f_tail_ov[440:600] = 6  # 160-AA overlapping ORF at 3-prime tail after last stop
    mask = engine._active_shadow_frames_6([f_main, f_overlap, f_tail_ov] + shadows[:3], p_s)
    assert mask[0] is True and mask[1] is True and mask[2] is True
    assert sum(mask[3:]) == 0


def test_encode_queries_skips_neural_runner_when_joint_disabled():
    """When need_3di_prof=False and need_pooled=False, _encode_queries must make zero calls to runner.encode_aa_list."""
    calls = {"n": 0}

    class _CountingModels:
        class runner:
            hidden_size = 32

            @staticmethod
            def encode_aa_list(*args, **kwargs):
                calls["n"] += 1
                fr_aa = args[0]
                n_sub = int(kwargs.get("n_sub_out", 0))
                s3 = [np.ones(len(a), dtype=np.uint8) for a in fr_aa]
                cf = [np.full(len(a), 0.75, dtype=np.float32) for a in fr_aa]
                prof = [np.ones((len(a), 20), dtype=np.int8) for a in fr_aa]
                sub_p = np.zeros((n_sub, 32), dtype=np.float32)
                return s3, None, cf, None, (None, sub_p, None), prof

    qd_aa = engine._encode_queries([("q1", "ATG" * 300)], _CountingModels(), genetic_code=1, need_3di_prof=False, need_pooled=False)
    assert calls["n"] == 0
    assert int(qd_aa["q_encoded_mask"].sum()) == 0
    assert len(qd_aa["q_aa"]) == 2 * (900 - 2)

    qd_jnt = engine._encode_queries([("q1", "ATG" * 300)], _CountingModels(), genetic_code=1, need_3di_prof=True, need_pooled=True)
    assert calls["n"] == 1
    assert 0 < int(qd_jnt["q_encoded_mask"].sum()) < len(qd_jnt["q_encoded_mask"])

    # 150-bp short read end-to-end through _encode_queries must encode all 6 reading frames (100% mask coverage on valid codons)
    read_150 = "ACTGAA" * 25  # 150 bp: +0 intact (Thr-Glu), +2 has TGA stop every 2 codons
    qd_150 = engine._encode_queries([("q150", read_150)], _CountingModels(), genetic_code=1, need_3di_prof=True, need_pooled=True)
    assert int(qd_150["q_encoded_mask"].sum()) == len(qd_150["q_encoded_mask"])
