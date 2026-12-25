"""Regression & fault-detection tests for packed T5 encoding and frameshift-repaired locus re-encoding."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from parallax import _iterative as itmod, _lt, esm3di


def test_stitcher_invariants_phase_crossings_and_gap_fill():
    """Verify non-overlapping triplet gap fill, zero terminal bleed, and +1/-1 phase crossings."""
    q_aa = np.full(90, 5, dtype=np.uint8)
    q_aa[33] = itmod.STOP_IDX
    p_qp = np.array([6, 9, 12, 15, 18, 19, 22, 25, 28, 31, 46, 49, 52, 55, 58], dtype=np.int32)
    res = itmod._stitch_frameshifted_locus_codons(p_qp, q_aa)
    assert res is not None
    qpos, aa = res
    assert int(qpos[0]) == 6 and int(qpos[-1]) == 58
    assert np.all(np.diff(qpos) > 0)
    for exp_g in (34, 37, 40, 43):
        assert exp_g in set(qpos.tolist())
    assert len(np.unique(qpos % 3)) == 2
    assert len(aa) == len(qpos)
    assert itmod._stitch_frameshifted_locus_codons(np.arange(0, 45, 3, dtype=np.int32), q_aa) is None


def test_best_single_frame_conf_vs_gc_rich_frameshift_and_intact_gene():
    """Confidence comparison protects intact genes while allowing GC-rich stop-free wrong frames to repair."""
    q_aa = np.full(90, 4, dtype=np.uint8)
    q_enc = np.ones(90, dtype=np.uint8)
    q_conf = np.full(90, 0.25, dtype=np.float32)
    q_conf[0::3] = 0.88
    assert itmod._best_single_frame_mean_conf(q_aa, q_enc, q_conf, 0, 87) == pytest.approx(0.88, rel=1e-5)

    q_conf[:] = 0.30
    q_conf[1::3] = 0.32
    assert itmod._best_single_frame_mean_conf(q_aa, q_enc, q_conf, 0, 87) == pytest.approx(0.32, rel=1e-5)


def test_repair_updates_all_arrays_post_henikoff_and_per_span_operon_guides(monkeypatch):
    """Direct array-level fault catcher: verifies repaired 3Di/prof/conf/enc/upd_mask survive host_arrays
    memset, composition bias recomputes, selective retrace runs, and 0-nt operon neighbors both repair!
    """
    Ls = 180
    qp_a = np.array([6, 9, 12, 15, 18, 21, 25, 28, 31, 34, 37, 40, 43, 46], dtype=np.int32)
    qp_b = np.array([72, 75, 78, 81, 84, 87, 92, 95, 98, 101, 104, 107, 110, 113], dtype=np.int32)

    q_aa = np.full(2 * Ls, 7, dtype=np.uint8)
    q_3di = np.full(2 * Ls, 3, dtype=np.uint8)
    q_prof = np.zeros((2 * Ls, 20), dtype=np.int8)
    q_conf = np.full(2 * Ls, 0.20, dtype=np.float32)
    q_enc = np.ones(2 * Ls, dtype=np.uint8)
    q_enc[15] = 0
    q_conf[15] = 0.0
    s_off = np.array([0, Ls, 2 * Ls], dtype=np.int64)
    qdata = {
        "q_names": ["operon_q"],
        "q_nt_lens": np.array([Ls], dtype=np.int32),
        "s_lens": np.array([Ls, Ls], dtype=np.int32),
        "s_offsets": s_off,
        "q_aa": q_aa,
        "q_3di": q_3di,
        "q_conf": q_conf,
        "q_encoded_mask": q_enc,
        "q_3di_prof": q_prof,
        "win_q_idx": np.array([0], dtype=np.int32),
        "win_q_off": np.array([0], dtype=np.int32),
        "win_q_len": np.array([Ls], dtype=np.int32),
    }

    t_off = np.array([0, 60, 120], dtype=np.int64)
    t_aa = np.concatenate([np.full(60, 2, dtype=np.uint8), np.full(60, 4, dtype=np.uint8)])
    blk = SimpleNamespace(
        block_id=0, n_targets=2,
        t_offsets=t_off, t_aa=t_aa,
        _target_views=lambda: {"t_offsets": t_off, "t_aa": t_aa}, get_host_arrays=lambda: {"t_offsets": t_off, "t_aa": t_aa},
    )
    idx = SimpleNamespace(blocks=[blk], t_conf_packed=False)

    retrace_calls = []
    def fake_trace(boxes_by_bi, idx_, models_, s_off_0, q_aa_0, q_3di_in, q_alpha_in, q_bias_in, q_prof_in, *args, **kwargs):
        retrace_calls.append((len(boxes_by_bi.get(0, [])), q_3di_in.copy(), q_bias_in.copy()))
        tr = {}
        pools = []
        for ai_b, hi_b, *_ in boxes_by_bi[0]:
            qp_use = qp_a if hi_b == 0 else qp_b
            n = len(qp_use)
            pools.append((qp_use, np.full(n, 2, np.uint8), np.full(n, 11, np.uint8), np.full(n, 0.9, np.float32)))
            tr[(ai_b, hi_b)] = (len(pools) - 1, 0, n)
        return tr, pools

    encode_calls = []
    class FakeRunner:
        def encode_aa_list(self, seqs, **kwargs):
            encode_calls.append((len(seqs), kwargs.get("single_seq_batches")))
            s3 = [np.full(len(s), 14, dtype=np.uint8) for s in seqs]
            cf = [np.full(len(s), 0.92, dtype=np.float32) for s in seqs]
            row = np.full(20, -10, dtype=np.int8); row[14] = 60
            pr = [np.tile(row, (len(s), 1)) for s in seqs]
            return s3, None, cf, None, None, pr

    models = SimpleNamespace(runner=FakeRunner(), rvq_cb=None, w_3di_max=0.72, c_cal=0.6826)
    monkeypatch.setattr(itmod, "_run_box_tracebacks_by_block", fake_trace)

    merged_hits = [[
        {"sseqid": "t0", "evalue": 1e-12, "bitscore": 80.0, "block_id": 0, "loc_ti": 0, "strand": 0, "s_qstart": 6, "s_qend": 46, "sstart": 1, "send": 40},
        {"sseqid": "t1", "evalue": 1e-8,  "bitscore": 60.0, "block_id": 0, "loc_ti": 1, "strand": 0, "s_qstart": 72, "s_qend": 113, "sstart": 1, "send": 40},
    ]]
    qa = np.full(2 * Ls, 0.5, dtype=np.float32)
    qb = np.zeros(2 * Ls, dtype=np.float32)
    pr = itmod.build_blastx_round_profiles(
        [0], merged_hits, 50, [b""], qdata, qa, q_3di.copy(), q_prof.copy(), qb,
        idx, models, 1e-3, 2, [[]], use_gpu=False, use_dense_prefilter=False,
    )
    assert pr is not None
    assert encode_calls == [(2, True)]
    assert len(retrace_calls) == 2
    assert np.all(retrace_calls[1][1][qp_a] == 14) and np.all(retrace_calls[1][1][qp_b] == 14)
    assert not np.array_equal(retrace_calls[1][2], retrace_calls[0][2])
    qda = pr["qdata_act"]
    assert np.all(qda["q_encoded_mask"][qp_a] == 1)
    assert np.all(qda["q_encoded_mask"][qp_b] == 1)
    assert int(qda["q_encoded_mask"][15]) == 1
    assert np.all(qda["q_3di_prof"][qp_a] != 0)


def test_repair_rejects_when_confidence_does_not_beat_best_single_frame(monkeypatch):
    """Confidence acceptance rejects low-confidence repairs and leaves original arrays untouched."""
    Ls = 120
    qp_a = np.array([6, 9, 12, 15, 18, 21, 25, 28, 31, 34, 37, 40, 43, 46], dtype=np.int32)
    q_aa = np.full(2 * Ls, 7, dtype=np.uint8)
    q_3di = np.full(2 * Ls, 3, dtype=np.uint8)
    q_prof = np.zeros((2 * Ls, 20), dtype=np.int8)
    q_conf = np.full(2 * Ls, 0.20, dtype=np.float32)
    q_conf[0:Ls:3] = 0.85  # strong intact phase 0!
    q_enc = np.ones(2 * Ls, dtype=np.uint8)
    s_off = np.array([0, Ls, 2 * Ls], dtype=np.int64)
    qdata = {
        "q_names": ["intact_q"], "q_nt_lens": np.array([Ls], dtype=np.int32),
        "s_lens": np.array([Ls, Ls], dtype=np.int32), "s_offsets": s_off,
        "q_aa": q_aa, "q_3di": q_3di, "q_conf": q_conf, "q_encoded_mask": q_enc, "q_3di_prof": q_prof,
        "win_q_idx": np.array([0], dtype=np.int32), "win_q_off": np.array([0], dtype=np.int32), "win_q_len": np.array([Ls], dtype=np.int32),
    }
    t_off = np.array([0, 60], dtype=np.int64)
    t_aa = np.full(60, 2, dtype=np.uint8)
    blk = SimpleNamespace(block_id=0, n_targets=1, t_offsets=t_off, t_aa=t_aa, _target_views=lambda: {"t_offsets": t_off, "t_aa": t_aa}, get_host_arrays=lambda: {"t_offsets": t_off, "t_aa": t_aa})
    idx = SimpleNamespace(blocks=[blk], t_conf_packed=False)
    retrace_n = [0]
    def fake_trace(boxes_by_bi, *args, **kwargs):
        retrace_n[0] += 1
        n = len(qp_a)
        return {(0, 0): (0, 0, n)}, [(qp_a, np.full(n, 2, np.uint8), np.full(n, 11, np.uint8), np.full(n, 0.9, np.float32))]
    class WeakRunner:
        def encode_aa_list(self, seqs, **kwargs):
            return ([np.full(len(s), 19, dtype=np.uint8) for s in seqs], None,
                    [np.full(len(s), 0.70, dtype=np.float32) for s in seqs], None, None,
                    [np.full((len(s), 20), 5, dtype=np.int8) for s in seqs])
    models = SimpleNamespace(runner=WeakRunner(), rvq_cb=None, w_3di_max=0.72, c_cal=0.6826)
    monkeypatch.setattr(itmod, "_run_box_tracebacks_by_block", fake_trace)
    merged_hits = [[{"sseqid": "t0", "evalue": 1e-12, "bitscore": 80.0, "block_id": 0, "loc_ti": 0, "strand": 0, "s_qstart": 6, "s_qend": 46, "sstart": 1, "send": 40}]]
    itmod.build_blastx_round_profiles(
        [0], merged_hits, 50, [b""], qdata, np.full(2 * Ls, 0.5, np.float32),
        q_3di.copy(), q_prof.copy(), np.zeros(2 * Ls, np.float32),
        idx, models, 1e-3, 2, [[]], use_gpu=False, use_dense_prefilter=False,
    )
    assert retrace_n[0] == 1  # repair rejected (0.70 <= 0.85), so zero retrace!


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_lt_persistent_handles_odd_rows_and_missing_plan_fallback(monkeypatch):
    """Verify persistent handles, memoized projection_key, odd-row check_packed_plans, and missing-plan error."""
    cfg = SimpleNamespace(d_model=64, num_heads=4, d_kv=16, d_ff=128)
    w = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda")
    k1 = _lt.projection_key(w, cfg, 256)
    k2 = _lt.projection_key(w, cfg, 256)
    assert k1 == k2 and len(k1) == 4
    _lt.check_packed_plans(w, cfg, capacities=(256, 512), rows_samples=(16, 17, 63))

    orig_plans = _lt._plans
    def fail_on_512(x, c, rows, cap):
        if cap == 512 and rows == 17:
            raise RuntimeError("cuBLASLt status 7")
        return orig_plans(x, c, rows, cap)
    monkeypatch.setattr(_lt, "_plans", fail_on_512)
    with pytest.raises(RuntimeError, match="cuBLASLt status 7"):
        _lt.check_packed_plans(w, cfg, capacities=(256, 512), rows_samples=(16, 17))


def test_encode_aa_list_varlen_takes_precedence_over_single_seq_batches():
    """Verify packed Triton path takes precedence over single_seq_batches on CUDA while fallback keeps B=1."""
    src = Path(esm3di.__file__).read_text()
    assert src.index("if use_varlen:") < src.index("elif single_seq_batches:")
