"""Storage changes cannot change retrieval work, score order or emitted identifiers."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest


def _rows():
    # Duplicate key and name, distinct features. One record is longer than
    # the forced execution unit; the last row has no residues at all.
    return [(name, bytes([aa]) * length, i) for i, (name, aa, length) in enumerate([
        ("e", 0, 7), ("copy", 1, 9), ("d", 2, 11), ("a", 1, 9), ("copy", 1, 9),
        ("c", 3, 6), ("long", 4, 53), ("b", 5, 12), ("end", 6, 0),
    ])]


def _db(path, groups, stored_bias=True):
    from parallax.engine import ParallaxIndex, T_BIAS_MODEL_ID
    path.mkdir()
    (path / "manifest.json").write_text(json.dumps({"format_version": 2, "n_blocks": len(groups)}))
    np.save(path / "t_emb_mean.npy", np.zeros(4, np.float32))
    for i, group in enumerate(groups):
        d = path / "blocks" / f"b{i:04d}"
        d.mkdir(parents=True)
        (d / "names.txt").write_text("".join(f"{n}\n" for n, _, _ in group))
        lens = [len(seq) for _, seq, _ in group]
        offsets = np.r_[np.int64(0), np.cumsum(lens, dtype=np.int64)]
        ids = np.asarray([r for _, _, r in group], np.uint8)
        fp = np.repeat(ids, np.asarray(lens, np.int64))
        np.save(d / "t_offsets.npy", offsets)
        np.save(d / "t_aa.npy", np.frombuffer(b"".join(s for _, s, _ in group), np.uint8))
        np.save(d / "t_3di.npy", fp)
        np.save(d / "t_rvq.npy", 257 * fp.astype(np.uint16))
        np.save(d / "t_pq.npy", np.column_stack([ids, ids + 1]))
        if stored_bias:
            np.save(d / "t_bias.npy", 11 + fp)
            (d / "block_meta.json").write_text(json.dumps({"t_bias_model": T_BIAS_MODEL_ID}))
    return ParallaxIndex(path)


def _ordered(rows):
    return sorted(rows, key=lambda r: (hashlib.blake2b(r[1], digest_size=8).digest(), len(r[1]), r[0], r[2]))


def _features(block):
    return tuple(np.asarray(getattr(block, key)).tobytes()
                 for key in ("t_offsets", "t_aa", "t_3di", "t_bias", "t_rvq", "t_pq"))


@pytest.mark.parametrize("protein", [True, False])
def test_public_search_uses_writer_order_not_physical_top_k(tmp_path, monkeypatch, protein):
    from parallax import engine, modes
    rows = _rows()
    db = _db(tmp_path / "db", [rows[::2], rows[1::2]])
    q = tmp_path / "q.fa"
    q.write_text(">q\nACGTACGTACGT\n")
    runner = SimpleNamespace(encode_aa_list=lambda aa, **kw: (aa, None, None, None, None))
    model = SimpleNamespace(device="cpu", runner=runner, cal_evo=None, cal_joint=None,
                            cal_evo_blastp=None, cal_joint_blastp=None)
    monkeypatch.setattr(engine, "_encode_queries", lambda *a, **kw: dict(
        win_q_idx=np.array([0]), q_names=["q"], q_aa=np.zeros(24, np.uint8)))
    def no_split(*args, **kwargs):
        pytest.fail("Storage files split a single numerical unit")
    monkeypatch.setattr(engine.ParallaxIndex, "get_global_seed_ban_masks", no_split)
    # Observe the inputs to retrieval. No model weights or alignments needed.
    class Retrieved(Exception):
        pass
    def observe(*args, **kwargs):
        b, = [x for x in args if isinstance(x, engine.ParallaxBlock)]
        assert b.names == [r[0] for r in _ordered(rows)]
        np.testing.assert_array_equal(b.t_pq[:, 0], [r[2] for r in _ordered(rows)])
        raise Retrieved
    monkeypatch.setattr(engine, "_search_chunk_against_block", observe)
    monkeypatch.setattr(modes, "_blastp_chunk_against_block", observe)
    with pytest.raises(Retrieved):
        (modes.blastp if protein else engine.search)(
            q, db, models=model, use_joint_channel=False, num_iterations=1, quiet=True)
    assert [b.n_targets for b in db.blocks] == [5, 4]
    assert db.names == [row[0] for row in rows[::2]+rows[1::2]]


def test_shuffled_and_ordered_files_give_the_same_working_sets(tmp_path, monkeypatch):
    from parallax import _execution as ex
    monkeypatch.setattr(ex, "DEFAULT_BLOCK_AA_LIMIT", 32)
    rows = _ordered(_rows())
    split = [[], *[[r] for r in rows], []]
    dbs = [_db(tmp_path / str(i), groups) for i, groups in enumerate(
        ([rows], split, [rows[::2], [], rows[1::2][::-1]]))]
    views = [ex.execution_index(db) for db in dbs]
    assert len(views[0].blocks) > 1
    for db, view in zip(dbs, views):
        assert ex.execution_index(db) is view
        assert view.names == [r[0] for r in rows]
        np.testing.assert_array_equal(view.bg3, views[0].bg3)
        assert [_features(b) for b in view.blocks] == [_features(b) for b in views[0].blocks]
        for b in view.blocks:
            assert b.total_aa <= 32 or b.n_targets == 1
            if b.n_targets < 3:
                continue
            ids = np.array([b.n_targets - 1, 0, 0], dtype=np.int32)
            monkeypatch.setattr(b, "_upload_store", lambda d, cols: cols)
            source = b._target_views()
            chosen, uploaded = ex.selected_arrays(b, "cuda", ids)
            assert chosen is uploaded
            assert not b._gpu_dp
            assert not np.any(np.diff(chosen["t_offsets"])[1:-1])
            for row in ids:
                old = slice(*source["t_offsets"][row:row+2])
                packed = slice(*chosen["t_offsets"][row:row+2])
                for key in ("t_aa", "t_3di", "t_bias", "t_rvq"):
                    np.testing.assert_array_equal(chosen[key][packed], source[key][old])
        db.blocks[0].release_transient()
        assert ex.execution_index(db).names == view.names


def test_single_unit_reassembly_retains_only_reclaimable_residues(tmp_path):
    from parallax import _execution as ex
    rows = _ordered(_rows())
    whole = _db(tmp_path / "whole", [rows])
    split = _db(tmp_path / "split", [rows[:4], rows[4:]])
    shuffled = _db(tmp_path / "reordered", [rows[::-1]])
    for db in (split, shuffled):
        block, = ex.execution_index(db).blocks
        assert _features(block) == _features(whole.blocks[0])
        # Like the unsplit index, the copied columns must be file-backed
        # and read-only, so scoring and encoding need not share live pages.
        for key in ("t_aa", "t_3di", "t_rvq", "t_bias"):
            column = getattr(block, key)
            assert isinstance(column, np.memmap) and column.mode == "r"
            assert not column.flags.writeable


def test_missing_bias_and_background_are_bounded_and_exact(tmp_path, monkeypatch):
    from parallax import _execution as ex, engine
    rows = _rows()
    before = _db(tmp_path / "reference", [rows], False)
    monkeypatch.setattr(ex, "DEFAULT_BLOCK_AA_LIMIT", 32)
    sizes = []
    compute = engine.compute_target_3di_bias_u8
    def observe(offsets, aa, *args):
        sizes.append(len(aa))
        return compute(offsets, aa, *args)
    monkeypatch.setattr(engine, "compute_target_3di_bias_u8", observe)
    after = _db(tmp_path / "fragmented", [rows[:5], rows[5:]], False)
    assert max(sizes) == 53  # longest indivisible record
    np.testing.assert_array_equal(np.concatenate([b.t_bias for b in after.blocks]), before.t_bias)
    np.testing.assert_array_equal(after.bg3, before.bg3)


@pytest.mark.parametrize("use_digest", [True, False])
def test_progressive_ties_match_global_sort(use_digest):
    from parallax._topk import BlockTopK
    rng = np.random.default_rng(912)
    q, k = 13, 9
    widths = [1, 3, 0, 12, 4, 5, 3]
    digs = [tuple(rng.integers(0, 4, n, dtype=np.uint64) for _ in range(2)) for n in widths]
    acc = BlockTopK(k, digests=digs if use_digest else None)
    refs = [[] for _ in range(q)]
    for b, n in enumerate(widths):
        t = rng.integers(-1, n, (q, n), dtype=np.int32)
        s = rng.integers(0, 3, t.shape).astype(np.float32) + rng.random(t.shape).astype(np.float32)*1e-7
        t[0] = -1
        acc.add(b, t, s)
        assert all(a.shape[1] <= k for a in acc.best)
        for i in range(q):
            for j, v in zip(t[i], s[i]):
                if j >= 0:
                    key = (-round(float(v), 6), digs[b][0][j], digs[b][1][j]) if use_digest else (-v, b, j)
                    refs[i].append((key, (b, j)))
    bi, tid = acc.result()
    for i in range(q):
        expected = [p for _, p in sorted(refs[i], key=lambda x: x[0])][:k]
        assert list(zip(bi[i], tid[i])) == expected + [(-1, -1)] * (k - len(expected))


def test_tabular_writer_only_reads_referenced_names(tmp_path):
    from parallax import _host_arrays as h
    if h.lib is None:
        pytest.skip("needs native output writer")
    class Names(list):
        def __iter__(self):
            pytest.fail("writer traversed a whole block's names")
    names = (Names(["a", "b"]), Names([]), Names(["c", "δ"]))
    which = np.array([2, 0, 2, 2], dtype=np.int32)
    rows = np.array([1, 1, 0, 1], dtype=np.int32)
    tb = np.ones((4, 9), dtype=np.int32)
    out = tmp_path / "scores.tsv"
    assert h.write_blastp_def12_tsv_fast(str(out), False, np.zeros_like(rows), which, rows,
                                         tb, np.ones(4), np.ones(4), ["q"], names)
    assert [s.split("\t")[1] for s in out.read_text().splitlines()] == ["δ", "b", "c", "δ"]


@pytest.mark.parametrize("protein", [True, False])
@pytest.mark.parametrize("tight_vram", [False, True])
@pytest.mark.parametrize("repeat_call", [False, True])
def test_warm_index_drops_only_residue_copy_before_encoding(tmp_path, monkeypatch, protein, tight_vram, repeat_call):
    from parallax import engine, modes
    from parallax._execution import execution_index
    db = _db(tmp_path / "db", [_ordered(_rows())])
    if repeat_call:
        db = execution_index(db)
    q = tmp_path / "q.fa"
    q.write_text(">q\nACGTACGTACGT\n")
    blk, = db.blocks
    postings = object()
    dp_handle = {"t_aa": engine.torch.zeros(16, dtype=engine.torch.uint8)}
    blk._gpu_dp = dp_handle
    blk._gpu_dp_dev = 0
    blk._gpu_dp_tried = True
    blk._gpu_csr = postings
    # Stop right at the encoder interface before any hardware operation.
    class Encoding(Exception):
        pass
    def observe(*args, **kwargs):
        if tight_vram:
            assert blk._gpu_dp is None and not blk._gpu_dp_tried
        else:
            assert blk._gpu_dp is dp_handle and blk._gpu_dp_tried
        assert blk._gpu_csr is postings
        raise Encoding
    model = SimpleNamespace(device="cuda", runner=SimpleNamespace(encode_aa_list=observe),
                            cal_evo=None, cal_joint=None, cal_evo_blastp=None,
                            cal_joint_blastp=None)
    monkeypatch.setattr(engine.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(engine.torch.cuda, "mem_get_info", lambda dev=0: ((1 << 30) if tight_vram else (16 << 30), 24 << 30))
    monkeypatch.setattr(engine, "_CUDA_LIB", object())
    monkeypatch.setattr(modes, "_CUDA_LIB", object())
    monkeypatch.setattr(engine, "_encode_queries", observe)
    with pytest.raises(Encoding):
        (modes.blastp if protein else engine.search)(
            q, db, models=model, use_joint_channel=False, num_iterations=1, quiet=True)


def test_tblastx_areas_follow_frame_rows_in_both_directions(tmp_path, monkeypatch):
    from parallax import modes
    q, s = tmp_path / "q.fa", tmp_path / "s.fa"
    orig = {"q1": 48, "q2": 71, "s1": 31, "s2": 144}
    for path, prefix in [(q, "q"), (s, "s")]:
        path.write_text("".join(f">{name}\n{'N' * n}\n" for name, n in orig.items()
                                if name.startswith(prefix)))
    seen = []
    expected = {}
    def make_index(path, folder, **kwargs):
        rows = [(fid, bytes([i]) * len(seq), i)
                for i, (fid, seq) in enumerate(modes.read_sequences(path))]
        db = _db(folder, [rows[1::2], rows[::2]])
        expected[db] = [orig[fid.rsplit("__f", 1)[0]] for fid, *_ in _ordered(rows)]
        return db
    def check(path, db, **kwargs):
        kind, _, _, _, areas, swapped, *_ = kwargs["_nuc_area_override"]
        assert kind == "tblastx" and set(areas) == {0}
        np.testing.assert_array_equal(areas[0], expected[db])
        seen.append(swapped)
        return []
    monkeypatch.setattr(modes, "index", make_index)
    monkeypatch.setattr(modes, "search", check)
    assert not modes.tblastx(q, s, models=SimpleNamespace(), quiet=True)
    assert seen == [False, True]


@pytest.mark.parametrize("mode", ["protein", "translated", "stream"])
def test_boundary_score_uses_current_index_confidence(tmp_path, monkeypatch, mode):
    from collections import defaultdict
    from parallax import _execution as ex, dp, engine, modes
    from parallax.tables import rvq_conf_scale_lut

    # Two numerical units. One returned id per unit forces the global
    # extension test before the first ordinary alignment has run.
    monkeypatch.setattr(ex, "DEFAULT_BLOCK_AA_LIMIT", 8)
    db = _db(tmp_path / "db", [[("a", bytes(8), 1)], [("b", bytes([1]) * 8, 2)]])
    db.t_conf_packed = True
    q = tmp_path / "q.fa"
    q.write_text(">q\nACGTACGTACGT\n" + (">r\nACGTACGTACGT\n" if mode == "stream" else ""))
    def encode(aa, **kw):
        return aa, None, [np.ones(len(x), np.float32) for x in aa], None, None, None
    model = SimpleNamespace(device="cpu", runner=SimpleNamespace(encode_aa_list=encode),
                            c_cal=0.75, rvq_cb=None, cal_evo=None, cal_joint=None,
                            cal_evo_blastp=None, cal_joint_blastp=None)
    def encode_nt(records, *args, **kw):
        assert len(records) == 1
        return dict(q_names=[records[0][0]], q_nt_lens=np.array([12]), s_lens=np.array([12, 12]),
                    s_offsets=np.array([0, 12, 24]), q_aa=np.zeros(24, np.uint8),
                    q_3di=np.zeros(24, np.uint8), q_3di_prof=None, q_conf=np.ones(24, np.float32),
                    q_encoded_mask=np.ones(24, np.uint8), win_q_idx=np.array([0], np.int32),
                    win_q_off=np.array([0], np.int32), win_q_len=np.array([12], np.int32))
    monkeypatch.setattr(engine, "_encode_queries", encode_nt)
    monkeypatch.setattr(engine.ParallaxIndex, "get_global_seed_ban_masks", lambda *a: None)
    monkeypatch.setattr(engine.ParallaxBlock, "get_transient_csr", lambda *a, **k: defaultdict(int))
    class FirstScore(Exception):
        pass
    def check(*args, **kw):
        np.testing.assert_array_equal(dp._ACTIVE_RVQ_CONF_LUT, rvq_conf_scale_lut(model.c_cal, True))
        raise FirstScore
    module = modes if mode == "protein" else engine
    monkeypatch.setattr(module, "SPARSE_TOP_K", 1)
    monkeypatch.setattr(module, "fsw3_dual_score_batch_cpu", check)
    monkeypatch.setattr(module, "prefilter_unified_fast", lambda *a, **k: (
        np.array([[0]], np.int32), np.array([[1.]], np.float32)))
    fn = modes.blastp if mode == "protein" else engine.search
    prior = dp._ACTIVE_RVQ_CONF_LUT.copy()
    try:
        dp.set_rvq_conf_lut(None)
        with pytest.raises(FirstScore):
            fn(q, db, models=model, use_dense_prefilter=False, num_iterations=1,
               max_target_seqs=2, quiet=True, **({"chunk_nt": 12} if mode == "stream" else {}))
    finally:
        dp.set_rvq_conf_lut(prior)


def test_order_failure_leaves_no_partial_index(tmp_path, monkeypatch):
    from parallax import _execution as ex
    ordered = _ordered(_rows())
    db = _db(tmp_path / "db", [ordered[::2], ordered[1::2]])
    columns = []
    original = ex._column
    def fail(blocks, key, *args):
        columns.append(key)
        if key == "t_rvq":
            raise OSError("column write failed")
        return original(blocks, key, *args)
    with monkeypatch.context() as patch:
        patch.setattr(ex, "_column", fail)
        with pytest.raises(OSError, match="column write failed"):
            ex.prepare_inputs(db, True, lambda: 42)
    assert not getattr(db, "_execution", None)
    assert "t_rvq" in columns
    assert all(not getattr(b, "_execution", None) for b in db.blocks)
    value = object()
    view, result = ex.prepare_inputs(db, True, lambda: value)
    assert result is value and view is ex.execution_index(db)
    assert view.names == [r[0] for r in ordered]
    assert [b.n_targets for b in db.blocks] == [5, 4]


def test_release_dp_if_vram_tight_resets_tried_flag_when_dp_is_none():
    """A temporary low-VRAM failure clears _gpu_dp_tried on later calls so GPU upload recovers."""
    from parallax._execution import _release_dp_if_vram_tight

    blk = SimpleNamespace(_gpu_dp=None, _gpu_dp_tried=True)
    _release_dp_if_vram_tight(blk)
    assert blk._gpu_dp_tried is False
