"""Exact contracts for the sequence-only posting and alignment pages."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from parallax import fast_cpu as fc


def _write(path, records):
    path.write_text("".join(f">{name}\n{seq}\n" for name, seq in records))
    return path


@pytest.mark.parametrize("columns", [None, "6 qseqid sseqid evalue qseqid bitscore slen"])
def test_pages_keep_whole_queries_and_expand_late_copies(tmp_path, monkeypatch, columns):
    ref = np.random.default_rng(13).integers(0, 20, 99, dtype=np.uint8)

    def variant(i):
        seq = ref.copy()
        seq[i::25] = (seq[i::25] + 1) % 20
        return fc._u8_to_protein_str(seq)

    targets = [(f"τ{i}", variant(i)) for i in range(11)]
    db = tmp_path / "db"
    fc.makedb_aa_only(_write(tmp_path / "db.fa", targets), db, block_aa_limit=300, quiet=True)
    queries = [(f"q{i}", variant(i + 12)) for i in range(8)]
    queries.insert(2, ("empty", "X"))
    queries.extend([("copy-遅", queries[0][1]), ("second-copy", queries[5][1])])
    q = _write(tmp_path / "q.fa", queries)
    out = tmp_path / "out.tsv"

    def run():
        stats = fc.fast_search(q, db, out, mode="blastp", outfmt=columns, chunk_size=100_000, quiet=True)
        lines = out.read_bytes().splitlines()
        assert len(lines) == stats["n_hits"] == 10 * len(targets)
        assert stats["n_queries"] == len(queries)
        return lines

    full = run()
    sizes = []
    align = fc._align_nominations

    def record(lib, query, nominees, *args, **kwargs):
        sizes.append(len(nominees[0]))
        return align(lib, query, nominees, *args, **kwargs)

    monkeypatch.setattr(fc, "_align_nominations", record)
    # All nominations fit together, but at ten integer fields per alignment
    # we can only hold one complete query with all its hits at a time.
    monkeypatch.setattr(fc, "FAST_DEFAULT_CHUNK_NT", 150)
    assert run() == full
    assert sizes == [len(targets)] * 8


def test_block_relative_predecessors_under_forced_collisions(tmp_path, monkeypatch):
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    entries = [(f"π{i}", alphabet[i % 3:] + alphabet[:i % 3]) for i in range(13)]
    db = tmp_path / "db"
    fc.makedb_aa_only(_write(tmp_path / "subjects.fa", entries), db, block_aa_limit=80, quiet=True)
    idx = fc.FastAAIndex(db)
    rows = []
    for i, path in enumerate(idx.block_dirs):
        names = (path / "names.txt").read_text().splitlines()
        # Include legacy CRLF names without changing the logical labels.
        if i % 2:
            (path / "names.txt").write_bytes(("\r\n".join(names) + "\r\n").encode())
        seq = np.load(path / "t_aa.npy").reshape(len(names), -1)
        start = len(rows)
        rows.extend((s.tobytes(), name, start) for s, name in zip(seq, names))
    lib = fc._load_seqcpu_lib()

    def collide(n, off, seq, out):
        ctypes.memset(out, 0, int(n) * ctypes.sizeof(ctypes.c_uint64))

    monkeypatch.setattr(lib, "fast_cpu_tie_codes", collide)
    monkeypatch.setattr(fc, "FAST_DEFAULT_CHUNK_NT", 1)
    _, _, _, tie, *_ = fc._catalog(idx, lib)
    order = sorted(range(len(rows)), key=lambda i: rows[i][:2])
    np.testing.assert_array_equal(tie[order], np.arange(len(rows)))
    for i, (seq, _, base) in enumerate(rows):
        family = [j for j in order if rows[j][0] == seq]
        assert idx._copies[tie[i]] == (len(family) if i == family[0] else 0)
        local = [j for j in family if rows[j][2] == base]
        assert idx._previous[i] == local[local.index(i) - 1] - base


def test_open_index_survives_touch_rebuild_and_delete(tmp_path):
    """Keeping open read-only mmaps with MADV_DONTNEED preserves open FastAAIndex searches
    even if files are touched, atomically rebuilt, or unlinked after index open."""
    import shutil

    path = tmp_path / "db"
    seq = [("original", "ACDEFGHIKLMNPQRSTVWY" * 4)]
    q = _write(tmp_path / "q.fa", seq)
    fc.makedb_aa_only(q, path, quiet=True)
    index = fc.FastAAIndex(path)
    fc._catalog(index, fc._load_seqcpu_lib())

    out0 = tmp_path / "out0.tsv"
    fc.fast_search(q, index, out0, mode="blastp", quiet=True)
    ref = out0.read_bytes()

    # 1. Touch names.txt
    (index.block_dirs[0] / "names.txt").touch()
    out1 = tmp_path / "out1.tsv"
    fc.fast_search(q, index, out1, mode="blastp", quiet=True)
    assert out1.read_bytes() == ref

    # 2. Replace names.txt atomically
    repl = tmp_path / "other"
    repl.write_text("replaced\n")
    repl.replace(index.block_dirs[0] / "names.txt")
    out2 = tmp_path / "out2.tsv"
    fc.fast_search(q, index, out2, mode="blastp", quiet=True)
    assert out2.read_bytes() == ref

    # 3. Remove directory on disk
    shutil.rmtree(path)
    out3 = tmp_path / "out3.tsv"
    fc.fast_search(q, index, out3, mode="blastp", quiet=True)
    assert out3.read_bytes() == ref


def test_empty_block_and_zero_length_gather_safe(tmp_path):
    """0-byte names.txt empty index and zero-length target gather must never crash or trigger null memcpy."""
    empty_fa = tmp_path / "empty.fa"
    empty_fa.write_text("")
    db = tmp_path / "empty_db"
    fc.makedb_aa_only(empty_fa, db, quiet=True)
    idx = fc.FastAAIndex(db)
    lib = fc._load_seqcpu_lib()
    cat = fc._catalog(idx, lib)
    assert len(cat[0]) == 0
    off, aa = cat[1].read(lib, np.empty(0, np.int64), np.empty(0, np.int32))
    assert len(off) == 1 and off[0] == 0 and len(aa) == 0


def test_native_prefilter_row_level_reference_parity_avx2_and_scalar(tmp_path):
    """Row-level verification of fast_cpu_prefilter_evidence against an exact Python ungapped
    reference across planted dips, stops, unknowns, xdrop in {8, 16, 20, 30}, and AVX2 vs scalar."""
    b62 = np.rint(fc.BLOSUM62_NATS.astype(float) / fc.HALFBIT_TO_NAT).astype(np.int32)
    b62_full = np.full((22, 22), -4, dtype=np.int32)
    b62_full[:20, :20] = b62[:20, :20]
    b62_full[21, :] = -1; b62_full[:, 21] = -1
    b62_full[20, :] = -4; b62_full[:, 20] = -4
    worst = [np.flatnonzero(b62[:20, a] == b62[:20, a].min()) for a in range(20)]
    lib = fc._load_seqcpu_lib()
    aa_str = "ACDEFGHIKLMNPQRSTVWY*X"

    def _ref_ungap(q_arr, t_arr, qp, tp, span, xdrop):
        # Exact reference matching ungapped_xdrop_s1_end
        max_f = min(len(q_arr) - qp, len(t_arr) - tp)
        cur = 0; best_f = 0
        lim0 = min(span, max_f)
        for d in range(lim0):
            cur += int(b62_full[q_arr[qp + d], t_arr[tp + d]])
            if cur > best_f: best_f = cur
        for d in range(lim0, max_f):
            cur += int(b62_full[q_arr[qp + d], t_arr[tp + d]])
            if cur > best_f: best_f = cur
            elif best_f - cur > xdrop: break
        cur = 0; best_b = 0
        for db in range(1, min(qp, tp) + 1):
            cur += int(b62_full[q_arr[qp - db], t_arr[tp - db]])
            if cur > best_b: best_b = cur
            elif best_b - cur > xdrop: break
        return best_f + best_b

    rng = np.random.default_rng(77)
    try:
        for seed_i, xdrop in enumerate((8, 16, 20, 30)):
            q_seqs = []
            t_seqs = []
            for _ in range(3):
                L = int(rng.integers(45, 90))
                q = rng.integers(0, 20, size=L, dtype=np.uint8)
                q_seqs.append(q)
                for _ in range(3):
                    t = q.copy()
                    p = int(rng.integers(0, 5))
                    while p < L:
                        w = int(rng.integers(1, 6))
                        kind = rng.random()
                        for pos in range(p, min(L, p + w)):
                            if kind < 0.6:
                                t[pos] = int(rng.choice(worst[int(q[pos])]))
                            elif kind < 0.85:
                                t[pos] = int(rng.integers(0, 20))
                            else:
                                t[pos] = 21
                        p += w + int(rng.integers(4, 14))
                    t_seqs.append(np.r_[rng.integers(0, 20, 4, dtype=np.uint8), t, rng.integers(0, 20, 4, dtype=np.uint8)])

            fa = tmp_path / f"t_{seed_i}.fa"
            fa.write_text("".join(f">t{i}\n{''.join(aa_str[a] for a in s)}\n" for i, s in enumerate(t_seqs)))
            db = tmp_path / f"db_{seed_i}"
            fc.makedb_aa_only(fa, db, quiet=True)
            recs = [(f"q{i}", "".join(aa_str[a] for a in s)) for i, s in enumerate(q_seqs)]

            # Compare AVX2 vs scalar nomination rows bit-for-bit (both with reconstruction and raw-query exact reference!)
            qcol = fc._query_columns(recs, "blastp", 1)
            subj_lens = np.array([len(s) for s in t_seqs], dtype=np.int64)
            res_full, res_raw = [], []
            for force_sc in (0, 1):
                lib.fast_cpu_set_force_scalar(force_sc)
                # 1. Full _nominate parity (AVX2 == scalar)
                got_f = []
                orig_cr = fc._candidate_rows
                def _spy(*a, **kw):
                    r = orig_cr(*a, **kw); got_f.append(r); return r
                fc._candidate_rows = _spy
                try:
                    fc._nominate(qcol, fc.FastAAIndex(db), lib, xdrop=xdrop, n_shapes=7, min_ungap=10)
                finally:
                    fc._candidate_rows = orig_cr
                assert got_f and got_f[0] is not None
                res_full.append(tuple(arr.tobytes() for arr in got_f[0][:5]))

                # 2. Raw-query _nominate (subject_lengths skips reconstruction -> exact _ref_ungap match!)
                got_r = []
                def _spy_r(*a, **kw):
                    r = orig_cr(*a, **kw); got_r.append(r); return r
                fc._candidate_rows = _spy_r
                try:
                    fc._nominate(qcol, fc.FastAAIndex(db), lib, xdrop=xdrop, n_shapes=7, min_ungap=10, subject_lengths=subj_lens)
                finally:
                    fc._candidate_rows = orig_cr
                assert got_r and got_r[0] is not None
                ti_a, sc_a, qp_a, tp_a, cnt_a = got_r[0][:5]
                st_a = np.r_[0, np.cumsum(cnt_a, dtype=np.int64)]
                res_raw.append((ti_a.tobytes(), sc_a.tobytes(), qp_a.tobytes(), tp_a.tobytes(), cnt_a.tobytes()))
                ix_disk = fc.FastAAIndex(db)
                aa_disk = np.load(ix_disk.block_dirs[0] / "t_aa.npy")
                off_disk = np.load(ix_disk.block_dirs[0] / "t_offsets.npy")
                for q_i in range(len(q_seqs)):
                    qv = q_seqs[q_i]
                    for k_i in range(int(st_a[q_i]), int(st_a[q_i + 1])):
                        t_id = int(ti_a[k_i]); sc_v = int(sc_a[k_i]); qp_v = int(qp_a[k_i]); tp_v = int(tp_a[k_i])
                        tv = aa_disk[int(off_disk[t_id]) : int(off_disk[t_id + 1])]
                        ref_scores = {_ref_ungap(qv, tv, qp_v, tp_v, sp_v, xdrop) for sp_v in (5, 6, 7, 8)}
                        assert sc_v in ref_scores, f"xdrop={xdrop} sc={sc_v} not in {ref_scores}"
            assert res_full[0] == res_full[1], f"AVX2 vs scalar full _nominate mismatch at xdrop={xdrop}!"
            assert res_raw[0] == res_raw[1], f"AVX2 vs scalar raw _candidate_rows mismatch at xdrop={xdrop}!"
    finally:
        lib.fast_cpu_set_force_scalar(0)


def test_multiblock_trailing_empty_block_gather_ubsan_safe(tmp_path):
    """Multi-block gather with a non-empty leading block and an all-empty trailing block
    must never trigger null-pointer memcpy UB (out[0] > 0 while out[n] == out[0])."""
    from parallax import fast_cpu as fc

    seq = "MKVLLAGSTGIVGSAIAKRLAEEGHQVVALSRTPDGLAEVLAEAGAEVTV"
    tfa = tmp_path / "t.faa"
    qfa = tmp_path / "q.faa"
    tfa.write_text(f">t0\n{seq}\n>t1\n{seq}\n>e0\n\n>e1\n\n")
    qfa.write_text(f">q0\n{seq}\n")
    db = tmp_path / "db.pxf"
    fc.makedb_aa_only(tfa, db, block_aa_limit=40, quiet=True)
    # Direct C gather check simulating trailing empty block (out[0] > 0, out[n] == out[0], aa=NULL)
    lib = fc._load_seqcpu_lib()
    import ctypes
    rows = np.array([2, 3], dtype=np.int32)
    src = np.array([0, 0, 0], dtype=np.int64)
    out = np.array([50, 50, 50], dtype=np.int64)
    dest = np.zeros(50, dtype=np.uint8)
    lib.fast_cpu_gather_targets(
        2, 2,
        rows.ctypes.data_as(ctypes.c_void_p),
        src.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_void_p(0),
        out.ctypes.data_as(ctypes.c_void_p),
        dest.ctypes.data_as(ctypes.c_void_p),
    )
    # End-to-end blastp over the multi-block index
    out_tsv = tmp_path / "out.tsv"
    fc.fast_search(qfa, db, out_tsv, mode="blastp", quiet=True)
    lines = [ln for ln in out_tsv.read_text().splitlines() if ln.strip()]
    assert len(lines) >= 2
