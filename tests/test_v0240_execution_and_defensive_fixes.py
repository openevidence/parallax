"""Regression tests for canonical execution-index partitioning defensive hardening & v0.24.0 canonical-execution integration."""
from __future__ import annotations

import errno
import hashlib
import json
import os
from types import SimpleNamespace
import numpy as np

from parallax import _execution as ex
from parallax._topk import BlockTopK
from parallax import engine as eng


def _make_real_db(path, groups):
    path.mkdir(parents=True, exist_ok=True)
    (path / "manifest.json").write_text(json.dumps({"format_version": 2, "n_blocks": len(groups)}))
    np.save(path / "t_emb_mean.npy", np.zeros(4, np.float32))
    for i, group in enumerate(groups):
        d = path / "blocks" / f"b{i:04d}"
        d.mkdir(parents=True, exist_ok=True)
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
        np.save(d / "t_bias.npy", 11 + fp)
        (d / "block_meta.json").write_text(json.dumps({"t_bias_model": eng.T_BIAS_MODEL_ID}))
    return eng.ParallaxIndex(path)


def test_execution_index_is_idempotent_on_multi_unit_slices_view(tmp_path, monkeypatch):
    """Fix 1: execution_index(execution_index(idx)) must be O(1) idempotent without crashing on _Slices."""
    cand = [(f"t{i}", bytes([i % 20]) * 30, i) for i in range(6)]
    cand.sort(key=lambda r: (hashlib.blake2b(r[1], digest_size=8).digest(), len(r[1]), r[0], r[2]))
    idx = _make_real_db(tmp_path / "db_slices", [cand[:3], cand[3:]])
    monkeypatch.setattr(ex, "DEFAULT_BLOCK_AA_LIMIT", 120)
    v1 = ex.execution_index(idx)
    assert v1 is not idx
    assert any(isinstance(b.t_aa, ex._Slices) for b in v1.blocks)
    v2 = ex.execution_index(v1)
    assert v2 is v1


def test_block_topk_handles_empty_block_padded_with_digests():
    """Fix 2: BlockTopK.add must not raise IndexError when an empty block has 0 digests."""
    d0 = (np.array([10, 20], dtype=np.uint64), np.array([1, 2], dtype=np.uint64))
    d_empty = (np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint64))
    tk = BlockTopK(limit=2, digests=[d0, d_empty])
    tk.add(0, np.array([[0, 1]], dtype=np.int32), np.array([[0.9, 0.5]], dtype=np.float32))
    tk.add(1, np.array([[-1, -1]], dtype=np.int32), np.array([[-1e9, -1e9]], dtype=np.float32))
    bi, ti = tk.result()
    assert bi.tolist() == [[0, 0]]
    assert ti.tolist() == [[0, 1]]


def test_materialize_falls_back_when_posix_fallocate_unsupported(monkeypatch):
    """Fix 3: _materialize falls back to file.truncate on EOPNOTSUPP / EINVAL / ENOSYS."""
    def _fail_fallocate(fd, off, sz):
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(os, "posix_fallocate", _fail_fallocate, raising=False)
    arr = ex._materialize((16,), np.float32, lambda dst: dst.__setitem__(slice(None), np.arange(16, dtype=np.float32)), mapped=True)
    assert arr.shape == (16,) and float(arr[15]) == 15.0


def test_seed_store_returns_none_without_cuda_available(monkeypatch):
    """Fix 4: _seed_store checks device type and torch.cuda.is_available before uploading."""
    import torch
    blk = eng.ParallaxBlock.__new__(eng.ParallaxBlock)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert blk._seed_store("cuda") is None
    assert blk._seed_store("cpu") is None


def test_empty_query_fasta_skips_execution_index_scan(tmp_path, monkeypatch):
    """Fix 5: engine.search on an empty query FASTA must never invoke execution_index."""
    called = []
    monkeypatch.setattr(ex, "execution_index", lambda idx: (called.append(True), idx)[1])
    monkeypatch.setattr(ex, "prepare_inputs", lambda *a, **kw: (called.append(True), (a[0], None))[1])
    db = _make_real_db(tmp_path / "db_empty", [[("t0", bytes([1]) * 12, 0)]])
    empty_fa = tmp_path / "empty.fna"
    empty_fa.write_text("")
    out_tsv = tmp_path / "out.tsv"
    dummy_models = SimpleNamespace(device="cpu", runner=None, c_cal=None, fold_manifold=None, cal_evo=None, cal_joint=None)
    hits = eng.search(empty_fa, db, out_tsv=out_tsv, models=dummy_models, quiet=True)
    assert hits == []
    assert not called, "execution_index/prepare_inputs should not be called on empty query FASTA!"


def test_single_query_three_file_blastx_matches_one_file_at_evalue_10(tmp_path):
    """Single-query multi-file regression test: 1-query 3-file blastx at evalue=10 matches 1-file output byte-for-byte."""
    import shutil
    from pathlib import Path
    src_e = Path(eng.__file__).read_text()
    assert "r1_seed_hits=r1_seed_c2[0] if r1_seed_c2 else None, release_runner_after=True" in src_e
    mdir = os.environ.get("PARALLAX_MODEL_DIR")
    if mdir and Path(mdir).is_dir():
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = eng.ParallaxModels(model_dir=mdir, device=dev, quiet=True)
        seqs = [
            ("t0", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALR"),
            ("t1", "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFK"),
            ("t2", "MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRGSEFKKLAAALEHHHHHHMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG"),
            ("t3", "MGLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTALGGILKKKGHHEAEIKPLAQSHATKHKI"),
            ("t4", "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFF"),
            ("t5", "MKKLLFAIPLVVPFYSHSAETVESCLAKPHTENSFTNVWKDDKTLDRYANYEGCLWNATGVVVCTGDETQCYGTWVPIGLAIPENEGGGSEGGGSEGGGS"),
        ]
        tfa = tmp_path / "targets.faa"
        tfa.write_text("".join(f">{h}\n{s}\n" for h, s in seqs))
        db1_p = tmp_path / "db1"
        eng.index(tfa, db1_p, models=m, quiet=True)
        # Repartition real 1-block index into 3 physical files
        db3_p = tmp_path / "db3"; (db3_p / "blocks").mkdir(parents=True)
        mf = json.loads((db1_p / "manifest.json").read_text())
        b0 = db1_p / "blocks/b0000"
        names = [l.strip() for l in (b0 / "names.txt").read_text().splitlines() if l.strip()]
        t_off = np.load(b0 / "t_offsets.npy"); t_aa = np.load(b0 / "t_aa.npy")
        t_3di = np.load(b0 / "t_3di.npy"); t_rvq = np.load(b0 / "t_rvq.npy")
        t_b = np.load(b0 / "t_bias.npy") if (b0 / "t_bias.npy").exists() else None
        t_pq = np.load(b0 / "t_pq.npy") if (b0 / "t_pq.npy").exists() else None
        t_ec = np.load(b0 / "t_emb_c.npy") if (b0 / "t_emb_c.npy").exists() else None
        bmeta = []
        for bi, idxs in enumerate(([0, 1], [2, 3], [4, 5])):
            bd = db3_p / f"blocks/b{bi:04d}"; bd.mkdir(parents=True)
            offs = [0]; aas, d3s, rvs, bss = [], [], [], []
            for i in idxs:
                s0, s1 = int(t_off[i]), int(t_off[i + 1])
                aas.append(t_aa[s0:s1]); d3s.append(t_3di[s0:s1]); rvs.append(t_rvq[s0:s1])
                if t_b is not None: bss.append(t_b[s0:s1])
                offs.append(offs[-1] + (s1 - s0))
            (bd / "names.txt").write_text("\n".join(names[i] for i in idxs) + "\n")
            np.save(bd / "t_offsets.npy", np.array(offs, dtype=np.int64))
            np.save(bd / "t_aa.npy", np.concatenate(aas)); np.save(bd / "t_3di.npy", np.concatenate(d3s))
            np.save(bd / "t_rvq.npy", np.concatenate(rvs))
            if t_b is not None: np.save(bd / "t_bias.npy", np.concatenate(bss))
            if t_pq is not None: np.save(bd / "t_pq.npy", t_pq[idxs])
            if t_ec is not None: np.save(bd / "t_emb_c.npy", t_ec[idxs])
            bmeta.append({"block_id": bi, "dir": f"blocks/b{bi:04d}", "n_targets": len(idxs), "total_aa": offs[-1]})
        for top_fn in ("t_emb_mean.npy", "pq_centroids.npy"):
            if (db1_p / top_fn).exists(): shutil.copyfile(db1_p / top_fn, db3_p / top_fn)
        mf["n_blocks"] = 3; mf["blocks"] = bmeta
        (db3_p / "manifest.json").write_text(json.dumps(mf, indent=2))
        # Reverse-translate t0 into a 1-query DNA FASTA and search both 1-file and 3-file at evalue=10 with multi-unit limit
        cod = {"A":"GCT","C":"TGT","D":"GAT","E":"GAA","F":"TTT","G":"GGT","H":"CAT","I":"ATT","K":"AAA","L":"CTG","M":"ATG","N":"AAT","P":"CCT","Q":"CAA","R":"CGT","S":"TCT","T":"ACT","V":"GTT","W":"TGG","Y":"TAT"}
        qfa = tmp_path / "one_q.fna"
        qfa.write_text(">q0\n" + "".join(cod[ch] for ch in seqs[0][1]) + "\n")
        o1, o3 = tmp_path / "o1.tsv", tmp_path / "o3.tsv"
        orig_lim = ex.DEFAULT_BLOCK_AA_LIMIT
        ex.DEFAULT_BLOCK_AA_LIMIT = 210
        try:
            eng.search(qfa, db1_p, out_tsv=o1, models=m, evalue=10.0, num_iterations=2, return_hits=False, quiet=True)
            eng.search(qfa, db3_p, out_tsv=o3, models=m, evalue=10.0, num_iterations=2, return_hits=False, quiet=True)
        finally:
            ex.DEFAULT_BLOCK_AA_LIMIT = orig_lim
        assert o1.read_bytes() == o3.read_bytes() and len(o1.read_text().splitlines()) >= 1
