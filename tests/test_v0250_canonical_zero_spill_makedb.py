"""Tests for memory-bounded globally canonical zero-spill multi-block `makedb` (v0.25.0)."""
from __future__ import annotations

import gzip
import hashlib
import shutil
import tempfile
from pathlib import Path

import numpy as np

from parallax import _canonical_index as ci, _execution as ex, engine as eng
from parallax.tables import AA_ALPHABET, protein_to_aa_idx


def _make_synthetic_fasta(path: Path, n_seqs: int = 120, seed: int = 202625, gz: bool = False) -> list[tuple[str, str]]:
    rng = np.random.default_rng(seed)
    aa20 = list(AA_ALPHABET[:20])
    recs = []
    lines = []
    for i in range(n_seqs):
        L = int(rng.integers(35, 110))
        seq = "".join(rng.choice(aa20, size=L))
        if i == 5:
            nm = ""
            hdr = ">"
        elif i == 10:
            nm = "dup_id"
            hdr = ">dup_id extra description"
            seq = recs[9][1]
        elif i == 11:
            nm = "dup_id"
            hdr = ">dup_id"
            seq = recs[9][1].lower()
        else:
            nm = f"P{i:04d}"
            hdr = f">{nm} len={L}"
        recs.append((nm or f"seq_{i}", seq))
        eol = "\r\n" if (i % 2 == 1) else "\n"
        lines.append(hdr + eol)
        for pos in range(0, len(seq), 40):
            lines.append(seq[pos : pos + 40] + eol)
    text = "".join(lines)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.write(text)
    else:
        path.write_bytes(text.encode("utf-8"))
    return recs


def test_seekable_and_gzip_radix_match_exact_canonical_order_and_ranges(tmp_path):
    """Both plain 2-pass byte-offset indexer and .gz 256-bucket radix streamer produce
    byte-identical global order & exact `_execution._ranges` block boundaries."""
    fa_plain = tmp_path / "targets.faa"
    fa_gz = tmp_path / "targets.faa.gz"
    fa_shuf = tmp_path / "targets_shuf.faa"
    recs = _make_synthetic_fasta(fa_plain, n_seqs=150, seed=77, gz=False)
    _make_synthetic_fasta(fa_gz, n_seqs=150, seed=77, gz=True)

    rng = np.random.default_rng(999)
    perm = rng.permutation(len(recs))
    recs_named = [(f"Q{i:04d}", s) for i, (_, s) in enumerate(recs)]
    fa_named = tmp_path / "named.faa"
    fa_named.write_text("".join(f">{h}\n{s}\n" for h, s in recs_named))
    fa_shuf.write_text("".join(f">{recs_named[int(k)][0]}\n{recs_named[int(k)][1]}\n" for k in perm))

    limit = 2200
    b_plain = list(ci.iter_canonical_target_blocks(fa_plain, limit, eng.iter_sequences))
    b_gz = list(ci.iter_canonical_target_blocks(fa_gz, limit, eng.iter_sequences))
    assert len(b_plain) >= 4
    assert b_plain == b_gz, "Plain 2-pass and .gz 256-bucket radix blocks diverged!"

    all_ord = [r for _, blk in b_plain for r in blk]
    offs = np.r_[0, np.cumsum([len(s) for _, s in all_ord], dtype=np.int64)]
    expected_counts = [e - s for s, e in ex._ranges(offs, limit)]
    assert [len(blk) for _, blk in b_plain] == expected_counts

    b_named = list(ci.iter_canonical_target_blocks(fa_named, limit, eng.iter_sequences))
    b_shuf = list(ci.iter_canonical_target_blocks(fa_shuf, limit, eng.iter_sequences))
    assert b_named == b_shuf

    fa_huge = tmp_path / "huge.faa"
    fa_huge.write_text(">short\n" + "A" * 50 + "\n>giant\n" + "W" * 500 + "\n>short2\n" + "C" * 50 + "\n")
    b_huge = list(ci.iter_canonical_target_blocks(fa_huge, 100, eng.iter_sequences))
    assert sum(len(blk) for _, blk in b_huge) == 3
    assert any(nm == "giant" and len(sq) == 500 for _, blk in b_huge for nm, sq in blk)


def test_fresh_multiblock_makedb_hits_zero_spill_identity_fast_path_and_resume(tmp_path, monkeypatch):
    """Fresh multi-block engine.index() hits `execution_index(idx) is idx` with ZERO
    `tempfile.TemporaryFile` calls (`0 B` scratch spill), supports `--resume`, and matches
    shuffled and `.gz` inputs bit-for-bit."""
    class _FakeRunner:
        hidden_size = 64
        def encode_aa_list(self, seqs, **_kw):
            s3, ps, cf, po = [], [], [], []
            for sq in seqs:
                aa = protein_to_aa_idx(sq) if isinstance(sq, str) else np.asarray(sq, dtype=np.uint8)
                L = len(aa)
                s3.append((aa % 20).astype(np.uint8))
                ps.append(np.zeros((L, 20), dtype=np.float32))
                cf.append(np.full(L, 0.85, dtype=np.float32))
                vec = np.zeros(64, dtype=np.float32)
                vec[int(hashlib.blake2b(aa.tobytes(), digest_size=1).digest()[0]) % 64] = 1.0
                po.append(vec)
            return s3, s3, cf, ps, np.stack(po, axis=0) if po else np.empty((0, 64), np.float32)

    class _FakeModels:
        device = "cpu"
        model_sha256 = "fake_v0250_model"
        fold_manifold = None
        def __init__(self):
            from parallax.tables import AA_BG_PROBS, BLOSUM62_NATS
            self.runner = _FakeRunner()
            self.aa_bg = np.asarray(AA_BG_PROBS, dtype=np.float32)
            self.rvq_codebooks = np.zeros((4, 16, 20), dtype=np.float32)
            self.rvq_cb = self.rvq_codebooks
            self.b62_nats = np.asarray(BLOSUM62_NATS[:20, :20], dtype=np.float32)
            self.b62_probs = np.exp(self.b62_nats) * self.aa_bg[None, :]

    rng = np.random.default_rng(202609)
    aa20 = list(AA_ALPHABET[:20])
    recs = [(f"T{i:03d}", "".join(rng.choice(aa20, size=int(rng.integers(40, 90))))) for i in range(90)]
    fa_orig = tmp_path / "orig.faa"
    fa_shuf = tmp_path / "shuf.faa"
    fa_gz = tmp_path / "orig.faa.gz"
    fa_orig.write_text("".join(f">{h}\n{s}\n" for h, s in recs))
    perm = rng.permutation(len(recs))
    fa_shuf.write_text("".join(f">{recs[int(k)][0]}\n{recs[int(k)][1]}\n" for k in perm))
    with gzip.open(fa_gz, "wt", encoding="utf-8") as fh:
        fh.write(fa_orig.read_text())

    limit = 1400
    models = _FakeModels()
    idx_orig = eng.index(fa_orig, tmp_path / "db_orig", models=models, block_aa_limit=limit, quiet=True)
    idx_shuf = eng.index(fa_shuf, tmp_path / "db_shuf", models=models, block_aa_limit=limit, quiet=True)
    idx_gz   = eng.index(fa_gz,   tmp_path / "db_gz",   models=models, block_aa_limit=limit, quiet=True)
    assert len(idx_orig.blocks) >= 4
    assert [b.names for b in idx_orig.blocks] == [b.names for b in idx_shuf.blocks] == [b.names for b in idx_gz.blocks]
    for bo, bs, bg in zip(idx_orig.blocks, idx_shuf.blocks, idx_gz.blocks):
        assert np.array_equal(bo.t_aa, bs.t_aa) and np.array_equal(bo.t_aa, bg.t_aa)
        assert np.array_equal(bo.t_3di, bs.t_3di) and np.array_equal(bo.t_3di, bg.t_3di)

    monkeypatch.setattr(ex, "DEFAULT_BLOCK_AA_LIMIT", limit)
    temp_calls = []
    orig_tf = tempfile.TemporaryFile
    def _ban_tf(*a, **kw):
        temp_calls.append((a, kw))
        return orig_tf(*a, **kw)
    monkeypatch.setattr(tempfile, "TemporaryFile", _ban_tf)
    view = ex.execution_index(idx_orig)
    assert view is idx_orig, "Fresh canonical multi-block index failed zero-copy identity fast path!"
    assert not temp_calls, f"Unexpected $TMPDIR spill on canonical multi-block index: {temp_calls}"

    shutil.rmtree(tmp_path / "db_orig/blocks/b0002")
    encoded_blocks = []
    orig_enc = eng._encode_target_block
    def _spy_enc(r_ord, *a, **kw):
        encoded_blocks.append(len(r_ord))
        return orig_enc(r_ord, *a, **kw)
    monkeypatch.setattr(eng, "_encode_target_block", _spy_enc)
    idx_res = eng.index(fa_orig, tmp_path / "db_orig", models=models, block_aa_limit=limit, resume=True, quiet=True)
    assert len(encoded_blocks) == 1, f"Expected --resume to rebuild only missing b0002, rebuilt {len(encoded_blocks)} blocks"
    assert [b.names for b in idx_res.blocks] == [b.names for b in idx_shuf.blocks]


def test_slices_view_supports_dtype_reinterpretation():
    """_Slices.view(np.int16) returns a _Slices of int16 views without copying host buffers."""
    a = np.array([1, 2, 3], dtype=np.uint16)
    b = np.array([4, 5], dtype=np.uint16)
    sl = ex._Slices((a, b))
    v = sl.view(np.int16)
    assert isinstance(v, ex._Slices)
    assert v.dtype == np.dtype(np.int16)
    assert np.array_equal(np.asarray(v), np.array([1, 2, 3, 4, 5], dtype=np.int16))
