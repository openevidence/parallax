"""Rebuilding a changed canonical block must be equivalent to indexing it afresh."""
from __future__ import annotations

from collections import Counter
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from parallax import engine, quantize
from parallax.tables import AA_BG_PROBS, protein_to_aa_idx


class _Encoder:
    hidden_size = 64

    def __init__(self):
        self.seen = []

    def encode_aa_list(self, seqs, **kwargs):
        out = np.zeros((len(seqs), self.hidden_size), dtype=np.float32)
        codes, conf, post = [], [], []
        for i, seq in enumerate(seqs):
            self.seen.append(seq.tobytes())
            codes.append((seq % 20).astype(np.uint8))
            conf.append(np.full(len(seq), 0.75, np.float32))
            post.append(np.tile(np.arange(20, dtype=np.float32), (len(seq), 1)))
            out[i, int(seq.sum()) % self.hidden_size] = 1
        return codes, codes, conf, post, out


def _model():
    runner = _Encoder()
    rng = np.random.default_rng(116)
    d = runner.hidden_size
    m = quantize.pq_m_for_dim(d)
    fm = SimpleNamespace(mu_raw_np=np.zeros(d, np.float32),
                         pq_centroids_univ=rng.normal(size=(m, 256, d//m)).astype(np.float32))
    return SimpleNamespace(device="cpu", model_sha256="reference", runner=runner,
                           hidden_size=d, fold_manifold=fm, aa_bg=AA_BG_PROBS.astype(np.float32),
                           b62_probs=np.broadcast_to(AA_BG_PROBS, (20, 20)).astype(np.float32),
                           rvq_cb=rng.normal(size=(4, 16, 20)).astype(np.float32))


def _build(root, rows, models, **kwargs):
    path = root.with_suffix(".faa")
    path.write_text("".join(f">{n}\n{s}\n" for n, s in rows))
    idx = engine.index(path, root, models=models, quiet=True, **kwargs)
    found = Counter()
    for block in idx.blocks:
        for name, a, b in zip(block.names, block.t_offsets, block.t_offsets[1:]):
            found[name, block.t_aa[a:b].tobytes()] += 1
    expected = Counter((name, protein_to_aa_idx(seq).tobytes()) for name, seq in rows)
    assert found == expected
    return {p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("problem", ["record-boundary", "short-global", "short-manifest", "dtype"])
def test_resume_repairs_stale_state(tmp_path, problem):
    models = _model()
    old = [("entry:A", "GHIKLMNPQ")]
    new = [("entry", "A:GHIKLMNPQ")] if problem == "record-boundary" else old
    root = tmp_path / "old"
    _build(root, old, models)
    if problem == "short-global":
        (root / "t_emb_mean.npy").write_bytes(b"bad")
    elif problem == "short-manifest":
        (root / "manifest.json").write_bytes(b"{")
    elif problem == "dtype":
        book = root / "pq_centroids.npy"
        np.save(book, np.load(book).astype(np.float64))
    want = _build(tmp_path / "fresh", new, models)
    assert _build(root, new, models, resume=True) == want


@pytest.mark.parametrize("change", ["one-record", "partial-product", "damaged", "environment", "legacy"])
def test_only_proven_records_are_reused(tmp_path, change, monkeypatch):
    from parallax import _index_reuse as reuse
    # Exercise the reuse join without requiring a GPU. The engine handles all payloads,
    # exact-byte comparisons, offsets, quantizers and file writes.
    models = _model()
    root = tmp_path / "cached"
    old = [("dup", "ACD"), ("dup", "ACD"), ("abc", "QPII"), ("empty", "")]
    new = old[:2] + [("new", "AAHI" if change != "partial-product" else "AAHII"), old[-1]]
    real_encode = engine._encode_target_block

    def encode(recs, current_model, chunk, _already_sorted, _reuse, **kwargs):
        if _reuse is None and (root / "blocks/b0000/.done").is_file():
            raise AssertionError("marker must be cleared during recomputation")
        return real_encode(recs, current_model, chunk, _already_sorted, _reuse, **kwargs)

    _build(root, old, models)
    folder = root / "blocks/b0000"
    write = folder / ".done"
    if change == "legacy":
        write.write_text("ok\n")
    if change == "environment":
        models.model_sha256 = "replacement"
    if change == "damaged":
        payload = folder / "t_rvq.npy"
        val = np.load(payload)
        val[0] ^= np.uint16(1)
        np.save(payload, val)
    want = _build(tmp_path / "fresh", new, models)
    # The reference model is explicitly caller-owned. Exercise the same join
    # as the packed runner via the existing metadata reader, on CPU.
    read_previous = reuse.resume_block

    def read(folder, key, *args, lend):
        assert key is not None and not lend
        return read_previous(folder, key, *args, lend=True)

    monkeypatch.setattr(reuse, "resume_block", read)
    monkeypatch.setattr(engine, "_encode_target_block", encode)
    models.runner.seen.clear()
    assert _build(root, new, models, resume=True) == want
    if change == "one-record":
        assert models.runner.seen == [protein_to_aa_idx("AAHI").tobytes()]
    elif change == "partial-product":
        # A changed matrix height does not invalidate unchanged sequences.
        assert models.runner.seen == [protein_to_aa_idx("AAHII").tobytes()]
    else:
        assert len(models.runner.seen) == len(new)


@pytest.mark.parametrize("change", ["first-block", "center", "codebook", "missing-payload"])
def test_resume_repairs_dependent_blocks(tmp_path, change):
    models = _model()
    rows = [(str(i), x * 3) for i, x in enumerate("ACDEFGHIKLMNPQRSTVWY")]
    rows.sort(key=lambda r: hashlib.blake2b(protein_to_aa_idx(r[1]).tobytes(), digest_size=8).digest())
    old, current = rows[:4], rows[:4]
    options = dict(block_aa_limit=4)
    if change == "first-block":
        models.fold_manifold = None
        current = old[1:]
    root = tmp_path / "existing"
    _build(root, old, models, **options)
    if change == "center":
        options["emb_center_mean"] = np.linspace(-1, 1, models.hidden_size, dtype=np.float32)
    elif change == "codebook":
        models.fold_manifold.pq_centroids_univ *= -1
    elif change == "missing-payload":
        (root / "blocks/b0002/t_3di.npy").unlink()
    want = _build(tmp_path / "fresh", current, models, **options)
    assert _build(root, current, models, resume=True, **options) == want


@pytest.mark.parametrize("change", ["interrupted-center", "replacement-residual", "changed-learned"])
def test_resume_repairs_incompatible_block_generation(tmp_path, monkeypatch, change):
    models = _model()
    if change == "changed-learned":
        models.fold_manifold = None
    rows = [(str(i), x * 3) for i, x in enumerate("ACDEFGHI")]
    root = tmp_path / "existing"
    options = dict(block_aa_limit=6)
    _build(root, rows, models, **options)
    if change == "changed-learned":
        mu = root / "t_emb_mean.npy"
        np.save(mu, np.load(mu) + np.float32(0.25))
    elif change == "replacement-residual":
        models.rvq_cb = models.rvq_cb[:, ::-1].copy()
    else:
        options["emb_center_mean"] = np.linspace(-1, 1, models.hidden_size, dtype=np.float32)
        calls = 0
        encode = engine._encode_target_block

        def interrupt(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise InterruptedError()
            return encode(*args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(engine, "_encode_target_block", interrupt)
            with pytest.raises(InterruptedError):
                _build(root, rows, models, **options)
        assert calls == 2
    want = _build(tmp_path / "fresh", rows, models, **options)
    assert _build(root, rows, models, resume=True, **options) == want


@pytest.mark.parametrize("damage", [False, True])
def test_only_unchanged_sequences_migrate(tmp_path, monkeypatch, damage):
    from parallax import _index_reuse as reuse
    models = _model()
    root = tmp_path / "existing"
    before = [("a", "GAPTA"), ("b", "ED"), ("c", "IPWK")]
    after = [("a", "GAPTA"), ("moved", "ED"), ("c", "IPWL"), ("new", "FSWGE")]
    _build(root, before, models)
    b = root / "blocks/b0000"
    if damage:
        path = b / ".done"
        path.write_text(path.read_text().rstrip() + ":ff\n")
    read = reuse.resume_block
    monkeypatch.setattr(reuse, "resume_block",
                        lambda *a, **kw: read(*a, lend=True))
    want = _build(tmp_path / "fresh", after, models)
    models.runner.seen.clear()
    assert _build(root, after, models, resume=True) == want
    expect = [protein_to_aa_idx(s).tobytes() for _, s in after if damage or s not in ("ED", "GAPTA")]
    assert Counter(models.runner.seen) == Counter(expect)


def test_compact_transfer_matches_fresh_products(tmp_path, monkeypatch):
    import torch
    if not torch.cuda.is_available() or torch.backends.cuda.matmul.allow_tf32:
        pytest.skip("Requires full-precision GPU reductions")
    pytest.importorskip("triton")
    from parallax import _index_reuse as reuse
    model = _model()
    model.device = "cuda"
    # Only exercise the packed transfer with the known row-local encoder above.
    monkeypatch.setattr(reuse, "recipe", lambda *a, **kw: (b"known-row-encoder", True))
    a = [(str(i), "QWY" + aa) for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")]
    a += [("empty", ""), ("empty", "")]
    b = a[1:] + [("update", "TPS"), ("copy", a[3][1])]
    root = tmp_path / "old"
    _build(root, a, model, encode_chunk=7)
    want = _build(tmp_path / "fresh", b, model, encode_chunk=7)
    model.runner.seen.clear()
    assert _build(root, b, model, encode_chunk=7, resume=True) == want
    assert model.runner.seen == [protein_to_aa_idx("TPS").tobytes()]



def test_recipe_handles_fp32_precision_api_runtime_error_and_tf32_env_guards(monkeypatch, tmp_path):
    """P1-1 & P1-3 regression: recipe() survives PyTorch fp32_precision/allow_tf32 RuntimeError and
    disables strict borrowing when NVIDIA_TF32_OVERRIDE or TORCH_ALLOW_TF32_CUBLAS_OVERRIDE is truthy."""
    import torch
    from parallax import _index_reuse as ir

    class _FakeRunner:
        active_encoder_path = "pytorch"

    class _FakeModels:
        runner = _FakeRunner()
        _checkpoint_sha256 = None
        model_sha256 = "abc123"
        device = "cpu"
        model_dir = tmp_path
        aa_bg = np.ones(20, dtype=np.float32)
        b62_probs = np.ones((20, 20), dtype=np.float32)
        rvq_cb = np.ones((4, 16, 20), dtype=np.float32)

    with monkeypatch.context() as m:
        m.setattr(torch, "get_float32_matmul_precision", lambda: (_ for _ in ()).throw(RuntimeError("mixed API")))
        key, borrow = ir.recipe(_FakeModels(), 64, lambda _p: "deadbeef", (True, True), True)
        assert key is not None and isinstance(key, bytes) and borrow is False

    # Stock PyTorch 2.16 returns ('none', 'none', 'none', 'tf32', 'highest', False, True) — MUST be strict!
    assert ir._fp32_strict_ok(("none", "none", "none", "tf32", "highest", False, True)) is True
    assert ir._fp32_strict_ok(("none", "ieee", "none", "tf32", None, None, None)) is True
    assert ir._fp32_strict_ok(("none", "tf32", "none", "tf32", "highest", False, True)) is False
    assert ir._fp32_strict_ok(("tf32", "none", "none", "tf32", "highest", False, True)) is False
    assert ir._fp32_strict_ok(("none", "none", "none", "tf32", "highest", True, True)) is False
    # Verify stock live state is strict when TF32 env overrides are unset
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)
    if torch.get_float32_matmul_precision() == "highest" and not torch.backends.cuda.matmul.allow_tf32:
        assert ir._fp32_strict_ok(ir._fp32_precision_state()) is True
    # Verify NVIDIA_TF32_OVERRIDE and TORCH_ALLOW_TF32_CUBLAS_OVERRIDE disable strict
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "1")
    assert ir._fp32_strict_ok(("none", "none", "none", "tf32", "highest", False, True)) is False
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "true")
    assert ir._fp32_strict_ok(("none", "none", "none", "tf32", "highest", False, True)) is False
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)


def test_recipe_cuda_unavailable_and_parked_runner(monkeypatch, tmp_path):
    """P1-2 & P1-4 regression: recipe() never crashes when device=='cuda' without CUDA available,
    and cleanly acquires a parked runner (models.runner is None) instead of degrading to unkeyed."""
    import torch
    from parallax import _index_reuse as ir

    class _FakeRunner:
        active_encoder_path = "pytorch"

    class _ParkedModels:
        def __init__(self, dev):
            self.runner = None
            self.device = dev
            self._checkpoint_sha256 = None
            self.model_sha256 = "abc123"
            self.model_dir = tmp_path
            self.aa_bg = np.ones(20, dtype=np.float32)
            self.b62_probs = np.ones((20, 20), dtype=np.float32)
            self.rvq_cb = np.ones((4, 16, 20), dtype=np.float32)
            self.acquired = 0

        def acquire_runner(self):
            self.acquired += 1
            self.runner = _FakeRunner()
            return self.runner

    # P1-4: parked runner on CPU is acquired and returns a valid digest key
    pm_cpu = _ParkedModels("cpu")
    key, _ = ir.recipe(pm_cpu, 64, lambda _p: "deadbeef", (True, True), True)
    assert pm_cpu.acquired == 1 and key is not None and len(key) == 32

    # P1-2: CUDA device when torch.cuda.is_available() is False returns (None, False) cleanly
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pm_cuda = _ParkedModels("cuda:0")
    key_c, borrow_c = ir.recipe(pm_cuda, 64, lambda _p: "deadbeef", (True, True), True)
    assert key_c is None and borrow_c is False

    # CPU-only torch+cpu wheel where is_available is mocked True but get_device_capability raises AssertionError
    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "is_available", lambda: True)
        m.setattr(torch.version, "cuda", None, raising=False)
        assert ir.recipe(_ParkedModels("cuda:0"), 64, lambda _p: "deadbeef", (True, True), True) == (None, False)
    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "is_available", lambda: True)
        m.setattr(torch.version, "cuda", "12.4", raising=False)
        m.setattr(torch.cuda, "get_device_capability", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Torch not compiled with CUDA enabled")))
        assert ir.recipe(_ParkedModels("cuda:0"), 64, lambda _p: "deadbeef", (True, True), True) == (None, False)


def test_orphaned_previous_dirs_cleaned_after_index(tmp_path):
    """P1-2: SIGKILL-orphaned blocks/.previous-* directories are cleaned after index()."""
    models = _model()
    rows = [("a", "ACDEFGHIK"), ("b", "LMNPQRSTV")]
    root = tmp_path / "idx"
    _build(root, rows, models)
    orphan1 = root / "blocks" / ".previous-orphan1"
    orphan1.mkdir(parents=True)
    (orphan1 / "t_aa.npy").write_bytes(b"stale")
    _build(root, rows, models, resume=True)
    assert not orphan1.exists()
    orphan2 = root / "blocks" / ".previous-orphan2"
    orphan2.mkdir(parents=True)
    _build(root, rows, models, resume=False)
    assert not orphan2.exists()


@pytest.mark.parametrize("width", [1, 3, 17, 61])
def test_stream_matches_whole_block_and_recovery(tmp_path, width):
    model = _model()
    # Every centroid ties. Leftmost assignment must not depend on the chunk.
    model.fold_manifold.pq_centroids_univ[:] = 0
    seqs = [(str(i), ("aT*?Wp" * i)[:i]) for i in range(58)]
    whole = _build(tmp_path / "whole", seqs, model, encode_chunk=len(seqs))
    out = tmp_path / "slices"
    chunks = _build(out, seqs, model, encode_chunk=width)
    # Different chunk settings intentionally have different generation keys.
    def content(m):
        return {p: v for p, v in m.items() if p.name != ".done"}
    assert content(whole) == content(chunks)
    original = out / "blocks/b0000/t_3di.npy"
    original.write_bytes(original.read_bytes()[:-1])
    assert _build(out, seqs, model, encode_chunk=width, resume=True) == chunks


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_residue_columns_keep_numpy_bytes(tmp_path, dtype):
    x = np.arange(10_005).astype(dtype)
    reference = tmp_path / "reference.npy"
    np.save(reference, x)
    for i, part in enumerate((x[:1], x[1:1], x[1:4097], x[4097:])):
        engine._residue_columns(tmp_path, len(x), i == 0, (part,) * 4)
    for name in ("t_aa", "t_3di", "t_rvq", "t_bias"):
        assert (tmp_path / (name + ".npy")).read_bytes() == reference.read_bytes()


@pytest.mark.parametrize("tie", [True, False])
def test_compact_products_need_no_missing_slots(tmp_path, monkeypatch, tie):
    import torch
    if not torch.cuda.is_available() or torch.backends.cuda.matmul.allow_tf32:
        pytest.skip("Requires full-precision GPU reductions")
    pytest.importorskip("triton")
    from parallax import _index_reuse as reuse
    model = _model()
    model.device = "cuda"
    book = model.fold_manifold.pq_centroids_univ
    book.fill(4.)
    book[:, 2, :] = 0.
    if tie:
        book[:, 7, :] = 0.
    # Compare both paths to the exact established product and all files a
    # search loads. The checksum marker also binds the producer.
    rows = [(str(i), aa + "IPP") for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")]
    ref = _build(tmp_path / "whole", rows, model, encode_chunk=3)
    monkeypatch.setattr(reuse, "recipe", lambda *a, **kw: (b"known-row-encoder", True))
    calls = []
    old = engine.encode_pq60

    def record(x, *args, **kwargs):
        calls.append(x.shape)
        return old(x, *args, **kwargs)

    monkeypatch.setattr(engine, "encode_pq60", record)
    out = tmp_path / "split"
    got = _build(out, rows, model, encode_chunk=3)
    assert {k: v for k, v in ref.items() if k.name != ".done"} == {
        k: v for k, v in got.items() if k.name != ".done"}
    assert calls == [(len(rows[start:start+3]), model.hidden_size) for start in range(0, len(rows), 3)]
    assert np.all(np.load(out / "blocks/b0000/t_pq.npy") == 2)


@pytest.mark.parametrize("action", ["grow", "shrink", "damaged", "interrupted"])
def test_canonical_rows_can_cross_blocks(tmp_path, monkeypatch, action):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("Packed product test requires CUDA")
    from parallax import _index_reuse as reuse
    # Choose the same-shape case deliberately: equal length records, three
    # per block. Every retained record shifts by one physical file.
    model = _model()
    model.device = "cuda"
    monkeypatch.setattr(reuse, "recipe", lambda *a, **kw: (b"known-row-encoder", True))
    rows = [(f"row{i}", "QWT" + aa) for i, aa in enumerate("ACDEFGHIKLMNPQR")]
    rows.sort(key=lambda row: hashlib.blake2b(protein_to_aa_idx(row[1]).tobytes(), digest_size=8).digest())
    start, current, expected = rows[3:], rows, rows[:3]
    if action == "shrink":
        start, current, expected = rows, rows[3:], []
    root = tmp_path / "store"
    options = dict(block_aa_limit=12, encode_chunk=3)
    _build(root, start[::-1], model, **options)
    want = _build(tmp_path / "flat", current, model, **options)
    if action == "damaged":
        (root / "blocks/b0001/t_3di.npy").write_bytes(b"incomplete")
        expected = expected + start[3:6]
    if action == "interrupted":
        original = engine._encode_target_block
        count = 0
        def interrupt(*args, **kwargs):
            nonlocal count
            count += 1
            if count == 3:
                raise InterruptedError
            return original(*args, **kwargs)
        with monkeypatch.context() as m:
            m.setattr(engine, "_encode_target_block", interrupt)
            with pytest.raises(InterruptedError):
                _build(root, current, model, resume=True, **options)
    model.runner.seen.clear()
    assert _build(root, current[::-1], model, resume=True, **options) == want
    if action != "interrupted":
        assert Counter(model.runner.seen) == Counter(protein_to_aa_idx(s).tobytes() for _, s in expected)


@pytest.mark.parametrize("before, after", [(12, 60), (60, 12), (8, 20)])
@pytest.mark.parametrize("action", ["rename", "change", "damage", "interrupt"])
def test_repartition_does_not_reencode_verified_content(tmp_path, monkeypatch, before, after, action):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("Packed product test requires CUDA")
    from parallax import _index_reuse as reuse
    model = _model()
    model.device = "cuda"
    # Distinct codewords far from any ambiguity even as the product height changes.
    for cb in (model.rvq_cb, model.fold_manifold.pq_centroids_univ):
        cb[:, 0, :] = 0
        cb[:, 1:, :] = 1024
    monkeypatch.setattr(reuse, "recipe", lambda *a, **kw: (b"fixed-encoder", True))
    rows = [(f"row{i}", "HQK" + aa) for i, aa in enumerate("ACDEFGHIKLMNPQR")]
    root = tmp_path / "old"
    _build(root, rows, model, block_aa_limit=before, encode_chunk=3)
    new = [(name + "_renamed", s) for name, s in rows]
    expected = []
    if action == "change":
        new[2] = ("insertion", "RLPV")
        expected = ["RLPV"]
    if action == "damage":
        old = root / "blocks/b0000"
        expected = [dict(rows)[k] for k in (old / "names.txt").read_text().splitlines()]
        (old / "t_rvq.npy").write_bytes(b"torn")
    options = dict(block_aa_limit=after, encode_chunk=3)
    want = _build(tmp_path / "fresh", new, model, **options)
    if action == "interrupt":
        original = engine._residue_columns
        def interrupt(*args, **kwargs):
            original(*args, **kwargs)
            raise InterruptedError
        with monkeypatch.context() as m:
            m.setattr(engine, "_residue_columns", interrupt)
            with pytest.raises(InterruptedError):
                _build(root, new, model, resume=True, **options)
    model.runner.seen.clear()
    assert _build(root, new[::-1], model, resume=True, **options) == want
    if action != "interrupt":
        assert Counter(model.runner.seen) == Counter(protein_to_aa_idx(s).tobytes() for s in expected)


@pytest.mark.parametrize("before, after", [(12, 60), (60, 12)])
def test_repartition_invalidates_fitted_calibration(tmp_path, before, after):
    model = _model()
    model.fold_manifold = None
    rows = [(f"row{i}", "HQK" + aa) for i, aa in enumerate("ACDEFGHIKLMNPQR")]
    root = tmp_path / "old"
    _build(root, rows, model, block_aa_limit=before)
    want = _build(tmp_path / "fresh", rows, model, block_aa_limit=after)
    model.runner.seen.clear()
    assert _build(root, rows, model, resume=True, block_aa_limit=after) == want
    assert Counter(model.runner.seen) == Counter(protein_to_aa_idx(s).tobytes() for _, s in rows)


def _midpoint_cases(m, k, d):
    # Power-of-two grids make both products and single-step sums exact
    # in binary64 before rounding once to binary32 at each coordinate.
    rng = np.random.default_rng(109)
    c = rng.integers(-65536, 65536, size=(m, k, d)).astype(np.float32) / 65536.
    c[:, 2:] *= 16.
    x = np.vstack([((c[:, 0] + c[:, 1]) / 2.).reshape(1, -1),
                   rng.integers(-65536, 65536, size=(1, m * d)).astype(np.float32) / 65536.])
    return x, c


def _row_nearest(values, centers):
    import torch
    n, m, d = values.shape
    n2 = (centers * centers).sum(dim=-1).cpu().numpy()
    x = values.double().cpu().numpy()
    c = centers.double().cpu().numpy()
    acc = np.zeros((n, m, centers.shape[1]), dtype=np.float32)
    for j in range(d):
        acc = (acc + x[:, :, j, None] * c[None, :, :, j]).astype(np.float32)
    return (n2 - 2. * acc).argmin(axis=2).astype(np.uint8)


@pytest.mark.parametrize("m,d", [(64, 16), (60, 8), (5, 19)])
def test_row_order_nearest_site(m, d):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("triton")
    x, c = _midpoint_cases(m, 256, d)
    c[:, -1] = c[:, 0]
    x = np.concatenate([x, c[:, 0].reshape(1, -1)])
    expected = _row_nearest(torch.as_tensor(x.reshape(-1, m, d)), torch.as_tensor(c, device="cuda"))
    assert not expected[-1].any()
    for cut in (1, 2, 3):
        got = quantize.encode_pq60(x, c, device="cuda", batch=cut)
        np.testing.assert_array_equal(got, expected)
        rev = quantize.encode_pq60(x[::-1], c, device="cuda", batch=cut)
        np.testing.assert_array_equal(rev[::-1], expected)


def test_row_order_residual_stages():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("triton")
    x, c = _midpoint_cases(1, 16, 20)
    # Rows sit near the first two sites at different stages of the residual.
    d = c.shape[-1]
    near = (c[:, 0] + c[:, 1]).reshape(1, -1) / 2.
    samples = [near]
    for j in range(d):
        for direction in (0., 1.):
            point = near.copy()
            point[0, j] = np.nextafter(point[0, j], np.float32(direction))
            samples.append(point)
    rem = values = torch.as_tensor(np.vstack([x, *samples]), device="cuda")
    cb = torch.as_tensor(np.concatenate([c * 2. ** -i for i in range(4)]), device="cuda")
    target = np.zeros(len(values), dtype=np.int32)
    for stage in range(4):
        site = _row_nearest(rem[:, None], cb[stage:stage+1]).ravel()
        target |= site.astype(np.int32) << (4 * stage)
        rem = rem - cb[stage][torch.as_tensor(site, device="cuda").long()]
    for cut in (1, 3, 16, len(values)):
        got = quantize.encode_rvq_4x16_tensor(values, cb, batch=cut)
        np.testing.assert_array_equal(got.cpu().numpy(), target)
        rev = quantize.encode_rvq_4x16_tensor(values.flip(0), cb, batch=cut)
        np.testing.assert_array_equal(rev.flip(0).cpu().numpy(), target)


@pytest.mark.parametrize("caps", [(12, 60), (60, 12)])
def test_tied_rows_do_not_require_reencoding(tmp_path, monkeypatch, caps):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("triton")
    from parallax import _index_reuse as reuse
    model = _model()
    model.device = "cuda"
    for book in (model.rvq_cb, model.fold_manifold.pq_centroids_univ):
        book.fill(0.)
    # The stub has fixed, explicitly row-local outputs. Only the product
    # arithmetic and the authenticated transfer protocol are under test.
    monkeypatch.setattr(reuse, "recipe", lambda *a, **kw: (b"fixed-encoder", True))
    rows = [(str(i), "HQK" + aa) for i, aa in enumerate("ACDEFGHIKLMNPQR")]
    out = tmp_path / "old"
    _build(out, rows, model, block_aa_limit=caps[0], encode_chunk=5)
    new = [("renamed-" + i, s) for i, s in rows[1:]] + [("dup", rows[3][1]), ("new", "WQKQ")]
    want = _build(tmp_path / "fresh", new, model, block_aa_limit=caps[1], encode_chunk=5)
    model.runner.seen.clear()
    assert _build(out, new[::-1], model, block_aa_limit=caps[1], encode_chunk=5, resume=True) == want
    assert model.runner.seen == [protein_to_aa_idx("WQKQ").tobytes()]


def test_duplicate_sources_and_colliding_hashes_do_not_lose_records(tmp_path, monkeypatch):
    from parallax import _index_reuse as reuse
    # Force identical content keys in every file. Only normalized byte
    # comparisons can distinguish the missing record and exact duplicates.
    monkeypatch.setattr(reuse, "_key", lambda _: b"same")
    monkeypatch.setattr(reuse, "_aa_digest_bytes", lambda _: b"same")
    monkeypatch.setattr(reuse, "recipe", lambda *a, **kw: (b"fixed-encoder", True))
    model = _model()
    rows = [(str(i), seq) for i, seq in enumerate(["ACD"] * 9 + ["AAA", "AYF", "AGR", "ACC"])]
    root = tmp_path / "multi"
    _build(root, rows, model, block_aa_limit=3)
    updated = rows + [("extra", "DDD"), ("new", "ACD"), ("dup", "ACC")]
    expected = _build(tmp_path / "fresh", updated, model, block_aa_limit=300)
    model.runner.seen.clear()
    assert _build(root, updated[::-1], model, block_aa_limit=300, resume=True) == expected
    assert model.runner.seen == [protein_to_aa_idx("DDD").tobytes()]


def test_model_ownership_changes_generation():
    from parallax import _index_reuse as reuse
    model = _model()
    def key(owned):
        return reuse.recipe(model, 10, engine._sha256_file, (True, True), owned)[0]
    assert key(False) and key(True) and key(False) != key(True)


@pytest.mark.parametrize("k,d", [(16, 20), (256, 16)])
def test_assignment_nonfinite_empty_and_equal_distances(k, d):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("triton")
    from parallax._assignment import nearest
    x = torch.zeros((6, d), device="cuda")
    c = torch.ones((1, k, d), device="cuda")
    c[:, :2] = 2.
    x[1] = 2.
    x[2, -1] = float("nan")
    x[3] = -float("inf")
    x[4] = float("inf")
    x[5] = torch.finfo(torch.float32).tiny / 2.
    norms = (c * c).sum(dim=-1)
    assert nearest(x[:0], c, norms).shape == (0, 1)
    assert nearest(x, c, norms).ravel().tolist() == [2, 0, 0, 0, 0, 2]
    c[:, -2:] = float("nan")
    norms = (c * c).sum(dim=-1)
    assert nearest(x[:1], c, norms).item() == k - 2
