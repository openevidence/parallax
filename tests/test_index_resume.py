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
        # Only the empty row does not intersect an altered residue product.
        assert Counter(models.runner.seen) == Counter(protein_to_aa_idx(s).tobytes() for _, s in new if s)
    else:
        assert len(models.runner.seen) == len(new)


@pytest.mark.parametrize("lengths,chunk", [
    ([0, 4, 0, 10, 1, 1, 1], 3),
    ([7, 2, 15, 32, 9, 0, 1, 8], 4),
    ([12, 0, 1, 3, 2, 24, 3, 4, 0, 6], 10),
])
def test_quantizer_geometry_per_record(lengths, chunk, monkeypatch):
    from parallax import _index_reuse as reuse
    monkeypatch.setattr(reuse, "PQ_TILE", 4)
    monkeypatch.setattr(reuse, "RVQ_TILE", 8)
    offsets = np.r_[0, np.cumsum(lengths)]
    # Construct the actual input to each quantizer, and label every row by
    # the number of rows participating in its product.
    expected_rows = []
    for start in range(0, len(lengths), reuse.PQ_TILE):
        n = len(lengths[start:start + reuse.PQ_TILE])
        expected_rows.extend([n] * n)
    expected_residues = []
    for start in range(0, len(lengths), chunk):
        n = sum(lengths[start:start + chunk])
        for a in range(0, n, reuse.RVQ_TILE):
            actual = min(n - a, reuse.RVQ_TILE)
            expected_residues.extend([actual] * actual)
    got_rows, got_residues = [], []
    for i, lo, hi, (width, tail, covered) in reuse._geometry(offsets, chunk):
        assert (lo, hi) == (offsets[i], offsets[i+1])
        got_rows.append(width)
        got_residues.extend([reuse.RVQ_TILE] * (hi - lo - covered))
        got_residues.extend([tail] * covered)
    assert got_rows == expected_rows
    assert got_residues == expected_residues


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
def test_evidence_follows_exact_sequences_only(tmp_path, monkeypatch, damage):
    from parallax import _index_reuse as reuse
    models = _model()
    root = tmp_path / "existing"
    before = [("a", "GAPTA"), ("b", "ED"), ("c", "IPWK")]
    after = [("a", "GAPTA"), ("moved", "ED"), ("c", "IPWL"), ("new", "FSWGE")]
    _build(root, before, models)
    b = root / "blocks/b0000"
    # A deterministic CPU encoder lets us isolate the proof-to-record join
    # from the device test below. Mark ED (and the soon-to-change IPWK) safe.
    names = (b / "names.txt").read_text().splitlines()
    bits = np.packbits([name in ("b", "c") for name in names]).tobytes().hex()
    key, _ = reuse.recipe(models, 8192, engine._sha256_file, (True, True), False)
    mark = reuse.marker(b, key, engine._sha256_file, bits)
    if damage:
        mark = mark.replace(":" + bits, ":ff")
    (b / ".done").write_text(mark)
    read = reuse.resume_block
    monkeypatch.setattr(reuse, "resume_block",
                        lambda *a, **kw: read(*a, lend=True))
    want = _build(tmp_path / "fresh", after, models)
    models.runner.seen.clear()
    assert _build(root, after, models, resume=True) == want
    expect = [protein_to_aa_idx(s).tobytes() for _, s in after if damage or s != "ED"]
    assert Counter(models.runner.seen) == Counter(expect)


@pytest.mark.parametrize("k,d", [(16, 20), (256, 16)])
def test_interval_requires_unique_finite_result(k, d):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA arithmetic required")
    pytest.importorskip("triton")
    from parallax._certificate import separated
    device = torch.device("cuda")
    centers = torch.zeros((2, k, d), device=device, dtype=torch.float32)
    centers[:, 1] = 1
    centers[:, 2:] = 2
    # Exactly at, or one float from, the first two midpoints. Neither
    # winner is safe even when a library happens to resolve the tie stably.
    rows = np.array([0., 1., .5, np.nextafter(np.float32(.5), np.float32(1)),
                     np.nan, np.inf, -np.inf, 1e38, 1e-40, 0.], np.float32)
    x = torch.from_numpy(rows).to(device)[:, None, None].expand(-1, 2, d)
    n2 = (centers * centers).sum(dim=-1)
    choices = torch.zeros((len(rows), 2), device=device, dtype=torch.int32)
    choices[1] = 1
    choices[3] = 1
    choices[-1] = 1  # Incorrect proposed winner.
    proof = separated(x, centers, n2, choices)
    assert torch.all(proof[:2]).item() and not torch.any(proof[2:]).item()
    perm = torch.randperm(len(rows), generator=torch.Generator().manual_seed(55))
    assert torch.equal(proof[perm], separated(x[perm], centers, n2, choices[perm]))


def test_certificate_and_fresh_match_through_changing_products(tmp_path, monkeypatch):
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
    assert 0 < len(model.runner.seen) < len(b)
    assert protein_to_aa_idx("TPS").tobytes() in model.runner.seen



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


@pytest.mark.parametrize("width", [1, 3, 5, 11, 80])
@pytest.mark.parametrize("modulus", [None, 1, 7, 103])
def test_missing_group_slots_retain_physical_position(monkeypatch, width, modulus):
    # Make a full and a partial product, with unchanged rows and complete
    # runs of previously encoded rows that never reach the encoder.
    tile = 11
    monkeypatch.setattr(engine, "PQ_TILE", tile)
    n, d = 79, 13
    x = np.random.default_rng(123).standard_normal((n, d), dtype=np.float32)
    chosen = np.array([i for i in range(n) if not 22 <= i < 47 and i % 5])
    expected = chosen if modulus is None else chosen[chosen % modulus == 0]
    seen, compacted = [], []
    def preview(ids, rows):
        compacted.extend(ids)
        assert np.array_equal(rows, x[ids])
        return ids % modulus == 0
    def replay(ids, rows, slots):
        start = int(ids[0]) // tile * tile
        assert rows.shape == (min(n - start, tile), d)
        assert np.array_equal(slots, ids - start)
        assert np.array_equal(rows[slots], x[ids])
        seen.extend(ids)
    buf = engine._PooledTiles(n, d, replay, None if modulus is None else preview)
    for start in range(0, n, width):
        ids = chosen[(chosen >= start) & (chosen < start + width)]
        buf.origin = start
        buf.push(ids - start, x[ids])
        assert buf.used <= tile
    buf.flush()
    assert np.array_equal(seen, expected)
    if modulus is not None:
        assert np.array_equal(compacted, chosen)


@pytest.mark.parametrize("width", [1, 3, 17, 61])
def test_stream_matches_whole_block_and_recovery(tmp_path, width):
    model = _model()
    # Every centroid ties. A compact height does not prove a single group.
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
def test_only_unproved_pooled_codes_reach_full_product(tmp_path, monkeypatch, tie):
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
    # search loads. The checksum marker also binds the producer and evidence.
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
    assert calls == ([(len(rows), model.hidden_size)] if tie else [])
    assert np.all(np.load(out / "blocks/b0000/t_pq.npy") == 2)
