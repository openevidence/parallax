"""Regression tests for exact -k (max_target_seqs) prefix invariance on blastp & blastx."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import numpy as np


def _load_mb_helpers():
    mod_path = Path(__file__).resolve().parent / "test_multiblock_invariance.py"
    spec = importlib.util.spec_from_file_location("_parallax_test_mb_helpers", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._back_translate_aa, mod._make_tiny_offline_models


def _prefix_by_distinct_target(lines: list[str], k: int) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    seen: dict[str, set[str]] = {}
    for ln in lines:
        c = ln.split("\t")
        q, t = c[0], c[1]
        st = seen.setdefault(q, set())
        if t not in st:
            if len(st) >= k:
                continue
            st.add(t)
        out.setdefault(q, []).append(ln)
    return out


def test_exact_k_prefix_invariance_blastp_and_blastx_n1_n2_single_and_multiunit(tmp_path, monkeypatch):
    """For every k1 < k2, -k k1 output must equal the exact k1-target prefix of -k k2 output
    across blastp & blastx, -n 1 & -n 2, single-unit & multi-unit, including exact score ties."""
    import parallax
    from parallax import _execution as ex
    from parallax import modes as md
    from parallax.tables import AA_ALPHABET, BLOSUM62_NATS, MAT3DI_NATS, PROF_3DI_SCALE
    _back_translate_aa, _make_tiny_offline_models = _load_mb_helpers()

    models = _make_tiny_offline_models(tmp_path, seed=41)
    rrng = np.random.default_rng(19)
    s3_lut = rrng.integers(0, 20, size=22 ** 3, dtype=np.uint8)
    c3_lut = (0.55 + 0.40 * rrng.random(22 ** 3)).astype(np.float32)
    e3_lut = rrng.standard_normal((22 ** 3, 60)).astype(np.float32)

    class _Runner:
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

    models.runner = _Runner()

    rng = np.random.default_rng(2028)
    aa = np.array(list(AA_ALPHABET[:20]))
    q0 = "".join(rng.choice(aa, size=140))
    q1 = "".join(rng.choice(aa, size=140))

    # Plant 200 homologs (including exact-duplicate ties!) + 60 decoys so k=5, 10, 50, 150, 300 all exercise cuts
    t_lines = []
    for i in range(4):
        t_lines.append(f">tie_z{i:02d}\n{q0}\n")
        t_lines.append(f">tie_a{i:02d}\n{q0}\n")
    for qi, qp in enumerate((q0, q1)):
        for i in range(96):
            arr = np.array(list(qp))
            mut = rng.random(len(arr)) < (0.20 if i < 20 else 0.45)
            arr[mut] = rng.choice(aa, size=int(mut.sum()))
            t_lines.append(f">hom{qi}_{i:03d}\n{''.join(arr)}\n")
    for i in range(60):
        t_lines.append(f">dec_{i:03d}\n{''.join(rng.choice(aa, size=140))}\n")

    t_faa = tmp_path / "targets.faa"
    t_faa.write_text("".join(t_lines))
    ix1 = parallax.index(t_faa, tmp_path / "ix1", models=models, block_aa_limit=10_000_000, quiet=True)
    ixm = parallax.index(t_faa, tmp_path / "ixm", models=models, block_aa_limit=10_000, quiet=True)
    assert len(ix1.blocks) == 1 and len(ixm.blocks) >= 3
    with monkeypatch.context() as mp:
        mp.setattr(ex, "DEFAULT_BLOCK_AA_LIMIT", 10_000)
        assert len(ex.execution_index(ixm).blocks) >= 3

    qp_faa = tmp_path / "qp.faa"
    qp_faa.write_text(f">q0\n{q0}\n>q1\n{q1}\n")
    qx_fna = tmp_path / "qx.fna"
    qx_fna.write_text(f">q0\n{_back_translate_aa(q0, rng)}\n>q1\n{_back_translate_aa(q1, rng)}\n")

    for ix in (ix1, ixm):
        for nit in (1, 2):
            bp_big = md.blastp(qp_faa, ix, models=models, max_target_seqs=300, num_iterations=nit, quiet=True)
            assert len(bp_big) > 30
            for ks in (3, 10, 50, 150):
                bp_s = md.blastp(qp_faa, ix, models=models, max_target_seqs=ks, num_iterations=nit, quiet=True)
                assert _prefix_by_distinct_target(bp_s, ks) == _prefix_by_distinct_target(bp_big, ks)

            bx_big = parallax.search(qx_fna, ix, models=models, max_target_seqs=300, num_iterations=nit, quiet=True)
            assert len(bx_big) > 30
            for ks in (3, 10, 50):
                bx_s = parallax.search(qx_fna, ix, models=models, max_target_seqs=ks, num_iterations=nit, quiet=True)
                assert _prefix_by_distinct_target(bx_s, ks) == _prefix_by_distinct_target(bx_big, ks)



def test_blastp_pass2_no_k_prune_above_wave_split(tmp_path, monkeypatch):
    """Blocker 1 regression: iterative Pass 2 (n_iters > 1) must NOT run -k-dependent Layer-3
    wave pruning (partition_bounds) before guarantor_floor clamping & merge, even when
    len(nom_idx) >= k + 16384."""
    import parallax
    from parallax import _host_arrays as ha
    from parallax import modes as md
    from parallax.tables import AA_ALPHABET, BLOSUM62_NATS, MAT3DI_NATS, PROF_3DI_SCALE
    _, _make_tiny_offline_models = _load_mb_helpers()

    models = _make_tiny_offline_models(tmp_path, seed=53)
    rrng = np.random.default_rng(29)
    s3_lut = rrng.integers(0, 20, size=22 ** 3, dtype=np.uint8)
    c3_lut = (0.55 + 0.40 * rrng.random(22 ** 3)).astype(np.float32)
    e3_lut = rrng.standard_normal((22 ** 3, 60)).astype(np.float32)

    class _Runner:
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

    models.runner = _Runner()

    rng = np.random.default_rng(2031)
    aa = np.array(list(AA_ALPHABET[:20]))
    base_seq = "".join(rng.choice(aa, size=100))

    # 160 targets (10 close seeds + 150 moderate homologs not skipped by skip_keys_by_bi) x 140 queries
    # -> Pass 2 runs on all 140 active queries with len(nom_idx) > 17,000 (> k + 16,384)!
    t_lines = []
    for i in range(160):
        arr = np.array(list(base_seq))
        rate = 0.08 if i < 10 else 0.55
        mut = rng.random(len(arr)) < rate
        arr[mut] = rng.choice(aa, size=int(mut.sum()))
        t_lines.append(f">t_{i:03d}\n{''.join(arr)}\n")
    q_lines = []
    for i in range(140):
        arr = np.array(list(base_seq))
        mut = rng.random(len(arr)) < 0.10
        arr[mut] = rng.choice(aa, size=int(mut.sum()))
        q_lines.append(f">q_{i:03d}\n{''.join(arr)}\n")

    t_faa = tmp_path / "t135.faa"
    t_faa.write_text("".join(t_lines))
    q_faa = tmp_path / "q135.faa"
    q_faa.write_text("".join(q_lines))
    ix = parallax.index(t_faa, tmp_path / "ix135", models=models, block_aa_limit=10_000_000, quiet=True)

    pb_calls = []
    orig_pb = ha.partition_bounds

    def _spy_pb(nom_idx, pair_q, n_q, k):
        pb_calls.append((len(nom_idx), int(n_q), int(k)))
        return orig_pb(nom_idx, pair_q, n_q, k)

    monkeypatch.setattr(ha, "partition_bounds", _spy_pb)

    bp_k5 = md.blastp(q_faa, ix, models=models, max_target_seqs=5, num_iterations=2, quiet=True)
    # Pass 2 must NOT invoke partition_bounds with k=5 (guarantor_floor clamping happens after _exec_bp_pass!)
    assert pb_calls == [], f"Unexpected k_prune partition_bounds on blastp -n 2: {pb_calls}"

    bp_k135 = md.blastp(q_faa, ix, models=models, max_target_seqs=135, num_iterations=2, quiet=True)
    assert len(bp_k5) >= 135 * 5
    assert _prefix_by_distinct_target(bp_k5, 5) == _prefix_by_distinct_target(bp_k135, 5)


def test_blastx_small_db_multihsp_k_prefix_invariance_above_n_targets(tmp_path):
    """Blocker 2 regression: when user -k > idx.n_targets on a small DB with a long multi-copy
    nucleotide query (keep_nonoverlapping_hsps=True), non-swapped blastx must not leak -k into
    k_work or cap_per_q before window chaining."""
    import parallax
    from parallax.tables import AA_ALPHABET, BLOSUM62_NATS, MAT3DI_NATS, PROF_3DI_SCALE
    _back_translate_aa, _make_tiny_offline_models = _load_mb_helpers()

    models = _make_tiny_offline_models(tmp_path, seed=61)
    rrng = np.random.default_rng(37)
    s3_lut = rrng.integers(0, 20, size=22 ** 3, dtype=np.uint8)
    c3_lut = (0.55 + 0.40 * rrng.random(22 ** 3)).astype(np.float32)
    e3_lut = rrng.standard_normal((22 ** 3, 60)).astype(np.float32)

    class _Runner:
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

    models.runner = _Runner()

    rng = np.random.default_rng(2039)
    aa = np.array(list(AA_ALPHABET[:20]))
    motif = "".join(rng.choice(aa, size=120))

    # 15 near-identical targets in DB (much smaller than k=500!) so all 15 compete evenly across windows
    t_lines = []
    for i in range(15):
        arr = np.array(list(motif))
        mut = rng.random(len(arr)) < 0.02
        arr[mut] = rng.choice(aa, size=int(mut.sum()))
        t_lines.append(f">small_t{i:02d}\n{''.join(arr)}\n")
    t_faa = tmp_path / "small15.faa"
    t_faa.write_text("".join(t_lines))
    ix = parallax.index(t_faa, tmp_path / "ix15", models=models, block_aa_limit=10_000_000, quiet=True)

    # ~100 kb multi-copy nucleotide contig so top-5 targets alone exceed the old 512-pair cap_per_q!
    unit_dna = _back_translate_aa(motif, rng)
    spacer = "TGA" * 20
    contig = (unit_dna + spacer) * 240
    q_fna = tmp_path / "contig25k.fna"
    q_fna.write_text(f">contig0\n{contig}\n")

    bx_k5 = parallax.search(
        q_fna, ix, models=models, max_target_seqs=5, num_iterations=1,
        keep_nonoverlapping_hsps=True, quiet=True,
    )
    bx_k500 = parallax.search(
        q_fna, ix, models=models, max_target_seqs=500, num_iterations=1,
        keep_nonoverlapping_hsps=True, quiet=True,
    )
    assert len(bx_k5) >= 50
    assert _prefix_by_distinct_target(bx_k5, 5) == _prefix_by_distinct_target(bx_k500, 5)
