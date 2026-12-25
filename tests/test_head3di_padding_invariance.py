"""Regression tests for head_3di Conv1d padding masking and batch/order/block/chunk/revcomp invariance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import EsmConfig

import parallax
from parallax.engine import ParallaxModels, SCORING_VERSION
from parallax.esm3di import ParallaxESM3Di
from parallax.tables import AA_ALPHABET, CODON64_TO_AA, protein_to_aa_idx


def _make_offline_models(tmp_path: Path, seed: int = 17) -> ParallaxModels:
    torch.manual_seed(seed)
    mdir = tmp_path / "offline_model"
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = EsmConfig(
        vocab_size=33,
        hidden_size=60,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=120,
        max_position_embeddings=512,
        position_embedding_type="rotary",
        pad_token_id=1,
        mask_token_id=32,
        token_dropout=False,
    )
    cfg.save_pretrained(mdir)
    m = ParallaxESM3Di(str(mdir), from_pretrained_backbone=False)
    torch.save(m.state_dict(), mdir / "esm3di.pt")
    (mdir / "config.json").write_text(json.dumps({
        "repo_name": "tiny",
        "aa_map": list(range(4, 26)),
        "cls_id": 0,
        "eos_id": 2,
        "pad_id": 1,
        "mask_id": 32,
    }))
    (mdir / "esm_config.json").write_text(cfg.to_json_string())
    rng = np.random.default_rng(seed)
    np.savez(mdir / "codebooks.npz", rvq_cb=rng.normal(0.0, 0.15, size=(4, 16, 20)).astype(np.float32))
    dummy_cal = {"lam0": 0.43, "K0": 3e-5, "fs_pen": 4.2, "h_entropy": 0.30, "lam_rev": 1.04, "K_rev": 0.04}
    (mdir / "alp_dual.json").write_text(json.dumps({
        "scoring_version": SCORING_VERSION,
        "evo": dummy_cal,
        "joint": dummy_cal,
        "evo_blastp": dummy_cal,
        "joint_blastp": dummy_cal,
    }))
    return ParallaxModels(mdir, device="cpu", quiet=True)


def _back_translate(prot: str, rng: np.random.Generator) -> str:
    bases = "ACGT"
    aa2c = [[] for _ in range(20)]
    for c in range(64):
        a = int(CODON64_TO_AA[c])
        if a < 20:
            aa2c[a].append(bases[(c >> 4) & 3] + bases[(c >> 2) & 3] + bases[c & 3])
    return "".join(aa2c[AA_ALPHABET.index(ch)][int(rng.integers(len(aa2c[AA_ALPHABET.index(ch)])))] for ch in prot)


def _revcomp(dna: str) -> str:
    return dna.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def test_head3di_forward_padding_invariance_and_short_lengths():
    """Verify padded batching matches unpadded forward across all residues (including L-6..L-1)
    for standard and ultra-short sequences while keeping state_dict keys unchanged."""
    torch.manual_seed(42)
    cfg = EsmConfig(
        vocab_size=33,
        hidden_size=48,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=96,
        max_position_embeddings=256,
        position_embedding_type="rotary",
        pad_token_id=1,
        mask_token_id=32,
        token_dropout=False,
    )
    model = ParallaxESM3Di("tiny", esm_config_dict=cfg.to_dict(), from_pretrained_backbone=False).eval()
    assert {"head_3di.0.weight", "head_3di.0.bias", "head_3di.2.weight", "head_3di.2.bias"}.issubset(
        model.state_dict().keys()
    )

    with torch.no_grad():
        for L_short in (1, 3, 7, 25):
            L_long = 64
            toks_short = torch.randint(4, 24, (L_short,), dtype=torch.long)
            toks_long = torch.randint(4, 24, (L_long,), dtype=torch.long)

            ids_single = torch.cat([torch.tensor([0]), toks_short, torch.tensor([2])]).unsqueeze(0)
            am_single = torch.ones_like(ids_single)
            ps_s, l3_s, _ = model(ids_single, am_single)

            ids_batch = torch.full((2, L_long + 2), 1, dtype=torch.long)
            am_batch = torch.zeros((2, L_long + 2), dtype=torch.long)
            ids_batch[0, 0] = 0
            ids_batch[0, 1 : 1 + L_short] = toks_short
            ids_batch[0, 1 + L_short] = 2
            am_batch[0, : L_short + 2] = 1
            ids_batch[1, 0] = 0
            ids_batch[1, 1 : 1 + L_long] = toks_long
            ids_batch[1, 1 + L_long] = 2
            am_batch[1, : L_long + 2] = 1
            ps_b, l3_b, _ = model(ids_batch, am_batch)

            max_l3_diff = float((l3_s[0, :L_short] - l3_b[0, :L_short]).abs().max())
            max_ps_diff = float((ps_s[0, :L_short] - ps_b[0, :L_short]).abs().max())
            assert max_l3_diff < 1e-4, f"L_short={L_short}: head_3di padding leakage max_diff={max_l3_diff}"
            assert max_ps_diff < 1e-4, f"L_short={L_short}: head_pssm diff={max_ps_diff}"


def test_encode_and_search_order_block_chunk_revcomp_invariance(tmp_path, monkeypatch):
    """End-to-end verification that masking head_3di restores exact batch, query-order,
    target-order, multi-block, multi-chunk, and single-window reverse-complement invariance."""
    models = _make_offline_models(tmp_path)
    rng = np.random.default_rng(1234)
    aa = np.array(list(AA_ALPHABET[:20]))
    lengths = [45, 60, 75, 90, 110, 130, 155, 180, 210, 240]
    prots = [(f"p{i}", "".join(rng.choice(aa, size=L))) for i, L in enumerate(lengths)]

    # Direct encoder batch invariance (3Di top1 + quantized profile)
    a0 = protein_to_aa_idx(prots[0][1])
    a1 = protein_to_aa_idx(prots[-1][1])
    t1_s, _, _, _, _, pr_s = models.runner.encode_aa_list([a0], need_3di_prof=True)
    t1_b, _, _, _, _, pr_b = models.runner.encode_aa_list([a0, a1], need_3di_prof=True)
    assert np.array_equal(t1_s[0], t1_b[0])
    assert np.array_equal(pr_s[0], pr_b[0])

    # Build 1-block, multi-block, and target-permuted indexes
    t_faa = tmp_path / "targets.faa"
    t_faa.write_text("".join(f">{nm}\n{sq}\n" for nm, sq in prots))
    perm_t = list(rng.permutation(len(prots)))
    t_pfaa = tmp_path / "targets_perm.faa"
    t_pfaa.write_text("".join(f">{prots[i][0]}\n{prots[i][1]}\n" for i in perm_t))

    ix1 = parallax.index(t_faa, tmp_path / "ix1", models=models, quiet=True)
    ixm = parallax.index(t_faa, tmp_path / "ixm", models=models, block_aa_limit=300, quiet=True)
    ixp = parallax.index(t_pfaa, tmp_path / "ixp", models=models, quiet=True)
    assert len(ixm.blocks) >= 3
    from parallax import _execution as ex
    with monkeypatch.context() as mp:
        mp.setattr(ex, "DEFAULT_BLOCK_AA_LIMIT", 300)
        assert len(ex.execution_index(ixm).blocks) >= 3
    assert np.array_equal(ix1.t_3di, np.concatenate([b.t_3di for b in ixm.blocks]))
    assert np.array_equal(ix1.t_bias, np.concatenate([b.t_bias for b in ixm.blocks]))

    # Queries (DNA and protein)
    q_dna = [(nm, _back_translate(sq, rng)) for nm, sq in prots[:6]]
    perm_q = list(rng.permutation(len(q_dna)))
    qf1 = tmp_path / "q1.fna"
    qf1.write_text("".join(f">{nm}\n{sq}\n" for nm, sq in q_dna))
    qf2 = tmp_path / "q2.fna"
    qf2.write_text("".join(f">{q_dna[i][0]}\n{q_dna[i][1]}\n" for i in perm_q))
    qfrc = tmp_path / "qrc.fna"
    qfrc.write_text("".join(f">{nm}\n{_revcomp(sq)}\n" for nm, sq in q_dna))
    qpf = tmp_path / "qp.faa"
    qpf.write_text("".join(f">{nm}\n{sq}\n" for nm, sq in prots[:6]))

    def _hit_map(lines):
        out = {}
        for ln in lines:
            c = ln.split("\t")
            out.setdefault(c[0], {})[c[1]] = c
        return out

    h1 = _hit_map(parallax.search(qf1, ix1, models=models, evalue=10.0, quiet=True))
    h2 = _hit_map(parallax.search(qf2, ix1, models=models, evalue=10.0, quiet=True))
    htp = _hit_map(parallax.search(qf1, ixp, models=models, evalue=10.0, quiet=True))
    hmb = _hit_map(parallax.search(qf1, ixm, models=models, evalue=10.0, quiet=True))
    hmb_mc = _hit_map(parallax.search(qf1, ixm, models=models, evalue=10.0, chunk_nt=400, quiet=True))
    hrc = _hit_map(parallax.search(qfrc, ix1, models=models, evalue=10.0, quiet=True))

    assert len(h1) == len(q_dna)
    assert h1 == h2, "blastx query permutation invariance violated"
    assert h1 == htp, "blastx target permutation invariance violated"
    assert h1 == hmb, "blastx 1-block vs multi-block invariance violated"
    assert hmb == hmb_mc, "blastx multi-chunk invariance violated"

    for nm, sq in q_dna:
        L = len(sq)
        assert set(h1[nm]) == set(hrc[nm])
        for s in h1[nm]:
            cf, cr = h1[nm][s], hrc[nm][s]
            assert cf[2:6] == cr[2:6] and cf[8:12] == cr[8:12]
            assert (int(cr[6]), int(cr[7])) == (L - int(cf[6]) + 1, L - int(cf[7]) + 1)

    hp1 = _hit_map(parallax.blastp(qpf, ix1, models=models, evalue=10.0, quiet=True))
    hpmb = _hit_map(parallax.blastp(qpf, ixm, models=models, evalue=10.0, chunk_aa=150, quiet=True))
    assert len(hp1) == len(q_dna)
    assert hp1 == hpmb, "blastp multi-block / multi-chunk invariance violated"
