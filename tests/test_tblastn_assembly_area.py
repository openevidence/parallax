"""Finite-length database opportunity counts for transposed protein searches."""
import math

import numpy as np


def test_assembly_area_agrees_with_sum_of_individual_pairs():
    from parallax.evalue import TranslatedSubjectSpace, pair_edge_corrected_area

    for nt in ([150] * 8, [200_000] + [300] * 2_000, [2, 3, 4, 180, 3200, 48001]):
        space = TranslatedSubjectSpace(iter(nt))
        reverse = TranslatedSubjectSpace(reversed(nt))
        valid = [n for n in nt if n >= 3]
        total = 2 * sum(valid) / 3.0
        for lengths in ([30, 90, 300, 30], [800, 70, 70, 19]):
            offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
            ids = np.array([0, 2, 1, 2, 3], np.int32)
            for k, h in ((0.03, 0.22), (0.007, 0.38)):
                expected = [math.fsum(pair_edge_corrected_area(
                    lengths[i], n / 3, total, 2, k, h, True,
                ) for n in valid) for i in ids]
                actual = space.areas(ids, offsets, k, h)
                np.testing.assert_allclose(actual, expected, rtol=1e-13)
                np.testing.assert_array_equal(actual, reverse.areas(ids, offsets, k, h))


def test_assembly_area_is_applied_before_pruning_on_every_tile(tmp_path, monkeypatch):
    from parallax import engine, modes
    from parallax.evalue import pair_edge_corrected_area

    q, s = tmp_path / "queries.faa", tmp_path / "subjects.fna"
    q.write_text(">p\n" + "A" * 100 + "\n")
    lengths = [48_000, 300, 480]
    s.write_text("".join(f">s{i}\n" + "A" * n + "\n" for i, n in enumerate(lengths)))
    fake_index = object.__new__(engine.ParallaxIndex)
    fake_index.n_targets = 1
    observations = []

    def observe(fasta, idx, **kwargs):
        tiles = engine.read_sequences(fasta)
        area = kwargs["_nuc_area_override"]
        if len(area) == 5:  # inputs of the previous per-record estimator
            area = (*area[:3], np.array([area[3][n] for n, _ in tiles]), area[4])
        query_ids = np.arange(2 * len(tiles), dtype=np.int32)
        values = engine._calc_bx_areas_for_pairs(
            query_ids, np.zeros_like(query_ids), {"_nuc_area_override": area},
            {"t_offsets": np.array([0, 100], np.int64)}, None, idx, 0.03, 0.22,
        )
        observations.extend(values)
        return []

    monkeypatch.setattr(modes, "search", observe)
    modes.tblastn(q, s, query_db=fake_index, models=object(), quiet=True)
    assert len(observations) > 2 * len(lengths)
    expected = sum(pair_edge_corrected_area(
        100, n / 3, 2 * sum(lengths) / 3, 2, 0.03, 0.22, True,
    ) for n in lengths)
    np.testing.assert_allclose(observations, expected, rtol=1e-13)
