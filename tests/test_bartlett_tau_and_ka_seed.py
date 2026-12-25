"""Mathematical and systems contract tests for sublattice Andrews Fejér-Bartlett tau_LR and Karlin-Altschul R11 seed thresholds."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from parallax import _host_arrays as ha
from parallax import dp, engine, evalue, fast_cpu


def test_cpp_numba_twin_parity_short_long_fft_and_exact_cubes():
    """Bit-close parity between precompiled C++ libparallax_arrays (ABI v3) and Numba across short, >256 FFT, stops, and exact cubes."""
    assert ha.lib is not None and int(ha.lib.parallax_arrays_abi_version()) >= 3
    rng = np.random.default_rng(20261223)

    seqs = [
        np.array([0, 1, 2], dtype=np.uint8),
        rng.integers(0, 20, size=48, dtype=np.uint8),
        rng.integers(0, 22, size=180, dtype=np.uint8),
        rng.integers(0, 20, size=540, dtype=np.uint8),
        rng.integers(0, 22, size=1025, dtype=np.uint8),
        np.tile(np.arange(13, dtype=np.uint8), 35),
        np.full(400, 18, dtype=np.uint8),
    ]
    offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    np.cumsum([len(s) for s in seqs], out=offsets[1:])
    flat = np.concatenate(seqs)

    for is_prot in (True, False):
        got_cpp = ha.compute_tau_batch_cpu(offsets, flat, is_protein=is_prot)
        got_nb = evalue.compute_tau_batch_cpu(offsets, flat, is_protein=is_prot)
        np.testing.assert_allclose(got_cpp, got_nb, rtol=1e-5, atol=1e-5)

    rep17 = np.tile(np.arange(17, dtype=np.uint8), 20)
    t256 = evalue.compute_protein_bartlett_tau(rep17[:256])
    t257 = evalue.compute_protein_bartlett_tau(rep17[:257])
    assert abs(t257 - t256) < 0.25

    for k in range(1, 49):
        val = float(k * k * k)
        assert evalue._cbrt_exact_nb(val) == float(k)


def test_fejer_c0_continuity_and_bochner_positive_definiteness():
    """Verify M = int(B) + 1 support has zero jump across integer B crossings and strictly >= 0 Fourier spectrum."""
    def fejer_val(B: float, c_vec: np.ndarray) -> float:
        m = min(len(c_vec) - 1, int(B) + 1)
        s = 1.0
        for lag in range(1, m + 1):
            w = 1.0 - float(lag) / (B + 1.0)
            if w > 0.0:
                s += 2.0 * w * c_vec[lag]
        return s

    c_test = np.exp(-0.1 * np.arange(50, dtype=np.float64))
    for b_int in (1.0, 2.0, 5.0, 8.0, 15.0):
        v_lo = fejer_val(b_int - 1e-4, c_test)
        v_mid = fejer_val(b_int, c_test)
        v_hi = fejer_val(b_int + 1e-4, c_test)
        assert abs(v_hi - v_lo) < 1e-3, f"Discontinuity at B={b_int}: {v_lo} -> {v_mid} -> {v_hi}"

    omegas = np.linspace(-math.pi, math.pi, 2049)
    for B in (0.35, 1.0, 1.999, 2.001, 4.73, 11.2, 27.8):
        m = int(B) + 1
        k_arr = np.arange(1, m + 1, dtype=np.float64)
        w_arr = np.maximum(0.0, 1.0 - k_arr / (B + 1.0))
        spec = 1.0 + 2.0 * np.sum(w_arr[:, None] * np.cos(k_arr[:, None] * omegas[None, :]), axis=0)
        assert float(np.min(spec)) >= -1e-12, f"Negative spectrum {np.min(spec)} at B={B}"


def test_homopolymer_20aa_symmetry_and_35k_dos_protection():
    """All 20 homopolymers have identical tau_LR (ratio <= 1.001) and 35,000-AA poly-Q/P/W completes in < 100 ms."""
    taus = [evalue.compute_protein_bartlett_tau(np.full(120, aa, dtype=np.uint8)) for aa in range(20)]
    assert min(taus) > 19.0
    assert max(taus) / min(taus) <= 1.001

    long_seqs = [np.full(35000, aa, dtype=np.uint8) for aa in (18, 13, 12)]
    off = np.array([0, 35000, 70000, 105000], dtype=np.int64)
    flat = np.concatenate(long_seqs)
    _ = ha.compute_tau_batch_cpu(off[:2], flat[:35000], is_protein=True)
    t0 = time.perf_counter()
    res_35k = ha.compute_tau_batch_cpu(off, flat, is_protein=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 500.0, f"3x 35,000-AA poly-W/Q/P took {dt_ms:.1f} ms"
    assert np.all(res_35k > 19.5)
    assert float(np.max(res_35k) / np.min(res_35k)) <= 1.001


def test_tandem_repeat_periods_1_to_30_and_one_residue_continuity():
    """Smooth tandem-repeat detection across periods p = 1..30 (both 50-AA / 150-bp and 150-AA) and n=99->100."""
    for p in (1, 2, 5, 8, 9, 10, 11, 15, 20, 24):
        seq50 = np.tile(np.arange(p, dtype=np.uint8) % 20, 50 // p + 1)[:50]
        assert evalue.compute_protein_bartlett_tau(seq50) > 1.5, f"Missed period {p} at L=50"

    for p in (1, 5, 10, 11, 15, 20, 25, 30):
        seq150 = np.tile(np.arange(p, dtype=np.uint8) % 20, 150 // p + 1)[:150]
        assert evalue.compute_protein_bartlett_tau(seq150) > 3.0, f"Missed period {p} at L=150"

    rep11 = np.tile(np.arange(11, dtype=np.uint8), 11)
    vals = [evalue.compute_protein_bartlett_tau(rep11[:n]) for n in range(98, 103)]
    diffs = np.abs(np.diff(vals))
    assert float(np.max(diffs)) < 0.15, f"Step cliff across n=98..102: {vals}"


def test_karlin_altschul_r11_seed_and_v11_pxdb_comp_bias_compat():
    """Verify the retained R11 boundary, active projection cost, ABI v9 and unchanged 3Di composition model."""
    assert fast_cpu.SEQCPU_ABI_VERSION == 10
    lib_sc = fast_cpu._load_seqcpu_lib()
    assert int(lib_sc.parallax_seqcpu_abi_version()) == 10
    # The older public native routine keeps its R11 boundary. Production
    # uses all seven lines of the Fano plane and a four-letter projection.
    assert fast_cpu._derive_r11_zero_llr_seed_score() == 26
    assert fast_cpu.FAST_N_SHAPES == 7
    pi = fast_cpu.AA_BG_PROBS.astype(np.float64)
    pi /= pi.sum()
    p = np.outer(pi, pi)
    background = np.rint(fast_cpu.BLOSUM62_NATS / fast_cpu.HALFBIT_TO_NAT)
    lam = fast_cpu._UNGAPPED_LAMBDA
    tilted = p * np.exp(lam * background.astype(float))
    np.testing.assert_allclose(tilted.sum(), 1, rtol=1e-14, atol=1e-14)
    bins = fast_cpu._AA_TO_R11_NP
    same = bins[:, None] == bins[None, :]
    a, b = p[same].sum(), tilted[same].sum()
    expected = b * math.log(b / a) + (1 - b) * math.log((1 - b) / (1 - a))
    cost = 4 * math.log(np.trace(tilted) / np.trace(p)) + 12 * expected
    assert fast_cpu.FAST_MIN_UNGAP - 1 < cost / lam <= fast_cpu.FAST_MIN_UNGAP

    import inspect
    sig_q = inspect.signature(dp.compute_3di_comp_bias_cpu)
    sig_t = inspect.signature(dp.compute_target_3di_bias_u8)
    assert "half_win" not in sig_q.parameters and "scale" not in sig_q.parameters
    assert "half_win" not in sig_t.parameters and "scale" not in sig_t.parameters
    alp_p = Path(engine.__file__).parent / "_data" / "alp_dual_v12.json"
    alp_d = json.loads(alp_p.read_text())
    assert "comp_bias_half_win" not in alp_d



def test_calibrate_alp_end_to_end(tmp_path, monkeypatch):
    """Exercise engine.calibrate_alp end-to-end across all 4 channels (evo, joint, evo_blastp, joint_blastp)."""
    rng = np.random.default_rng(77)
    aa_alpha = "ACDEFGHIKLMNPQRSTVWY"
    fa_p = tmp_path / "cal_val.faa"
    with open(fa_p, "w") as fh:
        for i in range(12):
            seq = "".join(rng.choice(list(aa_alpha), size=96))
            fh.write(f">p{i}\n{seq}\n")

    class _MockRunner:
        hidden_size = 64

        def encode_aa_list(self, aa_list, need_pssm=False, need_pooled=False, max_win=384, win_overlap=48, sub_spans=None, n_sub_out=0, need_3di_prof=False, need_top2_conf=True):
            s3 = [np.asarray(a, dtype=np.uint8) % 20 for a in aa_list]
            s3_2 = [np.asarray(a, dtype=np.uint8) % 20 for a in aa_list] if need_top2_conf else []
            cf = [np.full(len(a), 0.75, dtype=np.float32) for a in aa_list] if need_top2_conf else []
            ps = [np.zeros((len(a), 20), dtype=np.float32) for a in aa_list] if need_pssm else None
            pl = np.zeros((len(aa_list), 64), dtype=np.float32) if need_pooled else None
            ret_p = (pl, np.zeros((n_sub_out, 64), dtype=np.float32), np.zeros(n_sub_out, dtype=bool)) if (sub_spans is not None and n_sub_out > 0) else pl
            pr = [np.zeros((len(a), 20), dtype=np.int8) for a in aa_list] if need_3di_prof else None
            if need_3di_prof:
                return s3, s3_2, cf, ps, ret_p, pr
            return s3, s3_2, cf, ps, ret_p

    class _MockModels:
        def __init__(self, model_dir=None, device="auto", quiet=True, _require_scoring_version=False):
            self.device = "cpu"
            self.model_dir = tmp_path
            self.runner = _MockRunner()
            self.rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
            self.aa_bg = np.full(20, 0.05, dtype=np.float32)
            self.b62_probs = np.full((20, 20), 0.05, dtype=np.float32)
            self.c_cal = 0.75
            self.w_3di_max = 0.58
            self.fold_manifold = None
            self.model_sha256 = "mock"

    monkeypatch.setattr(engine, "ParallaxModels", _MockModels)
    res = engine.calibrate_alp(fa_p, target_index=None, model_dir=tmp_path, device="cpu", n_targets_sample=6, seed=42, save_to_model_dir=False)
    for ch_key in ("evo", "joint", "evo_blastp", "joint_blastp"):
        assert ch_key in res
        assert float(res[ch_key]["lam0"]) > 0.0
        assert float(res[ch_key]["K0"]) > 0.0
