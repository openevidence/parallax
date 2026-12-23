"""Twin-reference bit-exactness and Gotoh gene-span tests for O(L_t) Griewank traceback & retired same_gene_span=15k-nt."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np

from parallax import _compact
from parallax.dp import (
    _TCONF_SQRT_LUT,
    fsw3_traceback_batch_fast,
    fsw3_traceback_batch_numba,
    set_rvq_conf_lut,
)
from parallax.tables import (
    BLOSUM62_NATS,
    CALIBRATED_FS,
    CALIBRATED_FS_J,
    CALIBRATED_GE,
    CALIBRATED_GE_J,
    CALIBRATED_GO,
    CALIBRATED_GO_J,
    CALIBRATED_STOP_PEN,
    MAT3DI_NATS,
    rvq_conf_scale_lut,
)


def _reference_full_table_traceback(
    q_aa, q_3di, q_alpha, q_bias, t_aa, t_3di, t_rvq, t_bias_u8,
    rvq_cb, b62, m3di, go, ge, fs, stop_pen, q_stride, q_3di_prof, rvq_lut,
) -> np.ndarray:
    """Explicit O(Lq * Lt) float32 reference matrix for twin-reference bit-exactness verification."""
    Lq = len(q_aa)
    Lt = len(t_aa)
    qs_step = 1 if q_stride == 1 else 3
    if Lq < qs_step or Lt < 1:
        return np.zeros(9, dtype=np.int32)
    has_tb = (t_bias_u8 is not None and len(t_bias_u8) == Lt)
    has_prof = (q_3di_prof is not None and len(q_3di_prof) == Lq)
    H = np.zeros((Lq, Lt + 1), dtype=np.float32)
    I_m = np.full((Lq, Lt + 1), -1e9, dtype=np.float32)
    bt = np.zeros((Lq, Lt + 1), dtype=np.uint8)
    r0 = (t_rvq & 0xF).astype(np.int32)
    r1 = ((t_rvq >> 4) & 0xF).astype(np.int32)
    r2 = ((t_rvq >> 8) & 0xF).astype(np.int32)
    r3 = ((t_rvq >> 12) & 0xF).astype(np.int32)
    f32 = np.float32
    best = f32(0.0); bi = 0; bj = 0
    for i in range(Lq):
        aa = int(q_aa[i]); q3 = int(q_3di[i]) & 0x1F
        al = f32(q_alpha[i]); qbi = f32(q_bias[i])
        E_prev = f32(-1e9); H_prev = f32(0.0)
        for j in range(1, Lt + 1):
            jm1 = j - 1; ta = int(t_aa[jm1])
            if aa == 20 or ta == 20:
                s_ij = f32(stop_pen)
            elif aa >= 20 or ta >= 20:
                s_ij = f32(-0.25)
            else:
                t3_raw = int(t_3di[jm1])
                rg = f32(rvq_lut[(t3_raw >> 5) & 7])
                s_evo = f32(b62[ta, aa]) + rg * (
                    f32(rvq_cb[0, r0[jm1], aa]) + f32(rvq_cb[1, r1[jm1], aa])
                    + f32(rvq_cb[2, r2[jm1], aa]) + f32(rvq_cb[3, r3[jm1], aa])
                )
                if al > 0.0:
                    t3_s = t3_raw & 0x1F
                    al_eff = min(f32(1.0), al * f32(_TCONF_SQRT_LUT[(t3_raw >> 5) & 7]))
                    s3_v = f32(float(q_3di_prof[i, t3_s]) * 0.0625) if has_prof else f32(m3di[q3, t3_s])
                    bi_v = f32(0.5 * (float(qbi) + float(t_bias_u8[jm1]) * 0.02)) if has_tb else qbi
                    s_ij = (f32(1.0) - al_eff) * s_evo + al_eff * (s3_v - bi_v)
                else:
                    s_ij = s_evo
            prev_m = f32(0.0); m_src = 1
            if i >= qs_step and H[i - qs_step, jm1] > prev_m:
                prev_m = H[i - qs_step, jm1]; m_src = 1
            if qs_step == 3 and i >= 2 and H[i - 2, jm1] - f32(fs) > prev_m:
                prev_m = H[i - 2, jm1] - f32(fs); m_src = 2
            if qs_step == 3 and i >= 4 and H[i - 4, jm1] - f32(fs) > prev_m:
                prev_m = H[i - 4, jm1] - f32(fs); m_src = 3
            m_val = prev_m + s_ij
            eo = H_prev - f32(go); ee = E_prev - f32(ge)
            e_val = ee if ee > eo else eo
            e_bit = 0x08 if ee > eo else 0x00
            E_prev = e_val
            i_bit = 0x00
            if i >= qs_step:
                io = H[i - qs_step, j] - f32(go); ie = I_m[i - qs_step, j] - f32(ge)
                i_val = ie if ie > io else io
                if ie > io:
                    i_bit = 0x10
            else:
                i_val = f32(-1e9)
            I_m[i, j] = i_val
            h_val = f32(0.0); code = 0
            if m_val > h_val:
                h_val = m_val; code = m_src
            if e_val > h_val:
                h_val = e_val; code = 4
            if i_val > h_val:
                h_val = i_val; code = 5
            H[i, j] = h_val; H_prev = h_val
            bt[i, j] = code | e_bit | i_bit
            if h_val > best:
                best = h_val; bi = i; bj = j
    if best <= 0.0 or bj == 0:
        return np.zeros(9, dtype=np.int32)
    ci, cj = bi, bj
    q_end = bi; t_end = bj - 1; q_start = bi; t_start = bj - 1
    alen = n_id = n_mm = n_go = n_fs = state = 0
    while ci >= 0 and cj >= 1:
        pk = int(bt[ci, cj])
        if state == 0:
            cd = pk & 0x07
            if cd == 0:
                break
            if cd <= 3:
                q_start = ci; t_start = cj - 1; alen += 1
                if q_aa[ci] == t_aa[cj - 1] and q_aa[ci] < 20:
                    n_id += 1
                else:
                    n_mm += 1
                if cd in (2, 3):
                    n_fs += 1; n_go += 1
                si = qs_step if cd == 1 else (2 if cd == 2 else 4)
                if ci < si or cj == 1:
                    break
                ci -= si; cj -= 1
            elif cd == 4:
                n_go += 1; state = 4
            else:
                n_go += 1; state = 5
        elif state == 4:
            q_start = ci; t_start = cj - 1; alen += 1
            if cj <= 1:
                break
            cj -= 1; state = 4 if (pk & 0x08) else 0
        else:
            q_start = ci; t_start = cj - 1; alen += 1
            if ci < qs_step:
                break
            ci -= qs_step; state = 5 if (pk & 0x10) else 0
    return np.array([q_start, q_end, t_start, t_end, alen, n_id, n_mm, n_go, n_fs], dtype=np.int32)


def test_griewank_linear_space_traceback_bit_for_bit_parity_across_all_regimes():
    """Verify 100% bit-identical 9-column output across single-strip (<=128), multi-strip (<=4096), and multi-superblock (>4096)."""
    rng = np.random.default_rng(20261223)
    lut = rvq_conf_scale_lut(0.6901, True)
    set_rvq_conf_lut(lut, device="cpu")
    rvq_cb = rng.normal(0.0, 0.12, size=(4, 16, 20)).astype(np.float32)

    cases = [
        (45, 40, 1, True, "basic"),
        (128, 90, 1, False, "exact_strip"),
        (220, 110, 1, False, "igap_across_strip128"),
        (420, 130, 3, True, "frameshift_multistrip"),
        (4096, 60, 1, False, "exact_super"),
        (8800, 320, 3, True, "cross_super_same_strip_igap"),
    ]
    for Lq, Lt, q_stride, is_joint, kind in cases:
        t_aa = rng.integers(0, 20, size=Lt, dtype=np.uint8)
        t_3di = (rng.integers(0, 20, size=Lt, dtype=np.uint8) | (rng.integers(0, 8, size=Lt, dtype=np.uint8) << 5)).astype(np.uint8)
        t_rvq = rng.integers(0, 65536, size=Lt, dtype=np.uint16)
        t_bias = rng.integers(0, 40, size=Lt, dtype=np.uint8)

        # High-penalty stop/mismatch background (aa=20) so planted homologous path with long affine gaps is uniquely optimal!
        q_aa = np.full(Lq, 20, dtype=np.uint8) if kind in ("igap_across_strip128", "cross_super_same_strip_igap") else rng.integers(0, 21, size=Lq, dtype=np.uint8)
        if kind == "igap_across_strip128":
            # Match t[0..50] at q[68..118], then 24-AA I-gap right across i=128 (118..142), then match t[50..110] at q[142..202]!
            q_aa[68:118] = t_aa[0:50]
            q_aa[142:202] = t_aa[50:110]
        elif kind == "cross_super_same_strip_igap":
            # Span sup=0 -> sup=1 -> sup=2, with an exact 4098-nt (1366-codon) I-gap jumping from (sup=2, stp=1, i=8340) to (sup=1, stp=1, i=4242), plus E-gap and +1/-1 frameshifts!
            pos = 3900  # sup=0, stp=30 -> crosses 4096 into sup=1, stp=1!
            for j in range(Lt):
                if 30 <= j < 36:
                    continue  # 6-AA E-gap deletion
                if j == 140:
                    pos += 3 * 1366  # jumps from ~4242 (sup=1, stp=1) to ~8340 (sup=2, stp=1) — identical stp=1 across superblocks!
                if pos >= Lq:
                    break
                q_aa[pos] = t_aa[j]
                pos += 2 if (j == 20) else (4 if (j == 60) else 3)
        elif q_stride == 1 and Lq >= Lt:
            st = (Lq - Lt) // 2
            q_aa[st : st + Lt] = t_aa
        elif q_stride == 3 and Lq >= 3 * Lt + 10:
            pos = max(0, Lq - 3 * Lt - 6)
            for j in range(Lt):
                q_aa[pos] = t_aa[j]
                pos += 2 if (j == Lt // 3) else (4 if (j == (2 * Lt) // 3) else 3)
                if pos >= Lq:
                    break

        q_3di = rng.integers(0, 20, size=Lq, dtype=np.uint8)
        q_alpha = (rng.uniform(0.2, 0.9, size=Lq).astype(np.float32) if is_joint else np.zeros(Lq, dtype=np.float32))
        q_bias = rng.uniform(-0.2, 0.2, size=Lq).astype(np.float32)
        q_prof = rng.integers(-32, 32, size=(Lq, 20), dtype=np.int8)

        go, ge, fs = (CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_FS_J) if is_joint else (CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_FS)
        if kind == "cross_super_same_strip_igap":
            ge = 0.05  # Low gap-extend so optimal SW path bridges 4098-nt I-gap from (sup=2, stp=1) directly to (sup=1, stp=1) AND 6-AA E-gap!

        ref = _reference_full_table_traceback(
            q_aa, q_3di, q_alpha, q_bias, t_aa, t_3di, t_rvq, t_bias,
            rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, go, ge, fs, CALIBRATED_STOP_PEN, q_stride, q_prof, lut,
        )
        q_off = np.array([0, Lq], dtype=np.int64)
        t_off = np.array([0, Lt], dtype=np.int64)
        pq = np.array([0], dtype=np.int32); pt = np.array([0], dtype=np.int32)
        po = np.array([0], dtype=np.int32); pl = np.array([Lq], dtype=np.int32)

        got_cpp = fsw3_traceback_batch_fast(
            pq, pt, po, pl, q_off, q_aa, q_3di, q_alpha, q_bias,
            t_off, t_aa, t_3di, t_rvq, t_bias, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            go, ge, fs, CALIBRATED_STOP_PEN, q_stride=q_stride, q_3di_prof_flat=q_prof,
        )[0]
        got_nb = fsw3_traceback_batch_numba(
            pq, pt, po, pl, q_off, q_aa, q_3di, q_alpha, q_bias,
            t_off, t_aa, t_3di, t_rvq, t_bias, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            go, ge, fs, CALIBRATED_STOP_PEN, q_stride, q_prof, lut,
        )[0]
        assert np.array_equal(got_cpp, ref), f"C++ mismatch on {(Lq, Lt, q_stride, is_joint)}: {got_cpp} != {ref}"
        assert np.array_equal(got_nb, ref), f"Numba mismatch on {(Lq, Lt, q_stride, is_joint)}: {got_nb} != {ref}"


def test_gotoh_gene_span_unifies_giant_orf1ab_intronic_genes_and_tandem_paralogs():
    """Verify retired 15k-nt cap:
      (1) 7,500-AA (22,500-nt) ORF1ab chains into 1 intact cluster (was chopped into 2 at 15,000 nt!).
      (2) 1,000-AA gene with 12 x 170-nt introns (5,040 nt) chains into 1 intact cluster.
      (3) 2 tandem copies of a 600-AA gene stay 2 separate clusters.
      (4) Stalled 40-AA repeat motif across 30 windows splits cleanly via Gotoh bound (< 3,000 nt).
    """
    t_lens = np.array([7500, 1000, 600, 40], dtype=np.int64)
    blk = SimpleNamespace(t_offsets=np.r_[0, np.cumsum(t_lens)])

    n1 = 42
    off1 = np.arange(n1, dtype=np.int32) * 525
    span1 = np.full(n1, 1050, dtype=np.int32)
    tr1 = np.zeros((n1, 9), dtype=np.int32)
    for w in range(n1):
        tr1[w] = [0, 1047, w * 175, min(7499, w * 175 + 349), 350, 300, 50, 0, 0]
    w1 = _compact.Windows(
        block=blk, si=np.zeros(n1, dtype=np.int32), target=np.zeros(n1, dtype=np.int32),
        off=off1, span=span1, ev=np.full(n1, 1e-80), bits=np.full(n1, 300.0, dtype=np.float32),
        joint=np.ones(n1, dtype=np.uint8), trace=tr1,
    )
    c1 = _compact.clusters(w1, max_targets=10)
    assert len(c1.winners) == 1 and len(c1.multi) == 1 and int(c1.length[0]) > 22000

    n2 = 13
    off2, span2, tr2 = [], [], []
    q_cur = 0; t_cur = 0
    for ex in range(n2):
        aa_ex = 77 if ex < 12 else 76
        nt_ex = aa_ex * 3
        off2.append(q_cur); span2.append(1050)
        tr2.append([0, nt_ex - 3, t_cur, t_cur + aa_ex - 1, aa_ex, aa_ex, 0, 0, 0])
        q_cur += nt_ex + 170
        t_cur += aa_ex
    w2 = _compact.Windows(
        block=blk, si=np.zeros(n2, dtype=np.int32), target=np.ones(n2, dtype=np.int32),
        off=np.array(off2, dtype=np.int32), span=np.array(span2, dtype=np.int32),
        ev=np.full(n2, 1e-30), bits=np.full(n2, 120.0, dtype=np.float32),
        joint=np.ones(n2, dtype=np.uint8), trace=np.array(tr2, dtype=np.int32),
    )
    c2 = _compact.clusters(w2, max_targets=10)
    assert len(c2.winners) == 1, f"12-intron gene fragmented into {len(c2.winners)} clusters!"

    off3 = np.array([0, 525, 1050, 2100, 2625, 3150], dtype=np.int32)
    tr3 = np.array([
        [0, 1047, 0, 349, 350, 300, 50, 0, 0],
        [0, 1047, 175, 524, 350, 300, 50, 0, 0],
        [0, 747, 350, 599, 250, 220, 30, 0, 0],
        [0, 1047, 0, 349, 350, 290, 60, 0, 0],
        [0, 1047, 175, 524, 350, 290, 60, 0, 0],
        [0, 747, 350, 599, 250, 210, 40, 0, 0],
    ], dtype=np.int32)
    w3 = _compact.Windows(
        block=blk, si=np.zeros(6, dtype=np.int32), target=np.full(6, 2, dtype=np.int32),
        off=off3, span=np.full(6, 1050, dtype=np.int32),
        ev=np.full(6, 1e-40), bits=np.full(6, 200.0, dtype=np.float32),
        joint=np.ones(6, dtype=np.uint8), trace=tr3,
    )
    c3 = _compact.clusters(w3, max_targets=10)
    assert len(c3.winners) == 2, f"Tandem paralogs merged/split wrong: {len(c3.winners)} != 2"

    n4 = 30
    tr4 = np.tile(np.array([[0, 597, 0, 39, 40, 35, 5, 0, 0]], dtype=np.int32), (n4, 1))
    w4 = _compact.Windows(
        block=blk, si=np.zeros(n4, dtype=np.int32), target=np.full(n4, 3, dtype=np.int32),
        off=np.arange(n4, dtype=np.int32) * 525, span=np.full(n4, 1050, dtype=np.int32),
        ev=np.full(n4, 1e-6), bits=np.full(n4, 45.0, dtype=np.float32),
        joint=np.ones(n4, dtype=np.uint8), trace=tr4,
    )
    c4 = _compact.clusters(w4, max_targets=10)
    assert len(c4.winners) >= 5, f"Stalled 40-AA repeat ran away: only {len(c4.winners)} clusters"


def test_e013_rvq_aware_gotoh_bound_and_stalled_prefix_span():
    """Verify exact RVQ-aware Gotoh bound >= 53.8 nt/AA (covering the 51,804 nt poly-W bound) & prefix t_span collapse."""
    from parallax import _compact
    # Synthetic worst-case RVQ codebook matching released W-W contribution (~5.93 nats)
    cb = np.zeros((4, 16, 20), dtype=np.float32)
    cb[:, 0, 18] = (5.929 - float(_compact.BLOSUM62_NATS[18, 18])) / 4.0
    nt_per_aa = _compact.gotoh_nt_per_target_aa(cb)
    assert nt_per_aa >= 53.8, f"Expected RVQ-aware Gotoh bound >= 53.8 nt/AA, got {nt_per_aa}"
    assert int(nt_per_aa * 1000) + 1050 > 51804

    # Stalled 40-AA repeat on a 36,000-AA target (Titin): running t_span stays 40 AA -> MUST split chain << 150 kb!
    n_w = 200
    t_offsets = np.array([0, 36_000], dtype=np.int64)
    blk = type("B", (), {"t_offsets": t_offsets})()
    off = np.arange(n_w, dtype=np.int32) * 300
    span = np.full(n_w, 300, dtype=np.int32)
    tr = np.zeros((n_w, 9), dtype=np.int32)
    tr[:, 0] = 0; tr[:, 1] = 297; tr[:, 2] = 0; tr[:, 3] = 39; tr[:, 4] = 40
    h = _compact.Windows(
        block=blk,
        si=np.zeros(n_w, dtype=np.int32),
        target=np.zeros(n_w, dtype=np.int32),
        off=off, span=span,
        ev=np.full(n_w, 1e-10, dtype=np.float64),
        bits=np.full(n_w, 60.0, dtype=np.float32),
        joint=np.ones(n_w, dtype=np.uint8),
        trace=tr,
    )
    cl = _compact.clusters(h, max_targets=500, rvq_cb=cb)
    assert cl is not None and len(cl.winners) > 10, f"Stalled 40-AA repeat was not split: len={len(cl.winners)}"
    max_cluster_len = int(cl.length.max()) if len(cl.length) else 300
    assert max_cluster_len <= 3600, f"Stalled 40-AA cluster grew to {max_cluster_len} nt (expected <= 3600 nt)"


def test_e013_tb_single_boundary_and_superblock_skipping_i_gap():
    """Verify exact bit-parity across TB_SINGLE (2048 -> 2049) & superblock-skipping I-gap (> 4096 rows)."""
    from parallax import dp, tables
    rng = np.random.default_rng(2026)
    b62 = np.ascontiguousarray(tables.BLOSUM62_NATS[:20, :20], dtype=np.float32)
    m3 = np.ascontiguousarray(tables.MAT3DI_NATS[:20, :20], dtype=np.float32)
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
    for Lq in (2048, 2049, 4200):
        Lt = 80
        q_aa = rng.integers(0, 20, size=Lq, dtype=np.uint8)
        t_aa = rng.integers(0, 20, size=Lt, dtype=np.uint8)
        # Plant strong anchors at start & end separated by a >4096-row query insertion (superblock-skipping I-gap!)
        for k in range(30):
            q_aa[k] = t_aa[k]
            q_aa[Lq - 30 + k] = t_aa[Lt - 30 + k]
        q_3d = np.zeros(Lq, dtype=np.uint8); t_3d = np.zeros(Lt, dtype=np.uint8)
        q_al = np.zeros(Lq, dtype=np.float32); q_bi = np.zeros(Lq, dtype=np.float32)
        t_rvq = np.zeros(Lt, dtype=np.uint16); t_bi = np.zeros(Lt, dtype=np.uint8)
        qo = np.array([0, Lq], dtype=np.int64); to = np.array([0, Lt], dtype=np.int64)
        tb_c = dp.fsw3_traceback_batch_fast(
            np.array([0], dtype=np.int32), np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32), np.array([Lq], dtype=np.int32),
            qo, q_aa, q_3d, q_al, q_bi, to, t_aa, t_3d, t_rvq, t_bi, rvq_cb, b62, m3,
            3.0, 0.001, 5.0, -2.0, q_stride=1,
        )
        r_nb = dp.fsw3_traceback_pair_numba(
            q_aa, q_3d, q_al, q_bi, t_aa, t_3d, t_rvq, t_bi, rvq_cb, b62, m3,
            3.0, 0.001, 5.0, -2.0, 1, np.empty((0, 20), dtype=np.int8),
        )
        assert tuple(int(x) for x in tb_c[0]) == tuple(int(x) for x in r_nb[1:])


def test_e013_traceback_vmhwm_sublinear_regression():
    """HEAD~1-failing memory regression test: 22,575 x 7,500 traceback VmHWM delta MUST stay < 85 MB
    (v0.15.1 full uint8 table allocates 169 MB; v0.16.0 2-level Griewank checkpoint TB uses ~25 MB!)."""
    import subprocess, sys
    code = r"""
import numpy as np
from parallax import dp, tables
def _hwm_mb():
    import os, resource, sys
    if os.path.isfile('/proc/self/status'):
        with open('/proc/self/status') as fh:
            for ln in fh:
                if ln.startswith('VmHWM:'):
                    return float(ln.split()[1]) / 1024.0
    ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return ru / (1024.0 * 1024.0) if sys.platform == 'darwin' else ru / 1024.0
Lq, Lt = 22575, 7500
q_aa = np.zeros(Lq, dtype=np.uint8); t_aa = np.zeros(Lt, dtype=np.uint8)
q_3d = np.zeros(Lq, dtype=np.uint8); t_3d = np.zeros(Lt, dtype=np.uint8)
q_al = np.zeros(Lq, dtype=np.float32); q_bi = np.zeros(Lq, dtype=np.float32)
t_rvq = np.zeros(Lt, dtype=np.uint16); t_bi = np.zeros(Lt, dtype=np.uint8)
rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
b62 = np.ascontiguousarray(tables.BLOSUM62_NATS[:20, :20], dtype=np.float32)
m3 = np.ascontiguousarray(tables.MAT3DI_NATS[:20, :20], dtype=np.float32)
qo = np.array([0, Lq], dtype=np.int64); to = np.array([0, Lt], dtype=np.int64)
h0 = _hwm_mb()
tb = dp.fsw3_traceback_batch_fast(
    np.array([0], dtype=np.int32), np.array([0], dtype=np.int32),
    np.array([0], dtype=np.int32), np.array([Lq], dtype=np.int32),
    qo, q_aa, q_3d, q_al, q_bi, to, t_aa, t_3d, t_rvq, t_bi, rvq_cb, b62, m3,
    3.5, 0.55, 5.0, -2.0, q_stride=3,
)
h1 = _hwm_mb()
print(f'DELTA_MB={h1-h0:.1f} ALEN={int(tb[0,4])}')
assert int(tb[0, 4]) > 7000
assert (h1 - h0) < 85.0, f'Traceback VmHWM grew {h1-h0:.1f} MB (expected < 85 MB with Griewank TB!)'
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, f"Subprocess failed:\n{r.stdout}\n{r.stderr}"
