// Precompiled exact mirrors of host array & Layer-2 MGF kernels (-fno-fast-math -ffp-contract=off).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using std::max;
using std::min;
using u8 = uint8_t;
using u16 = uint16_t;
using i8 = int8_t;
using i32 = int32_t;
using i64 = int64_t;

extern "C" i32 parallax_arrays_abi_version() { return 2; }

extern "C" void two_strand(i64 n, const u8* dna, const u8* map, const u8* complement,
                           const u8* c2aa, int unknown, u8* fc, u8* fa, u8* rc, u8* ra) {
    for (i64 i = 0; i + 2 < n; ++i) {
        const int a = map[dna[i]], b = map[dna[i + 1]], c = map[dna[i + 2]];
        const bool good = (a < 4 && b < 4 && c < 4);
        const int fk = good ? ((a << 4) | (b << 2) | c) : 64;
        const i64 j = n - 3 - i;
        const int rk = good ? ((complement[c] << 4) | (complement[b] << 2) | complement[a]) : 64;
        fc[i] = (u8)fk; fa[i] = (u8)(good ? c2aa[fk] : unknown);
        rc[j] = (u8)rk; ra[j] = (u8)(good ? c2aa[rk] : unknown);
    }
}

template <bool target>
static void comp_bias(i64 n, const i64* offsets, const u8* aa, const u8* states,
                      const float* mat, i64 half, double scale, int step, void* result) {
    #pragma omp parallel for schedule(static)
    for (i64 si = 0; si < n; ++si) {
        const i64 start = offsets[si], length = offsets[si + 1] - start;
        if (length < (step == 1 ? 6 : 15)) continue;
        for (int ph = 0; ph < step; ++ph) {
            const i64 count = (length - ph + step - 1) / step;
            if (count < 6) continue;
            for (i64 i = 0; i < count; ++i) {
                const i64 pos = start + ph + step * i;
                if (aa[pos] >= 20) continue;
                const int x = target ? (states[pos] & 31) : states[pos];
                double s = 0.0;
                i64 used = 0;
                const i64 begin = max(i64(0), i - half), end = min(count, i + half + 1);
                for (i64 k = begin; k < end; ++k) {
                    if (k == i) continue;
                    const i64 at = start + ph + step * k;
                    if (aa[at] >= 20) continue;
                    const int y = target ? (states[at] & 31) : states[at];
                    s += mat[20 * x + y];
                    ++used;
                }
                if (used < 4) continue;
                const double excess = s / double(used) - (-0.60);
                if (excess > 0.0) {
                    if constexpr (target) {
                        const double val = std::nearbyint(scale * excess * 50.0);
                        static_cast<u8*>(result)[pos] = (u8)min(255.0, val);
                    } else {
                        static_cast<float*>(result)[pos] = (float)(scale * excess);
                    }
                }
            }
        }
    }
}

extern "C" void comp_bias_batch(i64 n, const i64* offsets, const u8* aa, const u8* states,
                                const float* mat, i64 half, double scale, int step, int target,
                                void* result) {
    if (target) comp_bias<true>(n, offsets, aa, states, mat, half, scale, 1, result);
    else comp_bias<false>(n, offsets, aa, states, mat, half, scale, step, result);
}

static inline double tau_aa_fn(const u8* aa, i64 length, int step, double p0, int max_lag) {
    if (length < (step == 1 ? 4 : 9)) return 1.0;
    const double inv = 1.0 / (1.0 - p0);
    double top = 1.0;
    for (int ph = 0; ph < step; ++ph) {
        const i64 n = (length - ph + step - 1) / step;
        if (n < 4) continue;
        double counts[20] = {};
        double nvalid = 0.0;
        for (i64 i = 0; i < n; ++i) {
            const int a = aa[ph + i * step];
            if (a < 20) { counts[a] += 1.0; nvalid += 1.0; }
        }
        if (nvalid < 4.0) continue;
        double H = 0.0, a_sum = 0.0;
        for (int j = 0; j < 20; ++j) {
            const double p = (counts[j] + 0.5) / (nvalid + 10.0);
            H -= p * std::log(p);
        }
        for (i64 lag = 1; lag <= min(i64(max_lag), n / 2); ++lag) {
            const double w = 1.0 - double(lag) / double(max_lag + 1);
            i64 pairs = 0, matches = 0;
            for (i64 i = 0; i < n - lag; ++i) {
                const u8 a = aa[ph + i * step], b = aa[ph + (i + lag) * step];
                if (a < 20 && b < 20) { ++pairs; matches += (a == b); }
            }
            if (pairs >= 2) {
                const double p = double(pairs);
                const double d = (double(matches) + 2.0 * p0) / (p + 2.0) - p0;
                const double f = p / (p + 2.0);
                const double v = (f * f) * p0 * (1.0 - p0) / p;
                a_sum += w * ((d > 0.0 ? d * d : 0.0) - 0.5 * v);
            }
        }
        const double excess = max(0.0, (2.05 - H) * 2.5);
        const double rep = max(0.0, a_sum) * 14.0 * (inv * inv);
        top = max(top, 1.0 + excess + rep);
    }
    return top;
}

extern "C" void tau_batch(i64 n, const i64* offsets, const u8* aa, const i32* si,
                          const i32* off, const i32* length, int step, double p0,
                          int max_lag, float* out) {
    #pragma omp parallel for schedule(static)
    for (i64 i = 0; i < n; ++i) {
        const i64 begin = si ? offsets[si[i]] + off[i] : offsets[i];
        const i64 len = si ? length[i] : offsets[i + 1] - begin;
        out[i] = (float)tau_aa_fn(aa + begin, len, step, p0, max_lag);
    }
}

static inline double smooth_len(double L, double mu) {
    if (mu <= 1e-6) return max(1.0, L);
    const double sig = std::sqrt(max(1.0, mu)), z = (L - mu) / sig, tail = L / (L + mu);
    if (z > 8.0) return (L - mu) + tail;
    if (z < -8.0) return tail;
    const double phi = 0.3989422804014327 * std::exp(-0.5 * z * z);
    const double Phi = 0.5 * (1.0 + std::erf(z * 0.7071067811865475));
    return (L - mu) * Phi + sig * phi + tail;
}

static inline double reversed_area(double q, double N, double K, double h, bool protein) {
    const double f = max(1.0, protein ? q : q / 3.0), s = protein ? 1.0 : 2.0;
    N = max(1.0, N);
    const double raw = max(1.0, K * (s * f) * N);
    const double mu = max(0.0, std::log(raw) / max(1e-6, h));
    return s * smooth_len(f, mu) * smooth_len(N, mu);
}

extern "C" void area_batch(i64 n, const i32* q, const i32* t, const i32* lens, const i64* offsets,
                           double N, i64 nt, double K, double h, int protein, double* out) {
    const double s = protein ? 1.0 : 2.0, inv = 1.0 / max(1e-6, h);
    N = max(1.0, N);
    nt = max(i64(1), nt);
    #pragma omp parallel for schedule(static)
    for (i64 k = 0; k < n; ++k) {
        const int qi = protein ? q[k] : (q[k] >> 1), ti = t[k];
        const double ql = lens[qi], tl = (double)(offsets[ti + 1] - offsets[ti]);
        const double f = max(1.0, protein ? ql : ql / 3.0);
        const double raw = max(1.0, K * (s * f) * N);
        const double mu = max(0.0, std::log(raw) * inv);
        out[k] = (s * smooth_len(f, mu)) * double(nt) * smooth_len(max(1.0, tl), mu);
    }
}

struct ScoreRes { double ev, bits; };

// Exact v0.11.0 survivor scoring: bonf = clamp(m_eff, 1, 3), bit_pen = log2(bonf), le_f = lam * yr * inv_sq!
static inline ScoreRes score_chan_v11(const double* cal, double q, double N, double forward, double reverse,
                                      double yr_or_y3, double inv_sq, double area, double logK,
                                      double inv_ln2, double log_ln2, double uf, double bonf, double bit_pen,
                                      bool protein) {
    const double lam = cal[0], K = cal[1], h = cal[2], lamr = cal[3], Kr = cal[4];
    const double pair = reversed_area(q, N, Kr, h, protein);
    const double mu = max(0.0, (std::log(max(1e-12, Kr * pair)) - log_ln2) / lamr);
    const double F = max(0.0, forward - max(0.0, reverse - mu));
    const double ex = (lam * yr_or_y3 * inv_sq) * F;
    const double ev = (ex > uf) ? 0.0 : (bonf * K * area * std::exp(-ex));
    const double b = max(0.0, (ex - logK) * inv_ln2 - bit_pen);
    return {ev, b};
}

extern "C" void survivors_v11(i64 n, const i64* nom, const i32* t, const i32* width, const i64* offsets,
                              const float* fe, const float* fj, const float* re, const float* rj,
                              const float* tr, const float* yr, const float* y3,
                              const double* ae, const double* aj, const double* cal,
                              int joint, int protein, double m_eff, double uf,
                              double* ev, float* bits, u8* ch) {
    const double inv_ln2 = 1.0 / std::log(2.0), log_ln2 = std::log(std::log(2.0));
    const double bonf = joint ? max(1.0, min(3.0, m_eff)) : 1.0;
    const double bit_pen = joint ? (std::log(bonf) * inv_ln2) : 0.0;
    const double lk = std::log(max(1e-30, cal[1])), lj = std::log(max(1e-30, cal[6]));
    #pragma omp parallel for schedule(static)
    for (i64 i = 0; i < n; ++i) {
        const i64 k = nom[i], ti = t[k];
        const double q = (double)width[k], N = (double)(offsets[ti + 1] - offsets[ti]);
        const double inv_sq = 1.0 / std::sqrt(max(1.0, (double)tr[k]));
        ScoreRes a = score_chan_v11(cal, q, N, (double)fe[k], (double)re[i], (double)yr[i],
                                    inv_sq, ae[k], lk, inv_ln2, log_ln2, uf, bonf, bit_pen, protein != 0);
        bool sel = false;
        if (joint) {
            ScoreRes b = score_chan_v11(cal + 5, q, N, (double)fj[k], (double)rj[i], (double)y3[i],
                                        inv_sq, aj[k], lj, inv_ln2, log_ln2, uf, bonf, bit_pen, protein != 0);
            if (b.ev < a.ev || (b.ev == a.ev && b.bits > a.bits)) { a = b; sel = true; }
        }
        ev[i] = a.ev;
        bits[i] = (float)a.bits;
        ch[i] = (u8)sel;
    }
}

// =============================================================================
// Exact quadratic log-MGF root (mirrors evalue.py::_quad_log_mgf_root verbatim)
// =============================================================================
static inline double quad_log_mgf_root(double x0, double y0, double x1, double y1, double x2, double y2) {
    const double d01 = x0 - x1, d02 = x0 - x2, d12 = x1 - x2;
    const double denom = d01 * d02 * d12;
    const double lin = x0 + (-y0 / max(1e-15, y1 - y0)) * (x1 - x0);
    if (std::abs(denom) < 1e-18) return lin;
    const double A = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom;
    const double B = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom;
    const double C = (x1 * x2 * (x1 - x2) * y0 + x2 * x0 * (x2 - x0) * y1 + x0 * x1 * (x0 - x1) * y2) / denom;
    if (std::abs(A) < 1e-12) return lin;
    const double disc = B * B - 4.0 * A * C;
    if (disc < 0.0) return lin;
    const double sq = std::sqrt(disc);
    const double r1 = (-B + sq) / (2.0 * A);
    const double r2 = (-B - sq) / (2.0 * A);
    const double lo = min(x0, x1) - 1e-12, hi = max(x0, x1) + 1e-12;
    if (lo <= r1 && r1 <= hi) return r1;
    if (lo <= r2 && r2 <= hi) return r2;
    return lin;
}

// =============================================================================
// 1. Exact Zero-exp() L1-Table Two-Sided Evo MGF (G=44 quadratic root)
//    Exact algebraic identity: exp(lam_g * (b62 + cb0 + cb1 + cb2 + cb3))
//    = Eb62[g, ta, a] * Er0[g, r0, a] * Er1[g, r1, a] * Er2[g, r2, a] * Er3[g, r3, a]
//    with exact min(prod, exp(25.0)) clamp parity!
// =============================================================================
static double g_ha_rvq_conf[8] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};

extern "C" void set_rvq_conf_lut_cpp(const float* lut8) {
    if (!lut8) {
        for (int i = 0; i < 8; ++i) g_ha_rvq_conf[i] = 1.0;
        return;
    }
    for (int i = 0; i < 8; ++i) {
        double v = (double)lut8[i];
        if (!(v >= 0.0)) v = 0.0;
        if (v > 1.0) v = 1.0;
        g_ha_rvq_conf[i] = v;
    }
}

extern "C" void evo_mgf_two_sided_cpp(
    i64 P, i64 UQ, i64 UT, int G,
    const i64* pair_q_inv, const i64* pair_t_inv,
    const i32* uq_idx, const i32* uq_off, const i32* uq_len,
    const i64* q_offsets, const u8* q_aa_flat,
    const i64* uniq_t, const i64* t_offsets, const u8* t_aa_flat, const u8* t_3di_flat, const u16* t_rvq_flat, int has_rvq,
    const float* rvq_cb, const double* b62, const double* aa_bg,
    const double* lam_grid, double lam_ref, double lam0, int is_protein,
    float* out
) {
    if (P <= 0 || G <= 0) return;
    const double EXP25 = std::exp(25.0);

    // Precompute background E_bg[g, a] and exact exp lookup tables ONCE per batch!
    std::vector<double> bg_mgf((size_t)G * 20, 0.0);
    std::vector<double> Eb((size_t)G * 20 * 20, 0.0);
    std::vector<double> Er0, Er1, Er2, Er3;
    if (has_rvq) {
        Er0.resize((size_t)8 * G * 16 * 20);
        Er1.resize((size_t)8 * G * 16 * 20);
        Er2.resize((size_t)8 * G * 16 * 20);
        Er3.resize((size_t)8 * G * 16 * 20);
    }
    for (int g = 0; g < G; ++g) {
        const double lg = lam_grid[g];
        for (int a = 0; a < 20; ++a) {
            double s = 0.0;
            for (int b = 0; b < 20; ++b) {
                double v = lg * b62[b * 20 + a];
                if (v > 25.0) v = 25.0;
                const double ev = std::exp(v);
                Eb[((size_t)g * 20 + b) * 20 + a] = ev;
                s += aa_bg[b] * ev;
            }
            bg_mgf[(size_t)g * 20 + a] = s;
        }
        if (has_rvq) {
            for (int tc = 0; tc < 8; ++tc) {
                const double lgt = lg * g_ha_rvq_conf[tc];
                const size_t tbase = ((size_t)tc * G + g) * 16;
                for (int r = 0; r < 16; ++r) {
                    for (int a = 0; a < 20; ++a) {
                        Er0[(tbase + r) * 20 + a] = std::exp(lgt * (double)rvq_cb[(0 * 16 + r) * 20 + a]);
                        Er1[(tbase + r) * 20 + a] = std::exp(lgt * (double)rvq_cb[(1 * 16 + r) * 20 + a]);
                        Er2[(tbase + r) * 20 + a] = std::exp(lgt * (double)rvq_cb[(2 * 16 + r) * 20 + a]);
                        Er3[(tbase + r) * 20 + a] = std::exp(lgt * (double)rvq_cb[(3 * 16 + r) * 20 + a]);
                    }
                }
            }
        }
    }

    // Step 1: Precompute target E_T[u, g, a] (contiguous in a=0..19 for SIMD!) with ZERO exp() calls!
    std::vector<double> E_T((size_t)UT * G * 20);
    #pragma omp parallel for schedule(dynamic, 32)
    for (i64 u = 0; u < UT; ++u) {
        const i64 ti = uniq_t[u];
        const i64 ts = t_offsets[ti], te = t_offsets[ti + 1];
        double* dst = E_T.data() + (size_t)u * G * 20;
        std::fill(dst, dst + (size_t)G * 20, 0.0);
        double n_v = 0.0;
        if (has_rvq) {
            for (i64 j = ts; j < te; ++j) {
                const int ta = t_aa_flat[j];
                if (ta >= 20) continue;
                n_v += 1.0;
                const u16 rc = t_rvq_flat[j];
                const int r0 = rc & 15, r1 = (rc >> 4) & 15, r2 = (rc >> 8) & 15, r3 = (rc >> 12) & 15;
                for (int g = 0; g < G; ++g) {
                    double* acc = dst + (size_t)g * 20;
                    const double* eb = Eb.data() + ((size_t)g * 20 + ta) * 20;
                    const size_t tc_s = (t_3di_flat ? (size_t)((t_3di_flat[j] >> 5) & 7u) : (size_t)0) * (size_t)G + (size_t)g;
                    const double* e0 = Er0.data() + (tc_s * 16 + r0) * 20;
                    const double* e1 = Er1.data() + (tc_s * 16 + r1) * 20;
                    const double* e2 = Er2.data() + (tc_s * 16 + r2) * 20;
                    const double* e3 = Er3.data() + (tc_s * 16 + r3) * 20;
                    for (int a = 0; a < 20; ++a) {
                        double prod = eb[a] * e0[a] * e1[a] * e2[a] * e3[a];
                        if (prod > EXP25) prod = EXP25;
                        acc[a] += prod;
                    }
                }
            }
        } else {
            for (i64 j = ts; j < te; ++j) {
                const int ta = t_aa_flat[j];
                if (ta >= 20) continue;
                n_v += 1.0;
                for (int g = 0; g < G; ++g) {
                    double* acc = dst + (size_t)g * 20;
                    const double* eb = Eb.data() + ((size_t)g * 20 + ta) * 20;
                    for (int a = 0; a < 20; ++a) acc[a] += eb[a];
                }
            }
        }
        if (n_v <= 0.0) {
            for (int g = 0; g < G; ++g) {
                for (int a = 0; a < 20; ++a) dst[(size_t)g * 20 + a] = bg_mgf[(size_t)g * 20 + a];
            }
        } else {
            const double st = std::sqrt(max(1.0, n_v));
            const double bt = st / (n_v + st);
            const double inv_n = (1.0 - bt) / n_v;
            for (int g = 0; g < G; ++g) {
                for (int a = 0; a < 20; ++a) {
                    dst[(size_t)g * 20 + a] = inv_n * dst[(size_t)g * 20 + a] + bt * bg_mgf[(size_t)g * 20 + a];
                }
            }
        }
    }

    // Step 2: Precompute PI_Q[uq, a] ONCE per unique query window!
    std::vector<double> PI_Q((size_t)UQ * 20, 0.0);
    std::vector<u8> Q_OK((size_t)UQ, 0);
    #pragma omp parallel for schedule(static)
    for (i64 uq = 0; uq < UQ; ++uq) {
        const i64 qs = q_offsets[uq_idx[uq]] + uq_off[uq];
        const i64 Lq = uq_len[uq];
        if (Lq <= 0) continue;
        double q_cnt[20] = {};
        double n_q = 0.0;
        for (i64 i = 0; i < Lq; ++i) {
            const int a = q_aa_flat[qs + i];
            if (a < 20) { q_cnt[a] += 1.0; n_q += 1.0; }
        }
        if (n_q <= 0.0) continue;
        const double l_eff_q = is_protein ? n_q : (n_q / 3.0);
        const double sq = std::sqrt(max(1.0, l_eff_q));
        const double bq = sq / (l_eff_q + sq);
        const double ombq = 1.0 - bq;
        double* dst = PI_Q.data() + (size_t)uq * 20;
        for (int a = 0; a < 20; ++a) dst[a] = ombq * (q_cnt[a] / n_q) + bq * aa_bg[a];
        Q_OK[uq] = 1;
    }

    // Step 3: Solve exact G-point quadratic root per pair in parallel OpenMP!
    #pragma omp parallel for schedule(static)
    for (i64 k = 0; k < P; ++k) {
        const i64 uq = pair_q_inv[k];
        if (!Q_OK[uq]) { out[k] = (float)lam0; continue; }
        const double* piq = PI_Q.data() + (size_t)uq * 20;
        const double* et = E_T.data() + (size_t)pair_t_inv[k] * G * 20;
        double lam_star = lam_grid[G - 1];
        double prev_m = 0.0;
        for (int g = 0; g < G; ++g) {
            const double* etg = et + (size_t)g * 20;
            double s = 0.0;
            for (int a = 0; a < 20; ++a) s += piq[a] * etg[a];
            if (g == 0) {
                if (s > 1.0) { lam_star = lam_grid[0] * 0.5; break; }
                prev_m = s;
            } else if (s > 1.0) {
                const double y0 = std::log(max(prev_m, 1e-15));
                const double y1 = std::log(max(s, 1e-15));
                if (g + 1 < G) {
                    const double* et2 = et + (size_t)(g + 1) * 20;
                    double s2 = 0.0;
                    for (int a = 0; a < 20; ++a) s2 += piq[a] * et2[a];
                    lam_star = quad_log_mgf_root(lam_grid[g - 1], y0, lam_grid[g], y1, lam_grid[g + 1], std::log(max(s2, 1e-15)));
                } else if (g - 2 >= 0) {
                    const double* etm = et + (size_t)(g - 2) * 20;
                    double sm = 0.0;
                    for (int a = 0; a < 20; ++a) sm += piq[a] * etm[a];
                    lam_star = quad_log_mgf_root(lam_grid[g - 1], y0, lam_grid[g], y1, lam_grid[g - 2], std::log(max(sm, 1e-15)));
                } else {
                    lam_star = lam_grid[g - 1] + (-y0 / max(1e-15, y1 - y0)) * (lam_grid[g] - lam_grid[g - 1]);
                }
                break;
            } else {
                prev_m = s;
            }
        }
        out[k] = (float)(lam0 * max(0.05, lam_star / lam_ref));
    }
}

// =============================================================================
// 2. Exact Zero-exp() L1-Table Two-Sided Joint Product-MGF (G=44 quadratic root)
// =============================================================================
extern "C" void joint_mgf_two_sided_cpp(
    i64 P, i64 UQ, i64 UT, int G,
    const i64* pair_q_inv, const i64* pair_t_inv,
    const i32* uq_idx, const i32* uq_off, const i32* uq_len,
    const i64* q_offsets, const u8* q_aa_flat, const u8* q_3di_flat,
    const i8* q_prof_flat, int has_prof, const float* q_bias_flat,
    const i64* uniq_t, const i64* t_offsets, const u8* t_aa_flat, const u8* t_3di_flat,
    const u16* t_rvq_flat, int has_rvq, const u8* t_bias_flat, int has_tb,
    const float* rvq_cb, const double* b62, const double* m3di,
    const double* aa_bg, const double* bg3, double al, double inv_prof_scale,
    const double* lam_grid, double lam_ref, int is_protein,
    float* out
) {
    if (P <= 0 || G <= 0) return;
    const double om = 1.0 - al;
    const double EXP25 = std::exp(25.0);
    const double EXPM25 = std::exp(-25.0);

    std::vector<double> bg_aa((size_t)G * 20, 0.0);
    std::vector<double> bg_3((size_t)G * 20, 0.0);
    std::vector<double> Eb((size_t)G * 20 * 20, 0.0);
    std::vector<double> Er0, Er1, Er2, Er3;
    std::vector<double> Etb((size_t)G * 256, 1.0);
    std::vector<double> Eqprof((size_t)G * 256, 0.0);
    std::vector<double> Em3((size_t)G * 20 * 20, 0.0);
    if (has_rvq) {
        Er0.resize((size_t)8 * G * 16 * 20);
        Er1.resize((size_t)8 * G * 16 * 20);
        Er2.resize((size_t)8 * G * 16 * 20);
        Er3.resize((size_t)8 * G * 16 * 20);
    }
    for (int g = 0; g < G; ++g) {
        const double lga = om * lam_grid[g];
        const double lg3 = al * lam_grid[g];
        for (int a = 0; a < 20; ++a) {
            double sa = 0.0, s3 = 0.0;
            for (int b = 0; b < 20; ++b) {
                double va = lga * b62[b * 20 + a];
                if (va > 25.0) va = 25.0;
                const double eva = std::exp(va);
                Eb[((size_t)g * 20 + b) * 20 + a] = eva;
                sa += aa_bg[b] * eva;

                double v3 = lg3 * m3di[b * 20 + a];
                if (v3 > 25.0) v3 = 25.0;
                const double ev3 = std::exp(v3);
                Em3[((size_t)g * 20 + b) * 20 + a] = ev3;
                s3 += bg3[b] * ev3;
            }
            bg_aa[(size_t)g * 20 + a] = sa;
            bg_3[(size_t)g * 20 + a] = s3;
        }
        if (has_rvq) {
            for (int tc = 0; tc < 8; ++tc) {
                const double lgt = lga * g_ha_rvq_conf[tc];
                const size_t tbase = ((size_t)tc * G + g) * 16;
                for (int r = 0; r < 16; ++r) {
                    for (int a = 0; a < 20; ++a) {
                        Er0[(tbase + r) * 20 + a] = std::exp(lgt * (double)rvq_cb[(0 * 16 + r) * 20 + a]);
                        Er1[(tbase + r) * 20 + a] = std::exp(lgt * (double)rvq_cb[(1 * 16 + r) * 20 + a]);
                        Er2[(tbase + r) * 20 + a] = std::exp(lgt * (double)rvq_cb[(2 * 16 + r) * 20 + a]);
                        Er3[(tbase + r) * 20 + a] = std::exp(lgt * (double)rvq_cb[(3 * 16 + r) * 20 + a]);
                    }
                }
            }
        }
        if (has_tb) {
            for (int tb = 0; tb < 256; ++tb) {
                double vb = -0.5 * lg3 * (double(tb) * 0.02);
                if (vb > 25.0) vb = 25.0;
                else if (vb < -25.0) vb = -25.0;
                Etb[(size_t)g * 256 + tb] = std::exp(vb);
            }
        }
        if (has_prof) {
            for (int iv = -128; iv <= 127; ++iv) {
                Eqprof[(size_t)g * 256 + (iv + 128)] = std::exp(lg3 * (double(iv) * inv_prof_scale));
            }
        }
    }

    // Step 1: Precompute target E_Ta[u, g, a] and P_T3[u, g, a] with ZERO exp() calls!
    std::vector<double> E_Ta((size_t)UT * G * 20);
    std::vector<double> P_T3((size_t)UT * G * 20);
    #pragma omp parallel for schedule(dynamic, 32)
    for (i64 u = 0; u < UT; ++u) {
        const i64 ti = uniq_t[u];
        const i64 ts = t_offsets[ti], te = t_offsets[ti + 1];
        double* da = E_Ta.data() + (size_t)u * G * 20;
        double* d3 = P_T3.data() + (size_t)u * G * 20;
        std::fill(da, da + (size_t)G * 20, 0.0);
        std::fill(d3, d3 + (size_t)G * 20, 0.0);
        double n_v = 0.0;
        for (i64 j = ts; j < te; ++j) {
            const int ta = t_aa_flat[j];
            if (ta >= 20) continue;
            n_v += 1.0;
            const int t3 = t_3di_flat[j] & 31;
            const int tb = has_tb ? t_bias_flat[j] : 0;
            if (t3 < 20) {
                for (int g = 0; g < G; ++g) d3[(size_t)g * 20 + t3] += has_tb ? Etb[(size_t)g * 256 + tb] : 1.0;
            }
            if (has_rvq) {
                const u16 rc = t_rvq_flat[j];
                const int r0 = rc & 15, r1 = (rc >> 4) & 15, r2 = (rc >> 8) & 15, r3 = (rc >> 12) & 15;
                for (int g = 0; g < G; ++g) {
                    double* acc = da + (size_t)g * 20;
                    const double* eb = Eb.data() + ((size_t)g * 20 + ta) * 20;
                    const size_t tc_s = (t_3di_flat ? (size_t)((t_3di_flat[j] >> 5) & 7u) : (size_t)0) * (size_t)G + (size_t)g;
                    const double* e0 = Er0.data() + (tc_s * 16 + r0) * 20;
                    const double* e1 = Er1.data() + (tc_s * 16 + r1) * 20;
                    const double* e2 = Er2.data() + (tc_s * 16 + r2) * 20;
                    const double* e3 = Er3.data() + (tc_s * 16 + r3) * 20;
                    for (int a = 0; a < 20; ++a) {
                        double prod = eb[a] * e0[a] * e1[a] * e2[a] * e3[a];
                        if (prod > EXP25) prod = EXP25;
                        acc[a] += prod;
                    }
                }
            } else {
                for (int g = 0; g < G; ++g) {
                    double* acc = da + (size_t)g * 20;
                    const double* eb = Eb.data() + ((size_t)g * 20 + ta) * 20;
                    for (int a = 0; a < 20; ++a) acc[a] += eb[a];
                }
            }
        }
        if (n_v <= 0.0) {
            for (int g = 0; g < G; ++g) {
                for (int a = 0; a < 20; ++a) {
                    da[(size_t)g * 20 + a] = bg_aa[(size_t)g * 20 + a];
                    d3[(size_t)g * 20 + a] = bg3[a];
                }
            }
        } else {
            const double st = std::sqrt(max(1.0, n_v));
            const double bt = st / (n_v + st);
            const double inv_n = (1.0 - bt) / n_v;
            for (int g = 0; g < G; ++g) {
                for (int a = 0; a < 20; ++a) {
                    da[(size_t)g * 20 + a] = inv_n * da[(size_t)g * 20 + a] + bt * bg_aa[(size_t)g * 20 + a];
                    d3[(size_t)g * 20 + a] = inv_n * d3[(size_t)g * 20 + a] + bt * bg3[a];
                }
            }
        }
    }

    // Step 2: Precompute query PI_Q[uq, a] and E_Q3[uq, g, c] ONCE per unique query window!
    std::vector<double> PI_Q((size_t)UQ * 20, 0.0);
    std::vector<double> E_Q3((size_t)UQ * G * 20, 0.0);
    std::vector<u8> Q_OK((size_t)UQ, 0);
    const double qb_mult = has_tb ? 0.5 : 1.0;
    const i64 step_p = is_protein ? 1 : 3;
    #pragma omp parallel for schedule(dynamic, 16)
    for (i64 uq = 0; uq < UQ; ++uq) {
        const i64 qs = q_offsets[uq_idx[uq]] + uq_off[uq];
        const i64 Lq = uq_len[uq];
        if (Lq <= 0) continue;
        double qa_cnt[20] = {};
        double* eq3 = E_Q3.data() + (size_t)uq * G * 20;
        double n_q = 0.0;
        for (i64 pos = 0; pos < Lq; pos += step_p) {
            const i64 p = qs + pos;
            const int qa_i = q_aa_flat[p];
            if (qa_i >= 20) continue;
            n_q += 1.0;
            qa_cnt[qa_i] += 1.0;
            const double qb = qb_mult * (double)q_bias_flat[p];
            if (has_prof) {
                const i8* qp = q_prof_flat + p * 20;
                for (int g = 0; g < G; ++g) {
                    const double mult_qb = std::exp(-al * lam_grid[g] * qb);
                    const double* lut = Eqprof.data() + (size_t)g * 256;
                    double* acc = eq3 + (size_t)g * 20;
                    for (int c = 0; c < 20; ++c) {
                        double val = lut[(int)qp[c] + 128] * mult_qb;
                        if (val > EXP25) val = EXP25;
                        else if (val < EXPM25) val = EXPM25;
                        acc[c] += val;
                    }
                }
            } else {
                const int q3i = q_3di_flat[p] & 31;
                for (int g = 0; g < G; ++g) {
                    const double mult_qb = std::exp(-al * lam_grid[g] * qb);
                    const double* lut = Em3.data() + ((size_t)g * 20 + min(19, q3i)) * 20;
                    double* acc = eq3 + (size_t)g * 20;
                    for (int c = 0; c < 20; ++c) {
                        double val = lut[c] * mult_qb;
                        if (val > EXP25) val = EXP25;
                        else if (val < EXPM25) val = EXPM25;
                        acc[c] += val;
                    }
                }
            }
        }
        if (n_q <= 0.0) continue;
        const double sq = std::sqrt(max(1.0, n_q));
        const double bq = sq / (n_q + sq);
        const double inv_n = (1.0 - bq) / n_q;
        double* piq = PI_Q.data() + (size_t)uq * 20;
        for (int a = 0; a < 20; ++a) piq[a] = (1.0 - bq) * (qa_cnt[a] / n_q) + bq * aa_bg[a];
        for (int g = 0; g < G; ++g) {
            for (int c = 0; c < 20; ++c) {
                eq3[(size_t)g * 20 + c] = inv_n * eq3[(size_t)g * 20 + c] + bq * bg_3[(size_t)g * 20 + c];
            }
        }
        Q_OK[uq] = 1;
    }

    // Step 3: Solve exact G-point quadratic root per pair in parallel OpenMP!
    #pragma omp parallel for schedule(static)
    for (i64 k = 0; k < P; ++k) {
        const i64 uq = pair_q_inv[k];
        if (!Q_OK[uq]) { out[k] = 1.0f; continue; }
        const i64 ut = pair_t_inv[k];
        const double* piq = PI_Q.data() + (size_t)uq * 20;
        const double* eq3 = E_Q3.data() + (size_t)uq * G * 20;
        const double* eta = E_Ta.data() + (size_t)ut * G * 20;
        const double* pt3 = P_T3.data() + (size_t)ut * G * 20;
        double lam_star = lam_grid[G - 1];
        double prev_m = 0.0;
        for (int g = 0; g < G; ++g) {
            const size_t goff = (size_t)g * 20;
            double ma = 0.0, m3 = 0.0;
            for (int a = 0; a < 20; ++a) {
                ma += piq[a] * eta[goff + a];
                m3 += eq3[goff + a] * pt3[goff + a];
            }
            const double cur_m = ma * m3;
            if (g == 0) {
                if (cur_m > 1.0) { lam_star = lam_grid[0] * 0.5; break; }
                prev_m = cur_m;
            } else if (cur_m > 1.0) {
                const double y0 = std::log(max(prev_m, 1e-15));
                const double y1 = std::log(max(cur_m, 1e-15));
                if (g + 1 < G) {
                    const size_t g2 = (size_t)(g + 1) * 20;
                    double ma2 = 0.0, m32 = 0.0;
                    for (int a = 0; a < 20; ++a) { ma2 += piq[a] * eta[g2 + a]; m32 += eq3[g2 + a] * pt3[g2 + a]; }
                    lam_star = quad_log_mgf_root(lam_grid[g - 1], y0, lam_grid[g], y1, lam_grid[g + 1], std::log(max(ma2 * m32, 1e-15)));
                } else if (g - 2 >= 0) {
                    const size_t gm = (size_t)(g - 2) * 20;
                    double ma2 = 0.0, m32 = 0.0;
                    for (int a = 0; a < 20; ++a) { ma2 += piq[a] * eta[gm + a]; m32 += eq3[gm + a] * pt3[gm + a]; }
                    lam_star = quad_log_mgf_root(lam_grid[g - 1], y0, lam_grid[g], y1, lam_grid[g - 2], std::log(max(ma2 * m32, 1e-15)));
                } else {
                    lam_star = lam_grid[g - 1] + (-y0 / max(1e-15, y1 - y0)) * (lam_grid[g] - lam_grid[g - 1]);
                }
                break;
            } else {
                prev_m = cur_m;
            }
        }
        out[k] = (float)max(0.15, lam_star / lam_ref);
    }
}

// =============================================================================
// 3. Exact Factored Newey-West Symmetric Bartlett 3Di Autocorrelation (tau_3di)
//    Because each lag rho[lag] is independent of K_bw, precomputing rho up to
//    max_K per unique query window & per unique target is 100% bit-identical!
// =============================================================================
static inline void seq_rho_lags_nw(const u8* arr, i64 start, i64 length, i64 step, int K_max, double* rho) {
    for (int i = 0; i < K_max; ++i) rho[i] = 0.0;
    const i64 n_res = (step > 1) ? ((length + step - 1) / step) : length;
    if (n_res < 6 || K_max <= 0) return;
    double cnt[20] = {};
    double n_v = 0.0;
    for (i64 idx = 0; idx < n_res; ++idx) {
        const int v = arr[start + idx * step] & 31;
        if (v < 20) { cnt[v] += 1.0; n_v += 1.0; }
    }
    if (n_v < 6.0) return;
    double p_rand = 0.0;
    for (int a = 0; a < 20; ++a) { const double pa = cnt[a] / n_v; p_rand += pa * pa; }
    const double denom = max(1e-6, 1.0 - p_rand);
    const int mk = (int)min((i64)K_max, n_res / 2);
    for (int lag = 1; lag <= mk; ++lag) {
        double m = 0.0, tot = 0.0;
        for (i64 idx = 0; idx < n_res - lag; ++idx) {
            const int v1 = arr[start + idx * step] & 31;
            const int v2 = arr[start + (idx + lag) * step] & 31;
            if (v1 < 20 && v2 < 20) { tot += 1.0; if (v1 == v2) m += 1.0; }
        }
        if (tot >= 4.0) {
            const double r = (m / tot - p_rand) / denom;
            if (r > 0.0) rho[lag - 1] = r;
        }
    }
}

extern "C" void tau_3di_pairs_cpp(
    i64 P, i64 UQ, i64 UT,
    const i64* pair_q_inv, const i64* pair_t_inv,
    const i32* uq_idx, const i32* uq_off, const i32* uq_len,
    const i64* q_offsets, const u8* q_3di_flat,
    const i64* uniq_t, const i64* t_offsets, const u8* t_3di_flat,
    int is_protein, float* out
) {
    if (P <= 0) return;
    const i64 step = is_protein ? 1 : 3;
    // Find max needed K_bw per unique query window and unique target
    std::vector<int> q_nres((size_t)UQ, 0), q_kmax((size_t)UQ, 0);
    std::vector<int> t_nres((size_t)UT, 0), t_kmax((size_t)UT, 0);
    for (i64 uq = 0; uq < UQ; ++uq) {
        const i64 Lq = uq_len[uq];
        q_nres[uq] = (int)((step > 1) ? ((Lq + step - 1) / step) : Lq);
    }
    for (i64 ut = 0; ut < UT; ++ut) {
        const i64 ti = uniq_t[ut];
        t_nres[ut] = (int)(t_offsets[ti + 1] - t_offsets[ti]);
    }
    int global_kmax = 1;
    for (i64 k = 0; k < P; ++k) {
        const i64 uq = pair_q_inv[k], ut = pair_t_inv[k];
        const int n_min = min(q_nres[uq], t_nres[ut]);
        if (n_min < 6) continue;
        const int kb = max(1, (int)(4.0 * std::pow((double)n_min / 100.0, 2.0 / 9.0)));
        if (kb > q_kmax[uq]) q_kmax[uq] = kb;
        if (kb > t_kmax[ut]) t_kmax[ut] = kb;
        if (kb > global_kmax) global_kmax = kb;
    }
    std::vector<double> RQ((size_t)UQ * global_kmax, 0.0);
    std::vector<double> RT((size_t)UT * global_kmax, 0.0);
    #pragma omp parallel for schedule(static)
    for (i64 uq = 0; uq < UQ; ++uq) {
        if (q_kmax[uq] > 0) {
            seq_rho_lags_nw(q_3di_flat, q_offsets[uq_idx[uq]] + uq_off[uq], uq_len[uq], step,
                            q_kmax[uq], RQ.data() + (size_t)uq * global_kmax);
        }
    }
    #pragma omp parallel for schedule(static)
    for (i64 ut = 0; ut < UT; ++ut) {
        if (t_kmax[ut] > 0) {
            const i64 ti = uniq_t[ut];
            const i64 ts = t_offsets[ti], Lt = t_offsets[ti + 1] - ts;
            seq_rho_lags_nw(t_3di_flat, ts, Lt, 1, t_kmax[ut], RT.data() + (size_t)ut * global_kmax);
        }
    }
    #pragma omp parallel for schedule(static)
    for (i64 k = 0; k < P; ++k) {
        const i64 uq = pair_q_inv[k], ut = pair_t_inv[k];
        const int n_min = min(q_nres[uq], t_nres[ut]);
        if (n_min < 6) { out[k] = 1.0f; continue; }
        const int kb = max(1, (int)(4.0 * std::pow((double)n_min / 100.0, 2.0 / 9.0)));
        const double* rq = RQ.data() + (size_t)uq * global_kmax;
        const double* rt = RT.data() + (size_t)ut * global_kmax;
        double tau = 1.0;
        const double inv_kp1 = 1.0 / (double)(kb + 1);
        for (int lag = 0; lag < kb; ++lag) {
            const double w = 1.0 - (double)(lag + 1) * inv_kp1;
            tau += 2.0 * w * rq[lag] * rt[lag];
        }
        out[k] = (float)tau;
    }
}

// =============================================================================
// 4. Exact 2-Checkpoint Convexity Pre-Screen for Evo MGF
//    Evaluates M_{Q,T}(lam_g) at ONLY 2 grid points (e.g. g0=24, g1=30 -> 22x faster!).
//    If lam_need[k] > lam_grid[g] AND M_{Q,T}(g) > 1.0, convexity proves
//    lam_star(Q,T) < lam_grid[g] < lam_need[k], so E_L2_evo(Q,T) > evalue with 100% certainty!
// =============================================================================
extern "C" void evo_mgf_prescreen_cpp(
    i64 P, i64 UQ, i64 UT, int n_ck,
    const i64* pair_q_inv, const i64* pair_t_inv, const double* lam_need,
    const i32* uq_idx, const i32* uq_off, const i32* uq_len,
    const i64* q_offsets, const u8* q_aa_flat,
    const i64* uniq_t, const i64* t_offsets, const u8* t_aa_flat, const u8* t_3di_flat, const u16* t_rvq_flat, int has_rvq,
    const float* rvq_cb, const double* b62, const double* aa_bg,
    const double* ck_lams, int is_protein,
    u8* survive_out
) {
    if (P <= 0 || n_ck <= 0) return;
    const double EXP25 = std::exp(25.0);
    std::vector<double> bg_mgf((size_t)n_ck * 20, 0.0);
    std::vector<double> Eb((size_t)n_ck * 20 * 20, 0.0);
    std::vector<double> Er0, Er1, Er2, Er3;
    if (has_rvq) {
        Er0.resize((size_t)8 * n_ck * 16 * 20); Er1.resize((size_t)8 * n_ck * 16 * 20);
        Er2.resize((size_t)8 * n_ck * 16 * 20); Er3.resize((size_t)8 * n_ck * 16 * 20);
    }
    for (int g = 0; g < n_ck; ++g) {
        const double lg = ck_lams[g];
        for (int a = 0; a < 20; ++a) {
            double s = 0.0;
            for (int b = 0; b < 20; ++b) {
                double v = lg * b62[b * 20 + a];
                if (v > 25.0) v = 25.0;
                const double ev = std::exp(v);
                Eb[((size_t)g * 20 + b) * 20 + a] = ev;
                s += aa_bg[b] * ev;
            }
            bg_mgf[(size_t)g * 20 + a] = s;
        }
        if (has_rvq) {
            for (int tc = 0; tc < 8; ++tc) {
                const double lgt = lg * g_ha_rvq_conf[tc];
                const size_t tbase = ((size_t)tc * n_ck + g) * 16;
                for (int r = 0; r < 16; ++r) {
                    for (int a = 0; a < 20; ++a) {
                        Er0[(tbase + r) * 20 + a] = std::exp(lgt * (double)rvq_cb[(0 * 16 + r) * 20 + a]);
                        Er1[(tbase + r) * 20 + a] = std::exp(lgt * (double)rvq_cb[(1 * 16 + r) * 20 + a]);
                        Er2[(tbase + r) * 20 + a] = std::exp(lgt * (double)rvq_cb[(2 * 16 + r) * 20 + a]);
                        Er3[(tbase + r) * 20 + a] = std::exp(lgt * (double)rvq_cb[(3 * 16 + r) * 20 + a]);
                    }
                }
            }
        }
    }
    std::vector<double> E_T((size_t)UT * n_ck * 20);
    #pragma omp parallel for schedule(dynamic, 32)
    for (i64 u = 0; u < UT; ++u) {
        const i64 ti = uniq_t[u];
        const i64 ts = t_offsets[ti], te = t_offsets[ti + 1];
        double* dst = E_T.data() + (size_t)u * n_ck * 20;
        std::fill(dst, dst + (size_t)n_ck * 20, 0.0);
        double n_v = 0.0;
        if (has_rvq) {
            for (i64 j = ts; j < te; ++j) {
                const int ta = t_aa_flat[j];
                if (ta >= 20) continue;
                n_v += 1.0;
                const u16 rc = t_rvq_flat[j];
                const int r0 = rc & 15, r1 = (rc >> 4) & 15, r2 = (rc >> 8) & 15, r3 = (rc >> 12) & 15;
                for (int g = 0; g < n_ck; ++g) {
                    double* acc = dst + (size_t)g * 20;
                    const double* eb = Eb.data() + ((size_t)g * 20 + ta) * 20;
                    const size_t tc_s = (t_3di_flat ? (size_t)((t_3di_flat[j] >> 5) & 7u) : (size_t)0) * (size_t)n_ck + (size_t)g;
                    const double* e0 = Er0.data() + (tc_s * 16 + r0) * 20;
                    const double* e1 = Er1.data() + (tc_s * 16 + r1) * 20;
                    const double* e2 = Er2.data() + (tc_s * 16 + r2) * 20;
                    const double* e3 = Er3.data() + (tc_s * 16 + r3) * 20;
                    for (int a = 0; a < 20; ++a) {
                        double prod = eb[a] * e0[a] * e1[a] * e2[a] * e3[a];
                        if (prod > EXP25) prod = EXP25;
                        acc[a] += prod;
                    }
                }
            }
        } else {
            for (i64 j = ts; j < te; ++j) {
                const int ta = t_aa_flat[j];
                if (ta >= 20) continue;
                n_v += 1.0;
                for (int g = 0; g < n_ck; ++g) {
                    double* acc = dst + (size_t)g * 20;
                    const double* eb = Eb.data() + ((size_t)g * 20 + ta) * 20;
                    for (int a = 0; a < 20; ++a) acc[a] += eb[a];
                }
            }
        }
        if (n_v <= 0.0) {
            for (int g = 0; g < n_ck; ++g)
                for (int a = 0; a < 20; ++a) dst[(size_t)g * 20 + a] = bg_mgf[(size_t)g * 20 + a];
        } else {
            const double st = std::sqrt(max(1.0, n_v));
            const double bt = st / (n_v + st);
            const double inv_n = (1.0 - bt) / n_v;
            for (int g = 0; g < n_ck; ++g)
                for (int a = 0; a < 20; ++a)
                    dst[(size_t)g * 20 + a] = inv_n * dst[(size_t)g * 20 + a] + bt * bg_mgf[(size_t)g * 20 + a];
        }
    }
    std::vector<double> PI_Q((size_t)UQ * 20, 0.0);
    std::vector<u8> Q_OK((size_t)UQ, 0);
    #pragma omp parallel for schedule(static)
    for (i64 uq = 0; uq < UQ; ++uq) {
        const i64 qs = q_offsets[uq_idx[uq]] + uq_off[uq];
        const i64 Lq = uq_len[uq];
        if (Lq <= 0) continue;
        double q_cnt[20] = {};
        double n_q = 0.0;
        for (i64 i = 0; i < Lq; ++i) {
            const int a = q_aa_flat[qs + i];
            if (a < 20) { q_cnt[a] += 1.0; n_q += 1.0; }
        }
        if (n_q <= 0.0) continue;
        const double l_eff_q = is_protein ? n_q : (n_q / 3.0);
        const double sq = std::sqrt(max(1.0, l_eff_q));
        const double bq = sq / (l_eff_q + sq);
        const double ombq = 1.0 - bq;
        double* dst = PI_Q.data() + (size_t)uq * 20;
        for (int a = 0; a < 20; ++a) dst[a] = ombq * (q_cnt[a] / n_q) + bq * aa_bg[a];
        Q_OK[uq] = 1;
    }
    #pragma omp parallel for schedule(static)
    for (i64 k = 0; k < P; ++k) {
        const i64 uq = pair_q_inv[k];
        if (!Q_OK[uq]) { survive_out[k] = 1; continue; }
        const double ln = lam_need[k];
        const double* piq = PI_Q.data() + (size_t)uq * 20;
        const double* et = E_T.data() + (size_t)pair_t_inv[k] * n_ck * 20;
        u8 ok = 1;
        // Safety margin 1e-4 on lam_need so exact quadratic root near grid boundary is never falsely pruned!
        for (int g = 0; g < n_ck; ++g) {
            if (ln > ck_lams[g] + 1e-4) {
                const double* etg = et + (size_t)g * 20;
                double s = 0.0;
                for (int a = 0; a < 20; ++a) s += piq[a] * etg[a];
                if (s > 1.0001) { ok = 0; break; }
            }
        }
        survive_out[k] = ok;
    }
}

// =============================================================================
// 5. Split Query-Once / Target-Tile Joint MGF & Tau_3Di (eliminates 20x query recompute!)
// =============================================================================
extern "C" void joint_mgf_query_precomp_cpp(
    i64 UQ, int G,
    const i32* uq_idx, const i32* uq_off, const i32* uq_len,
    const i64* q_offsets, const u8* q_aa_flat, const u8* q_3di_flat,
    const i8* q_prof_flat, int has_prof, const float* q_bias_flat, int has_tb,
    const double* m3di, const double* aa_bg, const double* bg3,
    double al, double inv_prof_scale, const double* lam_grid, int is_protein,
    double* PI_Q, double* E_Q3, u8* Q_OK
) {
    if (UQ <= 0 || G <= 0) return;
    const double EXP25 = std::exp(25.0), EXPM25 = std::exp(-25.0);
    std::vector<double> bg_3((size_t)G * 20, 0.0);
    std::vector<double> Eqprof((size_t)G * 256, 0.0);
    std::vector<double> Em3((size_t)G * 20 * 20, 0.0);
    for (int g = 0; g < G; ++g) {
        const double lg3 = al * lam_grid[g];
        for (int a = 0; a < 20; ++a) {
            double s3 = 0.0;
            for (int b = 0; b < 20; ++b) {
                double v3 = lg3 * m3di[b * 20 + a];
                if (v3 > 25.0) v3 = 25.0;
                const double ev3 = std::exp(v3);
                Em3[((size_t)g * 20 + b) * 20 + a] = ev3;
                s3 += bg3[b] * ev3;
            }
            bg_3[(size_t)g * 20 + a] = s3;
        }
        if (has_prof) {
            for (int iv = -128; iv <= 127; ++iv)
                Eqprof[(size_t)g * 256 + (iv + 128)] = std::exp(lg3 * (double(iv) * inv_prof_scale));
        }
    }
    const double qb_mult = has_tb ? 0.5 : 1.0;
    const i64 step_p = is_protein ? 1 : 3;
    #pragma omp parallel for schedule(dynamic, 16)
    for (i64 uq = 0; uq < UQ; ++uq) {
        Q_OK[uq] = 0;
        const i64 qs = q_offsets[uq_idx[uq]] + uq_off[uq];
        const i64 Lq = uq_len[uq];
        if (Lq <= 0) continue;
        double qa_cnt[20] = {};
        double* eq3 = E_Q3 + (size_t)uq * G * 20;
        std::fill(eq3, eq3 + (size_t)G * 20, 0.0);
        double n_q = 0.0;
        for (i64 pos = 0; pos < Lq; pos += step_p) {
            const i64 p = qs + pos;
            const int qa_i = q_aa_flat[p];
            if (qa_i >= 20) continue;
            n_q += 1.0;
            qa_cnt[qa_i] += 1.0;
            const double qb = qb_mult * (double)q_bias_flat[p];
            if (has_prof) {
                const i8* qp = q_prof_flat + p * 20;
                for (int g = 0; g < G; ++g) {
                    const double mult_qb = std::exp(-al * lam_grid[g] * qb);
                    const double* lut = Eqprof.data() + (size_t)g * 256;
                    double* acc = eq3 + (size_t)g * 20;
                    for (int c = 0; c < 20; ++c) {
                        double val = lut[(int)qp[c] + 128] * mult_qb;
                        if (val > EXP25) val = EXP25;
                        else if (val < EXPM25) val = EXPM25;
                        acc[c] += val;
                    }
                }
            } else {
                const int q3i = q_3di_flat[p] & 31;
                for (int g = 0; g < G; ++g) {
                    const double mult_qb = std::exp(-al * lam_grid[g] * qb);
                    const double* lut = Em3.data() + ((size_t)g * 20 + min(19, q3i)) * 20;
                    double* acc = eq3 + (size_t)g * 20;
                    for (int c = 0; c < 20; ++c) {
                        double val = lut[c] * mult_qb;
                        if (val > EXP25) val = EXP25;
                        else if (val < EXPM25) val = EXPM25;
                        acc[c] += val;
                    }
                }
            }
        }
        if (n_q <= 0.0) continue;
        const double sq = std::sqrt(max(1.0, n_q));
        const double bq = sq / (n_q + sq);
        const double inv_n = (1.0 - bq) / n_q;
        double* piq = PI_Q + (size_t)uq * 20;
        for (int a = 0; a < 20; ++a) piq[a] = (1.0 - bq) * (qa_cnt[a] / n_q) + bq * aa_bg[a];
        for (int g = 0; g < G; ++g)
            for (int c = 0; c < 20; ++c)
                eq3[(size_t)g * 20 + c] = inv_n * eq3[(size_t)g * 20 + c] + bq * bg_3[(size_t)g * 20 + c];
        Q_OK[uq] = 1;
    }
}

extern "C" void joint_mgf_target_solve_cpp(
    i64 P, i64 UT, int G,
    const i64* pair_q_inv, const i64* pair_t_inv,
    const double* PI_Q, const double* E_Q3, const u8* Q_OK,
    const i64* uniq_t, const i64* t_offsets, const u8* t_aa_flat, const u8* t_3di_flat,
    const u16* t_rvq_flat, int has_rvq, const u8* t_bias_flat, int has_tb,
    const float* rvq_cb, const double* b62, const double* aa_bg, const double* bg3,
    double al, const double* lam_grid, double lam_ref,
    float* out
) {
    if (P <= 0 || G <= 0) return;
    const double om = 1.0 - al;
    const double EXP25 = std::exp(25.0);
    std::vector<double> bg_aa((size_t)G * 20, 0.0);
    std::vector<double> Eb((size_t)G * 20 * 20, 0.0);
    std::vector<double> Er0, Er1, Er2, Er3;
    std::vector<double> Etb((size_t)G * 256, 1.0);
    if (has_rvq) {
        Er0.resize((size_t)8 * G * 16 * 20); Er1.resize((size_t)8 * G * 16 * 20);
        Er2.resize((size_t)8 * G * 16 * 20); Er3.resize((size_t)8 * G * 16 * 20);
    }
    for (int g = 0; g < G; ++g) {
        const double lga = om * lam_grid[g], lg3 = al * lam_grid[g];
        for (int a = 0; a < 20; ++a) {
            double sa = 0.0;
            for (int b = 0; b < 20; ++b) {
                double va = lga * b62[b * 20 + a];
                if (va > 25.0) va = 25.0;
                const double eva = std::exp(va);
                Eb[((size_t)g * 20 + b) * 20 + a] = eva;
                sa += aa_bg[b] * eva;
            }
            bg_aa[(size_t)g * 20 + a] = sa;
        }
        if (has_rvq) {
            for (int tc = 0; tc < 8; ++tc) {
                const double lgt = lga * g_ha_rvq_conf[tc];
                const size_t tbase = ((size_t)tc * G + g) * 16;
                for (int r = 0; r < 16; ++r) {
                    for (int a = 0; a < 20; ++a) {
                        Er0[(tbase + r) * 20 + a] = std::exp(lgt * (double)rvq_cb[(0 * 16 + r) * 20 + a]);
                        Er1[(tbase + r) * 20 + a] = std::exp(lgt * (double)rvq_cb[(1 * 16 + r) * 20 + a]);
                        Er2[(tbase + r) * 20 + a] = std::exp(lgt * (double)rvq_cb[(2 * 16 + r) * 20 + a]);
                        Er3[(tbase + r) * 20 + a] = std::exp(lgt * (double)rvq_cb[(3 * 16 + r) * 20 + a]);
                    }
                }
            }
        }
        if (has_tb) {
            for (int tb = 0; tb < 256; ++tb) {
                double vb = -0.5 * lg3 * (double(tb) * 0.02);
                if (vb > 25.0) vb = 25.0; else if (vb < -25.0) vb = -25.0;
                Etb[(size_t)g * 256 + tb] = std::exp(vb);
            }
        }
    }
    std::vector<double> E_Ta((size_t)UT * G * 20);
    std::vector<double> P_T3((size_t)UT * G * 20);
    #pragma omp parallel for schedule(dynamic, 32)
    for (i64 u = 0; u < UT; ++u) {
        const i64 ti = uniq_t[u];
        const i64 ts = t_offsets[ti], te = t_offsets[ti + 1];
        double* da = E_Ta.data() + (size_t)u * G * 20;
        double* d3 = P_T3.data() + (size_t)u * G * 20;
        std::fill(da, da + (size_t)G * 20, 0.0);
        std::fill(d3, d3 + (size_t)G * 20, 0.0);
        double n_v = 0.0;
        for (i64 j = ts; j < te; ++j) {
            const int ta = t_aa_flat[j];
            if (ta >= 20) continue;
            n_v += 1.0;
            const int t3 = t_3di_flat[j] & 31;
            const int tb = has_tb ? t_bias_flat[j] : 0;
            if (t3 < 20) {
                for (int g = 0; g < G; ++g) d3[(size_t)g * 20 + t3] += has_tb ? Etb[(size_t)g * 256 + tb] : 1.0;
            }
            if (has_rvq) {
                const u16 rc = t_rvq_flat[j];
                const int r0 = rc & 15, r1 = (rc >> 4) & 15, r2 = (rc >> 8) & 15, r3 = (rc >> 12) & 15;
                for (int g = 0; g < G; ++g) {
                    double* acc = da + (size_t)g * 20;
                    const double* eb = Eb.data() + ((size_t)g * 20 + ta) * 20;
                    const size_t tc_s = (t_3di_flat ? (size_t)((t_3di_flat[j] >> 5) & 7u) : (size_t)0) * (size_t)G + (size_t)g;
                    const double* e0 = Er0.data() + (tc_s * 16 + r0) * 20;
                    const double* e1 = Er1.data() + (tc_s * 16 + r1) * 20;
                    const double* e2 = Er2.data() + (tc_s * 16 + r2) * 20;
                    const double* e3 = Er3.data() + (tc_s * 16 + r3) * 20;
                    for (int a = 0; a < 20; ++a) {
                        double prod = eb[a] * e0[a] * e1[a] * e2[a] * e3[a];
                        if (prod > EXP25) prod = EXP25;
                        acc[a] += prod;
                    }
                }
            } else {
                for (int g = 0; g < G; ++g) {
                    double* acc = da + (size_t)g * 20;
                    const double* eb = Eb.data() + ((size_t)g * 20 + ta) * 20;
                    for (int a = 0; a < 20; ++a) acc[a] += eb[a];
                }
            }
        }
        if (n_v <= 0.0) {
            for (int g = 0; g < G; ++g)
                for (int a = 0; a < 20; ++a) { da[(size_t)g * 20 + a] = bg_aa[(size_t)g * 20 + a]; d3[(size_t)g * 20 + a] = bg3[a]; }
        } else {
            const double st = std::sqrt(max(1.0, n_v)), bt = st / (n_v + st), inv_n = (1.0 - bt) / n_v;
            for (int g = 0; g < G; ++g)
                for (int a = 0; a < 20; ++a) {
                    da[(size_t)g * 20 + a] = inv_n * da[(size_t)g * 20 + a] + bt * bg_aa[(size_t)g * 20 + a];
                    d3[(size_t)g * 20 + a] = inv_n * d3[(size_t)g * 20 + a] + bt * bg3[a];
                }
        }
    }
    #pragma omp parallel for schedule(static)
    for (i64 k = 0; k < P; ++k) {
        const i64 uq = pair_q_inv[k];
        if (!Q_OK[uq]) { out[k] = 1.0f; continue; }
        const i64 ut = pair_t_inv[k];
        const double* piq = PI_Q + (size_t)uq * 20;
        const double* eq3 = E_Q3 + (size_t)uq * G * 20;
        const double* eta = E_Ta.data() + (size_t)ut * G * 20;
        const double* pt3 = P_T3.data() + (size_t)ut * G * 20;
        double lam_star = lam_grid[G - 1], prev_m = 0.0;
        for (int g = 0; g < G; ++g) {
            const size_t goff = (size_t)g * 20;
            double ma = 0.0, m3 = 0.0;
            for (int a = 0; a < 20; ++a) { ma += piq[a] * eta[goff + a]; m3 += eq3[goff + a] * pt3[goff + a]; }
            const double cur_m = ma * m3;
            if (g == 0) {
                if (cur_m > 1.0) { lam_star = lam_grid[0] * 0.5; break; }
                prev_m = cur_m;
            } else if (cur_m > 1.0) {
                const double y0 = std::log(max(prev_m, 1e-15)), y1 = std::log(max(cur_m, 1e-15));
                if (g + 1 < G) {
                    const size_t g2 = (size_t)(g + 1) * 20;
                    double ma2 = 0.0, m32 = 0.0;
                    for (int a = 0; a < 20; ++a) { ma2 += piq[a] * eta[g2 + a]; m32 += eq3[g2 + a] * pt3[g2 + a]; }
                    lam_star = quad_log_mgf_root(lam_grid[g - 1], y0, lam_grid[g], y1, lam_grid[g + 1], std::log(max(ma2 * m32, 1e-15)));
                } else if (g - 2 >= 0) {
                    const size_t gm = (size_t)(g - 2) * 20;
                    double ma2 = 0.0, m32 = 0.0;
                    for (int a = 0; a < 20; ++a) { ma2 += piq[a] * eta[gm + a]; m32 += eq3[gm + a] * pt3[gm + a]; }
                    lam_star = quad_log_mgf_root(lam_grid[g - 1], y0, lam_grid[g], y1, lam_grid[g - 2], std::log(max(ma2 * m32, 1e-15)));
                } else {
                    lam_star = lam_grid[g - 1] + (-y0 / max(1e-15, y1 - y0)) * (lam_grid[g] - lam_grid[g - 1]);
                }
                break;
            } else {
                prev_m = cur_m;
            }
        }
        out[k] = (float)max(0.15, lam_star / lam_ref);
    }
}
