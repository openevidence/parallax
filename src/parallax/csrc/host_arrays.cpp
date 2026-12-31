#ifdef _OPENMP
#include <omp.h>
#endif
#include <cstring>
#include <limits>
#include <cstdio>
// Precompiled exact mirrors of host array & Layer-2 MGF kernels (-fno-fast-math -ffp-contract=off).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <utility>

using std::max;
using std::min;
using u8 = uint8_t;
using u16 = uint16_t;
using i8 = int8_t;
using i32 = int32_t;
using i64 = int64_t;

extern "C" i32 parallax_arrays_abi_version() { return 13; }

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
static void comp_bias(
    i64 n, const i64* offsets, const u8* aa, const u8* states,
    const float* mat, const double* pi0, double mu_glob, const i8* q_prof, int has_prof,
    double inv_prof_scale, double alpha0, i64 half, int step, void* result
) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (i64 si = 0; si < n; ++si) {
        const i64 start = offsets[si], length = offsets[si + 1] - start;
        if (length < (step == 1 ? 6 : 15)) continue;
        for (int ph = 0; ph < step; ++ph) {
            const i64 count = (length - ph + step - 1) / step;
            if (count < 6) continue;
            for (i64 i = 0; i < count; ++i) {
                const i64 pos = start + ph + step * i;
                if (aa[pos] >= 20) continue;
                const int x = target ? (states[pos] & 31) : (int)states[pos];
                if (x >= 20) continue;
                double s = 0.0;
                i64 used = 0;
                const i64 begin = max(i64(0), i - half), end = min(count, i + half + 1);
                if (!target && has_prof && q_prof != nullptr) {
                    const i8* qp = q_prof + pos * 20;
                    for (i64 k = begin; k < end; ++k) {
                        if (k == i) continue;
                        const i64 at = start + ph + step * k;
                        if (aa[at] >= 20) continue;
                        const int y = (int)states[at];
                        if (y < 20) {
                            s += (double)qp[y] * inv_prof_scale;
                            ++used;
                        }
                    }
                    if (used < 4) continue;
                    double row_bg = 0.0;
                    for (int b = 0; b < 20; ++b) row_bg += pi0[b] * ((double)qp[b] * inv_prof_scale);
                    const double mu0 = (row_bg > mu_glob) ? row_bg : mu_glob;
                    const double excess = s / double(used) - mu0;
                    if (excess > 1e-12) {
                        const double shrink = double(used) / (double(used) + alpha0);
                        static_cast<float*>(result)[pos] = (float)(shrink * excess);
                    }
                } else {
                    for (i64 k = begin; k < end; ++k) {
                        if (k == i) continue;
                        const i64 at = start + ph + step * k;
                        if (aa[at] >= 20) continue;
                        const int y = target ? (states[at] & 31) : (int)states[at];
                        if (y < 20) {
                            s += (double)mat[20 * x + y];
                            ++used;
                        }
                    }
                    if (used < 4) continue;
                    const double excess = s / double(used) - mu_glob;
                    if (excess > 1e-12) {
                        const double shrink = double(used) / (double(used) + alpha0);
                        if constexpr (target) {
                            const double val = std::nearbyint(shrink * excess * 50.0);
                            static_cast<u8*>(result)[pos] = (u8)min(255.0, val);
                        } else {
                            static_cast<float*>(result)[pos] = (float)(shrink * excess);
                        }
                    }
                }
            }
        }
    }
}

extern "C" void comp_bias_batch(
    i64 n, const i64* offsets, const u8* aa, const u8* states,
    const float* mat, const double* pi0, double mu_glob, const i8* q_prof, int has_prof,
    double inv_prof_scale, double alpha0, i64 half, int step, int target, void* result
) {
    if (target) comp_bias<true>(n, offsets, aa, states, mat, pi0, mu_glob, nullptr, 0, inv_prof_scale, alpha0, half, 1, result);
    else comp_bias<false>(n, offsets, aa, states, mat, pi0, mu_glob, q_prof, has_prof, inv_prof_scale, alpha0, half, step, result);
}

#include "aa_dependence.hpp"

extern "C" void tau_batch(i64 n, const i64* offsets, const u8* aa, const i32* si,
                          const i32* off, const i32* length, int step, int n_alpha, float* out) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (i64 i = 0; i < n; ++i) {
        const i64 begin = si ? offsets[si[i]] + off[i] : offsets[i];
        const i64 len = si ? length[i] : offsets[i + 1] - begin;
        out[i] = (float)aa_dependence::tau_aa_fn(aa + begin, len, step, n_alpha);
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

// Like reversed_area, but the vector reference multiplies by the shared
// reciprocal of h. Do not change the rounding by dividing per pair.
extern "C" void area_single(i64 n, const double* q, const double* target,
                            double K, double h, int protein, [[maybe_unused]] int parallel, double* out) {
    const double strands = protein ? 1.0 : 2.0, inv = 1.0 / max(1e-6, h);
#ifdef _OPENMP
    #pragma omp parallel for if(parallel) schedule(static)
#endif
    for (i64 i = 0; i < n; ++i) {
        const double f = max(1.0, protein ? q[i] : q[i] / 3.0);
        const double N = max(1.0, target[i]);
        const double mu = max(0.0, std::log(max(1.0, K * (strands * f) * N)) * inv);
        out[i] = strands * smooth_len(f, mu) * smooth_len(N, mu);
    }
}

// Each coordinate follows its input seed order in double precision.
// No cross-seed reduction or reassociation; each row has one writer.
extern "C" void locus_sums(i64 n, i64 dim, const i64* starts, const i64* ids,
                           const double* weights, const float* data, double* sums) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (i64 i = 0; i < n; ++i) {
        double* out = sums + i * dim;
        std::fill_n(out, dim, 0.);
        for (i64 j = starts[i]; j < starts[i+1]; ++j) {
            const double w = weights[j];
            if (!(w > 1e-8)) continue;
            const float* v = data + ids[j] * dim;
            for (i64 k = 0; k < dim; ++k) out[k] += w * double(v[k]);
        }
    }
}

extern "C" void area_batch(i64 n, const i32* q, const i32* t, const i32* lens, const i64* offsets,
                           double N, i64 nt, double K, double h, int protein, double* out) {
    const double s = protein ? 1.0 : 2.0, inv = 1.0 / max(1e-6, h);
    N = max(1.0, N);
    nt = max(i64(1), nt);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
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
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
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
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 32)
#endif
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
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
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
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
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
        out[k] = (float)(lam0 * min(1.0, max(0.05, lam_star / lam_ref)));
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
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 32)
#endif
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
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 16)
#endif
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
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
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
    int is_protein, float* out,
    const i64* t_starts_opt, const i32* t_lens_opt
) {
    if (P <= 0) return;
    const i64 step = is_protein ? 1 : 3;
    // Find max needed K_bw per unique query window and unique target
    std::vector<int> q_nres((size_t)UQ, 0), q_kmax((size_t)UQ, 0);
    std::vector<int> t_nres((size_t)UT, 0), t_kmax((size_t)UT, 0);
    for (i64 uq = 0; uq < UQ; ++uq) {
        const i64 Lq = (i64)((uint32_t)uq_len[uq] & 0x0FFFFFFFu);
        q_nres[uq] = (int)((step > 1) ? ((Lq + step - 1) / step) : Lq);
    }
    std::vector<i64> t_st_clamped((size_t)UT, 0);
    for (i64 ut = 0; ut < UT; ++ut) {
        const i64 ti = uniq_t[ut];
        const i64 ts0 = t_offsets[ti], te0 = t_offsets[ti + 1];
        const i64 ts = (t_starts_opt != nullptr) ? max(ts0, min(te0, t_starts_opt[ut])) : ts0;
        const i64 Lt = (t_lens_opt != nullptr) ? max<i64>(0, min(te0 - ts, (i64)t_lens_opt[ut])) : (te0 - ts);
        t_st_clamped[ut] = ts;
        t_nres[ut] = (int)Lt;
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
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (i64 uq = 0; uq < UQ; ++uq) {
        if (q_kmax[uq] > 0) {
            const uint32_t raw_l = (uint32_t)uq_len[uq];
            const i64 L0 = (i64)(raw_l & 0x0FFFFFFFu);
            const int ph_mask = (step > 1) ? (int)((raw_l >> 28) & 7u) : 1;
            const int eff_mask = (step > 1 && ph_mask == 0) ? 1 : ph_mask;
            const int max_ph = (step > 1) ? 3 : 1;
            int n_act_ph = 0;
            for (int ph = 0; ph < max_ph; ++ph) { if (eff_mask & (1 << ph)) n_act_ph++; }
            const double inv_act_ph = (n_act_ph > 0) ? (1.0 / (double)n_act_ph) : 1.0;
            double* dst_r = RQ.data() + (size_t)uq * global_kmax;
            std::vector<double> tmp_r((size_t)q_kmax[uq], 0.0);
            for (int ph = 0; ph < max_ph; ++ph) {
                if ((eff_mask & (1 << ph)) == 0) continue;
                const i64 L = L0 - ph;
                if (L <= 0) continue;
                std::fill(tmp_r.begin(), tmp_r.end(), 0.0);
                seq_rho_lags_nw(q_3di_flat, q_offsets[uq_idx[uq]] + uq_off[uq] + ph, L, step,
                                q_kmax[uq], tmp_r.data());
                for (int k = 0; k < q_kmax[uq]; ++k) {
                    if (tmp_r[k] > 0.0) dst_r[k] += tmp_r[k] * inv_act_ph;
                }
            }
        }
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (i64 ut = 0; ut < UT; ++ut) {
        if (t_kmax[ut] > 0) {
            const i64 ts = t_st_clamped[ut];
            const i64 Lt = (i64)t_nres[ut];
            seq_rho_lags_nw(t_3di_flat, ts, Lt, 1, t_kmax[ut], RT.data() + (size_t)ut * global_kmax);
        }
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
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
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 32)
#endif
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
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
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
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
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
    const float* q_alpha_flat,
    const i8* q_prof_flat, int has_prof, const float* q_bias_flat, int has_tb,
    const double* m3di, const double* aa_bg, const double* bg3,
    double al, double inv_prof_scale, const double* lam_grid, int is_protein,
    double* PI_Q, double* E_Q3, u8* Q_OK, i32* uq_off_eff, i32* uq_len_eff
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
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 16)
#endif
    for (i64 uq = 0; uq < UQ; ++uq) {
        Q_OK[uq] = 0;
        const i64 qs = q_offsets[uq_idx[uq]] + uq_off[uq];
        const i64 Lq = uq_len[uq];
        if (uq_off_eff) uq_off_eff[uq] = uq_off[uq];
        if (uq_len_eff) uq_len_eff[uq] = uq_len[uq];
        if (Lq <= 0) continue;
        int ph_mask = 1;
        int n_ph = 1;
        if (!is_protein) {
            ph_mask = 0;
            if (q_alpha_flat != nullptr) {
                for (int ph = 0; ph < 3; ++ph) {
                    double s_al = 0.0;
                    for (i64 pos = ph; pos < Lq; pos += 3) {
                        if (q_aa_flat[qs + pos] < 20) s_al += (double)q_alpha_flat[qs + pos];
                    }
                    if (s_al > 0.0) ph_mask |= (1 << ph);
                }
            }
            if (ph_mask == 0) ph_mask = 7;
            n_ph = ((ph_mask & 1) != 0) + ((ph_mask & 2) != 0) + ((ph_mask & 4) != 0);
        }
        if (uq_off_eff) uq_off_eff[uq] = uq_off[uq];
        if (uq_len_eff) uq_len_eff[uq] = (i32)Lq | ((is_protein ? 0 : ph_mask) << 28);
        double qa_cnt[20] = {};
        double* eq3 = E_Q3 + (size_t)uq * G * 20;
        std::fill(eq3, eq3 + (size_t)G * 20, 0.0);
        double n_q = 0.0;
        (void)step_p;
        for (i64 pos = 0; pos < Lq; ++pos) {
            if (!is_protein && ((ph_mask & (1 << (int)(pos % 3))) == 0)) continue;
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
        const double l_eff_q = is_protein ? n_q : (n_q / (double)n_ph);
        const double sq = std::sqrt(max(1.0, l_eff_q));
        const double bq = sq / (l_eff_q + sq);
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
    float* out,
    const i64* t_starts_opt, const i32* t_lens_opt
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
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 32)
#endif
    for (i64 u = 0; u < UT; ++u) {
        const i64 ti = uniq_t[u];
        const i64 ts0 = t_offsets[ti], te0 = t_offsets[ti + 1];
        const i64 ts = (t_starts_opt != nullptr) ? max(ts0, min(te0, t_starts_opt[u])) : ts0;
        const i64 te = (t_lens_opt != nullptr) ? max(ts, min(te0, ts + max<i64>(0, (i64)t_lens_opt[u]))) : te0;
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
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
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



// Formatting is part of the observable result: fixed percentages/bit scores,
// two scientific decimal places, one line per row. C++17 floating to_chars
// is unavailable in some deployment toolchains; keep the portable writer.
#if defined(_GLIBCXX_RELEASE) && _GLIBCXX_RELEASE >= 11
#include <charconv>
#endif
static int default_fields(char* first, size_t space, double pid, const i32* tb,
                          double ev, double bits) {
#if defined(_GLIBCXX_RELEASE) && _GLIBCXX_RELEASE >= 11
    char* p = first;
    char* const end = first + space;
    auto tab = [&]() { if (p < end) *p++ = '\t'; };
    tab(); p = std::to_chars(p, end, pid, std::chars_format::fixed, 2).ptr;
    for (i64 x : {i64(tb[4]),i64(tb[6]),i64(tb[7]),i64(tb[0])+1,i64(tb[1])+1,i64(tb[2])+1,i64(tb[3])+1}) {
        tab(); p = std::to_chars(p, end, x).ptr;
    }
    tab(); p = std::to_chars(p, end, ev, std::chars_format::scientific, 2).ptr;
    tab(); p = std::to_chars(p, end, bits, std::chars_format::fixed, 1).ptr;
    if (p == end) return -1;
    *p++ = '\n';
    return int(p-first);
#else
    const int n = std::snprintf(first,space,
        "\t%.2f\t%d\t%d\t%d\t%lld\t%lld\t%lld\t%lld\t%.2e\t%.1f\n",
        pid,tb[4],tb[6],tb[7],1LL+tb[0],1LL+tb[1],1LL+tb[2],1LL+tb[3],ev,bits);
    return n >= 0 && size_t(n) < space ? n : -1;
#endif
}

// Fast OpenMP-parallel native C++ writer for standard 12-column BLAST tabular output (100% byte-identical to Python format_hit_line!).
extern "C" int32_t write_blastp_def12_tsv(
    const char* out_path, int32_t append_mode,
    int64_t n_rows,
    const int32_t* q_idx, const int32_t* b_idx, const int32_t* t_idx,
    const int32_t* tb9, const double* ev_arr, const double* bits_arr,
    const char* q_names_buf, const int64_t* q_name_off,
    const char* t_names_buf, const int64_t* t_name_off, const int64_t* blk_t_base
) {
    if (!out_path || n_rows <= 0) return 0;
    FILE* fp = std::fopen(out_path, append_mode ? "ab" : "wb");
    if (!fp) return -1;

    int n_thr = 1;
#ifdef _OPENMP
    if (n_rows >= 32768) n_thr = std::min(16, omp_get_max_threads());
#endif
    // Process in bounded waves of 524,288 rows (~35 MB formatted) so peak RAM stays tiny even on 50M hits!
    constexpr int64_t WAVE_ROWS = 524288;
    std::vector<std::vector<char>> tbufs((size_t)n_thr);

    for (int64_t w0 = 0; w0 < n_rows; w0 += WAVE_ROWS) {
        const int64_t w1 = std::min(n_rows, w0 + WAVE_ROWS);
        const int64_t wn = w1 - w0;
        const int use_t = (wn >= 16384) ? n_thr : 1;

        // The runtime can start fewer workers than requested. Assign logical
        // lanes rather than deriving the output slices from physical thread IDs.
        int failure = 0;
#ifdef _OPENMP
        #pragma omp parallel for num_threads(use_t) reduction(|:failure)
#endif
        for (int tid = 0; tid < use_t; ++tid) {
            const int64_t r0 = w0 + (wn * tid) / use_t;
            const int64_t r1 = w0 + (wn * (tid + 1)) / use_t;
            auto& buf = tbufs[(size_t)tid];
            buf.clear();
            buf.reserve((size_t)std::max<int64_t>(4096, (r1 - r0) * 96));
            char num_tmp[512];  // includes any finite FP64 bit score in fixed notation
            for (int64_t r = r0; r < r1; ++r) {
                const int32_t qi = q_idx[r];
                const int32_t ti_loc = t_idx[r];
                const int64_t ti = (b_idx && blk_t_base) ? (blk_t_base[b_idx[r]] + (int64_t)ti_loc) : (int64_t)ti_loc;
                const int32_t* tb = tb9 + r * 9;
                const int32_t al = tb[4];
                if (al <= 0) continue;
                const double pid = 100.0 * (double)tb[5] / (double)al;
                const int64_t q0 = q_name_off[qi], qlen = q_name_off[qi + 1] - q0;
                const int64_t t0 = t_name_off[ti], tlen = t_name_off[ti + 1] - t0;
                const int n_num = default_fields(num_tmp, sizeof(num_tmp), pid, tb, ev_arr[r], bits_arr[r]);
                if (n_num < 0) { failure = 1; continue; }
                const size_t old_sz = buf.size();
                const size_t add_sz = (size_t)qlen + 1u + (size_t)tlen + (size_t)(n_num > 0 ? n_num : 0);
                buf.resize(old_sz + add_sz);
                char* dst = buf.data() + old_sz;
                std::memcpy(dst, q_names_buf + q0, (size_t)qlen); dst += qlen;
                *dst++ = '\t';
                std::memcpy(dst, t_names_buf + t0, (size_t)tlen); dst += tlen;
                if (n_num > 0) std::memcpy(dst, num_tmp, (size_t)n_num);
            }
        }
        if (failure) { std::fclose(fp); return -2; }
        for (int t = 0; t < use_t; ++t) {
            const auto& buf = tbufs[(size_t)t];
            if (!buf.empty() && std::fwrite(buf.data(), 1, buf.size(), fp) != buf.size()) {
                std::fclose(fp);
                return -2;
            }
        }
    }
    return std::fclose(fp) == 0 ? 0 : -2;
}

// Parallel OpenMP per-query top-K ranker (100% bit-exact stable tie-breaking vs _compact.rank_hits!).
extern "C" int64_t rank_hits_topk_cpp(
    int64_t n_pass, int32_t n_groups, int32_t max_k,
    const int64_t* pass_i, const int64_t* nom_idx, const int32_t* pair_q, int32_t group_shift,
    const double* ev_arr, const double* bits_arr,
    int64_t* out_selected
) {
    if (n_pass <= 0 || n_groups <= 0 || max_k <= 0) return 0;
    // Count items per group
    std::vector<int64_t> cnt((size_t)n_groups, 0);
    for (int64_t j = 0; j < n_pass; ++j) {
        int32_t g = pair_q[nom_idx[pass_i[j]]] >> group_shift;
        if (g >= 0 && g < n_groups) cnt[(size_t)g]++;
    }
    std::vector<int64_t> off((size_t)n_groups + 1, 0);
    for (int32_t g = 0; g < n_groups; ++g) off[(size_t)g + 1] = off[(size_t)g] + cnt[(size_t)g];
    std::vector<int64_t> cur(off.begin(), off.begin() + n_groups);
    struct Item { int64_t pi; double ev; double bits; };
    std::vector<Item> items((size_t)off[(size_t)n_groups]);
    for (int64_t j = 0; j < n_pass; ++j) {
        int64_t pi = pass_i[j];
        int32_t g = pair_q[nom_idx[pi]] >> group_shift;
        if (g >= 0 && g < n_groups) {
            items[(size_t)(cur[(size_t)g]++)] = {pi, ev_arr[pi], bits_arr[pi]};
        }
    }
    std::vector<int64_t> out_off((size_t)n_groups + 1, 0);
    for (int32_t g = 0; g < n_groups; ++g) {
        int64_t k = std::min<int64_t>(cnt[(size_t)g], (int64_t)max_k);
        out_off[(size_t)g + 1] = out_off[(size_t)g] + k;
    }
    auto cmp_item = [](const Item& a, const Item& b) {
        if (a.ev != b.ev) return a.ev < b.ev;
        if (a.bits != b.bits) return a.bits > b.bits;
        return a.pi < b.pi; // exact stable tie-break matching np.lexsort!
    };
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 64)
#endif
    for (int32_t g = 0; g < n_groups; ++g) {
        int64_t s0 = off[(size_t)g], s1 = off[(size_t)g + 1];
        int64_t n = s1 - s0;
        if (n <= 0) continue;
        int64_t k = std::min<int64_t>(n, (int64_t)max_k);
        if (n > k) {
            std::partial_sort(items.begin() + s0, items.begin() + s0 + k, items.begin() + s1, cmp_item);
        } else {
            std::sort(items.begin() + s0, items.begin() + s1, cmp_item);
        }
        int64_t d0 = out_off[(size_t)g];
        for (int64_t i = 0; i < k; ++i) out_selected[d0 + i] = items[(size_t)(s0 + i)].pi;
    }
    return out_off[(size_t)n_groups];
}


// Fast O(P + V) direct-indexed sorted unique + inverse map for non-negative bounded int32 arrays (100% identical to np.unique(arr, return_inverse=True)!).
extern "C" int64_t unique_int32_inverse_cpp(
    int64_t n, int32_t max_val_excl, const int32_t* arr,
    int32_t* out_uniq, int64_t* out_inv
) {
    if (n <= 0 || max_val_excl <= 0) return 0;
    std::vector<int32_t> remap((size_t)max_val_excl, -1);
    for (int64_t i = 0; i < n; ++i) {
        int32_t v = arr[i];
        if ((uint32_t)v < (uint32_t)max_val_excl) remap[(size_t)v] = 1;
    }
    int64_t nu = 0;
    for (int32_t v = 0; v < max_val_excl; ++v) {
        if (remap[(size_t)v] > 0) {
            out_uniq[nu] = v;
            remap[(size_t)v] = (int32_t)nu;
            ++nu;
        }
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n >= 131072)
#endif
    for (int64_t i = 0; i < n; ++i) {
        out_inv[i] = (int64_t)remap[(size_t)arr[i]];
    }
    return nu;
}


// =============================================================================
// ABI v4: OpenMP 128-bit Content Digests & True Henikoff (1994) 3Di Profiles
// =============================================================================
static inline uint64_t _mix64_split(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

extern "C" void target_seq_digests_u64_cpp(
    i64 n_seqs, const i64* offsets, const u8* aa_flat,
    uint64_t* out_h0, uint64_t* out_h1
) {
    if (n_seqs <= 0) return;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (i64 i = 0; i < n_seqs; ++i) {
        const i64 s0 = offsets[i], s1 = offsets[i + 1];
        const uint64_t len = (uint64_t)max<i64>(0, s1 - s0);
        uint64_t h0 = 0xcbf29ce484222325ULL ^ _mix64_split(len);
        uint64_t h1 = 0x84222325cbf29ce4ULL ^ _mix64_split(len * 0x9e3779b97f4a7c15ULL + 1ULL);
        for (i64 p = s0; p < s1; ++p) {
            const uint64_t v = (uint64_t)aa_flat[p];
            h0 = (h0 ^ v) * 0x100000001b3ULL;
            h1 = _mix64_split(h1 ^ (v + (uint64_t)(p - s0) * 0x517cc1b727220a95ULL));
        }
        out_h0[i] = _mix64_split(h0 ^ len);
        out_h1[i] = _mix64_split(h1 ^ (len << 1));
    }
}

extern "C" void henikoff_3di_profiles_batch_cpp(
    i32 n_jobs,
    const i64* job_q_base,
    const i32* job_q_len,
    const i64* job_out_base,
    const i32* job_seed_off,
    const i64* seed_col_off,
    const i32* col_qp,
    const u8*  col_ta,
    const u8*  col_ts,
    const float* col_cp,
    const float* col_tc,
    const u8*  q_aa_flat,
    const u8*  q_3di_flat,
    const i8*  q_prof_flat,
    const float* q_conf_flat,
    const double* exp_beta_m3di,
    double beta,
    double prof_scale,
    u8* out_3di_flat,
    i8* out_prof_flat,
    float* out_conf_flat,
    u8* out_upd_mask
) {
    if (n_jobs <= 0) return;
    const double inv_beta = 1.0 / beta;
    const double inv_ps = 1.0 / prof_scale;

#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        std::vector<i32> col_map;
        std::vector<i32> act_cols;
        std::vector<i32> aa_cnt;
        std::vector<double> inv_k_aa;
        std::vector<double> uh_seq;
        std::vector<double> fam_sum;
        std::vector<double> fam_tc;
        std::vector<double> state_w;

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 4)
#endif
        for (i32 ji = 0; ji < n_jobs; ++ji) {
            const i64 qb = job_q_base[ji];
            const i32 Lq = job_q_len[ji];
            const i64 ob = job_out_base[ji];
            if (Lq <= 0) continue;

            std::memcpy(out_3di_flat + ob, q_3di_flat + qb, (size_t)Lq);
            std::memcpy(out_prof_flat + ob * 20, q_prof_flat + qb * 20, (size_t)Lq * 20);
            std::memcpy(out_conf_flat + ob, q_conf_flat + qb, (size_t)Lq * sizeof(float));
            if (out_upd_mask != nullptr) std::memset(out_upd_mask + ob, 0, (size_t)Lq);

            const i32 s_lo = job_seed_off[ji], s_hi = job_seed_off[ji + 1];
            const i32 M_s = s_hi - s_lo;
            if (M_s <= 0) continue;

            if ((i32)col_map.size() < Lq) col_map.assign((size_t)Lq, -1);
            act_cols.clear();

            for (i32 si = s_lo; si < s_hi; ++si) {
                const i64 c0 = seed_col_off[si], c1 = seed_col_off[si + 1];
                for (i64 k = c0; k < c1; ++k) {
                    const i32 qp = col_qp[k];
                    if (qp >= 0 && qp < Lq && col_ta[k] < 20 && col_ts[k] < 20 && col_cp[k] > 1e-6f && q_aa_flat[qb + qp] < 20) {
                        if (col_map[qp] == -1) {
                            col_map[qp] = 1;
                            act_cols.push_back(qp);
                        }
                    }
                }
            }
            const i32 C = (i32)act_cols.size();
            if (C == 0) continue;
            std::sort(act_cols.begin(), act_cols.end());
            for (i32 ci = 0; ci < C; ++ci) col_map[act_cols[ci]] = ci;

            aa_cnt.assign((size_t)C * 20, 0);
            for (i32 ci = 0; ci < C; ++ci) {
                const int qa = (int)q_aa_flat[qb + act_cols[ci]];
                if (qa < 20) aa_cnt[(size_t)ci * 20 + qa] += 1;
            }
            for (i32 si = s_lo; si < s_hi; ++si) {
                const i64 c0 = seed_col_off[si], c1 = seed_col_off[si + 1];
                for (i64 k = c0; k < c1; ++k) {
                    const i32 qp = col_qp[k];
                    if (qp >= 0 && qp < Lq && col_ta[k] < 20 && col_ts[k] < 20 && col_cp[k] > 1e-6f && q_aa_flat[qb + qp] < 20) {
                        const i32 ci = col_map[qp];
                        if (ci >= 0) aa_cnt[(size_t)ci * 20 + (int)col_ta[k]] += 1;
                    }
                }
            }

            inv_k_aa.resize((size_t)C);
            double u0_sum = 0.0;
            for (i32 ci = 0; ci < C; ++ci) {
                int k_distinct = 0;
                const i32* cnt_r = aa_cnt.data() + (size_t)ci * 20;
                for (int a = 0; a < 20; ++a) if (cnt_r[a] > 0) ++k_distinct;
                const double inv_k = 1.0 / (double)max(1, k_distinct);
                inv_k_aa[ci] = inv_k;
                const int qa = (int)q_aa_flat[qb + act_cols[ci]];
                const int cq = (qa < 20) ? max(1, cnt_r[qa]) : 1;
                u0_sum += inv_k / (double)cq;
            }
            const double u0_seq = u0_sum / (double)C;

            uh_seq.assign((size_t)M_s, 0.0);
            for (i32 mi = 0; mi < M_s; ++mi) {
                const i64 c0 = seed_col_off[s_lo + mi], c1 = seed_col_off[s_lo + mi + 1];
                double s_w = 0.0;
                i32 n_c = 0;
                for (i64 k = c0; k < c1; ++k) {
                    const i32 qp = col_qp[k];
                    if (qp >= 0 && qp < Lq && col_ta[k] < 20 && col_ts[k] < 20 && col_cp[k] > 1e-6f && q_aa_flat[qb + qp] < 20) {
                        const i32 ci = col_map[qp];
                        if (ci >= 0) {
                            const int ch = max(1, aa_cnt[(size_t)ci * 20 + (int)col_ta[k]]);
                            s_w += inv_k_aa[ci] / (double)ch;
                            ++n_c;
                        }
                    }
                }
                if (n_c > 0) uh_seq[mi] = s_w / (double)n_c;
            }

            fam_sum.assign((size_t)C, 0.0);
            fam_tc.assign((size_t)C, 0.0);
            state_w.assign((size_t)C * 20, 0.0);
            for (i32 mi = 0; mi < M_s; ++mi) {
                const double uh_m = uh_seq[mi];
                if (uh_m <= 0.0) continue;
                const i64 c0 = seed_col_off[s_lo + mi], c1 = seed_col_off[s_lo + mi + 1];
                for (i64 k = c0; k < c1; ++k) {
                    const i32 qp = col_qp[k];
                    if (qp >= 0 && qp < Lq && col_ta[k] < 20 && col_ts[k] < 20 && col_cp[k] > 1e-6f && q_aa_flat[qb + qp] < 20) {
                        const i32 ci = col_map[qp];
                        if (ci >= 0) {
                            const double we = uh_m * (double)col_cp[k];
                            fam_sum[ci] += we;
                            fam_tc[ci] += we * (double)col_tc[k];
                            state_w[(size_t)ci * 20 + (int)col_ts[k]] += we;
                        }
                    }
                }
            }

            for (i32 ci = 0; ci < C; ++ci) {
                const i32 qp = act_cols[ci];
                const double fsum = fam_sum[ci];
                if (fsum <= 1e-9) continue;
                const i64 qpos = qb + qp;
                const i64 opos = ob + qp;
                const int q3_raw = (int)(q_3di_flat[qpos] & 0x1F);
                const float qcf = q_conf_flat[qpos];
                const bool q_has = (q3_raw < 20) && (qcf > 0.0f);
                const double u0 = q_has ? u0_seq : 0.0;
                const double w_tot = max(1e-12, u0 + fsum);
                const double inv_wt = 1.0 / w_tot;
                const double theta_0 = u0 * inv_wt;
                const double* sw = state_w.data() + (size_t)ci * 20;

                int best_st = 0;
                double best_pm = -1.0;
                for (int a = 0; a < 20; ++a) {
                    double pm = sw[a] * inv_wt + ((q_has && a == q3_raw) ? theta_0 : 0.0);
                    if (pm > best_pm) { best_pm = pm; best_st = a; }
                }

                const i8* qp_row = q_prof_flat + qpos * 20;
                i8* out_row = out_prof_flat + opos * 20;
                for (int b = 0; b < 20; ++b) {
                    double l_q0 = q_has ? std::exp(beta * ((double)qp_row[b] * inv_ps)) : 1.0;
                    double l_fam = 0.0;
                    for (int a = 0; a < 20; ++a) {
                        const double pa = sw[a];
                        if (pa > 0.0) l_fam += (pa * inv_wt) * exp_beta_m3di[a * 20 + b];
                    }
                    double l_mix = max(1e-6, theta_0 * l_q0 + l_fam);
                    double s_new = std::log(l_mix) * inv_beta;
                    double q_val = std::nearbyint(s_new * prof_scale);
                    if (q_val > 127.0) q_val = 127.0;
                    else if (q_val < -127.0) q_val = -127.0;
                    out_row[b] = (i8)q_val;
                }
                out_3di_flat[opos] = (u8)best_st;
                if (!q_has) {
                    double fc = fam_tc[ci] / max(1e-12, fsum);
                    if (fc < 0.0) fc = 0.0; else if (fc > 1.0) fc = 1.0;
                    out_conf_flat[opos] = (float)fc;
                }
                if (out_upd_mask != nullptr) out_upd_mask[opos] = 1;
            }

            for (i32 ci = 0; ci < C; ++ci) col_map[act_cols[ci]] = -1;
        }
    }
}


// UTF-8 code unit order agrees with Python's Unicode scalar order. Only
// consult names *after* the numeric rank cutoff, except for identical seeds.
static int compare_name(const char* names, const i64* off, i32 a, i32 b) {
    const i64 na = off[a+1] - off[a], nb = off[b+1] - off[b];
    const int cmp = std::memcmp(names + off[a], names + off[b], (size_t)min(na,nb));
    return cmp ? cmp : ((na>nb) - (na<nb));
}

// Round merging is independent by query. Inputs are grouped by original (first,
// previous) or active (next) query. Only one query's row references and digest
// set are needed per worker, not an array of every pooled hit or its traceback.
namespace {
struct ProfileHits {
    const i64* start;
    i32* query;
    i32* block;
    i32* target;
    double* e;
    float* bits;
    i32* trace;
    i32* length;
};
struct RoundHit {
    double e;
    i64 row;
    float bits;
    i32 block, target, pass;
};
using SeqHash = std::pair<uint64_t, uint64_t>;
}

extern "C" i64 merge_profile_hits(
    i32 nq, i32 nblocks, i32 width, double rounds, double cutoff, const i32* active,
    const i64* targets, const uint64_t* h0, const uint64_t* h1,
    const i64* seed_off, const uint64_t* seeds,
    const i64* loc_off, const i32* bounds, const double* floors,
    const ProfileHits* input, ProfileHits* out, const char* names, const i64* names_off
) {
    // A query's output slice is bounded by both its input count and K. Repack
    // once in ascending query order after deduplication has fixed the sizes.
    std::vector<i64> count;
    try { count.resize(nq); } catch (...) { return -1; }
    int failed = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) reduction(|:failed)
#endif
    for (i32 q = 0; q < nq; ++q) {
        try {
            const i32 a = active[q];
            std::vector<SeqHash> excluded;
            if (a >= 0) {
                excluded.reserve(seed_off[a+1] - seed_off[a]);
                for (i64 s = seed_off[a]; s < seed_off[a+1]; ++s)
                    excluded.emplace_back(seeds[2*s], seeds[2*s+1]);
                std::sort(excluded.begin(), excluded.end());
            }
            std::vector<RoundHit> rows;
            for (int pass = a < 0 ? 0 : 1; pass <= (a < 0 ? 0 : 2); ++pass) {
                const auto& h = input[pass];
                const i32 group = pass == 2 ? a : q;
                for (i64 i = h.start[group]; i < h.start[group+1]; ++i) {
                    const i32 b = h.block[i], t = h.target[i];
                    if ((uint32_t)b >= (uint32_t)nblocks || t < 0 || t >= targets[b+1] - targets[b]) {
                        failed = 1; continue;
                    }
                    double ev = h.e[i];
                    if (a >= 0) {
                        const i64 pos = targets[b] + t;
                        if (std::binary_search(excluded.begin(), excluded.end(), SeqHash{h0[pos],h1[pos]})) {
                            if (pass == 2) continue;
                        } else {
                            const i64 lo = loc_off[a], hi = loc_off[a+1];
                            i64 best = lo;
                            if (hi - lo != 1) {
                                best = -1;
                                i64 max_overlap = 0;
                                const i64 start = h.trace[i*width], end = (i64)h.trace[i*width+1] + 1;
                                for (i64 s = lo; s < hi; ++s) {
                                    const i64 overlap = min<i64>(end, bounds[2*s+1]) - max<i64>(start, bounds[2*s]);
                                    if (overlap > max_overlap) { best = s; max_overlap = overlap; }
                                }
                            }
                            if (best < 0) {
                                if (pass == 2) continue;
                            } else {
                                ev = min(1e300, ev * rounds);
                                if (pass == 2) ev = max(ev, floors[best]);
                                if (ev > cutoff) continue;
                            }
                        }
                    }
                    rows.push_back({ev, i, h.bits[i], b, t, pass});
                }
            }
            auto by_rank = [](const RoundHit& x, const RoundHit& y) {
                if (x.e != y.e) return x.e < y.e;
                if (x.bits != y.bits) return x.bits > y.bits;
                if (x.block != y.block) return x.block < y.block;
                if (x.target != y.target) return x.target < y.target;
                if (x.pass != y.pass) return x.pass < y.pass;
                return x.row < y.row;
            };
            // Sort by target then score, so the original pass wins tied hits.
            std::sort(rows.begin(), rows.end(), [&](const RoundHit& x, const RoundHit& y) {
                if (x.block != y.block) return x.block < y.block;
                if (x.target != y.target) return x.target < y.target;
                return by_rank(x,y);
            });
            auto end = std::unique(rows.begin(), rows.end(), [](const RoundHit& x, const RoundHit& y) {
                return x.block == y.block && x.target == y.target;
            });
            const i64 base = out->start[q];
            const i64 n = min<i64>(end - rows.begin(), out->start[q+1] - base);
            if (n < end - rows.begin()) std::nth_element(rows.begin(), rows.begin()+n, end, by_rank);
            std::sort(rows.begin(), rows.begin()+n, [&](const RoundHit& x, const RoundHit& y) {
                if (names && x.e == y.e && x.bits == y.bits) {
                    int cmp = compare_name(names, names_off, x.target, y.target);
                    if (cmp) return cmp < 0;
                }
                return by_rank(x,y);
            });
            count[q] = n;
            for (i64 j = 0; j < n; ++j) {
                const i64 dst = base + j;
                const auto& r = rows[j];
                const auto& h = input[r.pass];
                out->query[dst] = q; out->block[dst] = r.block; out->target[dst] = r.target;
                out->e[dst] = r.e; out->bits[dst] = r.bits; out->length[dst] = h.length[r.row];
                std::memcpy(out->trace + dst*width, h.trace + r.row*width, width*sizeof(i32));
            }
        } catch (...) { failed = 1; }
    }
    if (failed) return -1;
    i64 pos = 0;
    for (i32 q = 0; q < nq; ++q) {
        const i64 from = out->start[q], n = count[q];
        if (pos != from && n) {
            auto move = [=](auto* p, int stride = 1) {
                std::memmove(p + pos*stride, p + from*stride, n*stride*sizeof(*p));
            };
            move(out->query); move(out->block); move(out->target);
            move(out->e); move(out->bits); move(out->trace, width); move(out->length);
        }
        pos += n;
    }
    return pos;
}

// Column spans come back from the GPU in size-sorted slots. Each seed writes
// one disjoint packed span in original order; never build a 64-bit target
// address for every aligned residue on the host.
extern "C" int gather_aligned_columns(
    i64 n, i64 nt, i64 capacity, const i64* offsets, const u8* aa, const u8* state,
    const float* confidence, const i32* target, const i64* source, const i64* dest,
    const i32* q, const i32* t, i32* qp, u8* ta, u8* ts, float* tc
) {
    int failed = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(|:failed)
#endif
    for (i64 s = 0; s < n; ++s) {
        const i64 j = target[s], count = dest[s+1] - dest[s];
        if (j < 0 || j >= nt || source[s] < 0 || count < 0 || source[s] > capacity-count) {
            failed = 1; continue;
        }
        const i64 base = offsets[j], size = offsets[j+1] - base;
        for (i64 k = 0; k < count; ++k) {
            const i64 a = source[s] + k, b = dest[s] + k, pos = t[a];
            if (pos < 0 || pos >= size) { failed = 1; break; }
            const u8 v = state[base+pos];
            qp[b] = q[a]; ta[b] = aa[base+pos]; ts[b] = v & 31;
            tc[b] = confidence[v >> 5];
        }
    }
    return failed;
}

// Split the stable (query, bound) sort into top-k and remainder in one
// output array. Every query owns disjoint slices; no per-hit rank vector.
extern "C" i64 partition_bounds(i64 n, i32 nq, i64 k, const i32* q,
                                const double* bound, i64* order) {
    if (n <= 0 || nq <= 0 || k <= 0) return -1;
    std::vector<i64> begin(nq+1, 0), top(nq+1, 0);
    for (i64 j=0; j<n; ++j) {
        if ((unsigned)q[j] >= (unsigned)nq || (j && q[j] < q[j-1]) || !std::isfinite(bound[j])) return -1;
        ++begin[q[j]+1];
    }
    for (i32 i=0; i<nq; ++i) {
        top[i+1] = top[i] + min(k, begin[i+1]);
        begin[i+1] += begin[i];
    }
    const i64 split = top[nq];
    if (split == n) return n;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 32)
#endif
    for (i32 i=0; i<nq; ++i) {
        const i64 size = begin[i+1]-begin[i], take = top[i+1]-top[i];
        if (!size) continue;
        std::vector<i64> indices(size);
        for (i64 j=0; j<size; ++j) indices[j] = begin[i]+j;
        std::sort(indices.begin(), indices.end(), [=](i64 x, i64 y) {
            return bound[x] == bound[y] ? x < y : bound[x] < bound[y];
        });
        std::copy_n(indices.data(), take, order+top[i]);
        std::copy_n(indices.data()+take, size-take, order+split+(begin[i]-top[i]));
    }
    return split;
}

// HSP rows: local target, strand index, window (start,length), channel,
// traceback offset, then nine traceback integers. Scores: E, bit score.
namespace {
constexpr int hsp_width = 15;
struct HspTable { const i64* begin; const i32* row; const double* score; };
struct HspRef {
    const i32* data;
    double e, bits;
    i64 lo, hi, serial;
};
struct HspGroup { i64 offset, count, serial; };
}

extern "C" i64 merge_translated_hits(
    i32 nq, i32 nt, i64 k, i64 hsps, double rounds, double cutoff,
    const i32* active, const i64* lengths, const i64* loc_off, const i64* loci, const double* floor,
    const i64* digest_off, const uint64_t* digests, const uint64_t* h0, const uint64_t* h1,
    const char* names, const i64* names_off, const HspTable* input,
    const i64* capacity, i64* starts, i32* out, double* scores
) {
    int failed = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) reduction(|:failed)
#endif
    for (i32 q = 0; q < nq; ++q) {
        try {
            const i32 a = active[q];
            const i64 base = capacity[q];
            i64 dst = base;
            auto emit = [&](const i32* data, double e, double bits) {
                if (dst >= capacity[q+1]) { failed = 1; return; }
                std::copy_n(data, hsp_width, out + hsp_width*dst);
                scores[2*dst] = e; scores[2*dst+1] = bits; ++dst;
            };
            if (a < 0) {
                const auto& prev = input[0];
                for (i64 i = prev.begin[q]; i < prev.begin[q+1]; ++i)
                    emit(prev.row+i*hsp_width, prev.score[2*i], prev.score[2*i+1]);
                starts[q+1] = dst - base;
                continue;
            }
            std::vector<HspRef> hits;
            for (int pass = 1; pass <= 2; ++pass) {
                const auto& h = input[pass];
                const i32 group = pass == 1 ? q : a;
                for (i64 i = h.begin[group]; i < h.begin[group+1]; ++i) {
                    const i32* r = h.row+i*hsp_width;
                    const i32 t = r[0], strand = r[1] & 1;
                    if (t < 0 || t >= nt) { failed = 1; continue; }
                    const i64 lo = i64(r[5]) + r[6], hi = i64(r[5]) + r[7] + 3;
                    i64 best = -1, max_overlap = 0;
                    for (i64 j = loc_off[a]; j < loc_off[a+1]; ++j) {
                        if (loci[3*j] != strand) continue;
                        const i64 overlap = min(hi,loci[3*j+2]) - max(lo,loci[3*j+1]);
                        if (overlap > max_overlap) { best = j; max_overlap = overlap; }
                    }
                    double ev = h.score[2*i];
                    if (best < 0) {
                        if (pass == 2) continue;
                    } else {
                        bool excluded = false;
                        for (i64 s = digest_off[best]; s < digest_off[best+1]; ++s) {
                            if (h0[t] == digests[2*s] && h1[t] == digests[2*s+1]) { excluded = true; break; }
                        }
                        if (excluded) {
                            if (pass == 2) continue;
                        } else {
                            ev = min(1e300, rounds * ev);
                            if (pass == 2) ev = max(ev, floor[best]);
                            if (ev > cutoff) continue;
                        }
                    }
                    const i64 x = strand ? lengths[q]-lo : lo+1;
                    const i64 y = strand ? lengths[q]+1-hi : hi;
                    hits.push_back({r, ev, h.score[2*i+1], min(x,y), max(x,y), i64(hits.size())});
                }
            }
            // First choose non-overlapping HSPs *within* each target. Preserve
            // first encounter for two distinct targets with equal score and name.
            std::sort(hits.begin(), hits.end(), [](const HspRef& x, const HspRef& y) {
                if (x.data[0] != y.data[0]) return x.data[0] < y.data[0];
                if (x.e != y.e) return x.e < y.e;
                if (x.bits != y.bits) return x.bits > y.bits;
                if (x.lo != y.lo) return x.lo < y.lo;
                return x.serial < y.serial;
            });
            std::vector<HspGroup> groups;
            for (i64 i=0; i<i64(hits.size()); ) {
                const i64 start = i;
                i64 count = 0, serial = hits[i].serial;
                while (i<i64(hits.size()) && hits[i].data[0] == hits[start].data[0]) {
                    const HspRef h = hits[i++];
                    serial = min(serial, h.serial);
                    if (count >= hsps) continue;
                    bool overlap = false;
                    for (i64 j=0; j<count; ++j) {
                        const auto& b = hits[start+j];
                        if (2*(min(h.hi,b.hi) - max(h.lo,b.lo) + 1) >= min(h.hi-h.lo,b.hi-b.lo) + 1) {
                            overlap = true; break;
                        }
                    }
                    if (!overlap) hits[start+count++] = h;
                }
                groups.push_back({start,count,serial});
            }
            std::sort(groups.begin(), groups.end(), [&](const HspGroup& g, const HspGroup& h) {
                const auto& x = hits[g.offset]; const auto& y = hits[h.offset];
                if (x.e != y.e) return x.e < y.e;
                if (x.bits != y.bits) return x.bits > y.bits;
                const i32 a = x.data[0], b = y.data[0];
                const int cmp = compare_name(names, names_off, a, b);
                return cmp ? cmp < 0 : g.serial < h.serial;
            });
            for (i64 i=0; i<min<i64>(k,groups.size()); ++i) {
                const auto& g = groups[i];
                for (i64 j=0; j<g.count; ++j) {
                    const auto& h = hits[g.offset+j];
                    emit(h.data,h.e,h.bits);
                }
            }
            starts[q+1] = dst - base;
        } catch (...) { failed = 1; }
    }
    if (failed) return -1;
    starts[0] = 0;
    for (i32 q=0; q<nq; ++q) {
        const i64 from = capacity[q], to = starts[q], n = starts[q+1];
        if (n && from != to) {
            std::memmove(out+to*hsp_width,out+from*hsp_width,n*hsp_width*sizeof(i32));
            std::memmove(scores+to*2,scores+from*2,n*2*sizeof(double));
        }
        starts[q+1] += to;
    }
    return starts[nq];
}

// Return only the row numbers used for profiling, in digest tie order.
// A negative count leaves this query with the reference decimal/tie resolver.

namespace {
struct LabelView {
    const char* letters;
    const i64* offsets;
    i64 count;
    const uint64_t* h0;
    const uint64_t* h1;
};

int compare_labels(const LabelView& x, i32 a, const LabelView& y, i32 b) {
    const i64 na=x.offsets[a+1]-x.offsets[a], nb=y.offsets[b+1]-y.offsets[b];
    const int c=std::memcmp(x.letters+x.offsets[a],y.letters+y.offsets[b],size_t(min(na,nb)));
    return c ? c : ((na>nb)-(na<nb));
}
}

// Partition once by query. Consult UTF-8 bytes, including embedded NULs,
// only when both numeric keys agree. Arrival order breaks remaining ties.
extern "C" i64 parallax_rank_named_hits(
    i64 n, i32 nq, i32 blocks, i64 k, const i32* q, const i32* block, const i32* t,
    const double* ev, const float* bits, const LabelView* view, i64* order
) {
    try {
        std::vector<i64> end(size_t(nq)+1);
        for (i64 r=0; r<n; ++r) {
            if (q[r]<0 || q[r]>=nq || block[r]<0 || block[r]>=blocks ||
                t[r]<0 || t[r]>=view[block[r]].count ||
                !std::isfinite(ev[r]) || !std::isfinite(bits[r])) return -1;
            ++end[q[r]+1];
        }
        i64 running=0;
        for (i64 i=1; i<=nq; ++i) {
            const i64 count=end[i]; end[i]=running; running+=count;
        }
        for (i64 r=0; r<n; ++r) order[end[q[r]+1]++]=r;
        auto less=[=](i64 a,i64 b) {
            if (ev[a]!=ev[b]) return ev[a]<ev[b];
            if (bits[a]!=bits[b]) return bits[a]>bits[b];
            int c=compare_labels(view[block[a]],t[a],view[block[b]],t[b]);
            return c ? c<0 : a<b;
        };
#ifdef _OPENMP
        #pragma omp parallel for
#endif
        for (i32 i=0;i<nq;++i) {
            auto start=order+end[i], past=order+end[i+1];
            if (!std::is_sorted(start,past,less)) std::sort(start,past,less);
        }
        i64 used=0;
        for (i32 i=0;i<nq;++i) {
            const i64 size=min(k,end[i+1]-end[i]);
            if (size && used!=end[i]) std::memmove(order+used,order+end[i],size_t(size)*sizeof(i64));
            used+=size;
        }
        return used;
    } catch (...) { return -1; }
}

extern "C" void parallax_seed_rows(
    i32 nq, i32 blocks, i32 cap, double inclusion, const i64* begin, const i32* target,
    const double* e, const float* bits, const uint64_t* q0, const uint64_t* q1,
    const LabelView* view, const i32* block, i64* rows, i32* count
) {
    using Tier = std::pair<double,double>;
    struct Candidate { i64 row; Tier tier; SeqHash digest; };
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic,32)
#endif
    for (i32 q=0; q<nq; ++q) {
        count[q] = -1;
        try {
            std::vector<i64> seeds;
            for (i64 i=begin[q]; i<begin[q+1]; ++i) if (e[i] < inclusion) seeds.push_back(i);
            if (i64(seeds.size()) > cap) {
                std::sort(seeds.begin(), seeds.end(), [=](i64 a, i64 b) {
                    if (e[a] != e[b]) return e[a] < e[b];
                    if (bits[a] != bits[b]) return bits[a] > bits[b];
                    return a < b;
                });
            }
            std::vector<Candidate> keyed;
            std::vector<SeqHash> unique;
            bool retry = false;
            Tier last;
            for (i64 r : seeds) {
                // The decimal tier is round(log10(E), 6), -round(bits, 5).
                // A binary64 scaling can touch, but cannot jump past, a
                // representable half integer. Defer that case to Python.
                double a = std::log10(max(1e-300, e[r])) * 1e6;
                double b = -double(bits[r]) * 1e5;
                if (std::abs(b) >= 0x1p52 || a-std::floor(a) == 0.5) {
                    retry = true; break;
                }
                // Multiplication of finite FP32 bits by 100000 fits in FP64
                // without rounding. Python rounds an exact tie to even.
                const double f = std::floor(b);
                const double rounded = b-f == 0.5 ? f+double(i64(f)&1) : std::round(b);
                const Tier tier{std::round(a), rounded};
                // Raw E is ordered. Bits can still improve on the next raw
                // E value when it rounds into this same log10 tier.
                if (i64(unique.size()) == cap && tier.first > last.first) break;
                const i32 t = target[r];
                const i32 bi = block ? block[r] : 0;
                if (bi < 0 || bi >= blocks || t < 0 || t >= view[bi].count) { retry = true; break; }
                const SeqHash digest{view[bi].h0[t], view[bi].h1[t]};
                if (digest == SeqHash(q0[q], q1[q])) continue;
                keyed.push_back({r, tier, digest});
                if (i64(unique.size()) < cap && std::find(unique.begin(), unique.end(), digest) == unique.end()) {
                    unique.push_back(digest);
                    if (i64(unique.size()) == cap) last = tier;
                }
            }
            if (retry) continue;
            std::stable_sort(keyed.begin(), keyed.end(), [&](const Candidate& a, const Candidate& b) {
                if (a.tier != b.tier) return a.tier < b.tier;
                if (a.digest != b.digest) return a.digest < b.digest;
                const i32 ba = block ? block[a.row] : 0, bb = block ? block[b.row] : 0;
                return compare_labels(view[ba], target[a.row], view[bb], target[b.row]) < 0;
            });
            unique.clear();
            for (size_t i=0; i<keyed.size(); ++i) {
                const auto& s = keyed[i];
                if (std::find(unique.begin(), unique.end(), s.digest) != unique.end()) continue;
                rows[i64(q)*cap + unique.size()] = s.row;
                unique.push_back(s.digest);
                if (i64(unique.size()) == cap) break;
            }
            if (!retry) count[q] = i32(unique.size());
        } catch (...) { count[q] = -1; }
    }
}

// Read each selected whole row once, into a prefix-offset array whose
// unselected rows have length zero. All work ranges are non-overlapping.
extern "C" int parallax_select_rows(i64 count, i64 n, i64 base, i64 avail, i64 size,
        const i64* rows, const i64* old, const i64* packed, const u8* in, u8* out) {
    if (count < 0 || n < 0 || base < 0 || avail < 0 || size <= 0) return -1;
    if (!count) return 0;
    if (!rows || !old || !packed || !in || !out || packed[n] < 0) return -1;
    int bad = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(|:bad)
#endif
    for (i64 j = 0; j < count; ++j) {
        const i64 r = rows[j];
        if (r < 0 || r >= n || old[r] < base || old[r+1] < old[r] ||
            old[r+1]-base > avail || packed[r] < 0 || packed[r+1] < packed[r] ||
            packed[r+1] > packed[n] || packed[r+1]-packed[r] != old[r+1]-old[r]) {
            bad = 1;
            continue;
        }
        std::memcpy(out + size*packed[r], in + size*(old[r]-base), size*(old[r+1]-old[r]));
    }
    return bad;
}

// The rows already have identical writer digest and size where tied[i] is
// set. Only a *strict* label comparison resolves them without reading the
// remaining row columns. UTF-8 preserves Unicode code point order.
extern "C" int parallax_strict_label_order(i64 n, i64 bytes, const char* text,
        const i64* offsets, const u8* tied) {
    if (n < 1 || bytes < 0 || !text || !offsets || !tied || offsets[0] != 0 || offsets[n] != bytes)
        return 0;
    for (i64 i = 0; i + 1 < n; ++i) {
        if (!tied[i]) continue;
        const i64 a = offsets[i], b = offsets[i+1], c = offsets[i+2];
        if (a < 0 || a > b || b > c || c > bytes) return 0;
        const int order = std::memcmp(text+a, text+b, std::min(b-a, c-b));
        if (order > 0 || (order == 0 && b-a >= c-b)) return 0;
    }
    return 1;
}

extern "C" void profile_seed_rows(
    i32 nq, i32 nt, i32 cap, double inclusion, const i64* begin, const i32* target,
    const double* e, const float* bits, const uint64_t* h0, const uint64_t* h1,
    const uint64_t* q0, const uint64_t* q1, const char* names, const i64* names_off,
    i64* rows, i32* count
) {
    const LabelView view{names,names_off,nt,h0,h1};
    parallax_seed_rows(nq,1,cap,inclusion,begin,target,e,bits,q0,q1,&view,nullptr,rows,count);
}

namespace {
struct RowColumns {
    i32* block;
    i32* target;
    float* value;
    uint64_t* hi;
    uint64_t* lo;
};

struct FoldRow {
    double rank;
    uint64_t hi, lo;
    i32 block, target, position;
    float value;
};

bool before(const FoldRow& a, const FoldRow& b) {
    if ((a.target<0) != (b.target<0)) return b.target<0;
    if (a.rank != b.rank) return a.rank > b.rank;
    if (a.hi != b.hi) return a.hi < b.hi;
    if (a.lo != b.lo) return a.lo < b.lo;
    return a.position < b.position;
}

// Device lists are usually ordered numerically, but may permute equal
// scores arbitrarily. Sort only inverted equal-score runs in that case.
void order_run(FoldRow* a, FoldRow* end) {
    for (auto i=a+1; i<end; ++i) {
        if ((i->target>=0 && i[-1].target<0) ||
            ((i->target<0)==(i[-1].target<0) && i->rank>i[-1].rank)) {
            std::sort(a,end,before);
            return;
        }
    }
    while (a < end) {
        auto b = a+1;
        bool ordered = true;
        while (b < end && (b->target<0)==(a->target<0) && b->rank==a->rank) {
            if (before(*b,b[-1])) ordered = false;
            ++b;
        }
        if (!ordered) std::sort(a,b,before);
        a = b;
    }
}
}

// One independent sorted union per locus. Inputs are the compact rows
// returned by the dense search; multiple prototypes can name the same
// row. Keep the original prototype-dependent scale even in that case.
extern "C" int parallax_prototype_union(
    i64 loci, i64 slots, i32 k, i64 rows, i64 targets, float origin,
    const i32* ids, const float* scores, const i64* source, const float* scale,
    const uint64_t* hi, const uint64_t* lo, i32* out_ids, float* out_scores
) {
    if (loci <= 0 || slots <= 0 || k <= 0 || targets <= 0 || rows < 0 ||
        slots > INT32_MAX/k || loci > INT64_MAX/slots || loci > INT64_MAX/k ||
        rows > INT64_MAX/k || !std::isfinite(origin)) return 0;
    struct Entry {
        i32 target, order;
        float score;
    };
    int failed=0;
#ifdef _OPENMP
    #pragma omp parallel reduction(|:failed)
#endif
    {
        std::vector<Entry> pool;
        std::vector<FoldRow> result;
        try {
            pool.resize(slots*k);
            result.resize(slots*k);
        } catch (...) { failed=1; }
#ifdef _OPENMP
        #pragma omp for
#endif
        for (i64 q=0;q<loci;++q) {
            if (failed) continue;
            auto end=pool.begin();
            for (i64 slot=0;slot<slots;++slot) {
                const i64 s=slot*loci+q, r=source[s];
                if (r<0) continue;
                if (r>=rows) { failed=1; break; }
                for (i32 j=0;j<k;++j) {
                    const i64 pos=r*k+j;
                    const i32 t=ids[pos];
                    if (t<0) continue;
                    // Separate FP32 operations, as in the original array
                    // expression. The build disables multiply-add contraction.
                    const float x=scores[pos]-origin;
                    const float score=origin+(x<0.f ? 0.f : x)*scale[s];
                    if (t>=targets || !std::isfinite(score)) { failed=1; break; }
                    const i32 order=i32(end-pool.begin());
                    *end++={t, order, score};
                }
            }
            if (failed) continue;
            // Stable first occurrence of each target's highest raw score,
            // then the rounded score and digest. Equal digests retain the
            // ascending target order of the first sort.
            std::sort(pool.begin(),end,[](const Entry& a, const Entry& b) {
                if (a.target!=b.target) return a.target<b.target;
                if (a.score!=b.score) return a.score>b.score;
                return a.order<b.order;
            });
            auto last=result.begin();
            for (auto it=pool.begin();it!=end;++it) {
                const i32 t=it->target;
                if (it!=pool.begin() && it[-1].target==t) continue;
                *last++={std::nearbyint(double(it->score)*1e6),hi[t],lo[t],0,t,t,it->score};
            }
            const i32 take=i32(std::min<i64>(last-result.begin(),k));
            if (take<last-result.begin()) std::nth_element(result.begin(),result.begin()+take,last,before);
            std::sort(result.begin(),result.begin()+take,before);
            for (i32 j=0;j<k;++j) {
                out_ids[q*k+j]=j<take ? result[j].target : -1;
                out_scores[q*k+j]=j<take ? result[j].value : -1e9f;
            }
        }
    }
    return !failed;
}

// Preserve top-k(A || B) = top-k(top-k(A) || B), including arrival
// order for colliding digests. Each worker owns one row at a time. The
// input is never changed, including if scratch allocation fails.
extern "C" int parallax_merge_lists(
    i64 height, i32 prior, i32 width, i32 k, i32 block, i64 targets,
    const i32* ids, const float* values, const i64* offsets, i64 blocks,
    const uint64_t* h0, const uint64_t* h1, const RowColumns* in, RowColumns* out
) {
    int failed=0;
#ifdef _OPENMP
    #pragma omp parallel reduction(|:failed)
#endif
    {
        std::vector<FoldRow> buffer;
        try { buffer.resize(size_t(prior)+width); } catch (...) { failed=1; }
#ifdef _OPENMP
        #pragma omp for
#endif
        for (i64 q=0;q<height;++q) {
            if (failed) continue;
            auto data=buffer.data();
            for (i32 j=0;j<prior+width;++j) {
                const bool old=j<prior;
                const i64 pos=old ? q*prior+j : q*width+(j-prior);
                const i32 t=old ? in->target[pos] : ids[pos];
                const i32 b=old ? in->block[pos] : block;
                const float s=old ? in->value[pos] : values[pos];
                if (!std::isfinite(s)) { failed=1; break; }
                auto& a=data[j];
                a.block=b; a.target=t; a.value=s; a.position=j;
                if (targets>=0) {
                    // The input has 24 significant bits. Multiplication by
                    // 10^6 is exact in binary64; NumPy uses rint then divide.
                    a.rank=std::nearbyint(double(s)*1e6)/1e6;
                    if (old) { a.hi=in->hi[pos]; a.lo=in->lo[pos]; }
                    else if (!targets) { a.hi=a.lo=UINT64_MAX; }
                    else if (t>=targets) { failed=1; break; }
                    else { a.hi=h0[max(0,t)]; a.lo=h1[max(0,t)]; }
                } else if (offsets) {
                    if (b<0 || b>=blocks) { failed=1; break; }
                    a.rank=s;
                    // The sign flip gives unsigned ordering of an int64 sum.
                    a.hi=(uint64_t(offsets[b])+uint64_t(t)) ^ (uint64_t(1)<<63);
                    a.lo=0;
                } else {
                    a.rank=s;
                    a.hi=uint32_t(b)^(uint32_t(1)<<31);
                    a.lo=uint32_t(t)^(uint32_t(1)<<31);
                }
            }
            if (failed) continue;
            auto end=data+prior+width, mid=data+prior;
            if (prior && !std::is_sorted(data,mid,before)) order_run(data,mid);
            order_run(mid,end);
            auto l=data, r=mid;
            for (i32 j=0;j<k;++j) {
                const auto& a=(l==mid || (r!=end && before(*r,*l))) ? *r++ : *l++;
                const i64 dest=q*k+j;
                out->block[dest]=a.block; out->target[dest]=a.target; out->value[dest]=a.value;
                if (targets>=0) { out->hi[dest]=a.hi; out->lo[dest]=a.lo; }
            }
        }
    }
    return !failed;
}

extern "C" int gather_aligned_dual_columns(
    i64 n, i64 nt, i64 capacity, const i64* offsets, const u8* aa, const u8* state,
    const float* confidence, const u8* vq_arr, const i32* pq4_arr,
    const i32* target, const i64* source, const i64* dest,
    const i32* q, const i32* t,
    i32* qp, u8* ta, u8* ts, float* tc, u8* tvq, i32* tpq4, u8* thts
) {
    int failed = 0;
    const bool has_tok = (vq_arr != nullptr && pq4_arr != nullptr);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(|:failed)
#endif
    for (i64 s = 0; s < n; ++s) {
        const i64 j = target[s], count = dest[s + 1] - dest[s];
        if (j < 0 || j >= nt || source[s] < 0 || count < 0 || source[s] > capacity - count) {
            failed = 1; continue;
        }
        const i64 base = offsets[j], size = offsets[j + 1] - base;
        for (i64 k = 0; k < count; ++k) {
            const i64 a = source[s] + k, b = dest[s] + k, pos = t[a];
            if (pos < 0 || pos >= size) { failed = 1; break; }
            const i64 gpos = base + pos;
            const u8 v = state[gpos];
            qp[b] = q[a];
            ta[b] = aa[gpos];
            ts[b] = v & 31u;
            tc[b] = confidence[v >> 5];
            tvq[b] = has_tok ? vq_arr[gpos] : (v & 31u);
            tpq4[b] = has_tok ? pq4_arr[gpos] : 0;
            thts[b] = has_tok ? 1u : 0u;
        }
    }
    return failed;
}

extern "C" void henikoff_dual_profiles_batch_cpp(
    i32 n_jobs,
    const i64* job_q_base,
    const i32* job_q_len,
    const i64* job_out_base,
    const i32* job_seed_off,
    const i64* seed_col_off,
    const i32* col_qp,
    const u8*  col_ta,
    const u8*  col_ts,
    const float* col_cp,
    const float* col_tc,
    const u8*  col_vq,
    const i32* col_pq4,
    const u8*  col_hts,
    const u8*  q_aa_flat,
    const u8*  q_3di_flat,
    const i8*  q_prof_flat,
    const float* q_conf_flat,
    const i8*  q_z_flat,
    const u8*  q_tok_enc_flat,
    const u8*  rep_mask_flat,
    const double* exp_beta_m3di,
    const float* c256_f32,
    const float* pq_cb_f32,
    double beta,
    double prof_scale,
    double mu_conf_rev,
    double c_cal_val,
    u8* out_3di_flat,
    i8* out_prof_flat,
    float* out_conf_flat,
    u8* out_upd_mask,
    i8* out_z_flat,
    float* out_tok_conf_flat,
    u8* out_tok_enc_flat
) {
    if (n_jobs <= 0) return;
    const double inv_beta = 1.0 / beta;
    const double inv_ps = 1.0 / prof_scale;
    const bool do_tok = (q_z_flat != nullptr && out_z_flat != nullptr && pq_cb_f32 != nullptr);
    const bool has_c256 = (c256_f32 != nullptr && col_vq != nullptr && col_hts != nullptr);
    const double denom_phi = std::max(0.05, c_cal_val - mu_conf_rev);

#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        std::vector<i32> col_map;
        std::vector<i32> act_cols;
        std::vector<i32> aa_cnt;
        std::vector<double> inv_k_aa;
        std::vector<double> uh_seq;
        std::vector<double> fam_sum;
        std::vector<double> fam_tc;
        std::vector<double> state_w;
        std::vector<double> fam_tok_sum;
        std::vector<double> fam_phi_sum;
        std::vector<double> r_vec_acc;

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 4)
#endif
        for (i32 ji = 0; ji < n_jobs; ++ji) {
            const i64 qb = job_q_base[ji];
            const i32 Lq = job_q_len[ji];
            const i64 ob = job_out_base[ji];
            if (Lq <= 0) continue;

            std::memcpy(out_3di_flat + ob, q_3di_flat + qb, (size_t)Lq);
            std::memcpy(out_prof_flat + ob * 20, q_prof_flat + qb * 20, (size_t)Lq * 20);
            std::memcpy(out_conf_flat + ob, q_conf_flat + qb, (size_t)Lq * sizeof(float));
            if (out_upd_mask != nullptr) std::memset(out_upd_mask + ob, 0, (size_t)Lq);
            if (do_tok) {
                if (rep_mask_flat == nullptr) {
                    std::memcpy(out_z_flat + ob * 64, q_z_flat + qb * 64, (size_t)Lq * 64);
                } else {
                    for (i32 p = 0; p < Lq; ++p) {
                        if (!rep_mask_flat[ob + p]) {
                            std::memcpy(out_z_flat + (ob + p) * 64, q_z_flat + (qb + p) * 64, 64);
                        }
                    }
                }
                if (out_tok_conf_flat != nullptr) {
                    std::memcpy(out_tok_conf_flat + ob, q_conf_flat + qb, (size_t)Lq * sizeof(float));
                }
            }

            const i32 s_lo = job_seed_off[ji], s_hi = job_seed_off[ji + 1];
            const i32 M_s = s_hi - s_lo;
            if (M_s <= 0) continue;

            if ((i32)col_map.size() < Lq) col_map.assign((size_t)Lq, -1);
            act_cols.clear();

            for (i32 si = s_lo; si < s_hi; ++si) {
                const i64 c0 = seed_col_off[si], c1 = seed_col_off[si + 1];
                for (i64 k = c0; k < c1; ++k) {
                    const i32 qp = col_qp[k];
                    if (qp >= 0 && qp < Lq && col_ta[k] < 20 && col_ts[k] < 20 && col_cp[k] > 1e-6f && q_aa_flat[qb + qp] < 20) {
                        if (col_map[qp] == -1) {
                            col_map[qp] = 1;
                            act_cols.push_back(qp);
                        }
                    }
                }
            }
            const i32 C = (i32)act_cols.size();
            if (C == 0) continue;
            std::sort(act_cols.begin(), act_cols.end());
            for (i32 ci = 0; ci < C; ++ci) col_map[act_cols[ci]] = ci;

            aa_cnt.assign((size_t)C * 20, 0);
            for (i32 ci = 0; ci < C; ++ci) {
                const int qa = (int)q_aa_flat[qb + act_cols[ci]];
                if (qa < 20) aa_cnt[(size_t)ci * 20 + qa] += 1;
            }
            for (i32 si = s_lo; si < s_hi; ++si) {
                const i64 c0 = seed_col_off[si], c1 = seed_col_off[si + 1];
                for (i64 k = c0; k < c1; ++k) {
                    const i32 qp = col_qp[k];
                    if (qp >= 0 && qp < Lq && col_ta[k] < 20 && col_ts[k] < 20 && col_cp[k] > 1e-6f && q_aa_flat[qb + qp] < 20) {
                        const i32 ci = col_map[qp];
                        if (ci >= 0) aa_cnt[(size_t)ci * 20 + (int)col_ta[k]] += 1;
                    }
                }
            }

            inv_k_aa.resize((size_t)C);
            double u0_sum = 0.0;
            for (i32 ci = 0; ci < C; ++ci) {
                int k_distinct = 0;
                const i32* cnt_r = aa_cnt.data() + (size_t)ci * 20;
                for (int a = 0; a < 20; ++a) if (cnt_r[a] > 0) ++k_distinct;
                const double inv_k = 1.0 / (double)max(1, k_distinct);
                inv_k_aa[ci] = inv_k;
                const int qa = (int)q_aa_flat[qb + act_cols[ci]];
                const int cq = (qa < 20) ? max(1, cnt_r[qa]) : 1;
                u0_sum += inv_k / (double)cq;
            }
            const double u0_seq = u0_sum / (double)C;

            uh_seq.assign((size_t)M_s, 0.0);
            for (i32 mi = 0; mi < M_s; ++mi) {
                const i64 c0 = seed_col_off[s_lo + mi], c1 = seed_col_off[s_lo + mi + 1];
                double s_w = 0.0;
                i32 n_c = 0;
                for (i64 k = c0; k < c1; ++k) {
                    const i32 qp = col_qp[k];
                    if (qp >= 0 && qp < Lq && col_ta[k] < 20 && col_ts[k] < 20 && col_cp[k] > 1e-6f && q_aa_flat[qb + qp] < 20) {
                        const i32 ci = col_map[qp];
                        if (ci >= 0) {
                            const int ch = max(1, aa_cnt[(size_t)ci * 20 + (int)col_ta[k]]);
                            s_w += inv_k_aa[ci] / (double)ch;
                            ++n_c;
                        }
                    }
                }
                if (n_c > 0) uh_seq[mi] = s_w / (double)n_c;
            }

            fam_sum.assign((size_t)C, 0.0);
            fam_tc.assign((size_t)C, 0.0);
            state_w.assign((size_t)C * 20, 0.0);
            if (do_tok) {
                fam_tok_sum.assign((size_t)C, 0.0);
                fam_phi_sum.assign((size_t)C, 0.0);
                r_vec_acc.assign((size_t)C * 64, 0.0);
            }

            for (i32 mi = 0; mi < M_s; ++mi) {
                const double uh_m = uh_seq[mi];
                if (uh_m <= 0.0) continue;
                const i64 c0 = seed_col_off[s_lo + mi], c1 = seed_col_off[s_lo + mi + 1];
                for (i64 k = c0; k < c1; ++k) {
                    const i32 qp = col_qp[k];
                    if (qp >= 0 && qp < Lq && col_ta[k] < 20 && col_ts[k] < 20 && col_cp[k] > 1e-6f && q_aa_flat[qb + qp] < 20) {
                        const i32 ci = col_map[qp];
                        if (ci >= 0) {
                            const double we = uh_m * (double)col_cp[k];
                            const double tc_k = (double)col_tc[k];
                            fam_sum[ci] += we;
                            fam_tc[ci] += we * tc_k;
                            double* sw_r = state_w.data() + (size_t)ci * 20;
                            if (has_c256 && col_hts[k] > 0) {
                                const float* cr = c256_f32 + (size_t)col_vq[k] * 20;
                                for (int a = 0; a < 20; ++a) sw_r[a] += we * (double)cr[a];
                            } else {
                                sw_r[(int)col_ts[k]] += we;
                            }
                            if (do_tok && col_hts != nullptr && col_hts[k] > 0 && col_pq4 != nullptr) {
                                const uint32_t pk = (uint32_t)col_pq4[k];
                                const float* p0 = pq_cb_f32 + (0 * 256 + (pk & 255u)) * 16;
                                const float* p1 = pq_cb_f32 + (1 * 256 + ((pk >> 8) & 255u)) * 16;
                                const float* p2 = pq_cb_f32 + (2 * 256 + ((pk >> 16) & 255u)) * 16;
                                const float* p3 = pq_cb_f32 + (3 * 256 + ((pk >> 24) & 255u)) * 16;
                                double z_dec[64];
                                double n2 = 0.0;
                                for (int d = 0; d < 16; ++d) {
                                    z_dec[d] = p0[d]; z_dec[16 + d] = p1[d];
                                    z_dec[32 + d] = p2[d]; z_dec[48 + d] = p3[d];
                                }
                                for (int d = 0; d < 64; ++d) n2 += z_dec[d] * z_dec[d];
                                const double inv_n = 1.0 / std::max(1e-8, std::sqrt(n2));
                                double* rv = r_vec_acc.data() + (size_t)ci * 64;
                                for (int d = 0; d < 64; ++d) rv[d] += we * (z_dec[d] * inv_n);
                                fam_tok_sum[ci] += we;
                                const double phi_sd = std::max(0.0, std::min(1.0, (tc_k - mu_conf_rev) / denom_phi));
                                fam_phi_sum[ci] += we * phi_sd;
                            }
                        }
                    }
                }
            }

            for (i32 ci = 0; ci < C; ++ci) {
                const i32 qp = act_cols[ci];
                const double fsum = fam_sum[ci];
                if (fsum <= 1e-9) continue;
                const i64 qpos = qb + qp;
                const i64 opos = ob + qp;
                const int q3_raw = (int)(q_3di_flat[qpos] & 0x1F);
                const float qcf = q_conf_flat[qpos];
                const bool q_has = (q3_raw < 20) && (qcf > 0.0f);
                const double u0 = q_has ? u0_seq : 0.0;
                const double w_tot = max(1e-12, u0 + fsum);
                const double inv_wt = 1.0 / w_tot;
                const double theta_0 = u0 * inv_wt;
                const double* sw = state_w.data() + (size_t)ci * 20;

                int best_st = 0;
                double best_pm = -1.0;
                for (int a = 0; a < 20; ++a) {
                    double pm = sw[a] * inv_wt + ((q_has && a == q3_raw) ? theta_0 : 0.0);
                    if (pm > best_pm) { best_pm = pm; best_st = a; }
                }

                const i8* qp_row = q_prof_flat + qpos * 20;
                i8* out_row = out_prof_flat + opos * 20;
                for (int b = 0; b < 20; ++b) {
                    double l_q0 = q_has ? std::exp(beta * ((double)qp_row[b] * inv_ps)) : 1.0;
                    double l_fam = 0.0;
                    for (int a = 0; a < 20; ++a) {
                        const double pa = sw[a];
                        if (pa > 0.0) l_fam += (pa * inv_wt) * exp_beta_m3di[a * 20 + b];
                    }
                    double l_mix = max(1e-6, theta_0 * l_q0 + l_fam);
                    double s_new = std::log(l_mix) * inv_beta;
                    double q_val = std::nearbyint(s_new * prof_scale);
                    if (q_val > 127.0) q_val = 127.0;
                    else if (q_val < -127.0) q_val = -127.0;
                    out_row[b] = (i8)q_val;
                }
                out_3di_flat[opos] = (u8)best_st;
                if (!q_has) {
                    double fc = fam_tc[ci] / max(1e-12, fsum);
                    if (fc < 0.0) fc = 0.0; else if (fc > 1.0) fc = 1.0;
                    out_conf_flat[opos] = (float)fc;
                }
                if (out_upd_mask != nullptr) out_upd_mask[opos] = 1;

                if (do_tok && fam_tok_sum[ci] > 1e-9) {
                    const bool is_rep = (rep_mask_flat != nullptr && rep_mask_flat[opos] > 0);
                    if (!is_rep) {
                        const i8* qz_r = q_z_flat + qpos * 64;
                        double qz_n2 = 0.0;
                        for (int d = 0; d < 64; ++d) qz_n2 += (double)qz_r[d] * (double)qz_r[d];
                        const bool q_enc_ok = (q_tok_enc_flat != nullptr) ? (q_tok_enc_flat[qpos] > 0) : q_has;
                        const bool q_has_tok = q_enc_ok && (qz_n2 > 1.0);
                        const double u0_t = q_has_tok ? u0_seq : 0.0;
                        const double wt_t = max(1e-12, u0_t + fam_tok_sum[ci]);
                        const double inv_wtt = 1.0 / wt_t;
                        const double th0_t = u0_t * inv_wtt;
                        const double inv_qzn = q_has_tok ? (1.0 / std::max(1e-6, std::sqrt(qz_n2))) : 0.0;
                        const double* rv = r_vec_acc.data() + (size_t)ci * 64;
                        double R_v[64];
                        double r2 = 0.0;
                        for (int d = 0; d < 64; ++d) {
                            R_v[d] = th0_t * ((double)qz_r[d] * inv_qzn) + rv[d] * inv_wtt;
                            r2 += R_v[d] * R_v[d];
                        }
                        const double r_coh = std::sqrt(r2);
                        const double inv_rc = 1.0 / std::max(1e-8, r_coh);
                        i8* oz_r = out_z_flat + opos * 64;
                        for (int d = 0; d < 64; ++d) {
                            double qv = std::nearbyint((R_v[d] * inv_rc) * 127.0);
                            if (qv > 127.0) qv = 127.0; else if (qv < -127.0) qv = -127.0;
                            oz_r[d] = (i8)qv;
                        }
                        if (out_tok_conf_flat != nullptr) {
                            const double phi_q0 = q_has_tok ? std::max(0.0, std::min(1.0, ((double)qcf - mu_conf_rev) / denom_phi)) : 0.0;
                            const double bar_phi = th0_t * phi_q0 + fam_phi_sum[ci] * inv_wtt;
                            const double eff_phi = std::max(0.0, std::min(1.0, bar_phi * r_coh));
                            out_tok_conf_flat[opos] = (float)(mu_conf_rev + eff_phi * denom_phi);
                        }
                    }
                    if (out_tok_enc_flat != nullptr) out_tok_enc_flat[opos] = 1;
                }
            }

            for (i32 ci = 0; ci < C; ++ci) col_map[act_cols[ci]] = -1;
        }
    }
}

// Match the eight lanes and 128-term leaf of NumPy pairwise sum.
static double fold_sum(const double* a, i64 count) {
    if (count < 8) {
        double v = -0.;
        for (i64 i=0; i<count; ++i) v += a[i];
        return v;
    }
    if (count > 128) {
        i64 middle = count / 2;
        middle -= middle % 8;
        return fold_sum(a, middle) + fold_sum(a + middle, count - middle);
    }
    double s[8];
    for (int k=0; k<8; ++k) s[k]=a[k];
    i64 i=8;
    for (; i+8<=count; i+=8)
        for (int k=0; k<8; ++k) s[k]+=a[i+k];
    double v = ((s[0]+s[1])+(s[2]+s[3]))+((s[4]+s[5])+(s[6]+s[7]));
    for (; i<count; ++i) v+=a[i];
    return v;
}

// One worker owns an entire ordered seed list. Decode only one product
// vector per thread; no seed-by-dimension array or parallel accumulation
// across different pieces of the same sum is needed.
extern "C" void parallax_raw_moments(i64 n, i64 m, i64 codes, i64 width,
        const i64* starts, const u8* index, const float* cb, const double* weight,
        const double* phi, const double* length, double* result, double* totals) {
    i64 d=m*width;
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        std::vector<double> x(d), squares(d);
#ifdef _OPENMP
        #pragma omp for schedule(dynamic)
#endif
        for (i64 i=0;i<n;++i) {
            double* dst=result+i*d;
            double w_sum=0., phi_sum=0., length_sum=0., w2=0.;
            std::fill(dst,dst+d,0.);
            for (i64 s=starts[i];s<starts[i+1];++s) {
                const double eff=weight[s]*phi[s];
                if (!std::isfinite(eff) || !(eff>1e-12) || !std::isfinite(length[s])) continue;
                for (i64 k=0;k<m;++k) {
                    const float* piece=cb+(k*codes+index[s*m+k])*width;
                    for (i64 l=0;l<width;++l) {
                        const double y=piece[l];
                        x[k*width+l]=y;
                        squares[k*width+l]=y*y;
                    }
                }
                const double norm=std::sqrt(fold_sum(squares.data(),d));
                if (!std::isfinite(norm)) continue;
                const double den=max(1e-8,norm);
                for (i64 l=0;l<d;++l) dst[l]+=eff*(x[l]/den);
                w_sum+=eff; phi_sum+=eff*phi[s]; length_sum+=eff*length[s]; w2+=eff*eff;
            }
            totals[4*i]=w_sum; totals[4*i+1]=phi_sum; totals[4*i+2]=length_sum; totals[4*i+3]=w2;
        }
    }
}

// Segment prefix sums without an array per residue. A segment starts from
// zero once, then all additions and differences are in cumsum order.
extern "C" void folded_prefix(i64 n,i64 stride,const i64 *offset,
           const u8* t,const float* lut,double* diff) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for(i64 a=0;a<n;a+=stride){
        const i64 end=min(a+stride,n);
        double run=0;
        for(i64 i=a;i<end;++i){
            const double last=run;
            for(i64 j=offset[i];j<offset[i+1];++j) run+=(double)lut[t[j]>>5];
            diff[i]=run-last;
        }
    }
}

// All three products use exactly the same target row set and 32K
// matrix boundaries. Stable counting order avoids three full sorts.
extern "C" void parallax_fold_scatter(i64 n,i64 width,i64 groups,const i64* index,i64 *order,i64* ends){
    std::fill_n(ends,groups,i64(0));
    for(i64 i=0;i<n;++i)++ends[index[i]/width];
    i64 offset=0;
    for(i64 g=0;g<groups;++g){const auto m=ends[g];ends[g]=offset;offset+=m;}
    for(i64 i=0;i<n;++i)order[ends[index[i]/width]++]=i;
}


// Merge frame lookups by target, with a total order on ties. The first
// occurrence survives equal duplicate scores, exactly as for stable sorts.
extern "C" void parallax_fold_frames(i64 rows,i64 count,const i32* ids,const float* scores,
        i32* label,float* value){
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        std::vector<i64> index(3*count);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for(i64 w=0;w<rows;w++){
            const i32* id=ids+3*count*w;
            const float* sc=scores+3*count*w;
            i64 n=0;
            for(i64 i=0;i<3*count;i++)if(id[i]>=0)index[n++]=i;
            std::sort(index.begin(),index.begin()+n,[&](i64 i,i64 j){
                if(id[i]!=id[j])return id[i]<id[j];
                if(sc[i]!=sc[j])return sc[i]>sc[j];
                return i<j;
            });
            i64 m=0;
            for(i64 i=0;i<n;i++){
                const auto row=index[i];
                if(!m || id[row]!=id[index[m-1]])index[m++]=row;
            }
            const i64 k=std::min(m,count);
            std::partial_sort(index.begin(),index.begin()+k,index.begin()+m,[&](i64 i,i64 j){
                return sc[i]!=sc[j] ? sc[i]>sc[j] : id[i]<id[j];
            });
            for(i64 j=0;j<count;j++){
                label[w*count+j]=j<k ? id[index[j]] : -1;
                if(value)value[w*count+j]=j<k ? sc[index[j]] : -1.e9f;
            }
        }
    }
}

// All three previous values participate in the same argmax. Strict
// comparisons retain the first state on ties; staying beats an equally
// valued switch. Caller-provided scratch spans exactly three bytes per row.
extern "C" double parallax_frame_path(i64 n, const double* emissions, double penalty,
                                         u8* previous, i64* path) {
    double h[3] = {};
    auto winner=[&] {
        int p=h[1]>h[0]?1:0;
        return h[2]>h[p]?2:p;
    };
    for(i64 k=0;k<n;++k){
        int p=winner();
        double cross=h[p]-penalty;
        for(int j=0;j<3;++j){
            bool stay=h[j]>=cross;
            previous[3*k+j]=stay?j:p;
            h[j]=(stay?h[j]:cross)+emissions[n*j+k];
        }
    }
    int p=winner();
    double best=h[p];
    for(i64 k=n;k-->0;){path[k]=p;p=previous[3*k+p];}
    return best;
}


#include <unordered_map>
// Every query occupies a contiguous slice. Keep target encounter ranks
// independent of scheduling. Only equal-target windows need an ordering
// by side, query coordinates and (finally) input row, in that order.
extern "C" i64 parallax_cluster_windows(i64 groups,const i64* starts,i64 cap,double nt_per_aa,
        const i32* side,const i32* target,const i32* off,const i32* span,
        const double* ev,const float* bits,const i32* trace,
        i64* winners,i64* rank,i32* begin,i32* length,u8* multi) {
    try {
        std::vector<i64> counts(groups),ranks(groups);
        int failed=0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic) reduction(|:failed)
#endif
        for(i64 q=0;q<groups;++q)try {
            const i64 first=starts[q],end=starts[q+1];
            std::unordered_map<int,i64> order;
            std::vector<std::pair<i64,i64>> rows;
            rows.reserve(end-first);
            for(i64 i=first;i<end;++i)if(trace[9*i+4]>0){
                auto iter=order.emplace(target[i],i64(order.size())).first;
                if(iter->second<cap)rows.emplace_back(iter->second,i);
            }
            auto lo=[&](i64 i){return i64(off[i])+trace[9*i];};
            auto hi=[&](i64 i){return i64(off[i])+trace[9*i+1]+3;};
            auto t0=[&](i64 i){return i64(trace[9*i+2]);};
            auto t1=[&](i64 i){return i64(trace[9*i+3]);};
            std::sort(rows.begin(),rows.end(),[&](const auto& a,const auto& b){
                if(a.first!=b.first)return a.first<b.first;
                i64 i=a.second,j=b.second;
                if(side[i]!=side[j])return side[i]<side[j];
                if(lo(i)!=lo(j))return lo(i)<lo(j);
                if(hi(i)!=hi(j))return hi(i)<hi(j);
                return i<j;
            });
            ranks[q]=min(cap,i64(order.size()));
            i64 at=first;
            for(i64 m=0;m<i64(rows.size());){
                auto [group,root]=rows[m++];
                i64 win=root, last=root, low=t0(root);
                int x=off[root],y=x+span[root];
                while(m<i64(rows.size()) && rows[m].first==group){
                    const i64 next=rows[m].second;
                    if(side[next]!=side[last] || hi(next)<=hi(last) || t1(next)<t1(last))break;
                    const i64 dq=lo(next)-hi(last),ds=t0(next)-t1(last);
                    const i64 prev_aa=max(i64(1),(hi(last)-lo(last))/3);
                    const bool ov_same_exon=(dq<0 && ds<=prev_aa);
                    const bool gap_same_exon=(dq>=0 && ds>=0 && dq<=i64(nt_per_aa*double(max(i64(1),ds))) && std::abs(dq/3.-double(ds))<=double(max(i64(1),ds)));
                    if(!(ov_same_exon || gap_same_exon))break;
                    i64 new_low=min(low,t0(next));
                    const i64 width=max(i64(1),t1(next)-new_low+1);
                    if(hi(next)-lo(root)>i64(nt_per_aa*width)+span[root])break;
                    if(ev[next]<ev[win] || (ev[next]==ev[win] && bits[next]>bits[win]))win=next;
                    x=min(x,off[next]);y=max(y,off[next]+span[next]);
                    last=next; low=new_low; ++m;
                }
                rank[at]=group; winners[at]=win; begin[at]=x;length[at]=y-x;
                multi[at]=last!=root; ++at;
            }
            counts[q]=at-first;
        }catch(...){failed=1;}
        if(failed)return -1;
        i64 global=0,n=0;
        for(i64 q=0;q<groups;++q){
            for(i64 k=0;k<counts[q];++k){
                i64 i=starts[q]+k;
                rank[n]=global+rank[i]; winners[n]=winners[i];
                begin[n]=begin[i]; length[n]=length[i]; multi[n]=multi[i]; ++n;
            }
            global+=ranks[q];
        }
        return n;
    }catch(...){return -1;}
}


// Sort a separate interval for each independent group. The final key is
// the previous order, including when both primary scores are equal.
extern "C" int parallax_segment_order(i64 groups,const i64* starts,const i64* source,
            const double* ev,const float* bits,const i64* lengths,
            const i32* strand,const i32* trace,const i32* offset,i64 cap,
            const i32* target,const i64* canonical,const i32* span,
            i64* order,u8* keep){
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for(i64 r=0;r<groups;r++){
        const i64 a=starts[r], b=starts[r+1];
        for(i64 j=a;j<b;j++)order[j]=j;
        if(b<=a+1)continue;
        if(target){
            std::sort(order+a,order+b,[&](i64 i,i64 j){
                if(target[i]!=target[j])return target[i]<target[j];
                if(canonical[i]!=canonical[j])return canonical[i]<canonical[j];
                if(span[i]!=span[j])return span[i]<span[j];
                return i<j;
            });
            continue;
        }
        std::sort(order+a,order+b,[&](i64 i,i64 j){
            i64 l=source[i],h=source[j];
            if(ev[l]!=ev[h])return ev[l]<ev[h];
            if(bits[l]!=bits[h])return bits[l]>bits[h];
            return i<j;
        });
        if(!cap)continue;
        auto interval=[&](i64 i){
            i64 s=strand[source[i]], l=i64(offset[i])+trace[9*i]+1,h=i64(offset[i])+trace[9*i+1]+3;
            if(s&1){l=lengths[s>>1]+1-l;h=lengths[s>>1]+1-h;}
            return std::make_pair(min(l,h),max(l,h));
        };
        i64 n=a;
        for(i64 pos=a;pos<b && n-a<cap;pos++){
            const auto [l,h]=interval(order[pos]);
            bool add=true;
            for(i64 k=a;k<n;k++){
                const auto [u,v]=interval(order[k]);
                if(2*(min(h,v)-max(l,u)+1)>=min(h-l+1,v-u+1)){add=false;break;}
            }
            if(add)order[n++]=order[pos];
        }
        std::fill(keep+n,keep+b,u8(0));
    }
    return 1;
}

// Previously each new traceback wave regrouped and globally sorted the
// complete candidate vector. Each query can instead compute its own exact
// order statistic using the best valid observed score for each target.
// All unvisited windows of a competitive target travel together; a score
// equal to the current bound is deliberately still eligible.
extern "C" int parallax_trace_rank(i64 groups,const i64* starts,const i64* target,
        const double* values,const u8* visited,const u8* valid,i64 k,double factor,u8* pending){
    int failed=0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) reduction(|:failed)
#endif
    for(i64 lane=0;lane<groups;++lane)try{
        const i64 start=starts[lane],end=starts[lane+1];
        std::vector<double> heads;
        heads.reserve(end-start);
        if(target){
            std::unordered_map<i64,double> seen;
            seen.reserve(end-start);
            for(i64 r=start;r<end;++r)if(visited[r]&&valid[r]){
                const auto insert=seen.emplace(target[r],values[r]);
                if(!insert.second)insert.first->second=min(insert.first->second,values[r]);
            }
            for(const auto& e:seen)heads.push_back(e.second);
        }else{
            for(i64 r=start;r<end;++r)if(visited[r]&&valid[r])heads.push_back(values[r]);
        }
        double bound=std::numeric_limits<double>::infinity();
        if(k>0 && k<=i64(heads.size())){
            auto it=heads.begin()+k-1;
            std::nth_element(heads.begin(),it,heads.end());
            bound=*it*factor;
        }
        if(!target){
            for(i64 r=start;r<end;++r)pending[r]=!visited[r] && values[r]<=bound;
        }else{
            std::unordered_map<i64,bool> live;
            for(i64 r=start;r<end;++r)if(!visited[r] && values[r]<=bound)live.emplace(target[r],true);
            for(i64 r=start;r<end;++r)pending[r]=!visited[r] && live.count(target[r]);
        }
    }catch(...){failed=1;}
    return !failed;
}

// Logarithmic work queues change only the order of independent matrix
// evaluations. The largest length products start first, with equal-bit-
// length ties in input order. This avoids a full pair-array comparison sort.
extern "C" int parallax_work_order(i64 n, const i64* width, const i32* height, i64* order){
    auto bucket=[](uint64_t value){
        int b=0;
        for(int s=32;s;s>>=1)if(value>>s){b+=s;value>>=s;}
        return b;
    };
    i64 counts[64]={};
    for(i64 i=0;i<n;++i){
        if(width[i]<0 || width[i]>INT32_MAX || height[i]<0)return 0;
        ++counts[bucket(uint64_t(width[i])*height[i])];
    }
    i64 active=0;
    for(int b=63;b>=0;--b){
        i64 m=counts[b];counts[b]=active;active+=m;
    }
    for(i64 i=0;i<n;++i)order[counts[bucket(uint64_t(width[i])*height[i])]++]=i;
    return 1;
}

// Evaluate the release's binary64 continued fraction in the same order as
// its batch scalar reference (including the final iteration); no convergence
// approximation or external-library CDF is substituted here.
static double folded_cf(double a,double b,double x) {
    auto floor_d=[](double d){return std::abs(d)<1e-30 ? 1e-30 : d;};
    const double ab=a+b, ap=a+1., am=a-1.;
    double c=1., d=1./floor_d(1.-ab*x/ap), h=d;
    auto step=[&](double q){
        d=floor_d(1.+q*d); c=floor_d(1.+q/c);
        d=1./d; h*=d*c;
    };
    for(int m=1;m<80;++m){
        double s=m*2.;
        step(m*(b-m)*x/((am+s)*(a+s)));
        step(-(a+m)*(ab+m)*x/((a+s)*(ap+s)));
    }
    return h;
}
static void finish_fold(i64 n,const double* z,double nu,double scale,double log_beta,double* out,const double* fractions){
    const double a=.5*nu,b=.5, threshold=(a+1.)/(a+b+2.);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for(i64 i=0;i<n;++i){
        if(z[i]<=0.) {out[i]=0.;continue;}
        const double u=z[i]/scale, v=u*u, x=nu/(nu+v);
        const double log_x=-std::log1p(v/nu), rest=max(1e-300,v/(nu+v));
        if(x<threshold){
            double cf=fractions?fractions[i]:folded_cf(a,b,x);
            double p=a*log_x+b*std::log(rest)-log_beta+std::log(max(1e-300,cf/a));
            out[i]=max(0.,-p);
        }else{
            double cf=fractions?fractions[i]:folded_cf(b,a,rest);
            double p=std::exp(b*std::log(rest)+a*log_x-log_beta)*(cf/b);
            out[i]=max(0.,-std::log1p(-min(1.-1e-16,max(0.,p))));
        }
    }
}
extern "C" void parallax_fold_survival(i64 n,const double* z,double nu,double scale,double log_beta,double* out){
    finish_fold(n,z,nu,scale,log_beta,out,nullptr);
}
extern "C" void parallax_fold_log_tail(i64 n,const double* z,double nu,double scale,double log_beta,double* out,const double* fractions){
    finish_fold(n,z,nu,scale,log_beta,out,fractions);
}

// The three phases share a switch cost. Keep the first maximum (including
// the first NaN, as in NumPy argmax) and prefer staying on a tie. All
// comparisons use the previous column, before adding the next observation.
static int first_maximum(const double* v) {
    int best = 0;
    for (int i = 1; i != 3; ++i) {
        if (v[i] > v[best] || (std::isnan(v[i]) && !std::isnan(v[best]))) best = i;
    }
    return best;
}

extern "C" double parallax_three_paths(i64 n, double cost, const double* emission,
                                       u8* decisions, i64* states) {
    double v[3] = {};
    for (i64 i = 0; i < n; ++i) {
        const int best = first_maximum(v);
        const double change = v[best] - cost;
        for (int p = 0; p < 3; ++p) {
            const bool stay = v[p] >= change;
            decisions[3*i+p] = u8(stay ? p : best);
            v[p] = (stay ? v[p] : change) + emission[p*n+i];
        }
    }
    int p = first_maximum(v);
    const double value = v[p];
    for (i64 i = n; i-- > 0;) {
        states[i] = p;
        p = decisions[3*i+p];
    }
    return value;
}

// Each destination has an ordered stream of increments, possibly split
// across input windows. Vectorize across coordinates, never across records.
// Build with -ffp-contract=off to round the product before addition.
extern "C" void parallax_add_vectors(i64 n, i64 width, const i64* rows,
                                      const u8* valid, const double* weights,
                                      const double* values, double* total) {
    for (i64 i = 0; i < n; ++i) {
        if (!valid[i]) continue;
        double* dst = total + rows[i] * width;
        const double* src = values + i * width;
        const double w = weights[i];
        for (i64 j = 0; j < width; ++j) dst[j] += w * src[j];
    }
}
