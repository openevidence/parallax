#ifdef _OPENMP
#include <omp.h>
#endif
#include <cstring>
#include <cstdio>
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

extern "C" i32 parallax_arrays_abi_version() { return 4; }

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
                const int x = (int)(states[pos] & 31u);
                if (x >= 20) continue;
                double s = 0.0;
                i64 used = 0;
                const i64 begin = max(i64(0), i - half), end = min(count, i + half + 1);
                for (i64 k = begin; k < end; ++k) {
                    if (k == i) continue;
                    const i64 at = start + ph + step * k;
                    if (aa[at] >= 20) continue;
                    const int y = (int)(states[at] & 31u);
                    if (y >= 20) continue;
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

static inline void fft_radix2_inplace_cpp(double* re, double* im, i64 n, bool invert) {
    i64 j = 0;
    for (i64 i = 1; i < n; ++i) {
        i64 bit = n >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    const double pi_c = 3.141592653589793238462643383279502884;
    const double sign = invert ? 1.0 : -1.0;
    for (i64 len = 2; len <= n; len <<= 1) {
        const i64 half = len >> 1;
        const double ang = sign * (2.0 * pi_c / double(len));
        const double wlen_r = std::cos(ang);
        const double wlen_i = std::sin(ang);
        for (i64 i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (i64 k = 0; k < half; ++k) {
                const i64 u_idx = i + k, v_idx = u_idx + half;
                const double ur = re[u_idx], ui = im[u_idx];
                const double vr = re[v_idx] * wr - im[v_idx] * wi;
                const double vi = re[v_idx] * wi + im[v_idx] * wr;
                re[u_idx] = ur + vr; im[u_idx] = ui + vi;
                re[v_idx] = ur - vr; im[v_idx] = ui - vi;
                const double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
    if (invert) {
        const double inv_n = 1.0 / double(n);
        for (i64 i = 0; i < n; ++i) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

static inline double tau_aa_fn(const u8* aa, i64 length, int step, int n_alpha) {
    if (length < (step == 1 ? 4 : 9)) return 1.0;
    const double f_alpha = double(n_alpha > 1 ? n_alpha : 20);
    const double p_u = 1.0 / f_alpha;
    double top = 1.0;
    for (int ph = 0; ph < step; ++ph) {
        const i64 n_tot = (step > 1) ? ((length - ph + step - 1) / step) : length;
        if (n_tot < 4) continue;
        double cnt[20] = {};
        double n = 0.0;
        for (i64 i = 0; i < n_tot; ++i) {
            const u8 a = aa[ph + i * step];
            if (a < 20) {
                cnt[a] += 1.0;
                n += 1.0;
            }
        }
        if (n < 4.0) continue;

        double pi_hat[20];
        double s2_num = 0.0, sum_pi2 = 0.0, sum_pi3 = 0.0;
        for (int a = 0; a < 20; ++a) {
            const double ca = cnt[a];
            s2_num += ca * (ca - 1.0);
            const double pa = ca / n;
            pi_hat[a] = pa;
            const double pa2 = pa * pa;
            sum_pi2 += pa2;
            sum_pi3 += pa2 * pa;
        }
        const double s2_hat = s2_num / (n * (n - 1.0));
        const double delta_c = (s2_hat > p_u) ? (s2_hat - p_u) : 0.0;
        const double one_m_s2 = (s2_hat < 1.0) ? (1.0 - s2_hat) : 0.0;
        const double var_c = (2.0 * p_u * (1.0 - p_u)) / (n * (n - 1.0)) + (4.0 * delta_c * one_m_s2) / n;
        const double dc2 = delta_c * delta_c;
        const double w_c = dc2 / (dc2 + var_c + 1e-30);
        const double norm_dc = delta_c / (1.0 - p_u);
        const double tau_comp = 1.0 + (f_alpha - 1.0) * w_c * (norm_dc * norm_dc);

        const double s0 = 1.0 - sum_pi2;
        if (s0 <= 1e-9) {
            top = max(top, tau_comp);
            continue;
        }
        const double gamma0 = n * s0;
        double v_pair = sum_pi2 - 2.0 * sum_pi3 + sum_pi2 * sum_pi2;
        if (v_pair < 1e-12) v_pair = 1e-12;

        std::vector<double> C((size_t)n_tot, 0.0);
        std::vector<double> P((size_t)n_tot, 0.0);
        C[0] = gamma0;
        P[0] = n;

        if (n_tot <= 256) {
            for (i64 k = 1; k < n_tot; ++k) {
                double pairs = 0.0, ip_sum = 0.0;
                for (i64 i = 0; i < n_tot - k; ++i) {
                    const u8 a1 = aa[ph + i * step], a2 = aa[ph + (i + k) * step];
                    if (a1 < 20 && a2 < 20) {
                        pairs += 1.0;
                        ip_sum += ((a1 == a2) ? 1.0 : 0.0) - pi_hat[a1] - pi_hat[a2] + sum_pi2;
                    }
                }
                C[(size_t)k] = ip_sum;
                P[(size_t)k] = pairs;
            }
        } else {
            i64 n_fft = 1;
            while (n_fft < 2 * n_tot) n_fft <<= 1;
            std::vector<double> acc_re((size_t)n_fft, 0.0), acc_im((size_t)n_fft, 0.0);
            std::vector<double> buf_re((size_t)n_fft, 0.0), buf_im((size_t)n_fft, 0.0);
            for (int c = 0; c < 10; ++c) {
                const int a_ev = 2 * c, a_od = 2 * c + 1;
                const double p_ev = pi_hat[a_ev], p_od = pi_hat[a_od];
                for (i64 i = 0; i < n_tot; ++i) {
                    const u8 u = aa[ph + i * step];
                    if (u < 20) {
                        buf_re[(size_t)i] = ((u == a_ev) ? 1.0 : 0.0) - p_ev;
                        buf_im[(size_t)i] = ((u == a_od) ? 1.0 : 0.0) - p_od;
                    } else {
                        buf_re[(size_t)i] = 0.0;
                        buf_im[(size_t)i] = 0.0;
                    }
                }
                std::fill(buf_re.begin() + n_tot, buf_re.end(), 0.0);
                std::fill(buf_im.begin() + n_tot, buf_im.end(), 0.0);
                fft_radix2_inplace_cpp(buf_re.data(), buf_im.data(), n_fft, false);
                for (i64 f = 0; f < n_fft; ++f) {
                    acc_re[(size_t)f] += buf_re[(size_t)f] * buf_re[(size_t)f] + buf_im[(size_t)f] * buf_im[(size_t)f];
                }
            }
            fft_radix2_inplace_cpp(acc_re.data(), acc_im.data(), n_fft, true);
            for (i64 k = 1; k < n_tot; ++k) C[(size_t)k] = acc_re[(size_t)k];

            for (i64 i = 0; i < n_tot; ++i) {
                buf_re[(size_t)i] = (aa[ph + i * step] < 20) ? 1.0 : 0.0;
                buf_im[(size_t)i] = 0.0;
            }
            std::fill(buf_re.begin() + n_tot, buf_re.end(), 0.0);
            std::fill(buf_im.begin() + n_tot, buf_im.end(), 0.0);
            fft_radix2_inplace_cpp(buf_re.data(), buf_im.data(), n_fft, false);
            for (i64 f = 0; f < n_fft; ++f) {
                buf_re[(size_t)f] = buf_re[(size_t)f] * buf_re[(size_t)f] + buf_im[(size_t)f] * buf_im[(size_t)f];
                buf_im[(size_t)f] = 0.0;
            }
            fft_radix2_inplace_cpp(buf_re.data(), buf_im.data(), n_fft, true);
            for (i64 k = 1; k < n_tot; ++k) P[(size_t)k] = std::floor(buf_re[(size_t)k] + 0.5);
        }

        const double ev_mult = max(1.0, 2.0 * std::log(n));
        double best_rep = 0.0;
        for (i64 d = 1; d < n_tot - 1; ++d) {
            const double pd = P[(size_t)d];
            const double cd = C[(size_t)d];
            if (pd < 2.0 || cd <= 0.0) continue;
            const double n_sub = n / double(d);
            if (n_sub < 2.0) break;
            double rd = cd / (pd * s0);
            if (rd > 1.0) rd = 1.0;
            const double var_rd = ev_mult * v_pair / (pd * s0 * s0);
            const double r2 = rd * rd;
            const double rho_bound_d = n_sub / (n_sub + 1.0);
            double rho_d = rd * r2 / (r2 + var_rd);
            if (rho_d > rho_bound_d) rho_d = rho_bound_d;
            const double om = 1.0 - rho_d * rho_d;
            const double alpha_d = (4.0 * rho_d * rho_d) / (om * om);
            const double max_m_real = double(n_tot - 1) / double(d);
            const double B_d = min(max_m_real, std::cbrt(1.5 * n_sub * alpha_d));
            if (B_d <= 1e-6) continue;
            const i64 M_d = min((n_tot - 1) / d, (i64)B_d + 1);
            double acc_g = 0.0, var_acc = 0.0;
            for (i64 m_step = 1; m_step <= M_d; ++m_step) {
                const double w = 1.0 - double(m_step) / (B_d + 1.0);
                if (w > 0.0) {
                    const i64 lag = m_step * d;
                    const double pl = P[(size_t)lag];
                    if (pl >= 1.0) {
                        const double coef = 2.0 * w / gamma0;
                        acc_g += coef * C[(size_t)lag];
                        var_acc += (coef * coef) * pl * v_pair;
                    }
                }
            }
            if (acc_g > 0.0) {
                const double var_eff = ev_mult * var_acc;
                const double a2 = acc_g * acc_g;
                const double rep_d = acc_g * a2 / (a2 + var_eff);
                if (rep_d > best_rep) best_rep = rep_d;
            }
        }
        top = max(top, tau_comp + best_rep);
    }
    return top;
}

extern "C" void tau_batch(i64 n, const i64* offsets, const u8* aa, const i32* si,
                          const i32* off, const i32* length, int step, int n_alpha, float* out) {
    #pragma omp parallel for schedule(static)
    for (i64 i = 0; i < n; ++i) {
        const i64 begin = si ? offsets[si[i]] + off[i] : offsets[i];
        const i64 len = si ? length[i] : offsets[i + 1] - begin;
        out[i] = (float)tau_aa_fn(aa + begin, len, step, n_alpha);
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
        const i64 Lq = (i64)((uint32_t)uq_len[uq] & 0x0FFFFFFFu);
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
    #pragma omp parallel for schedule(dynamic, 16)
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

        #pragma omp parallel num_threads(use_t)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            const int64_t r0 = w0 + (wn * tid) / use_t;
            const int64_t r1 = w0 + (wn * (tid + 1)) / use_t;
            auto& buf = tbufs[(size_t)tid];
            buf.clear();
            buf.reserve((size_t)std::max<int64_t>(4096, (r1 - r0) * 96));
            char num_tmp[160];
            for (int64_t r = r0; r < r1; ++r) {
                const int32_t qi = q_idx[r];
                const int32_t ti_loc = t_idx[r];
                const int64_t ti = (b_idx && blk_t_base) ? (blk_t_base[b_idx[r]] + (int64_t)ti_loc) : (int64_t)ti_loc;
                const int32_t* tb = tb9 + r * 9;
                const int32_t al = tb[4];
                if (al <= 0) continue;
                const int32_t qs = tb[0] + 1, qe = tb[1] + 1, ts = tb[2] + 1, te = tb[3] + 1;
                const int32_t nid = tb[5], mm = tb[6], go = tb[7];
                const double pid = 100.0 * (double)nid / (double)al;
                const int64_t q0 = q_name_off[qi], qlen = q_name_off[qi + 1] - q0;
                const int64_t t0 = t_name_off[ti], tlen = t_name_off[ti + 1] - t0;
                const int n_num = std::snprintf(
                    num_tmp, sizeof(num_tmp),
                    "\t%.2f\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.2e\t%.1f\n",
                    pid, al, mm, go, qs, qe, ts, te, ev_arr[r], bits_arr[r]
                );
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
        for (int t = 0; t < use_t; ++t) {
            const auto& buf = tbufs[(size_t)t];
            if (!buf.empty() && std::fwrite(buf.data(), 1, buf.size(), fp) != buf.size()) {
                std::fclose(fp);
                return -2;
            }
        }
    }
    std::fclose(fp);
    return 0;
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
    #pragma omp parallel for schedule(dynamic, 64)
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
    #pragma omp parallel for schedule(static) if (n >= 131072)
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
    #pragma omp parallel for schedule(static)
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

    #pragma omp parallel
    {
        std::vector<i32> col_map;
        std::vector<i32> act_cols;
        std::vector<i32> aa_cnt;
        std::vector<double> inv_k_aa;
        std::vector<double> uh_seq;
        std::vector<double> fam_sum;
        std::vector<double> fam_tc;
        std::vector<double> state_w;

        #pragma omp for schedule(dynamic, 4)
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
