#pragma once

// Sequence-only long-run variance. This implementation is shared by the
// native array library and the separately loadable sequence-only engine.
namespace aa_dependence {
using std::max;
using std::min;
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

// Integer counts for every equality lag. The centered coincidence at lag d
// is N_equal - (sum count[left]+sum count[right])/n + N_pairs*sum(pi^2).
// A linear sweep handles the two endpoints; holes remove just the opposite
// term. The only pairwise work is equal letters and positions with a hole.
static inline bool sparse_coincidence(const u8* aa, i64 length, const double (&cnt)[20], double n,
                                      std::vector<double>& C, std::vector<double>& P) {
    // Direct pair traversal beats the Fourier method until its work exceeds
    // the number of butterflies. This is a work choice, not a lag cutoff.
    i64 fft = 1, stages = 0;
    while (fft < 2 * length) {
        fft *= 2;
        ++stages;
    }
    double squares = 0;
    for (auto c : cnt)
        squares += c * c;
    const double missing = length - n;
    if ((squares - n) / 2 + missing * length > (20 + 3) * fft * stages / 2)
        return false;
    std::vector<i64> where((size_t)length);
    i64 start[22]{}, at[21]{};
    for (int j = 0; j < 20; ++j)
        start[j + 1] = start[j] + (i64)cnt[j];
    start[21] = length;
    for (int j = 0; j <= 20; ++j)
        at[j] = start[j];
    for (i64 k = 0; k < length; ++k)
        where[at[std::min<int>(aa[k], 20)]++] = k;
    double ends = 2 * squares, pairs = length - 2 * missing;
    for (i64 d = 1; d < length; ++d) {
        const int a = aa[length - d], b = aa[d - 1];
        --pairs;
        if (a < 20)
            ends -= cnt[a];
        else
            ++pairs;
        if (b < 20)
            ends -= cnt[b];
        else
            ++pairs;
        C[d] = -ends;
        P[d] = pairs;
    }
    for (int j = 0; j < 20; ++j) {
        for (i64 k = start[j]; k < start[j + 1]; ++k) {
            const i64 x = where[k];
            for (i64 h = k + 1; h < start[j + 1]; ++h)
                C[where[h] - x] += n;
        }
    }
    for (i64 h = start[20]; h < length; ++h) {
        const i64 u = where[h];
        for (i64 k = h + 1; k < length; ++k)
            ++P[where[k] - u];
        for (i64 k = 0; k < start[20]; ++k)
            C[std::abs(where[k] - u)] += cnt[aa[where[k]]];
    }
    for (i64 d = 1; d < length; ++d)
        C[d] = (C[d] + P[d] * squares / n) / n;
    return true;
}

template<bool sparse=false>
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

        if (sparse && step == 1 && sparse_coincidence(aa, n_tot, cnt, n, C, P)) {
            // All lags are ready.
        } else if (n_tot <= 256) {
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

}  // namespace aa_dependence
